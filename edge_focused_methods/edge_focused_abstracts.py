import torch
import numpy as np
from botorch.acquisition.analytic import LogConstrainedExpectedImprovement
from scipy.stats.qmc import Sobol
from .surrogate import *
from .newtons_method import *

class EFA:
    """
        Abstract class for edge focused methods.

        constrained_objective_function should be a class with x_dim, n_constraints and a __call__
        function that takes a tensor of shape (n, x_dim) and returns the function and constraint values at that point
        in the form (n, 1 + n_constraints).
    """

    def __init__(self, constrained_objective_function, device='cuda:0', dtype=torch.double):
        self.constrained_objective_function = constrained_objective_function
        self.dtype = dtype
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.dims = constrained_objective_function.x_dim
        self.n_constraints = constrained_objective_function.n_constraints

    def acquisition_function(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def sample_points(self) -> torch.Tensor:
        raise NotImplementedError

    def update_model(self, x, y) -> None:
        raise NotImplementedError

    def full_loop(self) -> None:
        points = self.sample_points()
        scores = self.acquisition_function(points)
        # choose best point to sample at
        x = points[torch.argmax(scores)].detach().unsqueeze(0)
        y = self.constrained_objective_function(x)
        self.update_model(x, y)

class BOEFA(EFA):
    """
        Abstract class for edge focused methods, using Gausian prosess regressors to model the objective and constraint functions.
    """
    
    def __init__(self, constrained_objective_function, sampler=Sobol, n_sampled_points=None, lim=None, normalize_inputs=False, seed=None, *args, **kwargs):
        super().__init__(constrained_objective_function=constrained_objective_function, *args, **kwargs)
        self.n_sampled_points = 2 ** (self.dims + 4) if n_sampled_points is None else n_sampled_points
        if lim is None:
            lim = torch.tensor([[0, 1]] * self.dims, dtype=self.dtype, device=self.device)
        self.lim = lim
        self.seed = seed
        torch.random.manual_seed(seed)
        # more complex setup, don't know of a cleaner way to do it then here
        self.sampler = sampler(d=self.dims, seed=self.seed)
        initial_samples = torch.tensor(self.sampler.random(self.n_sampled_points), dtype=self.dtype, device=self.device)
        for i in range(self.dims):
            initial_samples[:, i] = initial_samples[:, i] * (lim[i][1] - lim[i][0]) + lim[i][0]
        y_points = self.constrained_objective_function(initial_samples)
        self.surrogate = Surrogate(x_points=initial_samples, y_points=y_points, normalize_inputs=normalize_inputs)

    def update_model(self, x, y):
        self.surrogate.add_observations(x, y)

class NewtonSampler(BOEFA):
    """
        Full bayesian optimisation loop focusing sampling on the edges of feasabilaty.
    """
    
    def __init__(self, constrained_objective_function, n_steps=10, n_newton_points=None, epsilon=1e-6, *args, **kwargs):
        super().__init__(constrained_objective_function=constrained_objective_function, *args, **kwargs)
        
        # newtons method is way cheaper than the sampling of points, so can have a lot more points
        self.n_newton_points = 2 ** (self.dims + 10) if n_newton_points is None else n_newton_points
        self.n_steps = n_steps

        # we only need newtons method for the constraint fucntions
        self.newton_methods = [
                            NewtonsMethod(surrogate=self.surrogate.model.models[i+1], epsilon=epsilon, dtype=self.dtype, device=self.device)
                            for i in range(self.n_constraints)
                            ]

    def update_model(self, x, y):
        super().update_model(x, y)
        for i, nm in enumerate(self.newton_methods):
            nm.surrogate = self.surrogate.model.models[i + 1]

    def _sample_points_single_constraint(self, x: torch.Tensor, method: NewtonsMethod) -> torch.Tensor:
        method.take_n_steps(x, self.n_steps)
        return x

    def sample_points(self):
        newton_start_points = torch.tensor(self.sampler.random(self.n_newton_points), dtype=self.dtype, device=self.device)
        # prepare memory for the output
        sampled_points = []
        # run the newton method for each constraint
        for newton_method in self.newton_methods[:-1]:
            sampled_points.append(self._sample_points_single_constraint(newton_start_points.clone(), newton_method))
        sampled_points.append(self._sample_points_single_constraint(newton_start_points, self.newton_methods[-1]))

        return torch.clamp(torch.concat(sampled_points), 0, 1)

class NoisyNewtonSampler(NewtonSampler):
    normal = torch.distributions.Normal(loc=0, scale=1)

    def __init__(self, constrained_objective_function, noise_stds=1.96, noise_function='noise_vector', *args, **kwargs):
        super().__init__(constrained_objective_function=constrained_objective_function, *args, **kwargs)
        self.noise_stds = noise_stds
        self.noise_function = noise_function

    def _sample_points_single_constraint(self, x: torch.Tensor, method: NewtonsMethod) -> torch.Tensor:
        method.take_n_steps(x, self.n_steps)
        x = method.get_edge_points(x.detach())
        noise = getattr(method, self.noise_function)(x, stds=self.noise_stds).detach()
        noise *= NoisyNewtonSampler.normal.sample(x.shape[:-1]).view((*noise.shape[:-1], 1)).to(noise)
        return noise + x.detach()


class LogFeasableExtremaProbabilatyDensity(BOEFA):
    normal = torch.distributions.Normal(loc=0, scale=1)
    
    def __init__(self, constrained_objective_function, *args, **kwargs):
        super().__init__(constrained_objective_function=constrained_objective_function, *args, **kwargs)
        
    def log_feasable_extrema_probabilaty_density(self, x):
        """compute probability density of a point being on the edge of feasibility of at least one constraint and in the feasable area for the others"""

        # get d/dx of the objective function
        x.requires_grad_()
        means, variances = self.surrogate.mean_and_variance(x)
        means[:, 0].backward(torch.ones(means[:, 0].shape), inputs=x)

        d_mean = x.grad.detach()
        # get lengthscale(s) for the objective function
        length_scales_sq = self.surrogate.model.models[0].covar_module.lengthscale.detach() ** 2
        d_var = 2 * variances[:, :1].detach() / length_scales_sq

        positions = torch.empty(means.shape, dtype=means.dtype, device=self.device)

        positions[:, 1:] = torch.divide(means[:, 1:].detach(), variances[:, 1:].detach())
        # density for any constraint c_i is p(c_i == 0) * prod_{j!=i}p(c_j > 0), and the total density the sum over all constraint densities
        # done before shifting and squaring
        feasable_probs = 1 - LogFeasableExtremaProbabilatyDensity.normal.cdf(-positions[:, 1:])

        positions[:, 1:] = positions[:, 1:] ** 2
        positions[:, 0] = torch.sum(torch.divide(d_mean, d_var) ** 2, dim=1)

        # shifting all values given to the exponents by the same amount for numarical stabilaty
        shift = torch.amin(positions, dim=1, keepdim=True)
        positions = positions - shift

        # the prob. density for a constraint being zero means the prob. of it being feasable doesn't need to be concidered
        con_densities = torch.exp(-positions[:, 1:] / 2) / (variances[:, 1:].detach() * np.sqrt(2 * np.pi)) / (1e-7 + feasable_probs)
        # this is a multivariate normal distribution, but since the cov. matrix is diagonal the computation can be simplified
        # TODO: fewer divisions are needed, simplify later
        obj_density = torch.exp(-positions[:, 0] / 2) / (torch.prod(d_var, dim=1) * np.pow(2 * np.pi, x.shape[1] / 2))

        # combine densities into the density of at least one of the constraints being 0, or the derivative of the objective being zero
        prob_density = torch.sum(con_densities, dim=1) + obj_density

        # sum of logs rather than log of product for numarical stabilaty
        return torch.log(prob_density) - shift.reshape(shift.shape[0]) / 2 + torch.sum(torch.log(feasable_probs), dim=1)

    def acquisition_function(self, x):
        return self.log_feasable_extrema_probabilaty_density(x)

class LogFeasableOptimalExtrema(BOEFA):
    normal = torch.distributions.Normal(loc=0, scale=1)
        
    def __init__(self, constrained_objective_function, *args, **kwargs):
        super().__init__(constrained_objective_function, *args, **kwargs)

    def log_feasable_optimal_extrema(self, x: torch.Tensor) -> torch.Tensor:
        x.requires_grad_()
        means, variances = self.surrogate.mean_and_variance(x)
        means[:, 0].backward(torch.ones(means[:, 0].shape, dtype=x.dtype, device=x.device), inputs=x)

        d_mean = x.grad.detach()
        # get lengthscale(s) for the objective function
        length_scales_sq = self.surrogate.model.models[0].covar_module.lengthscale.detach() ** 2
        d_var = 2 * variances[:, :1].detach() / length_scales_sq

        positions = torch.empty(means.shape, dtype=means.dtype, device=self.device)

        positions[:, 1:] = torch.divide(means[:, 1:].detach(), variances[:, 1:].detach())
        # density for any constraint c_i is p(c_i == 0) * prod_{j!=i}p(c_j > 0), and the total density the sum over all constraint densities
        # done before shifting and squaring
        feasable_probs = 1 - LogFeasableExtremaProbabilatyDensity.normal.cdf(-positions[:, 1:])

        positions[:, 1:] = positions[:, 1:] ** 2
        positions[:, 0] = torch.sum(torch.divide(d_mean, d_var) ** 2, dim=1)

        # shifting all values given to the exponents by the same amount for numarical stabilaty
        shift = torch.amin(positions, dim=1, keepdim=True)
        positions = positions - shift

        # the prob. density for a constraint being zero means the prob. of it being feasable doesn't need to be concidered
        con_densities = torch.exp(-positions[:, 1:] / 2) / (variances[:, 1:].detach() * np.sqrt(2 * np.pi)) / (1e-7 + feasable_probs)
        # this is a multivariate normal distribution, but since the cov. matrix is diagonal the computation can be simplified
        # TODO: fewer divisions are needed, simplify later
        obj_density = torch.exp(-positions[:, 0] / 2) / (torch.prod(d_var, dim=1) * np.pow(2 * np.pi, x.shape[1] / 2))

        # combine densities into the density of at least one of the constraints being 0, or the derivative of the objective being zero
        prob_density = torch.sum(con_densities, dim=1) + obj_density

        # sum of logs rather than log of product for numarical stabilaty
        return torch.log(prob_density) - shift.reshape(shift.shape[0]) / 2 + torch.sum(torch.log(feasable_probs), dim=1)

class LogExtremaExpectedImprovement(LogFeasableExtremaProbabilatyDensity):
    def __init__(self, constrained_objective_function, *args, **kwargs):
        super().__init__(constrained_objective_function, *args, **kwargs)
        feasable = torch.all(self.surrogate.y_points[:, 1:] >= 0, dim=1)
        options = self.surrogate.y_points[feasable, 0]
        # if no points were feasable we set best to -inf, otherwise the highes objective value among feasable points
        self.best_f = -torch.inf
        if len(options) > 0:
            self.best_f = max(options)            
        self.logEI = LogConstrainedExpectedImprovement(self.surrogate.model, best_f=self.best_f, objective_index=0, constraints={i+1: (0, None) for i in range(self.n_constraints)})

    def update_model(self, x, y):
        super().update_model(x, y)
        # only allow self.best_f to be updated with feasable points
        feasable = torch.all(self.surrogate.y_points[:, 1:] >= 0, dim=1)
        options = self.surrogate.y_points[feasable, 0]
        # if no points were feasable we keep the previous best
        if len(options) > 0:
            self.best_f = max(self.best_f, max(options))
        self.logEI = LogConstrainedExpectedImprovement(self.surrogate.model, best_f=self.best_f, objective_index=0, constraints={i+1: (0, None) for i in range(self.n_constraints)})

    def log_expected_improvement(self, x):
        return self.logEI(x.reshape([x.shape[0], 1, x.shape[1]])).detach()

    def acquisition_function(self, x):
        # log(a) + log(b) = log(a*b)
        return self.log_expected_improvement(x) + super().acquisition_function(x)