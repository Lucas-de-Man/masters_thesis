import os
os.environ['OMP_NUM_THREADS'] = '1'
import sys
project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.append(project_base_dir)

from edge_focused_methods.edge_focused_abstracts import NoisyNewtonSampler
from botorch.acquisition.analytic import LogConstrainedExpectedImprovement, LogProbabilityOfFeasibility
import torch
from botorch.optim import optimize_acqf
import time

class NewtonSamplerExp(NoisyNewtonSampler):
    def __init__(self, constrained_objective_function, reduce_mem_fac: int=1, num_restarts=10, raw_samples=512, n_to_optimise=10, *args, **kwargs) -> None:
        # make same setting as 'Boundary Exploration for Bayesian Optimization With Unknown Physical Constraints' the default
        kwargs['n_sampled_points'] = 10 if 'n_sampled_points' not in kwargs else kwargs['n_sampled_points']
        kwargs['n_newton_points'] = 1000 if 'n_newton_points' not in kwargs else kwargs['n_newton_points']
        self.num_restarts = num_restarts
        self.raw_samples = raw_samples
        self.n_to_optimise = n_to_optimise
        self.reduce_mem_fac = max(1, int(reduce_mem_fac))
        super().__init__(constrained_objective_function=constrained_objective_function, *args, **kwargs)
        self.bestf = -torch.inf
        self._update_best_f(self.surrogate.y_points)
        constraints = {i+1: (0, None) for i in range(self.n_constraints)}
        self.logCEI = LogConstrainedExpectedImprovement(model=self.surrogate.model, best_f=self.bestf, objective_index=0,
                                                        constraints=constraints)
        self.logPF = LogProbabilityOfFeasibility(model=self.surrogate.model, constraints=constraints)
        # keeping track of all times taken to run
        self.times = {
            'optimize_acqf': [],
            'get_k_best': [],
            'newton_sampler': [],
            'update_model': []
        }

    def _update_best_f(self, new_ys: torch.Tensor) -> None:
        feasable = torch.all(new_ys[:, 1:] >= 0, dim=-1)
        # if no feasable points are in the list, we don't update bestf
        if not torch.any(feasable):
            return
        self.bestf = max(self.bestf, torch.max(new_ys[feasable, 0]))

    def full_loop(self) -> None:
        # choose best point to sample at
        x = self.select_point()
        y = self.constrained_objective_function(x)
        start = time.process_time()
        # update relevant parameters
        self.update_model(x, y)
        self.times['update_model'].append(time.process_time() - start)
        self._update_best_f(y)
        constraints = {i+1: (0, None) for i in range(self.n_constraints)}
        self.logCEI = LogConstrainedExpectedImprovement(model=self.surrogate.model, best_f=self.bestf, objective_index=0,
                                                        constraints=constraints)
        self.logPF = LogProbabilityOfFeasibility(model=self.surrogate.model, constraints=constraints)

    def get_k_best(self, points: torch.Tensor, acq):
        # if no memory reducing tricks are used just give the n_to_optimise best points
        if self.reduce_mem_fac <= 1:
            return points[torch.topk(acq(points.view([-1, 1, self.dims])), k=self.n_to_optimise, largest=True, sorted=False).indices]
        # first half of tensor are the global best, second half the ones newly added
        X_best = torch.empty((self.n_to_optimise * 2, *points.shape[1:]), dtype=self.dtype, device=self.device)
        slice_size = len(points) // self.reduce_mem_fac
        current = points[:slice_size]
        X_best[:self.n_to_optimise] = current[torch.topk(acq(current.view([-1, 1, self.dims])), k=self.n_to_optimise, largest=True, sorted=False).indices]
        # will be ignored when self.reduce_mem_fac == 1
        for i in range(1, self.reduce_mem_fac - 1):
            current = points[i * slice_size:(i + 1) * slice_size]
            X_best[self.n_to_optimise:] = current[torch.topk(acq(current.view([-1, 1, self.dims])), k=self.n_to_optimise, largest=True, sorted=False).indices]
            # update global best points
            X_best[:self.n_to_optimise] = X_best[torch.topk(acq(X_best.view([-1, 1, self.dims])), k=self.n_to_optimise, largest=True, sorted=False).indices]
        current = points[(self.reduce_mem_fac - 1) * slice_size:]
        X_best[self.n_to_optimise:] = current[torch.topk(acq(current.view([-1, 1, self.dims])), k=self.n_to_optimise, largest=True, sorted=False).indices]
        # return only global best
        return X_best[torch.topk(acq(X_best.view([-1, 1, self.dims])), k=self.n_to_optimise, largest=True, sorted=False).indices]

    def select_point(self) -> torch.Tensor:
        start = time.process_time()
        points = self.sample_points()
        self.times['newton_sampler'].append(time.process_time() - start)
        acq = self.logCEI
        if torch.all(torch.any(self.surrogate.y_points[:, 1:] < 0, dim=-1)):
            # use probabilaty of feasabilaty rather than expected improvement since no feasable point is found yet 
            acq = self.logPF

        start = time.process_time()
        # select n_to_optimise best points
        X_best = self.get_k_best(points, acq)
        self.times['get_k_best'].append(time.process_time() - start)

        start = time.process_time()
        try:
            candidates, _ = optimize_acqf(
                acq_function=acq,
                bounds=torch.tensor([[0.0] * self.dims, [1.0] * self.dims], dtype=self.dtype, device=self.device),
                q=1,
                num_restarts=self.num_restarts,
                raw_samples=self.raw_samples,
                options={'batch_limit': 1, 'maxiter': 200},
                batch_initial_conditions=X_best.view(-1, 1, self.dims)
            )
        except Exception as e:
            print(f"Exception from 'test' seed {self.seed} at iter {len(X_best)}:", str(e))
            raise e
        self.times['optimize_acqf'].append(time.process_time() - start)

        return candidates.detach()