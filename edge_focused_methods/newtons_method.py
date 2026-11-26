import torch

class FastNewtonsMethod:
    def __init__(self, surrogate, n_steps=10, epsilon=1e-6, convergence_lim=1e-6, dtype=torch.double, device='cpu'):
        self.surrogate, self.epsilon, self.n_steps = surrogate, epsilon, n_steps
        self.dtype = dtype
        self.device = device
        self.convergence_lim = convergence_lim

    def val_gradient_at(self, x: torch.Tensor):
        posterior = self.surrogate.posterior(x)
        means = posterior.mean
        # df/df = 1, we want the plain gradient of the inputs
        return means, posterior.variance, torch.autograd.grad(means, x, self.ones.expand_as(means))[0]

    def _step_on(self, points: torch.Tensor, y: torch.Tensor, y_grad: torch.Tensor) -> None:
        """ Aplies the step on the tensor directly for efficiency """
        # compute magnitudes of gradients, adding epsilon to not divide by zero 
        y_grad_mags = torch.sum(y_grad ** 2, dim=-1, keepdim=True) + self.epsilon
        # multi-dimensional newtons method using the moore penrose inverse of the gradient (v^-1 = 1/|v|^2 * v^T)
        points -= torch.mul(torch.div(1, y_grad_mags), y_grad) * y

    def move_to_edges(self, points: torch.Tensor) -> torch.Tensor:
        points.requires_grad_()
        for _ in range(self.n_steps):
            y, _, y_grad = self.val_gradient_at(points)
            with torch.no_grad():
                self._step_on(points, y, y_grad)
        return points

    def noise_vector(self, points: torch.Tensor, stds = 1.96):
        points.requires_grad_()
        # we assume the mean value to be 0 here
        _, variances, grad = self.val_gradient_at(points)
        # divide by |grad|^2, as the rate of change of the mean affects change in edge likelihood
        # we assume the variance to remain constant here
        magnitude = stds * torch.sqrt(variances) / (self.epsilon + torch.sum(grad ** 2, dim=-1, keepdim=True))
        return (grad * magnitude).detach()

class NewtonsMethod:
    """
        Class that holds a set of points and a surrogate.
        It's able to apply newton's method to those points on the surrogate.
        The surrogate just needs to be a differentiable function taking and returning torch tensors.
    """
    def __init__(self, surrogate, epsilon=1e-6, dtype=torch.double, device='cpu'):
        self.surrogate, self.epsilon = surrogate, epsilon
        self.ones = torch.ones((1,), dtype=dtype, device=device)

    def val_gradient_at(self, x: torch.Tensor):
        x.requires_grad_()
        posterior = self.surrogate.posterior(x)
        means = posterior.mean
        # df/df = 1, we want the plain gradient of the inputs
        return means, posterior.variance, torch.autograd.grad(means, x, self.ones.expand_as(means))[0]
    
    def step(self, points: torch.Tensor):
        # get y values and gradients at all points
        y, _, y_grad = self.val_gradient_at(points)
        with torch.no_grad():
            # compute magnitudes of gradients, adding epsilon to not divide by zero 
            y_grad_mags = torch.sum(y_grad ** 2, dim=-1, keepdim=True) + self.epsilon
            # multi-dimensional newtons method using the moore penrose inverse of the gradient (v^-1 = 1/|v|^2 * v^T)
            points -= torch.mul(torch.div(1, y_grad_mags), y_grad) * y
    
    def take_n_steps(self, points: torch.Tensor, n: int):
        for _ in range(n):
            self.step(points)
    
    # by default we use the 95% confidence interval (1.96 standard deviations from the mean)
    def noise_vector(self, points, stds = 1.96):
        # we assume the mean value to be 0 here
        _, variances, grad = self.val_gradient_at(points)
        # divide by |grad|^2, as the rate of change of the mean affects change in edge likelihood
        # we assume the variance to remain constant here
        magnitude = stds * torch.sqrt(variances) / (self.epsilon + torch.sum(grad ** 2, dim=-1, keepdim=True))
        return (grad * magnitude).detach()
    
    def noise_vector_normalised(self, points, stds=1.96):
        # we assume the mean value to be 0 here too
        _, variances, grad = self.val_gradient_at(points)
        # divide by |grad|, so we assume both the mean and variance to remain constant when computing the noise magnitude
        magnitude = stds * torch.sqrt(variances) / (self.epsilon + torch.sqrt(torch.sum(grad ** 2, dim=-1, keepdim=True)))
        return (grad * magnitude).detach()

    def get_edge_points(self, points: torch.Tensor, bottom_prop=0.1, biggest_factor=2, zero_enough=1e-3):
        # remove points wiht a nan value
        numaric_points = points[~torch.any(points.isnan(), dim=1)]
        # select points that are inside the legal hypercube
        valid_points = torch.clamp(numaric_points, 0, 1)
        # no valid points means we can end here
        if valid_points.shape[0] == 0:
            return valid_points
        # distance from 0
        values = torch.abs(self.surrogate.posterior(valid_points).mean)
        non_zeros = values[values[:, 0] > zero_enough, 0]
        # rounded up point where we exeed 5% of the total points
        five_percent = int(non_zeros.shape[0] * bottom_prop)
        threshold = zero_enough
        if five_percent > 0:
            # set threshold to the largest value among the lowest five percent of the values times biggest_factor
            threshold += torch.topk(non_zeros, k=five_percent, largest=False, sorted=True).values[-1] * biggest_factor
        return (valid_points[(values <= threshold).squeeze()]).detach()

'''    def get_edge_points(self, increment=0.01, scale_increment=False):
        # remove points wiht a nan value
        numaric_points = self.points[~torch.any(self.points.isnan(), dim=-1)]
        valid_points = torch.clamp(numaric_points, 0, 1)
        # no valid points means we can end here
        if valid_points.shape[0] == 0:
            return valid_points
        # distance from 0
        values = torch.abs(self.surrogate.posterior(valid_points).mean)
        # scale increment with a common value (median) if needed
        if scale_increment:
            increment *= torch.median(values)
        threshold = increment
        n_valid = torch.sum((values < threshold).type(torch.int32))
        # rounded up point where we exeed 5% of the total points
        five_percent = values.shape[0] // 20 + int((values.shape[0] % 20) > 0)
        while n_valid <= five_percent:
            threshold += increment
            n_valid = torch.sum((values <= threshold).type(torch.int32))
        return (valid_points[(values < threshold).squeeze()]).detach()'''

    