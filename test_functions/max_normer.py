import torch
from torch import Tensor

class MaxNormer:
    def __init__(self, base_function):
        self.base_function = base_function
        # store the optimal points in the [0, 1] domain
        if hasattr(base_function, '_optimal_value'):
            self.optimum = -float(base_function._optimal_value)
        elif hasattr(base_function, '_optimizers'):
            self.optimum = float(self.__call__(self.to_norm(torch.tensor(base_function._optimizers)))[0, 0])
        if hasattr(base_function, '_optimizers'):
            self.optimizers = self.to_norm(torch.tensor(base_function._optimizers))
        self.name = base_function.name
        self.x_dim = base_function.dim
        # base functions don't provide the number of constraints, so we find it ourselves
        self.n_constraints = self.__call__(torch.zeros((1, self.x_dim))).shape[-1] - 1

    def to_bounds(self, x: Tensor) -> Tensor:
        result = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        for i, (min_val, max_val) in enumerate(self.base_function._bounds):
            result[:, i] = x[:, i] * (max_val - min_val) + min_val
        return result

    def to_norm(self, x: Tensor) -> Tensor:
        result = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        for i, (min_val, max_val) in enumerate(self.base_function._bounds):
            result[:, i] = (x[:, i] - min_val) / (max_val - min_val)
        return result

    def __call__(self, x: Tensor) -> Tensor:
        """ expects input values in the range [0, 1]^n"""
        x_loc = self.to_bounds(x)
        return torch.concat((-self.base_function.evaluate_true(x_loc).unsqueeze(-1), self.base_function.evaluate_slack_true(x_loc)), dim=-1)
