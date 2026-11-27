import torch
from botorch.models import SingleTaskGP, ModelListGP
from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood
from botorch.fit import fit_gpytorch_mll
from botorch.models.transforms.input import Normalize

class Surrogate:
    """
        Surrogate class holding GPRs for an objective function and any number of constraints.
    """
    # expect y_points to be n x (1 + n_constraints)
    def __init__(self, x_points, y_points, normalize_inputs=False):
        self.normilisation = Normalize(d=x_points.shape[-1]) if normalize_inputs else None
        self.n_constraints = y_points.shape[1] - 1
        # make sure all data is on the same device and of the same dtype
        self.x_points, self.y_points = x_points.to(y_points), y_points
        self.y_var = torch.tensor(0.0001, device=self.x_points.device, dtype=self.x_points.dtype)
        self.model = None
        self.update_model()
        print(f'Surrogate uses {self.x_points.device}')
    
    def update_model(self):
        assert self.x_points.shape[0] == self.y_points.shape[0]
        y_var = self.y_var.expand((*self.x_points.shape[:-1], 1))
        # only first model (objective function) uses normalisation
        models = [
            SingleTaskGP(
                self.x_points,
                torch.unsqueeze(self.y_points[:, 0], -1),
                y_var,
                input_transform=self.normilisation
            ).to(self.x_points)
        ]
        for i in range(1, self.y_points.shape[1]):
            models.append(SingleTaskGP(
                self.x_points,
                torch.unsqueeze(self.y_points[:, i], -1),
                y_var
            ).to(self.x_points))
        model = ModelListGP(*models)
        mll = SumMarginalLogLikelihood(model.likelihood, model)
        if self.model is not None:
            model.load_state_dict(self.model.state_dict())
        fit_gpytorch_mll(mll.to(self.x_points))
        self.model = model

    def add_observations(self, x, y):
        self.x_points = torch.cat((self.x_points, x.view(-1, *self.x_points.shape[1:]).to(self.x_points)), dim=0)
        self.y_points = torch.cat((self.y_points, y.view(-1, *self.y_points.shape[1:]).to(self.y_points)), dim=0)
        self.update_model()

    def mean_and_variance(self, x):
        posterior = self.model.posterior(x)
        return posterior.mean, posterior.variance

    def __call__(self, x):
        return self.model.posterior(x).mean