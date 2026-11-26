import torch
from botorch.optim import optimize_acqf

from .edge_focused_abstracts import NoisyNewtonSampler
from botorch.acquisition.analytic import LogConstrainedExpectedImprovement, LogProbabilityOfFeasibility

import time

class Exp(NoisyNewtonSampler):
    def __init__(self, constrained_objective_function, *args, **kwargs) -> None:
        # start with 8 samples
        kwargs['n_sampled_points'] = 10
        kwargs['n_newton_points'] = 1000
        super().__init__(constrained_objective_function=constrained_objective_function, *args, **kwargs)
        self.num_restarts = 10
        self.raw_samples = 512
        self.n_to_optimise = 10
        self.bestf = -torch.inf
        self._update_best_f(self.surrogate.y_points)
        constraints = {i+1: (0, None) for i in range(self.n_constraints)}
        self.logCEI = LogConstrainedExpectedImprovement(model=self.surrogate.model, best_f=self.bestf, objective_index=0,
                                                        constraints=constraints)
        self.logPF = LogProbabilityOfFeasibility(model=self.surrogate.model, constraints=constraints)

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
        # update relevant parameters
        self.update_model(x, y)
        self._update_best_f(y)
        constraints = {i+1: (0, None) for i in range(self.n_constraints)}
        self.logCEI = LogConstrainedExpectedImprovement(model=self.surrogate.model, best_f=self.bestf, objective_index=0,
                                                        constraints=constraints)
        self.logPF = LogProbabilityOfFeasibility(model=self.surrogate.model, constraints=constraints)

    def select_point(self) -> torch.Tensor:
        points = self.sample_points()

        acq = self.logCEI
        if torch.all(torch.any(self.surrogate.y_points[:, 1:] < 0, dim=-1)):
            # use probabilaty of feasabilaty rather than expected improvement since no feasable point is found yet 
            acq = self.logPF

        # select 10 best points
        X_best = points[torch.topk(acq(points.view([-1, 1, self.dims])), k=self.n_to_optimise, largest=True, sorted=False).indices]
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
        return candidates.detach()

if __name__ == '__main__':
    from test_functions import *
    from visualisation.plot_functions import *
    import pickle
    import os
    import warnings

    print(f'Cuda is {'' if torch.cuda.is_available() else 'not '}available.')

    warnings.filterwarnings("ignore")
    torch.random.manual_seed(2024)

    seeds = torch.randint(0, 999999, size=(1,), dtype=int).tolist()
    steps = 10
    tp = LSQ()
    noise_func = 'noise_vector'

    
    for exp_nr, seed in enumerate(seeds):
        start = time.time()
        test = Exp(tp, noise_stds=0.8, noise_function=noise_func, normalize_inputs=True, seed=seed, device='cuda:0')
        for i in range(steps):
            if i % 50 == 0:
                print(f'exp. nr. {exp_nr}, step {i}/{steps}')
            test.full_loop()

        print('Total time taken:', time.time() - start)
        for key, time_taken in test.time_taken.items():
            taken = np.array(time_taken)
            print(f'{key} took {np.mean(taken)} on average, std', np.std(taken))
    