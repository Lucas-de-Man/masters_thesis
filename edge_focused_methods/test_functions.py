import torch

class LSQ:
    def __init__(self):
        self.optimum_original = torch.tensor([[0.1954, 0.4044]], dtype=torch.double)
        self.optimum = torch.tensor([[0.1954, 0.4044]], dtype=torch.double)
        self.x_dim = 2
        self.n_constraints = 2
        # all axis are between 0 and 1
        self.range = torch.zeros((self.x_dim, 2))
        self.range[:, 1] = 1
        self.name = 'LSQ function'
        self.cite = 'Gramacy et al., 2016'

    def __call__(self, x: torch.Tensor):
        result = torch.empty((x.shape[0], 1 + self.n_constraints), dtype=x.dtype, device=x.device)
        x0, x1 = x[:, 0], x[:, 1]
        result[:, 0] = -x0 - x1
        result[:, 1] = x0 + 2 * x1 + torch.sin(2 * torch.pi * (x0 ** 2 - 2 * x1)) / 2 - 1.5
        result[:, 2] = 1.5 - x0 ** 2 - x1 ** 2
        return result.to(x)

class Townsend:
    def __init__(self):
        self.optimum_original = torch.tensor([[2.0052938, 1.1944509]], dtype=torch.double)
        self.optimum = torch.tensor([[0.9456, 0.8693]], dtype=torch.double)
        self.x_dim = 2
        self.n_constraints = 1
        self.range = torch.tensor([[-2.25, 2.25], [-2.5, 1.75]], dtype=torch.double)
        self.name = 'Townsend'
        self.cite = '-'

    def __call__(self, x: torch.Tensor):
        """We always expect 0 <= x <= 1, so we need to map to the correct bounds"""
        result = torch.empty((x.shape[0], 1 + self.n_constraints), dtype=x.dtype, device=x.device)
        x0 = x[:, 0] * (self.range[0, 1] - self.range[0, 0]) + self.range[0, 0]
        x1 = x[:, 1] * (self.range[1, 1] - self.range[1, 0]) + self.range[1, 0]

        # make the problem a maximisation problem rather than minimisation
        result[:, 0] = -(-torch.cos((x0 - 0.1) * x1) ** 2 - x0 * torch.sin(3 * x0 + x1))
        t = torch.atan2(x0, x1)
        result[:, 1] = (2 * torch.cos(t) - 0.5 * torch.cos(2 * t) - 0.25 * torch.cos(3 * t) - 0.125 * torch.cos(4 * t)) ** 2 + (2 * torch.sin(t)) ** 2 - x0 ** 2 - x1 ** 2
        return result.to(x)

class CantileverBeamDesign:
    def __init__(self):
        self.optimum_original = torch.tensor([], dtype=torch.double)
        self.optimum = torch.tensor([], dtype=torch.double)
        self.x_dim = 30
        self.n_constraints = 21
        self.range = torch.tensor([(0.01, 0.05)] * 10 + [(0.30, 0.65)] * 10 + [(0.50, 1.00)] * 10, dtype=torch.double)
        self.name = "Cantilever Beam Design"
        self.cite = 'Cheng, G.H., Gjernes, T. and Gary Wang, G., 2018.'
        # constants used in computing objective and constraints
        self.P = 50e3
        self.E = 200e9
        self.sigma_allow = 35e7
        self.AR = 25 
        self.L_min = 6
        self.d = 10

    def __call__(self, x: torch.Tensor):
        """We always expect 0 <= x <= 1, so we need to map to the correct bounds"""
        result = torch.empty((x.shape[0], 1 + self.n_constraints), dtype=x.dtype, device=x.device)
        x_loc = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        for i in range(x.shape[-1]):
            x_loc[:, i] = x[:, i] * (self.range[i, 1] - self.range[i, 0]) + self.range[i, 0]
        
                    # compute objective function
        delta = 0
        for i in range(1, self.d + 1):
            bi = x_loc[:, i - 1]  # b_i
            hi = x_loc[:, 10 + i - 1]  # h_i
            li = x_loc[:, 20 + i - 1]  # l_i
            
            # sum of l_j from j=i to d
            sum1 = x_loc[:, 20 + i - 1:].sum(dim=1) if i <= self.d else 0
            # sum of l_j from j=i+1 to d
            sum2 = x_loc[:, 20 + i:].sum(dim=1) if i <= self.d else 0

            # part inside the brackets for each i
            bracket_term = (12 / (bi * (hi**3))) * (sum1**3 - sum2**3)
            delta += bracket_term     
        # objective function
        result[:, 0] = self.P * delta / (3 * self.E)

                    # compute constraints
        sum_l = 0
        for i in range(self.d):
            bi = x_loc[:, i]
            hi = x_loc[:, 10 + i]
            li = x_loc[:, 20 + i]
            # sum of l_j from j=i to d
            sum_lj = x_loc[:, 20 + i:].sum(dim=1) if i + 1 <= self.d else 0
            
            result[:, i] = (6 * self.P * sum_lj) / (bi * (hi**2)) - self.sigma_allow  # Constraint 1(x10), bending stress
            result[:, self.d + i] = hi/bi - self.AR    # Constraint 2(x10), cross section
            sum_l += li
        result[:, -1] = self.L_min - sum_l # Constraint 3(x1), minimum length

        return result

class TensionCompressionString():
    """
    x1: N of active coils of the spring
    x2: D the winding diameter
    x3: d the wire diameter
    """
    def __init__(self):
        self.optimum_original = torch.tensor([[11.329555, 0.356032, 0.051661], [11.6611924, 0.3505298, 0.0514305]], dtype=torch.double)
        self.optimum = torch.tensor([[7.1766e-01, 1.0098e-01, 8.5179e-04], [7.4317e-01, 9.5743e-02, 7.3359e-04]], dtype=torch.double)
        self.x_dim = 3
        self.n_constraints = 4
        self.range = torch.tensor([[2, 15], [0.25, 1.3], [0.05, 2]], dtype=torch.double)
        self.name = 'Tension/Compression String Design'
        self.cite = '-'

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        result = torch.empty((x.shape[0], 1 + self.n_constraints), dtype=x.dtype, device=x.device)
        x_loc = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        for i in range(x.shape[-1]):
            x_loc[:, i] = x[:, i] * (self.range[i, 1] - self.range[i, 0]) + self.range[i, 0]
        # first input is an integer type
        x_loc[:, 0] = torch.clip(x_loc[:, 0].round(), 2, 15)

        result[:, 0] = -(x_loc[:, 0] + 2) * x_loc[:, 1] * x_loc[:, 2] ** 2
        result[:, 1] = x_loc[:, 1] ** 3 * x_loc[:, 0] / (71785 * x_loc[:, 2] ** 4) - 1
        result[:, 2] = 1 - (4 * x_loc[:, 1] ** 2 - x_loc[:, 2] * x_loc[:, 1]) / (12566 * (x_loc[:, 1] * x_loc[:, 2] ** 3 - x_loc[:, 2] ** 4)) - 1 / (5108 * x_loc[:, 2] ** 2)
        result[:, 3] = 140.45 * x_loc[:, 2] / (x_loc[:, 1] ** 2 * x_loc[:, 0]) - 1
        result[:, 4] = 1 - (x_loc[:, 1] + x_loc[:, 2]) / 1.5

        return result