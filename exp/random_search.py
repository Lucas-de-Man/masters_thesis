import os
os.environ['OMP_NUM_THREADS'] = '1'
import sys
project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.append(project_base_dir)

import pickle
import time
import torch
from test_functions import test_functions
from test_functions.max_normer import MaxNormer
from scipy.stats.qmc import Sobol

torch.random.manual_seed(2024)
dtype = torch.double

seeds = torch.randint(0, 999999, size=(10,), dtype=int).tolist()


for tf in test_functions.values():
    function = MaxNormer(tf())

    replace_chars = " \\/"
    valid_name = function.name
    for c in replace_chars:
        valid_name = valid_name.replace(c, '_')
    root = f'./results/{valid_name}/random'

    if not os.path.exists(root):
        os.makedirs(root)

    with open(f'./results/{valid_name}/function.pickle', 'wb') as f:
        pickle.dump(function, f)
    with open(f'{root}/seeds.pickle', 'wb') as f:
        pickle.dump(seeds, f)

    for exp_nr, seed in enumerate(seeds):
        save_name = f'{root}/dict_{exp_nr}.pickle'
        if os.path.exists(save_name):
            continue
        
        results = {'test_function': function.name, 'seed': seed}

        x_points = torch.empty((210, function.x_dim), dtype=dtype)
        sampler = Sobol(d=function.x_dim, seed=seed)
        torch.random.manual_seed(seed)

        start = time.time()

        x_points[:10] = torch.tensor(sampler.random(10), dtype=dtype)
        x_points[10:] = torch.rand((200, function.x_dim), dtype=dtype)

        y_points = function(x_points)

        results['time_elapsed'] = time.time() - start
        results['feasable'] = torch.all(y_points[:, 1:] >= 0, dim=-1).cpu().numpy()
        results['y_points'] = y_points[:, 0].cpu().numpy()

        with open(save_name, 'wb') as f:
            pickle.dump(results, f)