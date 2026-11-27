import os
os.environ['OMP_NUM_THREADS'] = '1'
import sys
project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.append(project_base_dir)

import pickle
import os
import warnings
import torch
import time

from test_functions import test_functions
from test_functions.max_normer import MaxNormer
from algorithms.newton_sampler_exp import NewtonSamplerExp

print(f"Cuda is {'' if torch.cuda.is_available() else 'not '}available.")

warnings.filterwarnings("ignore")
torch.random.manual_seed(2024)

seeds = torch.randint(0, 999999, size=(10,), dtype=int).tolist()
steps = 200
noise_func = 'noise_vector'
n_initial_samples = 10
noise_stds = 0.8

for k in ['LSQ_Function']:
    tp = MaxNormer(test_functions[k]())
    replace_chars = " \\/"
    valid_name = tp.name
    for c in replace_chars:
        valid_name = valid_name.replace(c, '_')
    root = f'./results/{valid_name}/noisy_newton'
    if not os.path.exists(root):
        os.makedirs(root)

    with open(f'./results/{valid_name}/function.pickle', 'wb') as f:
        pickle.dump(tp, f)
    with open(f'{root}/seeds.pickle', 'wb') as f:
        pickle.dump(seeds, f)

    for exp_nr, seed in enumerate(seeds):
        save_name = f'{root}/dict_{exp_nr}.pickle'
        if os.path.exists(save_name):
            continue

        results = {
            'test_function': tp.name,
            'seed': seed,
            'n_initial_samples': n_initial_samples,
            'noise_stds': noise_stds,
            'noise_function': noise_func,
            'normalize_inputs': True
        }

        start = time.process_time()
        test = NewtonSamplerExp(tp, noise_stds=noise_stds, n_sampled_points=n_initial_samples,
                                noise_function=noise_func, normalize_inputs=True, seed=seed, device=torch.cuda.current_device())
        for i in range(steps):
            if i % 50 == 0:
                print(f'exp. nr. {exp_nr}, step {i}/{steps} for {tp.name}')
            test.full_loop()
        results['time_elapsed'] = time.process_time() - start
        results['x_points'] = test.surrogate.x_points.cpu().detach()

        with open(save_name, 'wb') as f:
            pickle.dump(results, f)

        print(f'Experiment nr {exp_nr} for {tp.name} saved')