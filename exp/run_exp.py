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

if __name__ == '__main__':
    import argparse
    function_names = list(test_functions.keys())

    parser = argparse.ArgumentParser()
    parser.add_argument("--test_functions", nargs='*', default=['*'], choices=['*', *function_names],
                        help="Indicates what test function(s) to run, * indicates all")
    parser.add_argument('--results_path', type=str, default='results', help="Path to the folder the results will be saved in")
    parser.add_argument("--seed", default=2024, help="The seed to use for the experiment")
    parser.add_argument("--reduce_mem_fac", default=1, type=int,
                        help="Slices tensors into reduce_mem_fac pieces to reduse peak memory usage at the cost of computational efficiency.")
    parser.add_argument("--noise_type", default='noise_vector', choices=['noise_vector', 'noise_vector_normalised'],
                        help="The type of noise to to add to the sampled points")
    parser.add_argument("--noise_stds", default=0.8, type=float, help="Magnitude of noise applied to the sampled points")
    args = parser.parse_args()

    print(f"Cuda is {'' if torch.cuda.is_available() else 'not '}available.")

    warnings.filterwarnings("ignore")
    torch.random.manual_seed(args.seed)

    seeds = torch.randint(0, 999999, size=(10,), dtype=int).tolist()

    # these parameters are set to keep results comparable, if you really want to test different values change them by hand
    steps = 200
    n_initial_samples = 10

    functions = function_names if '*' in args.test_functions else args.test_functions
    for k in functions:
        tp = MaxNormer(test_functions[k]())
        replace_chars = " \\/"
        valid_name = tp.name
        for c in replace_chars:
            valid_name = valid_name.replace(c, '_')
        root = f'./{args.results_path}/{valid_name}/noisy_newton'
        if not os.path.exists(root):
            os.makedirs(root)

        with open(f'./{args.results_path}/{valid_name}/function.pickle', 'wb') as f:
            pickle.dump(tp, f)
        with open(f'{root}/seeds.pickle', 'wb') as f:
            pickle.dump(seeds, f)
            pickle.dump(args.seed, f)

        for exp_nr, seed in enumerate(seeds):
            save_name = f'{root}/dict_{exp_nr}.pickle'
            if os.path.exists(save_name):
                continue

            results = {
                'test_function': tp.name,
                'seed': seed,
                'n_initial_samples': n_initial_samples,
                'noise_stds': args.noise_stds,
                'noise_function': args.noise_type,
                'reduce_mem_fac': args.reduce_mem_fac,
                'normalize_inputs': True
            }

            start = time.process_time()
            test = NewtonSamplerExp(tp, noise_stds=args.noise_stds, n_sampled_points=n_initial_samples, reduce_mem_fac=args.reduce_mem_fac,
                                    noise_function=args.noise_type, normalize_inputs=True, seed=seed, device=torch.cuda.current_device())
            for i in range(steps):
                if i % 50 == 0:
                    print(f'exp. nr. {exp_nr}, step {i}/{steps} for {tp.name}')
                test.full_loop()
            results['time_elapsed'] = time.process_time() - start
            results['x_points'] = test.surrogate.x_points.cpu().detach()

            with open(save_name, 'wb') as f:
                pickle.dump(results, f)

            print(f'Experiment nr {exp_nr} for {tp.name} saved')