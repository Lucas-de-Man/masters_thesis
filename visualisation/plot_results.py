import matplotlib.pyplot as plt
import numpy as np
import torch
import os
import pickle

def results_plot(root, alg, min_value, nr, ax):
    path = f'{root}/{alg}'
    if not os.path.exists(path):
        return
    with open(f'{root}/function.pickle', 'rb') as f:
        tf = pickle.load(f)
    nr_models = sum([1 for p in os.listdir(path) if 'dict_' in p])
    all_scores = []
    for i in range(nr_models):
        with open(f'{path}/dict_{i}.pickle', 'rb') as f:
            data_dict = pickle.load(f)
        y_points = tf(data_dict['x_points']) if 'x_points' in data_dict else data_dict['y_points']
        y_points[torch.any(y_points[:, 1:] < 0, dim=-1), 0] = -np.inf
        scores = y_points[:, 0].numpy()
        for i in range(1, len(scores)):
            scores[i] = max(scores[i], scores[i-1])
        all_scores.append(scores[data_dict['n_initial_samples'] - 1:])

    all_scores = np.array(all_scores)
    all_scores[np.isinf(all_scores)] = min_value
    means, stds = -np.mean(all_scores, axis=0), np.std(all_scores, axis=0)
    ax = plt.subplot()
    ax.hlines(-tf.optimum, 0, means.shape[0], colors='black', linestyles='--')
    ax.plot(means, color=f'C{nr}', label=alg)
    ax.fill_between(np.arange(0, len(stds)), means - stds, means + stds, color=f'C{nr}', alpha=0.25)

def find_min_value(root, algorithms):
    min_value = float('inf')
    with open(f'{root}/function.pickle', 'rb') as f:
        tf = pickle.load(f)
    for alg in algorithms:
        path = f'{root}/{alg}'
        if not os.path.exists(path):
            continue
        nr_models = sum([1 for p in os.listdir(path) if 'dict_' in p])
        for i in range(nr_models):
            with open(f'{path}/dict_{i}.pickle', 'rb') as f:
                data_dict = pickle.load(f)
            y_points = tf(data_dict['x_points']) if 'x_points' in data_dict else data_dict['y_points']
            feasable = torch.all(y_points[:, 1:] >= 0, dim=-1)
            if any(feasable):
                min_value = min(min_value, float(min(y_points[feasable, 0])))
    return min_value

if __name__ == '__main__':
    import sys
    project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    sys.path.append(project_base_dir)
    from test_functions import *
    import argparse
    import warnings

    function_names = list(test_functions.keys())
    algorithm_names = [
        'random',
        'noisy_newton'
    ]

    parser = argparse.ArgumentParser()
    parser.add_argument("--test_functions", nargs='*', default=['*'], choices=['*', *function_names],
                        help="Indicates what test function(s) to show results of, * indicates all")
    parser.add_argument("--algorithms", nargs='*', default=['*'], choices=['*', *algorithm_names],
                            help="Indicates what algorithms to include in the plot, * indicates all")
    parser.add_argument('--data_path', default='results', help='Path to the folder holding the data')
    parser.add_argument("--save", action="store_true", help="Flag indicating whether plotted results should be saved")
    parser.add_argument("--save_path", default='plots/cumulative', help="Where to save the plots if they are to be saved")
    parser.add_argument("--dont_show", action="store_true", help="Flag indicating whether plotted results should be saved")
    args = parser.parse_args()

    # checking validaty of the given arguments
    if not os.path.exists(args.data_path):
        raise Exception(f"--result_root_path did give an existing path (gave {args.data_path})")
    if (not args.save) and (args.dont_show):
        raise Exception('Both --save is False and --dont_show is True')

    test_functions = function_names if '*' in args.test_functions else args.test_functions
    algorithms = algorithm_names if '*' in args.algorithms else args.algorithms

    for tf in test_functions:
        path = f'{args.data_path}/{tf}'
        if not os.path.exists(path):
            warnings.warn(f"{tf} does not have data.")
            continue

        ax = plt.subplot()
        min_value = find_min_value(path, algorithms)
        for i, alg in enumerate(algorithms):
            results_plot(root=path, alg=alg, min_value=min_value, nr=i, ax=ax)
        ax.set_xlabel('Evaluations')
        ax.set_ylabel('Objective')
        with open(f'{path}/function.pickle', 'rb') as f:
            tf_obj = pickle.load(f)
        ax.set_title(f'{tf} ({tf_obj.x_dim}D)')
        ax.legend()
        if args.save:
            save_to = f'{args.save_path}/{tf}.png'
            plt.savefig(save_to)
        if not args.dont_show:
            plt.show()
        else:
            plt.clf()