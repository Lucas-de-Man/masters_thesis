import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import torch
import os
import pickle

def tabulate(data):
    width = 0
    for i in range(len(data)):
        width = max(width, len(data[i]))
        for j in range(len(data[i])):
            if isinstance(data[i][j], str):
                continue
            data[i][j] = f'{float(data[i][j]):.3f}'

    for i in range(len(data)):
        data[i].extend([''] * (width - len(data[i])))

    column_widths = []
    for i in range(len(data[0])):
        column_widths.append(max([len(l[i]) for l in data]))

    print('-' * (1 + 3 * len(column_widths) + sum(column_widths)))
    for line in data:
        line_str = '| '
        for i, c in enumerate(line[:-1]):
            line_str += c + ' ' * (column_widths[i] - len(c)) + ' | '
        line_str += line[-1] + ' ' * (column_widths[-1] - len(line[-1])) + ' |'
        print(line_str)
    print('-' * (1 + 3 * len(column_widths) + sum(column_widths)))
    
def show_rolling_element_bearing_optimum_data():
    test_func = RollingElementBearing()
    norm_test_func = MaxNormer(RollingElementBearing())

    with open('results_done/Rolling_Element_Bearing_Design/noisy_newton/model_0.pickle', 'rb') as f:
        model = pickle.load(f)

    feasable = torch.all(model.surrogate.y_points[:, 1:] >= 0, dim=-1).cpu()
    points, scores = model.surrogate.x_points[feasable].cpu(), model.surrogate.y_points[feasable, 0].cpu()
    best_index = torch.argmax(scores)
    best_point = points[best_index]
    y_norm = norm_test_func(best_point.unsqueeze(0))
    un_norm_point = norm_test_func.to_bounds(best_point.unsqueeze(0))

    table = [
        ['Best x point in [0, 1]^n', *list(best_point)],
        ['Objective value', -y_norm[0, 0]],
        ['Constraint values', *list(y_norm[0, 1:])],
        ['Point in original bounds', *list(un_norm_point[0])],
        ['Original bounds', *[f'({lb:.3g}, {ub:.3g})' for lb, ub in test_func._bounds]],
        ['Objective value OB', test_func.evaluate_true(un_norm_point)[0]],
        ['Constraint values OB', *list(test_func.evaluate_slack_true(un_norm_point)[0])],
        ['Optimum', test_func._optimal_value]
    ]
    tabulate(table)

def make_compared_results(own_root, other_root, save_to='plots/compared_results'):
    for img_name in os.listdir(own_root):
        own_path = f'{own_root}/{img_name}'
        other_path = f'{other_root}/{img_name}'
        if not os.path.exists(other_path):
            continue
        own_img = cv2.imread(own_path, cv2.IMREAD_COLOR)
        other_img = cv2.imread(other_path, cv2.IMREAD_COLOR)

        white_mask = np.all(other_img > 240, axis=-1)
        min_x, max_x, min_y, max_y = 0, white_mask.shape[0] - 1, 0, white_mask.shape[1] - 1
        while np.all(white_mask[min_x, :]):
            min_x += 1
        while np.all(white_mask[:, min_y]):
            min_y += 1
        while np.all(white_mask[max_x, :]):
            max_x -= 1
        while np.all(white_mask[:, max_y]):
            max_y -= 1
        other_img = other_img[max(0, min_x - 1):min(other_img.shape[0] - 1, max_x + 2),
                              max(0, min_y - 1):min(other_img.shape[1] - 1, max_y + 2), :]

        resize_width = int(other_img.shape[1] * own_img.shape[0] / other_img.shape[0])
        other_img = cv2.resize(other_img, (resize_width, own_img.shape[0]), interpolation=cv2.INTER_LINEAR)

        target_img = np.empty((own_img.shape[0], own_img.shape[1] + other_img.shape[1], 3), dtype=own_img.dtype)
        target_img[:, :own_img.shape[1], :] = own_img
        target_img[:, own_img.shape[1]:, :] = other_img

        if not os.path.exists(save_to):
            os.makedirs(save_to)

        cv2.imwrite(f'{save_to}/{img_name}', target_img)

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
        y_points = tf(data_dict['x_points'])
        y_points[torch.any(y_points[:, 1:] < 0, dim=-1), 0] = -np.inf
        scores = y_points[:, 0].numpy()
        for i in range(1, len(scores)):
            scores[i] = max(scores[i], scores[i-1])
        all_scores.append(scores[data_dict['n_initial_samples'] - 1:])

    all_scores = np.array(all_scores)
    all_scores[np.isinf(all_scores)] = min_value
    means, stds = -np.mean(all_scores, axis=0), np.std(all_scores, axis=0)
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
            y_points = tf(data_dict['x_points'])
            feasable = torch.all(y_points[:, 1:] >= 0, dim=-1)
            if any(feasable):
                min_value = min(min_value, float(min(y_points[feasable, 0])))
    return min_value

if __name__ == '__main__':
    import sys
    project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    sys.path.append(project_base_dir)
    from test_functions import *
    from test_functions.max_normer import MaxNormer
    import cv2
    import argparse
    import warnings

    function_names = [
        'Cantilever_Beam_Design',
        'LSQ_Function',
        'Rolling_Element_Bearing_Design',
        'Simionescu_Function',
        'Tension_Compression_String_Design',
        'Three_Bar_Truss_Design',
        'Townsend_Function',
        'Welded_Beam_Design'
    ]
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
        ax.set_title(tf)
        ax.legend()
        if args.save:
            save_to = f'{args.save_path}/{tf}.png'
            plt.savefig(save_to)
        if not args.dont_show:
            plt.show()
        else:
            plt.clf()