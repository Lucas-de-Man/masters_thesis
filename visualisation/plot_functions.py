import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import torch
import os
import pickle

def make_grid(dim=2, lim=(0, 1), resolution=50, grid=None):
    """recursive function making a list of all points in a hypercube of dim dimensions, and resolution points on each axis"""
    assert dim > 0 and resolution > 0 and lim[0] < lim[1]
    if grid is None:
        grid = torch.empty((resolution ** dim, dim), dtype=torch.double)
    start = 0
    for i in range(resolution):
        end = start + grid.shape[0] // resolution
        if dim > 1:
            make_grid(dim - 1, lim, resolution, grid[start:end, :dim - 1])
        grid[start:end, dim - 1] = lim[0] + (lim[1] - lim[0]) * i / (resolution - 1)
        start = end
    return grid

def plot_current_state(method, resolution=50, lim=(0, 1), name=None, plot=True, ax=None):
    if ax is None:
        _, ax = plt.subplots()
    grid = make_grid(2, lim, resolution)
    x, y = np.linspace(lim[0], lim[1], resolution), np.linspace(lim[0], lim[1], resolution)
    values = method.surrogate(grid).detach().numpy()
    # objective function value
    ax.contourf(x, y, values[:, 0].reshape((resolution, resolution)))
    for i in range(1, method.n_constraints + 1):
        # shade infeasable area
        ax.contourf(x, y, values[:, i].reshape((resolution, resolution)), levels=[-np.inf, 0], alpha=0.5, colors=['black', 'white'])

    # add the points used
    ax.scatter(method.surrogate.x_points[:, 0], method.surrogate.x_points[:, 1], c='black', label='Known Points')

    if name is not None:
        ax.set_title(f'{name}')
    if plot:
        ax.legend()
        plt.show()

def plot_aqc(method, resolution=50, lim=(0, 1), name=None, plot=True, ax=None):
    if ax is None:
        _, ax = plt.subplots()
    grid = make_grid(2, lim, resolution)
    x, y = np.linspace(lim[0], lim[1], resolution), np.linspace(lim[0], lim[1], resolution)
    constraint_values = method.surrogate(grid).detach().numpy()[:, 1:]
    # aqcusition function values
    ax.contourf(x, y, method.acquisition_function(torch.tensor(grid, dtype=torch.double)).reshape((resolution, resolution)))
    for i in range(method.n_constraints):
        # shade infeasable area
        ax.contourf(x, y, constraint_values[:, i].reshape((resolution, resolution)), levels=[-np.inf, 0], alpha=0.5, colors=['black', 'white'])

    # add the points used
    ax.scatter(method.surrogate.x_points[:, 0], method.surrogate.x_points[:, 1], c='black', label='Sampled Points')

    if name is not None:
        ax.set_title(f'{name}')
    if plot:
        ax.legend()
        plt.show()

def animate_full_loop(method, n_frames=10, resolution=50, lim=(0, 1), interval=800):
    """function to show an animation of the full loop of the method being applied"""
    assert hasattr(method, 'surrogate') and hasattr(method, 'n_constraints')
    fig, ax = plt.subplots()

    grid = make_grid(2, lim, resolution)

    values = []
    point_options = []
    chosen_points = []
    acq = []
    feasable = torch.all(method.surrogate.y_points[:, 1:] >= 0, dim=1)
    options = method.surrogate.y_points[feasable, 0]
    if len(options) > 0:
        best_found = [torch.arange(0, len(feasable), 1, dtype=int)[feasable][torch.argmax(options)]]
    else:
        best_found = [0]

        # tmp
    acs = []

    for _ in range(n_frames):
        values.append(method.surrogate(grid).detach().numpy())
        acq.append(method.acquisition_function(grid.to(torch.double)))
        # full_loop, but we want access to some intermediate values
        points = method.sample_points()
        scores = method.acquisition_function(points)
        acs.append((torch.amax(scores), torch.amax(acq[-1])))
        # choose best point to sample at
        x = points[torch.argmax(scores)].detach().unsqueeze(0)
        y = method.constrained_objective_function(x)
        method.update_model(x, y)
        # save values we want to keep after full loop
        point_options.append(points.detach().numpy())
        chosen_points.append(x)
        if torch.all(y[0, 1:] >= 0) and y[0, 0] > method.surrogate.y_points[best_found[-1], 0]:
            best_found.append(len(method.surrogate.y_points) - 1)
        else:
            best_found.append(best_found[-1])
    
    print(method.surrogate.x_points[torch.tensor(best_found, dtype=int)])
    print(method.surrogate.y_points[torch.tensor(best_found, dtype=int)])
    print(acs)
    print(method.surrogate.x_points)
    print(method.surrogate.y_points)

    x, y = np.linspace(lim[0], lim[1], resolution), np.linspace(lim[0], lim[1], resolution)
    
    def update(t):
        t = int(t)
        plt.cla()
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        obje = ax.contourf(x, y, acq[t].reshape((resolution, resolution)))
        cons = []
        for i in range(method.n_constraints):
            cons.append(ax.contourf(x, y, values[t][:, i + 1].reshape((resolution, resolution)), levels=[-np.inf, 0], alpha=0.5, colors=['black', 'white']))
        
        options = ax.scatter(point_options[t][:, 0], point_options[t][:, 1], c='black', label='Sampled Points')
        chosen = ax.scatter(*chosen_points[t].reshape((2, 1)), c='red', label='Chosen Point')
        best = ax.scatter(*method.surrogate.x_points[best_found[t]].reshape((2, 1)), c='pink', label='Chosen Point', marker='*')
        return (options, chosen, best, obje, *cons)

    anim = FuncAnimation(fig, update, frames=range(n_frames), interval=interval)
    plt.show()

def convergence_plots(path: str) -> None:
    nr_models = sum([1 for p in os.listdir(path) if 'model_' in p])
    min_value = np.inf
    all_scores = []
    for i in range(nr_models):
        with open(f'{path}/model_{i}.pickle', 'rb') as f:
            model = pickle.load(f)
        scores = (model.surrogate.y_points[:, 0]).cpu().numpy()
        infeasable = torch.any(model.surrogate.y_points[:, 1:] < 0, dim=-1).cpu().numpy()
        min_value = min(min_value, min(scores[~infeasable]))
        scores[infeasable] = -np.inf
        #start_val = max(scores[:model.n_sampled_points])
        #scores[:model.n_sampled_points] = start_val
        for i in range(1, len(scores)):
            scores[i] = max(scores[i], scores[i-1])
        all_scores.append(scores[model.n_sampled_points:])

    all_scores = np.array(all_scores)
    all_scores[np.isinf(all_scores)] = min_value
    means, stds = np.mean(all_scores, axis=0), np.std(all_scores, axis=0)
    plt.plot(means, color='blue')
    with open(f'{path}/function.pickle', 'rb') as f:
        function = pickle.load(f)
    plt.fill_between(np.arange(0, len(stds)), means - stds * 1.96, means + stds * 1.96, color='red', alpha=0.5)
    if hasattr(function, 'optimum'):
        if not isinstance(function.optimum, float):
            function.optimum = float(function(function.optimum)[0, 0])
        optima = [function.optimum]
        plt.hlines(optima, [0], [len(means) - 1], colors=['black'], linestyles=['--'])
    plt.show()

def convergence_plots_dicts_single(path, label, min_value, color_pair=('blue', 'red'), show=False, ax=None):
    if ax is None:
        show = True
        ax = plt.subplot()
    nr_models = sum([1 for p in os.listdir(path) if 'dict_' in p])
    all_scores = []
    for i in range(nr_models):
        with open(f'{path}/dict_{i}.pickle', 'rb') as f:
            data_dict = pickle.load(f)
        scores = data_dict['y_points']
        scores[~data_dict['feasable']] = -np.inf
        for i in range(1, len(scores)):
            scores[i] = max(scores[i], scores[i-1])
        all_scores.append(scores[10:])

    all_scores = np.array(all_scores)
    all_scores[np.isinf(all_scores)] = min_value
    means, stds = -np.mean(all_scores, axis=0), np.std(all_scores, axis=0)
    ax.plot(means, color=color_pair[0], label=label)
    ax.fill_between(np.arange(0, len(stds)), means - stds * 1.96, means + stds * 1.96, color=color_pair[1], alpha=0.25)
    if show:
        plt.show()

def convergence_plots_dicts(path, show=True):
    min_value = np.inf
    for method in os.listdir(path):
        if method == 'function.pickle':
            continue
        nr_models = sum([1 for p in os.listdir(f'{path}/{method}') if 'dict_' in p])
        for i in range(nr_models):
            with open(f'{path}/{method}/dict_{i}.pickle', 'rb') as f:
                data_dict = pickle.load(f)
            if any(data_dict['feasable']):
                min_value = min(min_value, min(np.array(data_dict['y_points'])[data_dict['feasable']]))
    ax = plt.subplot()
    c_index = 0
    for method in os.listdir(path):
        if method == 'function.pickle':
            continue
        convergence_plots_dicts_single(f'{path}/{method}', label=method, min_value=min_value,
                                       color_pair=(f'C{c_index}', f'C{c_index}'), show=False, ax=ax)
        c_index += 1

    with open(f'{path}/function.pickle', 'rb') as f:
        function = pickle.load(f)

    if hasattr(function, 'optimum'):
        if isinstance(function.optimum, float):
            optimum = [-function.optimum]
        else:
            optimum = [-function(function.optimum)[0, 0]]
        ax.axhline(optimum, c='black', linestyle='--', label='Optimal Objective')
    ax.set_title(function.name)
    ax.set_xlabel('Number of Evaluations')
    ax.set_ylabel('Objective')
    if show:
        plt.legend()
        plt.show()

def update_dicts(path: str):
    nr_models = sum([1 for p in os.listdir(path) if 'dict_' in p])
    for i in range(nr_models):
        file_name = f'{path}/dict_{i}.pickle'
        with open(file_name, 'rb') as f:
            data_dict = pickle.load(f)
        if 'feasable' in data_dict.keys():
            continue
        y_points: torch.Tensor = data_dict['y_points']
        data_dict['feasable'] = torch.all(y_points[:, 1:] >= 0, dim=-1).cpu().numpy()
        data_dict['y_points'] = y_points[:, 0].cpu().numpy()
        del data_dict['x_points']
        with open(file_name, 'wb') as f:
            pickle.dump(data_dict, f)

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

def save_result_plots(root, save_root='plots'):
    for function in os.listdir(root):
        convergence_plots_dicts(f'{root}/{function}', show=False)
        if not os.path.exists(save_root):
            os.makedirs(save_root)
        plt.savefig(f'{save_root}/{function}.png')
        plt.clf()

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

if __name__ == '__main__':
    import sys
    project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    sys.path.append(project_base_dir)
    from edge_focused_methods.exp import Exp
    from test_functions import *
    from test_functions.max_normer import MaxNormer
    import cv2

    make_compared_results('plots/cumulative', 'plots/paper_results')

    #save_result_plots('results_done', 'plots/cumulative')

    #show_rolling_element_bearing_optimum_data()

    #convergence_plots_dicts('results_done/LSQ_Function')


    #for path in os.listdir('results_done'):
        #update_dicts(f'results_done/{path}')
        #convergence_plots_dicts(f'results_done/{path}')

    #update_dicts('results/noisy_newton_Townsend_Function')
    
    #convergence_plots('results_done/noisy_newton_LSQ_Function')