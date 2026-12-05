import os
os.environ['OMP_NUM_THREADS'] = '1'
import sys
project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.append(project_base_dir)

import matplotlib.pyplot as plt
import torch
import os
import numpy as np
import pickle
from test_functions.max_normer import MaxNormer
from test_functions import *
import cv2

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

def plot_surrogate(surrogate, grid, resolution, ax, lim):
    x, y = np.linspace(lim[0], lim[1], resolution), np.linspace(lim[0], lim[1], resolution)
    values = surrogate(grid).detach().numpy()
    # objective function value
    ax.contourf(x, y, values[:, 0].reshape((resolution, resolution)))
    for i in range(1, values.shape[1]):
        # shade infeasable area
        ax.contourf(x, y, values[:, i].reshape((resolution, resolution)), levels=[-np.inf, 0], alpha=0.5, colors=['black', 'white'])

def plot_current_state(method, resolution=50, lim=(0, 1), name=None, plot=True, ax=None):
    if ax is None:
        _, ax = plt.subplots()
    grid = make_grid(2, lim, resolution)
    plot_surrogate(method.surrogate, grid, resolution, ax, lim)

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
    plot_surrogate(method.surrogate, grid, resolution, ax, lim)

    # add the points used
    ax.scatter(method.surrogate.x_points[:, 0], method.surrogate.x_points[:, 1], c='black', label='Sampled Points')

    if name is not None:
        ax.set_title(f'{name}')
    if plot:
        ax.legend()
        plt.show()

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