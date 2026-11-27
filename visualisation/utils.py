import matplotlib.pyplot as plt
import torch
import os
import numpy as np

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