import sys
import os
project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.append(project_base_dir)

import matplotlib.pyplot as plt
import torch
from matplotlib.animation import FuncAnimation
from utils import *
from edge_focused_methods.edge_focused_abstracts import NoisyNewtonSampler
from test_functions import test_functions
from test_functions.max_normer import MaxNormer

def plot_edge_points(function, n_initial_samples, n_newton_points, n_steps, resolution, show, save, save_path, seed, noise_stds, opacity, img_type, noise_function):
    tf = MaxNormer(test_functions[function]())
    if tf.x_dim != 2:
        return
    
    ns = NoisyNewtonSampler(tf, n_steps=n_steps, n_newton_points=n_newton_points, n_sampled_points=n_initial_samples,
                            normalize_inputs=True, seed=seed, device='cpu', noise_stds=noise_stds, noise_function=noise_function)

    ax = plt.subplot()
    grid = make_grid(resolution=resolution)
    plot_surrogate(ns.surrogate, grid, resolution, ax, (0, 1))

    sampled_points = ns.sample_points().detach().numpy()

    alpha = opacity if (0 < opacity and opacity <= 1) else 0.3 + 0.7 / (1 + sampled_points.shape[0] // 100)
    ax.scatter(sampled_points[:, 0], sampled_points[:, 1], c='red', label='Sampled Points', alpha=alpha)

    ax.set_title(f'Points Sampled on Surrogate of {tf.name}')
    ax.legend()

    if save:
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        plt.savefig(f'{save_path}/{tf.name}_edge_points.{img_type}')
    if show:
        plt.show()
    else:
        plt.clf()

if __name__ == '__main__':
    import argparse

    functions_2d = [tf_name for tf_name, tf_obj in test_functions.items() if tf_obj.dim == 2]

    parser = argparse.ArgumentParser()
    parser.add_argument("--test_functions", nargs='*', default=['LSQ_Function'], choices=['*', *functions_2d],
                        help="Indicates what test function(s) to show, * indicates all")
    # arguments handling saving and showing
    parser.add_argument("--save", action="store_true", help="Flag indicating whether plotted results should be saved")
    parser.add_argument("--image_type", default='png', help="Type of image to save the plot as (png, jpg, pdf...)")
    parser.add_argument("--save_path", default='plots/edge_finding', help="Where to save the plots if they are to be saved")
    parser.add_argument("--dont_show", action="store_true", help="Flag indicating plots should not be shown")
    # possible parameters to pass to the method
    parser.add_argument("--n_initial_samples", default=10, type=int, help="Number of points the surrogate will be given when constructed")
    parser.add_argument("--n_edge_samples", default=1000, type=int, help="Number of points we apply Newtons Method to")
    parser.add_argument("--n_steps", default=5, type=int, help="Number of steps the newton method will be given")
    parser.add_argument("--resolution", default=50, type=int, help="Resolution of the plot made, a grid of resolution by resolution points is used")
    parser.add_argument("--noise_stds", default=0, type=float, help="Magnitude of noise applied to the sampled points")
    parser.add_argument("--opacity", default=-1, type=float, help="Opacity of the plotted sampled points, automatically scaled if no valid value is provided")
    parser.add_argument("--noise_type", default='noise_vector', choices=['noise_vector', 'noise_vector_normalised'],
                        help="The type of noise to to add to the sampled points")
    parser.add_argument("--seed", default=2024, type=int, help="Seed used by the method")
    args = parser.parse_args()

    # checking validaty of the given arguments
    if (not args.save) and (args.dont_show):
        raise Exception('Both --save is False and --dont_show is True')


    functions = functions_2d if '*' in args.test_functions else args.test_functions
    for function in functions:
        plot_edge_points(function, save=args.save, save_path=args.save_path, show=(not args.dont_show), n_initial_samples=args.n_initial_samples,
                         n_newton_points=args.n_edge_samples, n_steps=args.n_steps, resolution=args.resolution, noise_stds=args.noise_stds,
                         opacity=args.opacity, noise_function=args.noise_type, img_type=args.image_type, seed=args.seed)