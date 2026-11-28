import sys
import os
project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.append(project_base_dir)

from edge_focused_methods.surrogate import Surrogate

class StateItterator:
    def __init__(self, x_points, y_points, stride=1, n_initial=10):
        assert n_initial <= x_points.shape[0] and x_points.shape[0] == y_points.shape[0]
        self.k, self.stride = n_initial, stride
        self.x_points, self.y_points = x_points, y_points
        self.surrogate: Surrogate = None
        self.i = 0

    def __iter__(self):
        self.surrogate = Surrogate(self.x_points[:self.k], self.y_points[:self.k], True)
        self.i = self.k
        while self.i < self.x_points.shape[0]:
            end = min(self.i + self.stride, self.x_points.shape[0])
            # yield current surrogate and the 'stride' next points that were chosen
            yield (self.surrogate, self.x_points[self.i:end])
            self.surrogate.add_observations(self.x_points[self.i:end], self.y_points[self.i:end])
            self.i += self.stride
        
    def __next__(self):
        raise StopIteration

if __name__ == '__main__':
    from test_functions import test_functions
    from test_functions.max_normer import MaxNormer
    import matplotlib.pyplot as plt
    from utils import *
    import argparse
    import warnings
    import pickle
    
    functions_2d = [tf_name for tf_name, tf_obj in test_functions.items() if tf_obj.dim == 2]
    algorithm_names = [
        'random',
        'noisy_newton'
    ]

    parser = argparse.ArgumentParser()
    parser.add_argument("--test_functions", nargs='*', default=['LSQ_Function'], choices=['*', *functions_2d],
                        help="Indicates what test function(s) to show, * indicates all")
    parser.add_argument("--data_path", default='results', help="Path to the folder holding the data")
    parser.add_argument("--algorithms", nargs='*', default=['noisy_newton'], choices=['*', *algorithm_names],
                        help="Indicates what algorithms to use, * indicates all")
    # arguments handling saving and showing
    parser.add_argument("--save", action="store_true", help="Flag indicating whether plotted results should be saved")
    parser.add_argument("--image_type", default='png', help="Type of image to save the plot as (png, jpg, pdf...)")
    parser.add_argument("--save_path", default='plots/bo_loops', help="Where to save the plots if they are to be saved")
    parser.add_argument("--dont_show", action="store_true", help="Flag indicating plots should not be shown")
    # possible parameters to pass to the method
    parser.add_argument("--make_n_plots", default=-1, type=int, help="Number of plots per (function, algorithm) pair to show at a maximum. -1 will show all available")
    parser.add_argument("--stride", default=10, type=int, help="Number of points that should be added to the surrugate at a time")
    parser.add_argument("--resolution", default=50, type=int, help="Resolution of the plot made, a grid of resulution by resulution points is used")
    args = parser.parse_args()

    # checking validaty of the given arguments
    if not os.path.exists(args.data_path):
        raise Exception(f"--data_path did give an existing path (gave {args.data_path})")
    if (not args.save) and (args.dont_show):
        raise Exception('Both --save is False and --dont_show is True')

    functions = functions_2d if '*' in args.test_functions else args.test_functions
    algorithms = algorithm_names if '*' in args.algorithms else args.algorithms
    plot_limit = float('inf') if args.make_n_plots <= 0 else args.make_n_plots
    for alg in algorithms:
        for function in functions:
            file_path = f'{args.data_path}/{function}/{alg}/dict_0.pickle'
            if not os.path.exists(file_path):
                warnings.warn(f"{function} does not have data.")
                continue
            with open(file_path, 'rb') as f:
                data_dict = pickle.load(f)
            
            tf = MaxNormer(test_functions[function]())
            state_itter = StateItterator(data_dict['x_points'], tf(data_dict['x_points']),
                                         stride=args.stride, n_initial=data_dict['n_initial_samples'])
            for i, (surrogate, chosen) in enumerate(state_itter):
                if i >= plot_limit:
                    break
                ax = plt.subplot()
                grid = make_grid(resolution=args.resolution)
                plot_surrogate(surrogate, grid, args.resolution, ax, (0, 1))
                ax.scatter(surrogate.x_points[:, 0], surrogate.x_points[:, 1], c='black', label='Existing Points')
                ax.scatter(chosen[:, 0], chosen[:, 1], c='red', label='Chosen Points')
                ax.set_title(f'{function} with {state_itter.i + args.stride} Points Chosen')
                ax.legend()
                if args.save:
                    root = f'{args.save_path}/{function}/{alg}'
                    if not os.path.exists(root):
                        os.makedirs(root)
                    plt.savefig(f'{root}/{state_itter.i + args.stride}_points.{args.image_type}')
                if not args.dont_show:
                    plt.show()
                else:
                    plt.clf()