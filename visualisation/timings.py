import pickle
import numpy as np
import matplotlib.pyplot as plt
from utils import *

def show_mean_timings(path):
    all_data = {}
    with open(f'{path}/dict_0.pickle', 'rb') as f:
        data = pickle.load(f)
    for key, value in data['subtimings'].items():
        all_data[key] = value
    
    nr_models = sum([1 for p in os.listdir(path) if 'dict_' in p])
    for i in range(1, nr_models):
        with open(f'{path}/dict_{i}.pickle', 'rb') as f:
            data = pickle.load(f)
        for key in all_data.keys():
            all_data[key] += data['subtimings'][key]
    portion_fac = sum([np.mean(times) for times in all_data.values()]) / 100
    table = [
        ['method', 'mean', 'std', 'portion'],
        *[
            [key, f'{np.mean(all_data[key]):.3g}', f'{np.std(all_data[key]):.3g}', f'{(np.mean(all_data[key]) / portion_fac):.3g}%']
            for key in all_data.keys()]
    ]
    tabulate(table)

def all_tables(path):
    for setting in sorted(os.listdir(path)):
        if setting == 'function.pickle':
            continue
        print(f'{setting}:')
        show_mean_timings(f'{path}/{setting}')

def plot_timings(path, key):
    nr_models = sum([1 for p in os.listdir(path) if 'dict_' in p])
    all_times = []
    for i in range(nr_models):
        with open(f'{path}/dict_{i}.pickle', 'rb') as f:
            data = pickle.load(f)
        all_times.append(data['subtimings'][key])
    all_times = np.array(all_times).transpose()
    mean, std = np.mean(all_times, axis=1), np.std(all_times, axis=1)
    plt.plot(mean)
    plt.fill_between(range(len(mean)), mean - std, mean + std, alpha=0.5)
    plt.show()

if __name__ == '__main__':
    all_tables('timed_results/LSQ_Function')
    #plot_timings('timed_results/LSQ_Function/10_10_32', 'newton_sampler')