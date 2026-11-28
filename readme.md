## Installation

Clone this repository and install the need Python packages as such:

```
pip install -r requirements.txt
```

## Visualisations

# Plot resutls
To plot results call on 'plot_results.py' as follows:

```
py ./visualisation/plot_results.py ARGS
```

Where ARGS provde details on which test functions and algorithms to show, as well as additional options.
To view all options use:
```
py ./visualisation/plot_results.py --help
```

# Plot Edge Finding using Newtons Method
To show what points our sampler finds call on 'plot_results.py' as follows:

```
py ./visualisation/plot_edge_finding.py ARGS
```

This will show a set of points sampled using our sampling method on a surrogate of a given test function.

To view all possible argument options use:
```
py ./visualisation/plot_edge_finding.py --help
```


# Plot Full BO Loop
To show what points our method selects, call on 'plot_results.py' as follows:

```
py ./visualisation/plot_edge_finding.py ARGS
```

This will show a set of know points in black, and the surrogate fitted to those points as a contour plot.
The next N (--stride N) points chosen from this state of the surrogate are shown in red.

To view all possible argument options use:
```
py ./visualisation/plot_edge_finding.py --help
```
