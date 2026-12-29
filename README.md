# Particle Swarm Optimization with Python
[![ci](https://img.shields.io/github/actions/workflow/status/nathanrooy/particle-swarm-optimization/ci.yml?branch=master&style=flat-square&label=ci)](https://github.com/nathanrooy/particle-swarm-optimization/actions/workflows/ci.yml)
[![codecov](https://img.shields.io/codecov/c/github/nathanrooy/particle-swarm-optimization?branch=master&style=flat-square)](https://codecov.io/gh/nathanrooy/particle-swarm-optimization)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue?style=flat-square)](https://www.python.org/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json&style=flat-square)](https://github.com/astral-sh/ruff)
[![mypy](https://img.shields.io/badge/type--checked-mypy-blue?style=flat-square)](https://mypy-lang.org/)
[![GitHub license](https://img.shields.io/github/license/nathanrooy/particle-swarm-optimization?style=flat-square)](https://github.com/nathanrooy/particle-swarm-optimization/blob/master/LICENSE)

<a target="_blank" href="https://en.wikipedia.org/wiki/Particle_swarm_optimization">Particle swarm optimization</a> (PSO) is amazing and I created a series of tutorials that cover the topic using Python. The first (pso-simple) is comprised of a bare bones implementation and is useful for anyone new to PSO and looking to get a good understanding of how it works. The tutorial can be found here: https://nathanrooy.github.io/posts/2016-08-17/simple-particle-swarm-optimization-with-python/

The second version (pso-advanced) is still a work in progress...


## Installation
You can either download/clone this repo and use as is, or you can pip install it with the following command:
```sh
pip install git+https://github.com/nathanrooy/particle-swarm-optimization
```

## Usage
### particle swarm optimization - simple
Once you have completed the installation, usage is similar to that of other common optimization frameworks.
```py
>>> import pso
```
Next, you need to specify a cost function. I included the sphere function for example purposes, but you'll probably end up using your own.
```py
>>> from pso.cost_functions import sphere
```
Next, let's specify the search bounds (and optionally an initial starting guess `x0` to seed the first particle):
```py
>>> bounds = [(-10, 10), (-10, 10)]  # input bounds [(x1_min, x1_max), (x2_min, x2_max)...]
```
Lastly, let's minimize this thing!
```py
>>> result = pso.minimize(sphere, bounds, num_particles=15, maxiter=30, seed=42, verbose=True)
```
The output of which should look like this:
```py
iter:    0, best solution:   6.426549
iter:    1, best solution:   1.050913
iter:    2, best solution:   0.819217
iter:    3, best solution:   0.061139
iter:    4, best solution:   0.061139
iter:    5, best solution:   0.061139
iter:    6, best solution:   0.061139
iter:    7, best solution:   0.033814
iter:    8, best solution:   0.012398
iter:    9, best solution:   0.003227
iter:   10, best solution:   0.003227
iter:   11, best solution:   0.003227
iter:   12, best solution:   0.003227
iter:   13, best solution:   0.003227
iter:   14, best solution:   0.003227
iter:   15, best solution:   0.001655
iter:   16, best solution:   0.001211
iter:   17, best solution:   0.001211
iter:   18, best solution:   0.001030
iter:   19, best solution:   0.000216
iter:   20, best solution:   0.000047
iter:   21, best solution:   0.000021
iter:   22, best solution:   0.000019
iter:   23, best solution:   0.000019
iter:   24, best solution:   0.000019
iter:   25, best solution:   0.000014
iter:   26, best solution:   0.000014
iter:   27, best solution:   0.000002
iter:   28, best solution:   0.000002
iter:   29, best solution:   0.000001

FINAL SOLUTION:
   > [0.0007864297595251396, 0.0006095407877888368]
   > 9.900117386450044e-07
```
`pso.minimize` returns a `PSOResult` dataclass with the best position, best cost, and per-iteration convergence history:
```py
>>> result.best_position
[0.0007864297595251396, 0.0006095407877888368]
>>> result.best_cost
9.900117386450044e-07
>>> len(result.cost_history)
30
```

### particle swarm optimization - advanced
(coming soon...)

## Development
Install development dependencies and run the test suite, linter/formatter, and static type checker locally with:
```sh
pip install -e ".[dev]"
pytest
ruff check .
ruff format --check .
mypy pso tests
```
