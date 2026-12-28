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
>>> from pso import pso_simple
```
Next, you need to specify a cost fucntion. I included the sphere function for example purposes, but you'll probably end up using your own.
```py
>>> from pso.cost_functions import sphere
```
Next, let's specify some bounds and an initial starting location:
```py
>>> initial=[5,5]               # initial starting location [x1,x2...]
>>> bounds=[(-10,10),(-10,10)]  # input bounds [(x1_min,x1_max),(x2_min,x2_max)...]
```
Lastly, lets minimize this thing!
```py
>>> pso_simple.minimize(sphere, initial, bounds, num_particles=15, maxiter=30, verbose=True)
```
The output of which should look like this:
```py
iter:    0, best solution:  50.000000
iter:    1, best solution:  42.223116
iter:    2, best solution:  35.733587
iter:    3, best solution:  27.066794
iter:    4, best solution:  17.152653
iter:    5, best solution:  10.194498
iter:    6, best solution:   5.250863
iter:    7, best solution:   1.140561
iter:    8, best solution:   0.499597
iter:    9, best solution:   0.029965
iter:   10, best solution:   0.009456
iter:   11, best solution:   0.002168
iter:   12, best solution:   0.002168
iter:   13, best solution:   0.002168
iter:   14, best solution:   0.000082
iter:   15, best solution:   0.000082
iter:   16, best solution:   0.000082
iter:   17, best solution:   0.000082
iter:   18, best solution:   0.000082
iter:   19, best solution:   0.000082
iter:   20, best solution:   0.000026
iter:   21, best solution:   0.000021
iter:   22, best solution:   0.000017
iter:   23, best solution:   0.000017
iter:   24, best solution:   0.000017
iter:   25, best solution:   0.000005
iter:   26, best solution:   0.000000
iter:   27, best solution:   0.000000
iter:   28, best solution:   0.000000
iter:   29, best solution:   0.000000

FINAL SOLUTION:
   > [5.762235318117204e-05, -0.00025875472324864146]
   > 7.027434238961675e-08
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
