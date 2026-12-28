# ------------------------------------------------------------------------------+
#
#   Nathan A. Rooy
#   Simple Particle Swarm Optimization (PSO) with Python
#   Last update: 2018-JAN-26
#   Python 3.6
#
# ------------------------------------------------------------------------------+

# --- IMPORT DEPENDENCIES ------------------------------------------------------+

from collections.abc import Callable, Sequence
from random import random, uniform

# --- MAIN ---------------------------------------------------------------------+

CostFunction = Callable[[Sequence[float]], float]
Bounds = Sequence[tuple[float, float]]

num_dimensions: int = 0


class Particle:
    def __init__(self, x0: Sequence[float]) -> None:
        self.position_i: list[float] = []  # particle position
        self.velocity_i: list[float] = []  # particle velocity
        self.pos_best_i: list[float] = []  # best position individual
        self.err_best_i: float = -1.0  # best error individual
        self.err_i: float = -1.0  # error individual

        for i in range(num_dimensions):
            self.velocity_i.append(uniform(-1, 1))
            self.position_i.append(float(x0[i]))

    # evaluate current fitness
    def evaluate(self, costFunc: CostFunction) -> None:
        self.err_i = costFunc(self.position_i)

        # check to see if the current position is an individual best
        if self.err_i < self.err_best_i or self.err_best_i == -1:
            self.pos_best_i = self.position_i.copy()
            self.err_best_i = self.err_i

    # update new particle velocity
    def update_velocity(self, pos_best_g: Sequence[float]) -> None:
        w = 0.5  # constant inertia weight (how much to weigh the previous velocity)
        c1 = 1.0  # cognitive constant
        c2 = 2.0  # social constant

        for i in range(num_dimensions):
            r1 = random()
            r2 = random()

            vel_cognitive = c1 * r1 * (self.pos_best_i[i] - self.position_i[i])
            vel_social = c2 * r2 * (pos_best_g[i] - self.position_i[i])
            self.velocity_i[i] = w * self.velocity_i[i] + vel_cognitive + vel_social

    # update the particle position based off new velocity updates
    def update_position(self, bounds: Bounds) -> None:
        for i in range(num_dimensions):
            self.position_i[i] = self.position_i[i] + self.velocity_i[i]

            # adjust maximum position if necessary
            if self.position_i[i] > bounds[i][1]:
                self.position_i[i] = bounds[i][1]

            # adjust minimum position if necessary
            if self.position_i[i] < bounds[i][0]:
                self.position_i[i] = bounds[i][0]


def minimize(
    costFunc: CostFunction,
    x0: Sequence[float],
    bounds: Bounds,
    num_particles: int,
    maxiter: int,
    verbose: bool = False,
) -> tuple[float, list[float]]:
    global num_dimensions

    num_dimensions = len(x0)
    err_best_g: float = -1.0  # best error for group
    pos_best_g: list[float] = []  # best position for group

    # establish the swarm
    swarm: list[Particle] = []
    for _ in range(num_particles):
        swarm.append(Particle(x0))

    # begin optimization loop
    i = 0
    while i < maxiter:
        if verbose:
            print(f"iter: {i:>4d}, best solution: {err_best_g:10.6f}")

        # cycle through particles in swarm and evaluate fitness
        for j in range(num_particles):
            swarm[j].evaluate(costFunc)

            # determine if current particle is the best (globally)
            if swarm[j].err_i < err_best_g or err_best_g == -1:
                pos_best_g = list(swarm[j].position_i)
                err_best_g = float(swarm[j].err_i)

        # cycle through swarm and update velocities and position
        for j in range(num_particles):
            swarm[j].update_velocity(pos_best_g)
            swarm[j].update_position(bounds)
        i += 1

    # print final results
    if verbose:
        print("\nFINAL SOLUTION:")
        print(f"   > {pos_best_g}")
        print(f"   > {err_best_g}\n")

    return err_best_g, pos_best_g


# --- END ----------------------------------------------------------------------+
