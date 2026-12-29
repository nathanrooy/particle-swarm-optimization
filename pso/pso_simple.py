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
from dataclasses import dataclass
from math import inf, isfinite
from random import Random

# --- MAIN ---------------------------------------------------------------------+

CostFunction = Callable[[Sequence[float]], float]
Bounds = Sequence[tuple[float, float]]


@dataclass(frozen=True)
class PSOResult:
    best_position: list[float]  # best position found by the swarm
    best_cost: float  # lowest cost value found by the swarm
    cost_history: list[float]  # best global cost recorded at each iteration


class Particle:
    def __init__(
        self,
        bounds: Bounds,
        x0: Sequence[float] | None = None,
        rng: Random | None = None,
    ) -> None:
        self.rng: Random = rng if rng is not None else Random()  # random number generator
        self.num_dimensions: int = len(bounds)  # number of search dimensions
        self.position_i: list[float] = []  # particle position
        self.velocity_i: list[float] = []  # particle velocity
        self.pos_best_i: list[float] = []  # best position individual
        self.err_best_i: float = inf  # best error individual
        self.err_i: float = inf  # error individual

        # initialize position and velocity within search bounds
        for i in range(self.num_dimensions):
            # determine the search domain bounds
            low, high = bounds[i]
            span = high - low

            # seed with initial location if provided, otherwise sample uniformly
            pos = float(x0[i]) if x0 is not None else self.rng.uniform(low, high)

            # scale initial velocity to 10% of the search domain
            vel = self.rng.uniform(-0.1 * span, 0.1 * span)

            self.position_i.append(pos)
            self.velocity_i.append(vel)

    # evaluate current fitness
    def evaluate(self, costFunc: CostFunction) -> None:
        self.err_i = costFunc(self.position_i)

        # check to see if the current position is an individual best
        if self.err_i < self.err_best_i:
            self.pos_best_i = self.position_i.copy()
            self.err_best_i = self.err_i

    # update new particle velocity
    def update_velocity(
        self,
        pos_best_g: Sequence[float],
        w: float = 0.5,
        c1: float = 1.0,
        c2: float = 2.0,
    ) -> None:
        # w: inertia weight (how much to weigh the previous velocity)
        # c1: cognitive constant (pull toward individual best position)
        # c2: social constant (pull toward group best position)
        for i in range(self.num_dimensions):
            r1 = self.rng.random()
            r2 = self.rng.random()

            vel_cognitive = c1 * r1 * (self.pos_best_i[i] - self.position_i[i])
            vel_social = c2 * r2 * (pos_best_g[i] - self.position_i[i])
            self.velocity_i[i] = w * self.velocity_i[i] + vel_cognitive + vel_social

    # update the particle position based off new velocity updates
    def update_position(self, bounds: Bounds) -> None:
        for i in range(self.num_dimensions):
            low, high = bounds[i]
            self.position_i[i] = self.position_i[i] + self.velocity_i[i]

            # clamp to maximum position and zero out the velocity on a boundary hit
            if self.position_i[i] > high:
                self.position_i[i] = high
                self.velocity_i[i] = 0.0

            # clamp to minimum position and zero out the velocity on a boundary hit
            elif self.position_i[i] < low:
                self.position_i[i] = low
                self.velocity_i[i] = 0.0


def minimize(
    costFunc: CostFunction,
    bounds: Bounds,
    x0: Sequence[float] | None = None,
    num_particles: int = 15,
    maxiter: int = 30,
    w: float = 0.5,
    c1: float = 1.0,
    c2: float = 2.0,
    seed: int | None = None,
    verbose: bool = False,
) -> PSOResult:
    # validate search bounds existence
    if not bounds:
        raise ValueError("bounds must contain at least one (low, high) pair")

    # validate search bounds are well-formed
    for i, (low, high) in enumerate(bounds):
        if not (isfinite(low) and isfinite(high)):
            raise ValueError(f"bounds[{i}] must contain finite values, got ({low}, {high})")
        if low > high:
            raise ValueError(f"bounds[{i}] lower bound ({low}) must be <= upper bound ({high})")

    # validate the initial guess, if provided
    if x0 is not None:
        if len(x0) != len(bounds):
            raise ValueError(f"x0 length ({len(x0)}) must match bounds length ({len(bounds)})")
        for i, (val, (low, high)) in enumerate(zip(x0, bounds, strict=True)):
            if not (low <= val <= high):
                raise ValueError(f"x0[{i}] ({val}) must lie within bounds[{i}] ([{low}, {high}])")

    # validate the swarm size
    if num_particles < 1:
        raise ValueError(f"num_particles must be >= 1, got {num_particles}")

    # validate the maximum number of iterations
    if maxiter < 1:
        raise ValueError(f"maxiter must be >= 1, got {maxiter}")

    # initialize isolated rng for reproducibility
    rng = Random(seed)

    err_best_g: float = inf  # best error for group
    pos_best_g: list[float] = []  # best position for group
    cost_history: list[float] = []  # best global cost at each iteration

    # establish the swarm (seed first particle with x0 if provided)
    swarm: list[Particle] = []
    for idx in range(num_particles):
        seed_pos = x0 if idx == 0 else None
        swarm.append(Particle(bounds, x0=seed_pos, rng=rng))

    # begin optimization loop
    i = 0
    while i < maxiter:
        # cycle through particles in swarm and evaluate fitness
        for j in range(num_particles):
            swarm[j].evaluate(costFunc)

            # determine if current particle is the best (globally)
            if swarm[j].err_i < err_best_g:
                pos_best_g = list(swarm[j].position_i)
                err_best_g = float(swarm[j].err_i)

        # record best global cost for this iteration
        cost_history.append(err_best_g)

        if verbose:
            print(f"iter: {i:>4d}, best solution: {err_best_g:10.6f}")

        # cycle through swarm and update velocities and position (skip on final iteration)
        if i < maxiter - 1:
            for j in range(num_particles):
                swarm[j].update_velocity(pos_best_g, w=w, c1=c1, c2=c2)
                swarm[j].update_position(bounds)
        i += 1

    # print final results
    if verbose:
        print("\nFINAL SOLUTION:")
        print(f"   > {pos_best_g}")
        print(f"   > {err_best_g}\n")

    return PSOResult(
        best_position=pos_best_g,
        best_cost=err_best_g,
        cost_history=cost_history,
    )


# --- END ----------------------------------------------------------------------+
