"""Simple, readable Particle Swarm Optimization (PSO) in pure Python."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import inf, isfinite
from random import Random

CostFunction = Callable[[Sequence[float]], float]
Bounds = Sequence[tuple[float, float]]


@dataclass(frozen=True)
class PSOResult:
    """Result returned by a PSO optimization run."""

    best_position: list[float]  # best position found by the swarm
    best_cost: float  # lowest cost value found by the swarm
    cost_history: list[float]  # best global cost recorded at each iteration


class Particle:
    """Single candidate solution moving through the search space."""

    def __init__(
        self,
        bounds: Bounds,
        x0: Sequence[float] | None = None,
        rng: Random | None = None,
    ) -> None:
        self.rng: Random = rng if rng is not None else Random()  # random number generator
        self.num_dimensions: int = len(bounds)  # number of search dimensions
        self.position: list[float] = []  # current particle position
        self.velocity: list[float] = []  # current particle velocity
        self.best_position: list[float] = []  # best individual position
        self.best_cost: float = inf  # best individual cost
        self.cost: float = inf  # current individual cost

        # initialize position and velocity within search bounds
        for i in range(self.num_dimensions):
            # determine the search domain bounds
            low, high = bounds[i]
            span = high - low

            # seed with initial location if provided, otherwise sample uniformly
            pos = float(x0[i]) if x0 is not None else self.rng.uniform(low, high)

            # scale initial velocity to 10% of the search domain
            vel = self.rng.uniform(-0.1 * span, 0.1 * span)

            self.position.append(pos)
            self.velocity.append(vel)

    # evaluate current fitness
    def evaluate(self, cost_func: CostFunction) -> None:
        self.cost = cost_func(self.position)

        # check to see if the current position is an individual best
        if self.cost < self.best_cost:
            self.best_position = self.position.copy()
            self.best_cost = self.cost

    # update particle velocity
    def update_velocity(
        self,
        global_best_position: Sequence[float],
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

            vel_cognitive = 0.0
            if self.best_position:
                vel_cognitive = c1 * r1 * (self.best_position[i] - self.position[i])

            vel_social = 0.0
            if global_best_position:
                vel_social = c2 * r2 * (global_best_position[i] - self.position[i])

            self.velocity[i] = w * self.velocity[i] + vel_cognitive + vel_social

    # update particle position using current velocity
    def update_position(self, bounds: Bounds) -> None:
        for i in range(self.num_dimensions):
            low, high = bounds[i]
            self.position[i] += self.velocity[i]

            # clamp to maximum position and zero out velocity on a boundary hit
            if self.position[i] > high:
                self.position[i] = high
                self.velocity[i] = 0.0

            # clamp to minimum position and zero out velocity on a boundary hit
            elif self.position[i] < low:
                self.position[i] = low
                self.velocity[i] = 0.0


def minimize(
    cost_func: CostFunction,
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
    """Minimize a cost function over bounded search space using Particle Swarm Optimization."""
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

    global_best_cost: float = inf  # best cost for group
    global_best_position: list[float] = []  # best position for group
    cost_history: list[float] = []  # best global cost at each iteration

    # establish the swarm (seed first particle with x0 if provided)
    swarm: list[Particle] = [
        Particle(bounds, x0=x0 if idx == 0 else None, rng=rng) for idx in range(num_particles)
    ]

    # begin optimization loop
    for iteration in range(maxiter):
        # cycle through particles in swarm and evaluate fitness
        for particle in swarm:
            particle.evaluate(cost_func)

            # determine if current particle is the best (globally)
            if particle.cost < global_best_cost:
                global_best_position = particle.position.copy()
                global_best_cost = float(particle.cost)

        # record best global cost for this iteration
        cost_history.append(global_best_cost)

        if verbose:
            print(f"iter: {iteration:>4d}, best solution: {global_best_cost:10.6f}")

        # cycle through swarm and update velocities and positions (skip on final iteration)
        if iteration < maxiter - 1:
            for particle in swarm:
                particle.update_velocity(global_best_position, w=w, c1=c1, c2=c2)
                particle.update_position(bounds)

    # print final results
    if verbose:
        print("\nFINAL SOLUTION:")
        print(f"   > {global_best_position}")
        print(f"   > {global_best_cost}\n")

    return PSOResult(
        best_position=global_best_position,
        best_cost=global_best_cost,
        cost_history=cost_history,
    )
