import random
from collections.abc import Sequence

import pytest

import pso
from pso import pso_simple
from pso.cost_functions import sphere


def test_package_exports() -> None:
    assert pso.minimize is pso_simple.minimize
    assert pso.Particle is pso_simple.Particle
    assert pso.PSOResult is pso_simple.PSOResult
    assert pso.cost_functions.sphere is sphere
    assert isinstance(pso.__version__, str)
    assert pso.__version__ != ""


def test_sphere_known_values() -> None:
    assert sphere([0.0, 0.0]) == 0.0
    assert sphere([3.0, -4.0]) == 25.0
    assert sphere([1.0, 2.0, 3.0]) == 14.0


def test_minimize_converges_on_sphere() -> None:
    x0 = [5.0, 5.0]
    bounds = [(-10.0, 10.0), (-10.0, 10.0)]

    # warm-start first particle with x0 while dispersing remaining particles
    result = pso_simple.minimize(
        sphere, bounds, x0=x0, num_particles=15, maxiter=30, seed=42, verbose=False
    )

    assert isinstance(result, pso_simple.PSOResult)
    assert len(result.best_position) == len(x0)
    assert result.best_cost == pytest.approx(sphere(result.best_position))
    assert result.best_cost < sphere(x0)
    assert result.best_cost < 1e-2

    # verify cost_history length, monotonic non-increasing values, and final match
    assert len(result.cost_history) == 30
    assert result.cost_history[-1] == result.best_cost
    assert all(
        result.cost_history[idx] <= result.cost_history[idx - 1]
        for idx in range(1, len(result.cost_history))
    )


def test_minimize_seed_reproducibility() -> None:
    bounds = [(-10.0, 10.0), (-10.0, 10.0)]

    # capture global random state to ensure minimize does not mutate it
    random.seed(1234)
    expected_global_state = random.getstate()

    run_a = pso_simple.minimize(sphere, bounds, num_particles=10, maxiter=15, seed=42)
    assert random.getstate() == expected_global_state

    run_b = pso_simple.minimize(sphere, bounds, num_particles=10, maxiter=15, seed=42)
    run_c = pso_simple.minimize(sphere, bounds, num_particles=10, maxiter=15, seed=99)

    assert run_a == run_b
    assert run_a != run_c


def test_minimize_respects_bounds() -> None:
    bounds = [(1.0, 2.0), (-3.0, -1.5)]

    result = pso_simple.minimize(
        sphere, bounds, num_particles=15, maxiter=30, seed=7, verbose=False
    )

    for value, (low, high) in zip(result.best_position, bounds, strict=True):
        assert low <= value <= high
    assert result.best_cost == pytest.approx(sphere(result.best_position))


def test_minimize_verbose_output(capsys: pytest.CaptureFixture[str]) -> None:
    x0 = [2.0, -2.0]
    bounds = [(-5.0, 5.0), (-5.0, 5.0)]

    pso_simple.minimize(sphere, bounds, x0=x0, num_particles=5, maxiter=3, seed=0, verbose=False)
    assert capsys.readouterr().out == ""

    pso_simple.minimize(sphere, bounds, x0=x0, num_particles=5, maxiter=3, seed=0, verbose=True)
    stdout = capsys.readouterr().out
    assert "iter:    0, best solution:" in stdout
    assert "FINAL SOLUTION:" in stdout


def test_particle_evaluate_and_position_clamping() -> None:
    bounds = [(-5.0, 5.0), (-5.0, 5.0)]
    particle = pso_simple.Particle(bounds, x0=[2.0, -2.0], rng=random.Random(123))
    assert particle.num_dimensions == 2

    # basic evaluation
    particle.evaluate(sphere)
    assert particle.cost == 8.0
    assert particle.best_cost == 8.0
    assert particle.best_position == [2.0, -2.0]

    # moving to a worse position should preserve individual best
    particle.position = [4.0, 4.0]
    particle.evaluate(sphere)
    assert particle.cost == 32.0
    assert particle.best_cost == 8.0
    assert particle.best_position == [2.0, -2.0]

    # interior step should preserve velocity
    particle.position = [0.0, 0.0]
    particle.velocity = [1.5, -2.5]
    particle.update_position(bounds)
    assert particle.position == [1.5, -2.5]
    assert particle.velocity == [1.5, -2.5]

    # boundary hits should clamp position and zero outward velocity
    particle.update_velocity([0.0, 0.0])
    particle.velocity = [100.0, -100.0]
    particle.update_position(bounds)
    assert particle.position == [5.0, -5.0]
    assert particle.velocity == [0.0, 0.0]


def test_velocity_hyperparameters() -> None:
    bounds = [(-10.0, 10.0), (-10.0, 10.0)]
    particle = pso_simple.Particle(bounds, x0=[0.0, 0.0], rng=random.Random(1))
    particle.best_position = [2.0, -2.0]
    global_best_position = [-4.0, 4.0]

    # pure inertia (c1=0, c2=0) scales previous velocity exactly by w
    particle.velocity = [4.0, -6.0]
    particle.update_velocity(global_best_position, w=0.5, c1=0.0, c2=0.0)
    assert particle.velocity == pytest.approx([2.0, -3.0])

    # pure cognitive pull moves toward best_position ([2.0, -2.0])
    particle.velocity = [0.0, 0.0]
    particle.update_velocity(global_best_position, w=0.0, c1=2.0, c2=0.0)
    assert particle.velocity[0] > 0.0
    assert particle.velocity[1] < 0.0

    # pure social pull moves toward global_best_position ([-4.0, 4.0])
    particle.velocity = [0.0, 0.0]
    particle.update_velocity(global_best_position, w=0.0, c1=0.0, c2=2.0)
    assert particle.velocity[0] < 0.0
    assert particle.velocity[1] > 0.0

    # custom hyperparameters forwarded through minimize affect trajectory
    default_run = pso_simple.minimize(sphere, bounds, num_particles=10, maxiter=15, seed=42)
    custom_run = pso_simple.minimize(
        sphere, bounds, num_particles=10, maxiter=15, w=0.7, c1=1.5, c2=1.5, seed=42
    )
    assert custom_run != default_run


def test_minimize_input_validation() -> None:
    valid_bounds = [(-10.0, 10.0), (-10.0, 10.0)]

    # empty, non-finite, or inverted bounds
    with pytest.raises(ValueError, match="at least one"):
        pso_simple.minimize(sphere, [])

    with pytest.raises(ValueError, match="finite"):
        pso_simple.minimize(sphere, [(-float("inf"), 10.0)])

    with pytest.raises(ValueError, match="lower bound"):
        pso_simple.minimize(sphere, [(10.0, -10.0)])

    # mismatched or out-of-bounds x0
    with pytest.raises(ValueError, match="x0 length"):
        pso_simple.minimize(sphere, valid_bounds, x0=[1.0])

    with pytest.raises(ValueError, match="must lie within bounds"):
        pso_simple.minimize(sphere, valid_bounds, x0=[15.0, 0.0])

    # invalid swarm size or iteration count
    with pytest.raises(ValueError, match="num_particles"):
        pso_simple.minimize(sphere, valid_bounds, num_particles=0)

    with pytest.raises(ValueError, match="maxiter"):
        pso_simple.minimize(sphere, valid_bounds, maxiter=0)


def test_minimize_handles_non_finite_costs() -> None:
    bounds = [(-2.0, 2.0)]

    # all non-finite evaluations should complete without crashing
    always_inf = pso_simple.minimize(
        lambda x: float("inf"), bounds, x0=[1.0], num_particles=3, maxiter=4, seed=0
    )
    assert always_inf.best_position == []
    assert always_inf.best_cost == float("inf")
    assert always_inf.cost_history == [float("inf")] * 4

    always_nan = pso_simple.minimize(
        lambda x: float("nan"), bounds, x0=[1.0], num_particles=3, maxiter=3, seed=0
    )
    assert always_nan.best_position == []
    assert always_nan.best_cost == float("inf")
    assert always_nan.cost_history == [float("inf")] * 3

    # particles that start infeasible should still recover once they find a finite region
    def barrier(x: Sequence[float]) -> float:
        return float("inf") if x[0] > 0.0 else x[0] ** 2

    recovered = pso_simple.minimize(barrier, bounds, x0=[1.5], num_particles=6, maxiter=20, seed=0)
    assert len(recovered.best_position) == 1
    assert recovered.best_position[0] <= 0.0
    assert recovered.best_cost == pytest.approx(barrier(recovered.best_position))


def test_particle_update_velocity_without_best_position() -> None:
    bounds = [(-5.0, 5.0), (-5.0, 5.0)]
    particle = pso_simple.Particle(bounds, x0=[0.0, 0.0], rng=random.Random(1))
    particle.velocity = [2.0, -4.0]

    # no personal or global best yet -> pure inertia
    particle.update_velocity([], w=0.5, c1=1.0, c2=2.0)
    assert particle.velocity == pytest.approx([1.0, -2.0])

    # global best known but personal best still unset -> inertia + social pull only
    particle.velocity = [0.0, 0.0]
    particle.update_velocity([4.0, -4.0], w=0.0, c1=1.0, c2=2.0)
    assert particle.velocity[0] > 0.0
    assert particle.velocity[1] < 0.0
