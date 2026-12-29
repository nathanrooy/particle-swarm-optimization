import random

import pytest

from pso import pso_simple
from pso.cost_functions import sphere


def test_sphere_known_values() -> None:
    assert sphere([0.0, 0.0]) == 0.0
    assert sphere([3.0, -4.0]) == 25.0
    assert sphere([1.0, 2.0, 3.0]) == 14.0


def test_minimize_converges_on_sphere() -> None:
    x0 = [5.0, 5.0]
    bounds = [(-10.0, 10.0), (-10.0, 10.0)]

    # warm-start first particle with x0 while dispersing remaining particles
    best_err, best_pos = pso_simple.minimize(
        sphere, bounds, x0=x0, num_particles=15, maxiter=30, seed=42, verbose=False
    )

    assert len(best_pos) == len(x0)
    assert best_err == pytest.approx(sphere(best_pos))
    assert best_err < sphere(x0)
    assert best_err < 1e-2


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

    best_err, best_pos = pso_simple.minimize(
        sphere, bounds, num_particles=15, maxiter=30, seed=7, verbose=False
    )

    for value, (low, high) in zip(best_pos, bounds, strict=True):
        assert low <= value <= high
    assert best_err == pytest.approx(sphere(best_pos))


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
    assert particle.err_i == 8.0
    assert particle.err_best_i == 8.0
    assert particle.pos_best_i == [2.0, -2.0]

    # moving to a worse position should preserve individual best
    particle.position_i = [4.0, 4.0]
    particle.evaluate(sphere)
    assert particle.err_i == 32.0
    assert particle.err_best_i == 8.0
    assert particle.pos_best_i == [2.0, -2.0]

    # interior step should preserve velocity
    particle.position_i = [0.0, 0.0]
    particle.velocity_i = [1.5, -2.5]
    particle.update_position(bounds)
    assert particle.position_i == [1.5, -2.5]
    assert particle.velocity_i == [1.5, -2.5]

    # boundary hits should clamp position and zero outward velocity
    particle.update_velocity([0.0, 0.0])
    particle.velocity_i = [100.0, -100.0]
    particle.update_position(bounds)
    assert particle.position_i == [5.0, -5.0]
    assert particle.velocity_i == [0.0, 0.0]
