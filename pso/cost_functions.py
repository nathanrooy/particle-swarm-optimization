"""Benchmark cost functions for Particle Swarm Optimization."""

from collections.abc import Sequence


def sphere(x: Sequence[float]) -> float:
    """Sphere function: f(x) = sum(x_i^2), global minimum 0 at (0, ..., 0)."""
    return sum((xi**2 for xi in x), 0.0)
