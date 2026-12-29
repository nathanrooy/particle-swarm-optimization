"""Simple, readable Particle Swarm Optimization (PSO) in pure Python."""

from importlib.metadata import PackageNotFoundError, version

from . import cost_functions, pso_simple
from .pso_simple import Bounds, CostFunction, Particle, PSOResult, minimize

try:
    __version__ = version("pso")
except PackageNotFoundError:
    __version__ = "0.0.0.dev0"

__all__ = [
    "Bounds",
    "CostFunction",
    "PSOResult",
    "Particle",
    "__version__",
    "cost_functions",
    "minimize",
    "pso_simple",
]
