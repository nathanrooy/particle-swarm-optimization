from collections.abc import Sequence


def sphere(x: Sequence[float]) -> float:
    total = 0.0
    for i in range(len(x)):
        total += x[i] ** 2
    return total
