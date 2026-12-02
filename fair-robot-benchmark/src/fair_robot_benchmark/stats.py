"""Small, dependency-free statistics for the gate, the board and the judge check."""

from __future__ import annotations

import itertools
import math

Z95 = 1.959963984540054
Z90 = 1.6448536269514722


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes out of n."""
    if n <= 0:
        raise ValueError("an interval needs at least one episode")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def ac_diff(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """Difference p1 - p2 and its variance, Agresti-Caffo style: one success and one failure added to
    each group, so 0/30 and 30/30 still carry uncertainty."""
    p1, p2 = (k1 + 1) / (n1 + 2), (k2 + 1) / (n2 + 2)
    return p1 - p2, p1 * (1 - p1) / (n1 + 2) + p2 * (1 - p2) / (n2 + 2)


def _sign(v: float) -> int:
    return (v > 0) - (v < 0)


def kendall_tau(x: list[float], y: list[float]) -> float:
    """Kendall's tau-a: concordant minus discordant pairs over all pairs. Ties count as neither."""
    n = len(x)
    s = sum(_sign((x[i] - x[j]) * (y[i] - y[j])) for i, j in itertools.combinations(range(n), 2))
    return s / (n * (n - 1) / 2)


def chi2_sf(x: float, df: int) -> float:
    """P(X >= x) for a chi-square with df degrees of freedom (Wilson-Hilferty approximation)."""
    if df <= 0:
        return 1.0
    z = ((x / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    return 0.5 * math.erfc(z / math.sqrt(2))


def binom_tail(k: int, n: int) -> float:
    """P(X >= k) for X ~ Binomial(n, 1/2)."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> float:
    """Agreement between two yes/no raters beyond chance."""
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    chance = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if chance == 1 else (observed - chance) / (1 - chance)
