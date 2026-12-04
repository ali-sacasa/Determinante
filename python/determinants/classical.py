"""Classical algorithms for the determinant of a square matrix.

Each function computes the same multilinear invariant by a different route,
and the routes have very different costs:

=====================  ==================  ==============================
method                 cost                idea
=====================  ==================  ==============================
``leibniz``            O(n · n!)           sum over the symmetric group
``laplace``            O(n!)               cofactor recursion
``laplace_memo``       O(n · 2^n)          cofactor recursion, memoised
                                           over column subsets
``lu``                 O(n^3)              Gaussian elimination with
                                           partial pivoting
``bareiss``            O(n^3), exact       fraction-free elimination over
                                           an integral domain
=====================  ==================  ==============================
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterator, Sequence

import numpy as np


def _as_square(a) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"expected a square matrix, got shape {a.shape}")
    return a


def permutations_with_sign(n: int) -> Iterator[tuple[tuple[int, ...], int]]:
    """Yield every permutation of ``range(n)`` together with its sign.

    Uses Heap's algorithm: consecutive permutations differ by exactly one
    transposition, so the sign flips at every step and never has to be
    recomputed from scratch.
    """
    perm = list(range(n))
    c = [0] * n
    sign = 1
    yield tuple(perm), sign
    i = 0
    while i < n:
        if c[i] < i:
            j = 0 if i % 2 == 0 else c[i]
            perm[j], perm[i] = perm[i], perm[j]
            sign = -sign
            yield tuple(perm), sign
            c[i] += 1
            i = 0
        else:
            c[i] = 0
            i += 1


def leibniz(a) -> complex:
    r"""Leibniz formula :math:`\det A = \sum_{\sigma\in S_n} \operatorname{sgn}\sigma \prod_i a_{i\sigma(i)}`.

    Equivalently, the full contraction of :math:`A` with the Levi-Civita
    symbol :math:`\varepsilon_{i_1\dots i_n}`.
    """
    a = _as_square(a)
    n = a.shape[0]
    if n == 0:
        return 1
    total = 0
    rows = range(n)
    for perm, sign in permutations_with_sign(n):
        term = sign
        for i in rows:
            term = term * a[i, perm[i]]
        total += term
    return total


def laplace(a) -> complex:
    """Cofactor (Laplace) expansion along the first row, without memoisation."""
    a = _as_square(a)
    n = a.shape[0]
    if n == 0:
        return 1
    if n == 1:
        return a[0, 0]
    if n == 2:
        return a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]
    total = 0
    for j in range(n):
        if a[0, j] == 0:
            continue
        minor = np.delete(a[1:], j, axis=1)
        total += (-1) ** j * a[0, j] * laplace(minor)
    return total


def laplace_memo(a) -> complex:
    """Laplace expansion as dynamic programming over subsets of columns.

    Expanding row by row, the minor that is left after the first ``k`` rows
    depends only on *which* ``k`` columns have been used, not on their order.
    Caching on that set reduces the cost from O(n!) to O(n · 2^n).
    """
    a = _as_square(a)
    n = a.shape[0]
    if n == 0:
        return 1

    @lru_cache(maxsize=None)
    def minor_det(row: int, used: int):
        # determinant of rows row..n-1 restricted to the columns not in `used`
        if row == n:
            return 1
        total = 0
        position = 0  # position of column j among the remaining columns
        for j in range(n):
            if used >> j & 1:
                continue
            if a[row, j] != 0:
                sign = -1 if position % 2 else 1
                total += sign * a[row, j] * minor_det(row + 1, used | (1 << j))
            position += 1
        return total

    return minor_det(0, 0)


def lu(a) -> complex:
    """Gaussian elimination with partial pivoting: det A = (-1)^swaps · Π u_ii."""
    a = _as_square(a).astype(complex if np.iscomplexobj(a) else float, copy=True)
    n = a.shape[0]
    det = 1.0
    for k in range(n):
        p = k + int(np.argmax(np.abs(a[k:, k])))
        if a[p, k] == 0:
            return 0.0 * det
        if p != k:
            a[[k, p]] = a[[p, k]]
            det = -det
        det *= a[k, k]
        a[k + 1:, k:] -= np.outer(a[k + 1:, k] / a[k, k], a[k, k:])
    return det


def bareiss(a: Sequence[Sequence[int]]) -> int:
    """Exact determinant of an integer matrix by Bareiss' fraction-free algorithm.

    Every intermediate entry is itself a minor of ``a`` (Sylvester's identity),
    so all divisions are exact and the numbers never grow beyond Hadamard's
    bound. Works verbatim over any integral domain.
    """
    m = [[int(x) for x in row] for row in a]
    n = len(m)
    if any(len(row) != n for row in m):
        raise ValueError("expected a square matrix")
    sign, prev = 1, 1
    for k in range(n - 1):
        if m[k][k] == 0:
            swap = next((i for i in range(k + 1, n) if m[i][k] != 0), None)
            if swap is None:
                return 0
            m[k], m[swap] = m[swap], m[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                m[i][j] = (m[i][j] * m[k][k] - m[i][k] * m[k][j]) // prev
        prev = m[k][k]
    return sign * m[n - 1][n - 1] if n else 1
