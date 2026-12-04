r"""The Fuglede–Kadison determinant: a determinant for von Neumann algebras.

Let :math:`(M, \tau)` be a finite von Neumann algebra, i.e. one with a
faithful normal tracial state :math:`\tau`. For :math:`a \in M`, Fuglede and
Kadison (1952) defined

.. math::

    \Delta(a) \;=\; \exp\!\Big(\int_0^\infty \log t \; d\mu_{|a|}(t)\Big),

where :math:`\mu_{|a|}` is the spectral measure of :math:`|a| = (a^*a)^{1/2}`
with respect to :math:`\tau`, and :math:`\Delta(a) = 0` when the integral
diverges to :math:`-\infty`. For invertible :math:`a` this reads
:math:`\Delta(a) = \exp \tau(\log|a|)`. It is multiplicative,
:math:`\Delta(ab) = \Delta(a)\Delta(b)`, and satisfies :math:`\Delta(a^*) = \Delta(a)`.

This module makes the definition concrete in two situations.

* :math:`M = M_n(\mathbb{C})` with the *normalised* trace ``tr/n``. Then
  :math:`\Delta(A) = |\det A|^{1/n}`: the classical determinant, rescaled so
  that it no longer sees the dimension.
* :math:`M = L(\mathbb{Z})`, the group von Neumann algebra of the integers.
  Fourier transform identifies it with :math:`L^\infty(S^1)`, and the
  canonical trace with :math:`\int_{S^1} \cdot \; d\theta/2\pi`. An element
  :math:`\sum_k c_k u^k` becomes the Laurent polynomial :math:`f(z) = \sum_k c_k z^k`, and

  .. math::

      \Delta(f) = \exp \int_0^{2\pi} \log|f(e^{i\theta})| \, \frac{d\theta}{2\pi} = M(f),

  the **Mahler measure** of :math:`f` (Jensen's formula). Circulant matrices are
  the finite-dimensional shadows of :math:`L(\mathbb{Z})`: the Fuglede–Kadison
  determinants of the :math:`n \times n` circulants of :math:`f` converge to :math:`M(f)`.

The second example is the doorway to L²-invariants: Fuglede–Kadison
determinants over group von Neumann algebras define L²-torsion, and Mahler
measures appear as their simplest values.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def fk_determinant_matrix(a) -> float:
    r"""Fuglede–Kadison determinant of ``a`` in :math:`M_n(\mathbb{C})` with trace ``tr/n``.

    Computed from the spectral definition, :math:`\exp\big(\tfrac1n \sum_i \log s_i\big)`,
    where :math:`s_i` are the singular values of ``a`` (the spectrum of
    :math:`|a|`). It never forms ``det(a)``, so it does not overflow for large ``n``.
    """
    a = np.asarray(a)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("expected a square matrix")
    s = np.linalg.svd(a, compute_uv=False)
    # singular values at round-off level are zeros of |a|: the spectral
    # integral diverges and the determinant vanishes
    if s.size == 0:
        return 1.0
    if s.min() <= s.max() * a.shape[0] * np.finfo(float).eps:
        return 0.0
    return float(np.exp(np.mean(np.log(s))))


def circulant(coeffs: Sequence[complex], n: int) -> np.ndarray:
    r"""The ``n × n`` circulant matrix of the Laurent polynomial :math:`\sum_k c_k z^k`.

    ``coeffs[k]`` is the coefficient of :math:`z^k` (``k ≥ 0``). This is the image
    of :math:`\sum_k c_k u^k \in \mathbb{C}[\mathbb{Z}]` in the regular
    representation of :math:`\mathbb{Z}/n`.
    """
    c = np.zeros(n, dtype=complex)
    for k, ck in enumerate(coeffs):
        c[k % n] += ck
    idx = (np.arange(n)[:, None] - np.arange(n)[None, :]) % n
    return c[idx]


def fk_determinant_circulant(coeffs: Sequence[complex], n: int) -> float:
    r"""Fuglede–Kadison determinant of the ``n × n`` circulant of ``f`` (normalised trace).

    The circulant is diagonalised by the discrete Fourier transform, with
    eigenvalues :math:`f(\omega^j)`, :math:`\omega = e^{2\pi i/n}`. Hence
    :math:`\Delta = \exp\big(\tfrac1n\sum_j \log|f(\omega^j)|\big)`: a Riemann
    sum for the Mahler measure.
    """
    z = np.exp(2j * np.pi * np.arange(n) / n)
    values = np.polynomial.polynomial.polyval(z, np.asarray(coeffs, dtype=complex))
    mod = np.abs(values)
    if np.any(mod == 0):
        return 0.0
    return float(np.exp(np.mean(np.log(mod))))


def mahler_measure(coeffs: Sequence[complex]) -> float:
    r"""Mahler measure via Jensen's formula: :math:`M(f) = |a_d| \prod_i \max(1, |\alpha_i|)`.

    ``coeffs[k]`` is the coefficient of :math:`z^k`.
    """
    c = np.trim_zeros(np.asarray(coeffs, dtype=complex), "b")
    if c.size == 0:
        return 0.0
    roots = np.polynomial.polynomial.polyroots(c) if c.size > 1 else np.array([])
    return float(abs(c[-1]) * np.prod(np.maximum(1.0, np.abs(roots))))


#: Lehmer's polynomial :math:`z^{10}+z^9-z^7-z^6-z^5-z^4-z^3+z+1`, whose Mahler
#: measure (≈ 1.17628) is the smallest value larger than 1 known. Whether
#: anything smaller exists is Lehmer's problem (1933), still open.
LEHMER = (1, 1, 0, -1, -1, -1, -1, -1, 0, 1, 1)
