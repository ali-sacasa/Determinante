import itertools
import math

import numpy as np
import pytest

from determinants import (
    LEHMER,
    bareiss,
    circulant,
    fk_determinant_circulant,
    fk_determinant_matrix,
    laplace,
    laplace_memo,
    leibniz,
    lu,
    mahler_measure,
    permutations_with_sign,
)

rng = np.random.default_rng(2026)


def random_complex(n):
    return rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))


# --- the symmetric group -----------------------------------------------------

@pytest.mark.parametrize("n", range(1, 7))
def test_heap_enumerates_symmetric_group_with_correct_signs(n):
    seen = {}
    for perm, sign in permutations_with_sign(n):
        inversions = sum(1 for i, j in itertools.combinations(range(n), 2) if perm[i] > perm[j])
        assert sign == (-1) ** inversions
        seen[perm] = sign
    assert len(seen) == math.factorial(n)


# --- classical algorithms agree ---------------------------------------------

@pytest.mark.parametrize("n", range(1, 8))
def test_all_methods_agree_on_random_complex_matrices(n):
    a = random_complex(n)
    reference = np.linalg.det(a)
    for method in (leibniz, laplace, laplace_memo, lu):
        assert np.isclose(method(a), reference, rtol=1e-9, atol=1e-9), method.__name__


def test_bareiss_is_exact_on_integer_matrices():
    a = rng.integers(-9, 10, size=(9, 9))
    exact = bareiss(a.tolist())
    assert isinstance(exact, int)
    assert exact == int(round(leibniz(a.astype(object))))


def test_bareiss_handles_zero_pivot_and_singular_matrices():
    assert bareiss([[0, 1], [1, 0]]) == -1
    assert bareiss([[1, 2], [2, 4]]) == 0


def test_alternating_multilinear_normalised():
    n = 5
    a = random_complex(n)
    # alternating: swapping two rows flips the sign
    b = a.copy()
    b[[0, 3]] = b[[3, 0]]
    assert np.isclose(laplace_memo(b), -laplace_memo(a))
    # multilinear in the first row
    c = a.copy()
    c[0] *= 2 + 1j
    assert np.isclose(laplace_memo(c), (2 + 1j) * laplace_memo(a))
    # normalised
    assert np.isclose(leibniz(np.eye(n)), 1)


def test_multiplicativity():
    a, b = random_complex(5), random_complex(5)
    assert np.isclose(lu(a @ b), lu(a) * lu(b))


# --- Fuglede–Kadison determinant --------------------------------------------

@pytest.mark.parametrize("n", [1, 3, 8, 50])
def test_fk_in_matrix_algebra_is_normalised_absolute_determinant(n):
    a = random_complex(n)
    assert np.isclose(fk_determinant_matrix(a), abs(np.linalg.det(a)) ** (1 / n))


def test_fk_is_multiplicative_and_star_invariant():
    a, b = random_complex(30), random_complex(30)
    fa, fb = fk_determinant_matrix(a), fk_determinant_matrix(b)
    assert np.isclose(fk_determinant_matrix(a @ b), fa * fb)
    assert np.isclose(fk_determinant_matrix(a.conj().T), fa)


def test_fk_vanishes_on_non_invertibles():
    a = random_complex(6)
    a[:, 0] = a[:, 1]
    assert fk_determinant_matrix(a) == 0.0


def test_circulant_spectrum_is_f_at_roots_of_unity():
    coeffs = [3, -2, 1]
    n = 7
    eig = np.linalg.eigvals(circulant(coeffs, n))
    z = np.exp(2j * np.pi * np.arange(n) / n)
    expected = np.polynomial.polynomial.polyval(z, coeffs)
    # compare as multisets: every expected eigenvalue is matched by a computed one
    distances = np.abs(eig[:, None] - expected[None, :])
    assert np.all(distances.min(axis=0) < 1e-10) and np.all(distances.min(axis=1) < 1e-10)


@pytest.mark.parametrize(
    "coeffs, value",
    [
        ((2, 1), 2.0),          # 2 + z: root -2 outside the disc
        ((1, 2), 2.0),          # 1 + 2z: root -1/2 inside, leading coefficient 2
        ((3, -2, 1), 3.0),      # roots 1 ± i√2, both of modulus √3
    ],
)
def test_jensen_formula(coeffs, value):
    assert mahler_measure(coeffs) == pytest.approx(value)


def test_circulant_fk_converges_exponentially_without_zeros_on_the_circle():
    # f(z) = 3 - 2z + z^2 has no zeros on |z| = 1: log|f| is analytic on the circle
    errors = [abs(fk_determinant_circulant((3, -2, 1), n) - 3.0) for n in (8, 16, 32)]
    assert errors[0] > errors[1] > errors[2]
    assert errors[-1] < 1e-8


def test_circulant_fk_converges_slowly_for_lehmer():
    # Lehmer's polynomial is a Salem polynomial: 8 of its 10 roots lie on the
    # unit circle, so log|f| has logarithmic singularities and the Riemann
    # sums converge slowly and non-monotonically
    target = mahler_measure(LEHMER)
    assert abs(fk_determinant_circulant(LEHMER, 64) - target) > 1e-2
    assert abs(fk_determinant_circulant(LEHMER, 2**16) - target) < 1e-4


def test_lehmer_constant():
    assert mahler_measure(LEHMER) == pytest.approx(1.17628081825991750, rel=1e-12)
