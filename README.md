# Determinants: from the Levi-Civita symbol to von Neumann algebras

**Sebastián Alí Sacasa Céspedes** — Universidad de Costa Rica

This repository looks at a single invariant from three directions:

1. **An interactive calculator** (`index.html`, Spanish UI). It computes complex determinants by the Levi-Civita contraction and by Laplace expansion, and shows the terms.
2. **A tested Python package** (`python/determinants`). It implements five classical algorithms and compares their costs, from $O(n \cdot n!)$ down to $O(n^3)$.
3. **The Fuglede–Kadison determinant**. In a finite von Neumann algebra the classical determinant no longer exists, and this is what replaces it. Over the group von Neumann algebra of $\mathbb{Z}$ it becomes the Mahler measure of a polynomial.

---

## 1. What a determinant is

$\det$ is the unique alternating multilinear form on $(\mathbb{C}^n)^n$ with $\det(I) = 1$. Equivalently, it describes how $A$ acts on the top exterior power, which is a line:

$$
\Lambda^n A = \det(A)\cdot \mathrm{id}_{\Lambda^n \mathbb{C}^n}, \qquad \Lambda^n \mathbb{C}^n \cong \mathbb{C}.
$$

Since $\Lambda^n$ is a functor, multiplicativity $\det(AB) = \det(A)\det(B)$ comes for free. Every algorithm below computes this same number. They differ only in how much of the structure they exploit.

## 2. Five algorithms for one invariant

| Algorithm | Cost | Idea |
|---|---|---|
| **Leibniz / Levi-Civita** | $O(n \cdot n!)$ | $\det A = \sum_{\sigma \in S_n} \mathrm{sgn}(\sigma) \prod_i a_{i\sigma(i)} = \varepsilon_{i_1 \dots i_n} a_{1 i_1} \cdots a_{n i_n}$. Permutations come from **Heap's algorithm**: consecutive permutations differ by one transposition, so the sign simply alternates. |
| **Laplace** | $O(n!)$ | Cofactor recursion along the first row. |
| **Laplace, memoised** | $O(n \cdot 2^n)$ | After expanding $k$ rows, the remaining minor depends only on the *set* $S$ of columns already used. Caching on $S$ turns the recursion into dynamic programming over subsets. The cache keys are exactly the basis vectors $e_S$ of the exterior algebra. |
| **LU with partial pivoting** | $O(n^3)$ | $PA = LU$ and $\det A = \pm \prod_i u_{ii}$. |
| **Bareiss** | $O(n^3)$, exact | Fraction-free elimination over an integral domain. By Sylvester's identity, every intermediate entry is a minor of $A$, so all divisions are exact. |

<p align="center"><img src="assets/complexity.png" width="640" alt="Runtime of the four floating-point algorithms against matrix size"></p>

## 3. Beyond finite dimensions: the Fuglede–Kadison determinant

On an infinite-dimensional Hilbert space, $\det$ makes no sense: there is no top exterior power, and the trace of the identity is infinite. Fuglede and Kadison (1952) observed that a **finite von Neumann algebra** $(M, \tau)$, one with a faithful normal tracial state, carries enough structure to define a determinant anyway:

$$
\Delta(a) = \exp\Big( \int_0^\infty \log t \ d\mu_{\lvert a \rvert}(t) \Big),
\qquad \text{so } \Delta(a) = \exp \tau(\log \lvert a \rvert) \text{ when } a \text{ is invertible,}
$$

where $\mu_{\lvert a\rvert}$ is the spectral measure of $\lvert a \rvert = (a^\ast a)^{1/2}$ with respect to $\tau$, and $\Delta(a) = 0$ if the integral diverges. It is multiplicative, $\Delta(ab) = \Delta(a)\Delta(b)$, and satisfies $\Delta(a^\ast) = \Delta(a)$.

**In $M_n(\mathbb{C})$** with the *normalised* trace $\mathrm{tr}/n$ this gives $\Delta(A) = \lvert \det A \rvert^{1/n}$. The classical determinant reappears, rescaled so that it no longer depends on the dimension. That is what allows it to survive in a $\mathrm{II}_1$ factor, where dimensions are continuous in the sense of Murray–von Neumann (the same continuity that makes Jones' index theory possible).

**In the group von Neumann algebra $L(\mathbb{Z})$.** The Fourier transform identifies $L(\mathbb{Z})$ with $L^\infty(S^1)$, and the canonical trace with $\int_{S^1} \cdot \ d\theta / 2\pi$. An element $\sum_k c_k u^k$ becomes a Laurent polynomial $f$, and

$$
\Delta(f) = \exp \int_0^{2\pi} \log \lvert f(e^{i\theta}) \rvert \ \frac{d\theta}{2\pi} = M(f) = \lvert a_d \rvert \prod_{i} \max(1, \lvert \alpha_i \rvert),
$$

the **Mahler measure** of $f$, where the last equality is Jensen's formula. More generally, for a nonzero element $p$ of $\mathbb{Z}[\mathbb{Z}^d]$, the Fuglede–Kadison determinant of $p$ in $L(\mathbb{Z}^d)$ is the (multivariable) Mahler measure of $p$. This is how they enter **L²-torsion** (Lück, *L²-Invariants*, 2002).

**Finite-dimensional approximation.** Circulant matrices are the regular representations of $\mathbb{Z}/n$, the finite shadows of $L(\mathbb{Z})$. The eigenvalues of the circulant $C_n(f)$ are $f(\omega^j)$ with $\omega = e^{2\pi i/n}$, so $\Delta(C_n(f))$ is a Riemann sum for $M(f)$. How fast it converges depends on the zeros of $f$:

<p align="center"><img src="assets/fuglede-kadison-mahler.png" width="640" alt="Convergence of circulant Fuglede–Kadison determinants to the Mahler measure"></p>

- $f = 3 - 2z + z^2$ has no zeros on the circle. Then $\log\lvert f \rvert$ is analytic and the error falls exponentially, reaching machine precision by $n = 64$.
- **Lehmer's polynomial** $z^{10}+z^9-z^7-z^6-z^5-z^4-z^3+z+1$ is a Salem polynomial with 8 of its 10 roots on $\lvert z \rvert = 1$. Here $\log\lvert f\rvert$ has logarithmic singularities and convergence is slow and erratic. Its Mahler measure $M \approx 1.17628$ is the smallest value greater than 1 known. Whether anything smaller exists is **Lehmer's problem** (1933), still open.

## 4. Using it

**Calculator.** Open `index.html` in a browser, choose $N$, and enter complex entries such as `1+2i`, `-i` or `3/2`.

**Python package.**

```bash
pip install -e "python[dev]"
pytest python/tests          # 30 tests
python benchmarks/figures.py # regenerates assets/
```

```python
import numpy as np
from determinants import leibniz, laplace_memo, lu, bareiss
from determinants import fk_determinant_matrix, fk_determinant_circulant, mahler_measure, LEHMER

A = np.random.randn(6, 6) + 1j * np.random.randn(6, 6)
leibniz(A), laplace_memo(A), lu(A)          # all equal det A
bareiss([[2, -1, 0], [-1, 2, -1], [0, -1, 2]])   # 4, exactly

fk_determinant_matrix(A)                    # |det A| ** (1/6)
mahler_measure(LEHMER)                      # 1.17628081825991...
fk_determinant_circulant(LEHMER, 2**16)     # → the same, slowly
```

The tests check the defining properties: the sign character of $S_n$, alternation, multilinearity, normalisation, multiplicativity of $\det$ and of $\Delta$, $\Delta(a^\ast) = \Delta(a)$, vanishing on non-invertibles, the spectrum of circulants, Jensen's formula, and both convergence regimes.

## References

- B. Fuglede, R. V. Kadison, *Determinant theory in finite factors*, Ann. of Math. **55** (1952), 520–530.
- W. Lück, *L²-Invariants: Theory and Applications to Geometry and K-Theory*, Springer, 2002.
- E. H. Bareiss, *Sylvester's identity and multistep integer-preserving Gaussian elimination*, Math. Comp. **22** (1968), 565–578.
- D. H. Lehmer, *Factorization of certain cyclotomic functions*, Ann. of Math. **34** (1933), 461–479.
- B. R. Heap, *Permutations by interchanges*, Comput. J. **6** (1963), 293–298.

---

## License and citation

© 2026 Sebastián Alí Sacasa Céspedes. **Free for research, teaching and personal use. Commercial use requires a licence.**

| What | Licence |
|---|---|
| Source code | [PolyForm Noncommercial 1.0.0](LICENSE) |
| Figures and README | [CC BY-NC-ND 4.0](LICENSE-DOCS) |

You may read, run, share and cite this work for any non-commercial purpose, with attribution. Any commercial use needs a separate licence from the author(s), including use inside a company product or service, paid consulting, or redistribution of the written material. See [COMMERCIAL.md](COMMERCIAL.md); enquiries to sebastian.sacasa@ucr.ac.cr.

To cite it, use GitHub's **"Cite this repository"** button, which reads [`CITATION.cff`](CITATION.cff).
