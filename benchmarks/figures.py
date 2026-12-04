"""Generate the figures in ../assets.

    python benchmarks/figures.py
"""

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from determinants import (  # noqa: E402
    LEHMER,
    fk_determinant_circulant,
    laplace,
    laplace_memo,
    leibniz,
    lu,
    mahler_measure,
)

ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)
rng = np.random.default_rng(0)


def best_time(f, a, repeats=3):
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        f(a)
        best = min(best, time.perf_counter() - t0)
    return best


def complexity_figure():
    methods = {
        "Leibniz / Levi-Civita  $O(n\\cdot n!)$": (leibniz, range(1, 9)),
        "Laplace  $O(n!)$": (laplace, range(1, 10)),
        "Laplace, memoised  $O(n\\,2^n)$": (laplace_memo, range(1, 17)),
        "LU, partial pivoting  $O(n^3)$": (lu, range(1, 65)),
    }
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for label, (f, ns) in methods.items():
        ns = list(ns)
        ts = [best_time(f, rng.normal(size=(n, n))) for n in ns]
        ax.semilogy(ns, ts, marker="o", ms=3, label=label)
    ax.set_xlabel("matrix size $n$")
    ax.set_ylabel("time [s]")
    ax.set_title("One invariant, four algorithms")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS / "complexity.png", dpi=160)


def fuglede_kadison_figure():
    ns = 2 ** np.arange(3, 17)
    smooth = [abs(fk_determinant_circulant((3, -2, 1), n) - 3.0) for n in ns]
    lehmer_target = mahler_measure(LEHMER)
    lehmer = [abs(fk_determinant_circulant(LEHMER, n) - lehmer_target) for n in ns]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.loglog(ns, np.maximum(smooth, 1e-17), marker="o", ms=3,
              label="$f = 3 - 2z + z^2$ (no zeros on $|z|=1$)")
    ax.loglog(ns, lehmer, marker="s", ms=3,
              label="Lehmer's polynomial (8 zeros on $|z|=1$)")
    ax.set_xlabel("circulant size $n$")
    ax.set_ylabel(r"$|\Delta(C_n(f)) - M(f)|$")
    ax.set_title(r"Fuglede–Kadison determinants of circulants $\to$ Mahler measure")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS / "fuglede-kadison-mahler.png", dpi=160)


if __name__ == "__main__":
    complexity_figure()
    fuglede_kadison_figure()
    print("figures written to", ASSETS)
