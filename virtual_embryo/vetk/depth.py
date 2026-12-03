"""Sequencing depth of MERFISH stages, and binomial thinning to a chosen depth.

    python -m vetk.depth data/T2/*.h5ad          # median counts per cell of each stage

Why it matters: the released MERFISH stages differ several-fold in counts per cell, and the expression panel is
log1p(1e4 * counts / total). At low depth most genes are zero in most cells, so two stages' log1p profiles
differ in sparsity even where the biology does not. mmd_u and the variogram read that as a distribution shift,
and DE tests read it as down-regulation of moderately expressed genes. A prediction built from a deep stage for
a shallow target (or the reverse) loses points on metrics that have nothing to do with its biology.

``thin`` downsamples each cell's raw counts (``layers['counts']``) binomially, which is exactly what sequencing
the same cells less deeply would produce, then renormalises to log1p(1e4 * c / total).
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy import sparse

TARGET_SUM = 1e4  # X: released stages are log1p(1e4 * counts / total counts)


def counts(a):
    if "counts" not in a.layers:
        raise ValueError("no layers['counts']: depth needs raw counts (the T2/T3 MERFISH stages carry them)")
    C = a.layers["counts"]
    return C.tocsr() if sparse.issparse(C) else sparse.csr_matrix(np.asarray(C))


def per_cell(a) -> np.ndarray:
    return np.asarray(counts(a).sum(1)).ravel()


def lognorm(C: sparse.csr_matrix) -> sparse.csr_matrix:
    tot = np.asarray(C.sum(1)).ravel()
    scale = np.divide(TARGET_SUM, tot, out=np.zeros_like(tot, dtype=float), where=tot > 0)
    X = sparse.diags(scale) @ C.astype(np.float64)
    X.data = np.log1p(X.data)
    return X.astype(np.float32).tocsr()


def thin(a, fraction: float | None = None, target_median: float | None = None, seed: int = 0):
    """Copy of ``a`` with counts kept with probability ``fraction`` (or the fraction that brings the median
    counts per cell to ``target_median``); X recomputed from the thinned counts."""
    C = counts(a)
    if fraction is None:
        fraction = float(target_median) / float(np.median(per_cell(a)))
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction {fraction:.3f} outside (0, 1]: thinning cannot add depth")
    rng = np.random.default_rng(seed)
    C = C.copy()
    C.data = rng.binomial(C.data.astype(np.int64), fraction).astype(np.float32)
    C.eliminate_zeros()
    b = a.copy()
    b.layers["counts"] = C
    b.X = lognorm(C)
    return b


def main(argv=None):
    import anndata as ad
    ap = argparse.ArgumentParser(description="Median, 10th and 90th percentile counts per cell of each file")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    print(f"{'file':40s} {'cells':>7s} {'p10':>7s} {'median':>7s} {'p90':>7s} {'genes>0 median':>15s}")
    for f in a.files:
        x = ad.read_h5ad(f)
        d = per_cell(x)
        nz = np.diff(counts(x).indptr)
        print(f"{f[-40:]:40s} {x.n_obs:7d} {np.percentile(d, 10):7.0f} {np.median(d):7.0f} "
              f"{np.percentile(d, 90):7.0f} {np.median(nz):15.0f}")


if __name__ == "__main__":
    main()
