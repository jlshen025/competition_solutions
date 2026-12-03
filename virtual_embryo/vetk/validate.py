"""Check a prediction file against its board's contract before spending an upload.

    python -m vetk.validate --board T2:heart:test_extrap pred.h5ad

Hard errors are what the server rejects or silently scores wrong; warnings are what it accepts but is
probably a mistake. Exit status 1 on any error.

The silent failures this catches (from the challenge's Data page): a raw-count or normalised-but-not-logged
matrix passes every server check and is then scored as if it were log1p-normalised; gene columns in a
different order, or with genes missing, are read positionally against the panel.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
from scipy import sparse

from . import boards

LOG1P_MAX = 12.0  # B: log1p(1e4 * c / total) stays below ~9.3 per cell; above this the matrix is not log1p-normalised
LOG_TARGET_SUM = 1e4  # X: released stages are log1p(1e4 * counts / total counts)


def check(path: str, key: str) -> tuple[list[str], list[str]]:
    import anndata as ad
    b = boards.board(key)
    genes = boards.genes(key)
    err, warn = [], []
    a = ad.read_h5ad(path)
    X = a.X
    if X is None or getattr(X, "ndim", 0) != 2:
        return ["X is not a 2-D matrix"], warn
    data = X.data if sparse.issparse(X) else np.asarray(X)
    if not np.isfinite(data).all():
        err.append("X has NaN or inf")
    if (data < 0).any():
        err.append("X has negative values")
    n = a.n_obs
    if not b["min_cells"] <= n <= b["max_cells"]:
        err.append(f"{n} cells outside the board's [{b['min_cells']}, {b['max_cells']}] (rejected before scoring)")
    have = list(map(str, a.var_names))
    if have != genes:
        missing = [g for g in genes if g not in set(have)]
        extra = len(set(have) - set(genes))
        if missing or extra or len(have) != len(genes):
            err.append(f"var_names differ from the panel: {len(missing)} panel genes missing"
                       f"{' (e.g. ' + ', '.join(missing[:5]) + ')' if missing else ''}, {extra} extra genes")
        else:
            err.append("var_names hold the panel's genes in a different order; reorder to the panel")
    for k in b.get("obs_required", []):
        if k not in a.obs:
            err.append(f"obs['{k}'] is required")
    for k in b.get("obsm_required", []):
        if k not in a.obsm:
            err.append(f"obsm['{k}'] is required")
            continue
        C = np.asarray(a.obsm[k])
        if C.ndim != 2 or C.shape[1] < 3:
            err.append(f"obsm['{k}'] must be n_cells x 3, got {C.shape}")
        elif not np.isfinite(C).all():
            err.append(f"obsm['{k}'] has NaN or inf")
        elif len(np.unique(np.round(C[:, :3], 6), axis=0)) < 0.9 * n:
            warn.append(f"obsm['{k}']: over 10% of cells share a coordinate; nearest-neighbour terms will tie")
    if data.size:
        mx = float(data.max())
        frac_int = float(np.mean(np.equal(np.mod(data[: 100000], 1), 0)))
        if mx > LOG1P_MAX:
            err.append(f"max value {mx:.1f}: looks like counts or linear-scale normalised data, not log1p")
        elif frac_int > 0.95 and mx > 1:
            err.append("non-zero values are almost all integers: looks like raw counts, not log1p")
        if err:
            return err, warn
        dense_rows = X[: min(n, 2000)]
        dense_rows = dense_rows.toarray() if sparse.issparse(dense_rows) else np.asarray(dense_rows)
        tot = np.expm1(dense_rows.astype(np.float64)).sum(1)
        med = float(np.median(tot))
        if key.startswith("T1") and not 0.5 * LOG_TARGET_SUM <= med <= 1.5 * LOG_TARGET_SUM:
            warn.append(f"median expm1 row sum {med:.0f}; whole-transcriptome T1 stages are normalised to "
                        f"{LOG_TARGET_SUM:.0f} per cell")
    return err, warn


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--board", required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    bad = False
    for f in a.files:
        err, warn = check(f, a.board)
        print(f"{f}: {'FAIL' if err else 'ok'}")
        for e in err:
            print(f"  error: {e}")
        for w in warn:
            print(f"  warning: {w}")
        bad |= bool(err)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
