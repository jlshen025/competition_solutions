"""Write a board's floor entry: the reference stage restricted to the panel, within the board's cell limits.

    python -m vetk.floor --board T2:heart:test_extrap --ref data/T2/E9.5.h5ad --out floor.h5ad

The board's floor (copy_last for T1/T2, wt_identity for T3) scores 50 by construction, but on the server's own
10% subsample of the reference; this file holds a different set of cells, so it reads within a point or two of
50 rather than exactly 50 (a full E9.5 copy read 48.9 on the heart validation board). That makes it the quickest
end-to-end check of a pipeline, and a valid first submission. Which stage is the reference of each board is listed on the challenge's Tasks pages.
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy import sparse

from . import boards


def write(path: str, X, key: str, coords=None, seed: int = 0) -> str:
    """Write ``X`` (cells x panel genes, log1p-normalised) as a board-conformant .h5ad, subsampling cells to the
    board's maximum if needed; returns ``path``."""
    import anndata as ad
    b = boards.board(key)
    genes = boards.genes(key)
    X = sparse.csr_matrix(X, dtype=np.float32)
    if X.shape[1] != len(genes):
        raise ValueError(f"X has {X.shape[1]} columns, the {key} panel has {len(genes)}")
    keep = np.arange(X.shape[0])
    if len(keep) > b["max_cells"]:
        keep = np.sort(np.random.default_rng(seed).choice(len(keep), b["max_cells"], replace=False))
    if len(keep) < b["min_cells"]:
        raise ValueError(f"{len(keep)} cells < board minimum {b['min_cells']}")
    out = ad.AnnData(X=X[keep])
    out.obs_names = [f"c{i}" for i in range(len(keep))]
    out.var_names = genes
    if b["needs_coords"]:
        if coords is None:
            raise ValueError(f"{key} needs obsm['spatial_3D']")
        out.obsm["spatial_3D"] = np.asarray(coords, dtype=np.float32)[keep, :3]
    out.write_h5ad(path, compression="gzip")
    return path


def main(argv=None):
    from .score import read
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--board", required=True)
    ap.add_argument("--ref", required=True, help="the board's reference stage (or matched wild type for T3)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    X, C = read(a.ref, boards.genes(a.board))
    print(write(a.out, X, a.board, C, a.seed))


if __name__ == "__main__":
    main()
