"""Local headline score of a prediction, following the server's protocol.

    python -m vetk.score --board T2:heart:val_extrap --pred pred.h5ad --target target.h5ad --ref ref.h5ad

Raw metrics come from the organisers' scorer, veckit (https://github.com/aristoteleo/veckit). This adds what
veckit leaves to you: the server's sampling protocol, the floor/ceiling anchors, the T2 neighbourhood metric and
the weighting into one headline (``vetk.headline``).

Protocol, per draw (stated on the challenge's Data and Evaluation pages): the target and the reference are each
subsampled to 10% of their cells; the target sample is split into two disjoint halves, one is the truth and the
other is the ceiling prediction; the floor is the reference stage itself (copy_last, T1/T2) or the matched wild
type (wt_identity, T3). The prediction is not subsampled.

Anchors: ``--anchors published`` uses the floor/ceiling values the panel index publishes for validation boards
(measured on the server's own subsample); ``--anchors local`` measures them on the same draw, which is the only
option on test boards and on a pseudo-target you built from training stages.

The target you supply is data you already have, so the number is a proxy for a held-out stage, not a preview of
it. Different subsamples move the headline by about a point; use ``--draws`` and read the spread.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy import sparse

from . import boards
from . import headline as hl

FRACTION = 0.1  # X: server subsamples every data stage to 10% before scoring
NBR_K = 15  # X: neighborhood_mmd uses the 15 nearest spatial neighbours


def _veckit():
    try:
        from common.core_metrics import de_direction, de_score, mmd_unbiased, severity_slope, variogram_score
        from common.shape_metrics import d2_distance, occupancy_dice, scale_log_ratio
    except ImportError as e:
        raise SystemExit("veckit is required: pip install veckit (or install aristoteleo/veckit from GitHub)") from e
    return {"de_score": de_score, "de_direction": de_direction, "mmd_unbiased": mmd_unbiased,
            "severity_slope": severity_slope, "variogram_score": variogram_score, "d2_distance": d2_distance,
            "occupancy_dice": occupancy_dice, "scale_log_ratio": scale_log_ratio}


def read(path: str, genes: list[str]):
    """(X dense float32 in panel order, coords or None) of an .h5ad file."""
    import anndata as ad
    return matrix(ad.read_h5ad(path), genes)


def matrix(a, genes: list[str]):
    """(X dense float32 in panel order, coords or None) of an AnnData. Genes it lacks are zero columns."""
    pos = {g: i for i, g in enumerate(a.var_names)}
    X = a.X.tocsc() if sparse.issparse(a.X) else sparse.csc_matrix(np.asarray(a.X))
    cols = [pos.get(g, -1) for g in genes]
    keep = [c for c in cols if c >= 0]
    out = np.zeros((a.n_obs, len(genes)), dtype=np.float32)
    out[:, [i for i, c in enumerate(cols) if c >= 0]] = X[:, keep].toarray()
    C = np.asarray(a.obsm["spatial_3D"], dtype=float)[:, :3] if "spatial_3D" in a.obsm else None
    return out, C


def _nbr_profiles(X, C, k=NBR_K):
    from sklearn.neighbors import NearestNeighbors
    _, idx = NearestNeighbors(n_neighbors=k).fit(C).kneighbors(C)
    return X[idx].mean(1)


def metrics(task: str, pX, tX, rX, pC=None, tC=None, seed: int = 0) -> dict:
    """Raw values of every headline metric of ``task``."""
    v = _veckit()
    out = {"de_score": v["de_score"](pX, tX, rX)["score"], "de_direction": v["de_direction"](pX, tX, rX),
           "mmd_u": v["mmd_unbiased"](pX, tX, seed=seed), "variogram": v["variogram_score"](pX, tX, seed=seed)}
    if task == "T3":
        out["severity_slope"] = v["severity_slope"](pX, tX, rX)[0]
    if task == "T2":
        out["d2_shape"] = v["d2_distance"](pC, tC, seed=seed)
        out["occupancy_dice"] = v["occupancy_dice"](pC, tC, seed=seed)[0]
        out["scale_log_ratio"] = v["scale_log_ratio"](pC, tC)
        out["neighborhood_mmd"] = v["mmd_unbiased"](_nbr_profiles(pX, pC), _nbr_profiles(tX, tC), seed=seed)
    return out


def _sub(n, rng):
    return np.sort(rng.choice(n, max(1, round(n * FRACTION)), replace=False))


def run(board: str, pred: str, target: str, ref: str, draws: int = 3, anchors: str = "local", seed: int = 0):
    task = hl.task_of(board)
    genes = boards.genes(board)
    pX, pC = read(pred, genes)
    tX, tC = read(target, genes)
    rX, rC = read(ref, genes)
    pub = boards.board(board).get("anchors") if anchors == "published" else None
    if anchors == "published" and not pub:
        raise SystemExit(f"{board} publishes no anchors (test boards do not); use --anchors local")
    rows = []
    for d in range(draws):
        rng = np.random.default_rng(seed + d)
        ti, ri = _sub(len(tX), rng), _sub(len(rX), rng)
        perm = rng.permutation(len(ti))
        a, b = ti[perm[: len(ti) // 2]], ti[perm[len(ti) // 2:]]
        sel = (lambda C, i: None if C is None else C[i])
        truth = (tX[a], sel(tC, a))
        m = metrics(task, pX, truth[0], rX[ri], pC, truth[1])
        if pub:
            floor = {k: v["floor"] for k, v in pub.items()}
            ceil = {k: v["ceiling"] for k, v in pub.items()}
        else:
            floor = metrics(task, rX[ri], truth[0], rX[ri], sel(rC, ri), truth[1])
            ceil = metrics(task, tX[b], truth[0], rX[ri], sel(tC, b), truth[1])
        s = hl.skills(task, m, floor, ceil)
        rows.append({"draw": d, "headline": hl.headline(task, s), "metrics": m, "skills": s,
                     "floor": floor, "ceiling": ceil})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--board", required=True, help='e.g. "T1:val", "T2:heart:val_extrap", "T3:gata4"')
    ap.add_argument("--pred", required=True)
    ap.add_argument("--target", required=True, help="the stage (or knock-out) the prediction is for")
    ap.add_argument("--ref", required=True, help="preceding stage (T1/T2) or matched wild type (T3)")
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--anchors", choices=["local", "published"], default="local")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", help="write per-draw metrics, skills and anchors here")
    a = ap.parse_args(argv)
    rows = run(a.board, a.pred, a.target, a.ref, a.draws, a.anchors, a.seed)
    for r in rows:
        print(f"draw {r['draw']}: headline {r['headline']:6.2f}  " +
              "  ".join(f"{k} {100 * v:5.1f}" for k, v in r["skills"].items()))
    h = [r["headline"] for r in rows]
    print(f"headline {np.mean(h):.2f} (sd {np.std(h, ddof=1) if len(h) > 1 else 0.0:.2f}, {len(h)} draws)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1, default=float)


if __name__ == "__main__":
    main()
