"""deadcols.py -- the four TRAINING-fitted best9 base columns restored by the 10-07 support fix.

The 10-07 compliant rebuild weighted only the five columns (cnn, cons, b1, filter, coh) that an earlier TEST-fitted
weight optimiser had left non-zero.  To remove that inherited selection, the base can weight ALL nine columns; this
module computes the other four for one batch of maps, each a per-map function with frozen TRAINING constants stored in
best9_model.npz under `dead.*` (written by scripts/e720_deadassets.py from the e719 models):
  ps     min over the 101 training cosmologies of the Gaussian chi2 (+ log det) of the F1 logCl block
  prior  -log KDE density (the 101 training cosmologies, Silverman bandwidth x 1.2) at the cosmology where the CNN
         embedding's chi2 is minimal
  oop5   -log KDE density of the mean K7 ridge estimate of the 5 labels against 6000 TRAINING estimates
  oopnu  the same on the two nuisance labels
each z-scored by its median / IQR on held-out TRAINING realizations.  Nothing here depends on any other map.
"""
import numpy as np

DEAD = ("ps", "prior", "oop5", "oopnu")
K7 = ("ps", "pk", "pdf", "mn", "mom", "scat", "cnn12")
CHUNK = 2000


def present(st):
    return "dead.zc" in st


def _qmat(st, pre, X):
    mu0, sd0 = st[f"{pre}.mu0"], st[f"{pre}.sd0"]
    means, icovs, logdets = st[f"{pre}.means"], st[f"{pre}.icovs"], st[f"{pre}.logdets"]
    z = (np.asarray(X, np.float64) - mu0) / sd0
    out = np.empty((len(z), means.shape[0]))
    for i in range(0, len(z), CHUNK):
        dv = z[i:i + CHUNK, None, :] - means[None]
        out[i:i + CHUNK] = np.einsum("nci,cij,ncj->nc", dv, icovs, dv) + logdets[None]
    return out


def _kde_nll(train_pts, q, bw):
    out = np.empty(len(q))
    for i in range(0, len(q), 1000):
        z = (q[i:i + 1000, None, :] - train_pts[None]) / bw[None, None]
        e = -0.5 * (z ** 2).sum(2)
        m = e.max(1, keepdims=True)
        out[i:i + 1000] = -(m[:, 0] + np.log(np.exp(e - m).sum(1)))
    return out


def columns(st, emb, ps, f2, scat, masks):
    """-> {name: (n,) z-scored column} for the four restored columns."""
    cosmo = st["dead.cosmo"]
    raw = {"ps": f2[..., masks["ps"]], "pk": f2[..., masks["pk"]], "pdf": f2[..., masks["pdf"]],
           "mn": f2[..., masks["mn"]], "mom": f2[..., masks["mom"]], "scat": scat, "cnn12": emb}
    th = []
    for nm in K7:
        W, b, mu, sd = (st[f"dead.ridge.{nm}.{j}"] for j in range(4))
        th.append(((np.asarray(raw[nm], np.float64) - mu) / sd) @ W + b)
    th = np.mean(th, 0)
    col = {"ps": _qmat(st, "dead.ps", ps).min(1),
           "prior": _kde_nll(cosmo, cosmo[_qmat(st, "dead.cnn", emb).argmin(1)], st["dead.prior_bw"])}
    for nm in ("oop5", "oopnu"):
        cols = np.asarray(st[f"dead.{nm}.cols"], int)
        col[nm] = _kde_nll(st[f"dead.{nm}.ref"], th[:, cols], st[f"dead.{nm}.bw"])
    zc = st["dead.zc"]
    return {nm: (col[nm] - zc[i, 0]) / zc[i, 1] for i, nm in enumerate(DEAD)}
