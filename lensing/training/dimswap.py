"""E110 -- does cutting the DEPLOYED chi2's dimension lift the metric, and where?

MECHANISM (E70, re-verified by dimsweep_bandhi_s0). The per-cosmology Gaussian null is badly
wrong exactly where the metric reads: held-out InD excess over chi2_d at FPR .001 is 5.75x at
the deployed d=64 and 1.57x at d=8, while a Gaussian-truth control pushed through the identical
pipeline stays ~0.7 at every d. So it is genuine non-Gaussianity of the embedding, not
estimation error, and it scales hard with dimension at fixed n. Mean TPR over FPR [0.001,0.05]
is read at a threshold SET BY that thin InD false-positive population, so shrinking d attacks
the metric's dominant loss term directly -- IF the OoD signal survives the projection. That
trade is the whole question and it has never been priced on the deployed detector.

E96 REDIRECTS WHERE TO APPLY IT, and this is the point of the job. At w=2.0 the DISAGREEMENT
sets the operating point almost alone: the prior weight 0->6 moves ZERO of the top-100 and
deleting the power spectrum moves 3-10. So the dimension that matters is that of the 30-d
disagreement contrast, not only the 64-d CNN embedding -- and the disagreement's own
excess_true has never been measured. Both families are swept here, each with its own no-op
control at full rank.

NO-OP CONTROLS, built in and required. Mahalanobis distance is invariant under any invertible
linear map and the shrinkage target transforms correctly under one, so at FULL RANK each PCA
arm must reproduce the incumbent at rho +1.0000. `ctl_rebuild` additionally checks the
four-component reassembly against the deployed held-best vector on disk. If either fails, the
path is broken and every row below is void.

ALSO BUILDS THE E109 ARM. The CNN-chi2 profile-shape stream reads 0.45247 solo (sub 921791) --
2nd-best solo stream this project has ever read -- yet stacking it at equal tail-reach ties
(921779, 0.59995 vs 0.6026). Cause measured: rho(shape, CNN chi2) = 0.8135, so its solo
strength is INHERITED from the stream it is stacked on. The residual after projecting the
shape stream off the CNN chi2 is the genuinely new part; that is what gets stacked here.

GATE 1. Every fit in this file -- PCA basis, chi2 covariances, z-scale, tail-match reach and
the shape-vs-chi2 regression -- is fitted on TRAINING maps only (fit split 0..231, held-out InD
split 232..255). Nothing reads a test percentile. Matching streams on test quantiles is the
09-06 DQ near-miss and it makes each map's score depend on the other 9,999.
"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr, chi2 as chi2dist

from ood import ChiSquareOoD
from predict_band import LABELS, FIT_HI, zc
from prior_term import kde_nll
from profshape2 import qmat, shape_feats, group_ref, moved, NS, FLOOR
import tmshape as TM

FPR = 0.001


def pca_basis(Xtr, dim):
    """PCA basis from the FIT SPLIT ONLY (realizations 0..FIT_HI). Gate 1."""
    d = Xtr.shape[-1]
    flat = np.asarray(Xtr)[:, :FIT_HI].reshape(-1, d)
    mu = flat.mean(0)
    _, _, Vt = np.linalg.svd(flat - mu, full_matrices=False)
    return mu, Vt[:dim].T


def excess_true(tr, det):
    """E70's statistic: pure Mahalanobis at each held-out map's OWN cosmology, over the
    chi2_d quantile. No minimisation involved -- how wrong the Gaussian null is, alone."""
    d = tr.shape[-1]
    ho = np.asarray(tr)[:, FIT_HI:]
    nc, nr, _ = ho.shape
    tru = np.repeat(np.arange(nc), nr)
    z = (ho.reshape(-1, d) - det.mu0) / det.sd0
    dv = z - det.means[tru]
    q = np.einsum("ni,nij,nj->n", dv, det.icovs[tru], dv)
    return float(np.quantile(q, 1 - FPR)) / float(chi2dist.ppf(1 - FPR, d))


def chi2_stream(tr, te, shrink, cosmo, dim=None):
    """Deployed readout on one feature block, optionally PCA-reduced first.
    Returns (z_test, z_heldout_InD, detector, excess_true)."""
    tr, te = np.asarray(tr, float), np.asarray(te, float)
    if dim is not None and dim < tr.shape[-1]:
        mu, P = pca_basis(tr, dim)
        tr, te = (tr - mu) @ P, (te - mu) @ P
    d = tr.shape[-1]
    det = ChiSquareOoD(shrink=shrink, use_logdet=True, eig_floor=0.0).fit(tr[:, :FIT_HI], cosmo)
    f = lambda E: det.score(np.asarray(E).reshape(-1, d), polish=False)
    ho = f(tr[:, FIT_HI:])
    m, i = zc(ho)
    return (f(te) - m) / i, (ho - m) / i, det, excess_true(tr, det), (tr, te)


def prior_stream(det, tr, te, cosmo):
    """kde_nll of the argmin cosmology -- recomputed from whichever detector is deployed."""
    d = np.asarray(tr).shape[-1]
    g = lambda X: kde_nll(cosmo, cosmo[qmat(det, np.asarray(X).reshape(-1, d)).argmin(1)])
    ho = g(np.asarray(tr)[:, FIT_HI:])
    m, i = zc(ho)
    return (g(te) - m) / i, (ho - m) / i


def shape_stream(det, Xtr, Xte, nbr, nc):
    """The E101/E105 eight-feature profile-shape readout, per-argmin referenced."""
    k = np.asarray(Xtr).shape[-1]
    qf = qmat(det, np.asarray(Xtr)[:, :FIT_HI].reshape(-1, k), False)
    qh = qmat(det, np.asarray(Xtr)[:, FIT_HI:].reshape(-1, k), False)
    qt = qmat(det, np.asarray(Xte).reshape(-1, k), False)
    Sf, jf = shape_feats(qf, nbr)
    Sh, jh = shape_feats(qh, nbr)
    St, jt = shape_feats(qt, nbr)
    mu_g, ic_g = group_ref(Sf, jf, nc)
    sc = lambda S, j: np.einsum("ni,nij,nj->n", S - mu_g[j], ic_g[j], S - mu_g[j])
    ho, te = sc(Sh, jh), sc(St, jt)
    m = float(np.median(ho))
    i = float(max(np.subtract(*np.percentile(ho, [75, 25])), 1e-12))
    return (te - m) / i, (ho - m) / i


def main():
    out_dir, feat_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    cosmo = np.load(LABELS)[:, 0, :2]

    # ---- raw blocks + the deployed vector, straight from the audited tmshape builder ----
    C = TM.components(feat_dir)
    held_te, held_ho, deployed = C["held_te"], C["held_ho"], C["deployed"]
    nbr, nc = C["nbr"], C["nc"]
    emb_tr, emb_te, _ = C["SRC"]["cnn"]
    dtr, dte, _ = C["SRC"]["cons"]
    ps_tr, ps_te, _ = C["SRC"]["ps"]
    r0 = float(spearmanr(deployed, held_te).statistic)
    print(f"[+] ctl_rebuild rho_vs_deployed = {r0:+.6f}   <-- MUST read +1.000000", flush=True)
    print(f"[*] CNN emb d={emb_tr.shape[-1]}   disagreement contrast d={dtr.shape[-1]}",
          flush=True)

    meta = {"rho_ctl_rebuild": r0, "d_cnn": int(emb_tr.shape[-1]),
            "d_cons": int(dtr.shape[-1]), "arms": {}}
    arms = {"ctl_w0": held_te.copy()}

    # ---- the power-spectrum stream is held fixed in every arm ----
    z_ps, z_ps_ho, _, ex_ps, _ = chi2_stream(ps_tr, ps_te, 0.3, cosmo)
    meta["excess_true_ps"] = ex_ps

    # ---- family A: the CNN embedding's dimension (prior term follows the same detector) ----
    print("\n=== family A: CNN chi2 dimension (disagreement held at full rank) ===", flush=True)
    z_cons_full, z_cons_full_ho, det_cons_full, ex_cons_full, _ = chi2_stream(
        dtr, dte, 0.0, cosmo)
    meta["excess_true_cons_full"] = ex_cons_full
    print(f"[*] DISAGREEMENT excess_true at full d={dtr.shape[-1]}: {ex_cons_full:.2f}x "
          f"(CNN d=64 reads 5.75x; Gaussian-truth control ~0.7x)", flush=True)
    for dim in [8, 16, 24, 32, 48, 64]:
        z_c, z_c_ho, det_c, ex, (trP, teP) = chi2_stream(emb_tr, emb_te, 0.3, cosmo, dim)
        z_p, z_p_ho = prior_stream(det_c, trP, teP, cosmo)
        v = 0.5 * (z_c + z_ps) + 1.0 * z_p + 2.0 * z_cons_full
        nm = f"cnnd{dim}"
        arms[nm] = v
        rho = float(spearmanr(v, held_te).statistic)
        mv = [moved(held_te, v, n) for n in NS]
        meta["arms"][nm] = dict(dim=dim, excess_true=ex, rho=rho, moved=mv)
        print(f"[A] d={dim:3d}  excess_true={ex:5.2f}x  rho={rho:+.5f}  moved={mv}", flush=True)

    # ---- family B: the DISAGREEMENT contrast's dimension (E96 says this is the operating
    # point). CNN + prior held at the deployed full rank. ----
    print("\n=== family B: disagreement chi2 dimension (CNN held at full rank) ===", flush=True)
    z_cnn_f, z_cnn_f_ho, det_cnn_f, ex_cnn_f, _ = chi2_stream(emb_tr, emb_te, 0.3, cosmo)
    z_pr_f, z_pr_f_ho = prior_stream(det_cnn_f, emb_tr, emb_te, cosmo)
    meta["excess_true_cnn_full"] = ex_cnn_f
    d_cons = dtr.shape[-1]
    for dim in [5, 8, 12, 16, 20, 25, d_cons]:
        if dim > d_cons:
            continue
        z_k, z_k_ho, det_k, ex, _ = chi2_stream(dtr, dte, 0.0, cosmo, dim)
        v = 0.5 * (z_cnn_f + z_ps) + 1.0 * z_pr_f + 2.0 * z_k
        nm = f"consd{dim}"
        arms[nm] = v
        rho = float(spearmanr(v, held_te).statistic)
        mv = [moved(held_te, v, n) for n in NS]
        meta["arms"][nm] = dict(dim=dim, excess_true=ex, rho=rho, moved=mv)
        print(f"[B] d={dim:3d}  excess_true={ex:5.2f}x  rho={rho:+.5f}  moved={mv}", flush=True)

    # ---- family C: E109, the profile-shape stream residualised against the CNN chi2 ----
    print("\n=== family C: shape stream residualised off the CNN chi2 (E109) ===", flush=True)
    sh_te, sh_ho = shape_stream(det_cnn_f, emb_tr, emb_te, nbr, nc)
    b = float(np.cov(sh_ho, z_cnn_f_ho)[0, 1] / max(np.var(z_cnn_f_ho), 1e-12))
    a = float(np.mean(sh_ho) - b * np.mean(z_cnn_f_ho))
    res_te = sh_te - (a + b * z_cnn_f)
    res_ho = sh_ho - (a + b * z_cnn_f_ho)
    rho_raw = float(spearmanr(sh_te, z_cnn_f).statistic)
    rho_res = float(spearmanr(res_te, z_cnn_f).statistic)
    R_held = TM.reach(held_ho)
    for nm, (t, h) in (("shape_raw", (sh_te, sh_ho)), ("shape_res", (res_te, res_ho))):
        R = TM.reach(h)
        scale = R_held / max(R, 1e-12)
        np.save(os.path.join(out_dir, f"stream_{nm}.npy"), t * scale)
        for w in (0.25, 0.5, 1.0):
            arms[f"{nm}_w{int(w*100)}"] = held_te + w * scale * t
        meta[f"reach_{nm}"] = R
    meta.update(ols_slope=b, rho_shape_vs_cnn_raw=rho_raw, rho_shape_vs_cnn_resid=rho_res)
    print(f"[C] OLS slope on held-out InD = {b:+.4f}; "
          f"rho(shape, cnn chi2) raw {rho_raw:+.4f} -> residual {rho_res:+.4f}", flush=True)
    for nm in ("shape_res_w25", "shape_res_w50", "shape_res_w100"):
        mv = [moved(held_te, arms[nm], n) for n in NS]
        meta["arms"][nm] = dict(rho=float(spearmanr(arms[nm], held_te).statistic), moved=mv)
        print(f"[C] {nm:16s} rho={meta['arms'][nm]['rho']:+.5f} moved={mv}", flush=True)

    # ---- screens ----
    print(f"\n[*] seed floor at N={list(NS)}: {[FLOOR[n] for n in NS]} "
          f"(fixed-checkpoint arms like these have a floor of ~0)", flush=True)
    keep = [k for k in arms if k != "ctl_w0"]
    print("\n=== pairwise moved@250 among candidate arms (E-lesson: screen against EACH "
          "OTHER, not only the incumbent) ===", flush=True)
    print(f"{'':18s}" + "".join(f"{k[:9]:>10s}" for k in keep), flush=True)
    pw = {}
    for x in keep:
        row = [moved(arms[x], arms[y], 250) for y in keep]
        pw[x] = row
        print(f"{x:18s}" + "".join(f"{v:10d}" for v in row), flush=True)
    meta["pairwise_moved250"] = {"order": keep, "rows": pw}

    for k, v in arms.items():
        np.save(os.path.join(out_dir, f"scores_{k}.npy"), np.asarray(v, float))
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    print("\n[+] wrote", len(arms), "arms to", out_dir, flush=True)


if __name__ == "__main__":
    main()
