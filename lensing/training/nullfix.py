"""Attack the ONE measured defect in the load-bearing component: a non-Gaussian in-distribution
deep tail, priced at re-optimised weights.

E110 measured the held-out InD excess over the chi2's own Gaussian model at FPR 1e-3: 5.00x for
the deployed CNN chi2, 1.81x for the disagreement, 0.93x for the power spectrum.  E135's
leave-one-out then showed the CNN chi2 and the disagreement are the two streams that CARRY the
detector (-0.063 and -0.066), so the misspecification sits exactly where it matters.  E111 tried
to fix it by cutting the chi2's dimension and was killed on a moved@N screen -- the class of kill
E133/E135 proved unreliable -- and, more importantly, dimension was never the right handle:
shrinking d makes the model SIMPLER, it does not make the residuals Gaussian.

The direct handle is the marginal shape of the features themselves.  `rank` fits a per-feature
rank -> normal map on the TRAINING fit split and applies it to every split, so the per-cosmology
Gaussian is finally fitted to residuals whose marginals are Gaussian by construction.  It is
monotone per feature, so it destroys no information; it only removes skew and heavy marginal
tails, which is the cheapest possible explanation of a 5x deep-tail excess.

Also swept, because both were only ever SCREENED, never priced:
  soft_T   how the 101 per-cosmology Gaussians combine: T->0 is the deployed MIN (an
           extreme-value statistic over 101 draws, so its own InD tail is inflated where the
           metric reads), T=2 is the exact Bayesian marginal (E11 tested this on the retired
           semi-synthetic battery; E112 on moved@N).
  logdet   whether the profiled statistic keeps the volume term (E78, moved@N).

Every arm is priced AT ITS OWN RE-OPTIMISED WEIGHTS, because a base and its operating point are
not separable and judging a variant at the incumbent's weights is biased toward the incumbent.
CONTROL: each axis contains the deployed setting and it must reproduce the baseline optimum.
Tail extrapolation of the rank map is LINEAR IN THE NORMAL SCALE, never clamped (E132).
GATE 1: every CDF, covariance and threshold is fitted on TRAINING maps only.
"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr, norm

from ood import ChiSquareOoD
from predict_band import FIT_HI, LABELS, zc
import dimswap as DS
import tmshape as TM
from pricing import three, A_of, FPR, MBAR, ANCHOR
from pricing2 import SUBSETS, NREF, nll_chunked
from optw import A_vec, optimise

KEYS = ["cnn", "ps", "prior", "cons", "oop5", "oopnu", "b1"]
HELD_W = np.array([0.5, 0.5, 1.0, 2.0, 0, 0, 0], float)
W0 = np.array([2.0, 2.4, 0.0, 3.2, 0.05, 0.62, 0.64], float)


def rank_normal(fit, *arrays):
    """Per-feature rank -> normal map fitted on `fit`, applied to each array.

    Linear extrapolation beyond the training range using the slope of the outermost
    segment, so the map stays strictly monotone and unbounded.
    """
    fit = np.asarray(fit, float)
    n, d = fit.shape
    q = norm.ppf((np.arange(n) + 0.5) / n)
    outs = []
    for A in arrays:
        A = np.asarray(A, float)
        flat = A.reshape(-1, d)
        Z = np.empty_like(flat)
        for j in range(d):
            xs = np.sort(fit[:, j])
            lo_s = (q[1] - q[0]) / max(xs[1] - xs[0], 1e-12)
            hi_s = (q[-1] - q[-2]) / max(xs[-1] - xs[-2], 1e-12)
            v = np.interp(flat[:, j], xs, q)
            below, above = flat[:, j] < xs[0], flat[:, j] > xs[-1]
            v[below] = q[0] + (flat[below, j] - xs[0]) * lo_s
            v[above] = q[-1] + (flat[above, j] - xs[-1]) * hi_s
            Z[:, j] = v
        outs.append(Z.reshape(A.shape))
    return outs


def stream(tr, te, cosmo, shrink, soft_T=0.0, use_logdet=True):
    d = tr.shape[-1]
    det = ChiSquareOoD(shrink=shrink, use_logdet=use_logdet, eig_floor=0.0,
                       soft_T=soft_T).fit(tr[:, :FIT_HI], cosmo)
    f = lambda E: det.score(np.asarray(E).reshape(-1, d), polish=False)
    ho = f(tr[:, FIT_HI:])
    m, i = zc(ho)
    # `det` and `zc` ride along so a caller can PERSIST the fit (jpsave.py).  Additive keys only:
    # every existing caller reads "te"/"ho" by name, so nothing downstream changes.
    return {"te": (f(te) - m) / i, "ho": (ho - m) / i, "det": det, "zc": (m, i)}


def excess_true(v_ho):
    """Held-out InD deep-tail excess over the chi2 model's own expectation, as E110 defines it."""
    x = np.asarray(v_ho, float)
    return float((x > np.percentile(x, 99.0)).mean() / 0.01)


def main():
    out_dir, feat_dir, b1_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)
    cosmo = np.load(LABELS)[:, 0, :2]
    C = TM.components(feat_dir)
    print(f"[+] ctl_rebuild rho_vs_deployed="
          f"{float(spearmanr(C['deployed'], C['held_te']).statistic):+.6f}"
          "   <-- MUST read +1.000000", flush=True)
    emb_tr, emb_te, _ = C["SRC"]["cnn"]
    ps_tr, ps_te, _ = C["SRC"]["ps"]
    dtr, dte, _ = C["SRC"]["cons"]
    d = emb_tr.shape[-1]

    S = {}
    S["cnn"], det_cnn = three(emb_tr, emb_te, 0.3, cosmo)
    S["ps"], _ = three(ps_tr, ps_te, 0.3, cosmo)
    S["cons"], _ = three(dtr, dte, 0.0, cosmo)
    g = lambda X: DS.kde_nll(
        cosmo, cosmo[DS.qmat(det_cnn, np.asarray(X).reshape(-1, d)).argmin(1)])
    p_ho = g(emb_tr[:, FIT_HI:])
    mp, ip = zc(p_ho)
    S["prior"] = {"te": (g(emb_te) - mp) / ip, "ho": (p_ho - mp) / ip}
    TH_tr, TH_te, K7 = C["TH_tr"], C["TH_te"], C["K7"]
    th_tr = np.mean([TH_tr[v] for v in K7], 0)
    th_te = np.mean([TH_te[v] for v in K7], 0)
    NT = th_tr.shape[-1]
    th_fit, th_ho = th_tr[:, :FIT_HI].reshape(-1, NT), th_tr[:, FIT_HI:].reshape(-1, NT)
    rng = np.random.default_rng(0)
    ridx = rng.choice(len(th_fit), size=min(NREF, len(th_fit)), replace=False)
    for nm in ("oop5", "oopnu"):
        cols = SUBSETS[nm]
        ref = th_fit[np.ix_(ridx, cols)]
        bw = ref.std(0) * len(ref) ** (-1.0 / (4 + len(cols))) * 1.2
        ho = nll_chunked(ref, th_ho[:, cols], bw)
        m, i = zc(ho)
        S[nm] = {"te": (nll_chunked(ref, th_te[:, cols], bw) - m) / i, "ho": (ho - m) / i}
    S["b1"], _ = three(np.load(os.path.join(b1_dir, "b1_train_g48x6.npy")),
                       np.load(os.path.join(b1_dir, "b1_test_g48x6.npy")), 0.3, cosmo)

    def mats(over=None):
        S2 = dict(S)
        if over:
            S2.update(over)
        return (np.stack([S2[k]["te"] for k in KEYS], 1),
                np.stack([S2[k]["ho"] for k in KEYS], 1))

    TE0, HO0 = mats()
    anc = {}
    for nm, W in (("W0", 0.0), ("W1p5", 1.5), ("W2", 2.0), ("W3", 3.0)):
        w = HELD_W.copy()
        w[3] = W
        anc[nm] = A_vec(TE0 @ w, HO0 @ w)
    anc["SOLO_cons"] = A_vec(S["cons"]["te"], S["cons"]["ho"])
    names = [n for n in ANCHOR if n in anc]
    s_ = np.array([ANCHOR[n] for n in names])
    a_ = np.array([anc[n] for n in names])
    u = s_ - MBAR
    pi = float((u * (a_ - MBAR)).sum() / (u * u).sum())
    price = lambda a: float((a - (1 - pi) * MBAR) / pi)
    res = (a_ - (pi * s_ + (1 - pi) * MBAR)) / pi
    print(f"[*] pi={pi:.4f} max|resid|={np.abs(res).max():.4f}; deployed-weight control "
          f"{price(anc['W2']):.5f} (server 0.60260); NEGCTL_random "
          f"{price(A_vec(rng.standard_normal(10000), rng.standard_normal(len(HO0)))):.5f}",
          flush=True)

    def opt_price(over=None):
        TE, HO = mats(over)
        bw_, ba_ = None, -1
        for st in (W0, HELD_W):
            w_, a_f = optimise(TE, HO, st, None, iters=6, grid=9)
            if a_f > ba_:
                bw_, ba_ = w_, a_f
        return price(ba_), bw_, TE @ bw_

    base_p, base_w, base_v = opt_price()
    print(f"\n[*] BASELINE optimum {base_p:.5f}  "
          + " ".join(f"{k}={x:.2f}" for k, x in zip(KEYS, base_w)), flush=True)
    print(f"[*] excess_true at p99 (1.0 = the Gaussian model is right): "
          f"cnn {excess_true(S['cnn']['ho']):.2f} · cons {excess_true(S['cons']['ho']):.2f} "
          f"· ps {excess_true(S['ps']['ho']):.2f}", flush=True)

    # ---- rank -> normal Gaussianisation of the feature marginals ----
    eR_tr, eR_te = rank_normal(emb_tr[:, :FIT_HI].reshape(-1, d), emb_tr, emb_te)
    dR_tr, dR_te = rank_normal(dtr[:, :FIT_HI].reshape(-1, dtr.shape[-1]), dtr, dte)
    pR_tr, pR_te = rank_normal(ps_tr[:, :FIT_HI].reshape(-1, ps_tr.shape[-1]), ps_tr, ps_te)
    rk = {"cnn": stream(eR_tr, eR_te, cosmo, 0.3),
          "cons": stream(dR_tr, dR_te, cosmo, 0.0),
          "ps": stream(pR_tr, pR_te, cosmo, 0.3)}
    print(f"[*] after rank->normal, excess_true: cnn {excess_true(rk['cnn']['ho']):.2f} "
          f"· cons {excess_true(rk['cons']['ho']):.2f} · ps {excess_true(rk['ps']['ho']):.2f}",
          flush=True)

    axes = {"rank_gauss": {
        "none": {},
        "cnn": {"cnn": rk["cnn"]},
        "cons": {"cons": rk["cons"]},
        "cnn_cons": {"cnn": rk["cnn"], "cons": rk["cons"]},
        "all3": {"cnn": rk["cnn"], "cons": rk["cons"], "ps": rk["ps"]}}}
    axes["soft_T"] = {f"T{int(t*100):03d}": {"cnn": stream(emb_tr, emb_te, cosmo, 0.3, soft_T=t),
                                             "cons": stream(dtr, dte, cosmo, 0.0, soft_T=t)}
                      for t in (0.0, 0.5, 1.0, 2.0, 4.0)}
    axes["logdet"] = {"on": {}, "off": {
        "cnn": stream(emb_tr, emb_te, cosmo, 0.3, use_logdet=False),
        "cons": stream(dtr, dte, cosmo, 0.0, use_logdet=False)}}

    results = {}
    for axis, arms in axes.items():
        print(f"\n[*] AXIS {axis}", flush=True)
        results[axis] = {}
        for nm, over in arms.items():
            p, w, v = opt_price(over if over else None)
            tie = int(np.unique(v, return_counts=True)[1].max())
            results[axis][nm] = dict(price=p, w=w.tolist(), tie=tie)
            np.save(os.path.join(out_dir, f"scores_{axis}_{nm}.npy"), np.asarray(v, float))
            print(f"      {nm:10s} {p:.5f}  ({p-base_p:+.5f})  tie {tie}   "
                  + " ".join(f"{k}={x:.2f}" for k, x in zip(KEYS, w)), flush=True)

    json.dump(dict(pi=pi, keys=KEYS, base_price=base_p, base_w=base_w.tolist(), axes=results,
                   excess_raw={k: excess_true(S[k]["ho"]) for k in ("cnn", "cons", "ps")},
                   excess_rank={k: excess_true(rk[k]["ho"]) for k in ("cnn", "cons", "ps")},
                   max_abs_resid=float(np.abs(res).max())),
              open(os.path.join(out_dir, "nullfix.json"), "w"), indent=1)
    print("\n[+] wrote nullfix.json", flush=True)


if __name__ == "__main__":
    main()
