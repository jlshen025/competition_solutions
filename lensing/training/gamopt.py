"""Is the remaining gap INSIDE my stream set or OUTSIDE it?  Generalise the weighted sum to a
monotone additive model and price it.

This is the decision the whole run now turns on.  E130 showed ~38% of the OoD maps are invisible
to every stream I own; E135 showed reweighting those same streams is worth +0.022.  Those two
facts leave one question open: is the rest of the gap to the leader reachable by combining what I
already have BETTER, or does it require a stream that sees different physics?

The sharpest cheap test is to widen the combiner just enough to subsume every combination rule
this project has tried, and no further:

    score(x) = sum_k f_k(x_k),    f_k monotone non-decreasing, 4 knots each

A weighted sum is the special case f_k(x) = w_k x (E135).  A fixed surprisal transform is the
special case where f_k is pinned to the in-distribution survival (E132).  So a GAM strictly
contains both, and if it buys little beyond the linear optimum then the composition really is
exhausted and only a NEW stream can move the score -- which redirects every remaining slot and
GPU-hour in the run.

Capacity is kept deliberately low (28 non-negative parameters over 10000 maps) because the
instrument reads the PUBLIC test set and prizes are decided on a private holdout (Gate 2, SPLIT):
a flexible combiner could fit the public OoD mixture and lose on a different one.  The split-half
guard is therefore reported as the headline, not the full-data optimum.

Monotonicity is by construction: f_k is a non-negative combination of clipped ramps whose knots
sit at the stream's own HELD-OUT TRAINING quantiles (p50/p90/p99/p99.9), so no knot and no
coefficient ever sees a test value.  The last ramp is unbounded above, never clamped (E132).
CONTROL: the linear optimum is the GAM's own starting point, so the GAM can never price below it;
what is reported is the EXCESS, and `ctl_linear` must reproduce E135's number.
"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr

from predict_band import FIT_HI, LABELS, zc
import dimswap as DS
import tmshape as TM
from pricing import three, A_of, FPR, MBAR, ANCHOR
from pricing2 import SUBSETS, NREF, nll_chunked
from optw import A_vec, optimise

KEYS = ["cnn", "ps", "prior", "cons", "oop5", "oopnu", "b1"]
HELD_W = np.array([0.5, 0.5, 1.0, 2.0, 0, 0, 0], float)
W0 = np.array([2.0, 2.43, 0.0, 3.17, 0.07, 0.62, 0.64], float)
QK = (50.0, 90.0, 99.0, 99.9)


def ramps(x, knots):
    """Clipped monotone ramp basis; the final segment is unbounded above."""
    out = [np.clip(x, None, knots[0]) - knots[0]]
    for a, b in zip(knots[:-1], knots[1:]):
        out.append(np.clip(x, a, b) - a)
    out.append(np.maximum(x - knots[-1], 0.0))
    return np.stack(out, -1)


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

    TE = np.stack([S[k]["te"] for k in KEYS], 1)
    HO = np.stack([S[k]["ho"] for k in KEYS], 1)

    anc = {}
    for nm, W in (("W0", 0.0), ("W1p5", 1.5), ("W2", 2.0), ("W3", 3.0)):
        w = HELD_W.copy()
        w[3] = W
        anc[nm] = A_vec(TE @ w, HO @ w)
    anc["SOLO_cons"] = A_vec(S["cons"]["te"], S["cons"]["ho"])
    names = [n for n in ANCHOR if n in anc]
    s_ = np.array([ANCHOR[n] for n in names])
    a_ = np.array([anc[n] for n in names])
    u = s_ - MBAR
    pi = float((u * (a_ - MBAR)).sum() / (u * u).sum())
    price = lambda a: float((a - (1 - pi) * MBAR) / pi)
    print(f"[*] pi={pi:.4f}; deployed-weight control {price(anc['W2']):.5f} (server 0.60260)",
          flush=True)

    # ---- monotone additive basis: knots from the HELD-OUT TRAINING split only ----
    B_te, B_ho, knots = [], [], {}
    for j, k in enumerate(KEYS):
        kn = np.percentile(S[k]["ho"], QK)
        kn = np.maximum.accumulate(kn + 1e-9 * np.arange(len(kn)))
        knots[k] = kn.tolist()
        B_te.append(ramps(TE[:, j], kn))
        B_ho.append(ramps(HO[:, j], kn))
    B_te = np.concatenate(B_te, 1)
    B_ho = np.concatenate(B_ho, 1)
    nb = B_te.shape[1] // len(KEYS)
    print(f"[*] GAM basis: {len(KEYS)} streams x {nb} monotone ramps = {B_te.shape[1]} "
          f"non-negative parameters", flush=True)

    def lin_to_gam(w):
        """The linear model expressed in the ramp basis — the GAM's warm start."""
        return np.repeat(np.asarray(w, float), nb)

    # ---- linear reference ----
    lw, la = optimise(TE, HO, W0, None, iters=6, grid=9)
    lin_p = price(la)
    ctl = price(A_vec(B_te @ lin_to_gam(lw), B_ho @ lin_to_gam(lw)))
    print(f"[*] linear optimum {lin_p:.5f}   ctl_linear-in-GAM-basis {ctl:.5f}"
          f"   (must match to ~1e-4)", flush=True)

    gw, ga = optimise(B_te, B_ho, lin_to_gam(lw), None, iters=6, grid=9)
    gam_p = price(ga)
    print(f"[*] GAM full-data optimum {gam_p:.5f}   ({gam_p-lin_p:+.5f} over linear)", flush=True)

    # ---- split-half guard, the headline ----
    lin_g, gam_g = [], []
    for rep in range(5):
        r2 = np.random.default_rng(200 + rep)
        perm = r2.permutation(10000)
        H = [perm[:5000], perm[5000:]]
        for f in (0, 1):
            wl, _ = optimise(TE, HO, W0, H[f], iters=5, grid=9)
            pl = price(A_vec(TE @ wl, HO @ wl, H[1 - f]))
            wg, _ = optimise(B_te, B_ho, lin_to_gam(wl), H[f], iters=5, grid=9)
            pg = price(A_vec(B_te @ wg, B_ho @ wg, H[1 - f]))
            lin_g.append(pl)
            gam_g.append(pg)
    lin_g, gam_g = np.array(lin_g), np.array(gam_g)
    ex = gam_g - lin_g
    print(f"\n[*] OUT-OF-HALF over {len(ex)} pairs: linear {lin_g.mean():.5f}±{lin_g.std():.5f}"
          f"   GAM {gam_g.mean():.5f}±{gam_g.std():.5f}"
          f"   EXCESS {ex.mean():+.5f}±{ex.std():.5f}  (min {ex.min():+.5f})", flush=True)
    v = B_te @ gw
    tie = int(np.unique(v, return_counts=True)[1].max())
    print(f"[*] GAM arm max tie block {tie}", flush=True)
    np.save(os.path.join(out_dir, "scores_gam_opt.npy"), np.asarray(v, float))
    np.save(os.path.join(out_dir, "scores_lin_opt.npy"), np.asarray(TE @ lw, float))
    print("\n[*] VERDICT: an out-of-half excess below ~0.005 means the composition is exhausted "
          "and only a NEW stream can move the score.", flush=True)
    json.dump(dict(pi=pi, keys=KEYS, knots=knots, lin_price=lin_p, gam_price=gam_p,
                   ctl_linear_in_gam_basis=ctl, lin_w=lw.tolist(), gam_w=gw.tolist(),
                   oos_lin_mean=float(lin_g.mean()), oos_gam_mean=float(gam_g.mean()),
                   excess_mean=float(ex.mean()), excess_sd=float(ex.std()),
                   excess_min=float(ex.min()), maxtie=tie),
              open(os.path.join(out_dir, "gamopt.json"), "w"), indent=1)
    print("[+] wrote gamopt.json", flush=True)


if __name__ == "__main__":
    main()
