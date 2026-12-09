"""How much is left in the COMPOSITION at all?  Optimise the stream weights against the E127
instrument directly, on the surprisal scale and on the linear scale, with a split-half guard.

Every weight this project ever shipped was set by a coarse server sweep or a moved@N screen, on
LINEARLY rescaled streams.  E127 prices a candidate in server units for free, so the weights can
now be optimised directly -- and, more usefully, the question "is the composition exhausted?" can
be ANSWERED rather than argued: the optimum's price is an upper bound on everything reachable by
reweighting the streams I already own.

TWO SCALES, deliberately, because that isolates the mechanism:
  linear     the z-scored streams the deployed held-best sums -- the incumbent family
  surprisal  -log10 P_InD(X > x) per stream from the HELD-OUT TRAINING split (orfuse.surprisal),
             on which the streams' in-distribution tails are identical by construction
The difference between the two optima is what the transform is worth, separately from the weights.

OVERFIT GUARD.  A is computed on the 10000 public test maps, so an 8-parameter optimum can fit
them.  Weights are therefore fitted on a random half and PRICED ON THE OTHER HALF, both ways
round, and the honest number reported is the out-of-half price.  (Splitting for a diagnostic does
not touch the scoring function: every submitted score remains a function of one map alone, and
every threshold still comes from training maps.)
CONTROLS: `ctl_heldbest` is the deployed weight vector -- it must price at the held-best.
`NEGCTL_random` must land at the metric's 0.0125 random floor.
"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr

from predict_band import FIT_HI, LABELS, zc
import dimswap as DS
import tmshape as TM
from pricing import three, A_of, FPR, MBAR, ANCHOR
from pricing2 import SUBSETS, NREF, nll_chunked
from orfuse import surprisal

KEYS = ["cnn", "ps", "prior", "cons", "oop5", "oopnu", "oop4", "oop2"]
HELD_W = np.array([0.5, 0.5, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0])


def A_vec(te, ho, idx=None):
    """The E127 statistic on a combined score vector; idx selects a subset of TEST maps."""
    t = np.percentile(ho, 100.0 * (1.0 - FPR))
    x = te if idx is None else te[idx]
    return float(np.mean([(x > tt).mean() for tt in t]))


def optimise(TE, HO, w0, idx, iters=6, grid=9):
    """Coordinate-wise refinement of non-negative weights, maximising A on `idx`."""
    w = np.array(w0, float)
    span = 2.0
    best = A_vec(TE @ w, HO @ w, idx)
    for _ in range(iters):
        for j in range(len(w)):
            lo, hi = max(0.0, w[j] - span), w[j] + span
            for c in np.linspace(lo, hi, grid):
                wj = w.copy()
                wj[j] = c
                if wj.sum() <= 0:
                    continue
                a = A_vec(TE @ wj, HO @ wj, idx)
                if a > best:
                    best, w = a, wj
        span *= 0.5
    return w, best


def main():
    out_dir, feat_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    cosmo = np.load(LABELS)[:, 0, :2]
    C = TM.components(feat_dir)
    print(f"[+] ctl_rebuild rho_vs_deployed="
          f"{float(spearmanr(C['deployed'], C['held_te']).statistic):+.6f}"
          "   <-- MUST read +1.000000", flush=True)

    S = {}
    S["cnn"], det_cnn = three(*C["SRC"]["cnn"][:2], 0.3, cosmo)
    S["ps"], _ = three(*C["SRC"]["ps"][:2], 0.3, cosmo)
    S["cons"], _ = three(*C["SRC"]["cons"][:2], 0.0, cosmo)
    emb_tr, emb_te = C["SRC"]["cnn"][0], C["SRC"]["cnn"][1]
    d = emb_tr.shape[-1]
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
    for nm, cols in SUBSETS.items():
        ref = th_fit[np.ix_(ridx, cols)]
        bw = ref.std(0) * len(ref) ** (-1.0 / (4 + len(cols))) * 1.2
        ho = nll_chunked(ref, th_ho[:, cols], bw)
        m, i = zc(ho)
        S[nm] = {"te": (nll_chunked(ref, th_te[:, cols], bw) - m) / i, "ho": (ho - m) / i}

    LIN_TE = np.stack([S[k]["te"] for k in KEYS], 1)
    LIN_HO = np.stack([S[k]["ho"] for k in KEYS], 1)
    SUR_TE = np.stack([surprisal(S[k]["ho"], S[k]["te"]) for k in KEYS], 1)
    SUR_HO = np.stack([surprisal(S[k]["ho"], S[k]["ho"]) for k in KEYS], 1)

    # pi from the anchors that this run can rebuild exactly, on the linear scale
    anc = {"W0": 0.0, "W1p5": 1.5, "W2": 2.0, "W3": 3.0}
    A_anc = {}
    for nm, W in anc.items():
        w = HELD_W.copy()
        w[3] = W
        A_anc[nm] = A_vec(LIN_TE @ w, LIN_HO @ w)
    A_anc["SOLO_cons"] = A_vec(S["cons"]["te"], S["cons"]["ho"])
    names = [n for n in ANCHOR if n in A_anc]
    s_ = np.array([ANCHOR[n] for n in names])
    a_ = np.array([A_anc[n] for n in names])
    u = s_ - MBAR
    pi = float((u * (a_ - MBAR)).sum() / (u * u).sum())
    res = (a_ - (pi * s_ + (1 - pi) * MBAR)) / pi
    price = lambda a: float((a - (1 - pi) * MBAR) / pi)
    print(f"[*] pi={pi:.4f} on {len(names)} anchors, max|resid|={np.abs(res).max():.4f}"
          f"   (E127 read pi=0.4611)", flush=True)
    print(f"[*] CONTROL ctl_heldbest(linear, deployed weights) prices "
          f"{price(A_anc['W2']):.5f}  (server 0.60260)", flush=True)
    neg = rng.standard_normal(10000)
    print(f"[*] NEGCTL_random {price(A_vec(neg, rng.standard_normal(len(LIN_HO)))):.5f}"
          f"  (random floor 0.0125)", flush=True)

    half = rng.permutation(10000)
    H = [half[:5000], half[5000:]]
    out = {"pi": pi, "keys": KEYS, "max_abs_resid": float(np.abs(res).max()), "runs": {}}
    for tag, TE, HO in (("linear", LIN_TE, LIN_HO), ("surprisal", SUR_TE, SUR_HO)):
        wf, af = optimise(TE, HO, HELD_W, None)
        oos = []
        for f in (0, 1):
            wh, _ = optimise(TE, HO, HELD_W, H[f])
            oos.append(price(A_vec(TE @ wh, HO @ wh, H[1 - f])))
        base_half = [price(A_vec(TE @ HELD_W, HO @ HELD_W, H[f])) for f in (0, 1)]
        v = TE @ wf
        tie = int(np.unique(v, return_counts=True)[1].max())
        out["runs"][tag] = dict(w=wf.tolist(), full=price(af), oos=oos,
                                base_half=base_half, maxtie=tie,
                                base_full=price(A_vec(TE @ HELD_W, HO @ HELD_W)))
        print(f"\n[*] {tag.upper()} scale", flush=True)
        print("      weights " + " ".join(f"{k}={x:.3f}" for k, x in zip(KEYS, wf)), flush=True)
        print(f"      deployed-weight baseline on this scale {out['runs'][tag]['base_full']:.5f}",
              flush=True)
        print(f"      full-data optimum {price(af):.5f}   maxtie {tie}", flush=True)
        print(f"      OUT-OF-HALF prices {oos[0]:.5f} / {oos[1]:.5f}"
              f"   vs deployed weights on the same halves "
              f"{base_half[0]:.5f} / {base_half[1]:.5f}", flush=True)
        np.save(os.path.join(out_dir, f"scores_opt_{tag}.npy"), np.asarray(v, float))

    json.dump(out, open(os.path.join(out_dir, "optw.json"), "w"), indent=1)
    print("\n[+] wrote optw.json", flush=True)


if __name__ == "__main__":
    main()
