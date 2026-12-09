"""Combine streams on a common IN-DISTRIBUTION SURPRISAL scale instead of a linear rescale.

WHY, from measurement rather than taste.  E130's label-free overlap decomposition showed that
every stream I own catches almost the same OoD maps -- except the theta-hat-location streams,
where an OR of the held-best with `oopnu` reaches TPR 0.7169 at InD FPR 0.0854 against the
held-best's own 0.6750 at that same FPR (+0.042), and +0.012 at the deeper operating point.
Yet ADDITIVE stacking of the same stream buys nothing (held_oop5_w100 prices 0.6031 vs 0.6051).
The gap between those two facts is the COMBINATION RULE: every fusion this project has ever
shipped sums streams after a LINEAR rescale (median/IQR, or E104's reach match), which cannot
realise an OR.  E112 tested max/log-mean-exp, but on raw-scale streams whose tails differ by up
to 4.7x, so the max simply returned the longest-reaching stream.

The missing ingredient is a scale on which the streams' IN-DISTRIBUTION tails are identical by
construction: the surprisal  s_k(x) = -log10 P_InD(X_k > x),  estimated from the HELD-OUT
TRAINING split only.  On that scale a sum is a Fisher-style combination and a max is exactly the
OR rule E130 priced.  The empirical survival function bottoms out at 1/2424, far short of the
metric's 1e-3 FPR floor, so the upper tail is extrapolated with a log-linear fit above p80 --
which is also what makes the transform smooth enough to preserve deep-tail ranking.

NO-OP CONTROL, and it is exact: the surprisal transform is strictly monotone, so `ctl_sur_held`
(the held-best alone on the surprisal scale) must price IDENTICALLY to the held-best.
NOISE CONTROL, replacing pricing2's broken shuffled twin: `NOISECTL_*` adds matched-variance
Gaussian noise to BOTH the test and the held-out vector, so it degrades honestly.  (A twin built
by permuting a stream's TEST values is NOT a valid control here -- the permuted values are drawn
from a distribution already containing the OoD maps, so it shifts every test score up relative to
the training reference and inflates the price.  Measured: such arms priced up to 0.798.)
GATE 1: every survival function, threshold and scale comes from TRAINING maps only.
"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr

from predict_band import FIT_HI, LABELS, zc
from prior_term import kde_nll
import dimswap as DS
import tmshape as TM
from pricing import three, reach, A_of, FPR, MBAR, ANCHOR
from pricing2 import SUBSETS, NREF, nll_chunked

SP = ("te", "ho")


def surprisal(ho, x, lo=80.0, hi=99.8):
    """-log10 P_InD(X > x), empirical below p80 and log-linearly extrapolated above it.

    The fit is on the HELD-OUT InD split only.  Below p80 the empirical survival is used
    directly (dense there); above it a straight line in (x, log10 survival) is fitted between
    p80 and p99.8 and extended, so the transform stays smooth and strictly increasing far
    beyond the 1/n floor the empirical estimator would hit.
    """
    ho = np.asarray(ho, float)
    n = len(ho)
    a, b = np.percentile(ho, [lo, hi])
    sel = (ho >= a) & (ho <= b)
    xs = np.sort(ho[sel])
    surv = 1.0 - (np.searchsorted(np.sort(ho), xs, side="right") - 0.5) / n
    sl, ic = np.polyfit(xs, np.log10(np.maximum(surv, 1e-12)), 1)
    if sl >= 0:                                   # degenerate tail: fall back to a z-score
        m, i = zc(ho)
        return (np.asarray(x, float) - m) / i
    x = np.asarray(x, float)
    srt = np.sort(ho)
    emp = 1.0 - (np.searchsorted(srt, x, side="right") - 0.5) / n
    # Anchor the extrapolation to the empirical survival AT p80 so the transform is continuous,
    # and work in LOG space above it so it is strictly monotone and UNBOUNDED.  An earlier build
    # clamped the survival at 1e-300, which silently tied the top 623 maps at the cap: A counts
    # exceedances so it cannot see such a tie, but sklearn's roc_curve interpolates across it and
    # the real metric loses the ordering.  Never clamp a score that the deep tail reads.
    surv_a = 1.0 - (np.searchsorted(srt, a, side="right") - 0.5) / n
    hi_s = -np.log10(max(surv_a, 1e-12)) - sl * (x - a)          # sl < 0 => increasing in x
    lo_s = -np.log10(np.maximum(emp, 0.5 / n))
    return np.where(x >= a, hi_s, lo_s)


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

    held = {s: 0.5 * (S["cnn"][s] + S["ps"][s]) + S["prior"][s] + 2.0 * S["cons"][s]
            for s in SP}
    S["held"] = held

    # ---- the surprisal scale, fitted on the held-out InD split only ----
    U = {k: {"ho": surprisal(v["ho"], v["ho"]), "te": surprisal(v["ho"], v["te"])}
         for k, v in S.items()}
    print("[*] surprisal reach (p99.9-p50 on held-out InD): " +
          " · ".join(f"{k} {reach(U[k]['ho']):.2f}" for k in sorted(U)), flush=True)

    arms = {"ctl_sur_held": U["held"],                      # MUST price == the held-best
            "W2": held,
            "W0": {s: 0.5 * (S["cnn"][s] + S["ps"][s]) + S["prior"][s] for s in SP},
            "W1p5": {s: 0.5 * (S["cnn"][s] + S["ps"][s]) + S["prior"][s] + 1.5 * S["cons"][s]
                     for s in SP},
            "W3": {s: 0.5 * (S["cnn"][s] + S["ps"][s]) + S["prior"][s] + 3.0 * S["cons"][s]
                   for s in SP},
            "SOLO_cons": S["cons"]}
    for k in ("oop5", "oopnu", "oop4", "oop2", "cnn", "cons", "ps"):
        for w in (0.25, 0.5, 1.0, 2.0):
            tag = f"{k}_w{int(w*100)}"
            arms[f"sursum_{tag}"] = {s: U["held"][s] + w * U[k][s] for s in SP}
            arms[f"surmax_{tag}"] = {s: np.maximum(U["held"][s], w * U[k][s]) for s in SP}
        for T in (0.25, 1.0):
            arms[f"surlse_{k}_T{int(T*100)}"] = {
                s: T * np.logaddexp(U["held"][s] / T, U[k][s] / T) for s in SP}
    # three-way Fisher combination of the held-best with the two most exclusive streams
    for w in (0.25, 0.5, 1.0):
        arms[f"sursum_nu_cnn_w{int(w*100)}"] = {
            s: U["held"][s] + w * (U["oopnu"][s] + U["cnn"][s]) for s in SP}
    # honest noise control: matched-variance Gaussian added to BOTH splits
    for w in (0.5, 1.0):
        sd = float(np.std(U["held"]["ho"]))
        arms[f"NOISECTL_w{int(w*100)}"] = {
            "te": U["held"]["te"] + w * sd * rng.standard_normal(10000),
            "ho": U["held"]["ho"] + w * sd * rng.standard_normal(len(U["held"]["ho"]))}
    arms["NEGCTL_random"] = {"te": rng.standard_normal(10000),
                             "ho": rng.standard_normal(len(held["ho"]))}

    A = {k: A_of(v, "ho") for k, v in arms.items()}
    names = [n for n in ANCHOR if n in A]
    s_ = np.array([ANCHOR[n] for n in names])
    a_ = np.array([A[n] for n in names])
    u = s_ - MBAR
    pi = float((u * (a_ - MBAR)).sum() / (u * u).sum())
    res = (a_ - (pi * s_ + (1 - pi) * MBAR)) / pi
    print(f"\n[*] pi={pi:.4f} on {len(names)} anchors, max|resid|={np.abs(res).max():.4f}"
          f"   (E127 read pi=0.4611)", flush=True)
    imp = {k: float((A[k] - (1 - pi) * MBAR) / pi) for k in A}
    hb = imp["W2"]
    print(f"[*] CONTROL  ctl_sur_held {imp['ctl_sur_held']:.5f} vs W2 {hb:.5f}  "
          f"-- a monotone transform MUST reproduce it", flush=True)
    # A counts exceedances and is therefore BLIND to ties above the deepest threshold, while
    # sklearn's roc_curve interpolates across them -- so a tied arm is overpriced here.  Report
    # the largest tie block so no arm with one can be shipped by mistake.
    tie = {k: int(np.unique(np.asarray(v["te"], float), return_counts=True)[1].max())
           for k, v in arms.items()}
    print(f"\n{'arm':28s}{'implied':>10s}{'server':>10s}{'vs W2':>9s}{'maxtie':>8s}",
          flush=True)
    for k in sorted(imp, key=lambda n: -imp[n]):
        sv = ANCHOR.get(k)
        print(f"{k:28s}{imp[k]:10.5f}{(f'{sv:.5f}' if sv else '        -'):>10s}"
              f"{imp[k]-hb:+9.5f}{tie[k]:8d}", flush=True)
    for k, v in arms.items():
        np.save(os.path.join(out_dir, f"scores_{k}.npy"), np.asarray(v["te"], float))
    json.dump(dict(pi=pi, A=A, implied=imp, maxtie=tie, max_abs_resid=float(np.abs(res).max())),
              open(os.path.join(out_dir, "orfuse.json"), "w"), indent=1)
    print("\n[+] wrote orfuse.json", flush=True)


if __name__ == "__main__":
    main()
