"""Price the theta-hat-LOCATION family in SERVER UNITS, and ask which OoD population it catches.

E128 measured that the held-best's ROC on the real hidden set is nearly FLAT (TPR 0.571 -> 0.661
over a 50x FPR range), i.e. ~40% of the ~4600 OoD maps look like ordinary in-distribution maps to
every stream deployed.  The natural identity of that blind population is an OoD map that is
ABSORBED into the in-distribution parameter space: if its statistics are all fitted well by some
in-prior (Om, S8, T_AGN, f_0), then the profiled chi2 is small (manifold distance sees nothing)
AND the views agree about theta (the disagreement sees nothing).  The only trace left is WHERE
theta-hat landed -- which the whole pipeline discards (E115): the profiled chi2 keeps only the
residual, the prior term is keyed on the GRID ARGMIN (in-prior by construction, and a function of
(Om,S8) alone), and the K7 disagreement is built in a MEAN-CENTRED contrast basis that subtracts
the consensus theta-hat exactly.

E115 built this stream and E116 killed it on the free out-of-prior proxy plus moved@N -- two
screens E127 has now superseded.  This run re-prices it directly, and adds the measurement E116
could not make: how much OoD the stream catches that the held-best MISSES.

ARMS: consensus theta-hat = the mean over the seven K7 views (exactly what the contrast basis
subtracts).  Typicality = -log KDE density under the theta-hat cloud of in-distribution TRAINING
maps -- the estimator's own distribution, so its bias and noise are folded in.  Subsets: oop2
(Om,S8) · oopnu (T_AGN,f_0) · oop4 (drop the unestimable Delta_z) · oop5.
SHUFFLED twin per stream: the same marginal with the per-map link destroyed; it must price at the
base, else the stream's price is an artefact of its marginal.
GATE 1: every threshold and every KDE reference comes from TRAINING maps only.
"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr

from predict_band import FIT_HI, LABELS, zc
from prior_term import kde_nll
import dimswap as DS
import tmshape as TM
from pricing import three, reach, A_of, FPR, MBAR, ANCHOR

SUBSETS = {"oop2": [0, 1], "oopnu": [2, 3], "oop4": [0, 1, 2, 3], "oop5": [0, 1, 2, 3, 4]}
NREF = 6000
SP = ("te", "ho", "ins")


def nll_chunked(ref, q, bw, chunk=1000):
    return np.concatenate([kde_nll(ref, q[i:i + chunk], bw) for i in range(0, len(q), chunk)])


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
    S["prior"] = {"te": (g(emb_te) - mp) / ip, "ho": (p_ho - mp) / ip,
                  "ins": (g(emb_tr[:, :FIT_HI]) - mp) / ip}

    base = lambda W: {s: 0.5 * (S["cnn"][s] + S["ps"][s]) + S["prior"][s] + W * S["cons"][s]
                      for s in SP}
    held = base(2.0)
    R_held = reach(held["ho"])

    # ---- consensus theta-hat on all three splits ----
    TH_tr, TH_te, K7 = C["TH_tr"], C["TH_te"], C["K7"]
    th_tr = np.mean([TH_tr[v] for v in K7], 0)            # (nc, ns, 5)
    th_te = np.mean([TH_te[v] for v in K7], 0)            # (10000, 5)
    NT = th_tr.shape[-1]
    th_fit = th_tr[:, :FIT_HI].reshape(-1, NT)
    th_ho = th_tr[:, FIT_HI:].reshape(-1, NT)
    rng = np.random.default_rng(0)
    ref_idx = rng.choice(len(th_fit), size=min(NREF, len(th_fit)), replace=False)

    for nm, cols in SUBSETS.items():
        ref = th_fit[np.ix_(ref_idx, cols)]
        bw = ref.std(0) * len(ref) ** (-1.0 / (4 + len(cols))) * 1.2
        ho = nll_chunked(ref, th_ho[:, cols], bw)
        m, i = zc(ho)
        S[nm] = {"te": (nll_chunked(ref, th_te[:, cols], bw) - m) / i,
                 "ho": (ho - m) / i,
                 "ins": (nll_chunked(ref, th_fit[:, cols], bw) - m) / i}
        sh = S[nm]["te"][rng.permutation(10000)]
        S[nm + "_shuf"] = {"te": sh, "ho": S[nm]["ho"], "ins": S[nm]["ins"]}

    R = {k: reach(v["ho"]) for k, v in S.items()}
    sc = {k: R_held / max(R[k], 1e-12) for k in S}
    print("[*] held-out reach: " + " · ".join(f"{k} {R[k]:.2f}" for k in sorted(R)), flush=True)
    for nm in SUBSETS:
        print(f"[=] rho({nm}, held-best) = "
              f"{float(spearmanr(S[nm]['te'], held['te']).statistic):+.4f}   "
              f"rho vs CNN chi2 {float(spearmanr(S[nm]['te'], S['cnn']['te']).statistic):+.4f}",
              flush=True)

    # ---- arms: the anchored base family, plus every theta-location stream solo and stacked ----
    arms = {f"W{t}": base(w) for t, w in (("0", 0.0), ("1p5", 1.5), ("2", 2.0), ("3", 3.0))}
    arms["SOLO_cons"] = S["cons"]
    for k in list(SUBSETS) + [n + "_shuf" for n in SUBSETS]:
        arms[f"SOLO_{k}"] = S[k]
        for w in (0.25, 0.5, 1.0, 2.0):
            arms[f"held_{k}_w{int(w*100)}"] = {
                s: held[s] + w * sc[k] * S[k][s] for s in SP}
    arms["NEGCTL_random"] = {s: rng.standard_normal(len(held[s])) for s in SP}

    A = {k: A_of(v, "ho") for k, v in arms.items()}
    names = [n for n in ANCHOR if n in A]
    s_ = np.array([ANCHOR[n] for n in names])
    a_ = np.array([A[n] for n in names])
    u = s_ - MBAR
    pi = float((u * (a_ - MBAR)).sum() / (u * u).sum())
    res = (a_ - (pi * s_ + (1 - pi) * MBAR)) / pi
    print(f"\n[*] pi={pi:.4f} refit on {len(names)} anchors, max|resid|={np.abs(res).max():.4f}"
          f" server units  (E127 read pi=0.4611)", flush=True)
    imp = {k: float((A[k] - (1 - pi) * MBAR) / pi) for k in A}
    print(f"{'arm':24s}{'implied':>10s}{'server':>10s}", flush=True)
    for k in sorted(imp, key=lambda n: -imp[n]):
        sv = ANCHOR.get(k)
        print(f"{k:24s}{imp[k]:10.5f}{(f'{sv:.5f}' if sv else '        -'):>10s}", flush=True)

    # ---- which OoD population does each stream catch that the held-best misses? ----
    grid = np.logspace(np.log10(0.001), np.log10(0.30), 200)
    tprc = lambda v, f: ((v["te"] > np.percentile(v["ho"], 100 * (1 - f))).mean()
                         - (1 - pi) * f) / pi
    hb_curve = np.array([tprc(held, f) for f in grid])
    comp = {}
    for f in (0.05, 0.01):
        print(f"\n[*] OoD complementarity vs the held-best at InD FPR {f}", flush=True)
        print(f"{'stream':14s}{'TPR_hb':>8s}{'TPR_Y':>8s}{'TPR_both':>9s}{'excl_Y':>8s}"
              f"{'TPR_or':>8s}{'fpr_or':>8s}{'hb@fpr_or':>10s}{'gain':>8s}", flush=True)
        Tb = np.percentile(held["ho"], 100 * (1 - f))
        bt, bh = held["te"] > Tb, held["ho"] > Tb
        qb = bh.mean()
        TPRb = (bt.mean() - (1 - pi) * qb) / pi
        rows = {}
        for k in ["cons", "cnn", "ps"] + list(SUBSETS) + [n + "_shuf" for n in SUBSETS]:
            v = S[k]
            T = np.percentile(v["ho"], 100 * (1 - f))
            yt, yh = v["te"] > T, v["ho"] > T
            qy = yh.mean()
            TPRy = (yt.mean() - (1 - pi) * qy) / pi
            qxy = (bh & yh).mean()
            TPRxy = ((bt & yt).mean() - (1 - pi) * qxy) / pi
            TPRor, fpr_or = TPRb + TPRy - TPRxy, qb + qy - qxy
            hb_at = float(np.interp(fpr_or, grid, hb_curve))
            rows[k] = dict(TPR_Y=TPRy, TPR_both=TPRxy, excl_Y=TPRy - TPRxy, TPR_or=TPRor,
                           fpr_or=float(fpr_or), hb_at=hb_at, gain=TPRor - hb_at)
            print(f"{k:14s}{TPRb:8.4f}{TPRy:8.4f}{TPRxy:9.4f}{TPRy-TPRxy:8.4f}"
                  f"{TPRor:8.4f}{fpr_or:8.4f}{hb_at:10.4f}{TPRor-hb_at:+8.4f}", flush=True)
        comp[str(f)] = rows

    for k, v in arms.items():
        np.save(os.path.join(out_dir, f"scores_{k}.npy"), np.asarray(v["te"], float))
    json.dump(dict(pi=pi, A=A, implied=imp, reach=R, complementarity=comp,
                   max_abs_resid=float(np.abs(res).max())),
              open(os.path.join(out_dir, "pricing2.json"), "w"), indent=1)
    print("\n[+] wrote pricing2.json", flush=True)


if __name__ == "__main__":
    main()
