"""Price EVERY staged arm against the server metric for zero slots, via the E127 instrument.

Mechanism (derivation + Gate-1 stance: rocrecon.py's docstring).  At a threshold t taken from a
TRAINING-derived in-distribution reference at false-positive rate `fpr`,

    S_test(t) = pi*TPR(fpr) + (1-pi)*fpr   =>   A := mean_grid S_test = pi*Score + (1-pi)*mbar,

so `implied Score = (A - (1-pi)*mbar)/pi` with a single pi shared by every candidate.  pi is
re-fitted here from the same server anchors rocrecon validated on, so this script is
self-contained and every reported number is in SERVER units.

WHAT IT PRICES
  the base family at several disagreement weights W  (the anchored, already-known arms)
  SOLO reads of every stream, including the two orthogonal ones never priced: phw and b1
  fusions of the held-best with phw / b1 / both, tail-matched on HELD-OUT reach (never on test)

Every stream is built with `dimswap.chi2_stream`, i.e. the deployed readout, and carries its
held-out InD twin plus an in-sample twin so all three reference choices can be compared.
GATE 1: every threshold comes from training maps only; no test quantile is ever read, and no
per-map score depends on any other test map.
"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr

from predict_band import FIT_HI, LABELS, zc
import dimswap as DS
import tmshape as TM

FPR = np.logspace(np.log10(0.001), np.log10(0.05), 100)
MBAR = float(FPR.mean())
SP = ("te", "ho", "ins")

ANCHOR = {"W2": 0.6026, "W1p5": 0.60379, "W3": 0.59627, "W0": 0.53393,
          "SOLO_cons": 0.54014, "tm_cnn_w25": 0.60509, "tm_cnn_w100": 0.59995,
          "SOLO_shape_cnn": 0.45247, "SOLO_b1": 0.17265}


def three(tr, te, shrink, cosmo):
    """(te, ho, ins) of the deployed chi2 readout on one feature block, z-scored on ho."""
    tr, te = np.asarray(tr, float), np.asarray(te, float)
    d = tr.shape[-1]
    det = DS.ChiSquareOoD(shrink=shrink, use_logdet=True, eig_floor=0.0).fit(
        tr[:, :FIT_HI], cosmo)
    f = lambda E: det.score(np.asarray(E).reshape(-1, d), polish=False)
    ho = f(tr[:, FIT_HI:])
    m, i = zc(ho)
    return {"te": (f(te) - m) / i, "ho": (ho - m) / i,
            "ins": (f(tr[:, :FIT_HI]) - m) / i}, det


def reach(v):
    return float(np.percentile(v, 99.9) - np.percentile(v, 50))


def A_of(v, ref_key):
    ref = v["ho"] if ref_key == "ho" else (
        v["ins"] if ref_key == "ins" else np.concatenate([v["ins"], v["ho"]]))
    t = np.percentile(ref, 100.0 * (1.0 - FPR))
    return float(np.mean([(v["te"] > tt).mean() for tt in t]))


def main():
    out_dir, feat_dir, b1_dir, ph_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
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

    # profile-shape, all three splits (DS.shape_stream returns only te/ho, so inlined)
    qf = DS.qmat(det_cnn, emb_tr[:, :FIT_HI].reshape(-1, d), False)
    qh = DS.qmat(det_cnn, emb_tr[:, FIT_HI:].reshape(-1, d), False)
    qt = DS.qmat(det_cnn, np.asarray(emb_te).reshape(-1, d), False)
    Sf, jf = DS.shape_feats(qf, C["nbr"])
    Sh, jh = DS.shape_feats(qh, C["nbr"])
    St, jt = DS.shape_feats(qt, C["nbr"])
    mu_g, ic_g = DS.group_ref(Sf, jf, C["nc"])
    shsc = lambda M, j: np.einsum("ni,nij,nj->n", M - mu_g[j], ic_g[j], M - mu_g[j])
    sh_ho = shsc(Sh, jh)
    ms = float(np.median(sh_ho))
    iq = float(max(np.subtract(*np.percentile(sh_ho, [75, 25])), 1e-12))
    S["shape"] = {"te": (shsc(St, jt) - ms) / iq, "ho": (sh_ho - ms) / iq,
                  "ins": (shsc(Sf, jf) - ms) / iq}

    b1tr = np.load(os.path.join(b1_dir, "b1_train_g48x6.npy"))
    b1te = np.load(os.path.join(b1_dir, "b1_test_g48x6.npy"))
    S["b1"], _ = three(b1tr, b1te, 0.3, cosmo)

    ptr = np.load(os.path.join(ph_dir, "phw_train.npy"))
    pte = np.load(os.path.join(ph_dir, "phw_test.npy"))
    v = ptr[:, :FIT_HI].reshape(-1, ptr.shape[-1]).std(0)
    keep = v > 1e-10 * max(v.max(), 1e-30)
    S["phw"], _ = three(ptr[..., keep], pte[..., keep], 0.3, cosmo)

    R = {k: reach(v["ho"]) for k, v in S.items()}
    print("[*] held-out reach (p99.9-p50): " +
          " · ".join(f"{k} {R[k]:.2f}" for k in sorted(R)), flush=True)

    def mix(**w):
        return {s: sum(c * S[k][s] for k, c in w.items()) for s in SP}

    base = lambda W: mix(cnn=0.5, ps=0.5, prior=1.0, cons=W)
    held = base(2.0)
    R_held = reach(held["ho"])
    sc = {k: R_held / max(R[k], 1e-12) for k in S}          # tail-match, HELD-OUT only

    arms = {f"W{t}": base(w) for t, w in
            (("0", 0.0), ("0p5", 0.5), ("1", 1.0), ("1p5", 1.5),
             ("2", 2.0), ("2p5", 2.5), ("3", 3.0), ("4", 4.0))}
    for k in S:
        arms[f"SOLO_{k}"] = S[k]
    arms["SOLO_shape_cnn"] = S["shape"]
    arms["SOLO_b1"] = S["b1"]
    for w in (0.25, 0.5, 1.0):
        arms[f"tm_cnn_w{int(w*100)}"] = {
            s: held[s] + w * sc["shape"] * S["shape"][s] for s in SP}
    # the two orthogonal streams, alone and together, on the held-best and on the disagreement
    for k in ("phw", "b1"):
        for w in (0.25, 0.5, 1.0, 2.0):
            arms[f"held_{k}_w{int(w*100)}"] = {
                s: held[s] + w * sc[k] * S[k][s] for s in SP}
    for w in (0.5, 1.0, 2.0):
        arms[f"held_orth2_w{int(w*100)}"] = {
            s: held[s] + w * 0.5 * (sc["phw"] * S["phw"][s] + sc["b1"] * S["b1"][s])
            for s in SP}
    arms["SOLO_orth2"] = {s: sc["phw"] * S["phw"][s] + sc["b1"] * S["b1"][s] for s in SP}
    arms["SOLO_orth2_ps"] = {
        s: sc["phw"] * S["phw"][s] + sc["b1"] * S["b1"][s] + sc["ps"] * S["ps"][s]
        for s in SP}
    rng = np.random.default_rng(0)
    arms["NEGCTL_random"] = {s: rng.standard_normal(len(held[s])) for s in SP}

    A = {k: {rk: A_of(v, rk) for rk in ("ho", "ins", "all")} for k, v in arms.items()}

    out = {"A": A, "mbar": MBAR, "reach": R, "fits": {}}
    names = [n for n in ANCHOR if n in A]
    for rk in ("ho", "ins", "all"):
        s = np.array([ANCHOR[n] for n in names])
        a = np.array([A[n][rk] for n in names])
        u = s - MBAR
        pi = float((u * (a - MBAR)).sum() / (u * u).sum())
        res = (a - (pi * s + (1 - pi) * MBAR)) / max(pi, 1e-9)
        out["fits"][rk] = dict(pi=pi, max_abs_resid=float(np.abs(res).max()),
                               rho=float(spearmanr(s, a).statistic),
                               resid={n: float(r) for n, r in zip(names, res)})
        print(f"[*] ref={rk:4s} pi={pi:.4f} max|resid|={np.abs(res).max():.4f} "
              f"rho={out['fits'][rk]['rho']:+.4f}", flush=True)
    best = min(out["fits"], key=lambda r: out["fits"][r]["max_abs_resid"])
    pi = out["fits"][best]["pi"]
    out["best_ref"], out["pi"] = best, pi
    print(f"[*] using ref={best}, pi={pi:.4f}\n", flush=True)

    imp = {k: float((A[k][best] - (1 - pi) * MBAR) / max(pi, 1e-9)) for k in A}
    out["implied"] = imp
    print(f"{'arm':22s}{'implied':>10s}{'server':>10s}{'err':>9s}", flush=True)
    for k in sorted(imp, key=lambda n: -imp[n]):
        s = ANCHOR.get(k)
        print(f"{k:22s}{imp[k]:10.5f}"
              f"{(f'{s:.5f}' if s else '        -'):>10s}"
              f"{(f'{imp[k]-s:+.5f}' if s else '        -'):>9s}", flush=True)
    # ---------------------------------------------------------------------------
    # E128 asked which stream sees the OoD population the held-best is blind to.
    # With pi known this is answerable WITHOUT labels.  At a training-derived cut T_X
    # (InD rate q_X measured on the held-out twin):
    #     P_test(X>T_X)      = pi*TPR_X   + (1-pi)*q_X
    #     P_test(both)       = pi*TPR_XY  + (1-pi)*q_XY     (q_XY also from the twins)
    # so TPR_X, the JOINT TPR_XY and hence the OR-rule union are all identified.  The
    # honest comparison for a union is against the held-best's OWN TPR at the union's
    # InD rate, since an OR-rule spends more false positives -- so that is what is printed.
    # ---------------------------------------------------------------------------
    ref = "ho"
    base_v = arms["tm_cnn_w25"]
    tprc = lambda v, f: ((v["te"] > np.percentile(v["ho"], 100 * (1 - f))).mean()
                         - (1 - pi) * f) / pi
    grid = np.logspace(np.log10(0.001), np.log10(0.30), 200)
    hb_curve = np.array([tprc(base_v, f) for f in grid])
    out["complementarity"] = {}
    for f in (0.05, 0.01):
        print(f"\n[*] OoD-population complementarity vs the held-best at InD FPR {f}"
              f"   (pi={pi:.4f}, ~{int(pi*10000)} OoD maps)", flush=True)
        print(f"{'stream':10s}{'TPR_hb':>8s}{'TPR_Y':>8s}{'TPR_both':>9s}"
              f"{'excl_Y':>8s}{'TPR_or':>8s}{'fpr_or':>8s}{'hb@fpr_or':>10s}{'gain':>8s}",
              flush=True)
        Tb = np.percentile(base_v["ho"], 100 * (1 - f))
        bt, bh = base_v["te"] > Tb, base_v["ho"] > Tb
        qb = bh.mean()
        TPRb = (bt.mean() - (1 - pi) * qb) / pi
        rows = {}
        for k in ("cons", "cnn", "ps", "shape", "b1", "phw"):
            v = S[k]
            T = np.percentile(v["ho"], 100 * (1 - f))
            yt, yh = v["te"] > T, v["ho"] > T
            qy = yh.mean()
            TPRy = (yt.mean() - (1 - pi) * qy) / pi
            qxy = (bh & yh).mean()
            TPRxy = ((bt & yt).mean() - (1 - pi) * qxy) / pi
            TPRor = TPRb + TPRy - TPRxy
            fpr_or = qb + qy - qxy
            hb_at = float(np.interp(fpr_or, grid, hb_curve))
            rows[k] = dict(TPR_hb=TPRb, TPR_Y=TPRy, TPR_both=TPRxy, excl_Y=TPRy - TPRxy,
                           TPR_or=TPRor, fpr_or=float(fpr_or), hb_at_fpr_or=hb_at,
                           gain=TPRor - hb_at)
            print(f"{k:10s}{TPRb:8.4f}{TPRy:8.4f}{TPRxy:9.4f}{TPRy-TPRxy:8.4f}"
                  f"{TPRor:8.4f}{fpr_or:8.4f}{hb_at:10.4f}{TPRor-hb_at:+8.4f}", flush=True)
        out["complementarity"][str(f)] = rows

    json.dump(out, open(os.path.join(out_dir, "pricing.json"), "w"), indent=1)
    print("\n[+] wrote pricing.json", flush=True)


if __name__ == "__main__":
    main()
