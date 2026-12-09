"""PROFILE SHAPE, extended — two sources, and the logdet confound removed.

E101 showed the 100 per-cosmology values that `min` discards carry usable signal: a shape
stream built on the K7 disagreement reads rho +0.67 against qmin and is the only stacking arm
that clears the moved@N seed floor at depth (109 vs a floor of 41 at N=1000). Two obvious
extensions were left on the table, and both are nearly free.

1. THE OTHER SOURCE. The shape stream was built only on the DISAGREEMENT's profile. The base
   CNN embedding chi2 has its own 101-point profile and supplies half the held-best's base
   term, so it has a shape stream too — and there is no reason the two should carry the same
   information, since one profiles a contrast between views and the other profiles a single
   embedding.

2. THE LOGDET CONFOUND, which is a real defect in E101's construction. The deployed q includes
   `+ logdet(Sigma_c)`, a per-cosmology constant that is IDENTICAL for every map. Subtracting
   qmin removes a per-MAP constant, not that per-COSMOLOGY pattern, so features like
   `mean(q) - qmin` carry a large map-independent component set purely by how the covariance
   volume varies across the grid. The per-argmin-group reference absorbs its mean, but it still
   inflates the feature variance and dilutes the informative part. The fix is one line — build
   the shape features on the pure Mahalanobis profile, q - logdet — and it is testable against
   the deployed form side by side.

Eight shape features, each measured RELATIVE to qmin so none is a proxy for it:

    gap2   q(2nd) - qmin        depth  mean(q) - qmin       med  median(q) - qmin
    sd     std(q)               ent    softmin entropy      loc  6 nearest grid pts - qmin
    top10  mean(10 smallest) - qmin        skew  profile skewness

CONTROLS. `cons_ld` must reproduce E101's stream at rho +1.0000 (same source, same logdet
treatment, rebuilt from scratch in a different script). Every stacked arm at w=0 must read
moved@N = 0.

Gate 1: ridges, per-cosmology means/covariances, argmin grouping, shape references and z-scales
are all fitted on TRAINING realizations only; each test map's score is a pure function of that
one map.
"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr

from ood import ChiSquareOoD
from predict_band import RES, LABELS, FIT_HI
import features2 as F2

NT = 5
NS = (50, 100, 250, 500, 1000, 2000)
FLOOR = {50: 19, 100: 33, 250: 59, 500: 70, 1000: 41, 2000: 73}   # E102, measured


def ridge_fit(X, Y, lam=1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd
    A = Z.T @ Z + lam * len(Z) * np.eye(Z.shape[1])
    return np.linalg.solve(A, Z.T @ (Y - Y.mean(0))), Y.mean(0), mu, sd


def ridge_pred(X, p):
    W, b, mu, sd = p
    return ((X - mu) / sd) @ W + b


def moved(ref, cand, n):
    a = set(np.argsort(-np.asarray(ref))[:n])
    b = set(np.argsort(-np.asarray(cand))[:n])
    return n - len(a & b)


def qmat(det, X, keep_logdet=True):
    z = (X - det.mu0) / det.sd0
    dv = z[:, None, :] - det.means[None]
    q = np.einsum("nci,cij,ncj->nc", dv, det.icovs, dv)
    return q + det.logdets[None] if keep_logdet else q


def shape_feats(q, nbr):
    j = q.argmin(1)
    qmin = q[np.arange(len(q)), j]
    srt = np.sort(q, 1)
    d = q - qmin[:, None]
    a = -d / 2.0
    w = np.exp(a - a.max(1, keepdims=True))
    w = w / w.sum(1, keepdims=True)
    mu, sd = q.mean(1), q.std(1) + 1e-12
    return np.stack([
        srt[:, 1] - srt[:, 0],                       # gap2
        mu - qmin,                                   # depth
        np.median(q, 1) - qmin,                      # med
        sd,                                          # sd
        -(w * np.log(w + 1e-300)).sum(1),            # ent
        q[np.arange(len(q))[:, None], nbr[j]].mean(1) - qmin,   # loc
        srt[:, :10].mean(1) - srt[:, 0],             # top10
        (((q - mu[:, None]) / sd[:, None]) ** 3).mean(1),       # skew
    ], 1), j


def group_ref(S, j, nc):
    pooled = np.cov(S.T) + 1e-9 * np.eye(S.shape[1])
    mu_g = np.zeros((nc, S.shape[1]))
    ic_g = np.zeros((nc, S.shape[1], S.shape[1]))
    for c in range(nc):
        sel = S[j == c]
        if len(sel) < 40:
            mu_g[c], ic_g[c] = S.mean(0), np.linalg.inv(pooled)
            continue
        mu_g[c] = sel.mean(0)
        ic_g[c] = np.linalg.inv(np.cov(sel.T) * 0.7 + pooled * 0.3
                                + 1e-9 * np.eye(S.shape[1]))
    return mu_g, ic_g


def main():
    out_dir, feat_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    f2tr = np.load(os.path.join(feat_dir, "f2_train.npy")).astype(np.float64)
    f2te = np.load(os.path.join(feat_dir, "f2_test.npy")).astype(np.float64)
    lab = np.load(LABELS)
    cosmo = lab[:, 0, :2]
    nc, ns, _ = f2tr.shape
    B = F2.BLOCKS()

    def union(pref):
        m = np.zeros_like(B["ps"])
        for k, v in B.items():
            if k.startswith(pref) and not k.endswith("_all4"):
                m |= v
        return m

    raw = {
        "ps": (f2tr[..., B["ps"]], f2te[..., B["ps"]]),
        "pk": (f2tr[..., union("pk")], f2te[..., union("pk")]),
        "pdf": (f2tr[..., union("pdf")], f2te[..., union("pdf")]),
        "mn": (f2tr[..., union("mn")], f2te[..., union("mn")]),
        "mom": (f2tr[..., B["mom"]], f2te[..., B["mom"]]),
        "scat": (np.load(f"{RES}/scat_train_s0/scat.npy").astype(np.float64),
                 np.load(f"{RES}/scat_test_s0/scat.npy").astype(np.float64)),
        "cnn12": (np.load(f"{RES}/bandH12a_train/emb.npy").astype(np.float64),
                  np.load(f"{RES}/bandH12a_test/emb.npy").astype(np.float64)),
    }
    K7 = ["ps", "pk", "pdf", "mn", "mom", "scat", "cnn12"]
    Y = lab[:, :FIT_HI, :NT].reshape(-1, NT)
    TH_tr, TH_te = {}, {}
    for nm, (Xtr, Xte) in raw.items():
        d = Xtr.shape[-1]
        p = ridge_fit(Xtr[:, :FIT_HI].reshape(-1, d), Y)
        TH_tr[nm] = ridge_pred(Xtr.reshape(-1, d), p).reshape(nc, ns, NT)
        TH_te[nm] = ridge_pred(Xte, p)
    Mtr = np.mean([TH_tr[v] for v in K7], 0)
    Mte = np.mean([TH_te[v] for v in K7], 0)

    SRC = {
        "cons": (np.concatenate([TH_tr[v] - Mtr for v in K7[:-1]], -1),
                 np.concatenate([TH_te[v] - Mte for v in K7[:-1]], -1), 0.0),
        "cnn": (raw["cnn12"][0], raw["cnn12"][1], 0.3),
    }
    D = ((cosmo[:, None, :] - cosmo[None, :, :]) ** 2).sum(-1)
    nbr = np.argsort(D, 1)[:, 1:7]

    deployed = np.load(f"{RES}/consist5_split_s0/scores_split_K7.npy")
    held_best = np.load(f"{RES}/blocks_b12_s0/scores_inc_ng_w0_iqr.npy") + 2.0 * deployed
    ref_shape = np.load(f"{RES}/profshape_s0/stream_shape.npy")

    streams, meta = {}, {}
    for sname, (Xtr, Xte, shrink) in SRC.items():
        k = Xtr.shape[-1]
        det = ChiSquareOoD(shrink=shrink, use_logdet=True,
                           eig_floor=0.0).fit(Xtr[:, :FIT_HI], cosmo)
        for ld in (True, False):
            qf = qmat(det, Xtr[:, :FIT_HI].reshape(-1, k), ld)
            qh = qmat(det, Xtr[:, FIT_HI:].reshape(-1, k), ld)
            qt = qmat(det, Xte.reshape(-1, k), ld)
            Sf, jf = shape_feats(qf, nbr)
            Sh, jh = shape_feats(qh, nbr)
            St, jt = shape_feats(qt, nbr)
            mu_g, ic_g = group_ref(Sf, jf, nc)
            sc = lambda S, j: np.einsum("ni,nij,nj->n", S - mu_g[j], ic_g[j], S - mu_g[j])
            sh_ho, sh_te = sc(Sh, jh), sc(St, jt)
            m = float(np.median(sh_ho))
            s = float(max(np.subtract(*np.percentile(sh_ho, [75, 25])), 1e-12))
            z = (sh_te - m) / s
            key = f"{sname}_{'ld' if ld else 'nold'}"
            streams[key] = z
            qmin_z = qt.min(1)
            meta[key] = dict(
                rho_vs_qmin=float(spearmanr(qmin_z, z).statistic),
                rho_vs_deployed=float(spearmanr(deployed, z).statistic),
                rho_vs_E101=float(spearmanr(ref_shape, z).statistic))
            flag = ("   <-- CONTROL vs E101, must read +1.0000"
                    if key == "cons_ld" else "")
            print(f"[+] {key:10s} rho_vs_qmin={meta[key]['rho_vs_qmin']:+.4f}  "
                  f"rho_vs_deployed={meta[key]['rho_vs_deployed']:+.4f}  "
                  f"rho_vs_E101={meta[key]['rho_vs_E101']:+.4f}{flag}", flush=True)

    for a in streams:
        for b in streams:
            if a < b:
                print(f"[=] rho({a}, {b}) = "
                      f"{float(spearmanr(streams[a], streams[b]).statistic):+.4f}", flush=True)

    arms = {"ctl_w0": held_best.copy()}
    for key, z in streams.items():
        np.save(os.path.join(out_dir, f"stream_{key}.npy"), np.asarray(z, float))
        for w in (0.5, 1.0, 2.0):
            arms[f"stack_{key}_w{int(w*100)}"] = held_best + w * z
    both = streams["cons_nold"] + streams["cnn_nold"]
    for w in (0.5, 1.0):
        arms[f"stack_both_nold_w{int(w*100)}"] = held_best + w * both

    hdr = "".join(f"{('N=' + str(n)):>8s}" for n in NS)
    print(f"\n{'arm':28s}{hdr}    (floor: "
          + " ".join(str(FLOOR[n]) for n in NS) + ")", flush=True)
    for kk, v in arms.items():
        v = np.asarray(v, float)
        assert v.shape == (10000,) and np.isfinite(v).all(), (kk, v.shape)
        np.save(os.path.join(out_dir, f"scores_{kk}.npy"), v)
        mv = [moved(held_best, v, n) for n in NS]
        meta[kk] = {f"moved{n}": int(x) for n, x in zip(NS, mv)}
        meta[kk]["moved100"] = int(mv[1])
        over = sum(1 for x, n in zip(mv, NS) if x > FLOOR[n])
        print(f"{kk:28s}" + "".join(f"{x:8d}" for x in mv)
              + f"   clears floor at {over}/{len(NS)} depths"
              + ("   <-- CONTROL, all 0" if kk == "ctl_w0" else ""), flush=True)

    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=2)
    print("[*] READ: `nold` vs `ld` isolates the logdet confound; rho(cons_*, cnn_*) says "
          "whether the two sources' profile shapes are independent enough to both be worth "
          "carrying.", flush=True)


if __name__ == "__main__":
    main()
