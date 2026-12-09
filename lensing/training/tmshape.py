"""TAIL-MATCH the profile-shape streams before fusing them — the failure mode that cost twice.

profshape2 found the base CNN chi2's profile shape to be the most active stream ever staged
here: stacked on the held-best it clears the E102 depth floor at all six depths (moved 67 of
the top-100, 286 of the top-2000). But it carries a warning sign that this project has already
been burned by, in both directions:

    w=0.5 and w=2.0 move almost the SAME number of maps (39/216 vs 41/330 at N=50/2000).

A weight grid that barely changes the outcome means the weight is not operative — one term is
dominating the sum wherever the metric reads, so the nominal weight is decoration. E74 hit this
with an aux stream whose tail reach sat ~10x BELOW the incumbent (rho >= 0.997 at every w, a
whole sweep inert); E51 measured a 37:1 tail mismatch in the deployed fusion and recorded the
fix. Here the sign is likely reversed — the shape stream reaching FURTHER than the incumbent,
so it swamps rather than nudges.

The cause is the normalisation. Every stream here is z-scored by the MEDIAN and IQR of its
held-out in-distribution values, i.e. matched in the BULK. The metric reads FPR [0.001, 0.05].
Two streams matched at the median can differ by an order of magnitude at the 99.9th percentile,
and that ratio — not the weight — decides which one sets the ranking.

So this measures each stream's REACH on the held-out in-distribution split,

    reach(v) = p99.9(v_ho) - p50(v_ho)

and rescales the shape streams so their reach equals the incumbent held-best's. Then w=1.0
means equal influence AT THE OPERATING POINT, and the weight grid becomes informative.

Gate 1, and this is the exact place the project once nearly took a DQ: the rescale is fitted
ONLY on held-out TRAINING vectors, never on test percentiles. Matching two streams' quantiles
to each other on the test set is fitting on the evaluation set and makes each map's score
depend on the other 9,999.

CONTROL: `ctl_rebuild` reassembles the held-best from its four components and must reproduce
the deployed vector at rho +1.0000 — required, because the held-out twin of the incumbent is
built by the same assembly and the reach ratio is meaningless if it is wrong.
"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr

from ood import ChiSquareOoD
from predict_band import RES, LABELS, FIT_HI, zc
from prior_term import kde_nll
import features as F
import features2 as F2
from profshape2 import ridge_fit, ridge_pred, qmat, shape_feats, group_ref, moved, NS, FLOOR

NT = 5


def reach(v_ho):
    """Spread from the median to the 99.9th percentile of the held-out InD values."""
    return float(np.percentile(v_ho, 99.9) - np.percentile(v_ho, 50))


def components(feat_dir):
    """Rebuild the held-best from its four parts, each WITH its held-out InD twin.

    Returned so any downstream stream can be tail-matched against the incumbent's own
    held-out reach rather than against a test-set quantile (Gate 1). `ctl` is the test-side
    reassembly and must equal the deployed held-best.
    """
    lab = np.load(LABELS)
    cosmo = lab[:, 0, :2]
    Y = lab[:, :FIT_HI, :NT].reshape(-1, NT)

    # ---- the four components of the held-best, each WITH its held-out InD twin ----
    def chi2_stream(tr, te, shrink):
        d = tr.shape[-1]
        det = ChiSquareOoD(shrink=shrink, use_logdet=True, eig_floor=0.0).fit(
            tr[:, :FIT_HI], cosmo)
        f = lambda E: det.score(np.asarray(E).reshape(-1, d), polish=False)
        ho = f(tr[:, FIT_HI:])
        m, i = zc(ho)
        return (f(te) - m) / i, (ho - m) / i, det

    emb_tr = np.load(f"{RES}/bandH12a_train/emb.npy").astype(np.float64)
    emb_te = np.load(f"{RES}/bandH12a_test/emb.npy").astype(np.float64)
    z_cnn, z_cnn_ho, det_cnn = chi2_stream(emb_tr, emb_te, 0.3)

    ftr = np.load(f"{RES}/feat_extract_train_s0/feat_train.npy")
    fte = np.load(f"{RES}/feat_extract_test_s0/feat_test.npy")
    psm = np.array([n.startswith("logCl") for n in F.feature_names()])
    ps_tr, ps_te = ftr[..., psm].astype(np.float64), fte[..., psm].astype(np.float64)
    z_ps, z_ps_ho, det_ps = chi2_stream(ps_tr, ps_te, 0.3)

    # prior term: kde_nll of the argmin cosmology, same normalisation as the deployed build
    def prior_of(det, X, d):
        z = (np.asarray(X).reshape(-1, d) - det.mu0) / det.sd0
        dv = z[:, None, :] - det.means[None]
        q = np.einsum("nci,cij,ncj->nc", dv, det.icovs, dv) + det.logdets[None]
        return kde_nll(cosmo, cosmo[q.argmin(1)])
    dcnn = emb_tr.shape[-1]
    p_ho = prior_of(det_cnn, emb_tr[:, FIT_HI:], dcnn)
    mp, ip = zc(p_ho)
    z_prior = (prior_of(det_cnn, emb_te, dcnn) - mp) / ip
    z_prior_ho = (p_ho - mp) / ip

    # the K7 disagreement, rebuilt with its held-out twin
    f2tr = np.load(os.path.join(feat_dir, "f2_train.npy")).astype(np.float64)
    f2te = np.load(os.path.join(feat_dir, "f2_test.npy")).astype(np.float64)
    nc, ns, _ = f2tr.shape
    B = F2.BLOCKS()

    def union(pref):
        m = np.zeros_like(B["ps"])
        for k, v in B.items():
            if k.startswith(pref) and not k.endswith("_all4"):
                m |= v
        return m

    raw = {"ps": (f2tr[..., B["ps"]], f2te[..., B["ps"]]),
           "pk": (f2tr[..., union("pk")], f2te[..., union("pk")]),
           "pdf": (f2tr[..., union("pdf")], f2te[..., union("pdf")]),
           "mn": (f2tr[..., union("mn")], f2te[..., union("mn")]),
           "mom": (f2tr[..., B["mom"]], f2te[..., B["mom"]]),
           "scat": (np.load(f"{RES}/scat_train_s0/scat.npy").astype(np.float64),
                    np.load(f"{RES}/scat_test_s0/scat.npy").astype(np.float64)),
           "cnn12": (emb_tr, emb_te)}
    K7 = ["ps", "pk", "pdf", "mn", "mom", "scat", "cnn12"]
    TH_tr, TH_te = {}, {}
    for nm, (Xtr, Xte) in raw.items():
        d = Xtr.shape[-1]
        p = ridge_fit(Xtr[:, :FIT_HI].reshape(-1, d), Y)
        TH_tr[nm] = ridge_pred(Xtr.reshape(-1, d), p).reshape(nc, ns, NT)
        TH_te[nm] = ridge_pred(Xte, p)
    Mtr = np.mean([TH_tr[v] for v in K7], 0)
    Mte = np.mean([TH_te[v] for v in K7], 0)
    dtr = np.concatenate([TH_tr[v] - Mtr for v in K7[:-1]], -1)
    dte = np.concatenate([TH_te[v] - Mte for v in K7[:-1]], -1)
    z_cons, z_cons_ho, det_cons = chi2_stream(dtr, dte, 0.0)

    held_te = 0.5 * (z_cnn + z_ps) + 1.0 * z_prior + 2.0 * z_cons
    held_ho = 0.5 * (z_cnn_ho + z_ps_ho) + 1.0 * z_prior_ho + 2.0 * z_cons_ho
    deployed = (np.load(f"{RES}/blocks_b12_s0/scores_inc_ng_w0_iqr.npy")
                + 2.0 * np.load(f"{RES}/consist5_split_s0/scores_split_K7.npy"))
    D = ((cosmo[:, None, :] - cosmo[None, :, :]) ** 2).sum(-1)
    nbr = np.argsort(D, 1)[:, 1:7]
    return dict(held_te=held_te, held_ho=held_ho, deployed=deployed, cosmo=cosmo,
                nbr=nbr, nc=nc, TH_tr=TH_tr, TH_te=TH_te, K7=K7, Y=Y,
                SRC={"cons": (dtr, dte, det_cons),
                                     "cnn": (emb_tr, emb_te, det_cnn),
                                     # the power-spectrum chi2 has its own 101-profile too;
                                     # a third shape source, independent of the other two by
                                     # the same argument that made PS fusion pay (E49)
                                     "ps": (ps_tr, ps_te, det_ps)})


def main():
    out_dir, feat_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    C = components(feat_dir)
    held_te, held_ho = C["held_te"], C["held_ho"]
    deployed, cosmo, nbr, nc = C["deployed"], C["cosmo"], C["nbr"], C["nc"]
    r = float(spearmanr(deployed, held_te).statistic)
    print(f"[+] ctl_rebuild rho_vs_deployed_heldbest={r:+.6f}   <-- MUST read +1.000000",
          flush=True)
    if r < 0.9999:
        print("[!] the reassembly is NOT faithful — the incumbent's held-out twin, and so "
              "every reach ratio below, is unreliable.", flush=True)

    # ---- shape streams, with their held-out twins, on the pure Mahalanobis profile ----
    SRC = C["SRC"]
    shp = {}
    for sname, (Xtr, Xte, det) in SRC.items():
        k = Xtr.shape[-1]
        qf = qmat(det, Xtr[:, :FIT_HI].reshape(-1, k), False)
        qh = qmat(det, Xtr[:, FIT_HI:].reshape(-1, k), False)
        qt = qmat(det, np.asarray(Xte).reshape(-1, k), False)
        Sf, jf = shape_feats(qf, nbr)
        Sh, jh = shape_feats(qh, nbr)
        St, jt = shape_feats(qt, nbr)
        mu_g, ic_g = group_ref(Sf, jf, nc)
        sc = lambda S, j: np.einsum("ni,nij,nj->n", S - mu_g[j], ic_g[j], S - mu_g[j])
        ho, te = sc(Sh, jh), sc(St, jt)
        m = float(np.median(ho))
        i = float(max(np.subtract(*np.percentile(ho, [75, 25])), 1e-12))
        shp[sname] = ((te - m) / i, (ho - m) / i)

    R_held = reach(held_ho)
    print(f"[*] REACH on the held-out InD split (p99.9 - p50): held-best {R_held:.3f}",
          flush=True)
    meta = {"rho_ctl_rebuild": r, "reach_heldbest": R_held}
    arms = {"ctl_w0": held_te.copy()}
    for sname, (te, ho) in shp.items():
        R = reach(ho)
        scale = R_held / max(R, 1e-12)
        print(f"[*]   {sname:5s} reach {R:8.3f}  ratio vs held-best {R / R_held:7.2f}x"
              f"  -> tail-match scale {scale:.4f}", flush=True)
        meta[f"reach_{sname}"] = R
        meta[f"ratio_{sname}"] = R / R_held
        np.save(os.path.join(out_dir, f"stream_tm_{sname}.npy"), te * scale)
        for w in (0.25, 0.5, 1.0, 2.0):
            arms[f"tm_{sname}_w{int(w*100)}"] = held_te + w * scale * te
    tm = {k: v[0] * (R_held / max(reach(v[1]), 1e-12)) for k, v in shp.items()}
    for a in sorted(tm):
        for b in sorted(tm):
            if a < b:
                print(f"[=] rho(shape_{a}, shape_{b}) = "
                      f"{float(spearmanr(tm[a], tm[b]).statistic):+.4f}", flush=True)
    allsum = sum(tm.values()) / len(tm)
    for w in (0.5, 1.0, 2.0):
        arms[f"tm_all3_w{int(w*100)}"] = held_te + w * allsum
    for w in (0.5, 1.0, 2.0):
        arms[f"tm_cnnps_w{int(w*100)}"] = held_te + w * 0.5 * (tm["cnn"] + tm["ps"])

    hdr = "".join(f"{('N=' + str(n)):>8s}" for n in NS)
    print(f"\n{'arm':24s}{hdr}    (floor: " + " ".join(str(FLOOR[n]) for n in NS) + ")",
          flush=True)
    for kk, v in arms.items():
        v = np.asarray(v, float)
        assert v.shape == (10000,) and np.isfinite(v).all(), (kk, v.shape)
        np.save(os.path.join(out_dir, f"scores_{kk}.npy"), v)
        mv = [moved(deployed, v, n) for n in NS]
        meta[kk] = {f"moved{n}": int(x) for n, x in zip(NS, mv)}
        meta[kk]["moved100"] = int(mv[1])
        print(f"{kk:24s}" + "".join(f"{x:8d}" for x in mv)
              + f"   clears {sum(1 for x, n in zip(mv, NS) if x > FLOOR[n])}/6"
              + ("   <-- CONTROL, all 0" if kk == "ctl_w0" else ""), flush=True)
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=2)
    print("[*] READ: the ratio column is the diagnostic. A ratio far from 1 explains an inert "
          "weight grid, and after matching, the weight sweep should finally SEPARATE the arms "
          "instead of returning near-identical movement at every w.", flush=True)


if __name__ == "__main__":
    main()
