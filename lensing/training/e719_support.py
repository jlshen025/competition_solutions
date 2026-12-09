"""e719_support.py OUT -- a TRAINING-defined base SUPPORT (10-07; audit finding: the 5 live base columns eq/fis weight
were the support the old TEST-fitted optimiser left -- jointprof.py optimise(..., None) zeroed ps / oop5 / oopnu).
Pre-registered in the project notes (R-1 SUPPORT) before this file ran.

THE FOUR DROPPED COLUMNS, rebuilt exactly as tmshape.components / jointprof built them, every model fit on TRAINING maps
(realizations < FIT_HI = 232) and z-scored (median / IQR) on the held-out TRAINING realizations 232..255:
  ps     profiled chi2 (ChiSquareOoD shrink .3, logdet) of the F1 logCl block, min over the 101 cosmologies
  prior  KDE NLL (101 training cosmologies) of the cosmology at which the CNN-embedding chi2 is minimal
  oop5   KDE NLL of the mean K7 ridge theta-hat (5 labels) vs 6000 TRAINING theta-hats (rng 0), Silverman bw x 1.2
  oopnu  same on the two nuisance labels [2, 3]
LOO (each e572 row's own cosmology c removed): ps/prior profile without c (prior's KDE also without c); oop refs from c
dropped (bandwidth kept) -- the e588 protocol; ridge regressors are kept (as e588 keeps the live columns' regressors).
CANDIDATES (hinge none, xcf legs exactly as e709/e713): eq5 / fis5 (the 10-07 compliant pair) · eq9 (weight 1 on all 9)
· fis9 (Sigma^-1 1 over all 9 on e572 'none', clipped >= 0) · the point-estimate backward-elimination path from eq9
(reported only).  Reads: fused m_det / w_det (on-grid, LOO) and LOO InD exceedance; paired bootstrap vs eq5.
PUBLIC ARMS (inference input only, for possible lock-in server reads): eq9 / fis9 from the e711 eq_none pkgout's own
feat/ and legs.
KNOWN ANSWERS (asserted): ChiSquareOoD.score(polish=False) == min of the qmat surface; eq5 / fis5 reproduce e709's s and
fis weights and e713's m_det_on; the e711 pkgout base == s_eq5 T @ 1 (rel < 1e-12); self-contrast 0.  REPORTED sanity:
the dead columns' median / IQR on e572 'none' (same held-out realizations as the z-scoring, other noise draw) ~ 0 / 1.
GATE 1: every model and constant from TRAINING maps; public maps are only scored.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import best9deploy as B9  # noqa: E402
import e309_blindspot as BS  # noqa: E402
import e466_actstream as A  # noqa: E402
import e479_actreaders as R9  # noqa: E402
import e587_seedL050 as E7  # noqa: E402
import e588_offgrid as G8  # noqa: E402
import e593_ensbreadth as EB  # noqa: E402
import e707_select as S7  # noqa: E402
import e709_compliant as E9  # noqa: E402
import features as F  # noqa: E402
from ood import ChiSquareOoD  # noqa: E402
from predict_band import FIT_HI, LABELS, zc  # noqa: E402
from prior_term import kde_nll  # noqa: E402
from profshape2 import qmat, ridge_fit, ridge_pred  # noqa: E402
from pricing2 import SUBSETS, NREF, nll_chunked  # noqa: E402

R = os.path.join(HERE, "results")
NSH, MULT, LAM, NT = 8, 0.85, 2.0, 5
K7 = ["ps", "pk", "pdf", "mn", "mom", "scat", "cnn12"]
DEAD = ["ps", "prior", "oop5", "oopnu"]
PKG = os.environ.get("JP_PKGRUN", "e711_compliant_pkgfull_eq_none_s1")


class Dead:
    def __init__(self):
        t0 = time.time()
        lab = np.load(LABELS)
        self.cosmo = lab[:, 0, :2]
        Y = lab[:, :FIT_HI, :NT].reshape(-1, NT)
        ftr = np.load(os.path.join(R, "feat_extract_train_s0", "feat_train.npy"))
        self.psm = np.array([n.startswith("logCl") for n in F.feature_names()])
        ps_tr = ftr[..., self.psm].astype(np.float64)
        emb_tr = np.load(os.path.join(R, "bandH12a_train", "emb.npy")).astype(np.float64)
        f2tr = np.load(os.path.join(R, "feat2_extract_s0", "f2_train.npy")).astype(np.float64)
        scat_tr = np.load(os.path.join(R, "scat_train_s0", "scat.npy")).astype(np.float64)
        self.masks = B9.block_masks()
        self.det_ps = ChiSquareOoD(shrink=0.3, use_logdet=True, eig_floor=0.0).fit(ps_tr[:, :FIT_HI], self.cosmo)
        self.det_cnn = ChiSquareOoD(shrink=0.3, use_logdet=True, eig_floor=0.0).fit(emb_tr[:, :FIT_HI], self.cosmo)
        raw = self.raw_blocks(f2tr, scat_tr, emb_tr)
        nc, ns = emb_tr.shape[:2]
        self.ridge = {}
        th = []
        for nm in K7:
            X = raw[nm]
            d = X.shape[-1]
            p = ridge_fit(X[:, :FIT_HI].reshape(-1, d), Y)
            self.ridge[nm] = p
            th.append(ridge_pred(X.reshape(-1, d), p).reshape(nc, ns, NT))
        th = np.mean(th, 0)
        th_fit = th[:, :FIT_HI].reshape(-1, NT)
        th_ho = th[:, FIT_HI:].reshape(-1, NT)
        ridx0 = np.random.default_rng(0).choice(len(th_fit), size=min(NREF, len(th_fit)), replace=False)
        self.ref_c = ridx0 // FIT_HI
        self.oop = {}
        for nm in ("oop5", "oopnu"):
            cols = SUBSETS[nm]
            ref = th_fit[np.ix_(ridx0, cols)]
            bw = ref.std(0) * len(ref) ** (-1.0 / (4 + len(cols))) * 1.2
            self.oop[nm] = (cols, ref, bw)
        # held-out z-scoring constants
        ho = {"ps": self.qmin(qmat(self.det_ps, ps_tr[:, FIT_HI:].reshape(-1, ps_tr.shape[-1]))),
              "prior": self.prior(qmat(self.det_cnn, emb_tr[:, FIT_HI:].reshape(-1, emb_tr.shape[-1])))}
        for nm, (cols, ref, bw) in self.oop.items():
            ho[nm] = nll_chunked(ref, th_ho[:, cols], bw)
        self.zc = {k: zc(v) for k, v in ho.items()}
        sub = ps_tr[:3, FIT_HI:FIT_HI + 4].reshape(-1, ps_tr.shape[-1])
        self.ka_score_vs_qmin = float(np.max(np.abs(self.det_ps.score(sub, polish=False)
                                                    - qmat(self.det_ps, sub).min(1))))
        print(f"[dead] models fit {time.time()-t0:.0f}s zc {self.zc} ka_score_vs_qmin {self.ka_score_vs_qmin:.3e}",
              flush=True)

    def raw_blocks(self, f2, scat, emb):
        m = self.masks
        return {"ps": f2[..., m["ps"]], "pk": f2[..., m["pk"]], "pdf": f2[..., m["pdf"]], "mn": f2[..., m["mn"]],
                "mom": f2[..., m["mom"]], "scat": scat, "cnn12": emb}

    @staticmethod
    def qmin(q, excl=None):
        if excl is not None:
            q = q.copy()
            q[np.arange(len(q)), excl] = np.inf
        return q.min(1)

    def prior(self, q, excl_c=None):
        if excl_c is None:
            return kde_nll(self.cosmo, self.cosmo[q.argmin(1)])
        keep = np.arange(len(self.cosmo)) != excl_c
        q2 = q[:, keep]
        return kde_nll(self.cosmo[keep], self.cosmo[keep][q2.argmin(1)])

    def columns(self, arr, own=None, chunk=3000):
        """-> {name: z (N,)} ship, and if own is given also LOO."""
        n = len(arr["emb"])
        th = np.mean([ridge_pred(X, self.ridge[nm]) for nm, X in
                      self.raw_blocks(arr["f2"], arr["scat"], arr["emb"]).items()], 0)
        out = {"ship": {k: np.empty(n) for k in DEAD}, "loo": {k: np.empty(n) for k in DEAD}}
        for i in range(0, n, chunk):
            sl = slice(i, min(n, i + chunk))
            qp = qmat(self.det_ps, arr["ps"][sl])
            qc = qmat(self.det_cnn, arr["emb"][sl])
            out["ship"]["ps"][sl] = self.qmin(qp)
            out["ship"]["prior"][sl] = self.prior(qc)
            if own is not None:
                out["loo"]["ps"][sl] = self.qmin(qp, own[sl])
                for c in np.unique(own[sl]):
                    rr = np.where(own[sl] == c)[0]
                    out["loo"]["prior"][sl][rr] = self.prior(qc[rr], int(c))
        for nm, (cols, ref, bw) in self.oop.items():
            out["ship"][nm] = nll_chunked(ref, th[:, cols], bw)
            if own is not None:
                for c in np.unique(own):
                    rr = np.where(own == c)[0]
                    out["loo"][nm][rr] = nll_chunked(ref[self.ref_c != c], th[np.ix_(rr, cols)], bw)
        for v in out:
            for k in DEAD:
                m, i_ = self.zc[k]
                out[v][k] = (out[v][k] - m) / i_
        if own is None:
            del out["loo"]
        return out


def main(out):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    D = Dead()
    res = {"ka_score_vs_qmin": D.ka_score_vs_qmin, "zc": D.zc}
    assert D.ka_score_vs_qmin < 1e-9, res
    st = dict(np.load(os.path.join(R, "e323_best9persist_s0", "best9_model.npz"), allow_pickle=False))
    w_old = np.asarray(st["weights"], float)
    lift_old = float(np.asarray(st["lift"]).ravel()[0])
    masks = B9.block_masks()
    KI = {k: B9.KEYS.index(k) for k in ("ps", "prior", "oop5", "oopnu")}
    ACT = E9.ACTIVE
    # ---- e572 population ----
    bund = os.path.join(R, G8.BUND)
    index = json.load(open(os.path.join(os.environ.get("JP_ARMDIR", "e572_arms"), "index.json")))
    rows = {x["tag"]: (x["row0"], x["row1"]) for x in index["arms"]}
    shards = [os.path.join(bund, f"shard_{k}") for k in range(NSH)]
    ns_ = [len(np.load(os.path.join(s, "base.npy"))) for s in shards]
    N = int(sum(ns_))
    own = np.empty(N, dtype=np.int64)
    for t_, (r0, r1) in rows.items():
        own[r0:r1] = np.arange(r1 - r0) // G8.NPER
    arrs = [G8.load_five(os.path.join(s, "feat"), n) for s, n in zip(shards, ns_)]
    arr = {k: np.concatenate([a[k] for a in arrs], 0) for k in arrs[0]}

    def allowed(variant):
        def f(M):
            if variant == "ship":
                return None
            mk = np.ones((N, M), dtype=bool)
            mk[np.arange(N), own] = False
            return mk
        return f
    T = G8.base_columns(st, arr, masks, own, {"ship": allowed("ship"), "loo": allowed("loo")}, [])
    L = {k: np.concatenate([np.load(os.path.join(s, f"{k}.npy")) for s in shards]).astype(np.float64)
         for k in ("base", "flag", "ood_scores", "stein")}
    assert float(np.max(np.abs(T["ship"] @ w_old - L["base"])) / np.max(np.abs(L["base"]))) < 1e-9
    dc = D.columns(arr, own)
    for v in ("ship", "loo"):
        for k, j in KI.items():
            assert np.all(T[v][:, j] == 0.0), (v, k)
            T[v][:, j] = dc[v][k]
    r0, r1 = rows["none"]
    res["dead_on_e572_none"] = {k: {"median": float(np.median(dc["ship"][k][r0:r1])),
                                    "iqr": float(np.subtract(*np.percentile(dc["ship"][k][r0:r1], [75, 25])))}
                                for k in DEAD}
    print(f"[sanity] dead columns on e572 none: {json.dumps(res['dead_on_e572_none'])}  {time.time()-t0:.0f}s", flush=True)
    Zs = S7.streams()
    bn = np.load(A.BASE_NULL).astype(np.float64)
    ws = {s_: float(R9.op_spread(bn) / R9.op_spread(Zs[s_]["null"])) for s_ in Zs}
    eagg, netagg = E7.SPE20
    mn, ml = S7.host_null(), EB.lab_mix(eagg, netagg, "e577_labedge_s0", "spe20")
    for term in E9.XCF.split("+"):
        s_, a_ = term.split(":")
        mn, ml = mn + float(a_) * ws[s_] * Zs[s_]["null"], ml + float(a_) * ws[s_] * Zs[s_]["lab"]
    osp = R9.op_spread(np.load(os.path.join(R, netagg, "dep_mix_null.npy")).astype(np.float64))
    legs = L["ood_scores"] - MULT * L["stein"] + MULT * (osp / R9.op_spread(mn)) * ml - L["base"] - LAM * lift_old * L["flag"]
    Tn = T["ship"][r0:r1]
    ALL9 = list(range(9))

    def wvec(cols, wsub):
        w = np.zeros(9)
        w[cols] = wsub
        return w

    def fis(cols):
        wf = np.linalg.solve(np.cov(Tn[:, cols], rowvar=False), np.ones(len(cols)))
        return np.clip(wf, 0.0, None), wf
    fis5, fis5raw = fis(ACT)
    fis9, fis9raw = fis(ALL9)
    W = {"eq5": wvec(ACT, np.ones(5)), "fis5": wvec(ACT, fis5), "eq9": np.ones(9), "fis9": fis9}
    comp = {wn: json.load(open(os.path.join(R, "e710_compliant_assets_s1", f"{wn}_none", "compliant.json")))
            for wn in ("eq", "fis")}
    res["fis9_raw"], res["fis5_raw"] = fis9raw.tolist(), fis5raw.tolist()
    res["ka_fis5_vs_e709"] = float(np.max(np.abs(fis5 - np.asarray(comp["fis"]["w_active"]))))
    assert res["ka_fis5_vs_e709"] < 1e-9, res

    def scale(w):
        return float(R9.op_spread(bn) / R9.op_spread(Tn @ w))
    S = {k: scale(w) for k, w in W.items()}
    res["ka_s_eq5_vs_e709"] = abs(S["eq5"] - float(comp["eq"]["s"]))
    assert res["ka_s_eq5_vs_e709"] < 1e-9, res
    fused = {k: (S[k] * (T["ship"] @ w) + legs, S[k] * (T["loo"] @ w) + legs) for k, w in W.items()}
    detect = list(json.load(open(os.path.join(R, G8.E580, "e580.json")))["detectable"])
    rd = {k: {a: b for a, b in S7.reads(*v, rows, detect).items() if not a.startswith("table")} for k, v in fused.items()}
    e13 = json.load(open(os.path.join(R, "e713_hullmargin_s0", "e713.json")))
    res["ka_eq5_vs_e713"] = abs(rd["eq5"]["m_det_on"] - e13["builds"]["eq_none"]["m_det_on"])
    res["ka_fis5_vs_e713"] = abs(rd["fis5"]["m_det_on"] - e13["builds"]["fis_none"]["m_det_on"])
    assert res["ka_eq5_vs_e713"] < 1e-9 and res["ka_fis5_vs_e713"] < 1e-9, res
    # solo breadth of every column (z, one-sided high) for the record
    solo = {}
    for j, nm in enumerate(list(B9.KEYS) + ["filt", "coh"]):
        x = T["ship"][:, j]
        nul = x[r0:r1]
        thr = np.quantile(nul, 1.0 - BS.FPR)
        solo[nm] = float(np.mean([S7.tpr_grid(np.sort(x[rows[t][0]:rows[t][1]]), thr).mean() for t in detect]))
    res["solo_m_det"] = solo
    # backward elimination from eq9 (point estimates, reported only)
    cur = ALL9[:]
    path = []

    def m_on(cols):
        w = wvec(cols, np.ones(len(cols)))
        s = scale(w)
        return S7.reads(s * (T["ship"] @ w) + legs, s * (T["loo"] @ w) + legs, rows, detect)["m_det_on"]
    base_m = m_on(cur)
    while len(cur) > 1:
        trial = {j: m_on([c for c in cur if c != j]) for j in cur}
        jbest = max(trial, key=trial.get)
        path.append({"set": [int(c) for c in cur], "m_det_on": base_m, "drop": int(jbest), "after": trial[jbest]})
        if trial[jbest] < base_m:
            break
        cur = [c for c in cur if c != jbest]
        base_m = trial[jbest]
    res["be_path"], res["be_final"] = path, [int(c) for c in cur]
    keys = ["m_det_on", "w_det_on", "m_det_loo", "w_det_loo", "ind_loo_ratio"]
    boot = {k: {q: [] for q in keys} for k in W}
    rng = np.random.default_rng(20261014)
    for _ in range(int(os.environ.get("JP_B", "1000"))):
        idx = {t_: rng.integers(0, rows[t_][1] - rows[t_][0], rows[t_][1] - rows[t_][0]) for t_ in ["none"] + detect}
        rb = {k: S7.reads(*v, rows, detect, idx) for k, v in fused.items()}
        for k in W:
            for q in keys:
                boot[k][q].append(rb[k][q] - rb["eq5"][q])
    res["reads"], res["W"], res["S"] = rd, {k: v.tolist() for k, v in W.items()}, S
    res["contrast_vs_eq5"] = {k: {q: {"point": rd[k][q] - rd["eq5"][q], "lo": float(np.quantile(v, .025)),
                                      "hi": float(np.quantile(v, .975))} for q, v in d.items()} for k, d in boot.items()}
    assert max(abs(x) for v in res["contrast_vs_eq5"]["eq5"].values() for x in v.values()) == 0.0
    # ---- public arms (inference input only) ----
    po = os.path.join(R, PKG, "pkgout")
    base_t = np.load(os.path.join(po, "base.npy")).astype(np.float64)
    ood_t = np.load(os.path.join(po, "ood_scores.npy")).astype(np.float64)
    nt = len(base_t)
    arr_t = G8.load_five(os.path.join(po, "feat"), nt)
    T_t = G8.base_columns(st, arr_t, masks, np.zeros(nt, np.int64), {"ship": lambda M: None}, [])["ship"]
    res["ka_pkg_base_rel"] = float(np.max(np.abs(S["eq5"] * (T_t @ W["eq5"]) - base_t)) / np.max(np.abs(base_t)))
    assert res["ka_pkg_base_rel"] < 1e-12, res
    dt = D.columns(arr_t)["ship"]
    for k, j in KI.items():
        T_t[:, j] = dt[k]
    legs_t = ood_t - base_t
    specs = []
    for k in ("eq9", "fis9"):
        a = S[k] * (T_t @ W[k]) + legs_t
        assert a.shape == (nt,) and np.isfinite(a).all()
        np.save(os.path.join(out, f"arm_{k}_none.npy"), a)
        specs.append(f"arm_{k}_none={os.path.basename(out.rstrip('/'))}/arm_{k}_none.npy")
    json.dump(res, open(os.path.join(out, "e719.json"), "w"), indent=1, default=float)
    names = list(B9.KEYS) + ["filt", "coh"]
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write(f"dead zc {json.dumps(D.zc)}\nsanity e572 none {json.dumps(res['dead_on_e572_none'])}\n")
        fh.write("solo m_det " + " ".join(f"{k}={v:.4f}" for k, v in solo.items()) + "\n")
        fh.write(f"fis9_raw {np.round(fis9raw, 4).tolist()} (columns {names})\n")
        for k in W:
            r = rd[k]
            fh.write(f"{k:5s} s={S[k]:.4f} m_det_on={r['m_det_on']:.4f} w_det_on={r['w_det_on']:.4f} "
                     f"m_det_loo={r['m_det_loo']:.4f} w_det_loo={r['w_det_loo']:.4f} ratio={r['ind_loo_ratio']:.3f}\n")
            c = res["contrast_vs_eq5"][k]
            fh.write("  vs eq5 " + " ".join(f"{q} {v['point']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}]" for q, v in c.items())
                     + "\n")
        fh.write("BE path " + json.dumps([{"drop": names[p["drop"]], "m": round(p["m_det_on"], 4),
                                           "after": round(p["after"], 4)} for p in path])
                 + f" final {[names[c] for c in cur]}\n")
    print(open(os.path.join(out, "summary.txt")).read(), flush=True)
    try:
        p = subprocess.run([sys.executable, os.path.join(HERE, "package_any.py"), out, R] + specs,
                           capture_output=True, text=True)
        print(p.stdout[-600:] + p.stderr[-300:] + f"\n[*] package_any rc={p.returncode}", flush=True)
    except Exception as e:
        print(f"[!] package_any raised {e!r}", flush=True)
    print(f"[+] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
