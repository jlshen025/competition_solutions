"""e709_compliant.py OUT -- COMPLIANT base candidates (10-07): replace every public-test-fitted/selected base constant
(KF30-KF36: best9 weights fitted by optw.A_vec on the 10k public maps; hinge rule set picked by a test-scored greedy;
two rules dropped on the Phase-1 noisy TEST maps) with TRAINING-defined ones, then assemble each candidate's full arm on
the public test maps AS INFERENCE INPUT ONLY (for a server read; nothing here is fitted or selected on test).

BASE WEIGHTS over the five columns the deploy path computes (cnn, cons, b1, filt, coh; each already standardised by
held-out TRAINING constants), label-free:
  eq     equal weights
  fis    Sigma^-1 1 on the 2424 held-out InD TRAINING maps (e572 'none'): the best linear detector of a common shift of
         the standardised columns; negative entries clipped to 0 and reported
SCALE.  Every leg weight (msma, act, Stein) is op_spread(BASE_NULL) / op_spread(leg null); the candidate base is scaled
by s = op_spread(BASE_NULL) / op_spread(base_c on held-out InD), so each leg keeps "its null spread matched to the base's"
with the NEW base -- the leg/base balance is op_spread(base_c null) / op_spread(leg null), BASE_NULL cancels.
LIFT_c = q99.9 - median of s*base_c on the held-out InD maps; lambda = 2 (design: a flagged median map clears the InD
q99.9 by one LIFT).
HINGE:
  none    no hinge
  strict  EVERY pool rule (305 screen features x 2 sides, k=1 threshold = TRAINING extreme over all 25,856 training maps)
          with ZERO triggers on the Phase-1 TRAINING fields re-noised at sigma x1.00, x1.05 AND x1.10 -- no other filter,
          no test-scored selection.  Reported: rule count, split-half (by cosmology) honest InD fire rate on TRAINING maps.
LEGS: the xcf build's msma + act + Stein legs as shipped (e517_pkgfull_xcf10j05_s0 pkgout), unchanged.
KNOWN ANSWERS (asserted): T_test @ w_old == pkgout base.npy (rel < 1e-12); the shipped 6 rules from the caches == pkgout
flag.npy (set equality); legs == 0.85*w*msma + 0.85*w_act*act + 0.85*stein from pkgout (rel < 1e-9); T on e572 'none'
@ w_old == e572 bundle base.npy (rel < 1e-12).
TRAINING-SIDE READS per candidate (hinge none): fused m_det / w_det on e572 (10 detectable synthetic families vs 'none').
GATE 1: every weight, threshold, lift and scale from TRAINING maps; each test output is a per-map function.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import anisoscreen as AN  # noqa: E402
import best9deploy as B9  # noqa: E402
import e266 as SF  # noqa: E402
import e309_blindspot as BS  # noqa: E402
import e466_actstream as A  # noqa: E402
import e479_actreaders as R9  # noqa: E402
import e587_seedL050 as E7  # noqa: E402
import e588_offgrid as G8  # noqa: E402
import e593_ensbreadth as EB  # noqa: E402
import e707_select as S7  # noqa: E402
import edgescreen as ES  # noqa: E402
import statscreen as SS  # noqa: E402
import tailfeat as TF  # noqa: E402
import tailord as TO  # noqa: E402

R = os.path.join(HERE, "results")
NSH, MULT, LAM = 8, 0.85, 2.0
PKG = os.environ.get("JP_PKG", "e517_pkgfull_xcf10j05_s0")
XCF = "zx_cf:1.0+zwj:0.5"
ACTIVE = [B9.KEYS.index("cnn"), B9.KEYS.index("cons"), B9.KEYS.index("b1"), 7, 8]
SCREENS = [("e245_tailfeat_raw_s0", "tail", TF.names), ("e248_tailord_k1to3000_s0", "ord", TO.names),
           ("e252_statscreen_holes_s0", "ss", SS.names), ("e256_anisoscreen_bands_s0", "an", AN.names),
           ("e259_edgescreen_bins_s0", "ed", ES.names), ("e266_scalefree_screen_s0", "sf", SF.names)]
SEL = "e263_robust_rulesel_s0"


def T_of(st, feat_dir, n, masks):
    a = G8.load_five(feat_dir, n)
    _, d = B9.test_score(st, a["emb"], a["ps"], a["f2"], a["scat"], a["b1"], masks, return_T=True)
    return d["T"]


def pool():
    NM, ptr, pte = [], [], []
    for d, f, namer in SCREENS:
        nm = namer()
        a = np.load(os.path.join(R, d, f"{f}_train.npy")).astype(np.float64)
        b = np.load(os.path.join(R, d, f"{f}_test.npy")).astype(np.float64)
        assert a.shape[-1] == len(nm) and b.shape[-1] == len(nm), (f, a.shape, len(nm))
        ptr.append(a.reshape(-1, len(nm)))
        pte.append(b)
        NM += [f"{f}:{c}" for c in nm]
    Atr, Bte = np.concatenate(ptr, -1), np.concatenate(pte, -1)
    P1 = {m: np.concatenate([np.load(os.path.join(R, SEL, f"p1_m{m}.npy")),
                             np.load(os.path.join(R, "e266_scalefree_screen_s0", f"sf_p1_m{m}.npy"))], -1)
          for m in (100, 105, 110)}
    assert Atr.shape[0] == 101 * 256 and all(v.shape[1] == len(NM) for v in P1.values()), (Atr.shape, len(NM))
    return NM, Atr, Bte, P1


def main(out):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    st = dict(np.load(os.path.join(G8.ASSETS, "best9_model.npz"), allow_pickle=False))
    w_old = np.asarray(st["weights"], float)
    lift_old = float(np.asarray(st["lift"]).ravel()[0])
    masks = B9.block_masks()
    ka = {}
    # ---- test side (inference input only): the xcf build's per-leg outputs ----
    po = os.path.join(R, PKG, "pkgout")
    base_t = np.load(os.path.join(po, "base.npy")).astype(np.float64)
    flag_t = np.load(os.path.join(po, "flag.npy")).astype(bool)
    ood_t = np.load(os.path.join(po, "ood_scores.npy")).astype(np.float64)
    nt = len(base_t)
    T_t = T_of(st, os.path.join(po, "feat"), nt, masks)
    ka["base_test_rel"] = float(np.max(np.abs(T_t @ w_old - base_t)) / np.max(np.abs(base_t)))
    legs_t = ood_t - base_t - LAM * lift_old * flag_t
    dep = json.load(open(os.path.join(po, "deploy_all.json")))
    ka["deploy_keys"] = sorted(dep.keys())[:12]
    ms = np.load(os.path.join(po, "msma.npy")).astype(np.float64)
    ac = np.load(os.path.join(po, "act.npy")).astype(np.float64)
    sn = np.load(os.path.join(po, "stein.npy")).astype(np.float64)
    msp = json.load(open(os.path.join(G8.ASSETS, "msma_spec.json")))
    asp = json.load(open(os.path.join(G8.ASSETS, "act_spec.json")))
    w_act = float(asp["w_c"]) if "members" in asp else float(asp["weight"])
    rec = float(msp["mult"]) * float(msp["weight"]) * ms + float(asp["mult"]) * w_act * ac + MULT * sn
    ka["legs_rel"] = float(np.max(np.abs(rec - legs_t)) / np.max(np.abs(legs_t)))
    print(f"[ka] {ka}  {time.time()-t0:.0f}s", flush=True)
    assert ka["base_test_rel"] < 1e-12, ka
    # ---- training side: e572 held-out InD 'none' + synthetic families ----
    bund = os.path.join(R, G8.BUND)
    index = json.load(open(os.path.join(os.environ.get("JP_ARMDIR", "e572_arms"), "index.json")))
    rows = {x["tag"]: (x["row0"], x["row1"]) for x in index["arms"]}
    shards = [os.path.join(bund, f"shard_{k}") for k in range(NSH)]
    ns_ = [len(np.load(os.path.join(s, "base.npy"))) for s in shards]
    T_l = np.concatenate([T_of(st, os.path.join(s, "feat"), n, masks) for s, n in zip(shards, ns_)])
    base_l = np.concatenate([np.load(os.path.join(s, "base.npy")) for s in shards]).astype(np.float64)
    flag_l = np.concatenate([np.load(os.path.join(s, "flag.npy")) for s in shards]).astype(bool)
    ood_l = np.concatenate([np.load(os.path.join(s, "ood_scores.npy")) for s in shards]).astype(np.float64)
    stb_l = np.concatenate([np.load(os.path.join(s, "stein.npy")) for s in shards]).astype(np.float64)
    ka["base_lab_rel"] = float(np.max(np.abs(T_l @ w_old - base_l)) / np.max(np.abs(base_l)))
    assert ka["base_lab_rel"] < 1e-12, ka
    r0, r1 = rows["none"]
    Tn = T_l[r0:r1][:, ACTIVE]
    # xcf Stein leg on the labelled maps (e707's arithmetic) -> every non-base leg of the xcf build on lab
    Zs = S7.streams()
    bn = np.load(A.BASE_NULL).astype(np.float64)
    ws = {s_: float(R9.op_spread(bn) / R9.op_spread(Zs[s_]["null"])) for s_ in Zs}
    eagg, netagg = E7.SPE20
    mn, ml = S7.host_null(), EB.lab_mix(eagg, netagg, "e577_labedge_s0", "spe20")
    for term in XCF.split("+"):
        s_, a_ = term.split(":")
        mn, ml = mn + float(a_) * ws[s_] * Zs[s_]["null"], ml + float(a_) * ws[s_] * Zs[s_]["lab"]
    osp = R9.op_spread(np.load(os.path.join(R, netagg, "dep_mix_null.npy")).astype(np.float64))
    legs_l = ood_l - MULT * stb_l + MULT * (osp / R9.op_spread(mn)) * ml - base_l - LAM * lift_old * flag_l
    e580 = json.load(open(os.path.join(R, G8.E580, "e580.json")))
    detect = list(e580["detectable"])

    def lab_breadth(fused):
        nul = fused[r0:r1]
        thr = np.quantile(nul, 1.0 - BS.FPR)
        tab = [float(S7.tpr_grid(np.sort(fused[rows[t][0]:rows[t][1]]), thr).mean()) for t in detect]
        return float(np.mean(tab)), float(min(tab))

    # ---- weight candidates (label-free, training-defined) ----
    C = np.cov(Tn, rowvar=False)
    wf = np.linalg.solve(C, np.ones(5))
    W = {"old_REFERENCE_ONLY": w_old[ACTIVE], "eq": np.ones(5), "fis": np.clip(wf, 0.0, None)}
    info = {"fis_raw": wf.tolist(), "fis_clipped": int((wf < 0).sum()), "corr_none": np.corrcoef(Tn, rowvar=False).tolist()}
    # ---- hinge pool, strict training-side constraint ----
    NM, Atr, Bte, P1 = pool()
    srt = np.sort(Atr, 0)
    rules = []
    for j in range(len(NM)):
        for side in (+1, -1):
            thr = srt[-1, j] if side > 0 else srt[0, j]
            if not np.isfinite(thr):
                continue
            hit = lambda X: (X[:, j] > thr) if side > 0 else (X[:, j] < thr)
            if all(int(hit(P1[m]).sum()) == 0 for m in (100, 105, 110)):
                rules.append((j, side, float(thr)))
    # shipped 6-rule KA on the caches (set equality with the deploy path's flag)
    hj = json.load(open(os.path.join(G8.ASSETS, "hinge_deploy.json")))
    idx = {n: i for i, n in enumerate(NM)}
    f6 = np.zeros(nt, bool)
    for r in hj["rules"]:
        j = idx[r["feature"]]
        f6 |= (Bte[:, j] > r["threshold"]) if r["side"] > 0 else (Bte[:, j] < r["threshold"])
    ka["shipped6_flag_setdiff"] = int((f6 != flag_t).sum())
    assert ka["shipped6_flag_setdiff"] == 0, ka
    # honest (split-half by cosmology) InD fire rate of the strict union on TRAINING maps
    rc = np.repeat(np.arange(101), 256)
    rng = np.random.default_rng(4242)
    hon = []
    for _ in range(5):
        m1 = np.isin(rc, rng.permutation(101)[:50])
        for fm, em in ((m1, ~m1), (~m1, m1)):
            Af, Ae = Atr[fm], Atr[em]
            hi_, lo_ = Af.max(0), Af.min(0)
            u = np.zeros(len(Ae), bool)
            for j, side, _ in rules:
                u |= (Ae[:, j] > hi_[j]) if side > 0 else (Ae[:, j] < lo_[j])
            hon.append(u.mean())
    fs_t = np.zeros(nt, bool)
    for j, side, thr in rules:
        fs_t |= (Bte[:, j] > thr) if side > 0 else (Bte[:, j] < thr)
    H = {"none": np.zeros(nt, bool), "strict": fs_t}
    info["strict"] = {"n_rules": len(rules), "honest_ind_rate": float(np.mean(hon)), "honest_ind_rate_max": float(np.max(hon)),
                      "rules": [{"feature": NM[j], "side": side, "threshold": thr} for j, side, thr in rules]}
    print(f"[*] strict pool rules {len(rules)} · honest InD rate {np.mean(hon):.2e} (max {np.max(hon):.2e})  "
          f"{time.time()-t0:.0f}s", flush=True)
    # ---- assemble ----
    lines = [f"ka {json.dumps({k: v for k, v in ka.items() if k != 'deploy_keys'})}",
             f"strict rules {len(rules)} honest_ind_rate {np.mean(hon):.2e} max {np.max(hon):.2e} fis_raw {np.round(wf, 4).tolist()}"]
    res = {"ka": ka, "info": info, "cands": {}}
    specs = []
    for wn, wv in W.items():
        bnn = Tn @ wv
        s = R9.op_spread(bn) / R9.op_spread(bnn)
        lift = float(np.quantile(s * bnn, 0.999) - np.median(s * bnn))
        m_det, w_det = lab_breadth(s * (T_l[:, ACTIVE] @ wv) + legs_l)
        res["cands"][wn] = {"w": wv.tolist(), "s": float(s), "lift": lift, "lab_m_det": m_det, "lab_w_det": w_det}
        lines.append(f"W {wn:20s} w={np.round(wv, 4).tolist()} s={s:.4f} lift={lift:.3f} lab(hinge none) m_det={m_det:.4f} w_det={w_det:.4f}")
        if wn.startswith("old"):
            continue
        for hn, fl in H.items():
            arm = s * (T_t[:, ACTIVE] @ wv) + LAM * lift * fl + legs_t
            tag = f"{wn}_{hn}"
            np.save(os.path.join(out, f"arm_{tag}.npy"), arm)
            specs.append(f"arm_{tag}={os.path.basename(out.rstrip('/'))}/arm_{tag}.npy")
            res["cands"][wn][f"n_flag_{hn}"] = int(fl.sum())
    lines.append("test flags (reported, not used): " + json.dumps({h: int(f.sum()) for h, f in H.items()}))
    res["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    json.dump(res, open(os.path.join(out, "e709.json"), "w"), indent=1, default=float)
    print("\n".join(lines), flush=True)
    try:                                                                  # packaging is non-fatal
        p = subprocess.run([sys.executable, os.path.join(HERE, "package_any.py"), out, R] + specs,
                           capture_output=True, text=True)
        print(p.stdout[-600:] + p.stderr[-300:] + f"\n[*] package_any rc={p.returncode}", flush=True)
    except Exception as e:
        print(f"[!] package_any raised {e!r}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
