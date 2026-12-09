"""e707_select.py OUT -- TRAINING-SIDE evidence for the final-build selection rule (pre-registered 10-07 00:25 UTC in
the project notes; decision 10-06: public-test statistics are retired as evidence).

QUESTION.  Within the server tie band T (961216 xcf+ztta_os .77286 · 957690 xcf .77185 · 957624 wit .77208), does each
add-on have TRAINING-side support?  R2: an add-on enters only if fused breadth is not lower AND held-out
leave-one-cosmology-out (LOO) InD exceedance is not higher, beyond the paired resolvability bound; else a = 0.
POPULATION (training maps only): e572's labelled set -- 2424 held-out InD TRAINING maps (realizations 232..255, true
cosmology = row // 24 within each arm) and 13 synthetic departure arms built on those same maps; the e572 bundle's
per-leg outputs on them.  NOTHING here loads a public-test or Phase-1-noisy-test array.
BUILDS (Stein mix on the L050 host, gauge606's arithmetic restricted to null/lab): L050 · wit zn_sq:1+zwj:.5 ·
xcf zx_cf:1+zwj:.5 · xcftta xcf+ztta_os:.5 · xcftta25 xcf+ztta_os:.25 (dose bracket, information only).
  stream weight w_s = op_spread(base null) / op_spread(stream null); dose c = op_spread(spe20 band-mix null) /
  op_spread(mix null) -- null = held-out InD TRAINING maps (BS rng 424242); every Mahalanobis on the TRAINING ref.
VARIANTS of the base (e588 protocol): ship (101 grid models) and loo (each map's own cosmology removed).
READS per build: on-grid m_det / w_det over e580's detectable families (TPR grid mean vs the build's own on-grid 'none');
off-grid m_det_loo / w_det_loo (loo InD and loo OoD vs the loo 'none'); InD exceedance of loo 'none' over the on-grid
'none' quantiles: metric-grid mean ratio and the q99 / q99.9 rates.  PAIRED BOOTSTRAP (B = JP_B, default 1000):
resample rows within 'none' and within each family (identical indices for every build) -> 95% interval of each
contrast (xcftta - xcf, xcftta25 - xcf, xcf - wit).
KNOWN ANSWERS (asserted): ship base == the bundle's base.npy (rel < 1e-9); on-grid L050 m_det/w_det == e580's L050 row
(abs < 1e-9); xcftta on-grid m_det/w_det == gauge606's .8422/.2181 (4 dp, e638 summary); a self-contrast through the
bootstrap is exactly 0 (no-op control); loo moves the 'none' base (it ran).
GATE 1: training maps only; every constant from TRAINING maps.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e309_blindspot as BS  # noqa: E402
import e466_actstream as A  # noqa: E402
import e479_actreaders as R9  # noqa: E402
import e587_seedL050 as E7  # noqa: E402
import e588_offgrid as G8  # noqa: E402
import e593_ensbreadth as EB  # noqa: E402
import e599_witbreadth as W9  # noqa: E402
import best9deploy as B9  # noqa: E402

R = os.path.join(HERE, "results")
NSH, MULT = 8, 0.85
BUILDS = {"L050": "", "wit": "zn_sq:1.0+zwj:0.5", "xcf": "zx_cf:1.0+zwj:0.5",
          "xcftta": "zx_cf:1.0+zwj:0.5+ztta_os:0.5", "xcftta25": "zx_cf:1.0+zwj:0.5+ztta_os:0.25"}
CONTRASTS = [("xcftta", "xcf"), ("xcftta25", "xcf"), ("xcf", "wit"), ("xcf", "xcf")]


def maha_pops(F, cols):
    m, L = W9.maha_fit(F["ref"][:, cols])
    return {p: np.sqrt((((F[p][:, cols] - m) @ L) ** 2).sum(1)) for p in ("null", "lab")}


def load_pops(run, pre, labrun):
    F = {p: np.load(os.path.join(R, run, f"{pre}_{p}.npy")).astype(np.float64) for p in ("ref", "null")}
    F["lab"] = np.concatenate([np.load(os.path.join(R, labrun, f"{pre}_lab_{k}.npy")) for k in range(NSH)]).astype(np.float64)
    return F


def streams():
    Z = {}
    Z["zn_sq"] = maha_pops(load_pops(W9.NLWFEAT, "fnlw", W9.NLWLAB), list(range(4, 8)))
    Z["zwj"] = maha_pops(load_pops(W9.DILFEAT, "fdil", W9.DILLAB), list(range(1, 12)))
    xr = "e615_crosswit_feats_spe20_s0"
    Z["zx_cf"] = maha_pops(load_pops(xr, "fx", xr), list(range(4, 10)))
    T = {p: np.load(os.path.join(R, "e638_ttastab_xcf_s0", f"tta_{p}.npy")) for p in ("ref", "null", "lab")}
    D = {p: (v[:, 1:, :2] - v[:, :1, :2]).reshape(len(v), -1).astype(np.float64) for p, v in T.items()}
    Z["ztta_os"] = maha_pops(D, list(range(D["ref"].shape[1])))
    return Z


def host_null():
    """E7.raw_mix's 'null' entry only (the L050 host mix on the held-out InD TRAINING null)."""
    eagg, netagg = E7.SPE20
    e5 = json.load(open(os.path.join(R, eagg, "e575.json")))
    w = {k: float(v) for k, v in e5["w"].items()}
    Fr = np.load(os.path.join(R, eagg, "fedge_ref.npy")).astype(np.float64)
    Fn = np.load(os.path.join(R, eagg, "fedge_null.npy")).astype(np.float64)
    mu, sd = float(Fr[:, 0].mean()), float(Fr[:, 0].std())
    em, eL = E7.maha_fit(Fr[:, 1:])
    zb1 = np.load(os.path.join(R, netagg, "dep_zb1_null.npy")).astype(np.float64)
    zg = np.abs(Fn[:, 0] - mu) / sd
    ze = np.sqrt((((Fn[:, 1:] - em) @ eL) ** 2).sum(1))
    return E7.A[0] * w["zg"] * zg + E7.A[1] * w["zb1"] * zb1 + E7.A[2] * w["ze"] * ze


def tpr_grid(scores_sorted, thr):
    return 1.0 - np.searchsorted(scores_sorted, thr, side="right") / len(scores_sorted)


def reads(fs, fl, rows, detect, idx=None):
    """fs/fl = fused ship / loo vectors over all rows; idx = optional {arm: row index array} (bootstrap)."""
    def arm(v, t):
        r0, r1 = rows[t]
        x = v[r0:r1]
        return x if idx is None else x[idx[t]]
    out = {}
    ns, nl = arm(fs, "none"), arm(fl, "none")
    for tag, v, nul in (("on", fs, ns), ("loo", fl, nl)):
        thr = np.quantile(nul, 1.0 - BS.FPR)
        tab = {t: float(tpr_grid(np.sort(arm(v, t)), thr).mean()) for t in detect}
        out[f"m_det_{tag}"] = float(np.mean(list(tab.values())))
        out[f"w_det_{tag}"] = float(min(tab.values()))
        if idx is None:
            out[f"table_{tag}"] = tab
    thr_on = np.quantile(ns, 1.0 - BS.FPR)
    exc = tpr_grid(np.sort(nl), thr_on)
    out["ind_loo_ratio"] = float(np.mean(exc / BS.FPR))
    out["ind_loo_q99"] = float((nl > np.quantile(ns, 0.99)).mean())
    out["ind_loo_q999"] = float((nl > np.quantile(ns, 0.999)).mean())
    return out


def main(out):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    nb = int(os.environ.get("JP_B", "1000"))
    st = dict(np.load(os.path.join(G8.ASSETS, "best9_model.npz"), allow_pickle=False))
    w = np.asarray(st["weights"], float)
    masks = B9.block_masks()
    bund = os.path.join(R, G8.BUND)
    index = json.load(open(os.path.join(os.environ.get("JP_ARMDIR", "e572_arms"), "index.json")))
    shards = [os.path.join(bund, f"shard_{k}") for k in range(NSH)]
    ns_ = [len(np.load(os.path.join(s, "base.npy"))) for s in shards]
    arrs = [G8.load_five(os.path.join(s, "feat"), n) for s, n in zip(shards, ns_)]
    arr = {k: np.concatenate([a[k] for a in arrs], 0) for k in arrs[0]}
    base_b = np.concatenate([np.load(os.path.join(s, "base.npy")) for s in shards]).astype(np.float64)
    ood = np.concatenate([np.load(os.path.join(s, "ood_scores.npy")) for s in shards]).astype(np.float64)
    stb = np.concatenate([np.load(os.path.join(s, "stein.npy")) for s in shards]).astype(np.float64)
    N = len(ood)
    rows = {x["tag"]: (x["row0"], x["row1"]) for x in index["arms"]}
    own = np.empty(N, dtype=np.int64)
    for t, (r0, r1) in rows.items():
        own[r0:r1] = np.arange(r1 - r0) // G8.NPER
    assert own.max() == 100

    def allowed(variant):
        def f(M):
            if variant == "ship":
                return None
            mk = np.ones((N, M), dtype=bool)
            mk[np.arange(N), own] = False
            return mk
        return f

    T = G8.base_columns(st, arr, masks, own, {"ship": allowed("ship"), "loo": allowed("loo")}, [])
    base_s, base_l = T["ship"] @ w, T["loo"] @ w
    ka = {"ship_base_vs_bundle_maxrel": float(np.max(np.abs(base_s - base_b)) / np.max(np.abs(base_b)))}
    r0, r1 = rows["none"]
    ka["loo_moves_none_frac"] = float((np.abs(base_l[r0:r1] - base_s[r0:r1]) > 1e-9).mean())
    print(f"[ka] base {ka}  {time.time()-t0:.0f}s", flush=True)
    assert ka["ship_base_vs_bundle_maxrel"] < 1e-9 and ka["loo_moves_none_frac"] > 0.5, ka

    Z = streams()
    bn = np.load(A.BASE_NULL).astype(np.float64)
    ws = {s: float(R9.op_spread(bn) / R9.op_spread(Z[s]["null"])) for s in Z}
    eagg, netagg = E7.SPE20
    hn = host_null()
    hl = EB.lab_mix(eagg, netagg, "e577_labedge_s0", "spe20")
    assert len(hl) == N and all(len(Z[s]["lab"]) == N for s in Z), (len(hl), N)
    osp = R9.op_spread(np.load(os.path.join(R, netagg, "dep_mix_null.npy")).astype(np.float64))
    e580 = json.load(open(os.path.join(R, G8.E580, "e580.json")))
    detect = list(e580["detectable"])
    fused = {}
    res = {"ka": ka, "w": ws, "builds": {}, "contrasts": {}}
    for name, spec in BUILDS.items():
        mn, ml = hn.copy(), hl.copy()
        for term in [t for t in spec.split("+") if t]:
            s, a = term.split(":")
            mn, ml = mn + float(a) * ws[s] * Z[s]["null"], ml + float(a) * ws[s] * Z[s]["lab"]
        c = osp / R9.op_spread(mn)
        fs = ood - MULT * stb + MULT * c * ml
        fl = fs + (base_l - base_s)
        fused[name] = (fs, fl)
        rd = reads(fs, fl, rows, detect)
        rd["c"] = float(c)
        res["builds"][name] = rd
    ka["L050_on_vs_e580"] = float(max(abs(res["builds"]["L050"]["table_on"][t] - e580["table"]["L050"][t]) for t in detect))
    x = res["builds"]["xcftta"]
    ka["xcftta_vs_gauge606"] = [round(x["m_det_on"], 4), round(x["w_det_on"], 4)]
    print(f"[ka] {ka}", flush=True)
    assert ka["L050_on_vs_e580"] < 1e-9, ka
    assert ka["xcftta_vs_gauge606"] == [0.8422, 0.2181], ka
    # paired bootstrap over rows (identical indices for every build)
    rng = np.random.default_rng(20261007)
    keys = ["m_det_on", "w_det_on", "m_det_loo", "w_det_loo", "ind_loo_ratio", "ind_loo_q99", "ind_loo_q999"]
    boot = {f"{a}-{b}": {k: [] for k in keys} for a, b in CONTRASTS}
    arms_used = ["none"] + detect
    for bi in range(nb):
        idx = {t: rng.integers(0, rows[t][1] - rows[t][0], rows[t][1] - rows[t][0]) for t in arms_used}
        rb = {name: reads(*fused[name], rows, detect, idx) for name in {n for pair in CONTRASTS for n in pair}}
        for a, b in CONTRASTS:
            for k in keys:
                boot[f"{a}-{b}"][k].append(rb[a][k] - rb[b][k])
    for cname, d in boot.items():
        a, b = cname.split("-")
        res["contrasts"][cname] = {k: {"point": res["builds"][a][k] - res["builds"][b][k],
                                       "lo": float(np.quantile(v, 0.025)), "hi": float(np.quantile(v, 0.975))}
                                   for k, v in d.items()}
    selfc = res["contrasts"]["xcf-xcf"]
    ka["noop_selfcontrast_maxabs"] = float(max(max(abs(v["point"]), abs(v["lo"]), abs(v["hi"])) for v in selfc.values()))
    assert ka["noop_selfcontrast_maxabs"] == 0.0, ka
    lines = [f"ka {json.dumps(ka)}", f"B {nb} detect {detect}"]
    for name, rd in res["builds"].items():
        lines.append(f"{name:9s} c={rd['c']:.4f} on m_det={rd['m_det_on']:.4f} w_det={rd['w_det_on']:.4f} | loo m_det="
                     f"{rd['m_det_loo']:.4f} w_det={rd['w_det_loo']:.4f} | InD loo ratio={rd['ind_loo_ratio']:.3f} "
                     f"q99={rd['ind_loo_q99']:.4f} q999={rd['ind_loo_q999']:.4f}")
    for cname, d in res["contrasts"].items():
        lines.append(f"contrast {cname}: " + " ".join(f"{k} {v['point']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}]"
                                                      for k, v in d.items()))
    res["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    json.dump(res, open(os.path.join(out, "e707.json"), "w"), indent=1, default=float)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
