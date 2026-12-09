"""e724_comb9.py OUT -- LABEL-FREE per-map column COMBINERS for the 9-column compliant base (10-08).

WHY.  eq9 sums nine InD-standardised columns with weight 1, so a departure that moves one or two columns strongly is
diluted by seven that do not move (the four restored columns are weak on every synthetic family: KC133).  A label-free
'any column is extreme' combiner (Tippett-like) needs no weights fitted on anything:
  lse_tau  = tau * log sum_j exp(z_j / tau)        (tau in TAUS; tau -> 0 is max_j z_j, tau -> inf is the sum + const)
  top3     = mean of the 3 largest z_j
  pos      = sum_j max(z_j, 0)
z_j = the eq9 store's columns (each already z-scored on held-out InD TRAINING maps; the store's weights are s_eq9 x 1).
Each combiner c is rescaled by s_c = op_spread(BASE_NULL) / op_spread(c on e572 'none') (e709's scale rule), legs as e723
at m = 0.85, no hull.
PRE-REGISTERED (10-08 ~09:10 UTC, before this runs): a combiner PASSES iff vs eq9 (sum) on e572 (paired bootstrap 95%)
m_det_on and w_det_on are not resolvably lower AND ind_loo_ratio is not resolvably higher.  Server reads (<= 2): the two
passing combiners with the largest m_det_on point above eq9's.  A read ships only via R1-R4 (+ a gated bundle by 10-10 18:00).
PUBLIC ARMS (inference input only): the installed eq9_none bundle's own features -> T9 (old-store columns + deadcols on the
e720 store) -> combiner -> + the bundle's own legs.
KNOWN ANSWERS (asserted): s_eq9 T9 @ 1 == pkgout base (rel < 1e-12); the sum arm's e572 reads == e721 eq9_none; lse at
tau = 1e6 matches sum + const in rank (Spearman 1 on e572 'none'); self-contrast == 0.
GATE 1: TRAINING maps only for every read; public maps are inference input for the arms.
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
import deadcols as DC  # noqa: E402
import e466_actstream as A  # noqa: E402
import e479_actreaders as R9  # noqa: E402
import e587_seedL050 as E7  # noqa: E402
import e588_offgrid as G8  # noqa: E402
import e593_ensbreadth as EB  # noqa: E402
import e707_select as S7  # noqa: E402
import e709_compliant as E9  # noqa: E402
import e719_support as E19  # noqa: E402

R = os.path.join(HERE, "results")
E721 = os.path.join(R, "e721_hull9_s0")
E720 = os.path.join(R, "e720_deadassets_s0")
PKG = os.path.join(R, "e714_compliant_pkgfull2_eq9_none_s0", "pkgout")
NSH, MULT, LAM = 8, 0.85, 2.0
KEYS = ["m_det_on", "w_det_on", "m_det_loo", "w_det_loo", "ind_loo_ratio"]
TAUS = (0.5, 1.0, 2.0, 4.0)


def lse(Z, tau):
    m = Z.max(1, keepdims=True)
    return (m[:, 0] + tau * np.log(np.exp((Z - m) / tau).sum(1))) if tau < 1e5 else Z.sum(1)


def combs(Z):
    out = {"sum": Z.sum(1)}
    for t in TAUS:
        out[f"lse{t:g}".replace(".", "p")] = lse(Z, t)
    out["top3"] = np.sort(Z, 1)[:, -3:].mean(1)
    out["pos"] = np.clip(Z, 0.0, None).sum(1)
    return out


def main(out):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    nb = int(os.environ.get("JP_B", "400"))
    e21 = json.load(open(os.path.join(E721, "e721.json")))
    index = json.load(open(os.path.join(os.environ.get("JP_ARMDIR", "e572_arms"), "index.json")))
    rows = {x["tag"]: (x["row0"], x["row1"]) for x in index["arms"]}
    st = dict(np.load(os.path.join(R, "e323_best9persist_s0", "best9_model.npz"), allow_pickle=False))
    w_old = np.asarray(st["weights"], float)
    lift_old = float(np.asarray(st["lift"]).ravel()[0])
    masks = B9.block_masks()
    KI = {k: B9.KEYS.index(k) for k in DC.DEAD}
    bund = os.path.join(R, G8.BUND)
    shards = [os.path.join(bund, f"shard_{k}") for k in range(NSH)]
    ns_ = [len(np.load(os.path.join(s, "base.npy"))) for s in shards]
    N = int(sum(ns_))
    own = np.empty(N, dtype=np.int64)
    for t, (r0, r1) in rows.items():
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
    D = E19.Dead()
    dc = D.columns(arr, own)
    for v in ("ship", "loo"):
        for k, j in KI.items():
            assert np.all(T[v][:, j] == 0.0), (v, k)
            T[v][:, j] = dc[v][k]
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
    r0, r1 = rows["none"]
    detect = list(json.load(open(os.path.join(R, G8.E580, "e580.json")))["detectable"])
    Cs, Cl = combs(T["ship"]), combs(T["loo"])
    res = {"ka": {}, "taus": list(TAUS)}
    sc = {k: float(R9.op_spread(bn) / R9.op_spread(Cs[k][r0:r1])) for k in Cs}
    res["scale"] = sc
    big = lse(T["ship"][r0:r1], 1e4)
    res["ka"]["lse_bigtau_vs_sum_rank"] = float(np.corrcoef(np.argsort(np.argsort(big)),
                                                            np.argsort(np.argsort(Cs["sum"][r0:r1])))[0, 1])
    assert res["ka"]["lse_bigtau_vs_sum_rank"] > 0.9999, res
    arms = {k: (sc[k] * Cs[k] + legs, sc[k] * Cl[k] + legs) for k in Cs}
    reads = {k: {q: x for q, x in S7.reads(*v, rows, detect).items() if not q.startswith("table")} for k, v in arms.items()}
    res["ka"]["sum_vs_e721"] = abs(reads["sum"]["m_det_on"] - e21["builds"]["eq9_none"]["m_det_on"])
    assert res["ka"]["sum_vs_e721"] < 1e-9, res
    print(f"[ka] {json.dumps(res['ka'])}  {time.time()-t0:.0f}s", flush=True)
    boot = {k: {q: [] for q in KEYS} for k in arms}
    rng = np.random.default_rng(20261024)
    for b in range(nb):
        idx = {t: rng.integers(0, rows[t][1] - rows[t][0], rows[t][1] - rows[t][0]) for t in ["none"] + detect}
        rb = {k: S7.reads(*v, rows, detect, idx) for k, v in arms.items()}
        for k in arms:
            for q in KEYS:
                boot[k][q].append(rb[k][q] - rb["sum"][q])
        if b % 100 == 0:
            print(f"[boot] {b}/{nb}  {time.time()-t0:.0f}s", flush=True)
    res["reads"] = reads
    c = res["contrast_vs_sum"] = {k: {q: {"point": reads[k][q] - reads["sum"][q], "lo": float(np.quantile(v, .025)),
                                          "hi": float(np.quantile(v, .975))} for q, v in d.items()} for k, d in boot.items()}
    res["ka"]["selfcontrast"] = float(max(max(abs(x) for x in v.values()) for v in c["sum"].values()))
    assert res["ka"]["selfcontrast"] == 0.0, res
    res["passes"] = {k: bool(c[k]["m_det_on"]["hi"] >= 0 and c[k]["w_det_on"]["hi"] >= 0 and c[k]["ind_loo_ratio"]["lo"] <= 0)
                     for k in arms if k != "sum"}
    cand = sorted([k for k, ok in res["passes"].items() if ok and c[k]["m_det_on"]["point"] > 0],
                  key=lambda k: -c[k]["m_det_on"]["point"])
    res["server_picks"] = cand[:2]
    # ---- public arms (inference input only) ----
    P = {k: np.load(os.path.join(PKG, f"{k}.npy")).astype(np.float64) for k in ("ood_scores", "base")}
    nt = len(P["base"])
    arr_t = G8.load_five(os.path.join(PKG, "feat"), nt)
    T_t = G8.base_columns(st, arr_t, masks, np.zeros(nt, np.int64), {"ship": lambda M: None}, [])["ship"]
    st9 = dict(np.load(os.path.join(E720, "eq9_none", "best9_model.npz"), allow_pickle=False))
    dt = DC.columns(st9, arr_t["emb"], arr_t["ps"], arr_t["f2"], arr_t["scat"], masks)
    for k, j in KI.items():
        T_t[:, j] = dt[k]
    res["ka"]["public_base_rel"] = float(np.max(np.abs(T_t @ np.asarray(st9["weights"], float) - P["base"]))
                                         / np.max(np.abs(P["base"])))
    assert res["ka"]["public_base_rel"] < 1e-12, res
    legs_t = P["ood_scores"] - P["base"]
    Ct = combs(T_t)
    specs = []
    for k in res["server_picks"]:
        arm = sc[k] * Ct[k] + legs_t
        assert np.isfinite(arm).all() and arm.shape == (10000,)
        np.save(os.path.join(out, f"arm_eq9_{k}.npy"), arm)
        specs.append(f"arm_eq9_{k}={os.path.basename(out.rstrip('/'))}/arm_eq9_{k}.npy")
    json.dump(res, open(os.path.join(out, "e724.json"), "w"), indent=1, default=float)
    lines = [f"ka {json.dumps(res['ka'])}", f"sum m_det_on={reads['sum']['m_det_on']:.4f} w_det_on={reads['sum']['w_det_on']:.4f} "
             f"ratio={reads['sum']['ind_loo_ratio']:.3f}"]
    for k in arms:
        if k == "sum":
            continue
        lines.append(f"{k:7s} pass={int(res['passes'][k])} " + " ".join(
            f"{q} {c[k][q]['point']:+.4f} [{c[k][q]['lo']:+.4f},{c[k][q]['hi']:+.4f}]" for q in KEYS))
    lines.append(f"server_picks {json.dumps(res['server_picks'])}")
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    if specs:
        try:
            p = subprocess.run([sys.executable, os.path.join(HERE, "package_any.py"), out,
                                os.path.dirname(os.path.abspath(out.rstrip("/")))] + specs, capture_output=True, text=True)
            print(p.stdout[-800:] + p.stderr[-300:] + f"\n[*] package_any rc={p.returncode}", flush=True)
        except Exception as e:
            print(f"[!] package_any raised {e!r}", flush=True)
    print(f"[+] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
