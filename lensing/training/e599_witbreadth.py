"""e599_witbreadth.py OUT -- ONE table of all three gauges for Stein-WITNESS add-ons on the shipped L050 mix (10-02):
nonlinear witnesses (e598 zn_*) and dilation witnesses (e595 zw*), alone and combined, at doses beyond e598's sweep.

Per arm  mix = L050 + sum_s a_s w_s z_s  (e595's per-ARM dose rule: c = op_spread(shipped null) / op_spread(mix null));
gauges: (1) public tail  test>q999 of c*mix at its null q99.9, organizer-noised q99.9, top-3048 swaps vs the L050
deliverable; (2) fused labelled breadth over e572's 15 C_l-restored families (e596's construction); (3) fused
organizer-noised InD exceedance ratio (e596's).  JP_ARMS = ';'-list of '+'-joined 'stream:a' terms.
Streams rebuilt from TRAINING constants exactly as e598/e595 build them.
KNOWN ANSWERS (asserted): every stream weight equals e598's / e595's (rel < 1e-12); arm 'zn_sq:0.5' equals e598's
arm_L050_zn_sq_a0500.npy and 'zwj:0.5' equals e595's arm_zwj_a0500.npy (rel < 1e-12) when listed; the L050 lab row
equals e580's table and its org row e583's (abs < 1e-9).  Nothing is fitted on test; every constant from TRAINING maps.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e309_blindspot as BS  # noqa: E402
import e466_actstream as A  # noqa: E402
import e479_actreaders as R9  # noqa: E402
import e572_labelled as LB  # noqa: E402
import e587_seedL050 as E7  # noqa: E402
import e593_ensbreadth as EB  # noqa: E402

R = os.path.join(HERE, "results")
NSH = 8
MULT = 0.85
NLWFEAT = os.environ.get("JP_NLWFEAT", "e598_steinnlw_feats_spe20_s0")
NLWLAB = os.environ.get("JP_NLWLAB", "e598_steinnlw_lab_spe20_s0")
NLWAGG = os.environ.get("JP_NLWAGG", "e598_steinnlw_agg_spe20_s0")
DILFEAT = os.environ.get("JP_DILFEAT", "e595_steindil_feats_spe20_s0")
DILLAB = os.environ.get("JP_DILLAB", "e595_steindil_lab_spe20_s0")
DILAGG = os.environ.get("JP_DILAGG", "e595_steindil_agg2_spe20_s0")
ARMS = [a for a in os.environ.get("JP_ARMS", "zn_sq:0.5;zwj:0.5").split(";") if a]
NS, PHIS = 4, ("lin", "sq", "cube", "tanh")


def maha_fit(X, ridge=1e-9):
    m = X.mean(0)
    C = np.cov(X, rowvar=False)
    C = C + ridge * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    return m, np.linalg.cholesky(np.linalg.inv(C))


def tagof(spec):
    return "_".join(f"{s}{int(round(float(a) * 1000)):04d}" for s, a in (t.split(":") for t in spec.split("+")))


def load(run, pre, lab):
    F = {k: np.load(os.path.join(R, run, f"{pre}_{k}.npy")).astype(np.float64) for k in ("ref", "null", "org", "test")}
    F["lab"] = np.concatenate([np.load(os.path.join(R, lab, f"{pre}_lab_{k}.npy")) for k in range(NSH)]).astype(np.float64)
    return F


def main(out):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    pops = ("null", "org", "test", "lab")
    Fn, Fd = load(NLWFEAT, "fnlw", NLWLAB), load(DILFEAT, "fdil", DILLAB)
    assert Fn["lab"].shape[0] == Fd["lab"].shape[0], (Fn["lab"].shape, Fd["lab"].shape)
    Z = {}
    blocks = {f"zn_{p}": slice(i * NS, (i + 1) * NS) for i, p in enumerate(PHIS)}
    blocks["zn_nl"] = slice(NS, len(PHIS) * NS)
    for name, sl in blocks.items():
        m, L = maha_fit(Fn["ref"][:, sl])
        Z[name] = {k: np.sqrt((((Fn[k][:, sl] - m) @ L) ** 2).sum(1)) for k in pops}
    mu, sd = float(Fd["ref"][:, 0].mean()), float(Fd["ref"][:, 0].std())
    Z["zwg"] = {k: np.abs(Fd[k][:, 0] - mu) / sd for k in pops}
    for name, sl in {"zwb": slice(1, 7), "zwe": slice(7, 12), "zwj": slice(1, 12)}.items():
        m, L = maha_fit(Fd["ref"][:, sl])
        Z[name] = {k: np.sqrt((((Fd[k][:, sl] - m) @ L) ** 2).sum(1)) for k in pops}
    # 10-02 (e602): optional EXTRA witness run (edge-split, 5-scale quadratic witness, prefix fnle, 5 scales x 5 bins)
    xrun = os.environ.get("JP_XRUN", "").strip()
    xnames = []
    xpre = os.environ.get("JP_XPRE", "fnle").strip()
    if xrun and xpre == "fnl2":                       # e603 even witnesses: (sq, quart, lcosh, gbump) x 4 scales
        Fx = load(xrun, "fnl2", xrun)
        xblocks = {"zx_sq4": (Fx, slice(0, 4)), "zy_quart": (Fx, slice(4, 8)), "zy_lcosh": (Fx, slice(8, 12)),
                   "zy_gbump": (Fx, slice(12, 16)), "zy_even": (Fx, slice(4, 16))}
    elif xrun:
        Fx = load(xrun, "fnle", xrun)
        nsc, nbn = 5, 5
        sums = {k: v.reshape(len(v), nsc, nbn).sum(2) for k, v in Fx.items()}
        xblocks = {"zx_sqe": (Fx, slice(0, 25)), "zx_sqe4": (Fx, slice(0, 20)), "zx_sq5": (sums, slice(0, 5)),
                   "zx_sq4": (sums, slice(0, 4))}
    if xrun:
        for name, (src, sl) in xblocks.items():
            m, L = maha_fit(src["ref"][:, sl])
            Z[name] = {k: np.sqrt((((src[k][:, sl] - m) @ L) ** 2).sum(1)) for k in pops}
            xnames.append(name)
        # KA: the 4-scale bin sums rebuild e598's zn_sq stream (row alignment + bin tiling)
        res_x = float(max(np.max(np.abs(Z["zx_sq4"][k] - Z["zn_sq"][k])) / np.max(np.abs(Z["zn_sq"][k])) for k in pops))
        assert res_x < 1e-6, ("zx_sq4 vs zn_sq", res_x)
    bn = np.load(A.BASE_NULL).astype(np.float64)
    ws = {n: float(R9.op_spread(bn) / R9.op_spread(Z[n]["null"])) for n in Z}
    e598 = json.load(open(os.path.join(R, NLWAGG, "e598.json")))
    e595 = json.load(open(os.path.join(R, DILAGG, "e595.json")))
    res = {"ka": {}, "arms": {}}
    if xrun:
        res["ka"]["zx_sq4_vs_zn_sq_rel"] = res_x
    for n in Z:
        if n in xnames:
            continue
        ref_w = (e598 if n.startswith("zn_") else e595)["streams"][n]["w"]
        res["ka"][f"w_{n}_rel"] = abs(ws[n] - ref_w) / ws[n]
        assert res["ka"][f"w_{n}_rel"] < 1e-12, res["ka"]
    eagg, netagg = E7.SPE20
    mraw, _ = E7.raw_mix(eagg, netagg)
    host = {"null": mraw["null"], "org": mraw["org"], "test": mraw["test"],
            "lab": EB.lab_mix(eagg, netagg, "e577_labedge_s0", "spe20")}
    orig_null = np.load(os.path.join(R, netagg, "dep_mix_null.npy")).astype(np.float64)
    osp = R9.op_spread(orig_null)
    held = R9.zvec(os.path.join(R, "e517_pkgfull_spe20_s0", "pkgstein.zip"))
    l050 = R9.zvec(os.path.join(R, "e517_pkgfull_edgeL050_s0", "pkgstein.zip"))
    base = held - MULT * np.load(os.path.join(R, netagg, "dep_mix_test.npy")).astype(np.float64)
    norm = {}
    hostw = float(os.environ.get("JP_HOSTW", "1.0"))           # 10-02: 0 = PROBE-FREE replacement (witnesses only)
    for spec in ["L050"] + ARMS:
        mm = {k: host[k].copy() if spec == "L050" else hostw * host[k] for k in pops}
        if spec != "L050":
            for term in spec.split("+"):
                s, a = term.split(":")
                mm = {k: mm[k] + float(a) * ws[s] * Z[s][k] for k in pops}
        c = osp / R9.op_spread(mm["null"])
        sv = {k: c * v for k, v in mm.items()}
        tag = spec if spec == "L050" else tagof(spec)
        norm[tag] = sv
        arm = base + MULT * sv["test"]
        thr = float(np.quantile(sv["null"], 0.999))
        res["arms"][tag] = {"spec": spec, "c": c, "test_q999": float((sv["test"] > thr).mean()),
                            "org_q999": float((sv["org"] > thr).mean()), "sw3048": E7.swaps(arm, l050)["3048"]}
        if spec != "L050":
            np.save(os.path.join(out, f"arm_{tag}.npy"), arm)
        kref = {"zn_sq:0.5": os.path.join(R, NLWAGG, "arm_L050_zn_sq_a0500.npy"),
                "zwj:0.5": os.path.join(R, DILAGG, "arm_zwj_a0500.npy")}.get(spec)
        if kref is not None:
            r0 = np.load(kref).astype(np.float64)
            res["ka"][f"arm_{tag}_rel"] = float(np.max(np.abs(arm - r0)) / np.max(np.abs(r0)))
            assert res["ka"][f"arm_{tag}_rel"] < 1e-12, res["ka"]
    # breadth + org ratio (e596's construction)
    bund = os.path.join(R, "e572_bundle_s0")
    index = json.load(open(os.path.join(LB.ARMDIR, "index.json")))
    ood = np.concatenate([np.load(os.path.join(bund, f"shard_{k}", "ood_scores.npy")) for k in range(NSH)])
    stb = np.concatenate([np.load(os.path.join(bund, f"shard_{k}", "stein.npy")) for k in range(NSH)])
    base_wo = ood - MULT * stb
    rows = {x["tag"]: (x["row0"], x["row1"]) for x in index["arms"]}
    ftags = [t for t in rows if t != "none"]
    cand = {"band_spe20": ood}
    cand.update({t: base_wo + MULT * v["lab"] for t, v in norm.items()})
    table = {}
    for cname, v in cand.items():
        nul = v[rows["none"][0]:rows["none"][1]]
        table[cname] = {t: float(BS.tpr_curve(v[rows[t][0]:rows[t][1]], nul)["grid_mean"]) for t in ftags}
    detect = [t for t in ftags if table["band_spe20"][t] > 0.025]
    for cname in cand:
        table[cname]["_mean_det"] = float(np.mean([table[cname][t] for t in detect]))
        table[cname]["_worst_det"] = float(min(table[cname][t] for t in detect))
    e580 = json.load(open(os.path.join(R, "e580_mixgrid_spe20_s0", "e580.json")))
    res["ka"]["lab_L050_vs_e580_maxabs"] = float(max(abs(table["L050"][t] - e580["table"]["L050"][t]) for t in ftags))
    assert res["ka"]["lab_L050_vs_e580_maxabs"] < 1e-9, res["ka"]
    borg = os.path.join(R, "e573_bundleorg_s0")
    ood_o = np.load(os.path.join(borg, "ood_scores.npy")).astype(np.float64)
    st_o = np.load(os.path.join(borg, "stein.npy")).astype(np.float64)
    r0, r1 = rows["none"]
    for tag in norm:
        fo = ood_o - MULT * st_o + MULT * norm[tag]["org"]
        fn = ood[r0:r1] - MULT * stb[r0:r1] + MULT * norm[tag]["lab"][r0:r1]
        ex = np.array([(fo > np.quantile(fn, 1.0 - f)).mean() for f in BS.FPR])
        res["arms"][tag]["org_mean_ratio"] = float(np.mean(ex / BS.FPR))
        res["arms"][tag]["lab_mean_det"] = table[tag]["_mean_det"]
        res["arms"][tag]["lab_worst_det"] = table[tag]["_worst_det"]
    e583 = json.load(open(os.path.join(R, "e583_orgfp_edge_s0", "e583.json")))["rows"]["L050"]
    res["ka"]["org_L050_vs_e583_absdiff"] = abs(res["arms"]["L050"]["org_mean_ratio"] - e583["mean_ratio"])
    assert res["ka"]["org_L050_vs_e583_absdiff"] < 1e-9, res["ka"]
    res["lab_table"] = table
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        for tag, g in res["arms"].items():
            fh.write(f"{tag} c={g['c']:.4f} test_q999={g['test_q999']:.4f} org_q999={g['org_q999']:.5f} "
                     f"sw3048={g['sw3048']} lab_mean_det={g['lab_mean_det']:.4f} lab_worst_det={g['lab_worst_det']:.4f} "
                     f"org_mean_ratio={g['org_mean_ratio']:.4f}\n")
    sys.stdout.write(open(os.path.join(out, "summary.txt")).read())
    res["ka_ok"] = 1.0
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out, "e599.json"), "w"), indent=1)
    print(f"[ka] {res['ka']}", flush=True)
    try:
        rel = os.path.basename(out.rstrip("/"))
        r = subprocess.run([sys.executable, os.path.join(HERE, "package_any.py"), out, R]
                           + [f"arm_{t}={rel}/arm_{t}.npy" for t in res["arms"] if t != "L050"],
                           capture_output=True, text=True)
        sys.stdout.write(r.stdout[-400:])
        print(f"[*] package_any rc={r.returncode}", flush=True)
    except Exception as e:                                               # packaging is non-fatal
        print(f"[!] package_any raised {e!r}", flush=True)
    print("[+] done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
