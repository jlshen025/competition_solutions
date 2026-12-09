"""gauge606.py -- e599's three gauges as a reusable function (copied from e605_flowwit.py, 10-02).

gauge(Z, arms, out): Z = {stream: {null, org, test, lab: 1-D arrays}} (one-sided distances, larger = more OoD);
arms = list of '+'-joined 'stream:a' specs added to the spe20 L050 Stein mix at e595's per-ARM dose rule.
Writes OUT/arm_<tag>.npy (full fused test vectors) + returns {"arms": {tag: gauges}, "ka": {...}, "lab_table": ...}.
KNOWN ANSWERS (asserted): L050 lab row = e580, org row = e583 (abs < 1e-9); if Z holds zn_sq and zwj built as
e599 builds them, arm zn_sq:1.0+zwj:0.5 equals e599's arm file (rel < 1e-12).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e309_blindspot as BS  # noqa: E402
import e466_actstream as A  # noqa: E402
import e479_actreaders as R9  # noqa: E402
import e572_labelled as LB  # noqa: E402
import e587_seedL050 as E7  # noqa: E402
import e593_ensbreadth as EB  # noqa: E402
import e599_witbreadth as W9  # noqa: E402

R = os.path.join(HERE, "results")
NSH, MULT = 8, 0.85
POPS = ("null", "org", "test", "lab")


def witness_streams():
    """zn_sq and zwj exactly as e599 builds them (Gaussian Mahalanobis on the TRAINING ref)."""
    Fn, Fd = W9.load(W9.NLWFEAT, "fnlw", W9.NLWLAB), W9.load(W9.DILFEAT, "fdil", W9.DILLAB)
    Z = {}
    m, L = W9.maha_fit(Fn["ref"][:, 4:8])
    Z["zn_sq"] = {k: np.sqrt((((Fn[k][:, 4:8] - m) @ L) ** 2).sum(1)) for k in POPS}
    m, L = W9.maha_fit(Fd["ref"][:, 1:12])
    Z["zwj"] = {k: np.sqrt((((Fd[k][:, 1:12] - m) @ L) ** 2).sum(1)) for k in POPS}
    return Z


def gauge(Z, arms, out):
    res = {"ka": {}, "arms": {}}
    bn = np.load(A.BASE_NULL).astype(np.float64)
    ws = {n: float(R9.op_spread(bn) / R9.op_spread(Z[n]["null"])) for n in Z}
    res["w"] = ws
    e598 = json.load(open(os.path.join(R, W9.NLWAGG, "e598.json")))
    e595 = json.load(open(os.path.join(R, W9.DILAGG, "e595.json")))
    for n in ("zn_sq", "zwj"):
        if n in Z:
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
    for spec0 in ["L050"] + list(arms):
        # 10-02: an 'H0|' prefix drops the L050 host (a REPLACEMENT arm: the listed streams only, e599's JP_HOSTW=0)
        hostw, spec = (0.0, spec0[3:]) if spec0.startswith("H0|") else (1.0, spec0)
        mm = {k: hostw * host[k] for k in POPS}
        if spec != "L050":
            for term in spec.split("+"):
                s, a = term.split(":")
                mm = {k: mm[k] + float(a) * ws[s] * Z[s][k] for k in POPS}
        c = osp / R9.op_spread(mm["null"])
        sv = {k: c * v for k, v in mm.items()}
        tag = spec if spec == "L050" else ("h0_" if hostw == 0.0 else "") + W9.tagof(spec)
        norm[tag] = sv
        arm = base + MULT * sv["test"]
        thr = float(np.quantile(sv["null"], 0.999))
        res["arms"][tag] = {"spec": spec, "c": c, "test_q999": float((sv["test"] > thr).mean()),
                            "org_q999": float((sv["org"] > thr).mean()), "sw3048": E7.swaps(arm, l050)["3048"]}
        if spec != "L050":
            np.save(os.path.join(out, f"arm_{tag}.npy"), arm)
        if spec == "zn_sq:1.0+zwj:0.5" and hostw == 1.0:
            r0 = np.load(os.path.join(R, "e599_witbreadth_spe20_s0", "arm_zn_sq1000_zwj0500.npy")).astype(np.float64)
            res["ka"]["arm_wit_vs_e599_rel"] = float(np.max(np.abs(arm - r0)) / np.max(np.abs(r0)))
            assert res["ka"]["arm_wit_vs_e599_rel"] < 1e-12, res["ka"]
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
    return res


def arm_lines(res):
    return "".join(f"{tag} c={g['c']:.4f} test_q999={g['test_q999']:.4f} org_q999={g['org_q999']:.5f} "
                   f"sw3048={g['sw3048']} lab_mean_det={g['lab_mean_det']:.4f} lab_worst_det={g['lab_worst_det']:.4f} "
                   f"org_mean_ratio={g['org_mean_ratio']:.4f}\n" for tag, g in res["arms"].items())
