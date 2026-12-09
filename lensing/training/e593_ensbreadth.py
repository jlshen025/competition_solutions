"""e593_ensbreadth.py OUT -- the two GENERALISATION gauges (fused labelled-family breadth, e580's form; fused
organizer-noised InD false-positive profile, e583's form) for the L050 Stein readout on single nets AND on seed
ENSEMBLES of them -- the tie-breakers for an ens deliverable swap (10-02).

JP_NETS = comma list of name=EAGG:NETAGG:SRUN:FBKEY (e575 edge-agg run : e551 band-agg run : the e577 stein-mode run
holding fb_<FBKEY>_<k>.npy / fe_<FBKEY>_<k>.npy on e572's labelled arm maps : that key).  FIRST entry must be the
shipped spe20 pair.  JP_ENS = semicolon list name=n1+n2.. (e587's convention: mean of the members' c-normalised mixes,
re-normalised to the shipped band mix's null op-spread).  JP_E587 = the e587 run whose arms these are (KA on every c).
Per net the L050 mix and its dose c come from e587_seedL050.raw_mix (TRAINING null/org features) -- the exact constants
of the submitted arms; the labelled-map mix uses the same mu/sd/edge-Mahalanobis/w's and that net's band spec.
KNOWN ANSWERS (asserted): every c equals e587's (rel < 1e-9); the spe20 labelled table equals e580's L050 row and its
fused org row equals e583's L050 row (abs < 1e-9).  Nothing reads the test set; every constant from TRAINING maps.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e309_blindspot as BS  # noqa: E402
import e479_actreaders as R9  # noqa: E402
import e572_labelled as L  # noqa: E402
import e587_seedL050 as E7  # noqa: E402
import steinband as SB  # noqa: E402

R = os.path.join(HERE, "results")
NSH = 8
MULT = 0.85
A = E7.A


def parse_nets():
    nets = {}
    for tok in [t for t in os.environ.get("JP_NETS", "").split(",") if t]:
        name, quad = tok.split("=")
        parts = quad.split(":")
        assert len(parts) == 4, tok
        nets[name] = tuple(parts)
    assert nets, "JP_NETS is empty"
    assert list(nets.values())[0][:2] == E7.SPE20, list(nets.values())[0]
    return nets


def parse_ens(nets):
    ens = {}
    for tok in [t for t in os.environ.get("JP_ENS", "").split(";") if t]:
        name, members = tok.split("=")
        ms = members.split("+")
        assert all(m in nets for m in ms) and len(ms) >= 2, tok
        ens[name] = ms
    return ens


def lab_mix(eagg, netagg, srun, key):
    """the L050 raw mix on e572's labelled arm maps with the net's own TRAINING constants (e580's arithmetic)."""
    e5 = json.load(open(os.path.join(R, eagg, "e575.json")))
    w = {k: float(v) for k, v in e5["w"].items()}
    fer = np.load(os.path.join(R, eagg, "fedge_ref.npy")).astype(np.float64)
    mu, sd = float(fer[:, 0].mean()), float(fer[:, 0].std())
    em, eL = E7.maha_fit(fer[:, 1:])
    spec = json.load(open(os.path.join(R, netagg, "stein_spec.json")))
    fb = np.concatenate([np.load(os.path.join(R, srun, f"fb_{key}_{k}.npy")) for k in range(NSH)])
    fe = np.concatenate([np.load(os.path.join(R, srun, f"fe_{key}_{k}.npy")) for k in range(NSH)])
    _, zb1, _ = SB.SteinBandStream.stat_from(fb, spec)
    zg = np.abs(fe[:, 0] - mu) / sd
    ze = np.sqrt((((fe[:, 1:] - em) @ eL) ** 2).sum(1))
    return A[0] * w["zg"] * zg + A[1] * w["zb1"] * zb1 + A[2] * w["ze"] * ze


def main(out):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    nets = parse_nets()
    ens = parse_ens(nets)
    e587 = json.load(open(os.path.join(R, os.environ.get("JP_E587", "e587_seedL050_ens2_s0"), "e587.json")))
    orig_null = np.load(os.path.join(R, E7.SPE20[1], "dep_mix_null.npy")).astype(np.float64)
    osp = R9.op_spread(orig_null)
    res = {"nets": {k: list(v) for k, v in nets.items()}, "ens": ens, "ka": {}, "lab": {}, "org": {}}
    norm = {}
    for name, (eagg, netagg, srun, key) in nets.items():
        m, _ = E7.raw_mix(eagg, netagg)                      # null / org / test (TRAINING-side null + org pops)
        c = osp / R9.op_spread(m["null"])
        ka = abs(c - float(e587["arms"][name]["c"])) / c
        res["ka"][f"c_{name}_vs_e587_rel"] = ka
        assert ka < 1e-9, (name, c, e587["arms"][name]["c"])
        norm[name] = {"null": c * m["null"], "org": c * m["org"], "lab": c * lab_mix(eagg, netagg, srun, key)}
    for name, ms in ens.items():
        avg = {t: np.mean([norm[x][t] for x in ms], axis=0) for t in ("null", "org", "lab")}
        c = osp / R9.op_spread(avg["null"])
        ka = abs(c - float(e587["arms"][name]["c"])) / c
        res["ka"][f"c_{name}_vs_e587_rel"] = ka
        assert ka < 1e-9, (name, c, e587["arms"][name]["c"])
        norm[name] = {t: c * v for t, v in avg.items()}

    # (a) fused labelled breadth (e580's table)
    bund = os.path.join(R, "e572_bundle_s0")
    index = json.load(open(os.path.join(L.ARMDIR, "index.json")))
    ood = np.concatenate([np.load(os.path.join(bund, f"shard_{k}", "ood_scores.npy")) for k in range(NSH)])
    stb = np.concatenate([np.load(os.path.join(bund, f"shard_{k}", "stein.npy")) for k in range(NSH)])
    base_wo = ood - MULT * stb
    cand = {"band_spe20": ood, "nostein": base_wo}
    for name in norm:
        assert norm[name]["lab"].shape == ood.shape and np.isfinite(norm[name]["lab"]).all(), name
        cand[name] = base_wo + MULT * norm[name]["lab"]
    rows = {x["tag"]: (x["row0"], x["row1"]) for x in index["arms"]}
    tags = [t for t in rows if t != "none"]
    table = {}
    for cname, v in cand.items():
        null = v[rows["none"][0]:rows["none"][1]]
        table[cname] = {t: float(BS.tpr_curve(v[rows[t][0]:rows[t][1]], null)["grid_mean"]) for t in tags}
    detect = [t for t in tags if table["band_spe20"][t] > 0.025]
    for cname in cand:
        vals = np.array([table[cname][t] for t in tags])
        table[cname].update({"_mean": float(vals.mean()), "_worst": float(vals.min()),
                             "_worst_detectable": float(min(table[cname][t] for t in detect)),
                             "_mean_detectable": float(np.mean([table[cname][t] for t in detect]))})
    e580 = json.load(open(os.path.join(R, "e580_mixgrid_spe20_s0", "e580.json")))
    first = list(nets)[0]
    res["ka"]["lab_spe20_vs_e580_L050_maxabs"] = float(max(abs(table[first][t] - e580["table"]["L050"][t])
                                                         for t in tags))
    assert res["ka"]["lab_spe20_vs_e580_L050_maxabs"] < 1e-9, res["ka"]
    res["lab"] = {"tags": tags, "detectable": detect, "table": table}

    # (b) fused organizer-noised InD FP profile (e583's form)
    borg = os.path.join(R, "e573_bundleorg_s0")
    ood_o = np.load(os.path.join(borg, "ood_scores.npy")).astype(np.float64)
    st_o = np.load(os.path.join(borg, "stein.npy")).astype(np.float64)
    r0, r1 = rows["none"]
    ood_n, st_n = ood[r0:r1], stb[r0:r1]
    for name in norm:
        fo = ood_o - MULT * st_o + MULT * norm[name]["org"]
        fn = ood_n - MULT * st_n + MULT * norm[name]["lab"][r0:r1]
        ex = np.array([(fo > np.quantile(fn, 1.0 - f)).mean() for f in BS.FPR])
        row = {"mean_ratio": float(np.mean(ex / BS.FPR)), "grid_mean_exceed": float(ex.mean())}
        for f in (0.001, 0.005, 0.01, 0.05):
            row[f"org@{f:g}"] = float((fo > np.quantile(fn, 1.0 - f)).mean())
        res["org"][name] = row
    e583 = json.load(open(os.path.join(R, "e583_orgfp_edge_s0", "e583.json")))["rows"]["L050"]
    res["ka"]["org_spe20_vs_e583_L050_absdiff"] = abs(res["org"][first]["mean_ratio"] - e583["mean_ratio"])
    assert res["ka"]["org_spe20_vs_e583_L050_absdiff"] < 1e-9, res["ka"]

    print("cand".ljust(11) + "   mean  worst  w_det  m_det | org_ratio org@.001 org@.01", flush=True)
    for cname, r in table.items():
        o = res["org"].get(cname)
        os_ = f" | {o['mean_ratio']:.4f} {o['org@0.001']:.5f} {o['org@0.01']:.5f}" if o else ""
        print(cname.ljust(11) + f" {r['_mean']:.4f} {r['_worst']:.4f} {r['_worst_detectable']:.4f} "
              f"{r['_mean_detectable']:.4f}" + os_, flush=True)
    res["ka_ok"] = 1.0
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out, "e593.json"), "w"), indent=1)
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        for cname, r in table.items():
            o = res["org"].get(cname, {})
            fh.write(f"{cname} lab_mean_det={r['_mean_detectable']:.4f} lab_worst_det={r['_worst_detectable']:.4f} "
                     f"org_mean_ratio={o.get('mean_ratio', float('nan')):.4f}\n")
    print(f"[ka] {res['ka']}", flush=True)
    print("[+] done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
