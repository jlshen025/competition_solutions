"""e587_seedL050.py OUT -- the SHIPPED L050 Stein readout (.25 zglob + .5 zb1 + .25 zedge) on other Stein nets and on
SEED ENSEMBLES of them, as 10k arms on the held-best base (09-28).

JP_NETS = comma list of name=EAGG:NETAGG (e575 edge-agg run : e551 band-agg run), FIRST entry must be the shipped spe20
pair (e575_edgeagg_spe20_s0:e551_bandspe20agg_p6_s0).  Per net X (e580's recipe, every constant from X's own TRAINING
ref/null features): m_X = .25 w_zg zglob + .5 w_zb1 zb1 + .25 w_ze zedge on null/org/test, then dose-normalised to the
SHIPPED spe20 band mix's null op-spread (c_X = osp(spe20 band mix null) / osp(m_X null) -- for X = spe20 this is
exactly e580's c).  Arm_X = (945632 - 0.85 spe20 band mix) + 0.85 c_X m_X.  JP_ENS = semicolon list of name=n1+n2+..:
ens leg = mean of the members' c-normalised mixes, re-normalised to the same op-spread (e578's convention).
KNOWN ANSWERS (asserted): the spe20 net's arm equals e580_mixgrid_spe20_s0/mix_L050.npy (rel < 1e-9) and has 0 top-K
swaps vs the L050 bundle's own full-10k output (E683, server 948889).
Reports per arm: org>q999, test>q999, null op-spread, top-K swaps vs 945632 and vs the L050 deliverable output.
Gate 1: arithmetic over materialised per-map features; every constant and threshold from TRAINING maps.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e479_actreaders as R9  # noqa: E402

R = os.path.join(HERE, "results")
MULT = 0.85
A = (0.25, 0.5, 0.25)
SPE20 = ("e575_edgeagg_spe20_s0", "e551_bandspe20agg_p6_s0")


def parse_nets():
    nets = {}
    for tok in [t for t in os.environ.get("JP_NETS", "").split(",") if t]:
        name, pair = tok.split("=")
        eagg, netagg = pair.split(":")
        nets[name] = (eagg, netagg)
    assert nets, "JP_NETS is empty"
    assert list(nets.values())[0] == SPE20, ("first net must be the shipped spe20 pair", list(nets.values())[0])
    return nets


def parse_ens(nets):
    ens = {}
    for tok in [t for t in os.environ.get("JP_ENS", "").split(";") if t]:
        name, members = tok.split("=")
        ms = members.split("+")
        assert all(m in nets for m in ms) and len(ms) >= 2, tok
        ens[name] = ms
    return ens


def maha_fit(X, ridge=1e-9):
    m = X.mean(0)
    C = np.cov(X, rowvar=False)
    C = C + ridge * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    return m, np.linalg.cholesky(np.linalg.inv(C))


def swaps(a, b):
    ra, rb = R9.rank_desc(a), R9.rank_desc(b)
    return {str(K): int(((ra < K) & (rb >= K)).sum()) for K in R9.KS}


def gauges(s):
    thr = float(np.quantile(s["null"], 0.999))
    return {"org_q999": float((s["org"] > thr).mean()), "test_q999": float((s["test"] > thr).mean()),
            "null_opspread": R9.op_spread(s["null"])}


def raw_mix(eagg, netagg):
    """L050 mix of one net on null/org/test, e580's exact arithmetic (before dose normalisation)."""
    e5 = json.load(open(os.path.join(R, eagg, "e575.json")))
    w = {k: float(v) for k, v in e5["w"].items()}
    F = {k: np.load(os.path.join(R, eagg, f"fedge_{k}.npy")).astype(np.float64) for k in ("ref", "null", "org", "test")}
    mu, sd = float(F["ref"][:, 0].mean()), float(F["ref"][:, 0].std())
    em, eL = maha_fit(F["ref"][:, 1:])
    zb1 = {t: np.load(os.path.join(R, netagg, f"dep_zb1_{t}.npy")).astype(np.float64) for t in ("null", "org", "test")}
    out = {}
    for t in ("null", "org", "test"):
        zg = np.abs(F[t][:, 0] - mu) / sd
        ze = np.sqrt((((F[t][:, 1:] - em) @ eL) ** 2).sum(1))
        out[t] = A[0] * w["zg"] * zg + A[1] * w["zb1"] * zb1[t] + A[2] * w["ze"] * ze
    return out, w


def main(out):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    nets = parse_nets()
    ens = parse_ens(nets)
    held = R9.zvec(os.path.join(R, "e517_pkgfull_spe20_s0", "pkgstein.zip"))           # 945632
    l050 = R9.zvec(os.path.join(R, "e517_pkgfull_edgeL050_s0", "pkgstein.zip"))        # 948889's bytes (E683)
    orig = {t: np.load(os.path.join(R, SPE20[1], f"dep_mix_{t}.npy")).astype(np.float64) for t in ("null", "org", "test")}
    base = held - MULT * orig["test"]
    assert swaps(base + MULT * orig["test"], held)["3048"] == 0
    osp = R9.op_spread(orig["null"])
    res = {"nets": {k: list(v) for k, v in nets.items()}, "ens": ens, "target_opspread": osp, "arms": {}, "ka": {}}
    norm, arms = {}, {}
    for name, (eagg, netagg) in nets.items():
        m, w = raw_mix(eagg, netagg)
        c = osp / R9.op_spread(m["null"])
        norm[name] = {t: c * v for t, v in m.items()}
        arms[name] = base + MULT * norm[name]["test"]
        res["arms"][name] = {"c": c, "w": w, **gauges(norm[name])}
    for name, ms in ens.items():
        avg = {t: np.mean([norm[m][t] for m in ms], axis=0) for t in ("null", "org", "test")}
        c = osp / R9.op_spread(avg["null"])
        s = {t: c * v for t, v in avg.items()}
        arms[name] = base + MULT * s["test"]
        res["arms"][name] = {"c": c, "members": ms, **gauges(s),
                             "rho_null_members": [R9.spear(norm[ms[0]]["null"], norm[m]["null"]) for m in ms[1:]]}
    first = list(nets)[0]
    ref = np.load(os.path.join(R, "e580_mixgrid_spe20_s0", "mix_L050.npy")).astype(np.float64)
    res["ka"]["spe20_vs_e580_L050_maxrel"] = float(np.max(np.abs(arms[first] - ref)) / np.max(np.abs(ref)))
    res["ka"]["spe20_swaps_vs_l050_bundle"] = swaps(arms[first], l050)
    assert res["ka"]["spe20_vs_e580_L050_maxrel"] < 1e-9, res["ka"]
    assert res["ka"]["spe20_swaps_vs_l050_bundle"]["3048"] == 0, res["ka"]
    for name, a in arms.items():
        assert np.isfinite(a).all(), name
        res["arms"][name]["swaps_vs_945632"] = swaps(a, held)
        res["arms"][name]["swaps_vs_L050"] = swaps(a, l050)
        res["arms"][name]["rho_vs_L050"] = R9.spear(a, l050)
        np.save(os.path.join(out, f"L050_{name}.npy"), a)
        g = res["arms"][name]
        print(f"[arm] {name:10s} c {g['c']:.4f} org {g['org_q999']:.4f} test {g['test_q999']:.4f} "
              f"osp {g['null_opspread']:.4f} sw945632 {g['swaps_vs_945632']['3048']} swL050 {g['swaps_vs_L050']['3048']}",
              flush=True)
    res["ka_ok"] = 1.0
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out, "e587.json"), "w"), indent=1)
    print(f"[ka] {res['ka']}", flush=True)
    try:                                                                  # packaging is non-fatal
        rel = os.path.basename(out.rstrip("/"))
        r = subprocess.run([sys.executable, os.path.join(HERE, "package_any.py"), out, R] +
                           [f"L050_{n}={rel}/L050_{n}.npy" for n in arms if n != first],
                           capture_output=True, text=True)
        sys.stdout.write(r.stdout[-1500:])
        print(f"[*] package_any rc={r.returncode}", flush=True)
    except Exception as e:
        print(f"[!] package_any raised {e!r}", flush=True)
    print("[+] done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
