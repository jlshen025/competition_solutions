"""e445_kdscreen.py OUT -- does averaging msma's upper-level noise draws (K) sharpen the stream?

E440/E444 recompute each of the 4 shipped big msma members (e395 s0, e403 s1-s3) with K CPU-seeded
draws per upper level.  Variants k1/k2/k4 average the first K draws everywhere (reference, null,
labelled arms, test).  e440 members SHARE draws 0..3; e444 re-runs s1-s3 with member-distinct draws
(offsets 4/8/12) so `k4off` = e440_s0/k4 + e444 s1..s3/k4 averages 16 distinct draws in total.

READS (same-family msma-vs-msma contrasts, which E383 licenses):
  1. per labelled family, the grid mean for each group, and the PAIRED (same member) difference
     k4 - k1 with its t over the 4 members (the member is the unit; K is the only change);
  2. for every fused arm e398_multifuse wrote into OUT, top-K swaps vs the held-best capens4_085
     at K in {2900, 3048, 3312, 3800} -- the standing pre-slot filter is >=60 at K=3048.
CONTROLS (fixed before any number exists):
  * `capens4_085` rebuilt by e398 in OUT must equal the SHIPPED vector (submission zip 940324)
    to <=1e-12 relative -- proves the fuser + reference are the server-read arm;
  * none_0 in every group sits at the nominal grid mean (0.005-0.025); phaseband_1 saturates;
  * old single-draw members (device RNG) vs k1 (CPU RNG, one draw): same K, different draw, so
    their family means must agree within member sd -- a draw is a draw.
Gate 1: nothing here reads a test label; swaps compare already-fused per-map vectors.
"""
import json
import os
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
PROJ = os.path.dirname(HERE)
out = sys.argv[1]
MEM = ["e440_msmakd4_s0", "e440_msmakd4_s1", "e440_msmakd4_s2", "e440_msmakd4_s3"]
OFF = ["e440_msmakd4_s0", "e444_msmakd4_off4_s1", "e444_msmakd4_off8_s2", "e444_msmakd4_off12_s3"]
G = {"old": ["e395_msmacap_s0", "e403_msmacap_s1", "e403_msmacap_s2", "e403_msmacap_s3"],
     "k1": [f"{m}/k1" for m in MEM], "k2": [f"{m}/k2" for m in MEM],
     "k4": [f"{m}/k4" for m in MEM], "k4off": [f"{m}/k4" for m in OFF]}
G = {g: rs for g, rs in G.items() if all(os.path.exists(os.path.join(R, r, "result.json")) for r in rs)}
tab = {g: {} for g in G}
for g, runs in G.items():
    for r in runs:
        d = json.load(open(os.path.join(R, r, "result.json")))
        for fam, v in d["arms"].items():
            tab[g].setdefault(fam, []).append(float(v["grid_mean"]))
fams = sorted(set.intersection(*[set(t) for t in tab.values()]))
res = {"groups": {g: G[g] for g in G}, "families": {}}
for fam in fams:
    row = {g: float(np.mean(tab[g][fam])) for g in G}
    row.update({f"{g}_sd": float(np.std(tab[g][fam], ddof=1)) for g in G})
    if "k4" in G and "k1" in G:
        dd = np.array(tab["k4"][fam]) - np.array(tab["k1"][fam])
        se = dd.std(ddof=1) / np.sqrt(len(dd))
        row["k4_minus_k1"] = float(dd.mean())
        row["t_paired_k4_k1"] = float(dd.mean() / se) if se > 0 else float("inf") * np.sign(dd.mean())
    res["families"][fam] = row
ctl = {g: res["families"]["none_0"][g] for g in G}
res["ctl_none"] = ctl
assert all(0.005 < c < 0.025 for c in ctl.values()), f"none_0 control off nominal: {ctl}"
res["ctl_phaseband_1"] = {g: res["families"]["phaseband_1"][g] for g in G}
assert all(c > 0.99 for c in res["ctl_phaseband_1"].values()), res["ctl_phaseband_1"]
disc = [f for f in fams if f != "none_0" and 0.03 < res["families"][f]["k1"] < 0.97]
res["discriminating"] = disc
if "k4" in G:
    res["mean_k4_minus_k1_disc"] = float(np.mean([res["families"][f]["k4_minus_k1"] for f in disc]))
    res["n_disc_t_gt2"] = int(sum(res["families"][f]["t_paired_k4_k1"] > 2 for f in disc))
    res["n_disc_t_lt_m2"] = int(sum(res["families"][f]["t_paired_k4_k1"] < -2 for f in disc))

# ---- positive control: the rebuilt capens4_085 must be the server-read vector ------------------
with zipfile.ZipFile(os.path.join(PROJ, "submission", "codabench", "940324__capens4_085.zip")) as z:
    shipped = np.asarray(json.load(z.open("result.json"))["ood_scores"], dtype=np.float64)
reb = np.load(os.path.join(out, "capens4_085.npy")).astype(np.float64)
res["ctl_capens4_rel"] = float(np.abs(reb - shipped).max() / np.abs(shipped).max())
assert res["ctl_capens4_rel"] <= 1e-12, f"capens4_085 rebuild != shipped: {res['ctl_capens4_rel']}"

# ---- swap counts vs the held-best ------------------------------------------------------------
rank = lambda v: (-v).argsort().argsort()
rs = rank(shipped)
res["swaps_vs_capens4_085"] = {}
for f in sorted(os.listdir(out)):
    if not f.endswith(".npy"):
        continue
    v = np.load(os.path.join(out, f)).astype(np.float64)
    if v.shape != (10000,):
        continue
    rv = rank(v)
    res["swaps_vs_capens4_085"][f[:-4]] = {
        str(K): int(((rv < K) & (rs >= K)).sum()) for K in (2900, 3048, 3312, 3800)}
json.dump(res, open(os.path.join(out, "e445.json"), "w"), indent=1)
print(json.dumps({k: res[k] for k in res if k not in ("families", "groups")}, indent=1))
for fam in disc:
    x = res["families"][fam]
    print(f"{fam:16s} " + "  ".join(f"{g} {x[g]:.4f}" for g in G)
          + (f"  k4-k1 {x['k4_minus_k1']:+.4f} t {x['t_paired_k4_k1']:+.1f}" if "k4" in G else ""))
