"""e474_gramfuse.py OUT -- dose-NORMALISED fusion of the CNN internal-activation readouts, and the
packaged candidate for slot 99.

E405's lesson: w_train is a per-ARM dose budget.  Averaging two decorrelated w-scaled streams
shrinks the average's tail spread, and ADDING a second stream at its own weight inflates it; the
honest arm rescales the AVERAGE to the base's held-out spread (the e398 rule applied to the
combined stream), then applies the one mult that was server-read for the act leg (0.85).

Inputs (all TRAINING-derived scales; paired nulls = the same 2424 held-out maps + noise 424242):
  act   = e466 cnn_pca4           (the shipped act leg; null e466, org e469)
  g8/g4 = e472 gram_pca8/pca4     (cross-channel correlation readout of the same CNN)
  aug   = e471 cnnband_high12_aug15_w32_e12_s0 (same pca4 readout, noise-augmented net)
Each combo c: v_c = mean_k(w_k s_k), w_c = op_spread(bn)/op_spread(mean_k(w_k null_k)), fused
= 940921 + m * w_c * v_c.  Reported: swaps vs 941857/940921 at 4 K's, organizer exceedance of v_c
at its own null q99/.995/.999, band rho vs act.  CONTROL (asserted): combo "act" alone at m=0.85
with w_c recomputed must reproduce the 941857 vector's top-K sets (0 swaps) -- the renormalised
weight of a single stream IS its own w_train.
GATE 1: arithmetic over per-map vectors; nothing fitted on test, no rank enters a score.
"""
import json
import os
import subprocess
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
SUB = os.path.join(os.path.dirname(HERE), "submission", "codabench")
BASE_NULL = os.path.join(R, "e309_blindspot_s0", "arm_none", "ood_scores.npy")
KS = (2900, 3048, 3312, 3800)
QS = (0.99, 0.995, 0.999)
SRC = {
    "act": ("e466_actstream_s0/cnn_pca4_test.npy", "e466_actstream_s0/cnn_pca4_null.npy",
            "e469_actrobust_s0/cnn_pca4_org.npy"),
    "g8": ("e472_actgram_s0/gram_pca8_test.npy", "e472_actgram_s0/gram_pca8_null.npy",
           "e472_actgram_s0/gram_pca8_org.npy"),
    "g4": ("e472_actgram_s0/gram_pca4_test.npy", "e472_actgram_s0/gram_pca4_null.npy",
           "e472_actgram_s0/gram_pca4_org.npy"),
    "aug": ("e471_actmulti_s1/cnnband_high12_aug15_w32_e12_s0_test.npy",
            "e471_actmulti_s1/cnnband_high12_aug15_w32_e12_s0_null.npy",
            "e471_actmulti_s1/cnnband_high12_aug15_w32_e12_s0_org.npy"),
}
COMBOS = {"act": ["act"], "act+g8": ["act", "g8"], "act+g4": ["act", "g4"],
          "act+aug": ["act", "aug"], "act+g8+aug": ["act", "g8", "aug"]}


def op_spread(x):
    return float(np.quantile(x, 0.999) - np.quantile(x, 0.95))


def rank_desc(v):
    return (-v).argsort(kind="stable").argsort(kind="stable")


def spear(a, b):
    return float(np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1])


def zvec(p):
    with zipfile.ZipFile(p) as z:
        return np.asarray(json.load(z.open("result.json"))["ood_scores"], dtype=np.float64)


def swaps(f, rs):
    rf = rank_desc(f)
    return {str(K): int(((rf < K) & (rs >= K)).sum()) for K in KS}


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    bn = np.load(BASE_NULL).astype(np.float64)
    b0 = zvec(os.path.join(SUB, "940921__pkgfull.zip"))
    b1 = zvec(os.path.join(SUB, "941857__icn_p4_085.zip"))
    rs0, rs1 = rank_desc(b0), rank_desc(b1)
    band = (rs1 >= 2900) & (rs1 < 3800)
    T, N, O, W = {}, {}, {}, {}
    for k, (t, n, o) in SRC.items():
        T[k] = np.load(os.path.join(R, t)).astype(np.float64)
        N[k] = np.load(os.path.join(R, n)).astype(np.float64)
        O[k] = np.load(os.path.join(R, o)).astype(np.float64)
        assert T[k].shape == (10000,) and N[k].shape == (2424,) and O[k].shape == (4000,), k
        W[k] = op_spread(bn) / op_spread(N[k])
    res = {"w_train": W, "combos": {}}
    arms = json.loads(os.environ.get("JP_ARMS", "{}"))       # {name: [combo, mult]}
    vecs = {}
    for cn, parts in COMBOS.items():
        vt = np.mean([W[p] * T[p] for p in parts], axis=0)
        vn = np.mean([W[p] * N[p] for p in parts], axis=0)
        vo = np.mean([W[p] * O[p] for p in parts], axis=0)
        wc = op_spread(bn) / op_spread(vn)
        row = {"w_c": wc, "band_rho_vs_act": spear(vt[band], T["act"][band]),
               "org_exceed": {str(q): float((vo > np.quantile(vn, q)).mean()) for q in QS}}
        for m in (0.5, 0.85, 1.0):
            f = b0 + m * wc * vt
            row[f"m{m:g}"] = {"vs_941857": swaps(f, rs1), "vs_940921": swaps(f, rs0)}
            vecs[(cn, m)] = f
        res["combos"][cn] = row
        print(f"[+] {cn:<12s} w_c {wc:.4f} band-rho act {row['band_rho_vs_act']:+.3f} org q999 "
              f"{row['org_exceed']['0.999']:.4f} · swaps vs 941857 K3048 m.5/.85/1: "
              f"{row['m0.5']['vs_941857']['3048']}/{row['m0.85']['vs_941857']['3048']}/"
              f"{row['m1']['vs_941857']['3048']}", flush=True)
    # control: the single-stream combo at 0.85 must BE the 941857 arm in every band the metric reads
    ctl = res["combos"]["act"]["m0.85"]["vs_941857"]
    res["ctl_act_reproduces_941857"] = all(v == 0 for v in ctl.values())
    res["ctl_act_max_rel"] = float(np.max(np.abs(vecs[("act", 0.85)] - b1)) / np.max(np.abs(b1)))
    print(f"[{'+' if res['ctl_act_reproduces_941857'] else '!'}] CONTROL act@0.85 vs 941857 swaps "
          f"{ctl} rel {res['ctl_act_max_rel']:.2e}", flush=True)
    assert res["ctl_act_reproduces_941857"], "renormalised single-stream arm does not reproduce 941857"
    specs = []
    for name, (cn, m) in arms.items():
        f = vecs[(cn, float(m))]
        np.save(os.path.join(out, f"{name}.npy"), f)
        specs.append(f"{name}={os.path.basename(out)}/{name}.npy")
    json.dump(res, open(os.path.join(out, "e474.json"), "w"), indent=1)
    if specs:
        r = subprocess.run([sys.executable, os.path.join(HERE, "package_any.py"), out, R] + specs,
                           capture_output=True, text=True)
        sys.stdout.write(r.stdout[-3000:])
        sys.stderr.write(r.stderr[-3000:])
        assert r.returncode == 0, "package_any failed"
    print("[+] done", flush=True)


if __name__ == "__main__":
    main()
