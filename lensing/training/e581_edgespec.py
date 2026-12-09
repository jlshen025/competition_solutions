"""e581_edgespec.py OUT -- build the DEPLOYABLE band+edge Stein spec for one e580 mix (JP_MIX, e.g. B3 / L050) and
gate the one-pass `steinbandedge.SteinBandEdgeStream` against the screened features before any bundle is built.

SPEC (OUT/stein_spec.json): the spe20 band spec (e551_bandspe20agg_p6_s0) + an "edge" block -- edges from e575's ka,
edge_mean/edge_L = maha_fit of e575's ref TRAINING features (the exact constants e580 used), w_e = e575 w["ze"],
a = e580's mix weights, c = e580's dose.  Also OUT/dep_mix_test.npy (the Stein mix on test, the e517/e400 reference)
and OUT/dep_mix085.npy (the full arm = e580 mix_<JP_MIX>.npy, the e517 JP_REF_VEC).
KNOWN ANSWERS (asserted):
  (1) CPU: stat_from on [e551 fband | e575 fedge edge cols] reproduces e580's arm (rel < 1e-12) and, with a = (.5,.5,0),
      c = 1, the shipped spe20 mix (e551 dep_mix_test, rel < 1e-12).
  (2) GPU (JP_SMOKE_N maps, default 64, test maps 0..N-1): the one-pass features equal e551's band features and e575's
      edge features (max abs <= 1e-12 of the Z null sd), repeat == 0.0, and SteinBandStream (the shipped class) on the
      same maps equals its own e551 features (the no-op leg).  The edge-bin sums add to Z_tot (< 1e-9 of the sd).
Gate 1: every constant comes from TRAINING maps; every output is a per-map function.
"""
import json
import os
import shutil
import sys
import time

import numpy as np

import detmode

detmode.enable()
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e466_actstream as A  # noqa: E402
import e479_actreaders as R9  # noqa: E402
import steinband as SB  # noqa: E402
import steinbandedge as SBE  # noqa: E402
import steinedge as SE  # noqa: E402

R = os.path.join(HERE, "results")
MIX = os.environ.get("JP_MIX", "L050")
EAGG = os.environ.get("JP_EAGG", "e575_edgeagg_spe20_s0")
NETAGG = os.environ.get("JP_NETAGG", "e551_bandspe20agg_p6_s0")
E580 = os.environ.get("JP_E580", "e580_mixgrid_spe20_s0")
CKPT = os.environ.get("JP_CKPT", os.path.join(HERE, "package", "stein_members", "stein_e535_spec_p1_e20_raw.pt"))
SMOKE_N = int(os.environ.get("JP_SMOKE_N", "64"))
MULT = 0.85


def maha_fit(X, ridge=1e-9):
    m = X.mean(0)
    C = np.cov(X, rowvar=False)
    C = C + ridge * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    return m, np.linalg.cholesky(np.linalg.inv(C))


def main(out):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    spec = json.load(open(os.path.join(R, NETAGG, "stein_spec.json")))
    e5 = json.load(open(os.path.join(R, EAGG, "e575.json")))
    e8 = json.load(open(os.path.join(R, E580, "e580.json")))
    fer = np.load(os.path.join(R, EAGG, "fedge_ref.npy")).astype(np.float64)
    em, eL = maha_fit(fer[:, 1:])
    a = [float(x) for x in e8["mixes"][MIX]]
    c = float(e8["test"][MIX]["c"])
    assert abs(float(e5["w"]["zg"]) - float(spec["band"]["w_zg"])) == 0.0, "zglob weight differs from the spec"
    assert abs(float(e5["w"]["zb1"]) - float(spec["band"]["w_b1"])) == 0.0, "zb1 weight differs from the spec"
    edges = [int(x) for x in e5["ka"].get("edges", list(SE.EDGES))]      # e575's own fallback (5-bin default)
    assert fer.shape[1] == 1 + len(edges), (fer.shape, edges)
    new = dict(spec)
    new["edge"] = {"edges": edges, "edge_mean": em.tolist(), "edge_L": eL.tolist(), "w_e": float(e5["w"]["ze"]),
                   "a": a, "c": c}
    new["arm"] = (f"stein band+edge mix {MIX}, 1 member(s) {spec['members']}: 942028 + 0.85 x c({c:.6f}) x "
                  f"[{a[0]:.4f} w_zg zglob + {a[1]:.4f} w_b1 zb1 + {a[2]:.4f} w_e zedge]")
    new["stat"] = ("c*(a_g*w_zg*|Zbar_tot-mu|/sd + a_b*w_b1*||(Zbar_b-band_mean)@band_L|| + "
                   "a_e*w_e*||(Zbar_e-edge_mean)@edge_L||) (member-mean features; bands then edge-distance bins)")
    new["source"] = (f"e581 {MIX}: band block from {NETAGG}; edge block from {EAGG} ref TRAINING features "
                     f"(101x160 maps), a/c from {E580}")
    res = {"mix": MIX, "a": a, "c": c, "ka": {}}

    # (1) CPU known answers
    fb = np.load(os.path.join(R, NETAGG, "fband_test.npy")).astype(np.float64)
    fe = np.load(os.path.join(R, EAGG, "fedge_test.npy")).astype(np.float64)
    res["ka"]["col0_band_vs_edge_test_maxabs"] = float(np.max(np.abs(fb[:, 0] - fe[:, 0])))
    feats = np.concatenate([fb, fe[:, 1:]], axis=1)
    _, _, _, mix = SBE.SteinBandEdgeStream.stat_from(feats, new)
    arm_ref = np.load(os.path.join(R, E580, f"mix_{MIX}.npy")).astype(np.float64)
    held_mix = np.load(os.path.join(R, NETAGG, "dep_mix_test.npy")).astype(np.float64)
    held = R9.zvec(os.path.join(R, "e517_pkgfull_spe20_s0", "pkgstein.zip"))     # 945632's bytes, as e580 read them
    base = held - MULT * held_mix
    arm = base + MULT * mix
    res["ka"]["arm_vs_e580_rel"] = float(np.max(np.abs(arm - arm_ref)) / np.max(np.abs(arm_ref)))
    null_spec = json.loads(json.dumps(new))
    null_spec["edge"]["a"], null_spec["edge"]["c"] = [0.5, 0.5, 0.0], 1.0
    _, _, _, mix0 = SBE.SteinBandEdgeStream.stat_from(feats, null_spec)
    res["ka"]["noedge_vs_shipped_mix_rel"] = float(np.max(np.abs(mix0 - held_mix)) / np.max(np.abs(held_mix)))
    print(f"[ka] cpu {res['ka']}", flush=True)
    assert res["ka"]["arm_vs_e580_rel"] < 1e-12 and res["ka"]["noedge_vs_shipped_mix_rel"] < 1e-12, res["ka"]
    json.dump(new, open(os.path.join(out, "stein_spec.json"), "w"), indent=1)
    np.save(os.path.join(out, "dep_mix_test.npy"), mix)
    np.save(os.path.join(out, "dep_mix085.npy"), arm_ref)

    # (2) GPU one-pass known answers on test maps 0..SMOKE_N-1
    if SMOKE_N > 0:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        mask = np.load(A.MASK)
        tst = np.load(A.TEST, mmap_mode="r")
        X = np.asarray(tst[:SMOKE_N], dtype=np.float32)
        sd_null = float(np.load(os.path.join(R, EAGG, "fedge_null.npy"))[:, 0].std())
        sbe = SBE.SteinBandEdgeStream([CKPT], mask, dev, nprobe=int(new["nprobe"]), delta=float(new["delta"]), spec=new)
        t1 = time.time()
        f1 = sbe.zbar_bands(X)
        res["sec_per_map_bandedge"] = round((time.time() - t1) / SMOKE_N, 4)
        f2 = sbe.zbar_bands(X)
        s_new = sbe.score(X)
        del sbe
        sb = SB.SteinBandStream([CKPT], mask, dev, nprobe=int(spec["nprobe"]), delta=float(spec["delta"]), spec=spec)
        t1 = time.time()
        g1 = sb.zbar_bands(X)
        res["sec_per_map_band"] = round((time.time() - t1) / SMOKE_N, 4)
        nb = SB.NB
        res["ka"].update({
            "gpu_repeat": float(np.max(np.abs(f1 - f2))),
            "gpu_band_vs_e551": float(np.max(np.abs(f1[:, :1 + nb] - fb[:SMOKE_N])) / sd_null),
            "gpu_edge_vs_e575": float(np.max(np.abs(f1[:, 1 + nb:] - fe[:SMOKE_N, 1:])) / sd_null),
            "gpu_shippedclass_vs_e551": float(np.max(np.abs(g1 - fb[:SMOKE_N])) / sd_null),
            "gpu_onepass_band_vs_shippedclass": float(np.max(np.abs(f1[:, :1 + nb] - g1))),
            "gpu_edgesum_vs_ztot": float(np.max(np.abs(f1[:, 1 + nb:].sum(1) - f1[:, 0])) / sd_null),
            "gpu_score_vs_cpu_mix_rel": float(np.max(np.abs(s_new - mix[:SMOKE_N])) / np.max(np.abs(mix[:SMOKE_N])))})
        print(f"[ka] gpu {res['ka']}", flush=True)
        k = res["ka"]
        assert k["gpu_repeat"] == 0.0 and k["gpu_onepass_band_vs_shippedclass"] == 0.0, k
        assert k["gpu_band_vs_e551"] < 1e-9 and k["gpu_edge_vs_e575"] < 1e-9 and k["gpu_edgesum_vs_ztot"] < 1e-9, k
        assert k["gpu_score_vs_cpu_mix_rel"] < 1e-9, k
    res["seconds"] = round(time.time() - t0, 1)
    res["ka_ok"] = 1.0
    json.dump(res, open(os.path.join(out, "e581.json"), "w"), indent=1)
    cand = os.environ.get("JP_CAND_DIR", "").strip()
    if cand:                                   # stage the candidate spec for mkpackage (JP_PKG_STEIN_SPEC)
        os.makedirs(cand, exist_ok=True)
        shutil.copy(os.path.join(out, "stein_spec.json"), os.path.join(cand, "stein_spec.json"))
        print(f"[+] candidate spec staged at {cand}", flush=True)
    print(f"[+] done {res['seconds']}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
