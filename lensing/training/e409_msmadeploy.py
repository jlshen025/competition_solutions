"""e409_msmadeploy.py OUT_DIR -- can the msma stream enter the final-eval PACKAGE?

Three questions, one job, all on frozen training-side state (msmadeploy.MsmaStream):

  (1) REPRODUCTION.  Rebuilt from score.pt + ref_feat.npy alone, does each member reproduce the
      `test_score.npy` its training job cached for the 10,000 public maps?  Cross-process float32
      convolution is NOT bit-exact here (Setup (g): 8.6e-4 max-rel once), so the gate is scoped to
      what the metric reads: the FUSED arm's top-3048 band membership and its argsort, not bits.
  (2) PURITY.  Does a map's score depend on its batch-mates?  96 maps scored in order vs reversed.
  (3) THE PRIVATE-HOLDOUT RISK THAT WAS NEVER MEASURED FOR MSMA: its deep-tail false-positive
      rate on the 4,000 ORGANIZER-noised Phase-1 InD maps -- solo, and FUSED with the best9 base
      exactly as the package would ship it.  E327 measured the base alone at 0.002 beyond the
      held-out p99.9 (2.0x nominal); that is the control this job must reproduce first.

Also stages the package assets (renamed per member, since the bundler copies FLAT by basename) and
times the stream per 1000 maps against the phase's 1200 s per-run cap.

Env: JP_MSMA_MEMBERS  comma list of run names under results/ (each has score.pt, ref_feat.npy,
                      test_score.npy, null.npy)
     JP_ARMS_CHECK    JSON {arm_name: [fused_npy_relpath, [member names], weight]} -- cached fused
                      vectors (e398 fuser outputs) to reproduce at the band level.
GATE 1: nothing here is fitted on an evaluation map; every threshold is a held-out TRAINING
quantile; organizer-noised maps are InD and only COUNTED, never fitted on.
"""
import json
import os
import shutil
import sys
import time
import zipfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import msmadeploy as MD                                              # noqa: E402

R = os.path.join(HERE, "results")
DATA = os.environ.get("LENSING_DATA_DIR", "data")
TEST = os.path.join(DATA, "WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy")
MASK = os.path.join(DATA, "WIDE12H_bin2_2arcmin_mask.npy")
ORG = os.path.join(DATA, "phase1", "WIDE12H_bin2_2arcmin_kappa_noisy_test.npy")
BASE_ORG = os.path.join(R, "e331_oocmatched_ctl_s0", "scores_p1noisy_best9.npy")
BASE_HO = os.path.join(R, "e327_best9ooc_matched_s0", "scores_heldout.npy")
BASE_NULL_FUSER = os.path.join(R, "e309_blindspot_s0", "arm_none", "ood_scores.npy")
MIRROR_BASE = os.environ.get("LENSING_MIRROR_ZIP", "929149__k1strict.zip")
K = 3048


def op_spread(x):
    return float(np.quantile(x, 0.999) - np.quantile(x, 0.95))


def exceed(v, null):
    return {f"gt_p{q}": float((np.asarray(v) > np.percentile(null, q)).mean())
            for q in (95, 99, 99.9)}


def topk(v, k=K):
    return set(np.argsort(-np.asarray(v), kind="stable")[:k].tolist())


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    names = [s.strip() for s in os.environ["JP_MSMA_MEMBERS"].split(",") if s.strip()]
    checks = json.loads(os.environ.get("JP_ARMS_CHECK", "{}"))
    res = {"members": names, "arms": {}}
    t0 = time.time()

    mask = np.load(MASK)
    stream = MD.MsmaStream([(f"{R}/{n}/score.pt", f"{R}/{n}/ref_feat.npy") for n in names],
                           mask, dev)
    print(f"[*] {len(names)} members loaded, widths {[m.width for m in stream.members]}  "
          f"{time.time()-t0:.0f}s", flush=True)

    # ------------------------------------------------ (1) public reproduction, per member
    tv = np.load(TEST, mmap_mode="r")
    pub = np.empty((len(names), len(tv)))
    t1 = time.time()
    for i in range(0, len(tv), 2400):
        pub[:, i:i + 2400] = stream.member_scores(np.asarray(tv[i:i + 2400], dtype=np.float32))
    per1000 = (time.time() - t1) / len(tv) * 1000
    res["seconds_per_1000_maps_all_members"] = per1000
    res["projected_seconds_10k"] = per1000 * 10
    np.save(os.path.join(out, "msma_public_members.npy"), pub)
    rep = {}
    for k, n in enumerate(names):
        c = np.load(f"{R}/{n}/test_score.npy").astype(np.float64)
        rel = np.abs(pub[k] - c) / np.maximum(np.abs(c), 1e-300)
        rho = float(np.corrcoef(np.argsort(np.argsort(pub[k])), np.argsort(np.argsort(c)))[0, 1])
        rep[n] = {"max_rel": float(rel.max()), "median_rel": float(np.median(rel)),
                  "n_bit_exact": int((pub[k] == c).sum()), "spearman": rho}
        print(f"[*] {n}: max_rel {rel.max():.2e} median {np.median(rel):.2e} "
              f"bit-exact {int((pub[k]==c).sum())}/{len(c)} rho {rho:.8f}", flush=True)
    res["member_reproduction"] = rep
    print(f"[*] public scored: {per1000:.1f} s / 1000 maps for {len(names)} member(s)", flush=True)

    # base vector the e398 fuser used, from the byte-exact submission mirror
    with zipfile.ZipFile(MIRROR_BASE) as z:
        base_pub = np.asarray(json.load(z.open("result.json"))["ood_scores"], dtype=np.float64)
    bn = np.load(BASE_NULL_FUSER).astype(np.float64)

    # ------------------------------------------------ band-level reproduction of fused arms
    for arm, (rel_npy, mem, mult) in checks.items():
        idx = [names.index(m) for m in mem]
        s_new = pub[idx].mean(0)
        s_old = np.mean([np.load(f"{R}/{m}/test_score.npy") for m in mem], axis=0)
        nul = np.mean([np.load(f"{R}/{m}/null.npy") for m in mem], axis=0)
        w = op_spread(bn) / op_spread(nul) * float(mult)
        cached = np.load(os.path.join(R, rel_npy)).astype(np.float64)
        fused_old = base_pub + w * s_old
        fused_new = base_pub + w * s_new
        rec_ok = float(np.abs(fused_old - cached).max() / np.abs(cached).max())
        swap = len(topk(fused_old) - topk(fused_new))
        order = bool(np.array_equal(np.argsort(fused_old, kind="stable"),
                                    np.argsort(fused_new, kind="stable")))
        res["arms"][arm] = {"w": w, "cached_rebuild_rel": rec_ok, "band_swaps_vs_cached": swap,
                            "argsort_identical": order}
        print(f"[{'+' if swap == 0 else '!'}] {arm}: w={w:.6f}  cached-rebuild rel {rec_ok:.1e}  "
              f"top-{K} swaps vs cached {swap}  argsort identical {order}", flush=True)

    # ------------------------------------------------ (2) purity: batch composition
    blk = np.asarray(tv[:96], dtype=np.float32)
    a = stream.member_scores(blk)
    b = stream.member_scores(blk[::-1])[:, ::-1]
    c = stream.member_scores(blk[:50])          # 50 -> padded to 96: different batch-mates
    res["purity_reverse_max_rel"] = float((np.abs(a - b) / np.abs(a)).max())
    res["purity_subset_max_rel"] = float((np.abs(a[:, :50] - c) / np.abs(a[:, :50])).max())
    print(f"[*] purity: reversed-order max rel {res['purity_reverse_max_rel']:.2e} · "
          f"different batch-mates max rel {res['purity_subset_max_rel']:.2e}", flush=True)

    # ------------------------------------------------ (3) organizer-noised InD deep tail
    org = np.load(ORG, mmap_mode="r")
    so = np.empty((len(names), len(org)))
    for i in range(0, len(org), 2400):
        so[:, i:i + 2400] = stream.member_scores(np.asarray(org[i:i + 2400], dtype=np.float32))
    np.save(os.path.join(out, "msma_org_members.npy"), so)
    nulls = np.stack([np.load(f"{R}/{n}/null.npy") for n in names])
    base_org = np.load(BASE_ORG).astype(np.float64)
    base_ho = np.load(BASE_HO).astype(np.float64)
    assert base_org.shape == (len(org),) and base_ho.shape == (nulls.shape[1],)
    # control: the base alone must reproduce E327's recorded 0.002
    res["ctl_base_only"] = exceed(base_org, base_ho)
    # control: null vs itself (halves) -- nominal rates
    hh = len(base_ho) // 2
    res["ctl_null_halves"] = exceed(base_ho[:hh], base_ho[hh:])
    print(f"[*] CONTROL base-only organizer exceedance {res['ctl_base_only']} (E327: gt_p99.9 "
          f"0.002)", flush=True)
    fp = {}
    for arm, (rel_npy, mem, mult) in list(checks.items()) + [("solo_each", (None, None, None))]:
        if arm == "solo_each":
            for k, n in enumerate(names):
                fp[f"solo_{n}"] = exceed(so[k], nulls[k])
            continue
        idx = [names.index(m) for m in mem]
        w = res["arms"][arm]["w"]
        s_org, s_nul = so[idx].mean(0), nulls[idx].mean(0)
        fp[f"solo_{arm}"] = exceed(s_org, s_nul)
        fp[f"fused_{arm}"] = exceed(base_org + w * s_org, base_ho + w * s_nul)
    res["organizer_fp"] = fp
    for k2, v in fp.items():
        print(f"    {k2:40s} {v}", flush=True)

    # ------------------------------------------------ stage package assets
    stage = os.path.join(out, "pkg")
    os.makedirs(stage, exist_ok=True)
    for n in names:
        shutil.copy2(f"{R}/{n}/score.pt", os.path.join(stage, f"msma_{n}.pt"))
        shutil.copy2(f"{R}/{n}/ref_feat.npy", os.path.join(stage, f"msma_{n}_ref.npy"))
    for arm, (rel_npy, mem, mult) in checks.items():
        json.dump({"arm": arm, "weight": res["arms"][arm]["w"],
                   "members": [{"ckpt": f"msma_{m}.pt", "ref": f"msma_{m}_ref.npy"} for m in mem],
                   "source": {"fused_npy": rel_npy, "mult": mult}},
                  open(os.path.join(stage, f"msma_spec_{arm}.json"), "w"), indent=1)

    worst_band = max([v["band_swaps_vs_cached"] for v in res["arms"].values()] or [0])
    res["worst_band_swaps"] = worst_band
    base_ctl_ok = abs(res["ctl_base_only"]["gt_p99.9"] - 0.002) < 1e-9
    res["ctl_base_reproduces_e327"] = bool(base_ctl_ok)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out, "e409.json"), "w"), indent=1)
    print(f"[+] done {res['seconds']}s · worst band swaps {worst_band} · base control "
          f"{'OK' if base_ctl_ok else 'MISMATCH'}", flush=True)


if __name__ == "__main__":
    main()
