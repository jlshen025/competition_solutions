"""e572_labelled.py OUT -- FUSED labelled-family breadth of the deliverable and its Stein-net alternatives.

WHY.  The public set cannot separate the Stein-net candidates (spe20 0.76416 · e40 0.76376 · ens_flip 0.76466: all
inside the net-swap scale, E643/E645), and the organizers rank on a private holdout whose OoD COMPOSITION may differ
(thread 2707).  The standing ruling: when candidates tie on the board, ship the one that generalizes.  Consult C31(b):
select on WORST-GROUP detection over a diverse set of departures.  Every earlier labelled read of the Stein nets was
the Stein stream ALONE on 4 families; this reads the WHOLE PACKAGE (all five legs) on all 7 e309 families x 2
amplitudes, via the materialised deliverable bundle itself, so it also proves the bundle runs on non-test maps.

POPULATIONS (training data only; nothing here reads the test set).  The 2424 held-out InD maps (realizations 232..255,
never seen by any fitted constant) + kit noise seed 424242 (= the msma/Stein null), and the e309 arms built on them by
BS.build_arm with e389's seeds (heavytail skipped: its treatment is the noise draw, which build_arm does not apply).
MODES (JP_MODE):
  arms   -> $JP_ARMDIR/shard_{k}.npy (float16, the test file's precision) + index.json
  stein  -> JP_TASK t: net = NETS[t // NSH], shard = t % NSH; writes OUT/st_<net>_<k>.npy (the band-mix scalar the
            bundle adds, SteinBandStream.score -- the bundle's own code path)
  agg    -> reads the bundle's per-shard outputs (JP_BUNDLE_RUN/shard_k/{ood_scores,stein}.npy) + the stein runs
            (JP_STEIN_RUN); fused_X = ood_spe20 - 0.85 st_spe20 + 0.85 st_X ; ens_X = ... + 0.85 c 0.5 (st_spe20+st_X)
            with e567's c; TPR grid mean (FPR .001-.05) of every arm vs the none arm, per candidate + worst-group.
KNOWN ANSWER: st_spe20 recomputed here must equal the bundle's own stein.npy (same code, same spec, same ckpt).
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e309_blindspot as BS  # noqa: E402

R = os.path.join(HERE, "results")
ARMDIR = os.environ.get("JP_ARMDIR", "e572_arms")
NSH = 8
SEED_NOISE = 424242
MULT = 0.85
NETS = {  # name: (checkpoint, band spec)
    "spe20": ("e535_spec_p1_e20_s0/score_raw.pt", "e551_bandspe20agg_p6_s0/stein_spec.json"),
    "e40": ("e535_spec_p1_e40_s0/score_raw.pt", "e551_bande40agg_p6_s0/stein_spec.json"),
    "flip": ("e570_flip_p1_e20_s0/score_raw.pt", "e551_bandflipagg_p6_s0/stein_spec.json"),
    "lr1e3": ("e535_spec_p1_e20_lr1e3_s0/score_raw.pt", "e551_bandlr1e3agg_p6_s0/stein_spec.json"),
}
NET_ORDER = list(NETS)
ENS_C = {"e40": ("e567_netarms_e40_s0", "e40"), "flip": ("e567_netarms_flip_s0", "flip"),
         "lr1e3": ("e567_netarms_lr1e3_s0", "lr1e3")}


def arm_list():
    arms = [("none", 0.0)]
    for kind, amps in BS.ARMS:
        if kind in ("none", "heavytail"):
            continue
        arms += [(kind, float(a)) for a in amps]
    return arms


def tag_of(kind, amp):
    return "none" if kind == "none" else f"{kind}_{amp:g}"


def mode_arms(out):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(ARMDIR, exist_ok=True)
    tr = np.load(BS.TRAIN, mmap_mode="r")
    vec0 = np.ascontiguousarray(tr[:, BS.R_LO:BS.R_HI, :]).reshape(-1, tr.shape[-1]).astype(np.float32)
    n0 = vec0.shape[0]
    mask = np.load(BS.MASK).astype(bool)
    mask_t = torch.as_tensor(mask, device=dev)
    noise = (np.random.default_rng(SEED_NOISE).standard_normal(vec0.shape) * BS.SIGMA).astype(np.float32)
    arms = arm_list()
    ntot = n0 * len(arms)
    bounds = np.linspace(0, ntot, NSH + 1).astype(int)
    shards = [np.lib.format.open_memmap(os.path.join(ARMDIR, f"shard_{k}.npy"), mode="w+", dtype=np.float16,
                                        shape=(int(bounds[k + 1] - bounds[k]), vec0.shape[1])) for k in range(NSH)]
    index = {"n_per_arm": n0, "arms": [], "bounds": bounds.tolist(), "seed_noise": SEED_NOISE,
             "realizations": [BS.R_LO, BS.R_HI]}
    t0 = time.time()
    for j, (kind, amp) in enumerate(arms):
        if kind == "none":
            maps, st = vec0 + noise, {}
        else:
            maps, st = BS.build_arm(vec0, mask_t, kind, amp, noise, seed=7 + int(amp * 1000), dev=dev)
        g0 = j * n0
        for k in range(NSH):
            lo, hi = max(g0, bounds[k]), min(g0 + n0, bounds[k + 1])
            if lo < hi:
                shards[k][lo - bounds[k]:hi - bounds[k]] = maps[lo - g0:hi - g0].astype(np.float16)
        index["arms"].append({"tag": tag_of(kind, amp), "row0": g0, "row1": g0 + n0, **st})
        print(f"  arm {tag_of(kind, amp):>16s} rows {g0}..{g0 + n0}  {time.time() - t0:.0f}s", flush=True)
        del maps
    for s in shards:
        s.flush()
    # KNOWN ANSWER: the none arm's float16 rows must equal the plain held-out + noise draw rounded to float16
    k0 = np.load(os.path.join(ARMDIR, "shard_0.npy"), mmap_mode="r")
    index["ka_none_f16_maxabs"] = float(np.max(np.abs(k0[:64].astype(np.float32)
                                                     - (vec0[:64] + noise[:64]).astype(np.float16).astype(np.float32))))
    json.dump(index, open(os.path.join(ARMDIR, "index.json"), "w"), indent=1)
    json.dump(index, open(os.path.join(out, "e572_arms.json"), "w"), indent=1)
    print(f"[+] arms done: {len(arms)} arms x {n0} = {ntot} maps in {NSH} shards; ka {index['ka_none_f16_maxabs']}",
          flush=True)


def mode_stein(out):
    import steinband as SB
    t = int(os.environ.get("JP_TASK", os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    net, k = NET_ORDER[t // NSH], t % NSH
    ck, sp = NETS[net]
    spec = json.load(open(os.path.join(R, sp)))
    dev = "cuda"
    mask = np.load(BS.MASK).astype(bool)
    maps = np.load(os.path.join(ARMDIR, f"shard_{k}.npy"), mmap_mode="r")
    stream = SB.SteinBandStream([os.path.join(R, ck)], mask, dev, nprobe=int(spec["nprobe"]),
                                delta=float(spec["delta"]), spec=spec)
    t0 = time.time()
    st = np.asarray(stream.score(maps), dtype=np.float64)
    assert st.shape == (maps.shape[0],) and np.isfinite(st).all()
    np.save(os.path.join(out, f"st_{net}_{k}.npy"), st)
    print(f"[+] stein {net} shard {k}: n={st.size} {time.time() - t0:.0f}s", flush=True)


def mode_agg(out):
    bund = os.path.join(R, os.environ["JP_BUNDLE_RUN"])
    srun = os.path.join(R, os.environ["JP_STEIN_RUN"])
    index = json.load(open(os.path.join(ARMDIR, "index.json")))
    ood = np.concatenate([np.load(os.path.join(bund, f"shard_{k}", "ood_scores.npy")) for k in range(NSH)])
    stb = np.concatenate([np.load(os.path.join(bund, f"shard_{k}", "stein.npy")) for k in range(NSH)])
    st = {n: np.concatenate([np.load(os.path.join(srun, f"st_{n}_{k}.npy")) for k in range(NSH)]) for n in NET_ORDER}
    res = {"ka_spe20_vs_bundle_maxrel": float(np.max(np.abs(st["spe20"] - stb)) / np.max(np.abs(stb))),
           "ka_spe20_vs_bundle_rho": float(np.corrcoef(np.argsort(np.argsort(st["spe20"])),
                                                       np.argsort(np.argsort(stb)))[0, 1])}
    base_wo = ood - MULT * stb
    cand = {"spe20": ood, "nostein": base_wo}
    for n in NET_ORDER[1:]:
        cand[f"new_{n}"] = base_wo + MULT * st[n]
        d, key = ENS_C[n]
        c = float(json.load(open(os.path.join(R, d, "e567.json")))["nets"][key]["ens_c"])
        cand[f"ens_{n}"] = base_wo + MULT * c * 0.5 * (stb + st[n])
    for n in NET_ORDER:
        cand[f"solo_{n}"] = st[n]
    rows = {a["tag"]: (a["row0"], a["row1"]) for a in index["arms"]}
    tags = [t for t in rows if t != "none"]
    table = {}
    for cname, v in cand.items():
        null = v[rows["none"][0]:rows["none"][1]]
        table[cname] = {t: float(BS.tpr_curve(v[rows[t][0]:rows[t][1]], null)["grid_mean"]) for t in tags}
        vals = np.array([table[cname][t] for t in tags])
        table[cname]["_mean"] = float(vals.mean())
        table[cname]["_worst"] = float(vals.min())
    # worst-group over DETECTABLE arms only: arms where the deliverable itself clears 2x the random floor
    detect = [t for t in tags if table["spe20"][t] > 0.025]
    for cname in cand:
        table[cname]["_worst_detectable"] = float(min(table[cname][t] for t in detect)) if detect else float("nan")
        table[cname]["_mean_detectable"] = float(np.mean([table[cname][t] for t in detect])) if detect else float("nan")
    res.update({"tags": tags, "detectable": detect, "table": table})
    json.dump(res, open(os.path.join(out, "e572.json"), "w"), indent=1)
    print(f"[ka] st_spe20 vs bundle stein.npy maxrel {res['ka_spe20_vs_bundle_maxrel']:.3e} "
          f"rho {res['ka_spe20_vs_bundle_rho']:.7f}", flush=True)
    hdr = "cand".ljust(12) + " ".join(t[:9].rjust(9) for t in tags) + "   mean  worst  w_det  m_det"
    print(hdr, flush=True)
    for cname, r in table.items():
        print(cname.ljust(12) + " ".join(f"{r[t]:9.4f}" for t in tags)
              + f" {r['_mean']:.4f} {r['_worst']:.4f} {r['_worst_detectable']:.4f} {r['_mean_detectable']:.4f}",
              flush=True)
    print("[+] done", flush=True)


if __name__ == "__main__":
    o = sys.argv[1]
    m = os.environ.get("JP_MODE", "")
    {"arms": mode_arms, "stein": mode_stein, "agg": mode_agg}[m](o)
