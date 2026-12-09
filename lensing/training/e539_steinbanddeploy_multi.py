"""e539_steinbanddeploy_multi.py OUT -- e529 generalised to ANY set of score nets (member-MEAN band features, exactly
what `SteinBandStream.zbar_bands` ships).  JP_CKPTS = comma list of checkpoint paths (default: the shipped e395 net,
which must reproduce e529 bit-for-bit); JP_MEMBER_NAMES = matching bundle asset names for the spec; JP_SCREEN_ARM =
the e536 screen arm (.npy) of the SAME net set, for the deploy-vs-screen transfer read.  The e515 zglob exactness
KAs apply only when the members are exactly [e395].  KA col0 is against SteinStream's member-MEAN Z.

e529_steinbanddeploy.py OUT -- the zb1 Stein band stream (E549, paid in the 943880 mix, E556) through the
DEPLOYABLE code path (`steinband.SteinBandStream`: CPU probes from the map's own bytes, FD J r, fp32 convs),
member e395 only, JP_NPROBE=2 probes, delta 1e-2 -- exactly the shipped Stein leg's settings (E537/E545).

Array mode (JP_NSHARD tasks, interleaved 32-map chunks): per chunk, (1, n, 7) features [Z_tot, Z_b x6] for
ref = training realizations 0..159 per cosmology (kit noise seed 1000+c) · null = held-out realizations 232..255
(noise seed 424242) · org = 4000 organizer-noised Phase-1 maps · test = the 10k public maps (as e515).
Shard 0 KNOWN ANSWERS on 16 null maps:  ka_col0_vs_steindeploy (col 0 == SteinStream.z_members, must be 0.0) ·
ka_repeat (0.0) · ka_parseval (|sum_b Z_b - Z_tot| / screen sd, < 1e-6) · ka_batchcomp (<= 1e-3 sd).
AGG (JP_AGG=1): zglob_dep (mu/sd from ref; must reproduce e515's deployed m0 spec and test vector exactly),
zb1_dep (pooled Mahalanobis over the 6 bands, mean/cov from ref), w's by op_spread vs the base null (as e510),
the weighted mix, org q99.9, grid cover, TRANSFER reads vs the screened arms the server scored (943880 mix,
943882 zb1-alone: rank rho + top-3048 set differences), then the frozen band spec + packaged zips.
Gate 1: every quantity is a per-map function; all constants come from TRAINING maps only.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

import detmode

detmode.enable()
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e309_blindspot as BS  # noqa: E402
import e466_actstream as A  # noqa: E402
import e479_actreaders as R9  # noqa: E402
import steinband as SB  # noqa: E402
import steindeploy as SD  # noqa: E402

R = os.path.join(HERE, "results")
SUB = os.path.join(os.path.dirname(HERE), "submission", "codabench")
SCREEN = os.path.join(R, "e510_steinagg_s0")
DEP515 = os.path.join(R, "e515_steindeployagg_s0")
CKPT_E395 = os.path.join(R, "e395_msmacap_s0", "score.pt")
CKPTS = [c for c in os.environ.get("JP_CKPTS", CKPT_E395).split(",") if c]
NAMES = [c for c in os.environ.get("JP_MEMBER_NAMES", "msma_e395_msmacap_s0.pt").split(",") if c]
assert len(NAMES) == len(CKPTS), (NAMES, CKPTS)
IS_E395 = [os.path.realpath(c) for c in CKPTS] == [os.path.realpath(CKPT_E395)]
SCREEN_ARM = os.environ.get("JP_SCREEN_ARM", "")
NTR = 160
NPROBE = int(os.environ.get("JP_NPROBE", "2"))
DELTA = float(os.environ.get("JP_DELTA", "1e-2"))
NSHARD = int(os.environ.get("JP_NSHARD", "1"))
SHARD = int(os.environ.get("JP_SHARD", os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
AGG = int(os.environ.get("JP_AGG", "0"))
FEATDIR = os.environ.get("JP_FEATDIR", "")
SMOKE = int(os.environ.get("JP_SMOKE", "0"))
CH = 32
SHARE = 0.5
MULT = 0.85


def tasks_for(ncos, ntr, nnull, norg, ntest):
    t = [("ref", c, 0, ntr) for c in range(ncos)]
    t += [("null", -1, i, min(i + CH, nnull)) for i in range(0, nnull, CH)]
    t += [("org", -1, i, min(i + CH, norg)) for i in range(0, norg, CH)]
    t += [("test", -1, i, min(i + CH, ntest)) for i in range(0, ntest, CH)]
    return t


def maha_fit(X, ridge=1e-9):
    m = X.mean(0)
    C = np.cov(X, rowvar=False)
    C = C + ridge * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    return m, np.linalg.cholesky(np.linalg.inv(C))


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    kmm = np.load(A.TRAIN, mmap_mode="r")
    ncos, ntr, norg, ntest = kmm.shape[0], NTR, 4000, 10000
    if SMOKE:
        ncos, ntr, norg, ntest = 3, 8, 32, 64
    nnull = ncos * (BS.R_HI - BS.R_LO)
    mask = np.load(A.MASK).astype(bool)
    featdir = FEATDIR or os.path.join(out, "feats")
    os.makedirs(featdir, exist_ok=True)
    tasks = tasks_for(ncos, ntr, nnull, norg, ntest)
    res = {"ntr": ntr, "nprobe": NPROBE, "delta": DELTA, "ckpts": CKPTS, "is_e395": IS_E395, "nshard": NSHARD, "shard": SHARD,
           "agg": AGG, "n_tasks": len(tasks), "smoke": SMOKE, "kedges": list(SB.KEDGES)}
    scr = json.load(open(os.path.join(SCREEN, "e510.json")))
    sd_screen = float(scr["ref_sd"][0])
    if not AGG:
        stream = SB.SteinBandStream(CKPTS, mask, dev, nprobe=NPROBE, delta=DELTA)
        khold = np.asarray(kmm[:ncos, BS.R_LO:BS.R_HI], dtype=np.float32)
        null = khold.reshape(-1, khold.shape[-1])
        del khold
        null = null + (np.random.default_rng(424242).standard_normal(null.shape) * A.SIGMA).astype(np.float32)
        if SHARD == 0:
            v16 = null[:16]
            old = SD.SteinStream(CKPTS, mask, dev, nprobe=NPROBE, delta=DELTA)
            z_old = old.z_members(v16).mean(0)
            f1 = stream.z_bands(v16).mean(0)
            f2 = stream.z_bands(v16).mean(0)
            f_alone = stream.z_bands(v16[:4]).mean(0)
            f_shift = stream.z_bands(v16[:8]).mean(0)[:4]
            ka = {"ka_col0_vs_steindeploy": float(np.max(np.abs(f1[:, 0] - z_old))),
                  "ka_repeat": float(np.max(np.abs(f1 - f2))),
                  "ka_parseval": float(np.max(np.abs(f1[:, 1:].sum(1) - f1[:, 0])) / sd_screen),
                  "ka_batchcomp": float(np.max(np.abs(f_alone - f_shift))) / sd_screen,
                  "first2": f1[:2].tolist()}
            tt = time.time()
            stream.z_bands(null[:64])
            ka["sec_per_map"] = round((time.time() - tt) / 64, 5)
            json.dump(ka, open(os.path.join(featdir, "ka.json"), "w"), indent=1)
            print(f"[ka] {json.dumps(ka)}", flush=True)
            del old
        org = np.load(R9.P1_NOISY, mmap_mode="r")
        tst = np.load(A.TEST, mmap_mode="r")
        for j, (key, c, lo, hi) in enumerate(tasks):
            if j % NSHARD != SHARD:
                continue
            if key == "ref":
                X = np.asarray(kmm[c, lo:hi], dtype=np.float32)
                X = X + np.random.default_rng(1000 + c).standard_normal(X.shape).astype(np.float32) * A.SIGMA
                tag = f"ref{c:03d}"
            elif key == "null":
                X, tag = null[lo:hi], f"null_{lo:06d}"
            elif key == "org":
                X, tag = np.asarray(org[lo:hi], dtype=np.float32), f"org_{lo:06d}"
            else:
                X, tag = np.asarray(tst[lo:hi], dtype=np.float32), f"test_{lo:06d}"
            np.save(os.path.join(featdir, f"f_{tag}.npy"), stream.z_bands(X).mean(0))
            if j % (20 * NSHARD) == SHARD:
                print(f"    task {j}/{len(tasks)} {tag} {time.time()-t0:.0f}s", flush=True)
        json.dump({"shard": SHARD, "seconds": round(time.time() - t0, 1)},
                  open(os.path.join(featdir, f"done_{SHARD:02d}.json"), "w"))
        print(f"[+] shard {SHARD}/{NSHARD} done {time.time()-t0:.0f}s", flush=True)
        return

    done = sorted(f for f in os.listdir(featdir) if f.startswith("done_"))
    assert len(done) == NSHARD, f"need {NSHARD} shard markers, found {done}"
    ka = json.load(open(os.path.join(featdir, "ka.json")))
    res.update({k: v for k, v in ka.items() if k != "first2"})

    def gather(prefix):
        fs = sorted(f for f in os.listdir(featdir) if f.startswith(f"f_{prefix}"))
        return np.concatenate([np.load(os.path.join(featdir, f)) for f in fs], axis=0)
    F = {"ref": np.concatenate([np.load(os.path.join(featdir, f"f_ref{c:03d}.npy")) for c in range(ncos)], axis=0),
         "null": gather("null_"), "org": gather("org_"), "test": gather("test_")}
    assert F["ref"].shape == (ncos * ntr, 1 + SB.NB) and F["null"].shape[0] == nnull, (F["ref"].shape,)
    assert F["org"].shape[0] == norg and F["test"].shape[0] == ntest
    assert all(np.isfinite(v).all() for v in F.values())
    for k, v in F.items():
        np.save(os.path.join(out, f"fband_{k}.npy"), v)
    mu, sd = float(F["ref"][:, 0].mean()), float(F["ref"][:, 0].std())
    bmean, bL = maha_fit(F["ref"][:, 1:])
    bn = np.load(A.BASE_NULL).astype(np.float64)
    zg0 = {k: np.abs(v[:, 0] - mu) / sd for k, v in F.items()}
    y = {k: (v[:, 1:] - bmean) @ bL for k, v in F.items()}
    zb1 = {k: np.sqrt((v ** 2).sum(1)) for k, v in y.items()}
    w_zg = float(R9.op_spread(bn) / R9.op_spread(zg0["null"]))
    w_b1 = float(R9.op_spread(bn) / R9.op_spread(zb1["null"]))
    spec = {"arm": f"stein band mix, {len(NAMES)} member(s) {NAMES}: 942028 + 0.85 x [0.5 w_zg zglob + 0.5 w_b1 zb1]",
            "stat": "share*w_zg*|Zbar_tot-mu|/sd + (1-share)*w_b1*||(Zbar_b-band_mean)@band_L|| (member-mean features)",
            "members": NAMES, "nprobe": NPROBE, "delta": DELTA, "mu": mu, "sd": sd,
            "weight": 1.0, "mult": MULT,
            "band": {"kedges": list(SB.KEDGES), "band_mean": bmean.tolist(), "band_L": bL.tolist(),
                     "w_zg": w_zg, "w_b1": w_b1, "share": SHARE},
            "source": f"e539 {os.path.basename(out.rstrip('/'))} (mu/sd/band_mean/band_L from 101x160 TRAINING maps; "
                      "w = op_spread(base null)/op_spread(null))"}
    # the class's own stat function must reproduce the arithmetic above (the code the bundle runs)
    zg_c, zb_c, mix = {}, {}, {}
    for k, v in F.items():
        zg_c[k], zb_c[k], mix[k] = SB.SteinBandStream.stat_from(v, spec)
    res["ka_statfrom_zglob"] = float(max(np.max(np.abs(zg_c[k] - zg0[k])) for k in F))
    res["ka_statfrom_zb1"] = float(max(np.max(np.abs(zb_c[k] - zb1[k])) for k in F))
    res["w_zg"], res["w_b1"] = w_zg, w_b1
    if IS_E395:
        # zglob part must be e515's deployed m0 stream EXACTLY (same code path, same populations)
        s515 = json.load(open(os.path.join(DEP515, "stein_spec_m0.json")))
        res["ka_mu_vs_e515"] = abs(mu - float(s515["mu"]))
        res["ka_sd_vs_e515"] = abs(sd - float(s515["sd"]))
        d515 = np.load(os.path.join(DEP515, "dep_m0_test.npy")).astype(np.float64)[:ntest]
        res["ka_zglob_test_vs_e515"] = float(np.max(np.abs(zg0["test"] - d515)))
        res["w_zg_vs_e515_spec"] = w_zg - float(s515["w_train"])
    # screen zb1 of the SAME net set (e510-style agg dir(s); member-mean features) for the transfer read
    sdirs = [d for d in os.environ.get("JP_SCREEN_AGGS", SCREEN).split(",") if d]
    Xs = {k: sum(np.load(os.path.join(d, f"st_{k}.npy")).astype(np.float64)[:, 1:7] for d in sdirs) / len(sdirs)
          for k in ("ref", "test")}
    sm, sL = maha_fit(Xs["ref"])
    zb1_scr = np.sqrt((((Xs["test"] - sm) @ sL) ** 2).sum(1))[:ntest]
    res["rho_zb1_dep_vs_screen"] = R9.spear(zb1["test"], zb1_scr)
    b2 = R9.zvec(os.path.join(SUB, "942028__g8n_085.zip"))[:ntest]
    arms = {"dep_mix085": b2 + MULT * mix["test"], "dep_b1_085": b2 + MULT * w_b1 * zb1["test"],
            "dep_zg085": b2 + MULT * w_zg * zg0["test"]}
    refs = {"dep_mix085": "943880__stzb1_mix085.zip", "dep_b1_085": "943882__stz_b1_085.zip",
            "dep_zg085": "943841__stz_glob_085.zip"}
    res["arms"] = {}
    for name, v in arms.items():
        np.save(os.path.join(out, f"{name}.npy"), v)
        row = {}
        zp = os.path.join(SUB, refs[name])
        rv = R9.rank_desc(v)
        if os.path.exists(zp):
            sv = R9.zvec(zp)[:ntest]
            rs = R9.rank_desc(sv)
            row = {"vs_server_zip": refs[name], "rho": R9.spear(v, sv),
                   "swaps": {str(K): int(((rv < K) & (rs >= K)).sum()) for K in R9.KS}}
        if name == "dep_mix085" and SCREEN_ARM:
            sa = np.load(SCREEN_ARM).astype(np.float64)[:ntest]
            ra = R9.rank_desc(sa)
            row["vs_screen_arm"] = SCREEN_ARM
            row["rho_screen"] = R9.spear(v, sa)
            row["swaps_screen"] = {str(K): int(((rv < K) & (ra >= K)).sum()) for K in R9.KS}
        res["arms"][name] = row
        print(f"[+] {name}: {row}", flush=True)
    ncos_ = F["ref"].shape[0] // ntr
    res["streams"] = {}
    for name, s in (("zglob", zg0), ("zb1", zb1), ("mix", mix)):
        thr = float(np.quantile(s["null"], 0.999))
        ex = (s["ref"].reshape(ncos_, ntr) > thr).mean(1)
        res["streams"][name] = {"org_q999": float((s["org"] > thr).mean()),
                                "org_q99": float((s["org"] > np.quantile(s["null"], 0.99)).mean()),
                                "test_q999": float((s["test"] > thr).mean()),
                                "grid_exceed_max": float(ex.max()), "grid_n_gt_1pct": int((ex > 0.01).sum())}
        for k in ("null", "org", "test"):
            np.save(os.path.join(out, f"dep_{name}_{k}.npy"), s[k])
        print(f"[+] stream {name}: {res['streams'][name]}", flush=True)
    res["mix_vs_943880_swaps_K3048"] = res["arms"]["dep_mix085"].get("swaps", {}).get("3048", -1)
    res["mix_vs_screen_swaps_K3048"] = res["arms"]["dep_mix085"].get("swaps_screen", {}).get("3048", -1)
    json.dump(spec, open(os.path.join(out, "stein_spec.json"), "w"), indent=1)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out, "e539.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k.startswith("ka") or k.startswith("rho")}, indent=1), flush=True)
    assert res["ka_col0_vs_steindeploy"] == 0.0 and res["ka_repeat"] == 0.0, "band path moved Z_tot / not re-runnable"
    assert res["ka_parseval"] < 1e-6 and res["ka_batchcomp"] <= 1e-3, (res["ka_parseval"], res["ka_batchcomp"])
    assert res["ka_statfrom_zglob"] < 1e-12 and res["ka_statfrom_zb1"] < 1e-9, "stat_from disagrees"
    if not SMOKE:
        # e515 is the 2-probe deployed zglob: exactness is owed only at its probe count (JP_NPROBE=2)
        if NPROBE == 2 and IS_E395:
            assert res["ka_zglob_test_vs_e515"] <= 1e-9, f"zglob not e515-exact: {res['ka_zglob_test_vs_e515']}"
        try:
            rel = os.path.basename(out.rstrip("/"))
            r = subprocess.run([sys.executable, os.path.join(HERE, "package_any.py"), out, R]
                               + [f"{n}={rel}/{n}.npy" for n in ("dep_mix085", "dep_b1_085")],
                               capture_output=True, text=True)
            sys.stdout.write(r.stdout[-3000:])
            sys.stderr.write(r.stderr[-3000:])
            print(f"[*] package_any rc={r.returncode}", flush=True)
        except Exception as e:                                       # packaging is non-fatal
            print(f"[!] package_any raised {e!r}", flush=True)
    print(f"[+] done {res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
