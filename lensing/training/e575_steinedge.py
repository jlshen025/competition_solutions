"""e575_steinedge.py OUT -- Stein gaps split by distance to the mask edge (steinedge.SteinEdgeStream), screened on the
held-best (spe20 bundle, 945632) exactly as e539/e567 screen a Stein readout.

MECHANISM UNDER TEST (steinedge docstring): the per-pixel null spread of z_i = eps_i^2 - J_ii is largest next to mask
edges, where the denoiser has least context; a covariance-weighted readout over edge-distance bins then beats the flat
global sum.  PRE-REGISTERED: mechanism CONFIRMED iff the per-pixel null variance of the d==1 bin is >=1.5x that of the
interior (d>=16) bin AND some edge arm raises the mix test>q999 over the net's shipped mix at org q99.9 <= 0.2%;
REFUTED iff the per-pixel variance ratio is < 1.2 (edges are not noisier).

Array mode (JP_NSHARD tasks): the IDENTICAL populations e539 read (ref = realizations 0..159 + rng(1000+c) · null =
232..255 + rng(424242) · org · test) -> f_<tag>.npy (n, 1 + NE) member-mean features.  Shard 0 KNOWN ANSWERS on 16
null maps: col 0 == SteinStream.z_members (same process, must be 0.0) · sum of edge bins == col 0 (< 1e-9 of the
null sd) · repeat == 0.0.  AGG (JP_AGG=1): arms replacing the net's Stein mix (the net's e551 agg supplies zb1 and its
shipped mix):  E = .5 w_zg zglob + .5 w_e ze · B3 = (w_zg zglob + w_b1 zb1 + w_e ze)/3 · I = .5 w_zi zint + .5 w_b1 zb1
· BE = .5 w_b1 zb1 + .5 w_e ze;  ze = pooled Mahalanobis over the NE edge bins, zint = |Z(d>=4) - mu|/sd;  every
constant from the ref TRAINING maps, w = op_spread(base null)/op_spread(stream null) as e539.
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
import steindeploy as SD  # noqa: E402
import steinedge as SE  # noqa: E402

R = os.path.join(HERE, "results")
CKPTS = [c for c in os.environ.get("JP_CKPTS", "").split(",") if c]
NETAGG = os.environ.get("JP_NETAGG", "")            # the net's e551 agg dir (zb1 + shipped mix + spec)
NPROBE = int(os.environ.get("JP_NPROBE", "6"))
NSHARD = int(os.environ.get("JP_NSHARD", "1"))
SHARD = int(os.environ.get("JP_SHARD", os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
AGG = int(os.environ.get("JP_AGG", "0"))
FEATDIR = os.environ.get("JP_FEATDIR", "")
SMOKE = int(os.environ.get("JP_SMOKE", "0"))
EDGES = tuple(int(e) for e in os.environ.get("JP_EDGES", ",".join(map(str, SE.EDGES))).split(","))
NTR = 160
CH = 32
MULT = 0.85
HELD_RUN = "e517_pkgfull_spe20_s0"
HELD_MIX = "e551_bandspe20agg_p6_s0"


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


def swaps(a, b):
    ra, rb = R9.rank_desc(a), R9.rank_desc(b)
    return {str(K): int(((ra < K) & (rb >= K)).sum()) for K in R9.KS}


def gauges(s):
    thr = float(np.quantile(s["null"], 0.999))
    return {"org_q999": float((s["org"] > thr).mean()), "test_q999": float((s["test"] > thr).mean()),
            "null_opspread": R9.op_spread(s["null"])}


def features(out):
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
    stream = SE.SteinEdgeStream(CKPTS, mask, dev, nprobe=NPROBE, edges=EDGES)
    khold = np.asarray(kmm[:ncos, BS.R_LO:BS.R_HI], dtype=np.float32)
    null = khold.reshape(-1, khold.shape[-1])
    del khold
    null = null + (np.random.default_rng(424242).standard_normal(null.shape) * A.SIGMA).astype(np.float32)
    if SHARD == 0:
        eidx, d = SE.edge_index(mask, EDGES)
        cnt = np.bincount(eidx[mask.reshape(-1)], minlength=len(EDGES))
        v16 = null[:16]
        old = SD.SteinStream(CKPTS, mask, dev, nprobe=NPROBE)
        z_old = old.z_members(v16).mean(0)
        f1 = stream.z_edges(v16).mean(0)
        f2 = stream.z_edges(v16).mean(0)
        sd_ref = float(np.std(f1[:, 0])) + 1e-30
        ka = {"ka_col0_vs_steindeploy": float(np.max(np.abs(f1[:, 0] - z_old))),
              "ka_repeat": float(np.max(np.abs(f1 - f2))),
              "ka_binsum": float(np.max(np.abs(f1[:, 1:].sum(1) - f1[:, 0])) / sd_ref),
              "bin_pixels": cnt.tolist(), "max_edge_distance": int(d.max()), "edges": list(EDGES),
              "ka_bins_cover_mask": int(cnt.sum()) == int(mask.sum())}
        tt = time.time()
        stream.z_edges(null[:64])
        ka["sec_per_map"] = round((time.time() - tt) / 64, 5)
        json.dump(ka, open(os.path.join(featdir, "ka.json"), "w"), indent=1)
        print(f"[ka] {json.dumps(ka)}", flush=True)
        assert ka["ka_col0_vs_steindeploy"] == 0.0 and ka["ka_repeat"] == 0.0, ka
        assert ka["ka_binsum"] < 1e-9 and ka["ka_bins_cover_mask"], ka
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
        np.save(os.path.join(featdir, f"f_{tag}.npy"), stream.z_edges(X).mean(0))
        if j % (20 * NSHARD) == SHARD:
            print(f"    task {j}/{len(tasks)} {tag} {time.time()-t0:.0f}s", flush=True)
    json.dump({"shard": SHARD, "seconds": round(time.time() - t0, 1)},
              open(os.path.join(featdir, f"done_{SHARD:02d}.json"), "w"))
    print(f"[+] shard {SHARD}/{NSHARD} done {time.time()-t0:.0f}s", flush=True)


def aggregate(out):
    t0 = time.time()
    featdir = FEATDIR or os.path.join(out, "feats")
    done = sorted(f for f in os.listdir(featdir) if f.startswith("done_"))
    assert len(done) == NSHARD, f"need {NSHARD} shard markers, found {done}"
    ka = json.load(open(os.path.join(featdir, "ka.json")))
    ncos = np.load(A.TRAIN, mmap_mode="r").shape[0]

    def gather(prefix):
        fs = sorted(f for f in os.listdir(featdir) if f.startswith(f"f_{prefix}"))
        return np.concatenate([np.load(os.path.join(featdir, f)) for f in fs], axis=0)
    F = {"ref": np.concatenate([np.load(os.path.join(featdir, f"f_ref{c:03d}.npy")) for c in range(ncos)], axis=0),
         "null": gather("null_"), "org": gather("org_"), "test": gather("test_")}
    assert F["ref"].shape[0] == ncos * NTR and F["org"].shape[0] == 4000 and F["test"].shape[0] == 10000
    assert all(np.isfinite(v).all() for v in F.values())
    for k, v in F.items():
        np.save(os.path.join(out, f"fedge_{k}.npy"), v)
    na = os.path.join(R, NETAGG)
    fb = {k: np.load(os.path.join(na, f"fband_{k}.npy")) for k in ("null", "test")}
    res = {"ka": ka, "netagg": NETAGG,
           "ka_col0_vs_e551_null": float(np.max(np.abs(F["null"][:, 0] - fb["null"][:, 0]))),
           "ka_col0_vs_e551_test": float(np.max(np.abs(F["test"][:, 0] - fb["test"][:, 0])))}
    pix = np.asarray(ka["bin_pixels"], dtype=np.float64)
    P = pix.sum()
    # per-pixel null variance of z_i by bin: var(Z_e) * P^2 / n_e  (Z_e = sum_{i in e} z_i / P)
    pv = F["null"][:, 1:].var(0) * P ** 2 / pix
    res["perpix_var"] = pv.tolist()
    res["perpix_var_ratio_edge_vs_interior"] = float(pv[0] / pv[-1])
    res["null_corr"] = np.corrcoef(F["null"][:, 1:], rowvar=False).round(3).tolist()
    bn = np.load(A.BASE_NULL).astype(np.float64)
    mu, sd = float(F["ref"][:, 0].mean()), float(F["ref"][:, 0].std())
    zg = {k: np.abs(v[:, 0] - mu) / sd for k, v in F.items()}
    em, eL = maha_fit(F["ref"][:, 1:])
    ze = {k: np.sqrt((((v[:, 1:] - em) @ eL) ** 2).sum(1)) for k, v in F.items()}
    edges = ka.get("edges", list(SE.EDGES))
    icol = 1 + int(np.searchsorted(np.asarray(edges), 4))           # first bin whose lower edge is d >= 4
    assert F["ref"].shape[1] == 1 + len(edges), (F["ref"].shape, edges)
    zi_ref = F["ref"][:, icol:].sum(1)
    mi, si = float(zi_ref.mean()), float(zi_ref.std())
    zi = {k: np.abs(v[:, icol:].sum(1) - mi) / si for k, v in F.items()}
    zb1 = {t: np.load(os.path.join(na, f"dep_zb1_{t}.npy")).astype(np.float64) for t in ("null", "org", "test")}
    orig = {t: np.load(os.path.join(na, f"dep_mix_{t}.npy")).astype(np.float64) for t in ("null", "org", "test")}
    w = {n: float(R9.op_spread(bn) / R9.op_spread(s["null"])) for n, s in
         (("zg", zg), ("ze", ze), ("zi", zi), ("zb1", zb1))}
    res["w"] = w
    mixes = {"E": {t: .5 * w["zg"] * zg[t] + .5 * w["ze"] * ze[t] for t in orig},
             "B3": {t: (w["zg"] * zg[t] + w["zb1"] * zb1[t] + w["ze"] * ze[t]) / 3.0 for t in orig},
             "I": {t: .5 * w["zi"] * zi[t] + .5 * w["zb1"] * zb1[t] for t in orig},
             "BE": {t: .5 * w["zb1"] * zb1[t] + .5 * w["ze"] * ze[t] for t in orig}}
    held = R9.zvec(os.path.join(R, HELD_RUN, "pkgstein.zip"))
    mh = np.load(os.path.join(R, HELD_MIX, "dep_mix_test.npy")).astype(np.float64)
    base = held - MULT * mh
    assert swaps(base + MULT * mh, held)["3048"] == 0
    netbase = base + MULT * orig["test"]
    res["orig"] = gauges(orig)
    res["streams"] = {n: gauges(s) for n, s in (("zglob", zg), ("zedge", ze), ("zint", zi), ("zb1", zb1))}
    res["arms"] = {}
    tag = NETAGG.replace("e551_band", "").replace("agg_p6_s0", "")
    arms = {}
    for n, m in mixes.items():
        c = R9.op_spread(orig["null"]) / R9.op_spread(m["null"])          # dose-normalised to the shipped mix
        g = gauges({t: c * v for t, v in m.items()})
        a = base + MULT * c * m["test"]
        g.update({"c": c, "rho_test_vs_orig": R9.spear(m["test"], orig["test"]),
                  "swaps_vs_netbase": swaps(a, netbase), "swaps_vs_held": swaps(a, held)})
        res["arms"][n] = g
        arms[f"{tag}_edge{n}"] = a
        print(f"[+] {tag} {n:3s} org {g['org_q999']:.4f} test {g['test_q999']:.4f} (orig {res['orig']['org_q999']:.4f}/"
              f"{res['orig']['test_q999']:.4f}) rho {g['rho_test_vs_orig']:.3f} swaps {g['swaps_vs_netbase']}", flush=True)
    for n, s in res["streams"].items():
        print(f"[+] stream {n}: {s}", flush=True)
    print(f"[+] per-pixel var by bin {np.round(pv, 4).tolist()} ratio edge/interior "
          f"{res['perpix_var_ratio_edge_vs_interior']:.3f} · ka col0 vs e551 null {res['ka_col0_vs_e551_null']:.2e}",
          flush=True)
    for k, a in arms.items():
        assert np.isfinite(a).all(), k
        np.save(os.path.join(out, f"{k}.npy"), a)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out, "e575.json"), "w"), indent=1)
    try:
        rel = os.path.basename(out.rstrip("/"))
        r = subprocess.run([sys.executable, os.path.join(HERE, "package_any.py"), out, R] +
                           [f"{k}={rel}/{k}.npy" for k in arms], capture_output=True, text=True)
        sys.stdout.write(r.stdout[-2000:])
        print(f"[*] package_any rc={r.returncode}", flush=True)
    except Exception as e:                                               # packaging is non-fatal
        print(f"[!] package_any raised {e!r}", flush=True)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    if AGG:
        aggregate(out)
    else:
        features(out)


if __name__ == "__main__":
    main()
