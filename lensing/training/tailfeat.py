"""tailfeat.py -- E245: the DEEP PIXEL TAIL, which the entire 344-feature bank is blind to.

THE HOLE, verified in the source.  `features2.PDF_EDGES = linspace(-3.5, 5.5, 13)` and `_counts`
bins with `(nu >= e[b]) & (nu < e[b+1])`, so every pixel below -3.5 sigma falls in NO bin.  The
smallest smoothing scale is 1 arcmin, i.e. essentially the raw field, and at that scale sigref is
~0.0279 -- so -3.5 sigref = -0.098 while an ordinary in-distribution map's MINIMUM is -0.11 to
-0.16.  The bank therefore discards the entire deep negative tail of every map, in-distribution and
out alike, and has done so for the whole project.

WHAT LIVES THERE (E244, measured).  Over 2424 held-out training maps + the verified kit noise, the
count of pixels below -6 sigma_noise is EXACTLY ZERO, every map, and the per-map minimum spans a
tight [-0.161, -0.104].  On the 10,000 test maps, 11.5% fall below that reference minimum, the
worst reaching -1.41 -- impossible for weak-lensing convergence -- and the extreme pixels are
SPATIALLY COMPACT (map 8014: 37 pixels below -0.25 inside a 23x20-pixel blob, 94 pixels below
-6 sigma against an in-distribution count of 0).  The population is uncorrelated with per-map std
(-0.16) and with high-ell power (-0.24): it is a few localized extreme pixels, not a global change.

WHY A COUNT AND NOT THE MINIMUM.  The minimum uses one pixel, saturates, and E244 measured that
93.8% of the maps it flags are already caught by the incumbent -- only ~72 exclusive.  A graded
count over a ladder of thresholds is informative for maps with a MILD excess as well, which is the
population an extreme-value statistic cannot see.

GATE 1.  Every threshold is a fixed multiple of a TRAINING-derived scalar sigma; no per-map
normalisation (which this project has measured four times to cost score), no test-set quantity.
A map's feature vector is a function of that map's pixels alone.

Writes tail_train.npy (101, 256, D) and tail_test.npy (10000, D) for the jointprof pricing harness.
"""
import json
import os
import sys
import time

import numpy as np
import torch

DATA = os.environ.get("LENSING_DATA_DIR", "data")
NOISE_SIGMA = 0.4 / np.sqrt(2 * 30 * 2.0**2)          # kit model, verified to 0.1-0.3%
NEG_K = [3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0]
POS_K = [4.0, 4.5, 5.0, 6.0, 8.0]


def names():
    return ([f"neg{k:g}" for k in NEG_K] + [f"pos{k:g}" for k in POS_K] + ["min", "max"])


def feats(x, sig):
    """x: (B, npix) torch float32 on device; sig: training-derived scalar -> (B, D) numpy."""
    nu = x / sig
    cols = [torch.log1p((nu < -k).sum(1).double()) for k in NEG_K]
    cols += [torch.log1p((nu > k).sum(1).double()) for k in POS_K]
    cols += [nu.min(1).values.double(), nu.max(1).values.double()]
    return torch.stack(cols, 1).cpu().numpy()


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_kappa_newrealization.npy", mmap_mode="r")
    nc, ns, npix = tr.shape
    print(f"[*] device={dev} train={tr.shape}", flush=True)

    # ---- pass 0: the fixed scale, from the FIT split only (realizations 0..231) --------------
    g0 = torch.Generator(device=dev)
    g0.manual_seed(11)
    acc, cnt = 0.0, 0
    for c in range(0, nc, 5):
        v = torch.as_tensor(np.asarray(tr[c, :16], dtype=np.float32), device=dev)
        v = v + torch.randn(v.shape, generator=g0, device=dev) * NOISE_SIGMA
        acc += float((v.double() ** 2).sum())
        cnt += v.numel()
    SIG = float(np.sqrt(acc / cnt))
    print(f"[*] training-derived scale sigma = {SIG:.6f} "
          f"(kit noise {NOISE_SIGMA:.6f}; expect ~0.0279)", flush=True)

    # ---- training features, one deterministic noise draw per (cosmology, realization) --------
    D = len(names())
    TR = np.zeros((nc, ns, D))
    t0 = time.time()
    for c in range(nc):
        block = np.asarray(tr[c], dtype=np.float32)
        for s in range(0, ns, 64):
            v = torch.as_tensor(block[s:s + 64], device=dev)
            gn = torch.Generator(device=dev)
            gn.manual_seed(31337 + c * 131 + s)
            v = v + torch.randn(v.shape, generator=gn, device=dev) * NOISE_SIGMA
            TR[c, s:s + v.shape[0]] = feats(v, SIG)
        if c % 20 == 0:
            print(f"    cosmo {c}/{nc}  {time.time()-t0:.0f}s", flush=True)
    np.save(os.path.join(out_dir, "tail_train.npy"), TR)

    # ---- test features -----------------------------------------------------------------------
    te = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy", mmap_mode="r")
    nte = te.shape[0]
    TE = np.zeros((nte, D))
    for s in range(0, nte, 250):
        v = torch.as_tensor(np.asarray(te[s:s + 250], dtype=np.float32), device=dev)
        TE[s:s + v.shape[0]] = feats(v, SIG)
    np.save(os.path.join(out_dir, "tail_test.npy"), TE)
    print(f"[+] features written: train {TR.shape}, test {TE.shape}", flush=True)

    # ---- readout: exceedance of the HELD-OUT training reference, per feature ------------------
    HO = TR[:, 232:].reshape(-1, D)
    print(f"\n[*] per-feature two-sided exceedance vs the {len(HO)}-map held-out training "
          f"reference (InD-only would give 1.00 / 0.10 %)", flush=True)
    rep = {}
    for j, nm in enumerate(names()):
        lo99, hi99 = np.percentile(HO[:, j], [1, 99])
        lo999, hi999 = np.percentile(HO[:, j], [0.1, 99.9])
        e99 = float(((TE[:, j] < lo99) | (TE[:, j] > hi99)).mean() * 100)
        e999 = float(((TE[:, j] < lo999) | (TE[:, j] > hi999)).mean() * 100)
        rep[nm] = {"p99": e99, "p99.9": e999,
                   "ho_max": float(HO[:, j].max()), "te_max": float(TE[:, j].max()),
                   "ho_frac_nonzero": float((HO[:, j] > 0).mean()),
                   "te_frac_nonzero": float((TE[:, j] > 0).mean())}
        print(f"    {nm:8s} p99 {e99:7.3f}%  p99.9 {e999:7.3f}%   "
              f"ho[max {HO[:, j].max():+8.3f}, nonzero {(HO[:, j] > 0).mean()*100:6.2f}%]  "
              f"te[max {TE[:, j].max():+8.3f}, nonzero {(TE[:, j] > 0).mean()*100:6.2f}%]",
              flush=True)
    # the headline: a threshold at which the in-distribution reference is EMPTY
    for j, nm in enumerate(names()):
        if not nm.startswith("neg"):
            continue
        if HO[:, j].max() == 0.0:
            print(f"[*] `{nm}`: the held-out reference is IDENTICALLY ZERO over {len(HO)} maps; "
                  f"{float((TE[:, j] > 0).mean())*100:.2f}% of test maps are non-zero", flush=True)
    json.dump({"sigma": SIG, "names": names(), "exceedance": rep},
              open(os.path.join(out_dir, "tailfeat.json"), "w"), indent=1)
    print("[+] done", flush=True)


if __name__ == "__main__":
    main()
