"""tailord.py -- E248: the deep tail as ORDER STATISTICS rather than threshold counts.

E245 read the deep tail with counts at fixed thresholds; a count saturates (every map with >=1
pixel below -8 sigma looks alike once the count is large) and it throws away WHERE the tail sits.
The k-th most extreme pixel value is the same information without either loss, is continuous, and
is a strictly monotone summary of the same tail -- so it is the natural refinement, not a new idea.

Features per map, in units of a fixed TRAINING-derived sigma:
  * the k-th most NEGATIVE pixel for k = 1, 3, 10, 30, 100, 300, 1000, 3000
  * the k-th most POSITIVE pixel at the same k (the control side: E244/E246 measured the positive
    tail at nominal exceedance, so these columns should contribute nothing and their weight is a
    live check that the fit is not just absorbing amplitude)
  * the EXCESS MASS below -4 and -5 sigma, sum((-nu - k)_+), which weights depth and extent together

GATE 1: one training-derived scalar, no per-map normalisation, no test-set quantity.
Writes ord_train.npy (101, 256, D) and ord_test.npy (10000, D).
"""
import json
import os
import sys
import time

import numpy as np
import torch

DATA = os.environ.get("LENSING_DATA_DIR", "data")
NOISE_SIGMA = 0.4 / np.sqrt(2 * 30 * 2.0**2)
KS = [1, 3, 10, 30, 100, 300, 1000, 3000]
EXC = [4.0, 5.0]


def names():
    return ([f"neg_k{k}" for k in KS] + [f"pos_k{k}" for k in KS] +
            [f"exc{k:g}" for k in EXC])


def feats(x, sig):
    nu = x / sig
    kmax = max(KS)
    lo = torch.topk(nu, kmax, dim=1, largest=False).values     # ascending
    hi = torch.topk(nu, kmax, dim=1, largest=True).values      # descending
    cols = [lo[:, k - 1].double() for k in KS]
    cols += [hi[:, k - 1].double() for k in KS]
    for k in EXC:
        cols.append(torch.log1p(torch.relu(-nu - k).sum(1).double()))
    return torch.stack(cols, 1).cpu().numpy()


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_kappa_newrealization.npy", mmap_mode="r")
    nc, ns, _ = tr.shape
    g0 = torch.Generator(device=dev)
    g0.manual_seed(11)
    acc, cnt = 0.0, 0
    for c in range(0, nc, 5):
        v = torch.as_tensor(np.asarray(tr[c, :16], dtype=np.float32), device=dev)
        v = v + torch.randn(v.shape, generator=g0, device=dev) * NOISE_SIGMA
        acc += float((v.double() ** 2).sum())
        cnt += v.numel()
    SIG = float(np.sqrt(acc / cnt))
    print(f"[*] device={dev}  training-derived sigma = {SIG:.6f}", flush=True)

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
    np.save(os.path.join(out_dir, "ord_train.npy"), TR)

    te = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy", mmap_mode="r")
    TE = np.zeros((te.shape[0], D))
    for s in range(0, te.shape[0], 250):
        v = torch.as_tensor(np.asarray(te[s:s + 250], dtype=np.float32), device=dev)
        TE[s:s + v.shape[0]] = feats(v, SIG)
    np.save(os.path.join(out_dir, "ord_test.npy"), TE)
    print(f"[+] features written: train {TR.shape}, test {TE.shape}", flush=True)

    HO = TR[:, 232:].reshape(-1, D)
    print(f"\n[*] two-sided exceedance vs the {len(HO)}-map held-out training reference "
          f"(InD-only = 1.00 / 0.10 %)", flush=True)
    rep = {}
    for j, nm in enumerate(names()):
        lo99, hi99 = np.percentile(HO[:, j], [1, 99])
        lo9, hi9 = np.percentile(HO[:, j], [0.1, 99.9])
        rep[nm] = {"p99": float(((TE[:, j] < lo99) | (TE[:, j] > hi99)).mean() * 100),
                   "p99.9": float(((TE[:, j] < lo9) | (TE[:, j] > hi9)).mean() * 100)}
        print(f"    {nm:10s} p99 {rep[nm]['p99']:7.3f}%  p99.9 {rep[nm]['p99.9']:7.3f}%   "
              f"ho[{HO[:, j].min():+8.3f},{HO[:, j].max():+8.3f}]  "
              f"te[{TE[:, j].min():+8.3f},{TE[:, j].max():+8.3f}]", flush=True)
    b = max(rep, key=lambda k: rep[k]["p99.9"])
    print(f"\n[*] STRONGEST: {b} {rep[b]['p99.9']:.3f}% at p99.9 (null 0.10%); the pos_* columns "
          f"are the control side and should sit near nominal", flush=True)
    json.dump({"sigma": SIG, "names": names(), "exceedance": rep},
              open(os.path.join(out_dir, "tailord.json"), "w"), indent=1)
    print("[+] done", flush=True)


if __name__ == "__main__":
    main()
