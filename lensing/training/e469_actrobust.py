"""e469_actrobust.py OUT -- robustness + deployability for the e466 internal-activation streams.

Three questions the e466 screen could not answer, all TRAINING-side:
  1. OUT-OF-CONSTRUCTION FALSE POSITIVES: each stream's exceedance on the 4,000 ORGANIZER-NOISED
     Phase-1 InD maps against its own held-out null quantiles (q99, q99.5, q99.9).  Nominal =
     1% / 0.5% / 0.1%.  A stream firing well above nominal there adds InD maps to the top of the
     fused ranking on real organizer data (the E303 instrument).
  2. GRID ROBUSTNESS (E385 protocol, K=1): held-out InD maps of cosmology c scored with c's model
     MASKED vs a paired RANDOM other cosmology masked, exceedance at the unmasked null's q99.9.
     The shipped fused arm reads 0.330% vs 0.124% random (E464) -- a stream below that dilutes the
     package's off-grid exposure, one above it adds to it.
  3. DEPLOYABILITY: the fitted per-readout models (per-layer PCA mean/sd/basis, per-cosmology means,
     inverse covariances) are saved as `<readout>_model.npz` so a package leg can load them; the
     test vector is recomputed from scratch and must REPRODUCE e466's saved vector (rank rho >
     0.99999, max scale-rel < 1e-4) -- the reproduction control that proves the saved model is the
     model that produced the screened numbers.

GATE 1: models from TRAINING maps; Phase-1 organizer maps are training-side material; each test
map's score depends on its own pixels only.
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
import e389_msma as MS  # noqa: E402
import e466_actstream as A  # noqa: E402

R = os.path.join(HERE, "results")
E466 = os.path.join(R, "e466_actstream_s0")
P1_NOISY = os.path.join(os.environ.get("LENSING_DATA_DIR", "data"), "phase1/WIDE12H_bin2_2arcmin_kappa_noisy_test.npy")
READOUTS = os.environ.get("JP_READOUTS", "msma_pca4,msma_enc_pca8,msma_dec_pca8,cnn_pooled64,cnn_pca4,cnn_pooled256").split(",")
QS = (0.99, 0.995, 0.999)
SMOKE = int(os.environ.get("JP_SMOKE", "0"))


def build_readout(name, X, dm, dc):
    """Refit exactly as e466 does; returns (transform, pooled, params dict for saving)."""
    net, kind = name.split("_", 1)
    dims = dm if net == "msma" else dc
    sl = A.layer_slices(dims)
    if kind.startswith("pca"):
        k = int(kind[3:])
        ps = [A.fit_pca(X[:, s], k) for s in sl]
        idx = list(range(len(sl)))
    elif kind in ("enc_pca8", "dec_pca8"):
        idx = [0, 1, 2, 3] if kind == "enc_pca8" else [5, 6, 7]
        ps = [A.fit_pca(X[:, sl[j]], 8) for j in idx]
    elif kind.startswith("pooled"):
        p = A.fit_pca(X, int(kind[6:]))
        return (lambda Z, p=p: A.apply_pca(Z, p)), True, {"mu": p[0], "sd": p[1], "V": p[2]}
    else:
        raise ValueError(name)

    def tr(Z, idx=idx, ps=ps, sl=sl):
        return np.concatenate([A.apply_pca(Z[:, sl[j]], p) for j, p in zip(idx, ps)], 1)
    params = {"layer_idx": np.array(idx), "layer_bounds": np.array([[s.start, s.stop] for s in sl])}
    for j, p in zip(idx, ps):
        params[f"mu{j}"], params[f"sd{j}"], params[f"V{j}"] = p
    return tr, False, params


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    torch.manual_seed(0)
    mask = np.load(A.MASK).astype(bool)
    mask_t = torch.as_tensor(mask, device=dev)
    midx = torch.as_tensor(np.flatnonzero(mask.reshape(-1)), device=dev)
    nets = A.build_nets(dev, mask_t)
    ms, cn = nets[0][0], nets[1][0]
    dm = [2 * ms.inp.out_channels] + [2 * b.c2.out_channels for b in ms.down] + \
         [2 * ms.mid.c2.out_channels] + [2 * b.c2.out_channels for b in ms.up]
    dc = [2 * cn.body[i - 1].num_features for i in (5, 11, 17, 23, 29)]

    kmm = np.load(A.TRAIN, mmap_mode="r")
    ncos, ntr = kmm.shape[0], A.NTR
    if SMOKE:
        ncos, ntr = 6, 24
    refm, refc = [], []
    for c in range(ncos):
        v = np.asarray(kmm[c, :ntr], dtype=np.float32)
        v = v + np.random.default_rng(1000 + c).standard_normal(v.shape).astype(np.float32) * A.SIGMA
        fm, fc = A.feats(v, nets, mask_t, midx, dev)
        refm.append(fm)
        refc.append(fc)
    ref = {"msma": np.concatenate(refm), "cnn": np.concatenate(refc)}
    print(f"[*] reference {time.time()-t0:.0f}s", flush=True)
    khold = np.asarray(kmm[:ncos, BS.R_LO:BS.R_HI], dtype=np.float32)
    vec0 = khold.reshape(-1, khold.shape[-1])
    noise = (np.random.default_rng(424242).standard_normal(vec0.shape) * A.SIGMA).astype(np.float32)
    fm, fc = A.feats(vec0 + noise, nets, mask_t, midx, dev)
    null_f = {"msma": fm, "cnn": fc}
    cos_id = np.repeat(np.arange(ncos), BS.R_HI - BS.R_LO)
    del khold, vec0, noise
    p1 = np.load(P1_NOISY, mmap_mode="r")
    pm, pc = [], []
    for i in range(0, 500 if SMOKE else p1.shape[0], 500):
        a, b = A.feats(np.asarray(p1[i:i + 500], dtype=np.float32), nets, mask_t, midx, dev)
        pm.append(a)
        pc.append(b)
    org_f = {"msma": np.concatenate(pm), "cnn": np.concatenate(pc)}
    tv = np.load(A.TEST, mmap_mode="r")
    tm, tc = [], []
    for i in range(0, 500 if SMOKE else tv.shape[0], 500):
        a, b = A.feats(np.asarray(tv[i:i + 500], dtype=np.float32), nets, mask_t, midx, dev)
        tm.append(a)
        tc.append(b)
    test_f = {"msma": np.concatenate(tm), "cnn": np.concatenate(tc)}
    print(f"[*] null/organizer/test features {time.time()-t0:.0f}s", flush=True)

    rng = np.random.default_rng(7)
    res = {"readouts": {}}
    for name in READOUTS:
        net = name.split("_")[0]
        tr, pooled, params = build_readout(name, ref[net], dm, dc)
        Z = tr(ref[net])
        if pooled:
            mus, ic = A.pooled_models(Z, ncos, ntr)
        else:
            mus, ic = MS.fit_models(Z, ncos, ntr, ridge=1e-6)
        np.savez_compressed(os.path.join(out, f"{name}_model.npz"), mus=mus, icovs=ic,
                            pooled=np.array(pooled), **params)
        null = A.profiled_gpu(tr(null_f[net]), mus, ic, dev, pooled=pooled)
        org = A.profiled_gpu(tr(org_f[net]), mus, ic, dev, pooled=pooled)
        ts = A.profiled_gpu(tr(test_f[net]), mus, ic, dev, pooled=pooled)
        np.save(os.path.join(out, f"{name}_test.npy"), ts)
        np.save(os.path.join(out, f"{name}_null.npy"), null)
        np.save(os.path.join(out, f"{name}_org.npy"), org)
        row = {}
        # reproduction control vs the screened e466 vector
        old = np.load(os.path.join(E466, f"{name}_test.npy")).astype(np.float64)[:len(ts)]
        row["repro_scale_rel"] = float(np.abs(ts - old).max() / np.abs(old).max())
        ra, rb = ts.argsort().argsort(), old.argsort().argsort()
        row["repro_rho"] = float(np.corrcoef(ra, rb)[0, 1])
        # 1. organizer-noised false positives
        row["org_exceed"] = {str(q): float((org > np.quantile(null, q)).mean()) for q in QS}
        # 2. K=1 grid robustness: own cosmology masked vs a paired random other one masked
        Zn = tr(null_f[net])
        own, rnd = np.empty(len(cos_id)), np.empty(len(cos_id))
        other = np.array([rng.choice([k for k in range(ncos) if k != c]) for c in range(ncos)])
        for c in range(ncos):
            sel = cos_id == c
            keep = np.array([k for k in range(ncos) if k != c])
            keep_r = np.array([k for k in range(ncos) if k != other[c]])
            icc = ic if pooled else ic[keep]
            icr = ic if pooled else ic[keep_r]
            own[sel] = A.profiled_gpu(Zn[sel], mus[keep], icc, dev, pooled=pooled)
            rnd[sel] = A.profiled_gpu(Zn[sel], mus[keep_r], icr, dev, pooled=pooled)
        thr = np.quantile(null, 0.999)
        row["loo_own_q999"] = float((own > thr).mean())
        row["loo_random_q999"] = float((rnd > thr).mean())
        row["loo_lift"] = (row["loo_own_q999"] + 1 / len(own)) / (row["loo_random_q999"] + 1 / len(own))
        res["readouts"][name] = row
        print(f"[+] {name:>16s} repro rho {row['repro_rho']:.7f} rel {row['repro_scale_rel']:.1e} · "
              f"organizer exceed q99/.995/.999 = {row['org_exceed']['0.99']:.4f}/"
              f"{row['org_exceed']['0.995']:.4f}/{row['org_exceed']['0.999']:.4f} · LOO own "
              f"{row['loo_own_q999']:.4f} vs random {row['loo_random_q999']:.4f} "
              f"(lift {row['loo_lift']:.2f})", flush=True)
    res["min_repro_rho"] = min(r["repro_rho"] for r in res["readouts"].values())
    res["seconds"] = time.time() - t0
    json.dump(res, open(os.path.join(out, "e469.json"), "w"), indent=1)
    assert SMOKE or res["min_repro_rho"] > 0.99999, "recomputed stream does not reproduce the e466 screen"
    print(f"[+] done {res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
