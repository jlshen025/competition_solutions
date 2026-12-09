"""e443_msmakdraw16.py OUT_DIR -- e440_msmakdraw.py with a configurable variant list (JP_KVARS,
e.g. "1,2,4,8"; JP_K is always added) so one K=16 run yields the whole K-curve on one member.
Everything else is e440 verbatim.  (e440 docstring follows.)

e440_msmakdraw.py OUT_DIR -- average msma's upper-level NOISE DRAWS, with a device-free RNG.

WHY (E439).  Run on CPU, the msma leg alone correlated only rho 0.81 with its GPU twin, and the
cause is not precision: the two upper diffusion levels (1.7 and 3.0 x sigma) add EXTRA noise drawn
from `torch.Generator(device=dev)`, whose CPU and CUDA streams differ.  So each map's msma score is
ONE Monte-Carlo draw, and two draws agree only to rho ~0.81 -- the stream carries a large amount of
self-inflicted noise that no seed-averaging removes (the 4 shipped members share the SAME draws).
Averaging the upper-level features over K independent draws is the textbook repair (test-retest
reliability K*r / (1 + (K-1)*r): 0.81 -> 0.94 at K=4), and generating the draws on the CPU makes
the package device-independent at the same time.

WHAT.  For one existing member (JP_MEMBER, e.g. e395_msmacap_s0 -- no retraining), recompute every
feature array with K = JP_K draws per upper level, seed = map_seed(own bytes) + 7919*level +
104729*draw from a CPU torch.Generator (then moved to the device), and store the per-draw features.
Variants K in {1, 2, JP_K} are then free: each averages the first K draws, and REFERENCE, NULL,
labelled arms and TEST are all built from the SAME K, so the per-cosmology Gaussians see the same
reduced variance as the maps they score.  Each variant is written to OUT/k<K>/ in the layout
e398_multifuse reads (test_score.npy, null.npy, ref_feat.npy, result.json).

CONTROLS (fixed before any number exists):
  * REIMPLEMENTATION: with the DEVICE generator and K=1, `features_k` must equal
    e389_msma.features on 96 held-out maps to rel 1e-4 (CUDA scatter_add_ atomics are not
    bit-reproducible run to run; a wrong reimplementation differs at O(1)).
  * NO-OP: k1's none_0 arm must sit at the nominal grid mean (~0.0127); phaseband_1 must saturate.
  * DEVICE-FREE: the CPU-RNG noise for one map must be identical whether generated for a CUDA or
    a CPU target (it is generated on the CPU in both cases -- asserted by regenerating it).
Gate 1: every draw is seeded from the map's own bytes; every fit uses TRAINING maps only.
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e389_msma as M                                                # noqa: E402

BS = M.BS
R = os.path.join(HERE, "results")


DRAW_OFFSET = int(os.environ.get("JP_DRAW_OFFSET", "0"))   # member-distinct draws; 0 == e440


def level_noise(v_row, li, d, shape, dev, cpu_rng=True):
    if cpu_rng:
        g = torch.Generator()
        g.manual_seed(M.map_seed(v_row) + 7919 * li + 104729 * (d + DRAW_OFFSET))
        return torch.randn(shape, generator=g).to(dev)
    g = torch.Generator(device=dev)
    g.manual_seed(M.map_seed(v_row) + 7919 * li)             # e389's exact stream (d must be 0)
    return torch.randn(shape, device=dev, generator=g)


@torch.no_grad()
def level_cols(model, x, sig, mask_t, aidx, dev):
    """e389_msma.features' per-level block, verbatim."""
    ls = torch.full((x.shape[0],), float(np.log(sig)), device=dev)
    e_hat = model(x / sig, ls) * mask_t[None, None].to(torch.float32)
    mt = mask_t[None, None].to(torch.float32)
    xhat0 = (x - sig * e_hat) * mt
    u = e_hat[:, 0][:, mask_t]
    xh = xhat0[:, 0][:, mask_t]
    m2 = (u ** 2).mean(1)
    um = u.mean(1, keepdim=True)
    us = u.std(1, keepdim=True).clamp(min=1e-12)
    z = (u - um) / us
    xm = xh.mean(1, keepdim=True)
    xs = xh.std(1, keepdim=True).clamp(min=1e-12)
    zx = (xh - xm) / xs
    return torch.cat([torch.log(m2 + 1e-30)[:, None], (xh ** 2).mean(1).log()[:, None],
                      (z ** 3).mean(1)[:, None], (z ** 4).mean(1)[:, None],
                      M.band_power(e_hat, aidx, M.NANN_F), M.band_power(xhat0, aidx, M.NANN_F),
                      (z * zx).mean(1)[:, None], M.proj_profile(z, zx)], 1)


@torch.no_grad()
def features_k(model, vec_noisy, mask_t, midx, aidx, dev, K, cpu_rng=True, batch=48):
    """(N,P) -> (K, N, D): per-draw features; level 1.0 has no draw and is repeated."""
    ny, nx = mask_t.shape
    D = len(M.LEVELS) * M.FPL
    out = np.empty((K, vec_noisy.shape[0], D), dtype=np.float32)
    mt = mask_t[None, None].to(torch.float32)
    for i in range(0, vec_noisy.shape[0], batch):
        v = vec_noisy[i:i + batch]
        x0 = M.to_img(v, midx, (ny, nx), dev) * mt
        per_draw = [[] for _ in range(K)]
        for li, mult in enumerate(M.LEVELS):
            sig = M.SIGMA * mult
            if mult > 1.0:
                extra = np.sqrt(max(sig ** 2 - M.SIGMA ** 2, 0.0))
                for d in range(K):
                    eps = torch.empty_like(x0)
                    for b in range(v.shape[0]):
                        eps[b] = level_noise(v[b], li, d, x0.shape[1:], dev, cpu_rng)
                    per_draw[d].append(level_cols(model, (x0 + extra * eps) * mt, sig, mask_t,
                                                  aidx, dev))
            else:
                c = level_cols(model, x0, sig, mask_t, aidx, dev)
                for d in range(K):
                    per_draw[d].append(c)
        for d in range(K):
            out[d, i:i + batch] = torch.cat(per_draw[d], 1).float().cpu().numpy()
    return out


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    member = os.environ["JP_MEMBER"]
    K = int(os.environ.get("JP_K", "4"))
    smoke = int(os.environ.get("JP_SMOKE", "0"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    sd = torch.load(os.path.join(R, member, "score.pt"), map_location=dev, weights_only=False)
    model = M.ScoreNet(width=int(sd["width"])).to(dev)
    model.load_state_dict(sd["model"])
    model.eval()
    mask = np.load(M.MASK).astype(bool)
    ny, nx = mask.shape
    midx = torch.as_tensor(np.flatnonzero(mask.reshape(-1)), device=dev)
    mask_t = torch.as_tensor(mask, device=dev)
    aidx = M.ann_bins(ny, nx, M.NANN_F, dev)
    kmm = np.load(M.TRAIN, mmap_mode="r")
    ncos, _, npix = kmm.shape
    ntr = M.R_TR_HI
    if smoke:
        ncos, ntr = 6, 40
    res = {"member": member, "K": K, "cpu_rng": True, "smoke": smoke, "draw_offset": DRAW_OFFSET}

    def noise_for(v, seed):
        g = np.random.default_rng(seed)
        return (g.standard_normal(v.shape) * M.SIGMA).astype(np.float32)

    # ---- held-out null maps (also the control input) --------------------------------------
    khold = np.asarray(kmm[:ncos, M.BS.R_LO:M.BS.R_HI], dtype=np.float32)
    vec0 = khold.reshape(-1, npix)
    noise0 = noise_for(vec0, 424242)
    # CONTROL 1: device-generator K=1 path == e389_msma.features, bit for bit
    a = M.features(model, vec0[:96] + noise0[:96], mask_t, midx, aidx, dev)
    b = features_k(model, vec0[:96] + noise0[:96], mask_t, midx, aidx, dev, 1, cpu_rng=False)[0]
    res["ctl_reimpl_maxabs"] = float(np.abs(a - b).max())
    res["ctl_reimpl_rel"] = res["ctl_reimpl_maxabs"] / max(float(np.abs(a).max()), 1e-30)
    # scatter_add_ uses CUDA atomics, so two calls of the SAME code need not be bit-identical
    # (E432's dev-GPU control: msma leg median |d| 0.002); a reimplementation error would be O(1).
    assert res["ctl_reimpl_rel"] < 1e-4, f"features_k != e389 features: rel {res['ctl_reimpl_rel']}"
    # CONTROL 3: CPU-RNG noise is target-independent
    e1 = level_noise(vec0[0], 1, 2, (1, ny, nx), "cpu", True)
    e2 = level_noise(vec0[0], 1, 2, (1, ny, nx), dev, True).cpu()
    res["ctl_cpu_rng_device_free"] = bool(torch.equal(e1, e2))
    assert res["ctl_cpu_rng_device_free"]
    print(f"[+] controls: reimpl rel {res['ctl_reimpl_rel']:.2e}  device-free RNG ok  "
          f"{time.time()-t0:.0f}s", flush=True)

    # ---- per-draw features: reference, null, labelled arms, test --------------------------
    ref = np.empty((K, ncos * ntr, len(M.LEVELS) * M.FPL), dtype=np.float32)
    for c in range(ncos):
        v = np.asarray(kmm[c, :ntr], dtype=np.float32)
        ref[:, c * ntr:(c + 1) * ntr] = features_k(model, v + noise_for(v, 1000 + c), mask_t,
                                                     midx, aidx, dev, K)
        if c % 20 == 0:
            print(f"    ref cosmology {c}/{ncos}  {time.time()-t0:.0f}s", flush=True)
    nullf = features_k(model, vec0 + noise0, mask_t, midx, aidx, dev, K)
    armf = {}
    for kind, amps in BS.ARMS:
        if kind == "heavytail":
            continue
        for amp in amps:
            maps, _ = BS.build_arm(vec0, mask_t, kind, amp, noise0, seed=7 + int(amp * 1000), dev=dev)
            armf[f"{kind}_{amp:g}"] = features_k(model, maps, mask_t, midx, aidx, dev, K)
            del maps
    print(f"[*] null + {len(armf)} arms featured  {time.time()-t0:.0f}s", flush=True)
    testf = None
    if not smoke:
        tv = np.load(M.TEST, mmap_mode="r")
        testf = np.empty((K, tv.shape[0], ref.shape[2]), dtype=np.float32)
        for i in range(0, tv.shape[0], 480):
            testf[:, i:i + 480] = features_k(model, np.asarray(tv[i:i + 480], dtype=np.float32),
                                             mask_t, midx, aidx, dev, K)
        print(f"[*] test featured  {time.time()-t0:.0f}s", flush=True)
    np.save(os.path.join(out_dir, "ref_feat_draws.npy"), ref)
    np.save(os.path.join(out_dir, "null_feat_draws.npy"), nullf)
    if testf is not None:
        np.save(os.path.join(out_dir, "test_feat_draws.npy"), testf)

    # ---- variants K' in {1, 2, K}: average the first K' draws everywhere -----------------
    res["variants"] = {}
    kvars = {int(s) for s in os.environ.get("JP_KVARS", "1,2").split(",") if s} | {K}
    assert all(1 <= kk <= K for kk in kvars), kvars
    res["kvars"] = sorted(kvars)
    for kk in sorted(kvars):
        vd = os.path.join(out_dir, f"k{kk}")
        os.makedirs(vd, exist_ok=True)
        rf = ref[:kk].mean(0)
        mus, icovs = M.fit_models(rf, ncos, ntr, ridge=(1e-2 if smoke else M.RIDGE))
        null = M.profiled_chi2(nullf[:kk].mean(0), mus, icovs)
        vres = {"K": kk, "null_median": float(np.median(null)), "arms": {}}
        for tag, f in armf.items():
            s = M.profiled_chi2(f[:kk].mean(0), mus, icovs)
            vres["arms"][tag] = BS.tpr_curve(s, null)
        if testf is not None:
            ts = M.profiled_chi2(testf[:kk].mean(0), mus, icovs)
            np.save(os.path.join(vd, "test_score.npy"), ts)
            vres["test_above_null_q999"] = float((ts > np.quantile(null, 0.999)).mean())
        vres["control_none"] = vres["arms"]["none_0"]["grid_mean"]
        vres["control_phaseband"] = vres["arms"]["phaseband_1"]["grid_mean"]
        np.save(os.path.join(vd, "null.npy"), null)
        np.save(os.path.join(vd, "ref_feat.npy"), rf)
        json.dump(vres, open(os.path.join(vd, "result.json"), "w"), indent=2)
        res["variants"][f"k{kk}"] = {k: vres[k] for k in vres if k != "arms"}
        res["variants"][f"k{kk}"]["grid_means"] = {t: r["grid_mean"] for t, r in vres["arms"].items()}
        print(f"[+] K={kk}: none {vres['control_none']:.4f}  phaseband {vres['control_phaseband']:.4f}"
              f"  test>q99.9 {vres.get('test_above_null_q999', float('nan')):.4f}", flush=True)
    # test-retest of the single-draw stream: draw 0 vs draw 1 on the null maps (same reference)
    if K >= 2:
        mus, icovs = M.fit_models(ref[:1].mean(0), ncos, ntr, ridge=(1e-2 if smoke else M.RIDGE))
        s0 = M.profiled_chi2(nullf[0], mus, icovs)
        s1 = M.profiled_chi2(nullf[1], mus, icovs)
        r0, r1 = np.argsort(np.argsort(s0)), np.argsort(np.argsort(s1))
        res["retest_spearman_null_d0_d1"] = float(np.corrcoef(r0, r1)[0, 1])
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out_dir, "e440.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "variants"}), flush=True)


if __name__ == "__main__":
    main()
