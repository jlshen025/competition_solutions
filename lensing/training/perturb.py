"""Manufacture OoD validation maps by perturbing the training generative process.

The nuisance-tail families (T_AGN / f_0 / Delta_z extremes) measured at the random
floor, and that is the CORRECT answer, not a detector failure: those parameters are
fully sampled in training, so their tails are genuinely InD and the covariance
absorbs them. They are therefore useless as instruments.

Real OoD is "an alternative physical model" -- something OFF the training manifold.
We approximate that by perturbing the NOISELESS map (physics first), then adding the
survey noise exactly as the real pipeline would:

  smooth    small-scale power SUPPRESSION  (massive neutrinos / feedback past the prior)
  sharpen   small-scale power ENHANCEMENT
  nl        kappa -> kappa + a*(kappa^2 - <kappa^2>)   (changes non-Gaussianity)
  sys       an unmodelled additive large-scale systematic

Strength is tunable so the proxy's difficulty can be calibrated against a server
anchor rather than guessed.
"""
import argparse, json, os, time
import numpy as np
import torch

import features as F


def apply_perturbation(img, kind, strength, k, mask_t, gen):
    """img: (B, ny, nx) float64, noiseless, already masked."""
    if kind == "none":
        return img
    if kind in ("smooth", "sharpen"):
        sig_rad = strength / 60.0 / 180.0 * np.pi
        w = torch.exp(-0.5 * (k * sig_rad) ** 2)
        sm = torch.fft.irfft2(torch.fft.rfft2(img) * w[None], s=img.shape[-2:])
        return sm if kind == "smooth" else (2 * img - sm)
    if kind == "nl":
        n = mask_t.sum()
        m2 = (img**2 * mask_t[None]).sum((1, 2), keepdim=True) / n
        return img + strength * (img**2 - m2) / m2.clamp_min(1e-30).sqrt()
    if kind == "phase":
        # Phase randomisation: keep each map's Fourier AMPLITUDES (hence its power
        # spectrum) and randomise the phases. Destroys the coherent cross-scale
        # structure that non-linear gravity builds, at fixed C_l. This is the
        # decisive diagnostic for "does the statistic see morphology, or only 2pt?" --
        # any 2pt-only detector is blind to it BY CONSTRUCTION.
        xk = torch.fft.rfft2(img)
        ph = torch.rand(xk.shape, generator=gen, device=img.device,
                        dtype=torch.float64) * 2 * np.pi
        mixed = xk.abs() * torch.exp(1j * ph.to(torch.float64))
        # keep the DC term real so the map mean is preserved
        mixed[..., 0, 0] = xk[..., 0, 0]
        out = torch.fft.irfft2(mixed, s=img.shape[-2:])
        return (1 - strength) * img + strength * out
    if kind == "sys":
        # a smooth random large-scale additive field, amplitude = strength * map std
        ny, nx = img.shape[-2:]
        z = torch.randn(img.shape, generator=gen, device=img.device, dtype=torch.float64)
        sig_rad = 30.0 / 60.0 / 180.0 * np.pi
        w = torch.exp(-0.5 * (k * sig_rad) ** 2)
        f = torch.fft.irfft2(torch.fft.rfft2(z) * w[None], s=(ny, nx))
        n = mask_t.sum()
        fs = ((f**2 * mask_t[None]).sum((1, 2), keepdim=True) / n).clamp_min(1e-30).sqrt()
        ims = ((img**2 * mask_t[None]).sum((1, 2), keepdim=True) / n).clamp_min(1e-30).sqrt()
        return img + strength * ims * f / fs
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("LENSING_DATA_DIR", "data"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", required=True,
                    choices=["none", "smooth", "sharpen", "nl", "sys", "phase"])
    ap.add_argument("--strength", type=float, required=True)
    ap.add_argument("--n-real", type=int, default=24,
                    help="realisations per cosmology to perturb")
    ap.add_argument("--real-offset", type=int, default=0)
    ap.add_argument("--noise-seed", type=int, default=777)
    ap.add_argument("--batch", type=int, default=24)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mask = np.load(os.path.join(args.data_dir, "WIDE12H_bin2_2arcmin_mask.npy"))
    ex = F.Extractor(mask, dev)
    mask_t = ex.mask_t
    midx = torch.as_tensor(np.flatnonzero(mask.ravel()), device=dev)
    ny, nx = mask.shape

    arr = np.load(os.path.join(args.data_dir,
                               "WIDE12H_bin2_2arcmin_kappa_newrealization.npy"),
                  mmap_mode="r")
    nc, ns, _ = arr.shape
    lo, hi = args.real_offset, min(args.real_offset + args.n_real, ns)
    nr = hi - lo
    out = np.zeros((nc, nr, len(F.feature_names())), dtype=np.float64)
    t0 = time.time()
    for i in range(nc):
        block = np.asarray(arr[i, lo:hi], dtype=np.float32)
        for s in range(0, nr, args.batch):
            sl = slice(s, min(s + args.batch, nr))
            v = torch.as_tensor(block[sl], device=dev).to(torch.float64)
            img = torch.zeros(v.shape[0], ny * nx, device=dev, dtype=torch.float64)
            img[:, midx] = v
            img = img.view(-1, ny, nx) * mask_t[None]
            g = torch.Generator(device=dev)
            g.manual_seed(args.noise_seed * 7919 + i * 131 + s)
            img = apply_perturbation(img, args.kind, args.strength, ex.k, mask_t, g)
            img = img * mask_t[None]
            noise = torch.randn(img.shape, generator=g, device=dev,
                                dtype=torch.float64) * F.NOISE_SIGMA
            out[i, sl] = ex((img + noise) * mask_t[None]).cpu().numpy()
        if i % 25 == 0:
            print(f"    cosmo {i}/{nc} {time.time()-t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.save(args.out, out)
    with open(os.path.splitext(args.out)[0] + "_meta.json", "w") as f:
        json.dump({"names": F.feature_names(), "shape": list(out.shape),
                   "kind": args.kind, "strength": args.strength,
                   "real_range": [lo, hi], "noise_seed": args.noise_seed}, f, indent=2)
    print(f"[+] wrote {args.out} {out.shape} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
