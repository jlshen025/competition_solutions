"""Wavelet scattering features for weak-lensing convergence maps.

Motivated by a measured result, not a prior: the phase-randomisation diagnostic
showed the power spectrum is BLIND to morphology (0.112 on phase@1.0, essentially
by construction) while the peak/moment statistics see it (0.999). Scattering
coefficients target exactly that missing content -- coupling ACROSS scales and
orientations, which is what non-linear gravitational growth imprints and what
white shape noise (incoherent across scale and angle) does not.

  S0        = mean |x|                                   (1)
  S1[j]     = <|x * psi_j|>       averaged over angle     (J)
  S2[j1,j2] = <||x*psi_j1| * psi_j2|>, j2 > j1            (J(J-1)/2)
  plus per-scale log-variance and skewness of |x * psi_j| (2J)

Mask handling: every spatial average is taken over an eroded interior mask for that
scale, so survey-edge pixels never enter. Computed per map, so per-sample
independence holds.
"""
import argparse, json, os, time
import numpy as np
import torch

# float32 compute: L40S FP64 is 1/64 rate, and the maps are float16 on disk so
# float32 is far beyond the data precision. Spatial means still accumulate in f64.
DT = torch.float32

import features as F
import testmaps as TESTMAPS

J_SCALES = 6
L_ANGLES = 4


def morlet_bank(k_grid, kx, ky, J=J_SCALES, L=L_ANGLES, sigma_xi=0.6):
    """Oriented band-pass filters in Fourier space: (J, L, ny, nx//2+1)."""
    k_ny = float(k_grid.max())
    bank = []
    for j in range(J):
        kj = k_ny / (2.0 ** (j + 1))
        for l in range(L):
            th = np.pi * l / L
            # distance to the oriented centre frequency
            dx = kx - kj * np.cos(th)
            dy = ky - kj * np.sin(th)
            d2 = dx**2 + dy**2
            g = torch.exp(-d2 / (2 * (sigma_xi * kj) ** 2))
            # subtract the DC leak so the filter has zero mean
            g = g - g[0, 0].clone()
            bank.append(g)
    return torch.stack(bank).reshape(J, L, *k_grid.shape)


class Scatter:
    def __init__(self, mask, device, J=J_SCALES, L=L_ANGLES):
        self.dev, self.J, self.L = device, J, L
        self.shape = mask.shape
        ny, nx = mask.shape
        self.mask_t = torch.as_tensor(mask, device=device, dtype=DT)
        ky = torch.fft.fftfreq(ny, d=F.PIX_RAD, device=device).reshape(-1, 1) * 2 * np.pi
        kx = torch.fft.rfftfreq(nx, d=F.PIX_RAD, device=device).reshape(1, -1) * 2 * np.pi
        self.k = torch.sqrt(ky**2 + kx**2)
        self.bank = morlet_bank(self.k, kx.expand(ny, -1), ky.expand(-1, nx // 2 + 1), J, L)
        # per-scale interior mask: erode by the wavelet's real-space width
        mk = torch.fft.rfft2(self.mask_t)
        self.interior, self.nint = [], []
        for j in range(J):
            sig_pix = 2.0 ** (j + 1)
            sig_rad = sig_pix * F.PIX_RAD
            w = torch.exp(-0.5 * (self.k * sig_rad) ** 2)
            smm = torch.fft.irfft2(mk * w, s=self.shape)
            inter = (smm > 0.95).to(DT)
            self.interior.append(inter)
            self.nint.append(inter.sum().clamp_min(1.0))

    def _avg(self, field, j):
        return (field * self.interior[j][None]).sum((1, 2)) / self.nint[j]

    def __call__(self, imgs):
        B = imgs.shape[0]
        xk = torch.fft.rfft2(imgs)
        feats = [torch.log10(self._avg(imgs.abs(), 0).clamp_min(1e-30))[:, None]]
        u1 = {}
        s1 = []
        for j in range(self.J):
            acc = torch.zeros(B, device=imgs.device, dtype=DT)
            var = torch.zeros_like(acc)
            skw = torch.zeros_like(acc)
            for l in range(self.L):
                u = torch.fft.irfft2(xk * self.bank[j, l][None], s=self.shape).abs()
                u1[(j, l)] = u
                m = self._avg(u, j)
                acc = acc + m
                d = u - m[:, None, None]
                v = self._avg(d**2, j)
                var = var + v
                skw = skw + self._avg(d**3, j) / v.clamp_min(1e-30) ** 1.5
            s1.append(acc / self.L)
            feats.append(torch.log10((acc / self.L).clamp_min(1e-30))[:, None])
            feats.append(torch.log10((var / self.L).clamp_min(1e-30))[:, None])
            feats.append((skw / self.L)[:, None])
        # Second order: modulus of the modulus, only j2 > j1 carries information.
        # We average the first-order modulus over l1 BEFORE the second transform.
        # That is the standard isotropic s21 used in weak lensing, and it cuts the
        # second-order cost from J(J-1)/2 * L^2 = 240 convolutions per map to 60 --
        # the difference between a ~1 h job and a ~4 min one.
        u1_iso = {}
        for j1 in range(self.J):
            acc = torch.zeros_like(imgs)
            for l1 in range(self.L):
                acc = acc + u1[(j1, l1)]
            u1_iso[j1] = torch.fft.rfft2((acc / self.L) * self.interior[j1][None])
        for j1 in range(self.J):
            for j2 in range(j1 + 1, self.J):
                acc = torch.zeros(B, device=imgs.device, dtype=imgs.dtype)
                for l2 in range(self.L):
                    u2 = torch.fft.irfft2(u1_iso[j1] * self.bank[j2, l2][None],
                                          s=self.shape).abs()
                    acc = acc + self._avg(u2, j2)
                m2 = acc / self.L
                # normalise by S1[j1]: the standard s21 ratio, which is far more
                # stable across cosmologies than the raw second-order coefficient
                feats.append(torch.log10((m2 / s1[j1].clamp_min(1e-30)).clamp_min(1e-30))[:, None])
        return torch.cat(feats, 1)


def names(J=J_SCALES):
    n = ["scS0"]
    for j in range(J):
        n += [f"scS1_{j}", f"scV_{j}", f"scK_{j}"]
    for j1 in range(J):
        for j2 in range(j1 + 1, J):
            n.append(f"scS2_{j1}_{j2}")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("LENSING_DATA_DIR", "data"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["train", "test", "pert"], required=True)
    ap.add_argument("--pert-kind", default="none")
    ap.add_argument("--pert-strength", type=float, default=0.0)
    ap.add_argument("--real-offset", type=int, default=0)
    ap.add_argument("--n-real", type=int, default=0)
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--shared-noise", action="store_true",
                    help="see sharednoise.shared_noise (E168)")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mask = np.load(os.path.join(args.data_dir, "WIDE12H_bin2_2arcmin_mask.npy"))
    sc = Scatter(mask, dev)
    mask_t = sc.mask_t
    midx = torch.as_tensor(np.flatnonzero(mask.ravel()), device=dev)
    ny, nx = mask.shape
    nm = len(names())

    def to_img(v_np):
        v = torch.as_tensor(np.ascontiguousarray(v_np), device=dev).to(DT)
        img = torch.zeros(v.shape[0], ny * nx, device=dev, dtype=DT)
        img[:, midx] = v
        return img.view(-1, ny, nx) * mask_t[None]

    t0 = time.time()
    if args.split == "test":
        arr = np.load(TESTMAPS.test_maps_path(args.data_dir), mmap_mode="r")
        out = np.zeros((arr.shape[0], nm))
        for s in range(0, arr.shape[0], args.batch):
            sl = slice(s, min(s + args.batch, arr.shape[0]))
            out[sl] = sc(to_img(np.asarray(arr[sl], dtype=np.float32))).cpu().numpy()
            if (s // args.batch) % 40 == 0:
                print(f"    {s}/{arr.shape[0]} {time.time()-t0:.0f}s", flush=True)
    else:
        import perturb as P
        arr = np.load(os.path.join(args.data_dir,
                                   "WIDE12H_bin2_2arcmin_kappa_newrealization.npy"),
                      mmap_mode="r")
        nc, ns, _ = arr.shape
        lo = args.real_offset
        hi = min(lo + args.n_real, ns) if args.n_real else ns
        nr = hi - lo
        out = np.zeros((nc, nr, nm))
        for i in range(nc):
            block = np.asarray(arr[i, lo:hi], dtype=np.float32)
            for s in range(0, nr, args.batch):
                sl = slice(s, min(s + args.batch, nr))
                img = to_img(block[sl])
                g = torch.Generator(device=dev)
                g.manual_seed(args.noise_seed * 7919 + i * 131 + s)
                if args.split == "pert" and args.pert_kind != "none":
                    img = P.apply_perturbation(img, args.pert_kind, args.pert_strength,
                                               sc.k, mask_t, g) * mask_t[None]
                if getattr(args, "shared_noise", False):
                    from sharednoise import shared_noise
                    noise = shared_noise(img.shape[-2], img.shape[-1], i,
                                         range(sl.start, sl.stop), args.noise_seed,
                                         dev, DT) * F.NOISE_SIGMA
                else:
                    noise = torch.randn(img.shape, generator=g, device=dev,
                                        dtype=DT) * F.NOISE_SIGMA
                out[i, sl] = sc((img + noise) * mask_t[None]).cpu().numpy()
            if i % 20 == 0:
                print(f"    cosmo {i}/{nc} {time.time()-t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.save(args.out, out)
    json.dump({"names": names(), "shape": list(out.shape), "split": args.split,
               "kind": args.pert_kind, "strength": args.pert_strength,
               "noise_seed": args.noise_seed},
              open(os.path.splitext(args.out)[0] + "_meta.json", "w"), indent=2)
    print(f"[+] wrote {args.out} {out.shape} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    import detmode                                                   # noqa: E402
    detmode.enable()     # bit-exact re-runs (terms: a re-run must not differ; E505/E506)
    main()
