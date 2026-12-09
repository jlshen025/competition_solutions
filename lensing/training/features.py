"""Extract per-map summary statistics for the weak-lensing OoD task.

ONE pass over the data producing a rich feature table; all downstream modelling is
then cheap CPU work on a small matrix.

DQ-CRITICAL: every feature is a pure function of a SINGLE map (plus training-derived
constants: the mask and the fixed noise sigma). Nothing here looks at any other test
sample, so the organizers' reordering check is satisfied by construction.

Train maps are noiseless -> we add the kit's exact survey noise:
    x + randn * 0.4 / sqrt(2*ng*px^2) * mask ,  ng=30, px=2  ->  sigma = 0.0258199
Test maps already carry it.
"""
import argparse, json, os, time
import numpy as np
import torch

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testmaps as TESTMAPS

PIX_ARCMIN = 2.0
PIX_RAD = PIX_ARCMIN / 60.0 / 180.0 * np.pi
NG = 30.0
NOISE_SIGMA = 0.4 / (2.0 * NG * PIX_ARCMIN**2) ** 0.5  # 0.025819888...

SMOOTH_ARCMIN = [2.0, 4.0, 8.0, 16.0]   # Gaussian FWHM-ish scales (sigma, in arcmin)
NU_EDGES = np.linspace(-2.0, 6.0, 9)     # 8 peak-count bins in units of map sigma
NBIN_PS = 20
L_EDGES = np.logspace(2, 4, NBIN_PS + 1)


def build_k_grid(shape, device):
    ny, nx = shape
    ky = torch.fft.fftfreq(ny, d=PIX_RAD, device=device).reshape(-1, 1)
    kx = torch.fft.rfftfreq(nx, d=PIX_RAD, device=device).reshape(1, -1)
    k = torch.sqrt(ky**2 + kx**2) * 2 * np.pi
    return k


def ps_binning(k, l_edges, shape):
    """Precompute bin index + mode counts, mirroring the kit's power_spectrum()."""
    ny, nx = shape
    idx = torch.searchsorted(torch.as_tensor(l_edges, device=k.device, dtype=k.dtype),
                             k.contiguous().view(-1)).view(k.shape)
    nb = len(l_edges) + 1
    # weights: interior columns of the rfft are counted twice (hermitian mirror)
    w = torch.ones_like(k)
    if nx % 2 == 0:
        w[..., 1:-1] += 1.0
    else:
        w[..., 1:] += 1.0
    flat_idx = idx.view(-1)
    flat_w = w.view(-1)
    nmode = torch.bincount(flat_idx, weights=flat_w, minlength=nb)
    return flat_idx, flat_w, nmode, nb


def gaussian_kernels(k, scales_arcmin):
    """FFT-space Gaussian smoothing kernels, one per scale (sigma in arcmin)."""
    ks = []
    for s in scales_arcmin:
        sig_rad = s / 60.0 / 180.0 * np.pi
        ks.append(torch.exp(-0.5 * (k * sig_rad) ** 2))
    return torch.stack(ks, 0)  # (S, ny, nx//2+1)


def peak_counts(sm, interior, nu_edges):
    """Count local maxima (8-neighbour) per nu bin. sm: (B, ny, nx)."""
    B = sm.shape[0]
    pad = torch.nn.functional.pad(sm[:, None], (1, 1, 1, 1), value=-1e30)
    mx = torch.nn.functional.max_pool2d(pad, kernel_size=3, stride=1)[:, 0]
    is_peak = (sm >= mx) & interior[None]
    # normalise by each map's own interior std -> dimensionless nu
    n = interior.sum()
    mu = (sm * interior[None]).sum((1, 2), keepdim=True) / n
    var = ((sm - mu) ** 2 * interior[None]).sum((1, 2), keepdim=True) / n
    sd = var.clamp_min(1e-20).sqrt()
    nu = (sm - mu) / sd
    out = torch.zeros(B, len(nu_edges) - 1, device=sm.device, dtype=torch.float64)
    for b in range(len(nu_edges) - 1):
        sel = is_peak & (nu >= nu_edges[b]) & (nu < nu_edges[b + 1])
        out[:, b] = sel.sum((1, 2)).to(torch.float64)
    return out, mu[:, 0, 0], sd[:, 0, 0]


def moments(sm, interior):
    n = interior.sum()
    mu = (sm * interior[None]).sum((1, 2)) / n
    d = (sm - mu[:, None, None]) * interior[None]
    m2 = (d**2).sum((1, 2)) / n
    m3 = (d**3).sum((1, 2)) / n
    m4 = (d**4).sum((1, 2)) / n
    sd = m2.clamp_min(1e-20).sqrt()
    skew = m3 / sd**3
    kurt = m4 / sd**4 - 3.0
    l1 = d.abs().sum((1, 2)) / n
    return torch.stack([torch.log10(m2.clamp_min(1e-30)), skew, kurt,
                        torch.log10(l1.clamp_min(1e-30))], 1)


class Extractor:
    def __init__(self, mask, device):
        self.device = device
        self.mask_t = torch.as_tensor(mask, device=device, dtype=torch.float64)
        self.shape = mask.shape
        self.k = build_k_grid(self.shape, device)
        self.flat_idx, self.flat_w, self.nmode, self.nb = ps_binning(self.k, L_EDGES, self.shape)
        self.kern = gaussian_kernels(self.k, SMOOTH_ARCMIN)
        # smoothed mask -> "interior" pixels, where the smoothing kernel is not
        # contaminated by the survey edge. Recomputed per scale.
        mk = torch.fft.rfft2(self.mask_t)
        sm_mask = torch.fft.irfft2(mk[None] * self.kern, s=self.shape)  # (S, ny, nx)
        self.sm_mask = sm_mask
        self.interior = [(sm_mask[i] > 0.95).to(torch.bool) for i in range(len(SMOOTH_ARCMIN))]
        self.norm = [sm_mask[i].clamp_min(1e-6) for i in range(len(SMOOTH_ARCMIN))]

    def __call__(self, imgs):
        """imgs: (B, ny, nx) float64 tensor, already masked and noised."""
        B = imgs.shape[0]
        feats = []
        xk = torch.fft.rfft2(imgs)
        # --- power spectrum (kit-compatible normalisation) ---
        p = (xk * xk.conj()).real
        pw = (p * self.flat_w.view(self.shape[0], -1)[None]).view(B, -1)
        acc = torch.zeros(B, self.nb, device=imgs.device, dtype=torch.float64)
        acc.index_add_(1, self.flat_idx, pw)
        cl = acc[:, 1:len(L_EDGES)] / self.nmode[1:len(L_EDGES)].clamp_min(1)[None]
        cl = cl * PIX_RAD**2 / self.shape[0] / self.shape[1]
        feats.append(torch.log10(cl.clamp_min(1e-30)))
        # --- smoothed non-Gaussian statistics ---
        for i in range(len(SMOOTH_ARCMIN)):
            sm = torch.fft.irfft2(xk * self.kern[i][None], s=self.shape) / self.norm[i][None]
            inter = self.interior[i]
            pc, _, _ = peak_counts(sm, inter, NU_EDGES)
            feats.append(torch.log10(pc + 1.0))
            feats.append(moments(sm, inter))
        return torch.cat(feats, 1)


def feature_names():
    names = [f"logCl{i}" for i in range(NBIN_PS)]
    for s in SMOOTH_ARCMIN:
        names += [f"pk{int(s)}_{i}" for i in range(len(NU_EDGES) - 1)]
        names += [f"logvar{int(s)}", f"skew{int(s)}", f"kurt{int(s)}", f"logl1{int(s)}"]
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("LENSING_DATA_DIR", "data"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--noise-seed", type=int, default=0,
                    help="train only: base seed for the added survey noise")
    ap.add_argument("--no-noise", action="store_true",
                    help="train only: skip the survey noise entirely. Needed for CNN AUXILIARY "
                         "TARGETS: statistics from a NOISED map are partly a function of that "
                         "specific noise draw, and the trainer draws fresh noise each epoch, so "
                         "noised targets are unlearnable label noise. Noiseless statistics are "
                         "noise-invariant properties of the underlying map, like the 5 labels.")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit-cosmo", type=int, default=0, help="debug: first N cosmologies")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] device={dev} noise_sigma={NOISE_SIGMA:.9f}", flush=True)
    mask = np.load(os.path.join(args.data_dir, "WIDE12H_bin2_2arcmin_mask.npy"))
    assert mask.sum() == 132019, mask.sum()
    ex = Extractor(mask, dev)
    mask_t = ex.mask_t
    midx = torch.as_tensor(np.flatnonzero(mask.ravel()), device=dev)
    ny, nx = mask.shape

    def to_img(vec_np):
        """(B, 132019) -> (B, ny, nx) float64 on device, zero outside the mask."""
        v = torch.as_tensor(np.ascontiguousarray(vec_np), device=dev).to(torch.float64)
        img = torch.zeros(v.shape[0], ny * nx, device=dev, dtype=torch.float64)
        img[:, midx] = v
        return img.view(-1, ny, nx)

    t0 = time.time()
    if args.split == "train":
        arr = np.load(os.path.join(args.data_dir,
                                   "WIDE12H_bin2_2arcmin_kappa_newrealization.npy"),
                      mmap_mode="r")
        nc, ns, _ = arr.shape
        if args.limit_cosmo:
            nc = min(nc, args.limit_cosmo)
        out = np.zeros((nc, ns, len(feature_names())), dtype=np.float64)
        for i in range(nc):
            block = np.asarray(arr[i], dtype=np.float32)  # (256, 132019)
            for s in range(0, ns, args.batch):
                sl = slice(s, min(s + args.batch, ns))
                img = to_img(block[sl])
                if args.no_noise:
                    img = img * mask_t[None]
                else:
                    g = torch.Generator(device=dev)
                    g.manual_seed(args.noise_seed * 1_000_003 + i * 1_009 + s)
                    noise = torch.randn(img.shape, generator=g, device=dev,
                                        dtype=torch.float64) * NOISE_SIGMA
                    img = (img + noise) * mask_t[None]
                out[i, sl] = ex(img).cpu().numpy()
            if i % 10 == 0:
                print(f"    cosmo {i}/{nc}  {time.time()-t0:.0f}s", flush=True)
    else:
        arr = np.load(TESTMAPS.test_maps_path(args.data_dir), mmap_mode="r")
        nt = arr.shape[0]
        out = np.zeros((nt, len(feature_names())), dtype=np.float64)
        for s in range(0, nt, args.batch):
            sl = slice(s, min(s + args.batch, nt))
            img = to_img(np.asarray(arr[sl], dtype=np.float32)) * mask_t[None]
            out[sl] = ex(img).cpu().numpy()
            if (s // args.batch) % 20 == 0:
                print(f"    test {s}/{nt}  {time.time()-t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.save(args.out, out)
    with open(os.path.splitext(args.out)[0] + "_meta.json", "w") as f:
        json.dump({"names": feature_names(), "shape": list(out.shape),
                   "noise_sigma": NOISE_SIGMA, "noise_seed": args.noise_seed,
                   "smooth_arcmin": SMOOTH_ARCMIN, "nu_edges": NU_EDGES.tolist(),
                   "l_edges": L_EDGES.tolist(), "split": args.split}, f, indent=2)
    print(f"[+] wrote {args.out} shape={out.shape} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    import detmode                                                   # noqa: E402
    detmode.enable()     # bit-exact re-runs (terms: a re-run must not differ; E505/E506)
    main()
