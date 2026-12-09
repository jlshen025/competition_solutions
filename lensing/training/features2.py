"""A RICH, BLOCK-STRUCTURED multi-scale non-Gaussian feature bank.

WHY, from a primary source I only pinned on 2026-09-06.  The white paper (arXiv:2604.14451)
states the in-distribution generative model exactly: an MP-Gadget / FastPM gravity-only
convergence field, with baryons applied as an **HMcode transfer function T(k)** parameterised
by (T_AGN, f_0), plus a photo-z shift Delta_z.  Baryons therefore enter the training maps ONLY
as a smooth ISOTROPIC RADIAL MULTIPLIER in Fourier space.  That cannot change Fourier phases,
so in-distribution the map's non-Gaussian structure is RIGIDLY linked to its power spectrum.
Genuinely alternative physics (a different hydro suite, massive neutrinos, f(R)) changes the
field itself and breaks that link.  Multi-scale non-Gaussian statistics are therefore the
natural place the OoD signal lives, and the Phase-1 winner (arXiv:2604.09621) reached the top
with scattering-transform features on these same maps.

WHAT IS NEW vs `features.py` (68 feats: 20 logCl + 4 scales x (8 peaks + 4 moments)):

  1. AMPLITUDE SENSITIVITY.  `features.py` normalises nu by EACH MAP'S OWN interior std, so its
     peak counts are shape-only and structurally blind to an amplitude change.  FLAMINGO reports
     that feedback variants suppress peak counts by 5-30% AT FIXED kappa — an amplitude effect
     the current bank cannot see.  Here nu is divided by a FIXED per-scale reference sigma
     estimated once from TRAINING maps (saved to the meta and reused verbatim for the test
     split), so counts keep their amplitude information.
  2. MINIMA COUNTS, entirely absent before.  The kappa<0 tail is where the literature separates
     massive neutrinos from f(R) and from baryons, which are degenerate in C_l.
  3. THE ONE-POINT PDF, binned, at every scale — not just its first four moments.
  4. NINE smoothing scales (1..24 arcmin) instead of four, so a scale-dependent departure has
     somewhere to show up.

DELIBERATELY BLOCK-STRUCTURED.  344 features must NEVER go into one per-cosmology covariance:
only 232 realizations fit it, and this project already measured that concatenating blocks LOSES
to the better block alone.  `BLOCKS` below slices the bank into small independent groups
(10-20 dims each), each of which gets its own per-cosmology chi2 and is then FUSED at the score
level — the one combination rule with a server-confirmed gain (sub 916278, +0.0108).

Gate 1: sigma_ref comes from TRAINING maps only; every test map's features are a pure function
of that one map.
"""
import argparse, json, os, time
import numpy as np
import torch

from features import (NOISE_SIGMA, PIX_RAD, L_EDGES, NBIN_PS, build_k_grid,
                      ps_binning, gaussian_kernels, moments)
import testmaps as TESTMAPS

SMOOTH2 = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]
PDF_EDGES = np.linspace(-3.5, 5.5, 13)    # 12 one-point PDF bins
PK_EDGES = np.linspace(-1.0, 5.0, 11)     # 10 peak bins
MN_EDGES = np.linspace(-5.0, 1.0, 11)     # 10 minimum bins
SIGREF_JSON = "sigma_ref_features2.json"


def feature_names():
    names = [f"logCl{i}" for i in range(NBIN_PS)]
    for s in SMOOTH2:
        t = int(s)
        names += [f"pdf{t}_{i}" for i in range(len(PDF_EDGES) - 1)]
        names += [f"pk{t}_{i}" for i in range(len(PK_EDGES) - 1)]
        names += [f"mn{t}_{i}" for i in range(len(MN_EDGES) - 1)]
        names += [f"logvar{t}", f"skew{t}", f"kurt{t}", f"logl1{t}"]
    return names


def BLOCKS():
    """-> {block_name: boolean mask over feature_names()}. Each block is small enough that
    232 training realizations can fit its per-cosmology covariance."""
    nm = np.array(feature_names())
    out = {"ps": np.char.startswith(nm, "logCl")}
    for s in SMOOTH2:
        t = int(s)
        for pre in ("pdf", "pk", "mn"):
            out[f"{pre}{t}"] = np.char.startswith(nm, f"{pre}{t}_")
    # moments pooled across scales (36 dims) and the three statistic types pooled across scales
    out["mom"] = np.array([any(n.startswith(p) and n[len(p):].isdigit()
                               for p in ("logvar", "skew", "kurt", "logl1")) for n in nm])
    for pre in ("pdf", "pk", "mn"):
        out[f"{pre}_all4"] = np.array(
            [any(n.startswith(f"{pre}{int(s)}_") for s in (2.0, 4.0, 8.0, 16.0)) for n in nm])
    return out


def _counts(field, interior, edges, sigref, peaks=None):
    """Binned counts of `field`/sigref over interior pixels; peaks=+1 maxima, -1 minima."""
    B = field.shape[0]
    sel_base = interior[None]
    if peaks is not None:
        f = field if peaks > 0 else -field
        pad = torch.nn.functional.pad(f[:, None], (1, 1, 1, 1), value=-1e30)
        mx = torch.nn.functional.max_pool2d(pad, kernel_size=3, stride=1)[:, 0]
        sel_base = (f >= mx) & interior[None]
    nu = field / sigref
    out = torch.zeros(B, len(edges) - 1, device=field.device, dtype=torch.float64)
    for b in range(len(edges) - 1):
        s = sel_base & (nu >= edges[b]) & (nu < edges[b + 1])
        out[:, b] = s.sum((1, 2)).to(torch.float64)
    return torch.log10(out + 1.0)


class Extractor2:
    def __init__(self, mask, device, sigref=None):
        self.device = device
        self.mask_t = torch.as_tensor(mask, device=device, dtype=torch.float64)
        self.shape = mask.shape
        self.k = build_k_grid(self.shape, device)
        self.flat_idx, self.flat_w, self.nmode, self.nb = ps_binning(self.k, L_EDGES, self.shape)
        self.kern = gaussian_kernels(self.k, SMOOTH2)
        mk = torch.fft.rfft2(self.mask_t)
        sm_mask = torch.fft.irfft2(mk[None] * self.kern, s=self.shape)
        self.interior = [(sm_mask[i] > 0.95).to(torch.bool) for i in range(len(SMOOTH2))]
        self.norm = [sm_mask[i].clamp_min(1e-6) for i in range(len(SMOOTH2))]
        self.sigref = sigref  # list of len(SMOOTH2), or None while calibrating
        self.pdf_e, self.pk_e, self.mn_e = PDF_EDGES, PK_EDGES, MN_EDGES

    def smoothed(self, imgs):
        xk = torch.fft.rfft2(imgs)
        for i in range(len(SMOOTH2)):
            yield i, xk, torch.fft.irfft2(xk * self.kern[i][None], s=self.shape) / self.norm[i][None]

    def calib(self, imgs):
        """-> per-scale interior std, for the fixed reference sigma."""
        out = []
        for i, _, sm in self.smoothed(imgs):
            inter = self.interior[i]
            n = inter.sum()
            mu = (sm * inter[None]).sum((1, 2), keepdim=True) / n
            v = ((sm - mu) ** 2 * inter[None]).sum((1, 2)) / n
            out.append(float(v.clamp_min(1e-20).sqrt().mean()))
        return out

    def __call__(self, imgs):
        B = imgs.shape[0]
        xk = torch.fft.rfft2(imgs)
        p = (xk * xk.conj()).real
        pw = (p * self.flat_w.view(self.shape[0], -1)[None]).view(B, -1)
        acc = torch.zeros(B, self.nb, device=imgs.device, dtype=torch.float64)
        acc.index_add_(1, self.flat_idx, pw)
        cl = acc[:, 1:len(L_EDGES)] / self.nmode[1:len(L_EDGES)].clamp_min(1)[None]
        cl = cl * PIX_RAD**2 / self.shape[0] / self.shape[1]
        feats = [torch.log10(cl.clamp_min(1e-30))]
        for i in range(len(SMOOTH2)):
            sm = torch.fft.irfft2(xk * self.kern[i][None], s=self.shape) / self.norm[i][None]
            inter = self.interior[i]
            sr = self.sigref[i]
            # centre on the interior mean so the bins mean the same thing on every map;
            # AMPLITUDE is kept because the divisor is the fixed training sigma, not this map's
            mu = (sm * inter[None]).sum((1, 2), keepdim=True) / inter.sum()
            d = sm - mu
            feats.append(_counts(d, inter, self.pdf_e, sr, peaks=None))
            feats.append(_counts(d, inter, self.pk_e, sr, peaks=+1))
            feats.append(_counts(d, inter, self.mn_e, sr, peaks=-1))
            feats.append(moments(sm, inter))
        return torch.cat(feats, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("LENSING_DATA_DIR", "data"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--shared-noise", action="store_true",
                    help="draw noise from sharednoise.shared_noise so every extractor that "
                         "sets this flag sees the SAME noised map (E168)")
    ap.add_argument("--sigref", default="", help="path to the saved reference-sigma JSON "
                                                 "(REQUIRED for --split test)")
    ap.add_argument("--batch", type=int, default=48)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mask = np.load(os.path.join(args.data_dir, "WIDE12H_bin2_2arcmin_mask.npy"))
    assert mask.sum() == 132019, mask.sum()
    midx = torch.as_tensor(np.flatnonzero(mask.ravel()), device=dev)
    ny, nx = mask.shape
    mask_t = torch.as_tensor(mask, device=dev, dtype=torch.float64)

    def to_img(v_np):
        v = torch.as_tensor(np.ascontiguousarray(v_np), device=dev).to(torch.float64)
        img = torch.zeros(v.shape[0], ny * nx, device=dev, dtype=torch.float64)
        img[:, midx] = v
        return img.view(-1, ny, nx)

    def noised(block, sl, i):
        img = to_img(block[sl])
        if getattr(args, "shared_noise", False):
            from sharednoise import shared_noise
            n = shared_noise(img.shape[-2], img.shape[-1], i,
                             range(sl.start, sl.stop), args.noise_seed, dev,
                             torch.float64)
            return (img + n * NOISE_SIGMA) * mask_t[None]
        g = torch.Generator(device=dev)
        g.manual_seed(args.noise_seed * 1_000_003 + i * 1_009 + sl.start)
        return (img + torch.randn(img.shape, generator=g, device=dev,
                                  dtype=torch.float64) * NOISE_SIGMA) * mask_t[None]

    t0 = time.time()
    outdir = os.path.dirname(args.out) or "."
    os.makedirs(outdir, exist_ok=True)

    if args.split == "train":
        arr = np.load(os.path.join(args.data_dir,
                                   "WIDE12H_bin2_2arcmin_kappa_newrealization.npy"),
                      mmap_mode="r")
        nc, ns, _ = arr.shape
        # --- pass 0: the FIXED reference sigma, from TRAINING maps only ---
        ex0 = Extractor2(mask, dev)
        acc = []
        for i in (0, 25, 50, 75, 100):
            blk = np.asarray(arr[i][:32], dtype=np.float32)
            acc.append(ex0.calib(noised(blk, slice(0, 32), i)))
        sigref = list(np.mean(np.array(acc), 0))
        sr_path = os.path.join(outdir, SIGREF_JSON)
        json.dump({"scales": SMOOTH2, "sigma_ref": sigref}, open(sr_path, "w"), indent=2)
        print(f"[*] sigma_ref (from 5 cosmologies x 32 TRAIN maps) = "
              f"{['%.5f' % s for s in sigref]}\n[*] saved -> {sr_path}", flush=True)
        ex = Extractor2(mask, dev, sigref)
        out = np.zeros((nc, ns, len(feature_names())), dtype=np.float64)
        for i in range(nc):
            block = np.asarray(arr[i], dtype=np.float32)
            for s in range(0, ns, args.batch):
                sl = slice(s, min(s + args.batch, ns))
                out[i, sl] = ex(noised(block, sl, i)).cpu().numpy()
            if i % 10 == 0:
                print(f"    cosmo {i}/{nc}  {time.time()-t0:.0f}s", flush=True)
    else:
        assert args.sigref, "--sigref is required for the test split (training-fit constants)"
        sigref = json.load(open(args.sigref))["sigma_ref"]
        print(f"[*] loaded sigma_ref {['%.5f' % s for s in sigref]}", flush=True)
        ex = Extractor2(mask, dev, sigref)
        arr = np.load(TESTMAPS.test_maps_path(args.data_dir), mmap_mode="r")
        nt = arr.shape[0]
        out = np.zeros((nt, len(feature_names())), dtype=np.float64)
        for s in range(0, nt, args.batch):
            sl = slice(s, min(s + args.batch, nt))
            out[sl] = ex(to_img(np.asarray(arr[sl], dtype=np.float32)) * mask_t[None]).cpu().numpy()
            if (s // args.batch) % 40 == 0:
                print(f"    test {s}/{nt}  {time.time()-t0:.0f}s", flush=True)

    assert np.isfinite(out).all(), "non-finite features"
    np.save(args.out, out)
    json.dump({"names": feature_names(), "shape": list(out.shape), "split": args.split,
               "sigma_ref": sigref, "scales": SMOOTH2, "noise_seed": args.noise_seed,
               "blocks": {k: int(v.sum()) for k, v in BLOCKS().items()}},
              open(os.path.splitext(args.out)[0] + "_meta.json", "w"), indent=2)
    print(f"[+] wrote {args.out} shape={out.shape} in {time.time()-t0:.0f}s", flush=True)
    b = BLOCKS()
    print(f"[*] {len(b)} blocks, dims: " +
          ", ".join(f"{k}:{int(v.sum())}" for k, v in b.items()), flush=True)


if __name__ == "__main__":
    import detmode                                                   # noqa: E402
    detmode.enable()     # bit-exact re-runs (terms: a re-run must not differ; E505/E506)
    main()
