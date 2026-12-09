"""Sharpen the cross-scale coupling statistic before it costs a slot.

v1 (pdps_extract_s0 / pdpsfit_coupling_s0) established the thing that matters: the COUPLING
features alone read rho +0.3469 against the deployed CNN chi2 — the first genuinely decorrelated
stream this project has built, against 0.8135 for the profile-shape stream and 0.8706 for the
autoencoder. Its Gaussian null is also well behaved (excess_true 1.49x, against the CNN's 5.00
and aeS1's 11.99). What it does NOT yet have is demonstrated signal: stacked on the held-best it
moves 57 of the top-1000 where its own map-permuted shuffled twin moves 60, i.e. nothing
resolvable at the depth the metric reads. E49/E71/E74 are unambiguous that decorrelation without
solo signal is how `f2dn` cost 0.041.

The obvious suspect is ESTIMATION NOISE, not absence of signal. b1 is a regression slope fitted
across survey blocks, and v1 used only 20 usable blocks — so each map's b1 is a 20-point slope
and its in-distribution scatter is dominated by how badly it is measured, which buries any real
shift. Two fixes, swept here rather than guessed:

  BLOCK COUNT   more blocks -> each b1 is fitted from more points. Against that, smaller blocks
                make both the block-mean large-scale field and the small-scale power noisier per
                block, so an interior optimum is expected. Swept 32 / 128 / 288 / 512 nominal.
  BAND SCALES   6 band scales instead of 3, giving the SHAPE of the coupling response b1(s)
                rather than three samples of it.

The decisive diagnostic added here is `b1_snr`: the ratio of the between-cosmology spread of b1
to its within-cosmology scatter, on training maps. That separates the two hypotheses directly —
if b1 carries real cosmological information, b1_snr rises with block count; if it is noise, it
stays flat however the blocks are cut. Reported per configuration alongside rho against the CNN
chi2, so a configuration that gains signal by simply re-becoming the power spectrum is visible
as a rising rho.

GATE 1: the block grids come from the fixed survey mask alone; every fitted constant is
training-derived; each map's features are a pure function of that one map.
"""
import argparse, json, os, time
import numpy as np
import torch

from features import PIX_RAD, NOISE_SIGMA, build_k_grid, gaussian_kernels
import testmaps as TESTMAPS

DATA = os.environ.get("JP_DATA_DIR", "").strip() or os.environ.get("LENSING_DATA_DIR", "data")
BANDS = [1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
LARGE = 16.0
GRIDS = [(16, 2), (32, 4), (48, 6), (64, 8)]
MIN_FRAC = 0.35


class PDPS2:
    def __init__(self, mask, device):
        self.shape = mask.shape
        self.mask_t = torch.as_tensor(mask, device=device, dtype=torch.float64)
        k = build_k_grid(self.shape, device)
        self.kern = gaussian_kernels(k, BANDS + [LARGE])
        ny, nx = self.shape
        self.grids = []
        for (NBY, NBX) in GRIDS:
            by, bx = ny // NBY, nx // NBX
            lab = torch.zeros(ny, nx, device=device, dtype=torch.long)
            for i in range(NBY):
                for j in range(NBX):
                    lab[i * by:(i + 1) * by, j * bx:(j + 1) * bx] = i * NBX + j
            nb = NBY * NBX
            cnt = torch.zeros(nb, device=device, dtype=torch.float64)
            cnt.index_add_(0, lab.view(-1), self.mask_t.view(-1))
            keep = (cnt / (by * bx)) >= MIN_FRAC
            self.grids.append(dict(tag=f"g{NBY}x{NBX}", lab=lab.view(-1), cnt=cnt.clamp_min(1.0),
                                   keep=keep, n=int(keep.sum())))
            print(f"[*] grid {NBY}x{NBX} (block {by}x{bx} px): {int(keep.sum())}/{nb} blocks "
                  f"pass the {MIN_FRAC:.0%} coverage cut", flush=True)

    def _bm(self, g, field):
        Bn = field.shape[0]
        f = (field * self.mask_t[None]).view(Bn, -1)
        acc = torch.zeros(Bn, g["cnt"].shape[0], device=field.device, dtype=torch.float64)
        acc.index_add_(1, g["lab"], f)
        return (acc / g["cnt"][None])[:, g["keep"]]

    def __call__(self, imgs):
        xk = torch.fft.rfft2(imgs)
        sm = torch.fft.irfft2(xk[:, None] * self.kern[None], s=self.shape)
        out = {}
        for g in self.grids:
            delta = self._bm(g, sm[:, -1])
            delta = delta - delta.mean(1, keepdim=True)
            sxx = (delta ** 2).sum(1).clamp_min(1e-30)
            cols = []
            for i in range(len(BANDS)):
                P = self._bm(g, (imgs - sm[:, i]) ** 2)
                y = P / P.mean(1, keepdim=True).clamp_min(1e-30) - 1.0
                cols.append((delta * y).sum(1) / sxx)
            out[g["tag"]] = torch.stack(cols, 1)
        return out


def names():
    return [f"b1_s{s:g}" for s in BANDS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--noise-seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mask = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_mask.npy")
    ex = PDPS2(mask, dev)
    midx = torch.as_tensor(np.flatnonzero(mask.ravel()), device=dev)
    ny, nx = mask.shape
    tags = [g["tag"] for g in ex.grids]
    nf = len(BANDS)

    def to_img(v_np):
        v = torch.as_tensor(np.ascontiguousarray(v_np), device=dev).to(torch.float64)
        img = torch.zeros(v.shape[0], ny * nx, device=dev, dtype=torch.float64)
        img[:, midx] = v
        return img.view(-1, ny, nx)

    t0 = time.time()
    # JP_PDPS_TEST_ONLY: skip the TRAIN leg entirely.  It exists for the b1_snr diagnostic that
    # motivated this script; the DEPLOY path (deployall.py) consumes only b1_test_g48x6.npy, so in
    # a shipped package the train leg is pure dead work that additionally demands the 6.8 GB
    # `..._kappa_newrealization.npy` array the package neither declares nor needs.  Nothing about
    # the test features changes: `ex` is built from the mask alone and every test row is computed
    # from its own pixels.
    test_only = bool(os.environ.get("JP_PDPS_TEST_ONLY", "").strip())
    tr, snr = None, {}
    if test_only:
        print("[*] JP_PDPS_TEST_ONLY set -- skipping the TRAIN leg (b1_snr diagnostic and "
              "b1_train_*.npy are not produced; b1_test_*.npy is unchanged)", flush=True)
    else:
        arr = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_kappa_newrealization.npy", mmap_mode="r")
        nc, ns, _ = arr.shape
        tr = {t: np.zeros((nc, ns, nf)) for t in tags}
        for i in range(nc):
            blk = np.asarray(arr[i], dtype=np.float32)
            for s in range(0, ns, args.batch):
                sl = slice(s, min(s + args.batch, ns))
                img = to_img(blk[sl])
                g = torch.Generator(device=dev)
                g.manual_seed(args.noise_seed * 1_000_003 + i * 1_009 + s)
                noise = torch.randn(img.shape, generator=g, device=dev,
                                    dtype=torch.float64) * NOISE_SIGMA
                o = ex((img + noise) * ex.mask_t[None])
                for t in tags:
                    tr[t][i, sl] = o[t].cpu().numpy()
            if i % 25 == 0:
                print(f"    train cosmo {i}/{nc}  {time.time()-t0:.0f}s", flush=True)

        # b1_snr: between-cosmology spread of b1 over its within-cosmology scatter. The direct
        # test of "is b1 estimation-noise-limited, and does cutting more blocks fix it".
        print(f"\n{'grid':8s} {'blocks':>7s} " + "".join(f"{n:>10s}" for n in names()), flush=True)
        for t in tags:
            b = tr[t]
            s = (b.mean(1).std(0) / b.std(1).mean(0).clip(1e-30))
            snr[t] = s.tolist()
            nb = [g["n"] for g in ex.grids if g["tag"] == t][0]
            print(f"{t:8s} {nb:7d} " + "".join(f"{v:10.4f}" for v in s), flush=True)

    arr = np.load(TESTMAPS.test_maps_path(DATA), mmap_mode="r")
    nt = arr.shape[0]
    te = {t: np.zeros((nt, nf)) for t in tags}
    for s in range(0, nt, args.batch):
        sl = slice(s, min(s + args.batch, nt))
        o = ex(to_img(np.asarray(arr[sl], dtype=np.float32)) * ex.mask_t[None])
        for t in tags:
            te[t][sl] = o[t].cpu().numpy()

    for t in tags:
        if tr is not None:
            np.save(os.path.join(args.out_dir, f"b1_train_{t}.npy"), tr[t])
        np.save(os.path.join(args.out_dir, f"b1_test_{t}.npy"), te[t])
    json.dump({"tags": tags, "names": names(), "bands": BANDS, "large": LARGE,
               "grids": GRIDS, "n_blocks": {g["tag"]: g["n"] for g in ex.grids},
               "b1_snr": snr, "noise_seed": args.noise_seed},
              open(os.path.join(args.out_dir, "meta.json"), "w"), indent=1)
    print(f"\n[+] wrote {len(tags)} block configurations in {time.time()-t0:.0f}s", flush=True)
    print("[!] READ b1_snr FIRST: if it RISES with block count, b1 was estimation-noise-limited "
          "and the fix works. If it stays FLAT, b1 carries no cosmological information and the "
          "family closes regardless of how decorrelated it is.", flush=True)


if __name__ == "__main__":
    import detmode                                                   # noqa: E402
    detmode.enable()     # bit-exact re-runs (terms: a re-run must not differ; E505/E506)
    main()
