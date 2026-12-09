"""Train a CNN on noised training maps; its embedding becomes an ensemble stream.

Why this and not more hand-crafted statistics: the multi-noise experiment showed the
deep tail is INFORMATION-limited, not estimator-limited (4x more reference samples
bought +0.002). So the payoff has to come from features carrying more per-map
information than binned C_l / peaks / scattering, and a learned representation is
the standard way to get it.

Objective: regress all 5 labels (Omega_m, S_8, T_AGN, f_0, Delta_z). Including the
nuisance parameters is deliberate -- it forces the embedding to REPRESENT nuisance
variation explicitly, so the downstream chi^2 covariance can absorb it instead of
mistaking a nuisance-edge InD map for an anomaly.

Fresh survey noise is drawn every epoch from the exact known model, which is both
free augmentation and an exact match to the test-time noise.

DQ: trained on training maps only; test maps are inference input, one at a time.
"""
import argparse, json, os, time
import numpy as np
import torch
from bandpass import apply_band, radial_whiten, radial_profile
import torch.nn as nn

import features as F

DATA = os.environ.get("LENSING_DATA_DIR", "data")


class MapDataset(torch.utils.data.Dataset):
    def __init__(self, kappa, mask, labels, idx, noise=True, band="none",
                 band_sigma=8.0, band_sigma_lo=0.0, noise_aug=0.0,
                 whiten_alpha=0.0, whiten_ref=None):
        self.kappa, self.mask, self.labels, self.idx = kappa, mask, labels, idx
        self.noise = noise
        self.band = band
        self.band_sigma = band_sigma
        self.band_sigma_lo = band_sigma_lo
        # noise_aug>0: sample the survey-noise scale per map from U[1-a, 1+a] instead of
        # pinning it to 1.0. Measured motivation: the embedding magnitude EXPLODES off the
        # training noise level (mean|x| 0.356 at scale 1.0 -> 1.395 at 1.1), so the net is
        # out-of-distribution the moment survey depth differs at all.
        self.noise_aug = noise_aug
        # E55 radial self-whitening: exact per-map removal of the smooth radial
        # multiplier that IS the (T_AGN, f_0, Delta_z) nuisance direction.
        self.whiten_alpha = whiten_alpha
        self.whiten_ref = whiten_ref
        self.midx = np.flatnonzero(mask.ravel())
        self.shape = mask.shape

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        c, r = self.idx[i]
        v = np.asarray(self.kappa[c, r], dtype=np.float32)
        img = np.zeros(self.shape[0] * self.shape[1], dtype=np.float32)
        img[self.midx] = v
        img = img.reshape(self.shape)
        if self.noise:
            sc = (1.0 if self.noise_aug <= 0 else
                  float(np.random.uniform(1.0 - self.noise_aug, 1.0 + self.noise_aug)))
            img = (img + np.random.randn(*self.shape).astype(np.float32)
                   * F.NOISE_SIGMA * sc)
        img = img * self.mask
        t = torch.from_numpy(img)
        if self.whiten_alpha > 0:
            t = radial_whiten(t[None], self.whiten_ref, self.whiten_alpha)[0] \
                * torch.from_numpy(self.mask.astype("float32"))
        if self.band != "none":
            # same helper, same pipeline position as embed_cnn.py -> no train/infer drift
            t = apply_band(t, self.band, self.band_sigma,
                           sigma_lo=self.band_sigma_lo) * torch.from_numpy(
                self.mask.astype("float32"))
        return t[None], torch.from_numpy(self.labels[c, r])


class Net(nn.Module):
    def __init__(self, emb=64, nout=5, width=32):
        super().__init__()
        ch = [1, width, width * 2, width * 4, width * 8, width * 8]
        blocks = []
        for i in range(len(ch) - 1):
            blocks += [nn.Conv2d(ch[i], ch[i + 1], 3, stride=2, padding=1),
                       nn.BatchNorm2d(ch[i + 1]), nn.GELU(),
                       nn.Conv2d(ch[i + 1], ch[i + 1], 3, padding=1),
                       nn.BatchNorm2d(ch[i + 1]), nn.GELU()]
        self.body = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Linear(ch[-1] * 2, 256), nn.GELU(),
                                  nn.Linear(256, emb))
        self.out = nn.Linear(emb, nout)

    def embed(self, x):
        h = self.body(x)
        # mean AND std pooling: the std channel carries scatter information that a
        # mean-only pool throws away, and scatter is what anomaly detection reads
        h = torch.cat([h.mean((2, 3)), h.std((2, 3))], 1)
        return self.head(h)

    def forward(self, x):
        z = self.embed(x)
        return self.out(z), z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--n-labels", type=int, default=5,
                    help="5 = all labels; 2 = Omega_m,S_8 only (the two CONSTANT within a cosmology)")
    ap.add_argument("--val-cosmo", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--band", default="none", choices=["none", "low", "high", "pass"],
                    help="scale-resolved supervision (E24); none is an exact no-op")
    ap.add_argument("--band-sigma", type=float, default=8.0,
                    help="high/low-pass cut in arcmin. 8.0 was an ARBITRARY first choice "
                         "and E26 confirmed the lever, so this is the axis to sweep. "
                         "SERVER says 8 > 4 (0.51841 vs 0.49739), inverting the local battery.")
    ap.add_argument("--noise-aug", type=float, default=0.0,
                    help="train with the survey-noise scale sampled per map from "
                         "U[1-a,1+a]. a=0 reproduces the incumbent exactly. Attacks the "
                         "ROOT cause of the noise knife-edge: the embedding is fragile to "
                         "the noise level, so reference-side patches only treat a symptom.")
    ap.add_argument("--band-sigma-lo", type=float, default=0.0,
                    help="band=pass only: the SMALL-scale cut in arcmin. 0 = no low cut, which "
                         "makes band=pass identical to band=high (the control).")
    ap.add_argument("--whiten-alpha", type=float, default=0.0,
                    help="E55: renormalise each map's own azimuthally-averaged power "
                         "profile onto the fixed training-mean profile, exponent alpha. "
                         "0 = exact identity control; 1 = the radial direction is removed "
                         "completely, leaving only phases/morphology. The ID generative "
                         "model puts baryons (T_AGN,f_0) and Delta_z in EXACTLY that "
                         "direction, so alpha=1 is nuisance-exact and also immune to any "
                         "error in the assumed survey-noise amplitude.")
    ap.add_argument("--whiten-bins", type=int, default=48)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mask = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_mask.npy")
    kappa = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_kappa_newrealization.npy",
                    mmap_mode="r")
    lab = np.load(f"{DATA}/label_newrealization.npy").astype(np.float32)
    nc, ns, _ = kappa.shape

    mu, sd = lab.reshape(-1, 5).mean(0), lab.reshape(-1, 5).std(0)
    labn = ((lab - mu) / sd)[..., :args.n_labels]
    # Omega_m and S_8 are CONSTANT across a cosmology's 256 realisations; T_AGN, f_0 and
    # Delta_z vary per realisation. Targets that vary WITHIN a cosmology teach the
    # embedding to encode realisation-specific detail -- the mechanism that killed the
    # contrastive family (E7/E8) and the per-map aux targets. --n-labels 2 tests whether
    # the 3 within-cosmology nuisance targets are hurting the main line too.

    wref = None
    if args.whiten_alpha > 0:
        # deterministic reference: mean radial power over one noised map from each
        # cosmology at a fixed realisation stride, fixed seed -> reproducible bytes.
        rr = np.random.default_rng(12345)
        midx0 = np.flatnonzero(mask.ravel())
        acc = None
        for c in range(nc):
            r = (c * 7) % ns
            v = np.asarray(kappa[c, r], dtype=np.float32)
            im = np.zeros(mask.size, dtype=np.float32); im[midx0] = v
            im = im.reshape(mask.shape)
            im = (im + rr.standard_normal(mask.shape).astype(np.float32)
                  * F.NOISE_SIGMA) * mask
            pr = radial_profile(torch.from_numpy(im)[None], args.whiten_bins)[0]
            acc = pr if acc is None else acc + pr
        wref = (acc / nc)
        print(f"[*] whiten alpha={args.whiten_alpha} ref profile over {nc} maps, "
              f"{args.whiten_bins} bins, range "
              f"[{float(wref.min()):.3e},{float(wref.max()):.3e}]", flush=True)

    # hold out whole COSMOLOGIES for validation, so leakage across realisations
    # of the same model cannot flatter the fit
    rng = np.random.default_rng(args.seed)
    vc = set(rng.choice(nc, args.val_cosmo, replace=False).tolist())
    tr_idx = [(c, r) for c in range(nc) if c not in vc for r in range(ns)]
    va_idx = [(c, r) for c in sorted(vc) for r in range(0, ns, 8)]
    print(f"[*] train {len(tr_idx)} maps, val {len(va_idx)} maps "
          f"({len(vc)} held-out cosmologies)", flush=True)

    dl = torch.utils.data.DataLoader(
        MapDataset(kappa, mask, labn, tr_idx, band=args.band, band_sigma=args.band_sigma,
                   band_sigma_lo=args.band_sigma_lo, noise_aug=args.noise_aug,
                   whiten_alpha=args.whiten_alpha, whiten_ref=wref), batch_size=args.batch, shuffle=True,
        num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True)
    vdl = torch.utils.data.DataLoader(
        MapDataset(kappa, mask, labn, va_idx, band=args.band, band_sigma=args.band_sigma,
                   band_sigma_lo=args.band_sigma_lo,
                   whiten_alpha=args.whiten_alpha, whiten_ref=wref), batch_size=args.batch,
        num_workers=4, pin_memory=True)

    net = Net(emb=args.emb, width=args.width, nout=args.n_labels).to(dev)
    n_par = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(dl))
    scaler = torch.amp.GradScaler(dev)
    print(f"[*] {n_par/1e6:.2f}M params, {len(dl)} steps/epoch", flush=True)

    t0, hist = time.time(), []
    for ep in range(args.epochs):
        net.train()
        tot = n = 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(dev):
                p, _ = net(x)
                loss = nn.functional.mse_loss(p, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(x)
            n += len(x)
        net.eval()
        vt = vn = 0
        per = torch.zeros(args.n_labels, device=dev)
        with torch.no_grad():
            for x, y in vdl:
                x, y = x.to(dev), y.to(dev)
                with torch.amp.autocast(dev):
                    p, _ = net(x)
                vt += nn.functional.mse_loss(p, y).item() * len(x)
                per += ((p.float() - y) ** 2).sum(0)
                vn += len(x)
        hist.append(dict(epoch=ep, train=tot / n, val=vt / vn))
        pm = (per / vn).sqrt().tolist()
        print(f"  ep{ep:02d} train={tot/n:.4f} val={vt/vn:.4f} "
              f"rmse(Om,S8,TAGN,f0,dz)={[round(v,3) for v in pm]} "
              f"{time.time()-t0:.0f}s", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    torch.save({"model": net.state_dict(), "args": vars(args),
                "label_mu": mu, "label_sd": sd,
                "val_cosmo": sorted(vc),
                "whiten_ref": (None if wref is None else wref.cpu().numpy())},
               f"{args.out_dir}/cnn.pt")
    json.dump({"history": hist, "n_params": n_par,
               "final_val_mse": hist[-1]["val"]},
              open(f"{args.out_dir}/train_meta.json", "w"), indent=2)
    print(f"[+] saved {args.out_dir}/cnn.pt  final val MSE {hist[-1]['val']:.4f}",
          flush=True)


if __name__ == "__main__":
    main()
