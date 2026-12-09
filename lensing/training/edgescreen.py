"""edgescreen.py -- E259: the bank's OTHER truncated bins, screened the same way the first hole was.

WHAT WORKED TWICE.  Both finds so far came from asking what `features2.py` structurally DISCARDS,
not from a method search.  PDF_EDGES = linspace(-3.5, 5.5, 13) with half-open bins threw away the
deep negative tail of the raw field (E244-E250, worth +0.010), and every bank statistic being
isotropic and whole-map threw away large-scale row structure (E252/E256).

The bank truncates in two more places and both are untested:
    PK_EDGES = linspace(-1.0, 5.0, 11)   -> peaks above  5 sigma are in NO bin
    MN_EDGES = linspace(-5.0, 1.0, 11)   -> minima below -5 sigma are in NO bin
and it does this at every one of its NINE smoothing scales.  The raw-pixel deep tail is the
zero-smoothing corner of exactly this hole; the smoothed corners have never been looked at.  A
smoothed-field minimum is also a different object from a raw pixel -- it is a coherent REGION, which
is what E244 found the anomaly actually is (a 23x20-pixel blob, not scattered pixels).

Screened exactly as E252/E256: each statistic is scored by its EXCLUSIVE detections against best9
(test maps outside the training hull AND below best9's FPR=0.001 rank) with the HONEST split-half
in-distribution rate as the cost, and ranked by exclusives per expected false positive.  The bar is
what the shipped rules already achieve.

GATE 1: every hull bound is a TRAINING extreme; a test map's value depends only on its own pixels.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as tf

DATA = os.environ.get("LENSING_DATA_DIR", "data")
NOISE_SIGMA = 0.4 / np.sqrt(2 * 30 * 2.0**2)
SMOOTH = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]     # the bank's own nine scales
KS = [5.0, 6.0, 8.0]


def names():
    out = []
    for s in SMOOTH:
        t = int(s)
        out += [f"pk{t}_gt{k:g}" for k in KS] + [f"mn{t}_lt{k:g}" for k in KS]
        out += [f"pk{t}_max", f"mn{t}_min"]
    return out


class Edge:
    def __init__(self, mask, dev):
        self.dev = dev
        self.shape = mask.shape
        self.midx = torch.as_tensor(np.flatnonzero(mask.ravel()), device=dev)
        m = torch.as_tensor(mask, device=dev, dtype=torch.float32)
        px = 2.0 / 60.0 * np.pi / 180.0
        ny, nx = mask.shape
        ky = torch.fft.fftfreq(ny, d=px, device=dev) * 2 * np.pi
        kx = torch.fft.rfftfreq(nx, d=px, device=dev) * 2 * np.pi
        kk = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
        self.ker, self.msm, self.interior = {}, {}, {}
        mf = torch.fft.rfft2(m[None])
        for s in SMOOTH:
            sig = s / 2.0                                     # arcmin -> pixels
            g = torch.exp(-0.5 * (sig * px * kk) ** 2)
            self.ker[s] = g
            ms = torch.fft.irfft2(mf * g[None], s=self.shape)[0]
            self.msm[s] = ms.clamp_min(1e-6)
            self.interior[s] = ms > 0.95
        print("    interior pixels per scale: " +
              "  ".join(f"{int(s)}'={int(self.interior[s].sum())}" for s in SMOOTH), flush=True)

    def grid(self, vec):
        B = vec.shape[0]
        img = torch.zeros(B, self.shape[0] * self.shape[1], device=self.dev)
        img[:, self.midx] = vec
        return img.view(B, *self.shape)

    @torch.no_grad()
    def __call__(self, vec, sig):
        img = self.grid(vec)
        f = torch.fft.rfft2(img)
        cols = []
        for s in SMOOTH:
            sm = torch.fft.irfft2(f * self.ker[s][None], s=self.shape) / self.msm[s][None]
            nu = sm / (sig * self._scale(s))
            it = self.interior[s][None].expand_as(nu)
            pad = tf.pad(nu[:, None], (1, 1, 1, 1), value=-1e30)
            ispk = (nu >= tf.max_pool2d(pad, 3, stride=1)[:, 0]) & it
            padn = tf.pad((-nu)[:, None], (1, 1, 1, 1), value=-1e30)
            ismn = ((-nu) >= tf.max_pool2d(padn, 3, stride=1)[:, 0]) & it
            for k in KS:
                cols.append(torch.log1p((ispk & (nu > k)).sum((1, 2)).float()))
            for k in KS:
                cols.append(torch.log1p((ismn & (nu < -k)).sum((1, 2)).float()))
            cols.append(nu.masked_fill(~it, -1e30).amax((1, 2)))
            cols.append(nu.masked_fill(~it, 1e30).amin((1, 2)))
        return torch.stack(cols, 1).double().cpu().numpy()

    def _scale(self, s):
        """Per-scale sigma ratio, fixed at fit time (set by set_scales)."""
        return getattr(self, "_sc", {}).get(s, 1.0)

    def set_scales(self, sc):
        self._sc = sc


def main():
    out_dir, best9 = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mask = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_mask.npy")
    ed = Edge(mask, dev)
    tr = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_kappa_newrealization.npy", mmap_mode="r")
    nc, ns, _ = tr.shape
    # per-scale sigma from the FIT split only, so `nu` is in units of that scale's own spread
    g0 = torch.Generator(device=dev)
    g0.manual_seed(11)
    acc, cnt, sacc = 0.0, 0, {s: [] for s in SMOOTH}
    for c in range(0, nc, 5):
        v = torch.as_tensor(np.asarray(tr[c, :16], dtype=np.float32), device=dev)
        v = v + torch.randn(v.shape, generator=g0, device=dev) * NOISE_SIGMA
        acc += float((v.double() ** 2).sum())
        cnt += v.numel()
        img = ed.grid(v)
        f = torch.fft.rfft2(img)
        for s in SMOOTH:
            sm = torch.fft.irfft2(f * ed.ker[s][None], s=ed.shape) / ed.msm[s][None]
            sacc[s].append(float(sm[:, ed.interior[s]].double().pow(2).mean()))
    SIG = float(np.sqrt(acc / cnt))
    SC = {s: float(np.sqrt(np.mean(sacc[s])) / SIG) for s in SMOOTH}
    ed.set_scales(SC)
    print(f"[*] sigma={SIG:.6f}; per-scale ratios " +
          "  ".join(f"{int(s)}'={SC[s]:.3f}" for s in SMOOTH), flush=True)

    NM = names()
    D = len(NM)
    TR = np.zeros((nc, ns, D))
    t0 = time.time()
    for c in range(nc):
        block = np.asarray(tr[c], dtype=np.float32)
        for s in range(0, ns, 32):
            v = torch.as_tensor(block[s:s + 32], device=dev)
            gn = torch.Generator(device=dev)
            gn.manual_seed(31337 + c * 131 + s)
            v = v + torch.randn(v.shape, generator=gn, device=dev) * NOISE_SIGMA
            TR[c, s:s + v.shape[0]] = ed(v, SIG)
        if c % 10 == 0:
            print(f"    cosmo {c}/{nc}  {time.time()-t0:.0f}s", flush=True)
    np.save(os.path.join(out_dir, "ed_train.npy"), TR)
    te = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy", mmap_mode="r")
    TE = np.zeros((te.shape[0], D))
    for s in range(0, te.shape[0], 32):
        v = torch.as_tensor(np.asarray(te[s:s + 32], dtype=np.float32), device=dev)
        TE[s:s + v.shape[0]] = ed(v, SIG)
    np.save(os.path.join(out_dir, "ed_test.npy"), TE)
    json.dump({"sigma": SIG, "scales": {str(k): v for k, v in SC.items()}, "names": NM},
              open(os.path.join(out_dir, "edgefeat.json"), "w"), indent=1)
    print(f"[+] train {TR.shape}  test {TE.shape}", flush=True)

    b = np.asarray(json.load(open(best9))["ood_scores"], float)
    rank = np.empty(len(b), int)
    rank[np.argsort(-b)] = np.arange(len(b))
    flat = TR.reshape(-1, D)
    rc = np.repeat(np.arange(nc), ns)
    rep = []
    for j, nm in enumerate(NM):
        x, xt = flat[:, j], TE[:, j]
        if not np.isfinite(x).all() or x.std() < 1e-30:
            continue
        hon = []
        for r in range(4):
            pm = np.random.default_rng(1700 + r).permutation(nc)
            m1 = np.isin(rc, pm[:nc // 2])
            for a, bb in ((m1, ~m1), (~m1, m1)):
                hon.append(((x[bb] > x[a].max()) | (x[bb] < x[a].min())).mean())
        p = float(np.mean(hon))
        fl = (xt > x.max()) | (xt < x.min())
        rep.append({"name": nm, "flagged": int(fl.sum()), "p_ind": p, "exp_ind": p * 5389,
                    "exclusive": int((rank[fl] >= 2956).sum()),
                    "exclusive_hi": int((rank[fl] >= 3404).sum())})
    rep.sort(key=lambda r: -r["exclusive"])
    print(f"\n{'statistic':14s} {'flagged':>8s} {'exclusive':>10s} {'excl@.05':>9s} "
          f"{'p_ind':>10s} {'expInD':>8s} {'excl/InD':>9s}", flush=True)
    for r in rep[:30]:
        print(f"{r['name']:14s} {r['flagged']:8d} {r['exclusive']:10d} {r['exclusive_hi']:9d} "
              f"{r['p_ind']:10.6f} {r['exp_ind']:8.2f} "
              f"{r['exclusive']/max(r['exp_ind'],1e-9):9.1f}", flush=True)
    json.dump({"rows": rep}, open(os.path.join(out_dir, "edgescreen.json"), "w"), indent=1)
    print(f"\n[*] THE BAR: the SHIPPED core5 union gives 140 exclusives at p_ind 2.23e-4 (1.20 "
          f"expected InD) = 117 per false positive, and any new rule must also survive the "
          f"out-of-construction check that killed the anisotropy rule (E257).", flush=True)


if __name__ == "__main__":
    main()
