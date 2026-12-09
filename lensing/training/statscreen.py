"""statscreen.py -- E252: a SYSTEMATIC hunt for the next representation hole, ranked by the only
quantity that pays.

HOW THE LAST ONE WAS FOUND.  Not by a method search -- by reading `features2.py` and noticing that
PDF_EDGES stops at -3.5 sigma with half-open bins, so the deep negative tail of every map was
discarded.  That hole turned out to hold ~1526 OoD maps, 157 of them invisible to the incumbent,
worth +0.0127 implied (E244-E250).  This script does the same thing by brute force instead of by
reading: compute a wide set of cheap per-map statistics that the 344-feature bank does NOT contain,
and ask of each one whether the test set leaves the training hull where the incumbent cannot see it.

WHAT IS DELIBERATELY EXCLUDED: band powers and autocorrelations (they ARE the power spectrum, which
the bank has), and anything requiring a fit.  What is included is what the bank structurally lacks --
extreme quantiles beyond its bin edges, moments above the 4th, ANISOTROPY and row/column structure
(every bank statistic is isotropic and whole-map), the extremes of the local-variance field, and
gradient extremes.

THE RANKING IS THE POINT.  Each statistic is scored by its EXCLUSIVE-detection count: test maps that
sit outside the training hull AND below the incumbent's FPR=0.001 rank.  Flagging maps the incumbent
already flags is worth exactly zero on this metric, which is why raw exceedance is the wrong screen
and why a statistic with a small flagged count can outrank a large one.  Cost is the HONEST
split-half in-distribution rate (hull from one cosmology half, rate on the other), because with many
candidate statistics the multiplicity cost is what kills a hull rule (E251).

GATE 1: every hull bound is fitted on TRAINING maps.  The incumbent's own test ranking is used only
to RANK candidates -- a selection-side use of my own output, the same class as the E127 instrument,
and no test quantity enters any threshold or any score.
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
QL = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.25, 0.5, 0.75, 0.9, 0.97,
      0.99, 0.997, 0.999, 0.9997, 0.9999, 0.99997, 0.99999]
QS = [1e-4, 1e-3, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 0.9999]
QV = [0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999]
KC = [3.0, 4.0, 5.0, 6.0, 8.0]


def qname(p, tag):
    return f"{tag}_q{p:g}"


def names():
    out = [qname(p, "px") for p in QL] + [f"px_m{k}" for k in range(3, 9)]
    for s in (4, 8):
        out += [qname(p, f"sm{s}") for p in QS] + [f"sm{s}_m{k}" for k in range(3, 7)]
    out += [qname(p, "grad") for p in QV]
    for b in (8, 16):
        out += [qname(p, f"bv{b}") for p in QV]
    out += ["row_std", "row_max", "row_min", "row32_absmax",
            "col_std", "col_max", "col_min"]
    out += [f"aniso_b{i}" for i in range(4)]
    out += [f"nlo{k:g}" for k in KC] + [f"nhi{k:g}" for k in KC]
    return out


class Stats:
    def __init__(self, mask, dev):
        self.dev = dev
        self.shape = mask.shape
        self.midx = torch.as_tensor(np.flatnonzero(mask.ravel()), device=dev)
        m = torch.as_tensor(mask, device=dev, dtype=torch.float32)
        self.m = m
        self.mrow = m.sum(1)
        self.mcol = m.sum(0)
        ny, nx = mask.shape
        px = 2.0 / 60.0 * np.pi / 180.0
        ky = torch.fft.fftfreq(ny, d=px, device=dev) * 2 * np.pi
        kx = torch.fft.rfftfreq(nx, d=px, device=dev) * 2 * np.pi
        self.kk = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
        self.kx2, self.ky2 = (kx[None, :] ** 2).expand_as(self.kk), (ky[:, None] ** 2).expand_as(self.kk)
        self.bands = [(self.kk >= a) & (self.kk < b)
                      for a, b in ((0, 600), (600, 1500), (1500, 3000), (3000, 1e9))]
        self.sm = {}
        for s in (4, 8):
            sig = s / 2.0                                    # arcmin -> pixels (2'/pixel)
            self.sm[s] = torch.exp(-0.5 * (sig * px * self.kk) ** 2)
        self.msm = {s: self._conv(m[None], s)[0] for s in (4, 8)}
        self.interior = {s: (self.msm[s] > 0.95) for s in (4, 8)}
        for s in (4, 8):
            print(f"    smoothing {s}': {int(self.interior[s].sum())} interior pixels", flush=True)
        self.bmask = {}
        for b in (8, 16):
            mb = tf.avg_pool2d(m[None, None], b, stride=b)[0, 0]
            self.bmask[b] = mb > 0.999
            print(f"    block {b}: {int(self.bmask[b].sum())} full blocks", flush=True)

    def _conv(self, img, s):
        f = torch.fft.rfft2(img)
        return torch.fft.irfft2(f * self.sm[s][None], s=self.shape)

    def grid(self, vec):
        B = vec.shape[0]
        img = torch.zeros(B, self.shape[0] * self.shape[1], device=self.dev)
        img[:, self.midx] = vec
        return img.view(B, *self.shape)

    @staticmethod
    def _q(sorted_vals, ps):
        n = sorted_vals.shape[1]
        idx = [min(n - 1, max(0, int(round(p * (n - 1))))) for p in ps]
        return [sorted_vals[:, i] for i in idx]

    @torch.no_grad()
    def __call__(self, vec, sig):
        B = vec.shape[0]
        cols = []
        sv, _ = torch.sort(vec, dim=1)
        cols += [c / sig for c in self._q(sv, QL)]
        mu = vec.mean(1, keepdim=True)
        sd = vec.std(1, keepdim=True)
        z = (vec - mu) / sd
        cols += [(z ** k).mean(1) for k in range(3, 9)]
        img = self.grid(vec)
        for s in (4, 8):
            sm = self._conv(img, s) / self.msm[s].clamp_min(1e-6)[None]
            v = sm[:, self.interior[s]]
            svs, _ = torch.sort(v, dim=1)
            ss = v.std(1, keepdim=True)
            cols += [c / sig for c in self._q(svs, QS)]
            zz = (v - v.mean(1, keepdim=True)) / ss
            cols += [(zz ** k).mean(1) for k in range(3, 7)]
        gx = (img[:, :, 1:] - img[:, :, :-1]) * (self.m[:, 1:] * self.m[:, :-1])[None]
        gy = (img[:, 1:] - img[:, :-1]) * (self.m[1:] * self.m[:-1])[None]
        gm = torch.sqrt(gx[:, :-1] ** 2 + gy[:, :, :-1] ** 2).reshape(B, -1)
        svg, _ = torch.sort(gm, dim=1)
        cols += [c / sig for c in self._q(svg, QV)]
        for b in (8, 16):
            s1 = tf.avg_pool2d(img[:, None], b, stride=b)[:, 0]
            s2 = tf.avg_pool2d((img ** 2)[:, None], b, stride=b)[:, 0]
            bv = (s2 - s1 ** 2)[:, self.bmask[b]]
            svb, _ = torch.sort(bv, dim=1)
            cols += [torch.log(c.clamp_min(1e-30)) for c in self._q(svb, QV)]
        rm = (img * self.m[None]).sum(2) / self.mrow.clamp_min(1)[None]
        cm = (img * self.m[None]).sum(1) / self.mcol.clamp_min(1)[None]
        ok_r, ok_c = self.mrow > 20, self.mcol > 20
        rr, cc = rm[:, ok_r] / sig, cm[:, ok_c] / sig
        r32 = tf.avg_pool1d(rr[:, None], 32, stride=32)[:, 0]
        cols += [rr.std(1), rr.max(1).values, rr.min(1).values, r32.abs().max(1).values,
                 cc.std(1), cc.max(1).values, cc.min(1).values]
        f = torch.fft.rfft2(img)
        p = f.real ** 2 + f.imag ** 2
        for bnd in self.bands:
            bx = p[:, bnd & (self.kx2 > self.ky2)].mean(1)
            by = p[:, bnd & (self.ky2 >= self.kx2)].mean(1)
            cols.append((bx - by) / (bx + by))
        nu = vec / sig
        cols += [torch.log1p((nu < -k).sum(1).float()) for k in KC]
        cols += [torch.log1p((nu > k).sum(1).float()) for k in KC]
        return torch.stack(cols, 1).double().cpu().numpy()


def main():
    out_dir, best9 = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mask = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_mask.npy")
    st = Stats(mask, dev)
    NM = names()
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
    D = len(NM)
    print(f"[*] device={dev}  sigma={SIG:.6f}  {D} statistics", flush=True)

    TR = np.zeros((nc, ns, D))
    t0 = time.time()
    for c in range(nc):
        block = np.asarray(tr[c], dtype=np.float32)
        for s in range(0, ns, 32):
            v = torch.as_tensor(block[s:s + 32], device=dev)
            gn = torch.Generator(device=dev)
            gn.manual_seed(31337 + c * 131 + s)
            v = v + torch.randn(v.shape, generator=gn, device=dev) * NOISE_SIGMA
            TR[c, s:s + v.shape[0]] = st(v, SIG)
        if c % 10 == 0:
            print(f"    cosmo {c}/{nc}  {time.time()-t0:.0f}s", flush=True)
    np.save(os.path.join(out_dir, "ss_train.npy"), TR)
    te = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy", mmap_mode="r")
    TE = np.zeros((te.shape[0], D))
    for s in range(0, te.shape[0], 32):
        v = torch.as_tensor(np.asarray(te[s:s + 32], dtype=np.float32), device=dev)
        TE[s:s + v.shape[0]] = st(v, SIG)
    np.save(os.path.join(out_dir, "ss_test.npy"), TE)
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
        p_ind = float(np.mean(hon))
        f = (xt > x.max()) | (xt < x.min())
        exc = int((rank[f] >= 2956).sum())
        rep.append({"name": nm, "flagged": int(f.sum()), "p_ind": p_ind,
                    "exp_ind": p_ind * 5389, "exclusive": exc,
                    "exclusive_hi": int((rank[f] >= 3404).sum())})
    rep.sort(key=lambda r: -r["exclusive"])
    print(f"\n{'statistic':16s} {'flagged':>8s} {'exclusive':>10s} {'excl@.05':>9s} "
          f"{'p_ind':>10s} {'expInD':>8s}", flush=True)
    for r in rep[:40]:
        print(f"{r['name']:16s} {r['flagged']:8d} {r['exclusive']:10d} {r['exclusive_hi']:9d} "
              f"{r['p_ind']:10.6f} {r['exp_ind']:8.2f}", flush=True)
    json.dump({"sigma": SIG, "rows": rep}, open(os.path.join(out_dir, "statscreen.json"), "w"),
              indent=1)
    print(f"\n[*] E249's 17-rule deep-tail union is the bar: 1526 flagged, 157 exclusive, and the "
          f"cost column is what decides whether a new one can join it.", flush=True)


if __name__ == "__main__":
    main()
