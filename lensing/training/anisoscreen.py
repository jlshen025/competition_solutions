"""anisoscreen.py -- E256: push on the SECOND hole, anisotropy, which E252 opened with one statistic.

E252 screened 99 candidates and exactly one non-deep-tail statistic paid: `row32_absmax`, the
largest |mean| over 32-row bands along the 47.5-degree strip -- 125 flagged, 41 exclusive against
best9, and all 41 NEW against the entire deep-tail union.  That is the highest exclusivity rate of
any statistic measured in this project (33%, against ~6% for the tail rules), and it says the bank's
whole-map isotropic summaries are blind to large-scale structure along the survey's long axis.

One hit at one band width is not the mechanism explored -- it is the mechanism noticed.  This script
sweeps it properly: band width, orientation, what is averaged within a band (the field, its absolute
value, its local variance), and the shape of the excursion (extreme band, spread across bands,
best-fit linear/quadratic trend, low-frequency power of the band-mean sequence).

GATE 1: every threshold is the extreme of a TRAINING feature; a test map's value depends only on its
own pixels.  best9's test ranking ranks candidates only -- selection-side over my own output.
"""
import json
import os
import sys
import time

import numpy as np
import torch

DATA = os.environ.get("LENSING_DATA_DIR", "data")
NOISE_SIGMA = 0.4 / np.sqrt(2 * 30 * 2.0**2)
RW = [8, 16, 32, 64, 128]
CW = [8, 16, 32, 64]


def names():
    out = []
    for w in RW:
        for q in ("absmax", "std", "range", "min", "max"):
            out.append(f"r{w}_{q}")
        out += [f"r{w}v_absmax", f"r{w}v_std", f"r{w}a_absmax"]
    for w in CW:
        out += [f"c{w}_absmax", f"c{w}_std", f"c{w}_range"]
    out += ["trend_lin", "trend_quad", "trend_res"]
    out += [f"rowpsd_b{i}" for i in range(4)]
    return out


class Aniso:
    def __init__(self, mask, dev):
        self.dev = dev
        self.shape = mask.shape
        self.midx = torch.as_tensor(np.flatnonzero(mask.ravel()), device=dev)
        m = torch.as_tensor(mask, device=dev, dtype=torch.float32)
        self.m = m
        ny, nx = mask.shape
        self.ok_r = m.sum(1) > 20
        self.ok_c = m.sum(0) > 20
        self.nr = int(self.ok_r.sum())
        x = torch.linspace(-1, 1, self.nr, device=dev)
        self.basis = torch.stack([torch.ones_like(x), x, 1.5 * x ** 2 - 0.5], 1)
        self.pinv = torch.linalg.pinv(self.basis)
        print(f"    {self.nr} usable rows, {int(self.ok_c.sum())} usable columns", flush=True)

    def grid(self, vec):
        B = vec.shape[0]
        img = torch.zeros(B, self.shape[0] * self.shape[1], device=self.dev)
        img[:, self.midx] = vec
        return img.view(B, *self.shape)

    @staticmethod
    def _bands(v, w):
        """v: (B, n) -> (B, n//w) means over consecutive bands of width w."""
        n = (v.shape[1] // w) * w
        return v[:, :n].reshape(v.shape[0], n // w, w).mean(2)

    @torch.no_grad()
    def __call__(self, vec, sig):
        img = self.grid(vec)
        mr = self.m.sum(1).clamp_min(1)
        rowmean = ((img * self.m[None]).sum(2) / mr[None])[:, self.ok_r] / sig
        rowvar = ((img ** 2 * self.m[None]).sum(2) / mr[None])[:, self.ok_r] / sig ** 2
        rowabs = ((img.abs() * self.m[None]).sum(2) / mr[None])[:, self.ok_r] / sig
        mc = self.m.sum(0).clamp_min(1)
        colmean = ((img * self.m[None]).sum(1) / mc[None])[:, self.ok_c] / sig
        cols = []
        for w in RW:
            b = self._bands(rowmean, w)
            cols += [b.abs().max(1).values, b.std(1),
                     b.max(1).values - b.min(1).values, b.min(1).values, b.max(1).values]
            bv = self._bands(rowvar, w)
            bvz = (bv - bv.mean(1, keepdim=True)) / bv.std(1, keepdim=True).clamp_min(1e-12)
            cols += [bvz.abs().max(1).values, bv.std(1)]
            ba = self._bands(rowabs, w)
            baz = (ba - ba.mean(1, keepdim=True)) / ba.std(1, keepdim=True).clamp_min(1e-12)
            cols.append(baz.abs().max(1).values)
        for w in CW:
            b = self._bands(colmean, w)
            cols += [b.abs().max(1).values, b.std(1), b.max(1).values - b.min(1).values]
        co = rowmean @ self.pinv.T
        res = rowmean - co @ self.basis.T
        cols += [co[:, 1], co[:, 2], res.std(1)]
        f = torch.fft.rfft(rowmean, dim=1)
        p = (f.real ** 2 + f.imag ** 2)
        nb = p.shape[1]
        edges = [1, max(2, nb // 32), max(3, nb // 8), max(4, nb // 2), nb]
        for i in range(4):
            cols.append(torch.log(p[:, edges[i]:edges[i + 1]].mean(1).clamp_min(1e-30)))
        return torch.stack(cols, 1).double().cpu().numpy()


def main():
    out_dir, best9 = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mask = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_mask.npy")
    an = Aniso(mask, dev)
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
    print(f"[*] device={dev}  sigma={SIG:.6f}  {D} anisotropy statistics", flush=True)
    TR = np.zeros((nc, ns, D))
    t0 = time.time()
    for c in range(nc):
        block = np.asarray(tr[c], dtype=np.float32)
        for s in range(0, ns, 64):
            v = torch.as_tensor(block[s:s + 64], device=dev)
            gn = torch.Generator(device=dev)
            gn.manual_seed(31337 + c * 131 + s)
            v = v + torch.randn(v.shape, generator=gn, device=dev) * NOISE_SIGMA
            TR[c, s:s + v.shape[0]] = an(v, SIG)
        if c % 20 == 0:
            print(f"    cosmo {c}/{nc}  {time.time()-t0:.0f}s", flush=True)
    np.save(os.path.join(out_dir, "an_train.npy"), TR)
    te = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy", mmap_mode="r")
    TE = np.zeros((te.shape[0], D))
    for s in range(0, te.shape[0], 64):
        v = torch.as_tensor(np.asarray(te[s:s + 64], dtype=np.float32), device=dev)
        TE[s:s + v.shape[0]] = an(v, SIG)
    np.save(os.path.join(out_dir, "an_test.npy"), TE)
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
        f = (xt > x.max()) | (xt < x.min())
        rep.append({"name": nm, "flagged": int(f.sum()), "p_ind": p, "exp_ind": p * 5389,
                    "exclusive": int((rank[f] >= 2956).sum()),
                    "exclusive_hi": int((rank[f] >= 3404).sum())})
    rep.sort(key=lambda r: -r["exclusive"])
    print(f"\n{'statistic':16s} {'flagged':>8s} {'exclusive':>10s} {'excl@.05':>9s} "
          f"{'p_ind':>10s} {'expInD':>8s} {'excl/InD':>9s}", flush=True)
    for r in rep[:30]:
        eff = r["exclusive"] / max(r["exp_ind"], 1e-9)
        print(f"{r['name']:16s} {r['flagged']:8d} {r['exclusive']:10d} {r['exclusive_hi']:9d} "
              f"{r['p_ind']:10.6f} {r['exp_ind']:8.2f} {eff:9.1f}", flush=True)
    json.dump({"sigma": SIG, "rows": rep}, open(os.path.join(out_dir, "anisoscreen.json"), "w"),
              indent=1)
    print(f"\n[*] THE BAR: ss:row32_absmax gave 41 exclusive at p_ind 1.65e-4 (0.89 expected InD), "
          f"i.e. 46 exclusives per expected false positive. Anything below that does not earn a "
          f"place in the union.", flush=True)


if __name__ == "__main__":
    main()
