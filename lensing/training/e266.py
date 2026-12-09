"""e266.py -- the fourth hole: statistics that are INVARIANT to the noise level, and cross-scale
coherence of the extreme.

TWO THINGS THIS ATTACKS AT ONCE.

(1) THE MEASURED FRAGILITY.  E262 showed every shipped hinge rule is a threshold on an ABSOLUTE
statistic calibrated at the kit noise level, and that a 5% noise error makes the union fire on 3.5%
of in-distribution maps.  A RATIO of order statistics, or a count below a multiple of the map's OWN
spread, is unchanged when the whole field is rescaled -- so it keeps deep-tail sensitivity while
being nearly immune to the thing that breaks the current rules.  Nothing in the 344-feature bank is
scale-free: every bin edge is in units of a FIXED reference sigma.

(2) THE MECHANISM E244 ACTUALLY FOUND.  The anomaly is a COMPACT BLOB (23x20 px), not scattered
pixels -- yet every statistic in this project is computed independently per smoothing scale, so
nothing asks whether the deepest 1'-scale pixel is ALSO deep at 8'.  An unlucky noise spike is deep
at 1' and gone by 8'; a real structure survives.  That cross-scale question cannot be formed from
per-scale features however many of them you have, which is exactly the shape of the three holes
found so far.

Screened identically to E252/E256/E259 -- hull rule, honest split-half in-distribution rate,
exclusive detections against best9 -- plus, this time, the sigma x1.00/1.05/1.10 dose-response on
the kit's 90 different-seed Phase-1 fields, so a candidate is ranked on reach AND on the robustness
that E263 showed is worth 0.003 of reach for 100x less exposure.

GATE 1: hull bounds are TRAINING extremes; every statistic is a function of one map's own pixels.
"""
import json
import os
import sys
import time

import numpy as np
import torch

DATA = os.environ.get("LENSING_DATA_DIR", "data")
KIT = "starting_kit/input_data"
NOISE_SIGMA = 0.4 / np.sqrt(2 * 30 * 2.0**2)
SM = [1.0, 2.0, 4.0, 8.0, 16.0]
KQ = [1, 3, 10, 30, 100, 300]
RATIOS = [(1, 10), (1, 30), (1, 100), (3, 30), (3, 100), (10, 100), (10, 300), (30, 300)]
CUTS = [4.0, 4.5, 5.0, 6.0]
MULT = [1.00, 1.05, 1.10]
NDRAW = 100


def names():
    o = [f"rneg_{a}_{b}" for a, b in RATIOS] + [f"rpos_{a}_{b}" for a, b in RATIOS]
    o += [f"cneg_{c:g}" for c in CUTS] + [f"cpos_{c:g}" for c in CUTS]
    o += ["hill50_neg", "hill200_neg", "hill50_pos"]
    for s in SM[1:]:                    # order must match the append order in Feat.__call__
        o += [f"xs{int(s)}_atmin", f"xs{int(s)}_top10min"]
    o += [f"xs{int(s)}_atmax" for s in SM[1:]]
    o += ["coh_min_1_8", "coh_ratio_1_4", "selfstd_min", "selfstd_max"]
    return o


class Feat:
    def __init__(self, mask, dev):
        self.dev, self.shape = dev, mask.shape
        self.midx = torch.as_tensor(np.flatnonzero(mask.ravel()), device=dev)
        m = torch.as_tensor(mask, device=dev, dtype=torch.float32)
        px = 2.0 / 60.0 * np.pi / 180.0
        ny, nx = mask.shape
        ky = torch.fft.fftfreq(ny, d=px, device=dev) * 2 * np.pi
        kx = torch.fft.rfftfreq(nx, d=px, device=dev) * 2 * np.pi
        kk = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
        mf = torch.fft.rfft2(m[None])
        self.ker, self.msm, self.interior = {}, {}, {}
        for s in SM:
            g = torch.exp(-0.5 * ((s / 2.0) * px * kk) ** 2)
            self.ker[s] = g
            ms = torch.fft.irfft2(mf * g[None], s=self.shape)[0]
            self.msm[s] = ms.clamp_min(1e-6)
            self.interior[s] = ms > 0.95
        self.it1 = self.interior[SM[0]]
        self.nit = int(self.it1.sum())

    def grid(self, vec):
        img = torch.zeros(vec.shape[0], self.shape[0] * self.shape[1], device=self.dev)
        img[:, self.midx] = vec
        return img.view(vec.shape[0], *self.shape)

    @torch.no_grad()
    def __call__(self, vec):
        B = vec.shape[0]
        img = self.grid(vec)
        f = torch.fft.rfft2(img)
        sm, nu = {}, {}
        for s in SM:
            x = torch.fft.irfft2(f * self.ker[s][None], s=self.shape) / self.msm[s][None]
            sm[s] = x
            it = self.interior[s]
            v = x[:, it]
            nu[s] = (x - v.mean(1)[:, None, None]) / v.std(1).clamp_min(1e-12)[:, None, None]
        base = nu[SM[0]][:, self.it1]                        # self-standardised 1' field
        sneg, _ = torch.sort(base, 1)                        # ascending: most negative first
        spos = torch.flip(sneg, [1])
        qn = {k: sneg[:, k - 1] for k in KQ}
        qp = {k: spos[:, k - 1] for k in KQ}
        cols = []
        for a, b in RATIOS:
            cols.append(qn[a] / qn[b].clamp(max=-1e-6))
        for a, b in RATIOS:
            cols.append(qp[a] / qp[b].clamp(min=1e-6))
        for c in CUTS:
            cols.append(torch.log1p((base < -c).sum(1).float()))
        for c in CUTS:
            cols.append(torch.log1p((base > c).sum(1).float()))
        for k, side in ((50, "n"), (200, "n"), (50, "p")):
            v = sneg[:, :k].abs() if side == "n" else spos[:, :k]
            cols.append((torch.log(v.clamp_min(1e-12)) -
                         torch.log(v[:, -1].clamp_min(1e-12))[:, None]).mean(1))
        flat1 = nu[SM[0]].reshape(B, -1).clone()
        outside = ~self.it1.reshape(-1)[None].expand(B, -1)
        flat1[outside] = 1e30
        amin = flat1.argmin(1)
        top10 = flat1.topk(10, largest=False).indices
        flat1b = nu[SM[0]].reshape(B, -1).clone()
        flat1b[outside] = -1e30
        amax = flat1b.argmax(1)
        bi = torch.arange(B, device=self.dev)
        for s in SM[1:]:
            fs = nu[s].reshape(B, -1)
            cols.append(fs[bi, amin])
            cols.append(fs.gather(1, top10).mean(1))
        for s in SM[1:]:
            cols.append(nu[s].reshape(B, -1)[bi, amax])
        f8 = nu[SM[3]].reshape(B, -1)[bi, amin]
        f4 = nu[SM[2]].reshape(B, -1)[bi, amin]
        cols.append(f8 / qn[1].clamp(max=-1e-6))
        cols.append(f4 / qn[1].clamp(max=-1e-6))
        cols.append(qn[1])
        cols.append(qp[1])
        assert len(cols) == len(names()), (len(cols), len(names()))
        return torch.stack(cols, 1).double().cpu().numpy()


def main():
    out_dir, best9, root = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mask = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_mask.npy")
    ft = Feat(mask, dev)
    NM = names()
    D = len(NM)
    print(f"[*] {D} features, {ft.nit} interior pixels at 1'", flush=True)
    tr = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_kappa_newrealization.npy", mmap_mode="r")
    nc, ns, _ = tr.shape
    TR = np.zeros((nc, ns, D))
    t0 = time.time()
    for c in range(nc):
        blk = np.asarray(tr[c], dtype=np.float32)
        for s in range(0, ns, 32):
            v = torch.as_tensor(blk[s:s + 32], device=dev)
            g = torch.Generator(device=dev)
            g.manual_seed(31337 + c * 131 + s)
            TR[c, s:s + v.shape[0]] = ft(v + torch.randn(v.shape, generator=g, device=dev)
                                         * NOISE_SIGMA)
        if c % 20 == 0:
            print(f"    cosmo {c}/{nc}  {time.time()-t0:.0f}s", flush=True)
    te = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy", mmap_mode="r")
    TE = np.zeros((te.shape[0], D))
    for s in range(0, te.shape[0], 32):
        TE[s:s + 32] = ft(torch.as_tensor(np.asarray(te[s:s + 32], dtype=np.float32), device=dev))
    np.save(os.path.join(out_dir, "sf_train.npy"), TR)
    np.save(os.path.join(out_dir, "sf_test.npy"), TE)
    json.dump({"names": NM}, open(os.path.join(out_dir, "selffeat.json"), "w"), indent=1)
    print(f"[+] train {TR.shape}  test {TE.shape}", flush=True)

    c90 = np.load(os.path.join(root, KIT, "sampled_WIDE12H_bin2_2arcmin_kappa.npy")
                  ).astype(np.float32).reshape(-1, 132019)
    V = torch.as_tensor(c90, device=dev)
    P1 = {}
    for m in MULT:
        g = torch.Generator(device=dev)
        g.manual_seed(7)
        P1[m] = np.concatenate([ft(V + torch.randn(V.shape, generator=g, device=dev)
                                   * (NOISE_SIGMA * m)) for _ in range(NDRAW)], 0)
        np.save(os.path.join(out_dir, f"sf_p1_m{int(round(m*100))}.npy"), P1[m])
    fid = np.tile(np.arange(len(c90)), NDRAW)
    print(f"[+] Phase-1 {P1[1.0].shape} per multiplier from {len(c90)} fields", flush=True)

    A = TR.reshape(nc * ns, D)
    rc = np.repeat(np.arange(nc), ns)
    b = np.asarray(json.load(open(best9))["ood_scores"], float)
    rank = np.empty(len(b), int)
    rank[np.argsort(-b)] = np.arange(len(b))
    rng = np.random.default_rng(4242)
    CELLS = []
    for _ in range(5):
        m1 = np.isin(rc, rng.permutation(nc)[:nc // 2])
        for fm, em in ((m1, ~m1), (~m1, m1)):
            CELLS.append((A[fm].max(0), A[fm].min(0), A[em]))
    rep = []
    for j in range(D):
        if not np.isfinite(A[:, j]).all() or A[:, j].std() < 1e-30:
            continue
        for s in (+1, -1):
            hi, lo = A[:, j].max(), A[:, j].min()
            f = (TE[:, j] > hi) if s > 0 else (TE[:, j] < lo)
            if f.sum() == 0:
                continue
            p = float(np.mean([((E[:, j] > H[j]) if s > 0 else (E[:, j] < L[j])).mean()
                               for H, L, E in CELLS]))
            r = {"name": NM[j], "side": s, "flagged": int(f.sum()),
                 "excl": int((rank[f] >= 2956).sum()),
                 "excl_hi": int((rank[f] >= 3404).sum()), "p_ind": p}
            for m in MULT:
                u = (P1[m][:, j] > hi) if s > 0 else (P1[m][:, j] < lo)
                r[f"p1_{int(round(m*100))}"] = int(u.sum())
                r[f"fld_{int(round(m*100))}"] = int(len(set(fid[u].tolist())))
            rep.append(r)
    rep.sort(key=lambda r: -r["excl"])
    print(f"\n{'statistic':20s} {'side':>4s} {'flagged':>8s} {'excl':>5s} {'exc@.05':>8s} "
          f"{'p_ind':>10s} {'excl/InD':>9s} {'P1x1.0':>7s} {'P1x1.05':>8s} {'P1x1.1':>7s}",
          flush=True)
    for r in rep[:30]:
        print(f"{r['name']:20s} {r['side']:+4d} {r['flagged']:8d} {r['excl']:5d} "
              f"{r['excl_hi']:8d} {r['p_ind']:10.6f} "
              f"{r['excl']/max(r['p_ind']*5389,1e-9):9.1f} {r['p1_100']:7d} {r['p1_105']:8d} "
              f"{r['p1_110']:7d}", flush=True)
    json.dump({"rows": rep}, open(os.path.join(out_dir, "e266.json"), "w"), indent=1)
    print(f"\n[*] THE BAR: E263's robust union gives net +0.01350 at honest p_ind 3.64e-4 with "
          f"0 Phase-1 triggers at sigma x1.05. A scale-free rule EARNS ITS PLACE only if it adds "
          f"exclusives AND keeps p1_105 at 0 -- that combination is what no absolute-threshold rule "
          f"in this project has managed.", flush=True)


if __name__ == "__main__":
    main()
