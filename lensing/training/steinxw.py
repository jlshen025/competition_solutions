"""steinxw.py -- CROSS-SCALE quadratic Stein-witness features of a sigma-conditional score net (e615, 10-03) as a deployable
per-map function: one forward pass per map, no probes.

IDENTITY.  u = x / sigma; in distribution eps_hat(u) ~ E[n | u] and Gaussian Stein's identity gives E[n . g(u)] =
E[div g(u)] for any smooth witness g, so G = (eps_hat . g - div g) / P is centred in distribution.
WITNESS.  v_b = K_b u / s_b (K_0 = identity; K_s a symmetric periodic Gaussian smoothing of width s px; s_b = ||k_b||_2).
For outer smoothing a and scales (b, c):  g = coef * M K_a (v_b v_c),
    div g = coef * sum_j [ v_c(j) w_ab(j) / s_b + v_b(j) w_ac(j) / s_c ],   w_ab = M (*) (k_a o k_b).
COLUMNS (16, e615's order): sq_s (coef 0.5, a = b = c = s) for s in 0/1/2/4 · cf_bxc (coef 1, a = b, the finer scale) and
cc_bxc (coef 1, a = c, the coarser) for the 6 pairs b < c.  Columns 0..3 equal steinnlw's sq columns.
Gate 1: every quantity is a function of the one map; kernels depend only on the fixed survey mask and the grid.
"""
import numpy as np
import torch

import e389_msma as M
import steindeploy as SD

SIGS = (0.0, 1.0, 2.0, 4.0)
PAIRS = [(b, c) for b in range(4) for c in range(4) if b < c]


class XWStream(SD.SteinStream):
    def __init__(self, ckpts, mask, dev):
        super().__init__(ckpts, mask, dev, nprobe=1, delta=1e-2)    # nprobe/delta unused: no probes in this leg
        ny, nx = self.shape
        ky = torch.fft.fftfreq(ny, device=self.dev, dtype=torch.float64)[:, None]
        kx = torch.fft.fftfreq(nx, device=self.dev, dtype=torch.float64)[None, :]
        m = self.mask_t.double()
        self.k, self.Kh, self.s = [], [], []
        for sg in SIGS:
            if sg == 0.0:
                k = torch.zeros(ny, nx, device=self.dev, dtype=torch.float64)
                k[0, 0] = 1.0
                self.k.append(k)
                self.Kh.append(None)
                self.s.append(1.0)
                continue
            kh = torch.exp(-2.0 * np.pi ** 2 * sg ** 2 * (ky ** 2 + kx ** 2))
            k = torch.fft.ifft2(kh).real
            self.k.append(k)
            self.Kh.append(kh)
            self.s.append(float(torch.sqrt((k ** 2).sum())))
        fm = torch.fft.fft2(m)
        self.w = {}
        for a in range(4):
            for b in range(4):
                self.w[(a, b)] = torch.fft.ifft2(fm * torch.fft.fft2(self.k[a] * self.k[b])).real
        self.specs = [(j, j, j, 0.5) for j in range(4)] + [(b, b, c, 1.0) for b, c in PAIRS] + \
                     [(c, b, c, 1.0) for b, c in PAIRS]

    def conv(self, j, x):
        return x if self.Kh[j] is None else torch.fft.ifft2(torch.fft.fft2(x) * self.Kh[j]).real

    def gap_terms(self, ud, e):
        m = self.mask_t.double()
        v = [self.conv(j, ud) / self.s[j] for j in range(4)]
        cols = []
        for a, b, c, coef in self.specs:
            g = coef * m * self.conv(a, v[b] * v[c])
            div = coef * ((v[c] * self.w[(a, b)]).sum((1, 2)) / self.s[b] + (v[b] * self.w[(a, c)]).sum((1, 2)) / self.s[c])
            cols.append(((e * g).sum((1, 2)) - div) / self.P)
        return torch.stack(cols, 1)

    def feats(self, vecs, chunk=800):
        v = np.asarray(vecs)
        with SD._fp32():
            return np.concatenate([self._feats(v[i:i + chunk]) for i in range(0, len(v), chunk)])

    @torch.no_grad()
    def _feats(self, vecs):
        v = np.asarray(vecs, dtype=np.float32)
        n = len(v)
        pad = (-n) % SD.BATCH
        if pad:
            v = np.concatenate([v, np.repeat(v[:1], pad, 0)], 0)
        out = np.zeros((len(v), len(self.specs)))
        sig = M.SIGMA
        for i in range(0, len(v), SD.BATCH):
            x = M.to_img(v[i:i + SD.BATCH], self.midx, self.shape, self.dev) * self.mt
            u = x / sig
            ls = torch.full((u.shape[0],), float(np.log(sig)), device=self.dev)
            acc = np.zeros((u.shape[0], len(self.specs)))
            for mdl in self.models:
                e = (mdl(u, ls) * self.mt).double()[:, 0]
                acc += self.gap_terms(u.double()[:, 0], e).cpu().numpy()
            out[i:i + SD.BATCH] = acc / len(self.models)
        return out[:n]
