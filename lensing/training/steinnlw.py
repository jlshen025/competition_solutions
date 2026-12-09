"""steinnlw.py -- NONLINEAR Stein-witness features of a sigma-conditional score net (e598, 10-02) as a deployable per-map
function: one forward pass per map, no probes.

IDENTITY.  u = x / sigma (unit-variance noise n in u); in distribution eps_hat(u) ~ E[n | u], and Gaussian Stein's
identity gives E[n . g(u)] = E[div g(u)] for ANY smooth witness g, so the gap  G = (eps_hat . g - div g) / P  is centred
in distribution.  Witness g(u) = M K phi(K u / s_K): K a symmetric periodic Gaussian smoothing of width sig_K px
(sig_K = 0: identity), s_K = ||k||_2, so  div g = sum_j phi'(v_j / s_K) / s_K * w_j,  v = K u,  w = (k o k) * M.
phi: lin t · sq t^2/2 · cube t^3/3 · tanh t.  Columns are returned in (phi, sig) order of the requested lists, each
computed exactly as e598's NLWStream computes that column (bit-identical arithmetic per column).
Gate 1: every quantity is a function of the one map; kernels depend only on the fixed survey mask and the grid.
"""
import numpy as np
import torch

import e389_msma as M
import steindeploy as SD


def phi(name, t):
    if name == "lin":
        return t, torch.ones_like(t)
    if name == "sq":
        return 0.5 * t * t, t
    if name == "cube":
        return t * t * t / 3.0, t * t
    assert name == "tanh", name
    th = torch.tanh(t)
    return th, 1.0 - th * th


class NLWStream(SD.SteinStream):
    def __init__(self, ckpts, mask, dev, phis=("sq",), sigs=(0.0, 1.0, 2.0, 4.0)):
        super().__init__(ckpts, mask, dev, nprobe=1, delta=1e-2)    # nprobe/delta unused: no probes in this leg
        self.phis, self.sigs = tuple(phis), tuple(float(s) for s in sigs)
        ny, nx = self.shape
        ky = torch.fft.fftfreq(ny, device=self.dev, dtype=torch.float64)[:, None]
        kx = torch.fft.fftfreq(nx, device=self.dev, dtype=torch.float64)[None, :]
        m = self.mask_t.double()
        self.Kh, self.s, self.w = [], [], []
        for sg in self.sigs:
            if sg == 0.0:
                self.Kh.append(None)
                self.s.append(1.0)
                self.w.append(m)
                continue
            kh = torch.exp(-2.0 * np.pi ** 2 * sg ** 2 * (ky ** 2 + kx ** 2))
            k = torch.fft.ifft2(kh).real
            self.Kh.append(kh)
            self.s.append(float(torch.sqrt((k ** 2).sum())))
            self.w.append(torch.fft.ifft2(torch.fft.fft2(m) * torch.fft.fft2(k ** 2)).real)

    def conv(self, j, x):
        return x if self.Kh[j] is None else torch.fft.ifft2(torch.fft.fft2(x) * self.Kh[j]).real

    def gap_terms(self, ud, e):
        m = self.mask_t.double()
        cols = []
        for pn in self.phis:
            for j in range(len(self.sigs)):
                v = self.conv(j, ud)
                f, fp = phi(pn, v / self.s[j])
                g = m * self.conv(j, f)
                div = (fp / self.s[j] * self.w[j]).sum((1, 2))
                cols.append(((e * g).sum((1, 2)) - div) / self.P)
        return torch.stack(cols, 1)

    def feats(self, vecs, chunk=800):
        assert chunk % SD.BATCH == 0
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
        ncol = len(self.phis) * len(self.sigs)
        out = np.zeros((len(v), ncol))
        sig = M.SIGMA
        for i in range(0, len(v), SD.BATCH):
            x = M.to_img(v[i:i + SD.BATCH], self.midx, self.shape, self.dev) * self.mt
            u = x / sig
            ls = torch.full((u.shape[0],), float(np.log(sig)), device=self.dev)
            acc = np.zeros((u.shape[0], ncol))
            for mdl in self.models:
                e = (mdl(u, ls) * self.mt).double()[:, 0]
                acc += self.gap_terms(u.double()[:, 0], e).cpu().numpy()
            out[i:i + SD.BATCH] = acc / len(self.models)
        return out[:n]
