"""steinband.py -- per-Fourier-band Stein gaps (zb1, E549/E556) as a deployable per-map function.

Extends `steindeploy.SteinStream` (untouched: its gated zglob path stays bit-exact).  For each map and member,
at the data's own noise level, with the SAME CPU-seeded Rademacher probes r and the SAME central finite
difference W = (eps(u + d r) - eps(u - d r)) / 2d  (= J r) as steindeploy:
    Z_tot = (||eps_hat||^2 - mean_r r.W) / P                      -- bit-identical to SteinStream._z_members
    Z_b   = (sum_{k in b} |E_k|^2 - mean_r sum_{k in b} Re(conj(R_k) W_k)) / (N P),  b = 6 |k| annuli
(Parseval split of the same two terms; E/R/W = fft2 of eps_hat / r / W in float64).  E[r' P_b J r] = tr(P_b J)
= E[r' P_b J' r], so the JVP band split estimates the same quantity as the screen's VJP split (e510).
Band index from numpy float64 on the CPU (device-independent assignment of edge modes).
STREAM (spec "band" block, all frozen TRAINING constants):  zglob = |Zbar_tot - mu| / sd,
    zb1 = || (Zbar_b - band_mean) @ band_L ||_2  (pooled Mahalanobis, L = chol(inv(cov)) over 16,160 maps),
    stein = share * w_zg * zglob + (1 - share) * w_b1 * zb1.
Gate 1: every quantity is a function of the one map; nothing is fitted on evaluation maps.
"""
import numpy as np
import torch

import e389_msma as M
import steindeploy as SD

KEDGES = (0.03, 0.06, 0.12, 0.2, 0.3)
NB = len(KEDGES) + 1


def band_index(ny, nx):
    ky = np.fft.fftfreq(ny, d=1.0)[:, None]
    kx = np.fft.fftfreq(nx, d=1.0)[None, :]
    kr = np.sqrt(ky ** 2 + kx ** 2)
    idx = np.zeros(kr.shape, dtype=np.int64)
    for e in KEDGES:
        idx += (kr >= e).astype(np.int64)
    return idx.reshape(-1)


def _bandsum(q, bidx):
    b = q.shape[0]
    out = torch.zeros(b, NB, device=q.device, dtype=q.dtype)
    out.scatter_add_(1, bidx[None].expand(b, -1), q.reshape(b, -1))
    return out


class SteinBandStream(SD.SteinStream):
    def __init__(self, ckpts, mask, dev, nprobe=2, delta=1e-2, spec=None):
        mu = sd = None
        if spec is not None:
            mu, sd = float(spec["mu"]), float(spec["sd"])
        super().__init__(ckpts, mask, dev, nprobe=nprobe, delta=delta, mu=mu, sd=sd)
        self.bidx = torch.as_tensor(band_index(*self.shape), device=self.dev)
        self.N = float(self.shape[0] * self.shape[1])
        self.spec = spec

    def z_bands(self, vecs):
        with SD._fp32():
            return self._z_bands(vecs)

    @torch.no_grad()
    def _z_bands(self, vecs):
        """(N, P) masked vectors -> (n_members, N, 1 + NB): col 0 = Z_tot, cols 1.. = Z_b."""
        v = np.asarray(vecs, dtype=np.float32)
        n = len(v)
        pad = (-n) % SD.BATCH
        if pad:
            v = np.concatenate([v, np.repeat(v[:1], pad, 0)], 0)
        seeds = [M.map_seed(v[b]) for b in range(len(v))]
        sig = M.SIGMA
        out = np.empty((len(self.models), len(v), 1 + NB))
        for i in range(0, len(v), SD.BATCH):
            x = M.to_img(v[i:i + SD.BATCH], self.midx, self.shape, self.dev) * self.mt
            u = x / sig
            ls = torch.full((u.shape[0],), float(np.log(sig)), device=self.dev)
            rs = [torch.stack([SD._probe(seeds[i + b], p, u.shape[1:]) for b in range(u.shape[0])]).to(self.dev)
                  * self.mt for p in range(self.nprobe)]
            rks = [torch.fft.fft2(r.double()[:, 0]) for r in rs]
            for k, mdl in enumerate(self.models):
                e = mdl(u, ls) * self.mt
                norm = (e.double() ** 2).sum((1, 2, 3))
                E = torch.fft.fft2(e.double()[:, 0])
                norm_b = _bandsum(E.real ** 2 + E.imag ** 2, self.bidx) / self.N
                div = torch.zeros_like(norm)
                div_b = torch.zeros_like(norm_b)
                for r, Rk in zip(rs, rks):
                    ep = mdl(u + self.delta * r, ls) * self.mt
                    em = mdl(u - self.delta * r, ls) * self.mt
                    div += (r.double() * (ep.double() - em.double())).sum((1, 2, 3)) / (2.0 * self.delta)
                    Wk = torch.fft.fft2((ep.double() - em.double())[:, 0] / (2.0 * self.delta))
                    div_b += _bandsum((Rk.conj() * Wk).real, self.bidx) / self.N
                z = (norm - div / self.nprobe) / self.P
                zb = (norm_b - div_b / self.nprobe) / self.P
                out[k, i:i + SD.BATCH, 0] = z.cpu().numpy()
                out[k, i:i + SD.BATCH, 1:] = zb.cpu().numpy()
        return out[:, :n]

    def zbar_bands(self, vecs, chunk=800):
        assert chunk % SD.BATCH == 0
        v = np.asarray(vecs)
        return np.concatenate([self.z_bands(v[i:i + chunk]).mean(0) for i in range(0, len(v), chunk)])

    @staticmethod
    def stat_from(zb, spec):
        """(N, 1 + NB) member-mean features -> (zglob, zb1, weighted mix) with the spec's frozen constants."""
        b = spec["band"]
        zg = np.abs(zb[:, 0] - float(spec["mu"])) / float(spec["sd"])
        y = (zb[:, 1:] - np.asarray(b["band_mean"], dtype=np.float64)) @ np.asarray(b["band_L"], dtype=np.float64)
        z1 = np.sqrt((y ** 2).sum(1))
        s = float(b["share"])
        return zg, z1, s * float(b["w_zg"]) * zg + (1.0 - s) * float(b["w_b1"]) * z1

    def score(self, vecs):
        assert self.spec is not None and "band" in self.spec, "a band spec is required"
        return self.stat_from(self.zbar_bands(vecs), self.spec)[2]
