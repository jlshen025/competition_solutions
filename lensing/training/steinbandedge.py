"""steinbandedge.py -- the Stein band readout PLUS the mask-edge-distance readout (e575/e580) in ONE network pass, as a
deployable per-map function (09-28).

Server reads (exact same-base vs 945632, spe20 net): edge-bin Mahalanobis zedge mixed into the band readout paid
+0.0019 (BE, zglob dropped) and +0.0038 (B3, thirds).  steinedge.SteinEdgeStream and steinband.SteinBandStream run the
SAME network evaluations (same CPU-seeded Rademacher probes, same central finite difference, same fixed batch shape);
this class computes both reductions from those shared evaluations, so the band columns are the SteinBandStream columns
and the edge columns are the SteinEdgeStream columns (identical float64 ops on identical tensors), at the cost of one
pass.  Features: col 0 = Z_tot · cols 1..NB = band Z_b · cols NB+1.. = edge Z_e.
STREAM (spec "band" + "edge" blocks, all frozen TRAINING constants):
    zglob = |Z_tot - mu| / sd,  zb1 = ||(Z_b - band_mean) @ band_L||,  zedge = ||(Z_e - edge_mean) @ edge_L||,
    stein = c * (a_g * w_zg * zglob + a_b * w_b1 * zb1 + a_e * w_e * zedge).
Gate 1: every quantity is a function of the one map; bins depend only on the fixed survey mask and the FFT grid.
"""
import numpy as np
import torch

import e389_msma as M
import steinband as SB
import steindeploy as SD
import steinedge as SE


class SteinBandEdgeStream(SB.SteinBandStream):
    def __init__(self, ckpts, mask, dev, nprobe=2, delta=1e-2, spec=None):
        super().__init__(ckpts, mask, dev, nprobe=nprobe, delta=delta, spec=spec)
        edges = tuple(int(e) for e in (spec["edge"]["edges"] if spec is not None else SE.EDGES))
        assert edges[0] == 1 and list(edges) == sorted(edges), edges
        self.edges = edges
        self.ne = len(edges)
        eidx, _ = SE.edge_index(mask, edges)
        self.eidx = torch.as_tensor(eidx, device=self.dev)

    def _binsum(self, q):
        b = q.shape[0]
        out = torch.zeros(b, self.ne, device=q.device, dtype=q.dtype)
        out.scatter_add_(1, self.eidx[None].expand(b, -1), q.reshape(b, -1))
        return out

    @torch.no_grad()
    def _z_bands(self, vecs):
        """(N, P) masked vectors -> (n_members, N, 1 + NB + NE): Z_tot · band Z_b · edge Z_e."""
        v = np.asarray(vecs, dtype=np.float32)
        n = len(v)
        pad = (-n) % SD.BATCH
        if pad:
            v = np.concatenate([v, np.repeat(v[:1], pad, 0)], 0)
        seeds = [M.map_seed(v[b]) for b in range(len(v))]
        sig = M.SIGMA
        nb = SB.NB
        out = np.empty((len(self.models), len(v), 1 + nb + self.ne))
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
                norm_b = SB._bandsum(E.real ** 2 + E.imag ** 2, self.bidx) / self.N
                norm_e = self._binsum(e.double()[:, 0] ** 2)
                div = torch.zeros_like(norm)
                div_b = torch.zeros_like(norm_b)
                div_e = torch.zeros_like(norm_e)
                for r, Rk in zip(rs, rks):
                    ep = mdl(u + self.delta * r, ls) * self.mt
                    em = mdl(u - self.delta * r, ls) * self.mt
                    div += (r.double() * (ep.double() - em.double())).sum((1, 2, 3)) / (2.0 * self.delta)
                    Wk = torch.fft.fft2((ep.double() - em.double())[:, 0] / (2.0 * self.delta))
                    div_b += SB._bandsum((Rk.conj() * Wk).real, self.bidx) / self.N
                    q = r.double() * (ep.double() - em.double())
                    div_e += self._binsum(q[:, 0]) / (2.0 * self.delta)
                z = (norm - div / self.nprobe) / self.P
                zb = (norm_b - div_b / self.nprobe) / self.P
                ze = (norm_e - div_e / self.nprobe) / self.P
                out[k, i:i + SD.BATCH, 0] = z.cpu().numpy()
                out[k, i:i + SD.BATCH, 1:1 + nb] = zb.cpu().numpy()
                out[k, i:i + SD.BATCH, 1 + nb:] = ze.cpu().numpy()
        return out[:, :n]

    @staticmethod
    def stat_from(zbe, spec):
        """(N, 1 + NB + NE) member-mean features -> (zglob, zb1, zedge, weighted mix), frozen spec constants."""
        nb = SB.NB
        zg, z1, _ = SB.SteinBandStream.stat_from(zbe[:, :1 + nb], spec)
        ed = spec["edge"]
        y = (zbe[:, 1 + nb:] - np.asarray(ed["edge_mean"], dtype=np.float64)) @ np.asarray(ed["edge_L"],
                                                                                             dtype=np.float64)
        ze = np.sqrt((y ** 2).sum(1))
        a_g, a_b, a_e = (float(x) for x in ed["a"])
        b = spec["band"]
        mix = float(ed["c"]) * (a_g * float(b["w_zg"]) * zg + a_b * float(b["w_b1"]) * z1 + a_e * float(ed["w_e"]) * ze)
        return zg, z1, ze, mix

    def score(self, vecs):
        assert self.spec is not None and "band" in self.spec and "edge" in self.spec, "a band+edge spec is required"
        return self.stat_from(self.zbar_bands(vecs), self.spec)[3]
