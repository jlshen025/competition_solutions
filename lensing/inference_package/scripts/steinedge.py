"""steinedge.py -- Stein gaps split by DISTANCE TO THE MASK EDGE, as a deployable per-map function (e575, 09-27).

WHY.  E602 put net disagreement at ~1% of the Z null sd and E654 put the power-spectrum-driven part at ~24%, so most
of the Stein null width is neither net idiosyncrasy nor chi-square noise power.  A denoiser has the least context next
to a mask edge (holes, strip boundary), so its self-consistency error -- and the per-pixel spread of
z_i = eps_i^2 - J_ii -- should be largest there, while the departure a homogeneous physical OoD imprints is the same
per pixel everywhere.  If so, splitting Z by edge distance and letting a pooled Mahalanobis weight the bins by their
null covariance raises S/N: the geometry of the NET'S error, not a localisation of the signal (exc_bot, E548, split
by field value and lost).

STATISTIC.  Same CPU-seeded Rademacher probes r, same central finite difference W = (eps(u + d r) - eps(u - d r))/2d,
same member mean as steindeploy/steinband:  Z_e = (sum_{i in e} eps_i^2 - mean_r sum_{i in e} r_i W_i) / P over edge
bins e of the city-block distance to the nearest UNMASKED pixel (canvas outside = unmasked), computed by iterative
4-neighbour erosion in numpy (no scipy in the bundle).  Z_tot = sum_e Z_e is bit-for-bit the steindeploy quantity up to
summation order.  Gate 1: every quantity is a function of the one map; bins depend only on the fixed survey mask.
"""
import numpy as np
import torch

import e389_msma as M
import steindeploy as SD

EDGES = (1, 2, 4, 8, 16)            # bins: d==1 · 2-3 · 4-7 · 8-15 · >=16 (d = erosion step that removes the pixel)
NE = len(EDGES)


def edge_distance(mask):
    """City-block distance (>=1) of each masked pixel to the nearest unmasked pixel; 0 outside the mask."""
    m = np.pad(np.asarray(mask, dtype=bool), 1, constant_values=False)
    d = np.zeros(m.shape, dtype=np.int64)
    cur = m.copy()
    t = 0
    while cur.any():
        t += 1
        nxt = cur.copy()
        nxt[1:-1, 1:-1] &= cur[:-2, 1:-1] & cur[2:, 1:-1] & cur[1:-1, :-2] & cur[1:-1, 2:]
        nxt[0, :] = nxt[-1, :] = False
        nxt[:, 0] = nxt[:, -1] = False
        d[cur & ~nxt] = t
        cur = nxt
    return d[1:-1, 1:-1]


def edge_index(mask, edges=EDGES):
    d = edge_distance(mask)
    idx = np.searchsorted(np.asarray(edges), d.reshape(-1), side="right") - 1
    idx[d.reshape(-1) == 0] = 0                           # unmasked pixels carry zero weight anyway (masked e, r)
    return idx.astype(np.int64), d


class SteinEdgeStream(SD.SteinStream):
    def __init__(self, ckpts, mask, dev, nprobe=6, delta=1e-2, edges=EDGES):
        super().__init__(ckpts, mask, dev, nprobe=nprobe, delta=delta)
        assert tuple(edges)[0] == 1 and list(edges) == sorted(edges), edges
        self.edges = tuple(int(e) for e in edges)
        self.ne = len(self.edges)
        eidx, _ = edge_index(mask, self.edges)
        self.eidx = torch.as_tensor(eidx, device=self.dev)

    def _binsum(self, q):
        b = q.shape[0]
        out = torch.zeros(b, self.ne, device=q.device, dtype=q.dtype)
        out.scatter_add_(1, self.eidx[None].expand(b, -1), q.reshape(b, -1))
        return out

    def z_edges(self, vecs):
        with SD._fp32():
            return self._z_edges(vecs)

    @torch.no_grad()
    def _z_edges(self, vecs):
        """(N, P) masked vectors -> (n_members, N, 1 + ne): col 0 = Z_tot, cols 1.. = Z_e."""
        v = np.asarray(vecs, dtype=np.float32)
        n = len(v)
        pad = (-n) % SD.BATCH
        if pad:
            v = np.concatenate([v, np.repeat(v[:1], pad, 0)], 0)
        seeds = [M.map_seed(v[b]) for b in range(len(v))]
        sig = M.SIGMA
        out = np.empty((len(self.models), len(v), 1 + self.ne))
        for i in range(0, len(v), SD.BATCH):
            x = M.to_img(v[i:i + SD.BATCH], self.midx, self.shape, self.dev) * self.mt
            u = x / sig
            ls = torch.full((u.shape[0],), float(np.log(sig)), device=self.dev)
            rs = [torch.stack([SD._probe(seeds[i + b], p, u.shape[1:]) for b in range(u.shape[0])]).to(self.dev)
                  * self.mt for p in range(self.nprobe)]
            for k, mdl in enumerate(self.models):
                e = mdl(u, ls) * self.mt
                norm = (e.double() ** 2).sum((1, 2, 3))
                norm_e = self._binsum(e.double()[:, 0] ** 2)
                div = torch.zeros_like(norm)
                div_e = torch.zeros_like(norm_e)
                for r in rs:
                    ep = mdl(u + self.delta * r, ls) * self.mt
                    em = mdl(u - self.delta * r, ls) * self.mt
                    q = r.double() * (ep.double() - em.double())
                    div += q.sum((1, 2, 3)) / (2.0 * self.delta)
                    div_e += self._binsum(q[:, 0]) / (2.0 * self.delta)
                z = (norm - div / self.nprobe) / self.P
                ze = (norm_e - div_e / self.nprobe) / self.P
                out[k, i:i + SD.BATCH, 0] = z.cpu().numpy()
                out[k, i:i + SD.BATCH, 1:] = ze.cpu().numpy()
        return out[:, :n]
