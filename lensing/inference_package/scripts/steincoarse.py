"""steincoarse.py -- the COARSE-GRAINED Stein gap (e700/e701, 10-06) as a deployable per-map function.

STATISTIC.  Average every F x F block of the map whose F*F pixels all lie in the survey mask (the others are dropped);
the survey noise stays exactly white Gaussian with sigma/F per coarse pixel.  A score network trained on such coarse
maps at that noise (e700 train mode; checkpoint keys factor, sigma_c) predicts the noise eps_hat(u), u = x_c/(sigma/F),
and the per-map Stein/SURE gap is
        Z = (||eps_hat||^2 - tr J) / P_c,     J = d eps_hat / d u,
with tr J by Hutchinson (Rademacher probes from a CPU generator seeded by the map's OWN bytes, steindeploy._probe) and a
central finite difference of two forward passes (no autograd).  The stream is |Z - mu| / sd with (mu, sd) frozen from
TRAINING maps (stein spec, kind "cs").
DETERMINISM.  fp32 convolutions (steindeploy._fp32), batches padded to BATCH_C by repeating row 0, probes independent of
batch/order: the column equals e700's research column bit for bit (asserted by the spec builder's gate).
Gate 1: every quantity is a function of the one map; nothing is fitted on evaluation maps.
"""
import numpy as np
import torch
import torch.nn.functional as Fn

import e389_msma as M
import steindeploy as SD

BATCH_C = 32


class CoarseSteinStream:
    def __init__(self, ckpt, mask, dev, nprobe=6, delta=1e-2):
        sd_ = torch.load(ckpt, map_location=dev, weights_only=False)
        self.f, self.dev = int(sd_["factor"]), dev
        self.nprobe, self.delta = int(nprobe), float(delta)
        mask = np.asarray(mask).astype(bool)
        ny, nx = mask.shape
        assert ny % self.f == 0 and nx % self.f == 0, (ny, nx, self.f)
        self.fshape = (ny, nx)
        self.midx = torch.as_tensor(np.flatnonzero(mask.reshape(-1)), device=dev)
        m = torch.as_tensor(mask.astype(np.float32), device=dev)[None, None]
        self.cmask = (Fn.avg_pool2d(m, self.f) > 1.0 - 1e-6).to(torch.float32)
        self.P = float(self.cmask.sum())
        self.sigma = M.SIGMA / self.f
        assert abs(float(sd_["sigma_c"]) - self.sigma) < 1e-12, (sd_["sigma_c"], self.sigma)
        self.model = M.ScoreNet(width=int(sd_["width"]), norm=sd_.get("norm", "group"),
                                depth=int(sd_.get("depth", 1))).to(dev)
        self.model.load_state_dict(sd_["model"])
        self.model.eval()

    def images(self, vecs):
        x = M.to_img(np.asarray(vecs, dtype=np.float32), self.midx, self.fshape, self.dev)
        return Fn.avg_pool2d(x, self.f) * self.cmask

    def z(self, vecs, chunk=800):
        v = np.asarray(vecs)
        with SD._fp32():
            return np.concatenate([self._z(v[i:i + chunk]) for i in range(0, len(v), chunk)])

    @torch.no_grad()
    def _z(self, vecs):
        v = np.asarray(vecs, dtype=np.float32)
        n = len(v)
        pad = (-n) % BATCH_C
        if pad:
            v = np.concatenate([v, np.repeat(v[:1], pad, 0)], 0)
        seeds = [M.map_seed(v[b]) for b in range(len(v))]
        mt = self.cmask
        out = np.zeros(len(v))
        for i in range(0, len(v), BATCH_C):
            u = self.images(v[i:i + BATCH_C]) / self.sigma
            ls = torch.full((u.shape[0],), float(np.log(self.sigma)), device=self.dev)
            e = (self.model(u, ls) * mt).double()
            norm = (e ** 2).sum((1, 2, 3))
            div = torch.zeros_like(norm)
            for p in range(self.nprobe):
                r = torch.stack([SD._probe(seeds[i + b], p, u.shape[1:]) for b in range(u.shape[0])]).to(self.dev) * mt
                ep = self.model(u + self.delta * r, ls) * mt
                em = self.model(u - self.delta * r, ls) * mt
                div += (r.double() * (ep.double() - em.double())).sum((1, 2, 3)) / (2.0 * self.delta)
            div = div / self.nprobe
            out[i:i + BATCH_C] = ((norm - div) / self.P).cpu().numpy()
        return out[:n]
