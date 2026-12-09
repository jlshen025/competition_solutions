"""steindeploy.py -- the Stein/SURE self-consistency stream (E531) as a deployable per-map function.

STATISTIC.  For a sigma-conditional noise predictor eps_hat(u), u = x / sigma at the data's OWN noise
level (sigma = the kit's 0.025820, no added noise), Stein's lemma gives E[||eps_hat||^2] = E[tr J] on
in-distribution maps (J = d eps_hat / d u).  Per member k:  Z_k = (||eps_hat||^2 - tr J) / P  over the
P masked pixels; members are averaged (Zbar), and the stream is the GLOBAL two-sided deviation
        stat = |Zbar - mu| / sd,
with (mu, sd) FROZEN constants from TRAINING maps run through this same code (the spec file).

DETERMINISM / PORTABILITY (the three traps E439/E505 measured):
  * tr J by Hutchinson with Rademacher probes r drawn from a CPU torch.Generator seeded by the map's
    OWN bytes (e389_msma.map_seed) -- identical probes on CPU and GPU, independent of batch/order.
  * r.J r by a CENTRAL FINITE DIFFERENCE of two FORWARD passes, r.(eps(u + d r) - eps(u - d r)) / 2d:
    no autograd, so no nondeterministic backward kernel (upsample-nearest backward uses atomics and
    only WARNS under detmode's warn_only) -- the leg re-runs bit-exactly like the forward-only legs.
  * batches are padded to BATCH by repeating row 0 (a partial batch moves cuDNN's algorithm, E297).
Gate 1: every quantity is a function of the one map; nothing is fitted on evaluation maps.
"""
import contextlib
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e389_msma as M                                                # noqa: E402

BATCH = 8


@contextlib.contextmanager
def _fp32():
    """True-fp32 convolutions for this leg, restoring the caller's flags after.

    cuDNN defaults to TF32 convolutions on Ampere+ GPUs (10-bit mantissa, ~1e-3 relative).  The FD
    divergence divides a forward-pass DIFFERENCE by 2*delta = 0.02, amplifying that rounding ~50x:
    E518 measured the leg at scale-rel 8.5e-4 / rank rho 0.99996 against the fp32 screen when the
    bundle left TF32 on.  The CPU path is fp32 already, so this also makes GPU == CPU arithmetic class.
    """
    c, m = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = c, m


def _probe(seed, p, shape):
    g = torch.Generator()                                            # CPU: same stream on any device
    g.manual_seed(int(seed) + 104729 * (p + 1))
    return torch.randint(0, 2, shape, generator=g).to(torch.float32) * 2.0 - 1.0


class SteinStream:
    def __init__(self, ckpts, mask, dev, nprobe=4, delta=1e-2, mu=None, sd=None):
        assert ckpts, "a Stein stream needs at least one score net"
        self.dev, self.nprobe, self.delta = dev, int(nprobe), float(delta)
        self.mu, self.sd = mu, sd
        mask = np.asarray(mask).astype(bool)
        self.shape = mask.shape
        self.mask_t = torch.as_tensor(mask, device=dev)
        self.mt = self.mask_t[None, None].to(torch.float32)
        self.midx = torch.as_tensor(np.flatnonzero(mask.reshape(-1)), device=dev)
        self.P = float(mask.sum())
        self.models = []
        for c in ckpts:
            sd_ = torch.load(c, map_location=dev, weights_only=False)
            m = M.ScoreNet(width=int(sd_["width"]), norm=sd_.get("norm", "group"),
                           depth=int(sd_.get("depth", 1))).to(dev)
            m.load_state_dict(sd_["model"])
            m.eval()
            self.models.append(m)

    def z_members(self, vecs):
        with _fp32():
            return self._z_members(vecs)

    @torch.no_grad()
    def _z_members(self, vecs):
        """(N, P) masked vectors -> (n_members, N) signed Z_k (per pixel)."""
        v = np.asarray(vecs, dtype=np.float32)
        n = len(v)
        pad = (-n) % BATCH
        if pad:
            v = np.concatenate([v, np.repeat(v[:1], pad, 0)], 0)
        seeds = [M.map_seed(v[b]) for b in range(len(v))]
        sig = M.SIGMA
        out = np.empty((len(self.models), len(v)))
        for i in range(0, len(v), BATCH):
            x = M.to_img(v[i:i + BATCH], self.midx, self.shape, self.dev) * self.mt
            u = x / sig
            ls = torch.full((u.shape[0],), float(np.log(sig)), device=self.dev)
            rs = [torch.stack([_probe(seeds[i + b], p, u.shape[1:]) for b in range(u.shape[0])]).to(self.dev)
                  * self.mt for p in range(self.nprobe)]
            for k, mdl in enumerate(self.models):
                e = mdl(u, ls) * self.mt
                norm = (e.double() ** 2).sum((1, 2, 3))
                div = torch.zeros_like(norm)
                for r in rs:
                    ep = mdl(u + self.delta * r, ls) * self.mt
                    em = mdl(u - self.delta * r, ls) * self.mt
                    div += (r.double() * (ep.double() - em.double())).sum((1, 2, 3)) / (2.0 * self.delta)
                z = (norm - div / self.nprobe) / self.P
                out[k, i:i + BATCH] = z.cpu().numpy()
        return out[:, :n]

    def zbar(self, vecs, chunk=800):
        assert chunk % BATCH == 0
        v = np.asarray(vecs)
        return np.concatenate([self.z_members(v[i:i + chunk]).mean(0) for i in range(0, len(v), chunk)])

    def score(self, vecs):
        assert self.mu is not None and self.sd is not None and self.sd > 0, "frozen mu/sd required"
        return np.abs(self.zbar(vecs) - self.mu) / self.sd
