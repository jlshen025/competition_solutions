"""steindil.py -- the probe-free DILATION Stein witness of a sigma-conditional score net (e595, 10-02) as a deployable
per-map function: the FRUGAL replacement of the 13-pass Stein band+edge leg (steinbandedge) by ONE forward pass.

IDENTITY.  u = x / sigma at the data's own noise (unit-variance noise in u); eps_hat(u) predicts that noise, so the score
is s(u) ~ -eps_hat(u).  Stein's identity E[s.g + div g] = 0 with the LINEAR witness g(u) = M P u (M the survey mask, P a
fixed projector) gives E[u . M P eps_hat] = tr(M P M): globally E[u.eps_hat] = P_pix; per Fourier annulus b
E[sum_{k in b} Re(conj(U_k) E_k) / N] = P_pix n_b / N; per mask-edge-distance bin e E[sum_{i in e} u_i eps_i] = |e|.
The 13-pass leg uses the other witness g = s (||eps||^2 - tr J), which needs Hutchinson probes and finite differences;
this one needs no Jacobian: deterministic, no probes, ~1/13 of the cost.
FEATURES per map: W_tot = u.eps/P · W_b (steinband's KEDGES annuli, Parseval) · W_e (steinedge's EDGES bins) · N_tot.
STREAM (spec "dil" block, all frozen TRAINING constants -- e597 builds it from e595's training features):
    zwg = |W_tot - mu| / sd,  zwb = ||(W_b - band_mean) @ band_L||,  zwe = ||(W_e - edge_mean) @ edge_L||,
    stein = c * (a_g * w_zg * zwg + a_b * w_zb * zwb + a_e * w_ze * zwe).
Gate 1: every quantity is a function of the one map; bins depend only on the fixed survey mask and the FFT grid.
"""
import numpy as np
import torch

import e389_msma as M
import steinband as SB
import steindeploy as SD
import steinedge as SE

NCOL = 1 + SB.NB + SE.NE + 1


class DilStream(SD.SteinStream):
    def __init__(self, ckpts, mask, dev, spec=None):
        super().__init__(ckpts, mask, dev, nprobe=1, delta=1e-2)    # nprobe/delta unused: no probes in this leg
        self.spec = spec
        if spec is not None:
            d = spec["dil"]
            assert tuple(float(k) for k in d["kedges"]) == tuple(SB.KEDGES), (d["kedges"], SB.KEDGES)
            assert tuple(int(e) for e in d["edges"]) == tuple(SE.EDGES), (d["edges"], SE.EDGES)
        self.bidx = torch.as_tensor(SB.band_index(*self.shape), device=self.dev)
        self.N = float(self.shape[0] * self.shape[1])
        eidx, _ = SE.edge_index(np.asarray(mask).astype(bool), SE.EDGES)
        self.eidx = torch.as_tensor(eidx, device=self.dev)

    def _esum(self, q):
        b = q.shape[0]
        out = torch.zeros(b, SE.NE, device=q.device, dtype=q.dtype)
        out.scatter_add_(1, self.eidx[None].expand(b, -1), q.reshape(b, -1))
        return out

    def feats(self, vecs, chunk=800):
        """(N, P) masked vectors -> (N, NCOL) member-mean features: W_tot · W_b · W_e · N_tot."""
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
        out = np.zeros((len(v), NCOL))
        sig = M.SIGMA
        for i in range(0, len(v), SD.BATCH):
            x = M.to_img(v[i:i + SD.BATCH], self.midx, self.shape, self.dev) * self.mt
            u = x / sig
            ls = torch.full((u.shape[0],), float(np.log(sig)), device=self.dev)
            acc = np.zeros((u.shape[0], NCOL))
            for mdl in self.models:
                e = (mdl(u, ls) * self.mt).double()[:, 0]
                ud = u.double()[:, 0]
                w_tot = (ud * e).sum((1, 2)) / self.P
                U, E = torch.fft.fft2(ud), torch.fft.fft2(e)
                w_b = SB._bandsum((U.conj() * E).real, self.bidx) / self.N / self.P
                w_e = self._esum(ud * e) / self.P
                n_tot = (e ** 2).sum((1, 2)) / self.P
                acc += torch.cat([w_tot[:, None], w_b, w_e, n_tot[:, None]], 1).cpu().numpy()
            out[i:i + SD.BATCH] = acc / len(self.models)
        return out[:n]

    @staticmethod
    def stat_from(f, spec):
        """(N, NCOL) features -> (zwg, zwb, zwe, weighted mix), frozen spec constants (e595 agg arithmetic)."""
        d = spec["dil"]
        nb, ne = SB.NB, SE.NE
        f = np.asarray(f, dtype=np.float64)
        zg = np.abs(f[:, 0] - float(d["mu_w"])) / float(d["sd_w"])
        yb = (f[:, 1:1 + nb] - np.asarray(d["band_mean"], dtype=np.float64)) @ np.asarray(d["band_L"], dtype=np.float64)
        zb = np.sqrt((yb ** 2).sum(1))
        ye = ((f[:, 1 + nb:1 + nb + ne] - np.asarray(d["edge_mean"], dtype=np.float64))
              @ np.asarray(d["edge_L"], dtype=np.float64))
        ze = np.sqrt((ye ** 2).sum(1))
        a_g, a_b, a_e = (float(x) for x in d["a"])
        mix = float(d["c"]) * (a_g * float(d["w_zg"]) * zg + a_b * float(d["w_zb"]) * zb + a_e * float(d["w_ze"]) * ze)
        return zg, zb, ze, mix

    def score(self, vecs):
        assert self.spec is not None and "dil" in self.spec, "a dil spec is required"
        return self.stat_from(self.feats(vecs), self.spec)[3]
