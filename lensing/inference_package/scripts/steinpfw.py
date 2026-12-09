"""steinpfw.py -- a PROBE-FREE Stein leg built only from Stein WITNESS gaps of one score net (e599/e604, 10-02): the
dilation witness (steindil: W = u . eps_hat / P, its Fourier-annulus and mask-edge-bin splits) and the nonlinear
quadratic witness (steinnlw: g = M K phi(K u / s)), each ONE forward pass -- no Hutchinson probes, no finite
differences.

STREAM (spec "pfw" block, all frozen TRAINING constants):
    z_t = |F_t - mu_t| / sd_t            (a scalar block, e.g. zwg = the global W gap)
    z_t = ||(F_t[:, cols_t] - mean_t) @ L_t||   (a Mahalanobis block, e.g. zwj, zn_sq)
    stein = c * sum_t a_t w_t z_t,  terms in spec order
c matches the total's spread to the 13-pass band mix's on held-out TRAINING maps (e595's per-ARM dose rule).
Gate 1: every quantity is a function of the one map; nothing is fitted on evaluation maps.
"""
import numpy as np

import steindil as SDL
import steinnlw as SNL


def _z(F, t):
    F = np.asarray(F, dtype=np.float64)
    if "sd" in t:
        return np.abs(F[:, int(t["cols"][0])] - float(t["mu"])) / float(t["sd"])
    y = (F[:, list(t["cols"])] - np.asarray(t["mean"], dtype=np.float64)) @ np.asarray(t["L"], dtype=np.float64)
    return np.sqrt((y ** 2).sum(1))


class PfwStream:
    def __init__(self, ckpts, mask, dev, spec):
        assert "pfw" in spec, sorted(spec)
        self.spec = spec
        self.ckpts, self.mask, self.dev = ckpts, mask, dev
        self.kinds = {t["kind"] for t in spec["pfw"]["terms"]}
        assert self.kinds <= {"dil", "nlw"}, self.kinds

    @staticmethod
    def stat_from(fdil, fnlw, spec):
        tot = 0.0
        for t in spec["pfw"]["terms"]:
            tot = tot + float(t["a"]) * float(t["w"]) * _z(fdil if t["kind"] == "dil" else fnlw, t)
        return float(spec["pfw"]["c"]) * tot

    def features(self, vecs):
        p = self.spec["pfw"]
        fd = SDL.DilStream(self.ckpts, self.mask, self.dev).feats(vecs) if "dil" in self.kinds else None
        fn = (SNL.NLWStream(self.ckpts, self.mask, self.dev, phis=p["nlw_phis"], sigs=p["nlw_sigs"]).feats(vecs)
              if "nlw" in self.kinds else None)
        return fd, fn

    def score(self, vecs):
        fd, fn = self.features(vecs)
        return self.stat_from(fd, fn, self.spec)
