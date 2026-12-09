"""steinwit.py -- the shipped Stein band+edge readout (steinbandedge, 13 passes) PLUS Stein-WITNESS add-on terms
(e595 dilation witness · e598 nonlinear witness · e615 cross-scale quadratic witness [kind "xw", steinxw], one
forward pass each) under ONE re-normalised dose (e599, 10-02).

STREAM (spec "band" + "edge" + "wit" blocks, all frozen TRAINING constants):
    raw   = a_g w_zg zglob + a_b w_b1 zb1 + a_e w_e zedge          (the L050 mix WITHOUT its own dose c)
    z_t   = ||(F_t[:, cols_t] - mean_t) @ L_t||                    (Mahalanobis of a witness block vs TRAINING maps)
    stein = c_wit * (raw + sum_t a_t w_t z_t)
c_wit matches the spread of the total to the shipped band mix's on held-out TRAINING maps (e595's per-ARM dose rule).
Witness features come from steindil.DilStream / steinnlw.NLWStream on the SAME score net(s) and the same fixed batch
shape, so each column equals the screen run's column (asserted by e600).
Gate 1: every quantity is a function of the one map; nothing is fitted on evaluation maps.
"""
import json

import numpy as np

import steinbandedge as SBE
import steincoarse as SCS
import steindil as SDL
import steinnlw as SNL
import steintheta as STH
import steinxw as SXW


def _maha(F, mean, L):
    y = (F - np.asarray(mean, dtype=np.float64)) @ np.asarray(L, dtype=np.float64)
    return np.sqrt((y ** 2).sum(1))


class SteinWitStream:
    def __init__(self, ckpts, mask, dev, spec, cnn=None, resolve=None):
        assert "band" in spec and "edge" in spec and "wit" in spec, sorted(spec)
        self.spec = spec
        self.ckpts, self.mask, self.dev = ckpts, mask, dev
        wit = spec["wit"]
        self.kinds = {t["kind"] for t in wit["terms"]}
        assert self.kinds <= {"dil", "nlw", "xw", "tta", "cs"}, self.kinds
        # 10-06 (e700/e701): kind "cs" = the COARSE-GRAINED Stein gap |Z_c - mu|/sd of its OWN coarse score net (term key
        # "ckpt", an asset name resolved by `resolve`, steincoarse.py).  A spec without a "cs" term never runs it.
        self.resolve = resolve if resolve is not None else (lambda fn: fn)
        # 10-03 (e620/e622/e623): a term may carry "cond" = a cosmology-conditional scale read off the package CNN's own
        # (Om_hat, S8_hat); only such specs need the CNN path.  A spec without "cond" never reaches steintheta.
        # 10-05 (e638/e639): kind "tta" = FLIP-STABILITY of the package CNN's theta_hat (steintheta.flips4); its columns
        # are D = theta_hat(D2 image) - theta_hat(map), 3 flips x n_labels.  A spec without a "tta" term never runs it.
        self.cond = any("cond" in t for t in wit["terms"])
        self.tta = "tta" in self.kinds
        self.cnn = cnn
        assert (not self.cond) or (cnn is not None), "a cond witness term needs the package CNN (cnn=...)"
        assert (not self.tta) or (cnn is not None), "a tta witness term needs the package CNN (cnn=...)"

    @staticmethod
    def stat_from(zbe, fdil, fnlw, spec, fxw=None, theta=None, ftta=None, fcs=None):
        raw_spec = json.loads(json.dumps(spec))
        raw_spec["edge"]["c"] = 1.0
        tot = SBE.SteinBandEdgeStream.stat_from(zbe, raw_spec)[3]
        for t in spec["wit"]["terms"]:
            if t["kind"] == "cs":
                z = np.abs(np.asarray(fcs[t["ckpt"]], dtype=np.float64) - float(t["mu"])) / float(t["sd"])
                tot = tot + float(t["a"]) * float(t["w"]) * z
                continue
            F = {"dil": fdil, "nlw": fnlw, "xw": fxw, "tta": ftta}[t["kind"]]
            z = _maha(np.asarray(F, dtype=np.float64)[:, list(t["cols"])], t["mean"], t["L"])
            if "cond" in t:
                assert theta is not None, "cond term without theta"
                z = STH.cond_scale(z, theta, t["cond"])
            tot = tot + float(t["a"]) * float(t["w"]) * z
        return float(spec["wit"]["c"]) * tot

    def theta(self, vecs):
        """10-03: the package CNN's (Om_hat, S8_hat, ...) per map, only for specs with a "cond" term."""
        if not self.cond:
            return None
        return STH.Theta(self.cnn, self.mask, self.dev)(vecs)

    def features(self, vecs):
        sp = self.spec
        sbe = SBE.SteinBandEdgeStream(self.ckpts, self.mask, self.dev, nprobe=int(sp["nprobe"]),
                                      delta=float(sp["delta"]), spec=sp)
        zbe = sbe.zbar_bands(vecs)
        del sbe
        fd = fn = None
        if "dil" in self.kinds:
            fd = SDL.DilStream(self.ckpts, self.mask, self.dev).feats(vecs)
        if "nlw" in self.kinds:
            w = sp["wit"]
            fn = SNL.NLWStream(self.ckpts, self.mask, self.dev, phis=w["nlw_phis"], sigs=w["nlw_sigs"]).feats(vecs)
        return zbe, fd, fn

    def features_xw(self, vecs):
        """10-03 (e615/e617): cross-scale quadratic witness columns (steinxw), only for specs with an "xw" term."""
        return SXW.XWStream(self.ckpts, self.mask, self.dev).feats(vecs) if "xw" in self.kinds else None

    def features_tta(self, vecs):
        """10-05 (e638/e639): flip-stability columns D = theta_hat(flip) - theta_hat(map), (n, 3 * n_labels), flip-major
        (e638's D.reshape), only for specs with a "tta" term."""
        if not self.tta:
            return None
        T = STH.Theta(self.cnn, self.mask, self.dev).flips4(vecs)
        return (T[:, 1:, :] - T[:, :1, :]).reshape(len(T), -1)

    def features_cs(self, vecs):
        """10-06 (e700/e701): coarse-grained Stein gaps, one per "cs" term's own coarse net: {ckpt name: Z_c (n,)}."""
        out = {}
        for t in self.spec["wit"]["terms"]:
            if t["kind"] == "cs" and t["ckpt"] not in out:
                cs = SCS.CoarseSteinStream(self.resolve(t["ckpt"]), self.mask, self.dev, nprobe=int(t["nprobe"]),
                                           delta=float(t["delta"]))
                out[t["ckpt"]] = cs.z(vecs)
                del cs
        return out if out else None

    def score(self, vecs):
        zbe, fd, fn = self.features(vecs)
        return self.stat_from(zbe, fd, fn, self.spec, fxw=self.features_xw(vecs), theta=self.theta(vecs),
                              ftta=self.features_tta(vecs), fcs=self.features_cs(vecs))
