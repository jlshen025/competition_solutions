"""actdeploy.py -- the CNN INTERNAL-ACTIVATION stream as a deployable, per-map function.

WHAT IT IS.  The package's CNN (`cnn.pt`, the same checkpoint whose 64-d head embedding feeds the
best9 `cnn` column) is re-run on each map and its body is read at the END of each of its 5
resolution stages (the GELU modules `body[5, 11, 17, 23, 29]`): per channel, the survey-mask-
weighted spatial MEAN and log-STD of the activation.  Per stage those statistics are standardised
and projected on the stage's first 4 principal axes (fit on TRAINING maps), the 5 x 4 = 20-d
vector is scored by a per-cosmology Gaussian chi2, and the score is the MINIMUM over the 101
training cosmologies (profiled, exactly as every other stream in the package).

WHY.  E466 (screen) / E468 (robustness) / E470 (server, sub 941857): fused onto the shipped arm at
0.85 x its training-matched weight it scored 0.71042 vs 0.70249 -- an EXACT same-checkpoint delta.
Organizer-noised InD exceedance at the null's q99.9: 0.05% (nominal 0.1%); leave-own-cosmology-out
lift 1.0 (no grid fragility added).

WHAT IS FROZEN (Gate 1): the CNN weights (trained on TRAINING realizations only), and the readout
model `cnn_pca4_model.npz` written by `e469_actrobust.py` from 101 x 232 TRAINING maps (+ kit
noise): per-stage PCA mean/sd/basis, per-cosmology means and ridge-regularised inverse
covariances.  Nothing is fitted on any evaluation map.  The computation is deterministic (no noise
is added at test time) and each map's score depends on that map alone.

NUMERICS -- MATCHES THE SCREENED STREAM.  e466 ran the body in FP32 WITHOUT autocast (unlike
embed_cnn's 64-d head, which uses fp16 autocast on CUDA), so this does too.  BATCH SHAPE: cuDNN
picks a different algorithm for a partial final batch (E297), so inputs are padded to a multiple
of BATCH by repeating row 0 and the padding is dropped.
"""
import contextlib
import os
import sys

import numpy as np
import torch
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e389_msma as M                                                # noqa: E402
from bandpass import apply_band, radial_whiten                       # noqa: E402
from train_cnn import Net                                            # noqa: E402

BATCH = 32
TAPS = (5, 11, 17, 23, 29)


class _Taps:
    """Forward hooks: each tapped module's output -> masked per-channel [mean, log-std]."""

    def __init__(self, modules, mask_t):
        self.mask = mask_t[None, None].float()
        self.out = []
        self.hs = [m.register_forward_hook(self._hook) for m in modules]
        self.wcache = {}

    def _w(self, H, W):
        k = (H, W)
        if k not in self.wcache:
            self.wcache[k] = Fn.interpolate(self.mask, size=(H, W), mode="area")
        return self.wcache[k]

    def _hook(self, mod, inp, out):
        h = out.float()
        w = self._w(h.shape[-2], h.shape[-1])
        ws = w.sum()
        mu = (h * w).sum((2, 3)) / ws
        var = (((h - mu[:, :, None, None]) ** 2) * w).sum((2, 3)) / ws
        self.out.append(torch.cat([mu, 0.5 * torch.log(var + 1e-12)], 1))

    def pop(self):
        o = self.out
        self.out = []
        return o


def _profiled(feat, mus, icovs, dev, chunk=4096):
    """min over cosmologies of (f - mu_c)^T icov_c (f - mu_c), float64 (== e466.profiled_gpu)."""
    F_ = torch.as_tensor(feat, device=dev, dtype=torch.float64)
    Mu = torch.as_tensor(mus, device=dev, dtype=torch.float64)
    Ic = torch.as_tensor(icovs, device=dev, dtype=torch.float64)
    out = torch.empty(F_.shape[0], device=dev, dtype=torch.float64)
    for i in range(0, F_.shape[0], chunk):
        f = F_[i:i + chunk]
        best = None
        for c in range(Mu.shape[0]):
            d = f - Mu[c]
            q = ((d @ Ic[c]) * d).sum(1)
            best = q if best is None else torch.minimum(best, q)
        out[i:i + chunk] = best
    return out.cpu().numpy()


class ActStream:
    """CNN internal-activation profiled-chi2 stream; score(vecs) is per-map pure."""

    def __init__(self, cnn_ckpt, model_npz, mask, dev, band="high", band_sigma=12.0,
                 band_sigma_lo=0.0, taps=TAPS):
        self.dev = dev
        mask = np.asarray(mask).astype(bool)
        self.shape = mask.shape
        self.mask_t = torch.as_tensor(mask, device=dev)
        self.midx = torch.as_tensor(np.flatnonzero(mask.reshape(-1)), device=dev)
        cc = torch.load(cnn_ckpt, map_location=dev, weights_only=False)
        a = cc["args"]
        self.a = a
        self.net = Net(emb=a["emb"], width=a["width"],
                       nout=a.get("nout", a.get("n_labels", 5))).to(dev)
        self.net.load_state_dict(cc["model"])
        self.net.eval()
        wr = cc.get("whiten_ref", None)
        self.wref = None if wr is None else torch.as_tensor(wr, device=dev, dtype=torch.float32)
        self.band, self.band_sigma, self.band_sigma_lo = band, float(band_sigma), float(band_sigma_lo)
        self.taps = _Taps([self.net.body[i] for i in taps], self.mask_t)
        md = np.load(model_npz)
        assert not bool(md["pooled"]), "actdeploy supports the per-cosmology (non-pooled) readout"
        self.mus, self.icovs = md["mus"].astype(np.float64), md["icovs"].astype(np.float64)
        self.layer_idx = [int(j) for j in md["layer_idx"]]
        self.bounds = [(int(s), int(e)) for s, e in md["layer_bounds"]]
        self.pca = {j: (md[f"mu{j}"].astype(np.float64), md[f"sd{j}"].astype(np.float64),
                        md[f"V{j}"].astype(np.float64)) for j in self.layer_idx}
        dims = [2 * self.net.body[i - 1].num_features for i in taps]
        assert [e - s for s, e in self.bounds] == dims, (self.bounds, dims)
        d = sum(self.pca[j][2].shape[1] for j in self.layer_idx)
        assert self.mus.shape[1] == d and self.icovs.shape[1:] == (d, d), (self.mus.shape, d)

    @torch.no_grad()
    def features(self, vecs):
        """(N, P) masked vectors -> (N, D_raw) per-stage [mean, log-std] statistics (float64)."""
        v = np.asarray(vecs, dtype=np.float32)
        n = len(v)
        pad = (-n) % BATCH
        if pad:
            v = np.concatenate([v, np.repeat(v[:1], pad, 0)], 0)
        mt = self.mask_t[None].float()
        out = []
        for i in range(0, len(v), BATCH):
            x = M.to_img(v[i:i + BATCH], self.midx, self.shape, self.dev) * self.mask_t[None, None].float()
            img = x[:, 0]
            if self.wref is not None and float(self.a.get("whiten_alpha", 0.0)) > 0:
                img = radial_whiten(img, self.wref, float(self.a["whiten_alpha"]),
                                    int(self.a.get("whiten_bins", 48))) * mt
            img = apply_band(img, self.band, self.band_sigma, sigma_lo=self.band_sigma_lo) * mt
            self.net.body(img[:, None])                              # fp32: no autocast (== e466)
            out.append(torch.cat(self.taps.pop(), 1).cpu().numpy())
        return np.concatenate(out)[:n].astype(np.float64)

    def project(self, X):
        return np.concatenate([((X[:, s:e] - self.pca[j][0]) / self.pca[j][1]) @ self.pca[j][2]
                               for j, (s, e) in zip(self.layer_idx,
                                                    [self.bounds[j] for j in self.layer_idx])], 1)

    def score(self, vecs, chunk=2400):
        """(N, P) -> (N,) profiled chi2.  Chunks are multiples of BATCH, so every batch is full."""
        assert chunk % BATCH == 0
        v = np.asarray(vecs)
        return np.concatenate([_profiled(self.project(self.features(v[i:i + chunk])),
                                         self.mus, self.icovs, self.dev)
                               for i in range(0, len(v), chunk)])


# ------------------------------------------------------------------------------------------------
# MULTI-MEMBER act leg (E478, sub 942028 = 0.71314): the SAME CNN forward pass read two ways --
#   "moments": per-channel masked mean / log-std (the ActStream readout above, E470)
#   "gram"   : a FIXED channel projection to 32 per stage (the matrices ship in the member's model
#              npz as proj{j}; stage 0 has 32 channels and is the identity), then the masked
#              covariance of the projected channels -> [0.5 log var (32), correlations (496)]
#              (e472_actgram.py, Sastry & Oore 2020 Gram-matrix OOD statistics).
# Each member: per-stage PCA + per-cosmology Gaussian + profiled min, exactly as its screen fitted
# on TRAINING maps.  The leg's value is mean_k(weight_k * chi2_k); deployall multiplies it by the
# spec's training-derived renormalisation w_c and the dose mult.

class _GramTaps:
    """Hooks: stage output -> P_j projection -> masked [0.5 log var, off-diagonal correlations]."""

    def __init__(self, modules, projs, mask_t, dev):
        self.mask = mask_t[None, None].float()
        self.out = []
        self.P = [torch.as_tensor(p, device=dev, dtype=torch.float32) for p in projs]
        k = self.P[0].shape[0]
        assert all(p.shape[0] == k for p in self.P), [p.shape for p in self.P]
        self.iu = torch.triu_indices(k, k, offset=1, device=dev)
        self.hs = [m.register_forward_hook(self._mk(i)) for i, m in enumerate(modules)]
        self.wcache = {}

    def _w(self, H, W):
        k = (H, W)
        if k not in self.wcache:
            self.wcache[k] = Fn.interpolate(self.mask, size=(H, W), mode="area")
        return self.wcache[k]

    def _mk(self, li):
        def hook(mod, inp, out):
            h = torch.einsum("kc,bchw->bkhw", self.P[li], out.float())
            w = self._w(h.shape[-2], h.shape[-1])
            ws = w.sum()
            mu = (h * w).sum((2, 3), keepdim=True) / ws
            d = (h - mu) * w.sqrt()
            B, K = d.shape[:2]
            d = d.reshape(B, K, -1)
            cov = d @ d.transpose(1, 2) / ws
            var = torch.diagonal(cov, dim1=1, dim2=2).clamp_min(1e-12)
            corr = cov / torch.sqrt(var[:, :, None] * var[:, None, :])
            self.out.append(torch.cat([0.5 * torch.log(var), corr[:, self.iu[0], self.iu[1]]], 1))
        return hook

    def pop(self):
        o = self.out
        self.out = []
        return o


class _Readout:
    """A member's frozen per-stage PCA + per-cosmology Gaussians (from its screen's model npz)."""

    def __init__(self, model_npz):
        md = np.load(model_npz)
        assert not bool(md["pooled"]), "only the per-cosmology (non-pooled) readout is supported"
        self.mus, self.icovs = md["mus"].astype(np.float64), md["icovs"].astype(np.float64)
        self.layer_idx = [int(j) for j in md["layer_idx"]]
        self.bounds = [(int(s), int(e)) for s, e in md["layer_bounds"]]
        self.pca = {j: (md[f"mu{j}"].astype(np.float64), md[f"sd{j}"].astype(np.float64),
                        md[f"V{j}"].astype(np.float64)) for j in self.layer_idx}
        self.projs = [md[f"proj{j}"] for j in range(len(self.bounds))] if "proj0" in md else None
        d = sum(self.pca[j][2].shape[1] for j in self.layer_idx)
        assert self.mus.shape[1] == d and self.icovs.shape[1:] == (d, d), (self.mus.shape, d)

    def project(self, X):
        return np.concatenate([((X[:, s:e] - self.pca[j][0]) / self.pca[j][1]) @ self.pca[j][2]
                               for j, (s, e) in zip(self.layer_idx,
                                                    [self.bounds[j] for j in self.layer_idx])], 1)


class ActMulti:
    """One CNN forward pass, several readouts; score() -> (weighted member mean, raw per member)."""

    def __init__(self, cnn_ckpt, members, mask, dev, band="high", band_sigma=12.0,
                 band_sigma_lo=0.0, taps=TAPS):
        """members: list of (kind in {"moments", "gram"}, model_npz, weight)."""
        assert members, "the act leg needs at least one member"
        self.dev = dev
        mask = np.asarray(mask).astype(bool)
        self.shape = mask.shape
        self.mask_t = torch.as_tensor(mask, device=dev)
        self.midx = torch.as_tensor(np.flatnonzero(mask.reshape(-1)), device=dev)
        cc = torch.load(cnn_ckpt, map_location=dev, weights_only=False)
        a = cc["args"]
        self.a = a
        self.net = Net(emb=a["emb"], width=a["width"],
                       nout=a.get("nout", a.get("n_labels", 5))).to(dev)
        self.net.load_state_dict(cc["model"])
        self.net.eval()
        wr = cc.get("whiten_ref", None)
        self.wref = None if wr is None else torch.as_tensor(wr, device=dev, dtype=torch.float32)
        self.band, self.band_sigma, self.band_sigma_lo = band, float(band_sigma), float(band_sigma_lo)
        mods = [self.net.body[i] for i in taps]
        chans = [self.net.body[i - 1].num_features for i in taps]
        self.members = []
        for spec in members:
            kind, model_npz, weight = spec[:3]
            if kind == "gradnorm":
                # E493/E498: log L1 norm of the gradient of the tapped members' weighted-mean chi2
                # w.r.t. the map's own (band-passed "img" | raw "raw") pixels.  No model file: it
                # re-uses the other members' frozen readouts.  opts: {"wrt": "img"|"raw"}.
                opts = dict(spec[3]) if len(spec) > 3 and spec[3] else {}
                assert opts.get("wrt", "img") in ("img", "raw"), opts
                self.members.append((kind, None, float(weight), opts))
                continue
            ro = _Readout(model_npz)
            if kind == "moments":
                tp = _Taps(mods, self.mask_t)
                dims = [2 * c for c in chans]
            elif kind == "gram":
                assert ro.projs is not None, f"{model_npz} carries no proj{{j}} matrices"
                assert [p.shape[1] for p in ro.projs] == chans, ([p.shape for p in ro.projs], chans)
                tp = _GramTaps(mods, ro.projs, self.mask_t, dev)
                k = ro.projs[0].shape[0]
                dims = [k + k * (k - 1) // 2] * len(chans)
            else:
                raise ValueError(kind)
            assert [e - s for s, e in ro.bounds] == dims, (kind, ro.bounds, dims)
            self.members.append((kind, ro, float(weight), tp))

    @torch.no_grad()
    def features(self, vecs):
        """(N, P) -> list of per-member (N, D_raw) float64 statistics, ONE body pass per batch."""
        v = np.asarray(vecs, dtype=np.float32)
        n = len(v)
        pad = (-n) % BATCH
        if pad:
            v = np.concatenate([v, np.repeat(v[:1], pad, 0)], 0)
        mt = self.mask_t[None].float()
        outs = [[] for _ in self.members]
        for i in range(0, len(v), BATCH):
            x = M.to_img(v[i:i + BATCH], self.midx, self.shape, self.dev) * self.mask_t[None, None].float()
            img = x[:, 0]
            if self.wref is not None and float(self.a.get("whiten_alpha", 0.0)) > 0:
                img = radial_whiten(img, self.wref, float(self.a["whiten_alpha"]),
                                    int(self.a.get("whiten_bins", 48))) * mt
            img = apply_band(img, self.band, self.band_sigma, sigma_lo=self.band_sigma_lo) * mt
            self.net.body(img[:, None])                              # fp32: no autocast (== screens)
            for k, (kind, _, _, tp) in enumerate(self.members):
                if kind != "gradnorm":
                    outs[k].append(torch.cat(tp.pop(), 1).cpu().numpy())
        return [None if kind == "gradnorm"
                else np.concatenate(o)[:n].astype(np.float32).astype(np.float64) if kind == "gram"
                else np.concatenate(o)[:n].astype(np.float64)
                for o, (kind, _, _, _) in zip(outs, self.members)]

    def _torch_readouts(self):
        """cached torch copies of the tapped members' frozen PCA + per-cosmology Gaussians."""
        if getattr(self, "_tro", None) is None:
            f64 = dict(device=self.dev, dtype=torch.float64)
            self._tro = []
            for kind, ro, w, tp in self.members:
                if kind == "gradnorm":
                    continue
                lay = [(ro.bounds[j][0], ro.bounds[j][1]) + tuple(torch.as_tensor(x, **f64) for x in ro.pca[j])
                       for j in ro.layer_idx]
                self._tro.append((tp, lay, torch.as_tensor(ro.mus, **f64), torch.as_tensor(ro.icovs, **f64), w))
        return self._tro

    def gradnorm(self, vecs, wrt="img", deterministic=False):
        """(N, P) -> (N,) log L1 norm of grad of mean_k(weight_k * chi2_k) over the TAPPED members,
        w.r.t. the band-passed CNN input ("img") or the raw masked map ("raw"), survey pixels only.
        Per-map pure: eval-mode BatchNorm, batches padded to BATCH by repeating row 0 (as features)."""
        assert self.wref is None or float(self.a.get("whiten_alpha", 0.0)) <= 0, "whitening unsupported"
        tro = self._torch_readouts()
        v = np.asarray(vecs, dtype=np.float32)
        n = len(v)
        pad = (-n) % BATCH
        if pad:
            v = np.concatenate([v, np.repeat(v[:1], pad, 0)], 0)
        mt = self.mask_t[None, None].float()
        out = []
        det = torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled, benchmark=False,
                                         deterministic=True) if deterministic else contextlib.nullcontext()
        with torch.enable_grad(), det:
            for i in range(0, len(v), BATCH):
                x = M.to_img(v[i:i + BATCH], self.midx, self.shape, self.dev) * mt
                if wrt == "raw":
                    x = x.clone().requires_grad_(True)
                    leaf = x
                    img = (apply_band(x[:, 0], self.band, self.band_sigma, sigma_lo=self.band_sigma_lo)
                           * mt[:, 0])[:, None]
                else:
                    img = (apply_band(x[:, 0], self.band, self.band_sigma, sigma_lo=self.band_sigma_lo)
                           * mt[:, 0])[:, None].clone().requires_grad_(True)
                    leaf = img
                self.net.body(img)
                qs = []
                for tp, lay, Mu, Ic, _ in tro:
                    F = torch.cat(tp.pop(), 1).double()
                    Z = torch.cat([((F[:, s:e] - mu) / sd) @ V for (s, e, mu, sd, V) in lay], 1)
                    d = Z[:, None, :] - Mu[None]
                    qs.append(torch.einsum("bcd,cde,bce->bc", d, Ic, d).min(1).values)
                q = torch.stack(qs, 1)
                wv = torch.as_tensor([t[4] for t in tro], device=self.dev, dtype=torch.float64)
                g, = torch.autograd.grad((q * wv).mean(1).sum(), leaf)
                out.append(np.log((g * mt).abs().double().sum((1, 2, 3)).detach().cpu().numpy() + 1e-30))
        return np.concatenate(out)[:n]

    def score(self, vecs, chunk=2400):
        """(N, P) -> (combined (N,), raw [(N,) per member]); combined = mean_k weight_k * chi2_k."""
        assert chunk % BATCH == 0
        v = np.asarray(vecs)
        raw = [[] for _ in self.members]
        for i in range(0, len(v), chunk):
            fs = self.features(v[i:i + chunk])
            for k, ((kind, ro, _, opt), f) in enumerate(zip(self.members, fs)):
                if kind == "gradnorm":
                    raw[k].append(self.gradnorm(v[i:i + chunk], wrt=opt.get("wrt", "img"),
                                                deterministic=bool(opt.get("deterministic", False))))
                else:
                    raw[k].append(_profiled(ro.project(f), ro.mus, ro.icovs, self.dev))
        raw = [np.concatenate(r) for r in raw]
        comb = np.mean([w * r for (_, _, w, _), r in zip(self.members, raw)], axis=0)
        return comb, raw
