"""steintheta.py -- the package CNN's own cosmology estimate (Om_hat, S8_hat, ...) as a deployable per-map function, for
the COSMOLOGY-CONDITIONAL SCALE of a Stein-witness term (e620/e622, 10-03).

WHAT.  cnn.pt (the base package's 5-label regression CNN) applied with e466's exact preprocessing (radial whitening if
the checkpoint carries it, high-pass band at 12 arcmin, mask), outputs de-standardised with the checkpoint's own
label_mu / label_sd.  Batches of 32 from the first map (e620's batching), true-fp32 convolutions (steindeploy._fp32).
cond_scale(z, theta, cond): z / sqrt(max(q, floor*m2) / m2), q = quadratic design in standardised (Om_hat, S8_hat) @ beta
-- every constant fitted on TRAINING maps (e620.scale_fit).  Gate 1: a function of the one map only.
10-05 (e638/e639): flips4 = theta_hat on the map and its three D2 images (map + mask flipped), the input of the
FLIP-STABILITY witness term (steinwit kind "tta"): how a map's estimate moves under a flip, vs how TRAINING maps move.
"""
import numpy as np
import torch

import e389_msma as MS
import steindeploy as SD
from bandpass import apply_band, radial_whiten
from train_cnn import Net

FLIPS = (("lr", (-1,)), ("ud", (-2,)), ("rot", (-2, -1)))      # e638's D2 images, in e638's order (flip dims of (n, ny, nx))


class Theta:
    def __init__(self, cnn_path, mask, dev):
        cc = torch.load(cnn_path, map_location=dev, weights_only=False)
        self.a = cc["args"]
        self.cn = Net(emb=self.a["emb"], width=self.a["width"], nout=self.a.get("nout", self.a.get("n_labels", 5))).to(dev)
        self.cn.load_state_dict(cc["model"])
        self.cn.eval()
        self.mu = np.asarray(cc["label_mu"], dtype=np.float64)
        self.sd = np.asarray(cc["label_sd"], dtype=np.float64)
        wr = cc.get("whiten_ref", None)
        self.wref = None if wr is None else torch.as_tensor(wr, device=dev, dtype=torch.float32)
        self.dev = dev
        mask = np.asarray(mask).astype(bool)
        self.mask_t = torch.as_tensor(mask, device=dev)
        self.midx = torch.as_tensor(np.flatnonzero(mask.reshape(-1)), device=dev)

    def __call__(self, vec, batch=32):
        with SD._fp32():
            return self._run(vec, batch)

    def flips4(self, vec, batch=32):
        """10-05 (e638/e639): theta_hat on the map and on its three D2 images (map AND survey mask flipped left-right,
        up-down, rotated 180; whitening / high-pass / re-masking use the flipped mask), e638's order -> (n, 4, n_labels)."""
        with SD._fp32():
            return np.stack([self._run(vec, batch)] + [self._run(vec, batch, dims=d) for _, d in FLIPS], 1)

    @torch.no_grad()
    def _run(self, vec, batch, dims=()):
        ny, nx = self.mask_t.shape
        mt = self.mask_t[None, None].float()
        mf = self.mask_t.float() if not dims else torch.flip(self.mask_t.float(), dims)   # dims=() = the identity path
        out = []
        for i in range(0, vec.shape[0], batch):
            v = np.asarray(vec[i:i + batch], dtype=np.float32)
            x = MS.to_img(v, self.midx, (ny, nx), self.dev) * mt
            img = x[:, 0]
            if dims:
                img = torch.flip(img, dims)
            if self.wref is not None and float(self.a.get("whiten_alpha", 0.0)) > 0:
                img = radial_whiten(img, self.wref, float(self.a["whiten_alpha"]),
                                    int(self.a.get("whiten_bins", 48))) * mf[None]
            img = apply_band(img, "high", 12.0, sigma_lo=0.0) * mf[None]
            o, _ = self.cn(img[:, None])
            out.append(o.double().cpu().numpy())
        return np.concatenate(out) * self.sd + self.mu


def design(theta, mu, sd, deg):
    """e620.design, verbatim arithmetic: standardised (Om_hat, S8_hat), terms up to degree deg."""
    u = (np.asarray(theta, dtype=np.float64)[:, :2] - np.asarray(mu, dtype=np.float64)) / np.asarray(sd, dtype=np.float64)
    cols = [np.ones(len(u))]
    if deg >= 1:
        cols += [u[:, 0], u[:, 1]]
    if deg >= 2:
        cols += [u[:, 0] ** 2, u[:, 0] * u[:, 1], u[:, 1] ** 2]
    if deg >= 3:
        cols += [u[:, 0] ** 3, u[:, 0] ** 2 * u[:, 1], u[:, 0] * u[:, 1] ** 2, u[:, 1] ** 3]
    return np.stack(cols, 1)


def cond_scale(z, theta, cond):
    q = design(theta, cond["mu"], cond["sd"], int(cond["deg"])) @ np.asarray(cond["beta"], dtype=np.float64)
    m2 = float(cond["m2"])
    return np.asarray(z, dtype=np.float64) / np.sqrt(np.maximum(q, float(cond["floor"]) * m2) / m2)
