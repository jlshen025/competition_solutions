"""msmadeploy.py -- the msma conditional-score stream as a deployable, per-map function.

WHY THIS EXISTS.  The msma stream (E389 readout of a sigma-conditional score UNet) is the only
new detector family that has paid on the server since the hinge: msma1 +0.00500, chk4 +0.00142 on
top, cap1 (a 6.16M-param net) +0.00275 over msma1.  Every one of those reads used `test_score.npy`
arrays written by the TRAINING job.  A cached array is not a model: to put this stream in the
final-eval package it must be a pure function from raw maps, built only from frozen, training-side
state -- the network weights (`score.pt`) and the training reference features (`ref_feat.npy`)
from which the per-cosmology Gaussians are re-fitted deterministically.

WHAT IS FROZEN, AND WHERE IT CAME FROM (Gate 1):
  * score.pt      -- network weights, trained on TRAINING realizations 0..231 only.
  * ref_feat.npy  -- (101*232, D) features of TRAINING maps; `fit_models` re-derives the
                     per-cosmology mean + ridge-regularised inverse covariance from it, exactly the
                     call e389_msma.main() made.  Nothing is fitted on any evaluation map.
  * the per-map noise draws at the two upper diffusion levels are seeded from the map's OWN bytes
    (`e389_msma.map_seed`), so a map's score depends on that map alone.

BATCH SHAPE.  Measured in this project (E297): cuDNN picks a different algorithm for a partial
final batch, which makes a row's value depend on how many maps arrived with it.  `score` pads to a
multiple of BATCH by repeating row 0 and drops the padding, so every batch has the same shape.

Members are AVERAGED at the score level, exactly as `e398_multifuse.load_stream` averages seeds.

K-DRAW MEMBERS (E445).  A member may carry `draws` (K) and `draw_offset`: its upper-level features
are then the mean over K CPU-seeded draws (`msmakd.features_kd`) and its `ref` must be the matching
K-averaged training reference.  Without `draws` the legacy single device-RNG draw runs unchanged.
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e389_msma as M                                                # noqa: E402
import msmakd as KD                                                  # noqa: E402

NCOS, NTR = 101, M.R_TR_HI
BATCH = 48


class MsmaMember:
    """One trained score net + its training reference, ready to score raw masked vectors."""

    def __init__(self, ckpt, ref, dev, draws=None, offset=0):
        self.draws = None if draws is None else int(draws)
        self.offset = int(offset)
        assert self.draws is None or self.draws >= 1, draws
        assert self.draws is not None or self.offset == 0, "draw_offset needs draws"
        sd = torch.load(ckpt, map_location=dev, weights_only=False)
        self.width = int(sd["width"])
        self.model = M.ScoreNet(width=self.width).to(dev)
        self.model.load_state_dict(sd["model"])
        self.model.eval()
        r = np.load(ref)
        d = len(M.LEVELS) * M.FPL
        assert r.shape == (NCOS * NTR, d), (ref, r.shape, (NCOS * NTR, d))
        self.mus, self.icovs = M.fit_models(r, NCOS, NTR, ridge=M.RIDGE)
        self.ckpt, self.ref = ckpt, ref


class MsmaStream:
    """Average of one or more MsmaMembers' profiled-chi2 scores; per-map pure."""

    def __init__(self, members, mask, dev):
        """members: list of (ckpt_path, ref_path) or (ckpt_path, ref_path, draws, draw_offset)."""
        assert members, "an msma stream needs at least one member"
        self.dev = dev
        mask = np.asarray(mask).astype(bool)
        ny, nx = mask.shape
        self.mask_t = torch.as_tensor(mask, device=dev)
        self.midx = torch.as_tensor(np.flatnonzero(mask.reshape(-1)), device=dev)
        self.aidx = M.ann_bins(ny, nx, M.NANN_F, dev)
        self.members = [MsmaMember(*m[:2], dev, *m[2:]) for m in members]

    def member_scores(self, vecs):
        """(N, P) masked vectors -> (n_members, N) profiled-chi2 scores."""
        v = np.asarray(vecs, dtype=np.float32)
        n = len(v)
        pad = (-n) % BATCH
        if pad:
            v = np.concatenate([v, np.repeat(v[:1], pad, 0)], 0)
        out = np.empty((len(self.members), n))
        with torch.no_grad():
            for k, mb in enumerate(self.members):
                if mb.draws is None:
                    f = M.features(mb.model, v, self.mask_t, self.midx, self.aidx, self.dev,
                                   batch=BATCH)
                else:
                    f = KD.features_kd(mb.model, v, self.mask_t, self.midx, self.aidx, self.dev,
                                       mb.draws, mb.offset, batch=BATCH)
                out[k] = M.profiled_chi2(f[:n], mb.mus, mb.icovs)
        return out

    def score(self, vecs, chunk=2400):
        """(N, P) -> (N,) member-averaged score, processed in chunks that are multiples of BATCH."""
        assert chunk % BATCH == 0
        v = np.asarray(vecs)
        return np.concatenate([self.member_scores(v[i:i + chunk]).mean(0)
                               for i in range(0, len(v), chunk)])
