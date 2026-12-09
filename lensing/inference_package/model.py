"""model.py -- kit-style adapter for the final-eval bundle.

The organizers' starting-kit ingestion (Phase 1, and the only code-submission contract published
so far) does

    from model import Model
    m = Model(); m.fit(); out = m.predict(test_data)        # test_data["data"]: (N, 1424, 176)

This file makes the bundle answer that contract WITHOUT a second code path: `predict` writes the
maps to a private temp file and runs the bundle's own gated entry point (`run_package.py`), so the
scores are those of `python run_package.py --maps MAPS.npy --out OUT` (same code path; every leg
runs under torch deterministic mode, so a re-run is bit-identical).  `Model(tier=...)` selects a
runtime tier exactly as `run_package.py --tier` does (default "full", the deliverable).

Accepted inputs: a dict with key "data", or an ndarray, of shape
  (N, 1424, 176)  -- full grid, pixels outside the survey mask ignored (the kit's layout), or
  (N, 132019)     -- survey pixels already flattened under the mask (the public test file's layout).
float16 input is passed through as float16 (the public test file's dtype); anything else is cast to
float32.  Returns ood_scores as an (N,) float64 array, higher = more OoD.

GATE 1 (per-map independence): `fit()` fits NOTHING -- every weight, threshold and reference was
fitted on TRAINING maps before packaging and ships in assets/.  Each map's score is a function of
that map's own pixels (the bundle's per-row purity and batch-invariance gates hold unchanged,
because this adapter only reshapes and forwards).
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPE = (1424, 176)
NPIX = 132019


TIERS = ("full", "msma1", "nomsma_stein", "nomsma", "base")


class Model:
    def __init__(self, *args, tier=None, **kwargs):
        self.mask = None
        self.tier = tier or os.environ.get("WL_OOD_TIER", "").strip() or "full"
        assert self.tier in TIERS, f"tier {self.tier!r} is not one of {TIERS}"

    def fit(self, *args, **kwargs):
        """No training at evaluation time; load and check the survey mask only."""
        m = np.load(os.path.join(HERE, "assets", "WIDE12H_bin2_2arcmin_mask.npy")).astype(bool)
        assert m.shape == SHAPE and int(m.sum()) == NPIX, (m.shape, int(m.sum()))
        self.mask = m
        return self

    def _flatten(self, test_data):
        x = test_data["data"] if isinstance(test_data, dict) else test_data
        x = np.asarray(x)
        if x.ndim == 3:
            assert x.shape[1:] == SHAPE, f"expected (N, 1424, 176), got {x.shape}"
            x = x[:, self.mask]
        elif x.ndim == 2:
            assert x.shape[1] == NPIX, f"expected (N, {NPIX}), got {x.shape}"
        elif x.ndim == 1 and x.shape[0] == NPIX:
            x = x[None, :]
        else:
            raise ValueError(f"unsupported test_data shape {x.shape}")
        dt = np.float16 if x.dtype == np.float16 else np.float32
        return np.ascontiguousarray(x, dtype=dt)

    def predict(self, test_data):
        if self.mask is None:
            self.fit()
        x = self._flatten(test_data)
        n = x.shape[0]
        tmp_root = os.environ.get("SLURM_TMPDIR") or None
        with tempfile.TemporaryDirectory(prefix="wl_ood_", dir=tmp_root) as td:
            maps = os.path.join(td, "maps.npy")
            out = os.path.join(td, "out")
            np.save(maps, x)
            # the bundle's own entry point, with no inherited JP_* override able to redirect it
            env = {k: v for k, v in os.environ.items() if not k.startswith("JP_")}
            cmd = [sys.executable, os.path.join(HERE, "run_package.py"), "--maps", maps,
                   "--out", out, "--tier", self.tier]
            p = subprocess.run(cmd, env=env, cwd=HERE)
            if p.returncode != 0:
                raise RuntimeError(f"run_package.py failed with exit code {p.returncode}")
            s = np.load(os.path.join(out, "ood_scores.npy")).astype(np.float64)
        assert s.shape == (n,), (s.shape, n)
        assert np.all(np.isfinite(s)), "non-finite ood score"
        return s

    def predict_result(self, test_data):
        """The public phase's result.json schema: {"ood_scores": [...]}."""
        return {"ood_scores": [float(v) for v in self.predict(test_data)]}


if __name__ == "__main__":
    # python model.py MAPS.npy OUT.json -- convenience CLI mirroring the kit contract
    arr = np.load(sys.argv[1])
    res = Model().fit().predict_result({"data": arr})
    json.dump(res, open(sys.argv[2], "w"))
    print(f"[+] {len(res['ood_scores'])} scores -> {sys.argv[2]}")
