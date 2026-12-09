"""jpsave.py -- the persistence layer the `best9` / `joint2_add` lineage never had.

WHY THIS EXISTS.  `jointprof.py` FITS every constant of the best9 arm (8 per-draw CNN detectors,
8 disagreement detectors with 7 ridge views each, 9 matched-filter direction sets, the b1
detector, ~40 standardisation pairs and the 9 fused weights) and then throws the FIT away: all it
persists is score VECTORS.  So the strongest base in the project could not be deployed as a
FUNCTION of raw maps, and the owed final-eval package had to ship the weaker `recipe12` base
instead -- measured at -0.00733 on the server (sub 929147 `pkgfinal` vs the best9-based arms), paid
on the PRIVATE artifact that actually decides.

WHY A RECORDER AND NOT A REVERSE-EXTRACTOR.  The recipe12 packaging turned up FOUR fitted
constants that no cached-path check could see (E295's four `avg()` slot z-scores outside all 540
stored arrays; cached test-length vectors standing in for columns; `Edge._scale` defaulting to
1.0; a partial-batch cuDNN algorithm change).  Every one of them was invisible from outside the
function that fitted it.  The only construction immune to that class is for the code that FITS to
be the code that SAVES -- which is what this module makes cheap, and why the jointprof hooks are
one line each at the exact point of fit.

INERT UNLESS ASKED.  `STORE.on` is False unless `JP_SAVE` names a directory, and every method
returns immediately when off.  With `JP_SAVE` unset, jointprof.py is byte-for-byte the pipeline
A141 proved reproduces `scores_joint2_add.npy` at max|d| = 0.000e+00.

GATE 1.  Everything recorded here is fitted on TRAINING maps only; the single public-set-fitted
object is `weights` (9 numbers, declared, READ at deploy and never re-optimised).
"""
import os

import numpy as np

# The four arrays that fully determine a fitted ChiSquareOoD's per-map surface when
# use_logdet=False -- which is true of every detector on the joint2_add path.  `logdets` is
# deliberately NOT stored: storing it would invite a deploy path that adds it back.
DET_KEYS = ("mu0", "sd0", "means", "icovs")


class Store:
    """Write-once key/array store, saved as one .npz."""

    def __init__(self, path=None):
        p = path if path is not None else os.environ.get("JP_SAVE", "")
        p = str(p).strip()
        self.path = p or None
        self.on = self.path is not None
        self.d = {}

    # ---- primitives ---------------------------------------------------------------------
    def put(self, key, value):
        if not self.on:
            return
        assert key not in self.d, f"jpsave: duplicate key {key!r} -- a hook fired twice"
        a = np.asarray(value)
        assert a.size > 0, f"jpsave: empty array for {key!r}"
        assert np.all(np.isfinite(a.astype(np.float64))) if a.dtype.kind in "fc" else True, \
            f"jpsave: non-finite values in {key!r}"
        self.d[key] = a

    def zc(self, name, m, i):
        """A (median, IQR-like) standardisation pair produced by predict_band.zc."""
        if not self.on:
            return
        assert float(i) != 0.0, f"jpsave: zero scale for {name!r}"
        self.put(f"{name}.zc", np.array([float(m), float(i)], float))

    def det(self, name, det):
        """A fitted ChiSquareOoD.  Refuses a logdet detector: the deploy path has no such branch."""
        if not self.on:
            return
        assert getattr(det, "use_logdet", True) is False, (
            f"jpsave: detector {name!r} has use_logdet=True; the best9 deploy path computes "
            f"chi2 surfaces WITHOUT the volume term and would silently disagree")
        for k in DET_KEYS:
            self.put(f"{name}.{k}", getattr(det, k))

    def ridge(self, name, p):
        """A profshape2.ridge_fit tuple (W, b, mu, sd), stored component-wise."""
        if not self.on:
            return
        assert len(p) == 4, (name, len(p))
        for j, part in enumerate(p):
            self.put(f"{name}.{j}", part)

    def filt(self, name, det, keep, A, m, i):
        """One jointprof.build_filter: its detector, its keep mask, its per-cosmology filter
        directions and its global standardisation.  No per-cosmology (fmu, fsd) exists in this
        lineage -- that is a recipe12-only correction, and assuming one here would rescale the
        highest-weighted column of the arm (filter, w=3.828)."""
        if not self.on:
            return
        self.det(name, det)
        self.put(f"{name}.keep", np.asarray(keep, bool))
        self.put(f"{name}.A", np.asarray(A, float))
        self.zc(name, m, i)

    # ---- output -------------------------------------------------------------------------
    def save(self, name="best9_model.npz"):
        if not self.on:
            return None
        os.makedirs(self.path, exist_ok=True)
        out = os.path.join(self.path, name)
        np.savez(out, **self.d)
        print(f"[+] jpsave: wrote {out} with {len(self.d)} arrays "
              f"({sum(a.nbytes for a in self.d.values())/1e6:.1f} MB)", flush=True)
        return out


STORE = Store()
