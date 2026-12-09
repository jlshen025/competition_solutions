"""testmaps.py -- one place that decides WHICH maps file the `test` split reads.

WHY.  The final evaluation scores a PRIVATE holdout: the organizers hand over maps, not my cached
feature arrays.  Every extractor (`features2.py`, `scattering.py`, `embed_cnn.py`) hardcoded the
public Phase-2 test file, so the whole pipeline could only ever be pointed at the 10,000 public
maps.  This makes the target overridable in ONE place, so the same verified pipeline can score an
arbitrary maps file with no other change.

USAGE: set `JP_TESTMAPS=/path/to/maps.npy`.  Unset, every caller reads exactly the file it always
read, so the override is a strict no-op on the public path -- which is the gate: with JP_TESTMAPS
unset the regenerated features must be BIT-IDENTICAL to the cached ones.

WHY AN ENV VAR AND NOT A FLAG.  Standing project rule, learned twice at the cost of a job each: an
input added to an existing script goes in the ENVIRONMENT, never on argv -- an optional positional
gets swallowed when two features both want "the last arg", and an existing one gets silently reused
for a second meaning.  An env var cannot collide with an argument that already means something.

GATE 1 (per-map independence): this only selects a FILE.  It changes no statistic, no threshold and
no reference; every threshold still comes from training maps.
"""
import os

DEFAULT_TEST = "WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy"


def test_maps_path(data_dir):
    """Absolute path to the maps the `test` split should read.

    `JP_TESTMAPS` overrides; otherwise the public Phase-2 test file under `data_dir`.
    A set-but-missing override is a hard error -- silently falling back to the public maps would
    score the wrong dataset and look like a successful run.
    """
    override = os.environ.get("JP_TESTMAPS", "").strip()
    if override:
        if not os.path.exists(override):
            raise FileNotFoundError(
                f"JP_TESTMAPS={override!r} does not exist. Refusing to fall back to the public "
                f"test set: that would silently score the wrong maps.")
        return override
    return os.path.join(data_dir, DEFAULT_TEST)
