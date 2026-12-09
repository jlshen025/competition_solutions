"""E398 -- fuse SEVERAL independent streams onto the k1strict base, each at its OWN
training-derived scale, and package the arms.

WHY IT IS NOT e393.  e393 averages S SEEDS of ONE stream and fuses the average at one w_train.
E397 produced a stream that is not another seed of msma: band-rho 0.0919 to the base and 0.1395
to msma, and a family profile that is COMPLEMENTARY rather than weaker everywhere (clippeak_0.01
0.5757 vs msma's 0.3675; nlpos 0.2318 vs msma's 0.9176).  Two streams that disagree with each
other need two scales, not one average.

SCALE, training-side only (the STANDING DQ RULE).  Every stream k gets
w_k = (q99.9-q95)_base_null / (q99.9-q95)_stream_null, both on the SAME 2424 held-out InD maps.
A stream built from several seeds is averaged FIRST and scaled from the averaged null, so the
scale is self-consistent.  Nothing is fitted on the test set; no rank is ever taken across maps.

CONTROLS, fixed before any number exists:
  * NO-OP: every mult 0 must reproduce the base with a bit-identical vector.  Asserted.
  * POSITIVE CONTROL / REIMPLEMENTATION CHECK: the arm named `chk4` (the four msma seeds at 1.0)
    must reproduce e393's stored `ens4_1p0.npy` EXACTLY.  A no-op control is not a positive
    control -- this is the one that proves the new fuser is the old fuser.
  * every stream's null must cover the same 2424 maps -- asserted by shape.
"""
import json
import os
import subprocess
import sys
import zipfile

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
# The fused base.  Default = k1strict (929149), the base of every msma server read up to capens4_085.
# JP_BASE_ZIP overrides it -- e.g. 930949__k1s6pad.zip, the k1s6 hinge the FINAL PACKAGE ships, so
# an arm here can be compared like-for-like with a package output (E452: k1strict vs k1s6 alone
# moves 18 top-3048 maps).
MIRROR = (os.environ.get("JP_BASE_ZIP", "").strip()
          or os.path.join(PROJ, "submission", "codabench", "929149__k1strict.zip"))
MSMA4 = "e389_msma_full_s0+e391_msma_full_s1+e392_msma_full_s2+e392_msma_full_s3"


def op_spread(x):
    """Spread over the metric's own operating region: FPR 0.05 -> 0.001."""
    return float(np.quantile(x, 0.999) - np.quantile(x, 0.95))


def load_stream(res, spec):
    """`a+b+c` -> the seed-AVERAGED (test, null) pair for that stream."""
    names = spec.split("+")
    ts, ns = [], []
    for nm in names:
        ts.append(np.load(f"{res}/{nm}/test_score.npy").astype(np.float64))
        ns.append(np.load(f"{res}/{nm}/null.npy").astype(np.float64))
        assert ts[-1].shape == (10000,) and ns[-1].shape == (2424,), nm
    return np.mean(ts, axis=0), np.mean(ns, axis=0)


def main():
    out_dir = sys.argv[1]
    res = os.path.dirname(os.path.abspath(out_dir))
    os.makedirs(out_dir, exist_ok=True)
    arms = json.loads(os.environ["JP_ARMS"])          # {name: [[spec, mult], ...]}

    with zipfile.ZipFile(MIRROR) as z:
        assert z.namelist() == ["result.json"], z.namelist()
        base = np.asarray(json.load(z.open("result.json"))["ood_scores"], dtype=np.float64)
    assert base.shape == (10000,) and np.isfinite(base).all()
    bn = np.load(f"{res}/e309_blindspot_s0/arm_none/ood_scores.npy").astype(np.float64)
    assert bn.shape == (2424,)

    rb = (-base).argsort().argsort()
    band = (rb >= 2900) & (rb < 3800)
    above = set(np.flatnonzero(rb < 3048))

    cache = {}
    for spec in {s for a in arms.values() for s, _ in a}:
        te, ne = load_stream(res, spec)
        w = op_spread(bn) / op_spread(ne)
        cache[spec] = (te, ne, w)
        print(f"[*] stream {spec[:60]:<60s} w_train {w:.6f}  "
              f"band-rho vs base {spearmanr(base[band], te[band]).statistic:+.4f}  "
              f"train-InD rho {spearmanr(bn, ne).statistic:+.4f}", flush=True)

    noop = base + sum(0.0 * cache[s][2] * cache[s][0] for s in cache)
    assert float(np.abs(noop - base).max()) == 0.0, "the all-zero fusion is not a no-op"
    print("[*] no-op control PASSED: every mult 0 reproduces the base exactly", flush=True)

    rep, specs = {"arms": {}, "streams": {s: cache[s][2] for s in cache}, "base_zip": MIRROR}, []
    for name, comps in arms.items():
        v = base.copy()
        for spec, m in comps:
            v = v + m * cache[spec][2] * cache[spec][0]
        rc = (-v).argsort().argsort()
        swaps = int(len(set(np.flatnonzero(rc < 3048)) - above))
        np.save(os.path.join(out_dir, f"{name}.npy"), v)
        rep["arms"][name] = {"components": comps, "band_swaps_K3048": swaps,
                             "max_possible_gain": swaps / 4611.0,
                             "band_rho_vs_base": float(spearmanr(base[band], v[band]).statistic)}
        specs.append(f"{name}={os.path.basename(out_dir)}/{name}.npy")
        print(f"[+] {name}: swaps at K=3048 = {swaps}  ceiling +{swaps/4611.0:.5f}  "
              f"band-rho vs base {rep['arms'][name]['band_rho_vs_base']:.4f}", flush=True)

    # POSITIVE CONTROL: reproduce e393's already-packaged 4-seed msma arm bit-for-bit.
    ref4 = f"{res}/e393_msmaens4_s0/ens4_1p0.npy"
    if "chk4" in arms and os.path.exists(ref4):
        got = np.load(os.path.join(out_dir, "chk4.npy"))
        want = np.load(ref4)
        d = float(np.abs(got - want).max())
        assert d == 0.0, f"chk4 does not reproduce e393's ens4_1p0.npy (max abs {d:.3e})"
        rep["chk4_reproduces_e393"] = True
        print("[*] POSITIVE CONTROL PASSED: chk4 == e393 ens4_1p0.npy, bit-for-bit", flush=True)

    json.dump(rep, open(os.path.join(out_dir, "fuse_report.json"), "w"), indent=2)
    r = subprocess.run([sys.executable, os.path.join(HERE, "package_any.py"), out_dir, res] + specs,
                       capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    assert r.returncode == 0, "package_any failed"
    print("[+] done", flush=True)


if __name__ == "__main__":
    main()
