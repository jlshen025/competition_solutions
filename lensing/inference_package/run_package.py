"""run_package.py -- the BUNDLE's entry point: raw maps -> ood_scores.npy + result.json.

    python run_package.py --maps MAPS.npy --out OUT_DIR [--tier full|msma1|nomsma_stein|nomsma|base]

`--tier` (default `full`, the deliverable) only shrinks or drops legs (msma ~2/3 of the runtime, Stein
~1/3); the README's "Runtime tiers" table gives each tier's measured cost and public score.

MAPS.npy is (N, 132019) float16/float32: the survey pixels of each map, flattened under the
organizer-supplied WIDE12H_bin2_2arcmin mask (which ships in `assets/`, so no external data root
is required).  OUT_DIR gets `ood_scores.npy` (N, float64, higher = more OoD) and `result.json`
in the public phase's submission schema.

WHY A WRAPPER AND NOT "just call deployall.py".  Three things must be true at once and were not:
the bundle must be its own asset root (assets are copied FLAT by basename, while the source tree
keeps them under results/<run>/), every extractor leg must read ONE data root, and the
base-specific lift constant must not be retyped by hand.  This file fixes all three from the
MANIFEST that was written beside the gated bytes, so a caller supplies only maps and an output
directory.

GATE 1 (per-map independence): this sets paths and nothing else.  Every threshold, weight and
reference in the package was fitted on TRAINING maps before any evaluation map was read, and each
map's score is a function of that one map's pixels (verified end to end: E348 flag-set equality
and batch invariance).
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TIERS = ("full", "msma1", "nomsma_stein", "nomsma", "base")       # == deployall.TIERS (asserted there too)
MSMA_SPEC_BY_TIER = {"full": "msma_spec.json", "msma1": "msma_spec_msma1.json"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", required=True, help="(N, 132019) .npy of masked survey pixels")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--assets", default=os.path.join(HERE, "assets"))
    ap.add_argument("--scripts", default=os.path.join(HERE, "scripts"))
    ap.add_argument("--manifest", default=os.path.join(HERE, "MANIFEST.json"))
    ap.add_argument("--tier", default="full", choices=TIERS,
                    help="runtime tier (README 'Runtime tiers'): full = the deliverable; msma1 / "
                         "nomsma_stein / nomsma / base cut runtime by shrinking or dropping legs")
    a = ap.parse_args()

    maps = os.path.abspath(a.maps)
    out = os.path.abspath(a.out)
    assets = os.path.abspath(a.assets)
    scripts = os.path.abspath(a.scripts)
    assert os.path.exists(maps), f"--maps {maps} does not exist"
    for need in ("best9_model.npz", "hinge_deploy.json", "cnn.pt",
                 "sigma_ref_features2.json", "WIDE12H_bin2_2arcmin_mask.npy"):
        p = os.path.join(assets, need)
        assert os.path.exists(p), f"asset missing from the bundle: {p}"
    spec_p = os.path.join(assets, MSMA_SPEC_BY_TIER.get(a.tier, "msma_spec.json"))
    if a.tier == "msma1":
        assert os.path.exists(spec_p), f"tier msma1 needs {spec_p}"
    if a.tier in MSMA_SPEC_BY_TIER and os.path.exists(spec_p):
        for m in json.load(open(spec_p))["members"]:
            for fn in (m["ckpt"], m["ref"]):
                assert os.path.exists(os.path.join(assets, fn)), f"msma member missing: {fn}"
    aspec_p = os.path.join(assets, "act_spec.json")
    if os.path.exists(aspec_p):
        asp = json.load(open(aspec_p))
        fns = ([m["model"] for m in asp["members"] if m.get("kind") != "gradnorm"]
               if "members" in asp else [asp["model"]])
        for fn in fns + [asp["cnn_ckpt"]]:
            assert os.path.exists(os.path.join(assets, fn)), f"act leg file missing: {fn}"
    entry = os.path.join(scripts, "deployall.py")
    assert os.path.exists(entry), f"entry point missing from the bundle: {entry}"

    # The lift constant is BASE-SPECIFIC (best9 23.589659 vs recipe12 26.016466).  Read it from
    # the manifest written beside the gated bytes; deployall additionally asserts it against the
    # value stored inside best9_model.npz, so a stale manifest cannot ship a mis-scaled arm.
    man = json.load(open(a.manifest))
    lift = repr(float(man["lift_best9_base"]))

    env = dict(os.environ)
    env["JP_ASSET_DIR"] = assets
    env["JP_LIFT"] = lift
    env.pop("JP_REF_BASE", None)
    env.pop("JP_REF_FLAG", None)
    env.pop("JP_SKIP_EXTRACT", None)
    env.pop("JP_MSMA_SPEC", None)   # the bundle's msma leg comes from assets/msma_spec.json only
    env.pop("JP_REF_MSMA", None)
    env.pop("JP_ACT_SPEC", None)    # the bundle's act leg comes from assets/act_spec.json only
    env.pop("JP_REF_ACT", None)
    env["JP_TIER"] = a.tier
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, entry, out, maps, assets, assets]
    print(f"[*] JP_ASSET_DIR={assets}\n[*] JP_LIFT={lift}\n[*] JP_TIER={a.tier}\n"
          f"    $ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, env=env, cwd=scripts)
    if p.returncode != 0:
        raise SystemExit(f"deployall failed ({p.returncode})")

    import numpy as np
    s = np.load(os.path.join(out, "ood_scores.npy"))
    json.dump({"ood_scores": [float(v) for v in s]},
              open(os.path.join(out, "result.json"), "w"))
    print(f"[+] wrote {out}/ood_scores.npy and result.json ({len(s)} maps)", flush=True)


if __name__ == "__main__":
    main()
