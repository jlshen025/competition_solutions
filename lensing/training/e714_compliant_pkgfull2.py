"""e714_compliant_pkgfull2.py OUT -- e711 generalised (10-07): any COMPLIANT candidate assets dir, materialised + run.

Same chain as e711 (mkpackage with the cand_xcf10j05 Stein spec -> make_bundle -> compliant_overlay.overlay -> the
bundle's OWN run_package.py, full tier, source tree unreachable, on the 10k public maps as INFERENCE INPUT ONLY), but
the candidate is named by env:
  JP_ASSETDIR  dir holding best9_model.npz + hinge_deploy.json + compliant.json (e.g. e713_hullmargin_s0/eq_hullm)
  JP_ARM       the candidate's cache-arithmetic arm (.npy): rel max|d| < 1e-6, 0 top-K swaps at K 2900/3048/3312/3800
  JP_FLAGREF   expected flag vector (.npy) or 'none' (all False)
  JP_CTL       a control arm (.npy) the run must NOT match at K = 3048 (e.g. the same weights' hinge-none arm)
legs (msma / act / stein) vs e517_pkgfull_xcf10j05_s0 pkgout reported.  COMPLIANCE_GATES.md written into OUT/bundle
(doc only; MANIFEST assets/code sha re-verified after); package_any wraps ood_scores as a result zip.
GATE 1: the bundle scores each map alone; this job fits nothing.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("JP_PKG_STEIN_SPEC", os.path.join(HERE, "package", "cand_xcf10j05", "stein_spec.json"))
sys.path.insert(0, HERE)
import compliant_overlay as CO  # noqa: E402
import e400_bundlegate as BG  # noqa: E402

R = os.path.join(HERE, "results")
OLD =os.path.join(R, "e517_pkgfull_xcf10j05_s0", "pkgout")
KS = (2900, 3048, 3312, 3800)


def topk_swaps(a, b, K):
    ta = set(np.argsort(-a, kind="stable")[:K].tolist())
    tb = set(np.argsort(-b, kind="stable")[:K].tolist())
    return len(ta - tb)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(out):
    adir, arm_p, flag_p, ctl_p = (os.environ[k] for k in ("JP_ASSETDIR", "JP_ARM", "JP_FLAGREF", "JP_CTL"))
    cand = os.path.basename(adir.rstrip("/"))
    os.makedirs(out, exist_ok=True)
    work = os.environ.get("SLURM_TMPDIR", out)
    t0 = time.time()
    res = {"cand": cand, "assetdir": adir, "arm": arm_p, "flagref": flag_p, "ctl": ctl_p,
           "stein_spec_src": os.environ["JP_PKG_STEIN_SPEC"]}
    bundle = BG.build_bundle(os.path.join(out, "bundle"), os.path.join(work, "pkgstage"))
    sspec = json.load(open(os.path.join(bundle, "assets", "stein_spec.json")))
    assert sspec == json.load(open(res["stein_spec_src"])), "the bundle's stein_spec is not the candidate's"
    assert not any(t.get("kind") == "tta" for t in sspec.get("wit", {}).get("terms", [])), "tta term present"
    man = CO.overlay(bundle, adir)
    res["lift"] = man["lift_best9_base"]
    res["n_hinge_rules"] = man["compliance"]["n_hinge_rules"]
    run_out = os.path.join(out, "pkgout")
    # run a COPY so the persisted OUT/bundle stays pristine (an in-place run writes __pycache__, KF42)
    runb = os.path.join(work, "bundle_run")
    shutil.rmtree(runb, ignore_errors=True)
    shutil.copytree(bundle, runb)
    p = BG.run_bundle(runb, BG.TEST, run_out)
    res["run_returncode"] = p.returncode
    sys.stdout.write(p.stdout[-4000:] + "\n")
    if p.returncode != 0:
        sys.stderr.write(p.stderr[-6000:] + "\n")
        json.dump(res, open(os.path.join(out, "e714.json"), "w"), indent=1)
        raise SystemExit("bundle run failed")
    res["run_seconds"] = round(time.time() - t0, 1)
    s = np.load(os.path.join(run_out, "ood_scores.npy")).astype(np.float64)
    assert s.shape == (10000,) and np.isfinite(s).all(), s.shape
    ref = np.load(arm_p).astype(np.float64)
    other = np.load(ctl_p).astype(np.float64)
    res["rel_vs_e709"] = float(np.max(np.abs(s - ref)) / (ref.max() - ref.min()))
    for K in KS:
        res[f"swaps_K{K}"] = topk_swaps(s, ref, K)
    res["worst_swaps"] = max(res[f"swaps_K{K}"] for K in KS)
    res["ctl_other_hinge_swaps_K3048"] = topk_swaps(s, other, 3048)
    fl = np.load(os.path.join(run_out, "flag.npy")).astype(bool)
    want = np.zeros(len(s), bool) if flag_p == "none" else np.load(flag_p).astype(bool)
    res["flag_setdiff"] = int((fl != want).sum())
    res["flagged"] = int(fl.sum())
    for leg in ("msma", "act", "stein"):
        a = np.load(os.path.join(run_out, f"{leg}.npy")).astype(np.float64)
        b = np.load(os.path.join(OLD, f"{leg}.npy")).astype(np.float64)
        res[f"{leg}_maxabs_vs_old_pkgout"] = float(np.max(np.abs(a - b)))
    dj = json.load(open(os.path.join(run_out, "deploy_all.json")))
    for leg in ("msma", "act", "stein"):
        res[f"{leg}_leg_seconds"] = dj.get(leg, {}).get("seconds")
    res["gate_ok"] = bool(res["worst_swaps"] == 0 and res["rel_vs_e709"] < 1e-6 and res["flag_setdiff"] == 0
                          and res["ctl_other_hinge_swaps_K3048"] > 0)
    np.save(os.path.join(out, "pkgcompliant.npy"), s)
    # doc-only gate record inside the bundle; assets/code bytes re-verified against the MANIFEST afterwards
    man2 = json.load(open(os.path.join(bundle, "MANIFEST.json")))
    lines = ["# COMPLIANCE_GATES -- the run that materialised this bundle (e714, %s)" % cand, "",
             "The bundle's own entry point (`run_package.py`, full tier, source tree unreachable) on the 10,000 public "
             "maps used as INFERENCE INPUT ONLY, compared with the candidate's arithmetic from cached features:", "",
             "| check | result |", "|---|---|",
             f"| scores vs arithmetic (max abs diff / range) | {res['rel_vs_e709']:.3e} |",
             "| top-K set swaps at K = 2900/3048/3312/3800 | " + "/".join(str(res[f'swaps_K{K}']) for K in KS) + " |",
             f"| hull flags vs the hinge-half gate (set differences) | {res['flag_setdiff']} ({res['flagged']} flagged) |",
             f"| control: the other hinge's arm at K = 3048 (must differ) | {res['ctl_other_hinge_swaps_K3048']} swaps |",
             f"| msma / act / stein legs vs the previous lineage's legs (max abs diff) | "
             f"{res['msma_maxabs_vs_old_pkgout']:.3e} / {res['act_maxabs_vs_old_pkgout']:.3e} / "
             f"{res['stein_maxabs_vs_old_pkgout']:.3e} |",
             f"| run seconds (one L40S, incl. build) | {res['run_seconds']} |",
             f"| gate_ok | {res['gate_ok']} |", ""]
    open(os.path.join(bundle, "COMPLIANCE_GATES.md"), "w").write("\n".join(lines))
    bad = [a["path"] for a in man2["assets"]
           if sha(os.path.join(bundle, "assets", os.path.basename(a["path"]))) != a["sha256"]]
    bad += [c["path"] for c in man2["code"]
            if sha(os.path.join(bundle, "scripts", os.path.basename(c["path"]))) != c["sha256"]]
    pyc = [os.path.join(r, f) for r, _, fs in os.walk(bundle) for f in fs if f.endswith(".pyc")]
    res["sha_mismatches"], res["pyc_files"] = bad, pyc
    res["gate_ok"] = bool(res["gate_ok"] and not bad and not pyc)
    json.dump(res, open(os.path.join(out, "e714.json"), "w"), indent=1)
    open(os.path.join(out, "summary.txt"), "w").write(
        "\n".join(f"{k} {res[k]}" for k in ("cand", "gate_ok", "rel_vs_e709", "worst_swaps",
                                             "ctl_other_hinge_swaps_K3048", "flag_setdiff", "flagged",
                                             "msma_maxabs_vs_old_pkgout", "act_maxabs_vs_old_pkgout",
                                             "stein_maxabs_vs_old_pkgout", "run_seconds", "lift")) + "\n")
    print(json.dumps(res, indent=1), flush=True)
    try:                                                                  # packaging is non-fatal
        r = subprocess.run([sys.executable, os.path.join(HERE, "package_any.py"), out, R,
                            f"pkgcompliant={os.path.basename(out.rstrip('/'))}/pkgcompliant.npy"],
                           capture_output=True, text=True)
        sys.stdout.write(r.stdout[-800:] + r.stderr[-400:] + f"\n[*] package_any rc={r.returncode}\n")
    except Exception as e:
        print(f"[!] package_any raised {e!r}", flush=True)
    assert res["gate_ok"], "compliant full-bundle gate FAILED"


if __name__ == "__main__":
    main(sys.argv[1])
