"""mkpackage.py OUT_DIR -- freeze the final-eval package: manifest + README + bundler.

The organizers' packaging FORMAT is still unpublished (forum 2707), so this does not guess at a
container.  It writes the three things a format change cannot invalidate:

  MANIFEST.json  every asset the deploy path reads, with size + sha256, so the bundle can be
                 re-verified byte-for-byte after any copy or purge;
  README.md      the contract (entry point, inputs, outputs, per-map-independence argument) with
                 every verification number READ FROM THE GATE ARTIFACTS, never retyped;
  make_bundle.sh materialises a self-contained copy on demand -- the assets live in the project
                 tree already and duplicating ~100 MB before it is needed only burns shared quota.

Run it after the gates pass; re-run it after any asset changes, since the sha256s bind the bundle
to the exact bytes that were gated.
"""
import hashlib
import json
import os
import sys

import pkgclosure as PKGC

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")

# (role, path relative to the project tree)
ASSETS = [
    ("base model (407 arrays: every fitted constant of the best9 v = T_ @ w; A142)",
     "scripts/results/e323_best9persist_s0/best9_model.npz"),
    ("hinge bundle (6 frozen k1s6 rules, lambda, SIG, edge scale ratios) -- THE EXACT BYTES "
     "deployall.py consumed in the E348 end-to-end gate",
     "scripts/results/e348_k1s6_e2e_s0/hinge/hinge_deploy.json"),
    ("CNN checkpoint for the 64-d embedding (band=high, sigma=12.0)",
     "scripts/results/cnnband_high12_w32_e12_s0/cnn.pt"),
    ("features2 reference sigma (5 cosmologies x 32 TRAIN maps)",
     "scripts/results/feat2_extract_s0/sigma_ref_features2.json"),
    ("survey mask (1424x176 bool, sum == 132019) -- organizer-supplied, ABSOLUTE path",
     os.path.join(os.environ.get("LENSING_DATA_DIR", "data"), "WIDE12H_bin2_2arcmin_mask.npy")),
]
# THE MSMA LEG (E412): shipped iff scripts/package/msma_spec.json exists.  deployall enables the
# leg from `assets/msma_spec.json`, so spec + every member it names must ride as assets.
# JP_PKG_MSMA_SPEC (a file literally named msma_spec.json, anywhere under the project) packages a
# CANDIDATE spec without touching the deliverable one; a member's optional `asset_dir` (relative to
# scripts/results) says where its ckpt/ref live (default: the E412-gated e409 pkg dir).
MSMA_SPEC = (os.environ.get("JP_PKG_MSMA_SPEC", "").strip()
             or os.path.join(HERE, "package", "msma_spec.json"))
assert os.path.basename(MSMA_SPEC) == "msma_spec.json", MSMA_SPEC
MSMA = json.load(open(MSMA_SPEC)) if os.path.exists(MSMA_SPEC) else None
if MSMA is not None:
    ASSETS.append(("msma leg spec: weight (training-derived), mult, members (E411/E412)",
                   os.path.relpath(os.path.realpath(MSMA_SPEC),
                                   os.path.realpath(os.path.join(HERE, "..")))))
    for _m in MSMA["members"]:
        _d = _m.get("asset_dir", "e409_msmadeploy_s0/pkg")
        for _k in ("ckpt", "ref"):
            ASSETS.append((f"msma member {_k} -- rebuilt + gated from raw maps in E412",
                           f"scripts/results/{_d}/{_m[_k]}"))
# THE ACT LEG (E470): shipped iff scripts/package/act_spec.json exists (JP_PKG_ACT_SPEC packages a
# candidate).  deployall enables it from `assets/act_spec.json`; the spec + its readout model ride
# as assets (the CNN checkpoint it names is the base's own `cnn.pt`, already an asset above).
ACT_SPEC = (os.environ.get("JP_PKG_ACT_SPEC", "").strip()
            or os.path.join(HERE, "package", "act_spec.json"))
assert os.path.basename(ACT_SPEC) == "act_spec.json", ACT_SPEC
ACT = json.load(open(ACT_SPEC)) if os.path.exists(ACT_SPEC) else None
if ACT is not None:
    assert ACT["cnn_ckpt"] == "cnn.pt", "the act leg must read the base's own shipped cnn.pt"
    ASSETS.append(("act leg spec: weight (training-derived), mult, CNN taps, band (E470)",
                   os.path.relpath(os.path.realpath(ACT_SPEC),
                                   os.path.realpath(os.path.join(HERE, "..")))))
    for _m in (ACT["members"] if "members" in ACT else [ACT]):
        if _m.get("kind") == "gradnorm":        # no model file: re-uses the other members' readouts
            continue
        ASSETS.append((f"act leg readout model ({_m.get('kind', 'moments')}): per-stage PCA + "
                       "per-cosmology Gaussians, fit on 101x232 TRAINING maps",
                       f"scripts/results/{_m['asset_dir']}/{_m['model']}"))
# THE STEIN LEG (E531/E537): shipped iff scripts/package/stein_spec.json exists (JP_PKG_STEIN_SPEC,
# a file literally named stein_spec.json, packages a CANDIDATE without touching the deliverable).
# deployall enables it from `assets/stein_spec.json`.  Its members are msma checkpoints the msma leg
# already ships (asserted), so only the spec itself is an extra asset.
STEIN_SPEC = (os.environ.get("JP_PKG_STEIN_SPEC", "").strip()
              or os.path.join(HERE, "package", "stein_spec.json"))
assert os.path.basename(STEIN_SPEC) == "stein_spec.json", STEIN_SPEC
STEIN = json.load(open(STEIN_SPEC)) if os.path.exists(STEIN_SPEC) else None
if STEIN is not None:
    assert MSMA is not None, "the Stein leg reads checkpoints the msma leg ships"
    _shipped = {os.path.basename(_p) for _, _p in ASSETS}
    # e539 (09-25): a Stein member the msma leg does NOT ship (a Stein-only score net, e.g. the Phase-1-augmented
    # e415 nets) rides as its own asset from scripts/package/stein_members/<name> (a REAL file: realpath of a
    # symlink would rename the asset).  A spec whose members are all msma members (the shipped E577 build) takes
    # no branch here, so its bundle is byte-unchanged.
    for _m in STEIN["members"]:
        if _m not in _shipped:
            _src = os.path.join(HERE, "package", "stein_members", _m)
            assert os.path.isfile(_src) and not os.path.islink(_src), f"Stein member {_m}: no real file at {_src}"
            ASSETS.append((f"Stein-only score net {_m} (e389_msma.ScoreNet checkpoint; see stein_spec.json)",
                           os.path.relpath(os.path.realpath(_src), os.path.realpath(os.path.join(HERE, "..")))))
            _shipped.add(_m)
    # 10-06 (e700/e701): a "cs" witness term names its OWN coarse score net (key "ckpt"), shipped the same way from
    # scripts/package/stein_members/<name>.  A spec without a "cs" term takes no branch here (bundle byte-unchanged).
    for _t in STEIN.get("wit", {}).get("terms", []):
        if _t.get("kind") == "cs" and _t["ckpt"] not in _shipped:
            _src = os.path.join(HERE, "package", "stein_members", _t["ckpt"])
            assert os.path.isfile(_src) and not os.path.islink(_src), f"coarse Stein net {_t['ckpt']}: no file at {_src}"
            ASSETS.append((f"coarse-grained Stein score net {_t['ckpt']} (factor {_t['factor']}; e389_msma.ScoreNet "
                           f"checkpoint on {_t['factor']}x{_t['factor']} block means; steincoarse.py)",
                           os.path.relpath(os.path.realpath(_src), os.path.realpath(os.path.join(HERE, "..")))))
            _shipped.add(_t["ckpt"])
    assert all(_m in _shipped for _m in STEIN["members"]), (STEIN["members"], sorted(_shipped))
    assert all(k in STEIN for k in ("mu", "sd", "weight", "mult", "nprobe", "delta")), sorted(STEIN)
    ASSETS.append(("Stein leg spec: frozen TRAINING mu/sd of Z = (||eps_hat||^2 - tr J)/P, weight "
                   "(training-derived), mult, members, nprobe, delta (E531/E537)",
                   os.path.relpath(os.path.realpath(STEIN_SPEC),
                                   os.path.realpath(os.path.join(HERE, "..")))))
# RUNTIME TIER msma1 (run_package.py --tier msma1): a 1-member msma spec with its own training-
# derived weight.  Its member files are byte-identical to the full spec's first member (asserted),
# so only the spec itself is an extra asset.
MSMA1_SPEC = os.path.join(HERE, "package", "tiers", "msma_spec_msma1.json")
if MSMA is not None and os.path.exists(MSMA1_SPEC):
    _t1 = json.load(open(MSMA1_SPEC))
    assert len(_t1["members"]) == 1, _t1["members"]
    assert {k: _t1["members"][0][k] for k in ("ckpt", "ref", "asset_dir")} == {
        k: MSMA["members"][0].get(k) for k in ("ckpt", "ref", "asset_dir")}, (
        "tier msma1's member must be the full spec's first member (same files, same asset dir)")
    ASSETS.append(("runtime tier msma1 spec: 1 msma member at its own training-derived weight "
                   "(E454 fallback)", "scripts/package/tiers/msma_spec_msma1.json"))
ENTRY_MODULES = ["deployall"]
# Extras that no static edge can reach but the package still wants shipped.
#   mkslice   -- builds the slice the README's reproduction command scores; documentation, not
#                a runtime dependency.
#   statscreen -- reached statically (deployall -> hingedeploy), listed here only so the E346
#                note survives: the shipped k1s6 bundle names the `ss:nlo5` rule, and a bundle
#                whose hinge names a prefix whose module is absent dies at IMPORT with nothing
#                to diagnose.  It carries no fitted state.
EXTRA_CODE = ["mkslice.py", "statscreen.py"]


def code_list():
    """The module list, DERIVED from the entry point's need-graph and asserted complete.

    The hand-written list this replaces could only shrink quietly (`if os.path.exists` + no
    assert) and did: `bandpass.py`, `sharednoise.py` and `train_cnn.py` were missing from a
    bundle whose own `embed_cnn.py` imports two of them at top level.  Every gate passed because
    every gate ran the SOURCE tree.  Now the list is the closure, and anything the closure needs
    that is not on disk is a hard failure at packaging time.
    """
    need = PKGC.closure(HERE, ENTRY_MODULES)
    files = sorted({m + ".py" for m in need} | set(EXTRA_CODE))
    missing = [c for c in files if not os.path.exists(os.path.join(HERE, c))]
    assert not missing, f"module closure names files that do not exist: {missing}"
    covered = {c[:-3] for c in files}
    assert need <= covered, f"closure not covered by the shipped list: {sorted(need - covered)}"
    return files


CODE = None  # set in main() from code_list(); never a literal again


def sha(p, cap=1 << 30):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def entry(role, rel):
    p = rel if os.path.isabs(rel) else os.path.normpath(os.path.join(HERE, "..", rel))
    ok = os.path.exists(p)
    return {"role": role, "path": rel, "exists": ok, "bytes": os.path.getsize(p) if ok else 0,
            "sha256": sha(p) if ok else ""}


def load(*parts):
    p = os.path.join(R, *parts)
    return json.load(open(p)) if os.path.exists(p) else {}


def main():
    global CODE
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    CODE = code_list()
    print(f"[*] module closure over {ENTRY_MODULES}: {len(CODE)} files", flush=True)
    base = load("e323_best9persist_s0", "best9_deploy.json")
    hinge = load("e348_k1s6_e2e_s0", "hinge", "hinge_deploy.json")
    e348 = load("e348_k1s6_e2e_s0", "e348.json")
    full = e348.get("deployall", {})
    e347 = load("e347_k1s6_s0", "e346.json")
    ooc = load("e331_oocmatched_ctl_s0", "e325.json") or load("e330_oocmatched_rerun_s0",
                                                              "e325.json")

    man = {
        "arm": "best9_base + lambda * LIFT * k1s6_flag" + (
            f" + {MSMA['mult']} * {MSMA['weight']} * msma" if MSMA else "") + (
            f" + {ACT['mult']} * {ACT.get('w_c', ACT.get('weight'))} * act" if ACT else "") + (
            f" + {STEIN['mult']} * {STEIN['weight']} * stein" if STEIN else ""),
        "msma_leg": MSMA,
        "act_leg": ACT,
        "stein_leg": STEIN,
        "rule_set": "k1s6 -- 6 rules at fixed hull depth k=1 (ord:exc5, an:rowpsd_b0, sf:cneg_4, "
                    "ss:nlo5, an:r32_std, an:r64_std). Parent k1strict (8 rules) is the PUBLIC "
                    "held-best at 0.68710; this package drops an:r64a_absmax and sf:cneg_5, the "
                    "sole flaggers of k1strict's 2 false positives on the 4000 ORGANIZER-noised "
                    "in-distribution maps (E346 attribution, E347 re-measurement: k1s6 is 0/4000).",
        "why_k1s6_not_k1strict": (
            "E351's 3-point same-checkpoint bracket priced the trade EXACTLY on the server: "
            "k1strict 1478 flags 0.68710 / k1s7 1456 0.68672 / k1s6 1449 0.68615. Full "
            "sigma-robustness plus 0/4000 organizer false positives costs -0.00095 public "
            "(0.14% relative) and buys elimination of 2.69 expected in-distribution false "
            "positives = HALF the 5.4-map FPR=0.001 budget, on a holdout the organizers say "
            "should not be assumed to match the public set."),
        "organizer_noised_false_positives_per_4000": {
            "k1strict_8rule": e347.get("fp_organizer_k1strict"),
            "k1s6_6rule_SHIPPED": e347.get("fp_organizer_k1s7"),
            "n_organizer_maps": e347.get("n_organizer")},
        "lambda": hinge.get("lambda"),
        "lift_best9_base": 23.58965913285799,
        "lift_recipe12_base_DO_NOT_USE_HERE": 26.016466,
        "base_swap_09_17": {
            "why": ("sub 929147 `pkgfinal` measured the recipe12 base at -0.00733 against the "
                    "best9-based arms on the server, and E327 measured best9's out-of-construction "
                    "deep tail TIGHTER at a matched null (0.200% vs 0.350% beyond p99.9 on 4000 "
                    "organizer-noised InD maps). Both axes favour best9."),
            "fallback_recipe12_base": "scripts/results/e295_recipe12_slotzc_s0/model.npz",
            "fallback_entry_lift": 26.016466,
            "ooc_best9_frac_gt_p999": ooc.get("e325_frac_gt_p999"),
            "ooc_recipe12_frac_gt_p999": (ooc.get("recipe12_E303") or {}).get("frac_gt_p999")},
        "entry": "python run_package.py --maps MAPS.npy --out OUT_DIR",
        "entry_in_source_tree": ("python scripts/deployall.py OUT_DIR MAPS.npy "
                                 "scripts/results/e323_best9persist_s0 "
                                 "scripts/results/e348_k1s6_e2e_s0/hinge "
                                 "(env: JP_LIFT=23.58965913285799)"),
        "input": "MAPS.npy  float16/float32 (N, 132019) -- survey pixels flattened under the mask",
        "output": ("OUT_DIR/ood_scores.npy  (N,) float64, higher = more OoD; "
                   "OUT_DIR/result.json  {\"ood_scores\": [...]} in the public phase's schema"),
        "external_inputs": ("NONE beyond --maps. The survey mask ships in assets/ and is the only "
                            "data-root file any extractor leg reads; JP_PDPS_TEST_ONLY removes "
                            "pdps2's training leg, which previously demanded an undeclared 6.8 GB "
                            "training array the deploy path never consumed."),
        "assets": [entry(r, p) for r, p in ASSETS],
        # No `if os.path.exists` filter: code_list() has already asserted every entry exists, and
        # the filter is exactly what let the list shrink silently.
        "code": [{"path": f"scripts/{c}", "sha256": sha(os.path.join(HERE, c)),
                  "bytes": os.path.getsize(os.path.join(HERE, c))} for c in CODE],
        "code_closure": {"entry_modules": ENTRY_MODULES, "extra": EXTRA_CODE,
                         "derived_by": "scripts/pkgclosure.py (imports at any depth + subprocess "
                                       "argv .py targets), asserted complete at package time"},
        "gates": {
            "base_half_A142_best9": {k: base.get(k) for k in
                                     ("max_abs_diff_vs_jointprof", "exact", "argsort_identical",
                                      "per_row_pure", "ctl_inert_max_abs_diff",
                                      "ctl_planted_max_abs_diff", "weights", "lift")},
            "hinge_half_O81_k1_lineage": {k: e347.get(k) for k in
                                ("gateA_set_equal", "gateA_cached_flagged", "gateA_recomposed_maxd",
                                 "gateB_batch_disagreements", "gateC_subset", "band_rho_k1s7_vs_"
                                 "k1strict", "reach_lost")},
            "end_to_end_E348_best9_k1s6_full10k": {k: full.get(k) for k in
                                ("n", "base_family", "pad_rows", "flagged", "flag_set_equal",
                                 "flag_only_cached", "flag_only_deploy",
                                 "base_max_abs_diff", "base_rel_diff", "base_order_identical",
                                 "base_worst_inversion", "flag_batch_invariant", "gate_ok")},
            "end_to_end_vs_cached_archive_E348": {
                "band_set_identical_THE_GATE": e348.get("vs_packaged_band_set_identical"),
                "note": ("The metric is rank-only over test ranks ~2900-3800, so top-K SET "
                         "identity across the ranks it reads IS the gate. `argsort_identical` "
                         "is FALSE and expected to be: the cached archive was built with a "
                         "PARTIAL final batch, so exactly its last 16 rows differ (up to "
                         "4.98e-2) while all 9984 prefix rows agree to <=2.0e-10. The PADDED "
                         "deployall output is the correct artifact and is what shipped."),
                "prefix_rows_agreeing": full.get("gate_prefix_rows"),
                "tail_rows_differing": full.get("tail_rows"),
                "tail_max_abs_diff": full.get("tail_max_abs_diff")},
        },
    }
    assert man["gates"]["base_half_A142_best9"].get("exact") is True, (
        "the best9 base gate is not EXACT in the artifact this manifest advertises")
    assert full.get("base_family") == "best9", (
        f"the end-to-end gate ran base_family={full.get('base_family')!r}, not best9 — the "
        f"manifest would advertise a gate that never tested the shipped base")
    # ARM-LEVEL constant, replacing the robust7-era `flagged == 1434`.  deployall's only other
    # frozen-constant assertion is the `ed` edge-ratio check, guarded by `if "ed" in hd.ex` — and
    # the k1 lineage uses ord/an/sf/ss only, so that check never fires here.  This is the
    # replacement: the shipped 6-rule bundle must flag exactly the gated count on the 10000 maps.
    assert full.get("flagged") == 1449 and full.get("flag_set_equal") is True, (
        f"end-to-end gate flagged={full.get('flagged')} set_equal={full.get('flag_set_equal')}; "
        f"the shipped k1s6 bundle is gated at 1449 flags with an equal flag set")
    assert len(hinge.get("rules", [])) == 6 and hinge.get("arm") == "k1_6rule", (
        f"the advertised hinge bundle is {hinge.get('arm')!r} with "
        f"{len(hinge.get('rules', []))} rules, not the gated 6-rule k1s6")
    json.dump(man, open(os.path.join(out, "MANIFEST.json"), "w"), indent=1)

    g = man["gates"]["end_to_end_E348_best9_k1s6_full10k"]
    b = man["gates"]["base_half_A142_best9"]
    msma_term = " + mult * weight * msma" if MSMA else ""
    msma_consts = f", mult = {MSMA['mult']}, weight = {MSMA['weight']}" if MSMA else ""
    msma_bullet = ("\n* `msma` -- the mean over %d independently seeded 6.16M-parameter "
                   "noise-conditional\n  score networks of a per-cosmology profiled chi2 on multiscale "
                   "score statistics (scores read at the\n  survey noise level and two higher levels, "
                   "extra noise seeded from the map's own bytes).  `weight`\n  matches its spread to "
                   "the base's on 2424 held-out TRAINING maps; `mult` is the dose.\n"
                   % len(MSMA["members"])) if MSMA else ""
    msma_term += " + mult_act * weight_act * act" if ACT else ""
    msma_consts += (f", mult_act = {ACT['mult']}, weight_act = "
                    f"{ACT.get('w_c', ACT.get('weight'))}" if ACT else "")
    _act_multi = bool(ACT and "members" in ACT)
    msma_bullet += ("* `act` -- the SAME CNN as the base's `cnn` column, read INSIDE, at the end of "
                    "each of its 5 resolution\n  stages"
                    + (" and two ways from ONE forward pass: (i) the survey-mask-weighted per-channel "
                       "mean and log-std\n  of the activation; (ii) the masked covariance of a fixed "
                       "32-channel projection -> log-variances\n  + cross-channel correlations (Gram "
                       "statistics).  Each: per stage the first principal axes (4 / 8,\n  fit on "
                       "TRAINING maps), a per-cosmology Gaussian chi2 minimised over the 101 training "
                       "cosmologies;\n  act = mean(weight_k * chi2_k) with member weights "
                       + ", ".join(f"{m['weight']}" for m in ACT["members"]) + "."
                       if _act_multi else
                       ": the survey-mask-weighted per-channel mean and log-std of the activation; "
                       "per stage the first\n  4 principal axes (fit on TRAINING maps), then a "
                       "per-cosmology Gaussian chi2 minimised over the 101\n  training cosmologies.")
                    + "  FP32, deterministic, no added noise.  `weight_act` matches the leg's "
                    "spread to\n  the base's on 2424 held-out TRAINING maps; `mult_act` is the "
                    "dose.\n") if ACT else ""
    msma_term += " + mult_st * weight_st * stein" if STEIN else ""
    msma_consts += (f", mult_st = {STEIN['mult']}, weight_st = {STEIN['weight']}" if STEIN else "")
    if STEIN and "pfw" in STEIN:
        _p = STEIN["pfw"]
        _terms = "; ".join(f"{t['stream']} (a = {float(t['a']):g}, w = {float(t['w']):.6g})" for t in _p["terms"])
        msma_bullet += ("* `stein` -- PROBE-FREE Stein-witness leg of `%s`, a Stein-only denoising score network trained on "
                        "InD TRAINING\n  maps at the survey noise level, evaluated at the data's own noise level (u = x / "
                        "sigma).  Stein's identity\n  E[n . g(u)] = E[div g(u)] holds for ANY smooth witness g, so one "
                        "forward pass gives centred gaps\n  G = (eps_hat . g - div g) / P for (i) the DILATION witness g = M "
                        "P u (global, over Fourier annuli |k| edges %s\n  cycles/px, and over bins of city-block distance to "
                        "the nearest unobserved pixel, lower edges %s px) and\n  (ii) the NONLINEAR witness g = M K phi(K u / "
                        "s) (phi = %s; K = Gaussian smoothing of width %s px) -- no\n  Jacobian probes.  Each block is "
                        "standardised against 16,160 TRAINING maps (|G - mu| / sd or a pooled\n  Mahalanobis distance); the "
                        "shipped stein = %.6g * sum_t a_t * w_t * z_t with terms %s (w_t match each\n  stream's spread to the "
                        "base's; the leading constant matches the total's spread to the 13-pass Stein mix's\n  on held-out "
                        "TRAINING maps).\n"
                        % (", ".join(STEIN["members"]), _p.get("kedges"), _p.get("edges"), _p.get("nlw_phis"),
                           _p.get("nlw_sigs"), float(_p["c"]), _terms))
    elif STEIN and "dil" in STEIN:
        _d = STEIN["dil"]
        msma_bullet += ("* `stein` -- Stein DILATION witness of `%s`, a Stein-only denoising score network trained on "
                        "InD TRAINING maps\n  at the survey noise level, at the data's own noise level (u = x / sigma): "
                        "Stein's identity with the\n  linear witness g(u) = M P u makes E[u . M P eps_hat] = tr(M P M) "
                        "in distribution, so W = u . eps_hat / P_pix\n  (and its splits over %d Fourier annuli, |k| "
                        "edges %s cycles/px, and %d bins of city-block distance to the\n  nearest unobserved pixel, "
                        "lower edges %s px) is a self-consistency gap needing ONE forward pass -- no\n  Jacobian probes. "
                        "zwg = |W - mu|/sd; zwb, zwe = pooled Mahalanobis distances of the band / edge gaps from\n  their "
                        "TRAINING mean (covariances over 16,160 TRAINING maps); the shipped\n  stein = %.6g * (%.4g * "
                        "w_zg * zwg + %.4g * w_zb * zwb + %.4g * w_ze * zwe)  (w_* match each stream's spread\n  to the "
                        "base's, and the leading constant the mix's spread to the 13-pass Stein mix's, on held-out "
                        "TRAINING maps).\n"
                        % (", ".join(STEIN["members"]), len(_d["kedges"]) + 1, _d["kedges"], len(_d["edges"]),
                           _d["edges"], float(_d["c"]), float(_d["a"][0]), float(_d["a"][1]), float(_d["a"][2])))
    elif STEIN:
        _stm = ", ".join(STEIN["members"])
        _stein_net = ("an msma member" if all(m.startswith("msma_") for m in STEIN["members"]) else
                      "a Stein-only denoising score network trained on InD TRAINING maps at the survey noise "
                      "level\n  (not an msma member)")
        msma_bullet += ("* `stein` -- Stein/SURE self-consistency of `%s`, %s, at the data's own noise level:\n"
                        "  Z = (||eps_hat||^2 - tr J) / P, which Stein's lemma makes zero-mean in distribution;\n"
                        "  tr J by %d Rademacher probes (CPU generator seeded from the map's own bytes) and a central\n"
                        "  finite difference (delta %g) of two forward passes.  zglob = |Z - mu| / sd with mu, sd "
                        "frozen\n  from 16,160 TRAINING maps.  `weight_st` matches the leg's spread to the base's on "
                        "2424 held-out\n  TRAINING maps; `mult_st` is the dose.\n"
                        % (_stm, _stein_net, int(STEIN["nprobe"]), float(STEIN["delta"])))
    if STEIN and "band" in STEIN:
        msma_bullet += ("  BAND SPEC (E556): the same two terms are also split over %d Fourier annuli "
                        "(|k| edges %s cycles/px,\n  Parseval), giving per-band gaps Z_b; zb1 = the "
                        "pooled Mahalanobis distance of (Z_b) from its TRAINING mean\n  (covariance over "
                        "16,160 TRAINING maps), and the shipped stein = %g * w_zg * |Z - mu|/sd + %g * "
                        "w_b1 * zb1\n  (w_zg = %.6g, w_b1 = %.6g, weight_st = 1).\n"
                        % (len(STEIN["band"]["kedges"]) + 1, STEIN["band"]["kedges"],
                           float(STEIN["band"]["share"]), 1.0 - float(STEIN["band"]["share"]),
                           float(STEIN["band"]["w_zg"]), float(STEIN["band"]["w_b1"])))
    if STEIN and "edge" in STEIN:
        _e = STEIN["edge"]
        msma_bullet += ("  EDGE SPEC (09-28, supersedes the band mix above): from the SAME network evaluations the "
                        "two terms are\n  also summed over %d bins of city-block distance to the nearest unobserved "
                        "pixel (lower edges %s px,\n  a fixed function of the survey mask); zedge = the pooled "
                        "Mahalanobis distance of those bin gaps from\n  their TRAINING mean (covariance over 16,160 "
                        "TRAINING maps), and the shipped\n  stein = %.6g * (%.4g * w_zg * zglob + %.4g * w_b1 * zb1 + "
                        "%.4g * w_e * zedge)  (w_e = %.6g;\n  the leading constant matches the mix's spread to the "
                        "band mix's on held-out TRAINING maps).\n"
                        % (len(_e["edges"]), _e["edges"], float(_e["c"]), float(_e["a"][0]), float(_e["a"][1]),
                           float(_e["a"][2]), float(_e["w_e"])))
    if STEIN and "nets" in STEIN:
        _e = STEIN["nets"][0]["edge"]
        msma_bullet += ("  SEED-ENSEMBLE SPEC (10-02, e594): the leg averages %d independently trained Stein score nets "
                        "(%s).\n  Each net n gives its own band+edge mix  c_n * (%.4g * w_zg * zglob + %.4g * w_b1 * zb1 "
                        "+ %.4g * w_e * zedge)\n  with ITS OWN frozen TRAINING constants (mu, sd, band/edge means and "
                        "covariances over 16,160 TRAINING\n  maps; Fourier annuli |k| edges %s cycles/px; mask-edge "
                        "distance bins %s px), and the shipped\n  stein = %.6g * mean_n(mix_n)  (ens_c matches the "
                        "ensemble's spread to the single-net mix's on held-out\n  TRAINING maps).\n"
                        % (len(STEIN["nets"]), ", ".join(STEIN["members"]), float(_e["a"][0]), float(_e["a"][1]),
                           float(_e["a"][2]), STEIN["nets"][0]["band"]["kedges"], _e["edges"],
                           float(STEIN["ens_c"])))
    if STEIN and "wit" in STEIN:
        _w = STEIN["wit"]
        _terms = "; ".join(f"{t['stream']} (a = {float(t['a']):g}, w = {float(t['w']):.6g})" for t in _w["terms"])
        msma_bullet += ("  WITNESS ADD-ONS (10-02, e599/e600, supersede the edge mix's leading constant): Stein's identity "
                        "E[n . g(u)] = E[div g(u)]\n  holds for ANY smooth witness g, so the same net also gives one-pass "
                        "gaps G = (eps_hat . g - div g) / P for\n  (i) the DILATION witness g = M P u (P = the Fourier "
                        "annuli and mask-edge-distance bins above: zwj = their pooled\n  Mahalanobis distance) and (ii) "
                        "NONLINEAR witnesses g = M K phi(K u / s) (K = Gaussian smoothing of width %s px,\n  phi = %s: zn_* "
                        "= the Mahalanobis distance of the gaps across smoothing scales); means and covariances over\n  "
                        "16,160 TRAINING maps.  The shipped stein = %.6g * (L050 mix without its constant + sum_t a_t * "
                        "w_t * z_t)\n  with terms %s (the leading constant matches the total's spread to the band mix's "
                        "on held-out TRAINING maps).\n"
                        % (_w.get("nlw_sigs"), _w.get("nlw_phis"), float(_w["c"]), _terms))
        if any(t["kind"] == "xw" for t in _w["terms"]):
            msma_bullet += ("  CROSS-SCALE quadratic witnesses (10-03, e615/e617, kind xw, steinxw.py): g = M K_a[(K_b u / s_b)"
                            "(K_c u / s_c)] for scale pairs b < c\n  over 0/1/2/4 px (zx_cf: outer smoothing a = the finer "
                            "scale b), div g in closed form; same one forward pass.\n")
        if any("cond" in t for t in _w["terms"]):
            msma_bullet += ("  COSMOLOGY-CONDITIONAL SCALE (10-03, e620/e622/e623, steintheta.py): a witness term marked cond "
                            "is divided by sqrt(q(theta_hat) / m2),\n  q = a smooth quadratic in the package CNN's own "
                            "(Om_hat, S8_hat) fitted to z^2 on the 16,160 TRAINING maps (floor 0.25 m2), so its InD\n  spread "
                            "is flat across the cosmology grid (5-fold leave-cosmologies-out lift 1.00 at q99).\n")
        if any(t["kind"] == "tta" for t in _w["terms"]):
            msma_bullet += ("  FLIP-STABILITY term (10-05, e638/e639, kind tta, steintheta.flips4): the package CNN's own "
                            "theta_hat on the map and on its\n  three D2 images (map AND survey mask flipped left-right, "
                            "up-down, rotated 180), D = theta_hat(flip) - theta_hat(map);\n  ztta_os = the Mahalanobis "
                            "distance of D's (Om, S8) columns vs the 16,160 TRAINING maps' D (an InD map's estimate\n  moves "
                            "under a flip in a learned, typical way; a map the CNN reads unlike InD moves atypically).  "
                            "3 extra CNN passes.\n")
    ts_p = os.path.join(HERE, "package", "tiers", "tier_scores.json")
    ts = json.load(open(ts_p)) if os.path.exists(ts_p) else {}
    rows = ["| tier | legs | public-phase server score | GPU (one L40S) / 10k maps | CPU / 10k maps |",
            "|---|---|---|---|---|"]
    for t in ("full", "msma1", "nomsma_stein", "nomsma", "base"):
        r = ts.get(t, {})
        sc = (f"{r['server']:.5f} (sub {r['sub']})" if r.get("server") is not None
              else "not server-read")
        rows.append(f"| `{t}` | {r.get('legs', '?')} | {sc} | ~{r.get('gpu_s_per_10k', '?')} s | "
                    f"~{r.get('cpu_h_per_10k', '?')} h |")
    TIER_TABLE = "\n".join(rows)
    man["runtime_tiers"] = ts
    json.dump(man, open(os.path.join(out, "MANIFEST.json"), "w"), indent=1)
    readme = f"""# Final-evaluation package -- NeurIPS 2026 Weak Lensing Uncertainty Challenge, Phase 2

`ood_scores[i]` is a pure function of map `i` alone.  Higher means more out-of-distribution.

## Run it

    python run_package.py --maps MAPS.npy --out OUT_DIR

`MAPS.npy` is `(N, 132019)` float16 or float32: the survey pixels flattened under
`assets/WIDE12H_bin2_2arcmin_mask.npy` (`mask.sum() == 132019`).  Output: `OUT_DIR/ood_scores.npy`
and `OUT_DIR/result.json` (`{{"ood_scores": [...]}}`).  `--maps` is the ONLY external input: every
asset resolves inside this directory and the lift constant is read from `MANIFEST.json`.
Dependencies: python >= 3.10, numpy, torch (a CUDA GPU is used when present).  Every leg runs
under torch deterministic mode (`scripts/detmode.py`), so a re-run is bit-identical.

GPU memory: on a card with >= ~36 GiB (L40S, A100, H100) the msma leg runs each 48-map batch in one
forward pass (peak allocation ~29 GB, measured).  On a smaller card it splits that forward into the
largest divisor of 48 that fits the card's total memory (`scripts/msmakd.py`, `micro_batch`); the
network is per-map, so only cuDNN's algorithm choice changes.  Set `WL_GPU_MEM_GB` (GiB) to plan for
less memory than the card reports, e.g. when the card is shared.  Host RAM: ~4 GiB for 4,096 maps.

Kit-style entry (the starting kit's ingestion contract), same code path as run_package.py:

    from model import Model
    scores = Model().fit().predict({{"data": maps}})   # maps: (N, 1424, 176) or (N, 132019)
    scores = Model(tier="msma1").fit().predict(...)   # a runtime tier, as --tier below

## Runtime tiers (`--tier`, default `full`)

The msma leg is ~2/3 of the runtime and the Stein leg ~1/3.  A tier only shrinks or drops legs
(`msma1`: one msma member; `nomsma_stein`: no msma; `nomsma`: no msma and no Stein; `base`: also no
act); every leg a tier keeps is byte-for-byte the gated deliverable's.  Use `full` whenever the
budget allows, else the first tier down that fits.

{TIER_TABLE}

## What the score is

    score = best9_base + lambda * LIFT * k1s6_flag{msma_term},  lambda = {man['lambda']}, LIFT = {man['lift_best9_base']}{msma_consts}
{msma_bullet}
* `best9_base` -- 9 z-scored columns combined by fitted weights `{b.get('weights')}` over the column
  order `[cnn, ps, prior, cons, oop5, oopnu, b1, filter, coh]`.  `ps`, `prior`, `oop5` and `oopnu`
  carry weight EXACTLY 0.0 and are asserted, not computed, so the deployable needs only
  cnn / cons / b1 / filter / coh.
* `k1s6_flag` -- the OR of 6 frozen `(feature, side, threshold)` hull rules on deep-negative-tail
  statistics, every threshold the single most extreme value over 25,856 TRAINING maps (hull depth
  k = 1, never tuned per rule).

**WHY THIS RULE SET AND NOT THE PUBLIC HELD-BEST.**
{man['why_k1s6_not_k1strict']}
Organizer-noised in-distribution false positives per {man['organizer_noised_false_positives_per_4000']['n_organizer_maps']} maps:
k1strict {man['organizer_noised_false_positives_per_4000']['k1strict_8rule']}, shipped k1s6 {man['organizer_noised_false_positives_per_4000']['k1s6_6rule_SHIPPED']}.

**LIFT IS BASE-SPECIFIC.**  The `recipe12` base needs {man['base_swap_09_17']['fallback_entry_lift']},
not this one.  `deployall.py` refuses to default it AND asserts `JP_LIFT` against the lift the store
itself records, so the two bases cannot be crossed silently.

**WHY best9 AND NOT recipe12** (both are gated and either can ship; recipe12 is the fallback):
{man['base_swap_09_17']['why']}

## Per-map independence (the competition's DQ-class rule)

Every statistic is a reduction over one map's own pixels.  The only cross-map quantities are the
frozen thresholds, `reference_sigma`, the edge scale ratios and `best9_model.npz` -- all fitted on
TRAINING maps before any evaluation map is read.  Three measured legs, all in the gates:

* per-row purity (A142): a 777-row slice scored ALONE reproduces its values from the full pass;
* batch-invariance: the flag vector is identical at batch {g.get('n')} and at batch 7;
* `pad_to_batch` pads N up to a multiple of 64 before extraction.  Without it a PARTIAL final batch
  makes cuDNN select a different convolution algorithm, moving those rows' CNN embedding by 1.7e-4
  relative -- i.e. a map's score depended on how many maps were handed over with it.  Padding
  removes that term; the padded rows are dropped.

## Verification (numbers read from the gate artifacts, not retyped)

| gate | result |
|---|---|
| base half (A142): rebuild from `best9_model.npz` | max abs diff {b.get('max_abs_diff_vs_jointprof')}, exact {b.get('exact')}, argsort identical {b.get('argsort_identical')}, per-row pure {b.get('per_row_pure')} |
| base-half controls (O73) | hooks inert: {b.get('ctl_inert_max_abs_diff')} · planted 1e-9 nudge moves the score {b.get('ctl_planted_max_abs_diff')} |
| hinge half (O81, k1 lineage): raw maps -> flags | {man['gates']['hinge_half_O81_k1_lineage']} |
| end to end (E348): raw maps -> score, ALL 10000 | base family={g.get('base_family')}, n={g.get('n')}, pad={g.get('pad_rows')}, flagged={g.get('flagged')}, flag set equal={g.get('flag_set_equal')} (only-cached {g.get('flag_only_cached')}, only-deploy {g.get('flag_only_deploy')}), base argsort identical={g.get('base_order_identical')}, worst inversion={g.get('base_worst_inversion')}, rel diff={g.get('base_rel_diff')}, batch invariant={g.get('flag_batch_invariant')} |
| vs the cached-feature archive (E348) | {man['gates']['end_to_end_vs_cached_archive_E348']['note']} |
| out-of-construction deep tail (E327) | best9 {man['base_swap_09_17']['ooc_best9_frac_gt_p999']} vs recipe12 {man['base_swap_09_17']['ooc_recipe12_frac_gt_p999']} beyond p99.9 on 4000 organizer-noised InD maps (nominal 0.001) |

## Reproducing the gate

    python scripts/mkslice.py $SLURM_TMPDIR/slice500.npy 500
    JP_LIFT=23.58965913285799 \\
    JP_REF_BASE=scripts/results/e323_best9persist_s0/scores_best9deploy.npy \\
    JP_REF_FLAG=scripts/results/e347_k1s6_s0/flag_k1sub_test.npy \\
    python scripts/deployall.py OUT $SLURM_TMPDIR/slice500.npy \\
        scripts/results/e323_best9persist_s0 scripts/results/e348_k1s6_e2e_s0/hinge

`MANIFEST.json` carries the sha256 of every asset and module; re-verify after any copy.
"""
    open(os.path.join(out, "README.md"), "w").write(readme)

    sh = ["#!/bin/bash", "# Materialise a self-contained bundle: make_bundle.sh DEST", "set -e",
          'DEST="$1"; test -n "$DEST"',
          # ROOT was `$(dirname $0)/../..`, i.e. it silently depended on how deep OUT_DIR happened
          # to sit under the project tree -- written anywhere else it resolved to "/" and every cp
          # failed.  Bake the absolute root that produced this manifest, overridable if the tree
          # moves.
          f'ROOT="${{JP_PKG_ROOT:-{os.path.dirname(HERE)}}}"',
          'test -d "$ROOT/scripts" || { echo "no scripts/ under ROOT=$ROOT" >&2; exit 1; }',
          'mkdir -p "$DEST/scripts" "$DEST/assets"']
    for a in man["assets"]:
        if a["exists"]:
            src = a["path"] if os.path.isabs(a["path"]) else '$ROOT/' + a["path"]
            sh.append(f'cp -v "{src}" "$DEST/assets/"')
    for c in man["code"]:
        sh.append(f'cp -v "$ROOT/{c["path"]}" "$DEST/scripts/"')
    # The ENTRY WRAPPER lives at the bundle ROOT, not in scripts/: it is the one file a caller
    # runs, and it is what makes the bundle its own asset root.
    sh += ['cp -v "$ROOT/scripts/run_package.py" "$DEST/"']
    # kit-style adapter (`from model import Model`), also at the ROOT: it forwards to
    # run_package.py, so it adds no second scoring path (gated by e400 step 7b).
    if os.path.exists(os.path.join(HERE, "model.py")):
        sh.append('cp -v "$ROOT/scripts/model.py" "$DEST/"')
    sh += ['cp -v "$(dirname "$0")/MANIFEST.json" "$(dirname "$0")/README.md" "$DEST/"',
           'echo "[+] bundle at $DEST — verify with sha256sum against MANIFEST.json"',
           'echo "[+] run:  python $DEST/run_package.py --maps MAPS.npy --out OUT"']
    p = os.path.join(out, "make_bundle.sh")
    open(p, "w").write("\n".join(sh) + "\n")
    os.chmod(p, 0o755)

    missing = [a["path"] for a in man["assets"] if not a["exists"]]
    print(f"[+] wrote {out}/MANIFEST.json + README.md + make_bundle.sh · "
          f"{len(man['assets'])} assets, {len(man['code'])} modules · missing={missing}", flush=True)
    assert not missing, f"assets missing from the bundle: {missing}"


if __name__ == "__main__":
    main()
