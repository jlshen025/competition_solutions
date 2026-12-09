"""compliant_overlay.py -- turn a materialised mkpackage bundle into the COMPLIANT deliverable (10-07 rebuild).

overlay(bundle, cand_dir) replaces assets/best9_model.npz and assets/hinge_deploy.json with cand_dir's (an e710
candidate dir), rewrites MANIFEST.json (those two assets' path/role/sha256/bytes, lift_best9_base, arm, a `compliance`
block; the retired k1s6 rationale -- priced on public-test and Phase-1 noisy-TEST reads -- is removed) and rewrites the
README's base / hinge / verification text.  Every OTHER asset and module is byte-untouched (asserted via the manifest).
Library only: the gate (e711) calls it, and the deliverable swap re-uses the gated bundle bytes, never a re-run of this.
"""
import hashlib
import json
import os
import shutil

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SWAP = ("best9_model.npz", "hinge_deploy.json")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _cut(text, start, end):
    i = text.index(start)
    j = text.index(end, i)
    return text[:i], text[j:]


def base_text(comp, hj):
    w9 = ", ".join(f"{x:.6g}" for x in comp["weights9"])
    rule = {"eq": "EQUAL weights (1 each)",
            "fis": "w = Sigma^-1 1 over the five columns' covariance on 2424 held-out InD TRAINING maps (the best "
                   "linear detector of a common upward shift; negative entries clipped to 0)",
            "eq9": "EQUAL weights (1 each) on ALL nine columns -- no column selection",
            "fis9": "w = Sigma^-1 1 over ALL nine columns' covariance on 2424 held-out InD TRAINING maps (negative "
                    "entries clipped to 0) -- the support is decided by that training rule alone",
            "eq9_top3": "the MEAN OF THE THREE LARGEST of the nine standardised columns, per map (a label-free 'any "
                        "column is extreme' rule; no weights, no column selection)",
            "eq9_lse4": "tau * log sum_j exp(z_j / tau), tau = 4, over the nine standardised columns, per map (a "
                        "smooth maximum; no weights, no column selection)"}[comp["weights_rule"]]
    hinge = _hinge_text(comp, hj)
    if "combiner" in comp:
        cols = ("* `base` -- all nine standardised columns `[cnn, ps, prior, cons, oop5, oopnu, b1, filter, coh]`: profiled "
                "chi2 minima over the\n  101 TRAINING cosmologies (cnn, ps, cons, b1, filter, coh), the -log KDE density of "
                "the CNN's best-fit cosmology (prior)\n  and of the K7 ridge label estimates (oop5, oopnu; "
                "`scripts/deadcols.py`), each standardised by held-out TRAINING constants,\n  combined by a LABEL-FREE "
                "per-map rule fixed before any evaluation map was read: %s, times the null-spread\n  scale s = %.6g "
                "(`comb` = %r and `comb_scale` in `best9_model.npz`; `best9deploy.COMBS`), so every leg's "
                "training-derived\n  spread match is against THIS base's null.  The rule depends on the map alone.\n"
                % (rule, float(comp["s"]), comp["combiner"]))
        return cols + _rest(hinge)
    if comp["weights_rule"].endswith("9"):
        cols = ("* `base` -- all nine standardised columns `[cnn, ps, prior, cons, oop5, oopnu, b1, filter, coh]`: profiled "
                "chi2 minima over the\n  101 TRAINING cosmologies (cnn, ps, cons, b1, filter, coh), the -log KDE density of "
                "the CNN's best-fit cosmology (prior)\n  and of the K7 ridge label estimates (oop5, oopnu; "
                "`scripts/deadcols.py`), each standardised by held-out TRAINING constants,\n  combined by LABEL-FREE "
                "weights fixed before any evaluation map was read: %s.  `best9_model.npz` stores\n  them as `[%s]`, "
                "already multiplied by the null-spread scale s = %.6g, so every leg's training-derived spread match "
                "is\n  against THIS base's null.  (Earlier builds weighted only the five columns a test-fitted optimiser "
                "had kept; this\n  build removes that inherited selection.)\n" % (rule, w9, float(comp["s"])))
        return cols + _rest(hinge)
    return (
        "* `base` -- five standardised columns `[cnn, cons, b1, filter, coh]` (each a profiled chi2 / minimum over the "
        "101 TRAINING\n  cosmologies, standardised by held-out TRAINING constants) combined by LABEL-FREE weights fixed "
        "before any evaluation\n  map was read: %s.  `best9_model.npz` stores them in its 9-slot column order "
        "`[cnn, ps, prior, cons, oop5, oopnu, b1, filter, coh]`\n  as `[%s]` (dead slots carry exactly 0.0 and are "
        "asserted, not computed), already multiplied by the null-spread scale\n  s = %.6g, so every leg's "
        "training-derived spread match is against THIS base's null.\n" % (rule, w9, float(comp["s"]))
        + _rest(hinge))


def _hinge_text(comp, hj):
    if hj["rules"] and "hull_margin_delta" in comp:
        hinge = ("* `hull_flag` -- the OR of %d frozen `(feature, side, threshold)` hull rules: every rule of the screen "
                 "pool (305 per-map\n  statistics x 2 sides) whose TRAINING extreme over the 25,856 TRAINING maps is "
                 "never crossed by a Phase-1 TRAINING field\n  re-noised at sigma x1.00/1.05/1.10, pushed OUT by a margin: "
                 "threshold = extreme + delta * |extreme - q99.9| (TRAINING\n  quantile on the rule's side), delta = %g = "
                 "the smallest grid margin whose union fires on <= %g of held-out InD TRAINING maps\n  (split-half by "
                 "realization, thresholds refit on the other half; measured %.2e, by cosmology %.2e).  No rule or margin\n"
                 "  is chosen by any evaluation-set read.\n"
                 % (len(hj["rules"]), float(comp["hull_margin_delta"]), float(comp["hull_target_honest_rate"]),
                    float(comp["honest_ind_rate_split_half_realization"]), float(comp["honest_ind_rate_split_half"])))
    elif hj["rules"]:
        hinge = ("* `hull_flag` -- the OR of %d frozen `(feature, side, threshold)` hull rules: EVERY rule of the screen "
                 "pool (305 per-map\n  statistics x 2 sides) whose threshold -- the single most extreme value over the "
                 "25,856 TRAINING maps (hull depth k = 1) --\n  is never crossed by any Phase-1 TRAINING field re-noised "
                 "at sigma x1.00, x1.05 and x1.10.  No rule is chosen or dropped by any\n  evaluation-set read.  On "
                 "held-out cosmologies (split-half by cosmology, TRAINING maps) the union fires on %.2f%% of InD maps\n"
                 "  (a pessimistic bound: the shipped hull spans all 101 cosmologies, twice as dense).\n"
                 % (len(hj["rules"]), 100.0 * float(comp["honest_ind_rate_split_half"])))
    else:
        hinge = "* `hull_flag` -- NOT USED by this build (rules = [], hull_flag == 0 for every map).\n"
    return hinge


def _rest(hinge):
    return (hinge
            + "* LIFT = q99.9 - median of the base on the 2424 held-out InD TRAINING maps; lambda = 2.0 by design (a "
            "flagged median\n  map clears the InD q99.9 by one LIFT).  LIFT is BASE-SPECIFIC: `deployall.py` asserts "
            "`JP_LIFT` (read from\n  MANIFEST.json) against the lift `best9_model.npz` records.\n\n"
            "**COMPLIANCE (10-07 rebuild).**  Earlier builds of this package carried base weights, a hinge rule set and a "
            "base\nnull scale that had been fitted or selected with computations over the public test maps.  This build "
            "replaces every\nsuch constant with the TRAINING-defined one above; no asset stores, reads or was fitted on "
            "public test maps.  The public\nmaps were used only as INFERENCE INPUT, to verify that this bundle reproduces "
            "its own arithmetic (Verification).\nChoices made with public LEADERBOARD reads (the organizers' scoring of "
            "whole submissions) are disclosed: the leg\ndoses (mult 0.85), the Stein mix fractions and witness doses, and "
            "the pick among the label-free base candidates.\n\n")


def overlay(bundle, cand_dir):
    man_p = os.path.join(bundle, "MANIFEST.json")
    man = json.load(open(man_p))
    comp = json.load(open(os.path.join(cand_dir, "compliant.json")))
    hj = json.load(open(os.path.join(cand_dir, "hinge_deploy.json")))
    keep = {a["path"]: a["sha256"] for a in man["assets"] if os.path.basename(a["path"]) not in SWAP}
    rel = os.path.relpath(os.path.realpath(cand_dir), PROJECT)
    n_swapped = 0
    for a in man["assets"]:
        fn = os.path.basename(a["path"])
        if fn not in SWAP:
            continue
        dst = os.path.join(bundle, "assets", fn)
        assert os.path.exists(dst), dst
        os.remove(dst)
        shutil.copyfile(os.path.join(cand_dir, fn), dst)
        a["path"] = f"{rel}/{fn}"
        a["role"] = ("COMPLIANT base store (10-07): training-defined label-free weights x null scale, lift; no "
                     "public-test vector" if fn.endswith(".npz") else
                     "COMPLIANT hull hinge (10-07): training-extreme rules filtered on Phase-1 TRAINING fields only, "
                     "lambda, lift, SIG, edge scale ratios")
        a["sha256"], a["bytes"], a["exists"] = sha(dst), os.path.getsize(dst), True
        n_swapped += 1
    assert n_swapped == 2, n_swapped
    for a in man["assets"]:
        if a["path"] in keep:
            assert sha(os.path.join(bundle, "assets", os.path.basename(a["path"]))) == keep[a["path"]], a["path"]
    man["lift_best9_base"] = float(hj["lift"])
    man["arm"] = man["arm"].replace("best9_base + lambda * LIFT * k1s6_flag", "base + lambda * LIFT * hull_flag")
    for k in ("rule_set", "why_k1s6_not_k1strict", "organizer_noised_false_positives_per_4000", "base_swap_09_17",
              "lift_recipe12_base_DO_NOT_USE_HERE"):
        man.pop(k, None)
    man["entry_in_source_tree"] = "see README 'Run it' (the bundle is self-contained)"
    old_gates = man.pop("gates", None)
    man["gates_pre_compliance_lineage"] = {"note": "gates of the pre-10-07 base lineage (code-path equivalence only; "
                                                   "their base constants are superseded)", "keys": sorted(old_gates or {})}
    man["compliance"] = {"rebuild": "2026-10-07", "candidate_dir": rel, "provenance": comp,
                         "n_hinge_rules": len(hj["rules"]), "lambda": hj["lambda"], "lift": hj["lift"]}
    json.dump(man, open(man_p, "w"), indent=1)
    rd_p = os.path.join(bundle, "README.md")
    rd = open(rd_p).read()
    old = "best9_base + lambda * LIFT * k1s6_flag"
    assert rd.count(old) == 1, rd.count(old)
    rd = rd.replace(old, "base + lambda * LIFT * hull_flag")
    i = rd.index("LIFT = ", rd.index("base + lambda * LIFT * hull_flag"))
    j = rd.index(",", i)
    rd = rd[:i] + f"LIFT = {float(hj['lift'])!r}" + rd[j:]
    head, tail = _cut(rd, "* `best9_base` -- 9 z-scored columns", "## Per-map independence")
    rd = head + base_text(comp, hj) + tail
    hdr = "| tier | legs | public-phase server score |"
    assert rd.count(hdr) == 1
    rd = rd.replace(hdr, "| tier | legs | public-phase server score (PRE-10-07 base lineage, superseded) |")
    i = rd.index("## Verification (numbers read from the gate artifacts, not retyped)")
    rd = rd[:i] + ("## Verification\n\nSee `COMPLIANCE_GATES.md` beside this file: written by the gate run that "
                   "materialised THIS bundle and ran its\nown entry point on raw maps (source tree unreachable).\n\n"
                   "`MANIFEST.json` carries the sha256 of every asset and module; re-verify after any copy.\n")
    open(rd_p, "w").write(rd)
    return man
