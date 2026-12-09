"""deployall.py -- THE WHOLE FINAL-EVAL PACKAGE: raw (N, 132019) maps -> ood_scores.

WHY THIS EXISTS.  A134 closed the hinge half (raw maps -> 9 frozen thresholds -> flag) and A135
closed the base half (model.npz + five per-map feature arrays -> v = T_ @ w, bit-exact, per-row
pure).  Neither gates the step BETWEEN them: producing those five feature arrays from maps the
organizers hand over.  This script is that step plus the assembly, end to end, with nothing
refitted and no cross-map quantity introduced.

    maps.npy (N, 132019)
      -> JP_TESTMAPS  -> features.py / features2.py / scattering.py / pdps2.py / embed_cnn.py
      -> basedeploy.test_score(model.npz, ...)                      -> base   (N,)
      -> hingedeploy.HingeDeploy(hinge_model.json).flag(maps)       -> flag   (N,) bool
      -> base + lambda * LIFT * flag                                -> ood_scores

LIFT IS BASE-SPECIFIC and is NOT read from hinge_model.json, whose value (23.589659) belongs to
the `best9` base.  The recipe12 base needs 26.016466.  It therefore rides in the ENVIRONMENT as
`JP_LIFT` and is asserted present -- silently reusing the wrong base's lift would ship a working
but mis-scaled arm (E253: the hinge gain is base-independent, the lift constant is not).

GATE.  With `JP_REF_BASE` / `JP_REF_FLAG` set, the run compares the rebuilt base and flag against
the cached vectors for the SAME maps (a leading slice of the public test file):
  * flag  -- exact SET equality.  A threshold comparison has no tolerance.
  * base  -- max|d| plus the worst ORDER inversion, because the metric is rank-only.  Floors are
    MEASURED, never assumed: features/features2/pdps2 agree to ~1e-14 (FFT plan selection), while
    the CNN embedding and scattering agree BIT-EXACTLY on every full batch and move by 1.7e-4 /
    1.6e-8 relative on a PARTIAL one.  `pad_to_batch` removes that last term, so the gate is a
    hard one.

GATE 1 (per-map independence): every extractor runs over one map's own pixels; the only cross-map
constants are the frozen thresholds, SIG, the edge scale ratios and model.npz -- all fitted on
TRAINING maps before any evaluation map is read.  The extractors are invoked as SUBPROCESSES of
their verified entry points so this file adds no second implementation of anything.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import basedeploy as BD                                              # noqa: E402
import edgescreen as ES                                              # noqa: E402
import features as F1                                                # noqa: E402
import features2 as F2                                               # noqa: E402
import hingedeploy as HD                                             # noqa: E402

DATA = os.environ.get("JP_DATA_DIR", "").strip() or "/data/lensing"
_ASSET_DIR = os.environ.get("JP_ASSET_DIR", "").strip() or os.path.join(HERE, os.pardir, "assets")

# RUNTIME TIERS (JP_TIER; run_package.py --tier).  The msma leg was ~95% of the runtime before Stein (E465: the
# full package is ~1.5 h / 10k maps on one L40S but ~44 h on CPU), so a tier drops or shrinks it
# WITHOUT changing anything else; every remaining leg is byte-for-byte the gated one.
#   full    base + hinge + msma (4 members) + act      -- the deliverable (server 0.71314, 942028)
#   msma1   base + hinge + msma (1 member, its own training-derived weight) + act
#   nomsma_stein  base + hinge + act + stein            -- msma dropped, Stein kept (09-28; E621 prices it)
#   nomsma  base + hinge + act
#   base    base + hinge                                -- server 0.68615 (E351, k1s6)
# (The Stein leg, added 09-25, rides full / msma1 / nomsma_stein; nomsma and base carry none.)
TIERS = ("full", "msma1", "nomsma_stein", "nomsma", "base")
MSMA1_SPEC = "msma_spec_msma1.json"


def asset(basename, *legacy):
    """Resolve a frozen asset by BASENAME first, then by the in-tree results/ path it came from.

    WHY BOTH FORMS.  `make_bundle.sh` copies assets FLAT into `<bundle>/assets/`, while the source
    tree keeps each one under `scripts/results/<run>/`.  This file previously named ONLY the
    results/ form, so a materialised bundle looked for checkpoint files that nothing ever copied
    there: every in-tree gate passed and the shipped package could not resolve a single asset.
    Basename-first + legacy-fallback makes one file correct in both layouts, and the source-tree
    path is bit-for-bit the one E348 verified (JP_ASSET_DIR unset -> scripts/../assets does not
    exist -> legacy wins), so this is a strict no-op there.
    """
    p = os.path.join(_ASSET_DIR, basename)
    if os.path.exists(p):
        return p
    if legacy:
        q = os.path.join(HERE, "results", *legacy)
        if os.path.exists(q):
            return q
    q = os.path.join(DATA, basename)
    if os.path.exists(q):
        return q
    raise FileNotFoundError(
        f"asset {basename!r} not found in JP_ASSET_DIR={_ASSET_DIR!r}, "
        f"legacy {os.path.join(HERE, 'results', *legacy) if legacy else '(none)'}, "
        f"or JP_DATA_DIR={DATA!r}")


MASK = asset("WIDE12H_bin2_2arcmin_mask.npy")
CKPT = asset("cnn.pt", "cnnband_high12_w32_e12_s0", "cnn.pt")
SIGREF = asset("sigma_ref_features2.json", "feat2_extract_s0", "sigma_ref_features2.json")
# THE ONE DATA ROOT every extractor leg reads.  The only thing any leg needs from a data root is
# the survey mask (the maps themselves arrive through JP_TESTMAPS), so the root IS the directory
# that actually holds the resolved mask -- in the source tree that is DATA, in a bundle it is
# assets/.  Passing a root that does not contain the mask is what made the package need an
# undeclared 6.8 GB tree it never used.
MASK_ROOT = os.path.dirname(os.path.abspath(MASK))


def run(cmd, env, log):
    """Run one extractor entry point exactly as its cached artifact was built."""
    t0 = time.time()
    print(f"    $ {' '.join(cmd[1:])}", flush=True)
    p = subprocess.run(cmd, env=env, cwd=HERE, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stdout[-4000:] + "\n" + p.stderr[-4000:] + "\n")
        raise RuntimeError(f"extractor failed ({p.returncode}): {cmd[1]}")
    log.append({"cmd": cmd[1:], "seconds": round(time.time() - t0, 1)})
    print(f"      done in {time.time()-t0:.0f}s", flush=True)


BATCH = 64            # features / pdps2 / embed_cnn; scattering uses 32, which divides it


def pad_to_batch(maps_path, work_dir):
    """Return a maps path whose row count is a multiple of BATCH, padding by repeating row 0.

    WHY THIS IS NOT COSMETIC.  Measured (e297 run 1): with a PARTIAL final batch the CNN embedding
    of those rows moves by 1.9e-3 (rel 1.7e-4) and scattering by 4.8e-7, while every row in a FULL
    batch is bit-identical to the cached pipeline -- cuDNN picks a different convolution algorithm
    for a different batch SHAPE.  So a map's score depended microscopically on how many maps were
    handed over with it, which is precisely the per-map-independence rule the organizers re-check by
    re-running in a different order.  Fixing the batch shape fixes the algorithm, and a convolution
    under a fixed algorithm is per-sample independent.  The padded rows are dropped afterwards.
    """
    a = np.load(maps_path, mmap_mode="r")
    pad = (-len(a)) % BATCH
    if pad == 0:
        return maps_path, 0
    out = os.path.join(work_dir, "maps_padded.npy")
    np.save(out, np.concatenate([np.asarray(a), np.repeat(np.asarray(a[:1]), pad, 0)], 0))
    print(f"[*] padded {len(a)} -> {len(a)+pad} rows (multiple of {BATCH}); padding is dropped "
          f"after extraction", flush=True)
    return out, pad


def extract(maps_path, feat_dir, log):
    """maps.npy -> the five per-map arrays, via the verified entry points, JP_TESTMAPS-pointed."""
    os.makedirs(feat_dir, exist_ok=True)
    env = dict(os.environ)
    env["JP_TESTMAPS"] = maps_path
    # ONE data root for every leg, and it is the directory holding the resolved mask (above).
    # JP_DATA_DIR covers the legs whose root is a module constant (pdps2, embed_cnn); --data-dir
    # covers the three whose root is an argparse default.  Both name the same directory, so a leg
    # can never read a different root from its siblings.
    env["JP_DATA_DIR"] = MASK_ROOT
    # pdps2's train leg is DEAD WORK in the deploy path: it np.loads the 101x256x132019 training
    # array (~6.8 GB, undeclared by the package) purely to print the b1_snr diagnostic and write
    # b1_train_*.npy, which load_five() never reads.  Skipping it removes an undeclared input AND
    # the bulk of the runtime; the b1_test_* arrays it does supply are unchanged.
    env["JP_PDPS_TEST_ONLY"] = "1"
    py = sys.executable
    run([py, os.path.join(HERE, "features.py"), "--split", "test",
         "--out", os.path.join(feat_dir, "feat_test.npy"), "--batch", "64",
         "--data-dir", MASK_ROOT], env, log)
    run([py, os.path.join(HERE, "features2.py"), "--split", "test",
         "--out", os.path.join(feat_dir, "f2_test.npy"), "--sigref", SIGREF,
         "--data-dir", MASK_ROOT], env, log)
    run([py, os.path.join(HERE, "scattering.py"), "--split", "test",
         "--out", os.path.join(feat_dir, "scat.npy"), "--batch", "32",
         "--data-dir", MASK_ROOT], env, log)
    run([py, os.path.join(HERE, "pdps2.py"), "--out-dir", feat_dir,
         "--batch", "64", "--noise-seed", "0"], env, log)
    run([py, os.path.join(HERE, "embed_cnn.py"), "--ckpt", CKPT, "--split", "test",
         "--out", os.path.join(feat_dir, "emb.npy"), "--band", "high",
         "--band-sigma", "12.0", "--band-sigma-lo", "0.0"], env, log)


def load_five(feat_dir, n):
    """The five arrays, truncated back to the n real maps (padding rows dropped)."""
    f1 = np.load(os.path.join(feat_dir, "feat_test.npy")).astype(np.float64)[:n]
    psm = np.array([nm.startswith("logCl") for nm in F1.feature_names()])
    return dict(
        emb_te=np.load(os.path.join(feat_dir, "emb.npy")).astype(np.float64)[:n],
        ps_te=f1[..., psm],
        f2te=np.load(os.path.join(feat_dir, "f2_test.npy")).astype(np.float64)[:n],
        scat_te=np.load(os.path.join(feat_dir, "scat.npy")).astype(np.float64)[:n],
        b1te=np.load(os.path.join(feat_dir, "b1_test_g48x6.npy")).astype(np.float64)[:n],
    )


def block_masks():
    B2 = F2.BLOCKS()

    def union(pref):
        m = np.zeros_like(B2["ps"])
        for k, v in B2.items():
            if k.startswith(pref) and not k.endswith("_all4"):
                m |= v
        return m

    return {"ps": B2["ps"], "pk": union("pk"), "pdf": union("pdf"), "mn": union("mn"),
            "mom": B2["mom"]}


def main():
    out_dir, maps_path, model_d, hinge_d = sys.argv[1:5]
    os.makedirs(out_dir, exist_ok=True)
    lift = os.environ.get("JP_LIFT", "").strip()
    assert lift, ("JP_LIFT is required: the lift constant is BASE-SPECIFIC (best9 23.589659 vs "
                  "recipe12 26.016466) and hinge_model.json carries best9's")
    lift = float(lift)
    tier = os.environ.get("JP_TIER", "").strip() or "full"
    assert tier in TIERS, f"JP_TIER={tier!r} is not one of {TIERS}"
    print(f"[*] runtime tier = {tier}", flush=True)

    maps = np.load(maps_path, mmap_mode="r")
    assert maps.ndim == 2 and maps.shape[1] == 132019, maps.shape
    print(f"[*] maps {maps_path} shape={maps.shape} dtype={maps.dtype}", flush=True)

    log = []
    n = len(maps)
    feat_dir = os.path.join(out_dir, "feat")
    work = os.environ.get("SLURM_TMPDIR", out_dir)
    pad = 0
    if os.environ.get("JP_SKIP_EXTRACT", "").strip():
        print("[*] JP_SKIP_EXTRACT set — reusing feat/", flush=True)
    else:
        ext_path, pad = pad_to_batch(maps_path, work)
        extract(ext_path, feat_dir, log)

    # WHICH BASE.  A model dir carries exactly one store: `best9_model.npz` (the best9 /
    # joint2_add lineage, A142) or `model.npz` (recipe12, A135).  They are DIFFERENT forward
    # passes -- recipe12 adds a neff-binned null scale on three slots and a per-cosmology filter
    # standardisation -- so dispatching on the file name, not on a flag, removes the class of
    # error where the wrong reader silently rescales a load-bearing column.
    b9_path = os.path.join(model_d, "best9_model.npz")
    if os.path.exists(b9_path):
        import best9deploy as B9                                     # noqa: E402
        st, scorer, family = dict(np.load(b9_path)), B9.test_score, "best9"
        st_lift = float(np.asarray(st["lift"]).ravel()[0])
        assert abs(lift - st_lift) < 1e-9, (
            f"JP_LIFT={lift} but this best9 store records its own lift {st_lift} -- the lift is "
            f"BASE-SPECIFIC and a mismatch ships a working but mis-scaled arm")
    else:
        st = dict(np.load(os.path.join(model_d, "model.npz")))
        scorer, family = BD.test_score, "recipe12"
    print(f"[*] base family = {family} ({len(st)} stored arrays)", flush=True)
    arrays = load_five(feat_dir, n)
    for k, v in arrays.items():
        assert len(v) == n, (k, v.shape, n)
    base, diag = scorer(st, arrays["emb_te"], arrays["ps_te"], arrays["f2te"],
                        arrays["scat_te"], arrays["b1te"], block_masks())
    print(f"[*] base rebuilt for {len(base)} maps", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = json.load(open(os.path.join(hinge_d, "hinge_deploy.json")))
    model = {k: bundle[k] for k in ("lambda", "lift", "rules")}
    mask = np.load(MASK)
    sig = float(bundle["reference_sigma"])
    sc = {float(k): float(v) for k, v in bundle["edge_scale_ratios"].items()}
    hd = HD.HingeDeploy(model, mask, dev, sig)
    if "ed" in hd.ex:
        hd.ex["ed"].set_scales(sc)
        assert hd.ex["ed"]._scale(12.0) != 1.0, "edge per-scale ratios never took effect"
    flag = hd.flag(maps)
    lam = float(bundle["lambda"])
    score = base + lam * lift * flag.astype(float)
    print(f"[*] flagged {int(flag.sum())} of {len(flag)} · lambda={lam} lift={lift}", flush=True)

    # ------------------------------------------------------------------ msma leg (E412, optional)
    # The conditional-score stream enters ADDITIVELY at a frozen, training-derived weight:
    # score += mult * weight * msma(map).  It is enabled ONLY by a spec file -- `msma_spec.json`
    # in the asset dir (the bundle) or JP_MSMA_SPEC (a source-tree gate) -- so the E348 path,
    # which has neither, is a strict no-op.  Member files resolve beside the spec first, then as
    # assets.  Each map's msma score depends on that map alone (msmadeploy: noise seeded from the
    # map's own bytes, fixed batch shape).
    ms, msma_info = None, None
    if tier in ("nomsma_stein", "nomsma", "base"):
        spec_p = None
    elif tier == "msma1":
        spec_p = os.path.join(_ASSET_DIR, MSMA1_SPEC)
        assert os.path.exists(spec_p), f"tier msma1 needs {spec_p}"
    else:
        spec_p = (os.environ.get("JP_MSMA_SPEC", "").strip()
                  or os.path.join(_ASSET_DIR, "msma_spec.json"))
    if spec_p is not None and os.path.exists(spec_p):
        import msmadeploy as MD                                      # noqa: E402
        spec = json.load(open(spec_p))
        sdir = os.path.dirname(os.path.abspath(spec_p))

        def near(fn):
            p = os.path.join(sdir, fn)
            return p if os.path.exists(p) else asset(fn)
        members = [(near(m["ckpt"]), near(m["ref"]), m.get("draws"), int(m.get("draw_offset", 0)))
                   for m in spec["members"]]
        w_ms, mult = float(spec["weight"]), float(spec["mult"])
        assert w_ms > 0 and mult > 0, (w_ms, mult)
        t_ms = time.time()
        stream = MD.MsmaStream(members, mask, dev)
        ms = np.asarray(stream.score(maps), dtype=np.float64)
        assert ms.shape == (n,) and np.isfinite(ms).all(), ms.shape
        before = score.copy()
        score = score + mult * w_ms * ms
        assert not np.array_equal(before, score), "msma leg did not change the score"
        msma_info = {"spec": spec_p, "arm": spec.get("arm"), "weight": w_ms, "mult": mult,
                     "n_members": len(members), "draws": [m[2] for m in members],
                     "draw_offsets": [m[3] for m in members],
                     "seconds": round(time.time() - t_ms, 1)}
        print(f"[*] msma leg: {len(members)} member(s) · weight {w_ms:.6f} × mult {mult} · "
              f"{msma_info['seconds']}s", flush=True)

    # ------------------------------------------------------------------ act leg (E470, optional)
    # The CNN internal-activation stream enters ADDITIVELY at a frozen, training-derived weight:
    # score += mult * weight * act(map).  Enabled ONLY by a spec file -- `act_spec.json` in the
    # asset dir (the bundle) or JP_ACT_SPEC (a source-tree gate) -- so a spec-free path is a strict
    # no-op.  Files resolve beside the spec first, then as assets.  Deterministic, per-map pure
    # (actdeploy: fp32, fixed batch shape, no noise).
    act, act_info = None, None
    aspec_p = None if tier == "base" else (os.environ.get("JP_ACT_SPEC", "").strip()
                                           or os.path.join(_ASSET_DIR, "act_spec.json"))
    if aspec_p is not None and os.path.exists(aspec_p):
        import actdeploy as AD                                       # noqa: E402
        aspec = json.load(open(aspec_p))
        adir = os.path.dirname(os.path.abspath(aspec_p))

        def near_a(fn):
            p = os.path.join(adir, fn)
            return p if os.path.exists(p) else asset(fn)
        mult_a = float(aspec["mult"])
        t_a = time.time()
        act_raw = None
        if "members" in aspec:
            # multi-member leg (E478): act = mean_k(weight_k * chi2_k), scaled by the spec's
            # training-derived renormalisation w_c (the spread of the MEAN matched to the base's)
            w_act = float(aspec["w_c"])
            mem = [(m["kind"], near_a(m["model"]) if m.get("model") else None, float(m["weight"]),
                    m.get("opts", {})) for m in aspec["members"]]
            assert all(m[1] is not None or m[0] == "gradnorm" for m in mem), mem
            assert all(m[2] > 0 for m in mem), mem
            astream = AD.ActMulti(near_a(aspec["cnn_ckpt"]), mem, mask, dev,
                                  band=aspec["band"], band_sigma=float(aspec["band_sigma"]),
                                  band_sigma_lo=float(aspec.get("band_sigma_lo", 0.0)),
                                  taps=tuple(int(t) for t in aspec["taps"]))
            act, act_raw = astream.score(maps)
            act = np.asarray(act, dtype=np.float64)
        else:
            w_act = float(aspec["weight"])
            astream = AD.ActStream(near_a(aspec["cnn_ckpt"]), near_a(aspec["model"]), mask, dev,
                                   band=aspec["band"], band_sigma=float(aspec["band_sigma"]),
                                   band_sigma_lo=float(aspec.get("band_sigma_lo", 0.0)),
                                   taps=tuple(int(t) for t in aspec["taps"]))
            act = np.asarray(astream.score(maps), dtype=np.float64)
        assert w_act > 0 and mult_a > 0, (w_act, mult_a)
        assert act.shape == (n,) and np.isfinite(act).all(), act.shape
        before = score.copy()
        score = score + mult_a * w_act * act
        assert not np.array_equal(before, score), "act leg did not change the score"
        act_info = {"spec": aspec_p, "arm": aspec.get("arm"), "weight": w_act, "mult": mult_a,
                    "model": aspec.get("model") or [m.get("model") for m in aspec["members"]],
                    "n_members": len(aspec.get("members", [None])),
                    "seconds": round(time.time() - t_a, 1)}
        print(f"[*] act leg: weight {w_act:.6f} × mult {mult_a} · {act_info['seconds']}s",
              flush=True)

    # ------------------------------------------------------------------ Stein leg (E531/E515, optional)
    # Stein/SURE self-consistency of the msma score net: score += mult * weight * |Zbar - mu| / sd,
    # Z = (||eps_hat||^2 - tr J) / P at the data's own noise level.  Enabled ONLY by a spec file --
    # `stein_spec.json` in the asset dir or JP_STEIN_SPEC -- so a spec-free path is a strict no-op.
    # mu/sd/weight are frozen TRAINING constants (e515).  Per-map pure: CPU probes seeded from the
    # map's own bytes, finite-difference r.J r (no backward), fixed batch shape (steindeploy).
    st, stein_info = None, None
    sspec_p = None if tier in ("nomsma", "base") else (os.environ.get("JP_STEIN_SPEC", "").strip()
                                                        or os.path.join(_ASSET_DIR, "stein_spec.json"))
    if sspec_p is not None and os.path.exists(sspec_p):
        import steindeploy as SDP                                    # noqa: E402
        sspec = json.load(open(sspec_p))
        sdir_s = os.path.dirname(os.path.abspath(sspec_p))

        def near_s(fn):
            p = os.path.join(sdir_s, fn)
            return p if os.path.exists(p) else asset(fn)
        w_st, mult_s = float(sspec["weight"]), float(sspec["mult"])
        assert w_st > 0 and mult_s > 0 and float(sspec["sd"]) > 0, sspec
        t_s = time.time()
        if "nets" in sspec:
            # 10-02 (e594): SEED ENSEMBLE of band+edge Stein readouts -- each sub-spec is one net's own L050 spec
            # (its frozen TRAINING constants and dose c), the leg is ens_c x the mean of the per-net mixes
            # (e587's arithmetic).  A spec without "nets" never reaches this branch, so single-net builds are unchanged.
            import steinbandedge as SBE                              # noqa: E402
            parts = []
            for sub in sspec["nets"]:
                assert "band" in sub and "edge" in sub and len(sub["members"]) == 1, sorted(sub)
                ss = SBE.SteinBandEdgeStream([near_s(c) for c in sub["members"]], mask, dev,
                                             nprobe=int(sub["nprobe"]), delta=float(sub["delta"]), spec=sub)
                parts.append(np.asarray(ss.score(maps), dtype=np.float64))
                del ss
            assert len(parts) >= 2, len(parts)

            class _Ens:                                              # same .score() contract as the streams
                def score(self, _maps):
                    return float(sspec["ens_c"]) * np.mean(parts, axis=0)
            sstream = _Ens()
        elif "pfw" in sspec:
            # 10-02 (e599/e604): PROBE-FREE Stein leg from witness gaps only (steinpfw: dilation + nonlinear witnesses,
            # one forward pass each); a spec without "pfw" never reaches this branch.
            import steinpfw as SPF                                   # noqa: E402
            sstream = SPF.PfwStream([near_s(c) for c in sspec["members"]], mask, dev, sspec)
        elif "dil" in sspec:
            # 10-02 (e595/e597): the probe-free DILATION witness readout (steindil) -- one forward pass per map, no
            # Hutchinson probes; a spec without "dil" never reaches this branch, so every other build is unchanged.
            import steindil as SDL                                   # noqa: E402
            sstream = SDL.DilStream([near_s(c) for c in sspec["members"]], mask, dev, spec=sspec)
        elif "wit" in sspec:
            # 10-02 (e599/e600): the band+edge readout PLUS Stein-witness add-ons (dilation / nonlinear witnesses of the
            # same net, one forward pass each) under one re-normalised dose; a spec without "wit" never reaches this.
            import steinwit as SWT                                   # noqa: E402
            # 10-03 (e623): cnn = the package CNN, read only by a witness term carrying a "cond" scale (steintheta).
            # 10-06 (e700/e701): resolve = near_s, read only by a "cs" (coarse Stein) term naming its own coarse net.
            sstream = SWT.SteinWitStream([near_s(c) for c in sspec["members"]], mask, dev, sspec, cnn=CKPT,
                                         resolve=near_s)
        elif "band" in sspec and "edge" in sspec:
            # 09-28 (E674): band + mask-edge-distance readout from ONE network pass (steinbandedge); its band and
            # Z_tot columns are the SteinBandStream columns, so a spec without "edge" never reaches this branch.
            import steinbandedge as SBE                              # noqa: E402
            sstream = SBE.SteinBandEdgeStream([near_s(c) for c in sspec["members"]], mask, dev,
                                              nprobe=int(sspec["nprobe"]), delta=float(sspec["delta"]), spec=sspec)
        elif "band" in sspec:
            # E556: the band spec ships the weighted mix  share*w_zg*zglob + (1-share)*w_b1*zb1  (weight 1.0);
            # its Z_tot column is bit-identical to SteinStream's, so zglob is unchanged (steinband).
            import steinband as SBD                                  # noqa: E402
            sstream = SBD.SteinBandStream([near_s(c) for c in sspec["members"]], mask, dev,
                                          nprobe=int(sspec["nprobe"]), delta=float(sspec["delta"]), spec=sspec)
        else:
            sstream = SDP.SteinStream([near_s(c) for c in sspec["members"]], mask, dev,
                                      nprobe=int(sspec["nprobe"]), delta=float(sspec["delta"]),
                                      mu=float(sspec["mu"]), sd=float(sspec["sd"]))
        st = np.asarray(sstream.score(maps), dtype=np.float64)
        assert st.shape == (n,) and np.isfinite(st).all(), st.shape
        before = score.copy()
        score = score + mult_s * w_st * st
        assert not np.array_equal(before, score), "Stein leg did not change the score"
        stein_info = {"spec": sspec_p, "arm": sspec.get("arm"), "weight": w_st, "mult": mult_s,
                      "band": bool("band" in sspec), "edge": bool("edge" in sspec),
                      "n_members": len(sspec["members"]), "nprobe": int(sspec["nprobe"]),
                      "seconds": round(time.time() - t_s, 1)}
        print(f"[*] Stein leg: {len(sspec['members'])} member(s) × {sspec['nprobe']} probes · weight "
              f"{w_st:.6f} × mult {mult_s} · {stein_info['seconds']}s", flush=True)

    # ------------------------------------------------------------------ gates
    res = {"n": int(n), "pad_rows": int(pad), "flagged": int(flag.sum()), "lambda": lam,
           "lift": lift, "base_family": family, "tier": tier,
           "maps": maps_path, "model_dir": model_d, "hinge_dir": hinge_d,
           "extract_log": log, "weights": diag["weights"]}
    ref_b = os.environ.get("JP_REF_BASE", "").strip()
    ref_f = os.environ.get("JP_REF_FLAG", "").strip()
    ok = True
    if ref_f:
        cf = np.load(ref_f).astype(bool)[:len(flag)]
        only_c = int((cf & ~flag).sum())
        only_d = int((~cf & flag).sum())
        res.update(flag_cached=int(cf.sum()), flag_only_cached=only_c, flag_only_deploy=only_d,
                   flag_set_equal=bool(only_c == 0 and only_d == 0))
        ok &= res["flag_set_equal"]
        print(f"[{'+' if res['flag_set_equal'] else '!'}] FLAG SET: cached {int(cf.sum())} · "
              f"deploy {int(flag.sum())} · cached-only {only_c} · deploy-only {only_d}", flush=True)
    if ref_b:
        cb = np.load(ref_b).astype(np.float64)[:len(base)]
        # The CACHED reference was itself built with a partial final batch whenever n %% BATCH != 0,
        # so its trailing block carries the very artifact pad_to_batch removes.  Gate on the
        # full-batch PREFIX the two paths must agree on, and report the tail separately rather than
        # calling a known, explained difference a failure.
        k = n - (n % BATCH)
        if k and k < n:
            tail_d = float(np.abs(base[k:] - cb[k:]).max())
            res.update(gate_prefix_rows=k, tail_rows=n - k, tail_max_abs_diff=tail_d,
                       tail_note=("cached reference used a PARTIAL final batch here; the padded "
                                  "path is the correct one, so a difference is expected"))
            print(f"[*] gating the full-batch prefix 0..{k - 1}; the trailing {n - k} rows differ "
                  f"by {tail_d:.3e} because the CACHED reference computed them in a partial batch",
                  flush=True)
        else:
            k = n
        # NEVER rebind `base` here: it is saved as a diagnostic below, and slicing it in place
        # silently wrote a 9984-row base.npy beside a 10000-row ood_scores.npy on the first
        # full run.  Gate on locals instead.
        gb, cb = base[:k], cb[:k]
        d = float(np.abs(gb - cb).max())
        rel = d / max(float(np.abs(cb).max()), 1e-300)
        # ORDER is what the rank-only metric reads.  Exact argsort equality is the strong form;
        # the honest form charges only inversions LARGER than the measured 1e-14 GPU floor, so
        # sort by the reference and measure the worst monotonicity violation of the rebuild.
        exact_order = bool(np.array_equal(np.argsort(gb, kind="stable"),
                                          np.argsort(cb, kind="stable")))
        bs = gb[np.argsort(cb, kind="stable")]
        worst_inv = float(np.max(np.maximum.accumulate(bs) - bs)) if len(bs) else 0.0
        order_ok = worst_inv < 1e-12
        # The tolerance is RELATIVE: the base score's scale is ~1e4, so an absolute 1e-12 bound is
        # stricter than float64 round-off and would fail a bit-identical path (measured: abs
        # 1.6e-10 = rel 1.3e-14, with argsort identical and zero inversions).
        res.update(base_max_abs_diff=d, base_rel_diff=rel, base_order_identical=exact_order,
                   base_worst_inversion=worst_inv, base_order_ok=order_ok,
                   base_rel_tolerance=1e-12)
        ok &= exact_order and order_ok and rel < 1e-12
        print(f"[{'+' if order_ok else '!'}] BASE: max|d| = {d:.3e} (rel {rel:.3e}) vs the "
              f"measured ~1e-14 GPU floor · argsort identical = {exact_order} · worst inversion "
              f"= {worst_inv:.3e}", flush=True)

    # msma leg vs its CACHED stream (the training job's test_score.npy, or a seed average of
    # several).  Not bit-exact by design (E412: float, max_rel ~1%), so the gate is scoped to
    # what the rank-only metric reads: rank correlation of the stream, and the FUSED arm's top set
    # at the depth of the FPR~0.001 boundary (rank ~3048 of 10000) must be IDENTICAL.
    if msma_info is not None:
        res["msma"] = msma_info
    ref_m = os.environ.get("JP_REF_MSMA", "").strip()
    if ref_m:
        assert ms is not None, "JP_REF_MSMA is set but no msma leg ran"
        cm = np.load(ref_m).astype(np.float64)[:n]
        rel_m = float(np.max(np.abs(ms - cm) / np.maximum(np.abs(cm), 1e-12)))
        ra, rb_ = np.argsort(np.argsort(ms)), np.argsort(np.argsort(cm))
        rho_m = float(np.corrcoef(ra, rb_)[0, 1])
        fused_c = (score - mult * w_ms * ms) + mult * w_ms * cm
        kk = max(1, int(round(0.3048 * n)))
        top_d = set(np.argsort(-score, kind="stable")[:kk].tolist())
        top_c = set(np.argsort(-fused_c, kind="stable")[:kk].tolist())
        sw = len(top_d - top_c)
        m_ok = bool(rho_m > 0.9999 and rel_m < 0.05 and sw == 0)
        res.update(msma_ref=ref_m, msma_max_rel=rel_m, msma_spearman=rho_m, msma_topk=kk,
                   msma_topk_swaps=sw, msma_gate_ok=m_ok)
        ok &= m_ok
        print(f"[{'+' if m_ok else '!'}] MSMA: spearman {rho_m:.7f} · max_rel {rel_m:.3e} · "
              f"fused top-{kk} swaps vs cached {sw}", flush=True)

    # act leg vs its CACHED stream (e466's screened test vector, reproduced by e469 at rho 1.0).
    # Float-level (TF32 convs, batch tiling), so gate what the metric reads: stream rank rho and
    # the FUSED arm's top set at the FPR~0.001 depth must be IDENTICAL.
    if act_info is not None:
        res["act"] = act_info
    if stein_info is not None:
        res["stein"] = stein_info
    ref_a = os.environ.get("JP_REF_ACT", "").strip()
    if ref_a:
        assert act is not None, "JP_REF_ACT is set but no act leg ran"
        ca = np.load(ref_a).astype(np.float64)[:n]
        rel_a = float(np.max(np.abs(act - ca)) / max(float(np.abs(ca).max()), 1e-300))
        ra_, rc_ = np.argsort(np.argsort(act)), np.argsort(np.argsort(ca))
        rho_a = float(np.corrcoef(ra_, rc_)[0, 1])
        fused_ca = (score - mult_a * w_act * act) + mult_a * w_act * ca
        kk = max(1, int(round(0.3048 * n)))
        sw_a = len(set(np.argsort(-score, kind="stable")[:kk].tolist())
                   - set(np.argsort(-fused_ca, kind="stable")[:kk].tolist()))
        a_ok = bool(rho_a > 0.9999 and rel_a < 1e-3 and sw_a == 0)
        res.update(act_ref=ref_a, act_scale_rel=rel_a, act_spearman=rho_a, act_topk=kk,
                   act_topk_swaps=sw_a, act_gate_ok=a_ok)
        ok &= a_ok
        print(f"[{'+' if a_ok else '!'}] ACT: spearman {rho_a:.7f} · scale-rel {rel_a:.3e} · "
              f"fused top-{kk} swaps vs cached {sw_a}", flush=True)

    # per-map purity: a different batch tiling must give the identical flag vector
    nsub = min(300, len(maps))
    sub = np.asarray(maps[:nsub])
    pure = bool((hd.flag(sub, batch=nsub) == hd.flag(sub, batch=7)).all())
    res["flag_batch_invariant"] = pure
    ok &= pure
    print(f"[{'+' if pure else '!'}] PER-MAP PURITY: batch {nsub} vs batch 7 identical = {pure}",
          flush=True)

    res["gate_ok"] = bool(ok)
    res["deployall_rel_diff"] = res.get("base_rel_diff", 0.0) if ok else 1.0
    np.save(os.path.join(out_dir, "ood_scores.npy"), score)
    np.save(os.path.join(out_dir, "flag.npy"), flag)
    np.save(os.path.join(out_dir, "base.npy"), base)
    if ms is not None:
        np.save(os.path.join(out_dir, "msma.npy"), ms)
    if act is not None:
        np.save(os.path.join(out_dir, "act.npy"), act)
        for k, r in enumerate(act_raw or []):
            np.save(os.path.join(out_dir, f"act_m{k}.npy"), r)
    if st is not None:
        np.save(os.path.join(out_dir, "stein.npy"), st)
    json.dump(res, open(os.path.join(out_dir, "deploy_all.json"), "w"), indent=1)
    print(f"[{'+' if ok else '!'}] DEPLOYALL GATE: {'PASS' if ok else 'FAIL'} — wrote "
          f"ood_scores.npy ({len(score)})", flush=True)
    assert ok, "raw-maps deploy path does not reproduce the cached path"


if __name__ == "__main__":
    import detmode                                                   # noqa: E402
    detmode.enable()     # bit-exact re-runs (terms: a re-run must not differ; E505/E506)
    main()
