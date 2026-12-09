# Training provenance of every shipped asset (`submission_bundle/`, COMPLIANT xcf build, final 10-13: nine-column base read by the top3 combiner, no hull)

Purpose: rebuild each of the 20 assets in `submission_bundle/MANIFEST.json` from the raw TRAINING data. No asset is fit on
a test map; the only public-board inputs are the scalar constants listed in §C. Every command below ran as one SLURM job
from `scripts/` after `source setup_env.sh`, with `$OUTPUT_DIR` = `scripts/results/<run>/` (the exact script is
`scripts/results/<run>/run.sh`). Raw data: `$LENSING_DATA_DIR/` — `WIDE12H_bin2_2arcmin_kappa_newrealization.npy`
(101 cosmologies × 256 noiseless maps), `label_newrealization.npy`, `WIDE12H_bin2_2arcmin_mask.npy`; Phase-1 noiseless maps
under `phase1/` (Stein net only). Training maps are noiseless; every extractor adds the kit survey noise (σ = 0.025820).

## A. Asset → producing run

| asset | sha256[:12] | producing run | script | role |
|---|---|---|---|---|
| best9_model.npz | 89e040289242 | e725_combassets_s0/eq9_top3 (e720 nine-column store + `comb`/`comb_scale` keys) | e725_combassets.py | COMPLIANT base: nine training-fit columns read by the label-free top3 combiner; no test vector (B7, B8) |
| hinge_deploy.json | cc3eacba1252 | e725_combassets_s0/eq9_top3 | e725_combassets.py | no hull rules in this build (rules = []); SIG + edge ratios (training) |
| cnn.pt | d4a0f8b0e2ff | cnnband_high12_w32_e12_s0 | train_cnn.py | regression CNN (base `cnn` column + act leg) |
| sigma_ref_features2.json | 14ad867989ae | feat2_extract_s0 | features2.py | features2 reference sigma (TRAIN) |
| WIDE12H_bin2_2arcmin_mask.npy | ffe44ff93ad3 | organizer file | — | survey mask |
| msma_spec.json | c17d4956688d | e447_kdpkg_s0 | e447_kdpkg.sh | msma leg spec (weight from e445) |
| msma_e395_msmacap_s0.pt | 23b0bb590fa3 | e395_msmacap_s0 → e409_msmadeploy_s0/pkg | e389_msma.py | msma member, seed 0 |
| msma_e403_msmacap_s{1,2,3}.pt | cf125b2c400b / 4132fcb67f96 / 9b71f1f2232e | e403_msmacap_s{1,2,3} → e409 | e389_msma.py | msma members, seeds 1-3 |
| msma_*_kd4o{0,4,8,12}_ref.npy | b8811d815695 / 81ddd54de560 / 1831e118acc6 / 3b82d34e51c3 | e440_msmakd4_s0, e444_msmakd4_off{4,8,12}_s{1,2,3} | e440_msmakdraw.py, e443_msmakdraw16.py | per-member TRAINING reference features (K=4 CPU-seeded draws) |
| act_spec.json | cdb6e4ef138d | hand-assembled from e469/e472/e474 (its `provenance` field) | — | act leg spec |
| cnn_pca4_model.npz | 4eed65ee65b2 | e469_actrobust_s0 | e469_actrobust.py | activation moments readout (101×232 TRAIN maps) |
| gram_pca8_model.npz | 599adbf7b5e8 | e472_actgram_s0 | e472_actgram.py | activation Gram readout (TRAIN maps) |
| stein_e535_spec_p1_e20_raw.pt | 1f3595a98036 | e535_spec_p1_e20_s0 (`score_raw.pt`, copied to package/stein_members/) | e535_steinnet.py | Stein-only denoising score net |
| stein_spec.json | 1d21ffeb698f | e617_xwspec_cf10j05_s0 (→ package/cand_xcf10j05/) | e617_xwspec.py | Stein leg spec: TRAINING means/covariances, weights, doses (xcf; no flip-stability term, KC113) |
| msma_spec_msma1.json | ab421f3e8ab6 | = package/fallback_kd1/msma_spec.json (gated E454) | — | runtime tier msma1 spec |

## B. Runs in dependency order (verbatim commands; boilerplate trimmed)

**B1. Base features (all from raw training/test maps)**
- `feat_extract_train_s0`: `python scripts/features.py --split train --out $OUTPUT_DIR/feat_train.npy --noise-seed 0 --batch 64`
- `feat_extract_test_s0`: `python scripts/features.py --split test --out $OUTPUT_DIR/feat_test.npy --batch 64`
- `feat2_extract_s0`: `python features2.py --split train --out $OUTPUT_DIR/f2_train.npy --noise-seed 0 && python features2.py --split test --out $OUTPUT_DIR/f2_test.npy --sigref $OUTPUT_DIR/sigma_ref_features2.json`
- `scat_train_s0` / `scat_test_s0`: `python scattering.py --split {train --noise-seed 0,test} --out $OUTPUT_DIR/scat.npy --batch 32`
- `pdps2_blocks_s0`: `python pdps2.py --out-dir $OUTPUT_DIR --batch 64 --noise-seed 0`
- `cnnband_high12_w32_e12_s0` (seed 0): `python train_cnn.py --out-dir $OUTPUT_DIR --band high --band-sigma 12 --width 32 --epochs 12 --seed 0 && bash embed_all.sh bandH12a $OUTPUT_DIR/cnn.pt $SLURM_SUBMIT_DIR/scripts/results high 12.0`
- `altdir_s0`: `python altdir.py $OUTPUT_DIR <feat2_extract_s0> <pdps2_blocks_s0> <cnnband_high12_w32_e12_s0/cnn.pt> ...`
- per-draw noise cache `<draws>` (temporary; seed-reproducible from the MANIFEST `draw_recipe`).

**B2. Base model and hinge**
- `e323_best9persist_s0`: `JP_SAVE=$OUTPUT_DIR JP_SAVE_ONLY=1 python jointprof.py $OUTPUT_DIR $R/feat2_extract_s0 $R/pdps2_blocks_s0 $R/cnnband_high12_w32_e12_s0/cnn.pt $R/altdir_s0 <draws>; python best9deploy.py $OUTPUT_DIR $OUTPUT_DIR` → best9_model.npz (407 arrays).
- `e285_k1_distinct_s0` (rule screens over tail/order/stat/aniso/edge feature runs e245/e248/e252/e256/e259; command in its run.sh) → `e347_k1s6_s0`: `JP_DROP="an:r64a_absmax,sf:cneg_5" python e346_k1deploy.py $OUTPUT_DIR $R $R/e285_k1_distinct_s0/scores_sfstrict_k1.npy $R/e323_best9persist_s0/scores_best9deploy.npy ...` → `e348_k1s6_e2e_s0`: `python e348_e2e_gate.py $OUTPUT_DIR $R/e347_k1s6_s0/hinge_k1sub.json $R/e323_best9persist_s0 ...` → hinge_deploy.json.

**B3. msma leg (multiscale score-matching; 4 seeds)**
- `e395_msmacap_s0`: `JP_SMOKE=0 JP_EPOCHS=10 JP_TEST=1 JP_WIDTH=64 JP_SEED=0 python e389_msma.py $OUTPUT_DIR`
- `e403_msmacap_s{1,2,3}`: same with `JP_SEED={1,2,3}`
- `e409_msmadeploy_s0`: `JP_MSMA_MEMBERS=e395_msmacap_s0,e403_msmacap_s1,e403_msmacap_s2,e403_msmacap_s3 JP_ARMS_CHECK=...` (full command in its run.sh; packages the member checkpoints into `pkg/`)
- `e440_msmakd4_s0`: `JP_MEMBER=e395_msmacap_s0 JP_K=4 python e440_msmakdraw.py $OUTPUT_DIR`; `e444_msmakd4_off4_s1`: `JP_MEMBER=e403_msmacap_s1 JP_K=4 JP_KVARS=1,2 JP_DRAW_OFFSET=4 python e443_msmakdraw16.py $OUTPUT_DIR` (offsets 8/12 for s2/s3) → per-member TRAINING `k4/ref_feat.npy`
- `e445_kdscreen_s0` → `fuse_report.json` (training-derived stream weight w_train on 2424 held-out TRAINING maps)
- `e447_kdpkg_s0`: `bash e447_kdpkg.sh $OUTPUT_DIR` → `pkg/` (4 ckpts + 4 refs) + msma_spec.json (weight = e445 w_train, mult 0.85)

**B4. act leg (internal activations of the base CNN)**
- `e469_actrobust_s0`: `python e469_actrobust.py $OUTPUT_DIR` → cnn_pca4_model.npz (per-stage PCA + per-cosmology Gaussians on 101×232 TRAIN maps)
- `e472_actgram_s0`: `python e472_actgram.py $OUTPUT_DIR` → gram_pca8_model.npz (fixed seeded 32-channel projections)
- member weights / w_c: `e474_gramfuse_s0` (op_spread ratios on 2424 held-out TRAINING maps); spec gated by `e470_pkgfull_act_s0` (`python e470_pkgfull_act.py $OUTPUT_DIR`).

**B5. Stein leg**
- `e535_spec_p1_e20_s0` (seed 0, Phase-1 + Phase-2 TRAINING maps): `JP_MULT_HI=1.0 JP_EMA=0.999 JP_P1=1 JP_WIDTH=64 JP_EPOCHS=20 JP_SEED=0 python e535_steinnet.py $OUTPUT_DIR` → score_raw.pt (shipped; EMA weights not used)
- band features `e551_bandspe20_p6_s0` (array 0-7): `JP_CKPTS=$R/e535_spec_p1_e20_s0/score_raw.pt JP_MEMBER_NAMES=stein_e535_spec_p1_e20_raw.pt JP_NPROBE=6 JP_NSHARD=8 JP_SHARD=$SLURM_ARRAY_TASK_ID JP_FEATDIR=$R/e551_bandspe20_p6_s0/feats python e539_steinbanddeploy_multi.py $OUTPUT_DIR`; aggregate `e551_bandspe20agg_p6_s0` (same with `JP_AGG=1`)
- edge features `e575_edge_spe20_s0` (array 0-7): `JP_CKPTS=... JP_NPROBE=6 JP_NSHARD=8 JP_SHARD=$SLURM_ARRAY_TASK_ID JP_FEATDIR=$R/e575_edge_spe20_s0/feats python e575_steinedge.py $OUTPUT_DIR`; aggregate `e575_edgeagg_spe20_s0`: `JP_AGG=1 JP_NSHARD=8 JP_NETAGG=e551_bandspe20agg_p6_s0 JP_FEATDIR=$R/e575_edge_spe20_s0/feats python e575_steinedge.py $OUTPUT_DIR`
- L050 mix spec `e581_edgespec_L050_s0`: `JP_MIX=L050 JP_CAND_DIR=.../package/cand_edgeL050 python e581_edgespec.py $OUTPUT_DIR`
- witness features: `e595_steindil_feats_spe20_s0`: `JP_MODE=feats python e595_steindil.py $OUTPUT_DIR`; `e598_steinnlw_feats_spe20_s0`: `JP_MODE=feats python e598_steinnlw.py $OUTPUT_DIR`; `e615_crosswit_feats_spe20_s0`: `python e615_crosswit.py $OUTPUT_DIR`; arm aggregate `e615_crosswit_agg2_spe20_s0`: `JP_AGG=1 JP_FEATRUN=e615_crosswit_feats_spe20_s0 JP_ARMS='...;zx_cf:1.0+zwj:0.5;...' python e615_crosswit.py $OUTPUT_DIR`
- `e617_xwspec_cf10j05_s0`: `JP_ARMSPEC='zx_cf:1.0+zwj:0.5' JP_CAND_DIR=.../package/cand_xcf10j05 python e617_xwspec.py $OUTPUT_DIR` → stein_spec.json (base = cand_edgeL050 spec; witness means/covariances from TRAINING reference features; w, c_wit from e615_crosswit_agg2_spe20_s0)
- flip-stability features `e638_ttastab_xcf_s0`: `python e638_ttastab.py $OUTPUT_DIR` → tta_ref.npy (the package CNN's (Om,S8) shifts under the 3 non-identity D2 flips of map+mask, on TRAINING reference maps) and the arm zx_cf1000_zwj0500_ztta_os0500 (w, c_wit)
- `e639_ttaspec_xcfos05_s0`: `JP_CAND_DIR=.../package/cand_xcf10j05_ttaos05 python e639_ttaspec.py $OUTPUT_DIR` → stein_spec.json (xcf spec + tta block: TRAINING mean/covariance from e638 tta_ref, w and c_wit from the e638 arm); shipped since 10-05 (server 961216)

**B6. Package and gates**
- `python mkpackage.py <stage>` then `bash <stage>/make_bundle.sh <dest>` (closure derived by `pkgclosure.py`); refresh = `bash e431_bundlerefresh.sh $OUTPUT_DIR` (deliverable = e431_bundlerefresh_xcf_v2_s0/bundle).
- Gates: `e517_pkgfull_xcf10j05_s0` (full 10k vs the screened arm: 0 top-K swaps), `e584_tiergate_xcf_s0` (tiers), `e633_freshenv_t25np22_full_s0` (py3.10 / torch 2.5.1 fresh env: 0 swaps), `e635_permgate_xcf_n512_s0` (test-order invariance).
- 10-05 xcf+tta build: deliverable = `e431_bundlerefresh_xcftta_s0/bundle`; gates `e517_pkgfull_xcfttaos05_s0` (0 swaps vs the e639 arm), `e584_tiergate_xcfttaos05_s0` (tiers), `e633_freshenv_xcftta_full_s0` (py3.10 / torch 2.5.1 fresh env, all 10k maps: rc 0, 0 top-K swaps, 7991 s; KC95), `e633_freshenv_xcftta_cpu64_s0` (CPU-only, 64 maps: completes, ~26 s/map; its summary.txt compares against the OLD xcf reference, KF23), `e649_ttacpu_n64_s0` (CPU vs GPU on the shipped reference: Stein leg within 0.0013 on every map, flip term z to 2.7e-5; KC96).
- 10-05 19:01 LOW-MEMORY refresh (code-only; assets unchanged): deliverable = `e431_bundlerefresh_lowmem_s0/bundle` (vs the xcf+tta bundle only `MANIFEST.json`, `README.md`, `scripts/msmakd.py` differ: msma forward micro-batched to fit the card). Gates `e650_lowmem_gate_n384_s0` (L40S bit-identical to the xcf+tta bundle on every leg; emulated 24/16/12/8 GB cards complete; KC98), `e633_freshenv_lowmem_full_s0` (full 10k fresh env: rc 0, 8316 s, 0 top-K swaps at K 2900-3800; KC99), `e651_capfull_c14500_s0` (full 10k fresh env under an emulated 16 GB card: rc 0, 8130 s, 0 swaps; KC100).

**B7. COMPLIANT REBUILD (10-07) -- replaces the base store and the hinge of every build above**
- Audit (10-06/07): the pre-10-07 best9 weights were fitted by `optw.optimise(..., None)` on an objective computed over the 10k
  public test maps (jointprof.py); the k1s6 rule set was chosen by a test-scored greedy (e267.py) with two rules dropped on the
  Phase-1 noisy TEST file (e346_k1deploy.py); λ = 2 sat on a test-priced plateau (jointprof.py); the store carried the public-test
  score vector `scores_ref`. All are replaced:
- `e709_compliant_xcf_s0`: `python e709_compliant.py $OUTPUT_DIR` → label-free base weights (eq = 1s; fis = Σ⁻¹1 over the five
  standardised columns on the 2424 held-out InD TRAINING maps, negatives clipped), scale s and LIFT on those maps, λ = 2 by design.
- `e710_compliant_assets_s1`: `python e710_compliant_assets.py $OUTPUT_DIR` → per-candidate `best9_model.npz` (weights := s·w,
  lift; `scores_ref` and `ho_ref` deleted) + `hinge_deploy.json`; hinge deploy path == cached flags on raw maps.
- `e713_hullmargin_s0`: `python e713_hullmargin.py $OUTPUT_DIR` → the hull: e709's 514 pool rules (training extremes, zero
  Phase-1 TRAINING triggers) pushed out by δ·|extreme − q99.9|, δ = 6.0 = the smallest grid margin whose split-half-by-realization
  honest InD fire rate on TRAINING maps is ≤ 2e-4 (pre-registered). Training-side reads: `e712_hingesupport_s1`.
- SUPPORT FIX (rule R−1, 10-07): the five-column support above is what the test-fitted optimiser left non-zero, so the FINAL
  candidates weight all nine columns. `e719_support_s0`: `python e719_support.py $OUTPUT_DIR` → refits the four restored
  columns' TRAINING models (ps χ², prior KDE, oop5 / oopnu KDE) and their held-out-InD z-scales; eq9 = 1s, fis9 = Σ⁻¹1 over nine
  (clipped). `e720_deadassets_s0`: `python e720_deadassets.py $OUTPUT_DIR` → per-candidate `best9_model.npz` with `dead.*`
  arrays (read by `deadcols.py` from `best9deploy.test_score`) + hinge json (none or e713 hull_m). Hull support re-read: e721.
- Bundle: mkpackage (Stein spec `package/cand_xcf10j05`) → `compliant_overlay.overlay` (swaps the two assets, MANIFEST, README) →
  gates `e711_compliant_pkgfull_*_s1` / `e714_*` (bundle's own entry point on raw maps vs the cache arithmetic); nine-column
  bundles `e714_compliant_pkgfull2_{eq9,fis9}_{none,hullm}_s0`.

**B8. FINAL BUILD (top3 combiner; ruled by the team 10-13)**
- `e724_comb9_s0`: `python e724_comb9.py $OUTPUT_DIR` → label-free combiners over the nine standardised base columns
  (top-k mean, log-sum-exp) and their arms; top3 = mean of each map's 3 largest columns (k fixed on training-side reads).
- `e725_combassets_s0`: `python e725_combassets.py $OUTPUT_DIR` → per-combiner `best9_model.npz` (adds `comb` / `comb_scale`,
  read by `best9deploy.COMBS`; no-op when absent) + `hinge_deploy.json`.
- `e714_compliant_pkgfull2_eq9_top3_s1`: `JP_ASSETDIR=$R/e725_combassets_s0/eq9_top3 JP_ARM=$R/e724_comb9_s0/arm_eq9_top3.npy
  JP_FLAGREF=none JP_CTL=$R/e720_deadassets_s0/arm_eq9_none.npy python e714_compliant_pkgfull2.py $OUTPUT_DIR` → the bundle
  (= `submission_bundle/`), its own entry point on raw maps vs the arm: max rel diff 4.4e-18, 0 top-K swaps at K 2900-3800.
- Organizer-image replica (10-13): the Codabench ZIP run by the organizers' `run_ingestion.py --codabench` inside
  `ayaga3540/fair_universe:v1.0` (python 3.12, torch 2.13) on one L40S with 4 CPUs / 32 GiB: 2 h 09 min; vs the scores uploaded as submission 970479 max diff
  1.2e-5 of the range, 0 top-K swaps at K 2900/3048/3312 (1 at 3800). Uploaded to Codabench 18339 as submission 985927
  (cluster data-path defaults in the scripts and MANIFEST rewritten to /data/lensing; unused at inference).

## C. Constants not produced by a training-only fit (disclose)

- NONE of the shipped assets is fitted on public test maps (B7). Choices made with public-LEADERBOARD reads (the organizers'
  scoring of whole submissions): msma / act / Stein mult = 0.85; L050 mix fractions (.25 / .5 / .25); witness doses zx_cf a = 1.0,
  zwj a = 0.5 — each chosen between a few candidates by server reads; and the pick among the label-free base candidates
  {eq9, fis9} × {no hinge, margin hull} and the label-free combiners under the selection rule pre-registered 10-07 (WRITEUP §6). The stream WEIGHTS (w_train,
  w_c, c_wit, w_zg/w_b1/w_e) are training-derived spread matches on held-out TRAINING maps.
- History (superseded, disclosed): before 10-06 candidates were also pre-screened with statistics over public test maps and the
  Phase-1 organizer-noised test maps (WRITEUP §3-4); the flip-stability term (ztta_os) was dropped for lack of training-side support.

## D. Gaps

- `e285_k1_distinct_s0`'s upstream feature runs (e245/e248/e252/e256/e259) are named in its run.sh but not expanded here.
- The per-draw cache under scratch is not kept; its recipe is in MANIFEST `draw_recipe` / scripts/README.md §7.5.
- act_spec.json and msma_spec_msma1.json were assembled from the named runs' outputs (their `provenance` fields), not by one script.
