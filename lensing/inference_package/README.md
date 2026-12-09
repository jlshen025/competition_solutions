# Final-evaluation package -- NeurIPS 2026 Weak Lensing Uncertainty Challenge, Phase 2

`ood_scores[i]` is a pure function of map `i` alone.  Higher means more out-of-distribution.

## Run it

    python run_package.py --maps MAPS.npy --out OUT_DIR

`MAPS.npy` is `(N, 132019)` float16 or float32: the survey pixels flattened under
`assets/WIDE12H_bin2_2arcmin_mask.npy` (`mask.sum() == 132019`).  Output: `OUT_DIR/ood_scores.npy`
and `OUT_DIR/result.json` (`{"ood_scores": [...]}`).  `--maps` is the ONLY external input: every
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
    scores = Model().fit().predict({"data": maps})   # maps: (N, 1424, 176) or (N, 132019)
    scores = Model(tier="msma1").fit().predict(...)   # a runtime tier, as --tier below

## Runtime tiers (`--tier`, default `full`)

The msma leg is ~2/3 of the runtime and the Stein leg ~1/3.  A tier only shrinks or drops legs
(`msma1`: one msma member; `nomsma_stein`: no msma; `nomsma`: no msma and no Stein; `base`: also no
act); every leg a tier keeps is byte-for-byte the gated deliverable's.  Use `full` whenever the
budget allows, else the first tier down that fits.

| tier | legs | public-phase server score (PRE-10-07 base lineage, superseded) | GPU (one L40S) / 10k maps | CPU / 10k maps |
|---|---|---|---|---|
| `full` | base + hinge + msma (4 members) + act + stein (Stein-only net, 6 probes, fp32, band + mask-edge readout + cross-scale quadratic and dilation Stein witnesses + the package CNN's flip-stability term) | 0.77286 (sub 961216) | ~8057 s | ~69 h |
| `msma1` | base + hinge + msma (member s0) + act + stein | not server-read | ~4252 s | ~37 h |
| `nomsma_stein` | base + hinge + act + stein | 0.77198 (sub 961545) | ~3007 s | ~26 h |
| `nomsma` | base + hinge + act | 0.70668 (sub 957018) | ~240 s | ~2.5 h |
| `base` | base + hinge | 0.68615 (sub 930949) | ~220 s | ~2.36 h |

## What the score is

    score = base + lambda * LIFT * hull_flag + mult * weight * msma + mult_act * weight_act * act + mult_st * weight_st * stein,  lambda = 2.0, LIFT = 38.48973278563903, mult = 0.85, weight = 0.26356155507940626, mult_act = 0.85, weight_act = 1.0364200070263734, mult_st = 0.85, weight_st = 1.0

* `msma` -- the mean over 4 independently seeded 6.16M-parameter noise-conditional
  score networks of a per-cosmology profiled chi2 on multiscale score statistics (scores read at the
  survey noise level and two higher levels, extra noise seeded from the map's own bytes).  `weight`
  matches its spread to the base's on 2424 held-out TRAINING maps; `mult` is the dose.
* `act` -- the SAME CNN as the base's `cnn` column, read INSIDE, at the end of each of its 5 resolution
  stages and two ways from ONE forward pass: (i) the survey-mask-weighted per-channel mean and log-std
  of the activation; (ii) the masked covariance of a fixed 32-channel projection -> log-variances
  + cross-channel correlations (Gram statistics).  Each: per stage the first principal axes (4 / 8,
  fit on TRAINING maps), a per-cosmology Gaussian chi2 minimised over the 101 training cosmologies;
  act = mean(weight_k * chi2_k) with member weights 0.5017445107825195, 0.24512777603199565.  FP32, deterministic, no added noise.  `weight_act` matches the leg's spread to
  the base's on 2424 held-out TRAINING maps; `mult_act` is the dose.
* `stein` -- Stein/SURE self-consistency of `stein_e535_spec_p1_e20_raw.pt`, a Stein-only denoising score network trained on InD TRAINING maps at the survey noise level
  (not an msma member), at the data's own noise level:
  Z = (||eps_hat||^2 - tr J) / P, which Stein's lemma makes zero-mean in distribution;
  tr J by 6 Rademacher probes (CPU generator seeded from the map's own bytes) and a central
  finite difference (delta 0.01) of two forward passes.  zglob = |Z - mu| / sd with mu, sd frozen
  from 16,160 TRAINING maps.  `weight_st` matches the leg's spread to the base's on 2424 held-out
  TRAINING maps; `mult_st` is the dose.
  BAND SPEC (E556): the same two terms are also split over 6 Fourier annuli (|k| edges [0.03, 0.06, 0.12, 0.2, 0.3] cycles/px,
  Parseval), giving per-band gaps Z_b; zb1 = the pooled Mahalanobis distance of (Z_b) from its TRAINING mean
  (covariance over 16,160 TRAINING maps), and the shipped stein = 0.5 * w_zg * |Z - mu|/sd + 0.5 * w_b1 * zb1
  (w_zg = 17.5566, w_b1 = 22.3026, weight_st = 1).
  EDGE SPEC (09-28, supersedes the band mix above): from the SAME network evaluations the two terms are
  also summed over 5 bins of city-block distance to the nearest unobserved pixel (lower edges [1, 2, 4, 8, 16] px,
  a fixed function of the survey mask); zedge = the pooled Mahalanobis distance of those bin gaps from
  their TRAINING mean (covariance over 16,160 TRAINING maps), and the shipped
  stein = 1.05691 * (0.25 * w_zg * zglob + 0.5 * w_b1 * zb1 + 0.25 * w_e * zedge)  (w_e = 23.1002;
  the leading constant matches the mix's spread to the band mix's on held-out TRAINING maps).
  WITNESS ADD-ONS (10-02, e599/e600, supersede the edge mix's leading constant): Stein's identity E[n . g(u)] = E[div g(u)]
  holds for ANY smooth witness g, so the same net also gives one-pass gaps G = (eps_hat . g - div g) / P for
  (i) the DILATION witness g = M P u (P = the Fourier annuli and mask-edge-distance bins above: zwj = their pooled
  Mahalanobis distance) and (ii) NONLINEAR witnesses g = M K phi(K u / s) (K = Gaussian smoothing of width [0.0, 1.0, 2.0, 4.0] px,
  phi = []: zn_* = the Mahalanobis distance of the gaps across smoothing scales); means and covariances over
  16,160 TRAINING maps.  The shipped stein = 0.594113 * (L050 mix without its constant + sum_t a_t * w_t * z_t)
  with terms zx_cf (a = 1, w = 13.4397); zwj (a = 0.5, w = 26.1632) (the leading constant matches the total's spread to the band mix's on held-out TRAINING maps).
  CROSS-SCALE quadratic witnesses (10-03, e615/e617, kind xw, steinxw.py): g = M K_a[(K_b u / s_b)(K_c u / s_c)] for scale pairs b < c
  over 0/1/2/4 px (zx_cf: outer smoothing a = the finer scale b), div g in closed form; same one forward pass.

* `base` -- all nine standardised columns `[cnn, ps, prior, cons, oop5, oopnu, b1, filter, coh]`: profiled chi2 minima over the
  101 TRAINING cosmologies (cnn, ps, cons, b1, filter, coh), the -log KDE density of the CNN's best-fit cosmology (prior)
  and of the K7 ridge label estimates (oop5, oopnu; `scripts/deadcols.py`), each standardised by held-out TRAINING constants,
  combined by a LABEL-FREE per-map rule fixed before any evaluation map was read: the MEAN OF THE THREE LARGEST of the nine standardised columns, per map (a label-free 'any column is extreme' rule; no weights, no column selection), times the null-spread
  scale s = 5.60534 (`comb` = 'top3' and `comb_scale` in `best9_model.npz`; `best9deploy.COMBS`), so every leg's training-derived
  spread match is against THIS base's null.  The rule depends on the map alone.
* `hull_flag` -- NOT USED by this build (rules = [], hull_flag == 0 for every map).
* LIFT = q99.9 - median of the base on the 2424 held-out InD TRAINING maps; lambda = 2.0 by design (a flagged median
  map clears the InD q99.9 by one LIFT).  LIFT is BASE-SPECIFIC: `deployall.py` asserts `JP_LIFT` (read from
  MANIFEST.json) against the lift `best9_model.npz` records.

**COMPLIANCE (10-07 rebuild).**  Earlier builds of this package carried base weights, a hinge rule set and a base
null scale that had been fitted or selected with computations over the public test maps.  This build replaces every
such constant with the TRAINING-defined one above; no asset stores, reads or was fitted on public test maps.  The public
maps were used only as INFERENCE INPUT, to verify that this bundle reproduces its own arithmetic (Verification).
Choices made with public LEADERBOARD reads (the organizers' scoring of whole submissions) are disclosed: the leg
doses (mult 0.85), the Stein mix fractions and witness doses, and the pick among the label-free base candidates.

## Per-map independence (the competition's DQ-class rule)

Every statistic is a reduction over one map's own pixels.  The only cross-map quantities are the
frozen thresholds, `reference_sigma`, the edge scale ratios and `best9_model.npz` -- all fitted on
TRAINING maps before any evaluation map is read.  Three measured legs, all in the gates:

* per-row purity (A142): a 777-row slice scored ALONE reproduces its values from the full pass;
* batch-invariance: the flag vector is identical at batch 10000 and at batch 7;
* `pad_to_batch` pads N up to a multiple of 64 before extraction.  Without it a PARTIAL final batch
  makes cuDNN select a different convolution algorithm, moving those rows' CNN embedding by 1.7e-4
  relative -- i.e. a map's score depended on how many maps were handed over with it.  Padding
  removes that term; the padded rows are dropped.

## Verification

See `COMPLIANCE_GATES.md` beside this file: written by the gate run that materialised THIS bundle and ran its
own entry point on raw maps (source tree unreachable).

`MANIFEST.json` carries the sha256 of every asset and module; re-verify after any copy.
