# FAIR Universe Weak Lensing Uncertainty Challenge, Phase 2: code archive (Codabench user `junlong`)

Final model: the nine-column profiled base read by the label-free top3 combiner, plus the msma, act and Stein legs.
Public score 0.76605 (submission 970479); the model ZIP is on the final-evaluation Codabench page (competition 18339).

## Layout

| path | what |
|---|---|
| `inference_package/` | The submitted model's code, byte-identical to the Codabench ZIP (submission 985927) minus the weights (`*.pt`, `*.npz`, `*.npy`; they ship in the ZIP). `model.py` is the organizer entry point (`Model().predict(test_data)`), `run_package.py` the same pipeline as a CLI, `MANIFEST.json` the sha256 of every file including the weights. |
| `training/` | The scripts that produce the shipped assets (`PROVENANCE.md` §A-B: CNN, base features and store, msma, act and Stein legs, top3 combiner, packaging), plus every local module they import. `setup_env.sh` is the environment they ran in. |
| `paper/` | The method write-up sent with the final-evaluation form (`writeup.pdf`) and its LaTeX body (`writeup_body.tex`). |
| `PROVENANCE.md` | Asset → producing run → script, the runs in dependency order, and the constants chosen by leaderboard reads (disclosed). |

## Run the model

    from model import Model                       # inside inference_package/ with its assets/ restored from the ZIP
    scores = Model().predict(test_data)           # test_data: (N, 132019) float16, survey pixels under the mask

or `python run_package.py --maps MAPS.npy --out OUT_DIR [--tier full|msma1|nomsma_stein|nomsma|base]`.
Dependencies: python >= 3.10, numpy, torch; a CUDA GPU is used when present. Every leg runs in torch deterministic mode.

## Verified environments

| environment | maps | result |
|---|---|---|
| development: python 3.11.5, torch 2.9.1, one L40S | 10,000 public | bundle vs the uploaded arm: max rel diff 4.4e-18, 0 top-K swaps (run e714_compliant_pkgfull2_eq9_top3_s1) |
| fresh venv: python 3.10.13, torch 2.5.1, numpy 2.2.2 | 10,000 public | 0 top-K swaps at K 2900-3800 (run e633, earlier build of the same code path) |
| organizer image `ayaga3540/fair_universe:v1.0` (python 3.12.3, torch 2.13.0, numpy 2.5.3), organizer `run_ingestion.py --codabench`, one L40S, 4 CPUs, 32 GiB | 10,000 public | completes in 2 h 09 min; vs the scores uploaded as 970479: 0 top-K swaps at K 2900/3048/3312, 1 at 3800, Spearman 0.9999996, max diff 1.2e-5 of the score range (fp32 rounding across torch versions) |

## Rebuilding from training data

`PROVENANCE.md` §B lists the runs in dependency order with their commands; run them from `training/`. Outputs go to
`scripts/results/<run>/` or `runs/<run>/`. Inputs are read from environment variables with relative defaults:
`LENSING_DATA_DIR` (default `data`) is your copy of the organizer data (`WIDE12H_bin2_2arcmin_kappa_newrealization.npy`,
`label_newrealization.npy`, the mask, and the Phase-1 maps under `phase1/`, for the Stein net only);
`LENSING_RESULTS_DIR` / `LENSING_SCRIPTS_DIR` (`e447_kdpkg.sh`), `JP_ARMDIR` (synthetic-family arm cache, default `e572_arms`)
and `LENSING_MIRROR_ZIP` (`e409_msmadeploy.py`) locate earlier outputs. The development environment was python
3.11.5 with torch 2.9.1, numpy, scipy and scikit-learn.

Not included: exploratory scripts whose results did not enter the final package (screens, dropped legs, negative results; summarised
in the write-up). PROVENANCE.md also documents superseded builds (pre-10-07 hull, flip-stability term) whose scripts are not included.
They are available on request.

## License

Apache License 2.0 — see `LICENSE` and `NOTICE`.
