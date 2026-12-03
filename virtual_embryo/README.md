# vetk: a small toolkit for the Virtual Embryo Challenge

Tools for the [Virtual Embryo Challenge 2026](https://virtualembryo.ai) (NeurIPS 2026) that fill the gaps
between the released data, the organisers' scorer [veckit](https://github.com/aristoteleo/veckit) and the
leaderboard. Built by team **JLShen** during the challenge. MIT licence.

| module | what it does |
|---|---|
| `vetk.validate` | Checks a prediction file against its board's contract before you spend an upload. It catches the failures the server accepts and then scores wrong: counts instead of log1p, genes out of order. |
| `vetk.score` | Computes the **headline** number the leaderboard shows, locally, following the server's protocol: 10% subsample, split-half ceiling, copy_last / wt_identity floor, the T2 neighbourhood term and the weights. veckit gives the raw metrics but not the headline. |
| `vetk.headline` | The weighting and skill map on their own, including the exact form of the T2 structure gate. It reproduces 63 of 63 server headlines from the server's own per-metric skills to within 0.005 (`tests/`). |
| `vetk.floor` | Writes a floor-style entry for any board: the reference stage, restricted to the panel and the cell limits. It reads within a point or two of 50, so it is the fastest end-to-end check of a pipeline and a valid first submission. |
| `vetk.depth` | Measures counts per cell of MERFISH stages and binomially thins a stage to a chosen depth (see [Depth](#depth-differs-by-stage)). |
| `vetk.boards` | Reads board contracts (gene panel in column order, cell limits, required coordinates, published anchors) from the site's public panel index, verifying each panel's checksum. |

## Tutorial: from the data to a first submission

[`notebooks/tutorial_en.ipynb`](notebooks/tutorial_en.ipynb) (English) ·
[`notebooks/tutorial_zh.ipynb`](notebooks/tutorial_zh.ipynb) (中文)

Executed notebooks, a few minutes on a laptop with the Task 2 embryo files:
- read the board contracts and the embryo stages (depth, size, cell-type composition);
- write and validate a floor submission;
- build a local proxy (hold out E7.25, predict it from E6.75 and E8.0) and score four simple recipes with the
  leaderboard's headline. On this proxy, two of the three plausible ideas lose to the floor, which shows why the
  proxy step is worth doing;
- measure what getting the embryo's size right is worth;
- write validated floor files for the T1, T2 heart and T3 test boards.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # numpy scipy pandas anndata scikit-learn veckit pytest jupyter
python -m pytest -q tests                # 66 tests, no data needed
```

On first use `vetk.boards` downloads the panel index and gene lists from virtualembryo.ai into `~/.cache/vetk`
(override with `VETK_CACHE`). If your compute nodes are offline, run any `vetk` command once on a machine with
internet and copy that directory over.

## Use

```bash
# 1. a floor entry for the T2 heart test board (reference = last released heart stage)
python -m vetk.floor --board T2:heart:test_extrap --ref data/T2/E9.5.h5ad --out floor.h5ad

# 2. check any prediction before uploading it
python -m vetk.validate --board T2:heart:test_extrap floor.h5ad my_prediction.h5ad

# 3. local headline on a validation board, with the anchors the site publishes for it
python -m vetk.score --board T2:heart:val_extrap --pred my_prediction.h5ad \
    --target E10.5.h5ad --ref data/T2/E9.5.h5ad --anchors published --draws 3
#    a 25k-cell E9.5 copy that read 48.91 on the server reads 48.6 here (sd 1.1 over 3 draws)

# 4. the same on a pseudo-target you hold out from the training stages (no published anchors)
python -m vetk.score --board T2:embryo:val_interp --pred pred_for_E7.25.h5ad \
    --target data/T2/E7.25.h5ad --ref data/T2/E6.75.h5ad --anchors local
```

Board keys are those of the panel index: `T1:val`, `T1:test`, `T2:heart:val_interp`, `T2:heart:val_extrap`,
`T2:heart:test_extrap`, `T2:embryo:val_interp`, `T2:embryo:test_interp`, `T3:gata4`, `T3:bcatenin`.

In Python:

```python
from vetk import boards, headline, score
rows = score.run("T3:gata4", "pred.h5ad", "E8.75_gata4_ko_1.h5ad", "E8.75.h5ad", draws=3, anchors="published")
headline.headline("T2", {"de_score": .6, "de_direction": .7, ...})   # skills in [0, 1]
```

## How the headline is computed

Each metric's raw value becomes a skill through veckit's hyperbolic map,
`skill = d_floor / (d_floor + d(value))`, where `d_floor = |ceiling − floor|` and `d(value)` is how far the value
falls short of the ceiling. The floor reads 0.5, the ceiling 1 (clipped), and worse values tend to 0 without
ever going negative. An undefined metric (NaN) scores 0. `scale_log_ratio` and `severity_slope` are signed logs
and are scored on their absolute value. The submission page shows skills × 100.

| task | groups (weight: metrics with their in-group weights) |
|---|---|
| T1 | .25 de_score · .25 de_direction · .30 mmd_u · .20 variogram |
| T2 | .25 expression (de_score .5, de_direction .5) · .25 distribution (mmd_u .6, variogram .4) · .25 shape (d2_shape, occupancy_dice, scale_log_ratio, ⅓ each) · .25 local (neighborhood_mmd) |
| T3 | .30 de_score · .25 de_direction · .25 severity_slope · .20 distribution (mmd_u .6, variogram .4) |

**The T2 structure gate.** The site says only that shape credit is "multiplied by neighbourhood-structure skill".
The form that reproduces every server reading is

```
shape_credit = shape_group × min(1, neighborhood_skill / 0.5)
```

So a prediction whose neighbourhoods are at or above the floor keeps all its shape credit, and one below the
floor loses it in proportion. Since local structure counts twice (its own 25% and the gate), a coordinate frame
with the right outline but scrambled neighbourhoods is penalised twice.

## What we learned that is worth knowing before you build a model

### Depth differs by stage

Median counts per cell of every released MERFISH stage (`python -m vetk.depth`), and of the validation answers
released in phase 3:

| stage | setting | cells | median counts/cell | p10 to p90 | median genes detected |
|---|---|---:|---:|---|---:|
| E6.75 | embryo | 7,093 | 30 | 9 to 74 | 14 |
| E7.25 | embryo | 13,295 | 35 | 10 to 92 | 17 |
| E7.5 (validation) | embryo | 11,665 | 62 | 26 to 174 | 29 |
| E8.0 | embryo | 31,671 | 213 | 87 to 415 | 66 |
| E8.25 | heart | 58,716 | 233 | 93 to 454 | 71 |
| E8.5 (validation) | heart | 23,710 | 166 | 64 to 357 | 61 |
| E8.75 | heart, T3 wild type | 24,826 | 131 | 39 to 287 | 52 |
| E8.75 Gata4 KO rep 1 (validation) | T3 | 42,257 | 82 | 24 to 192 | 38 |
| E9.5 | heart | 53,742 | 75 | 39 to 172 | 35 |
| E9.5 Mab21l2 KO | T3 | 50,294 | 95 | 41 to 240 | 43 |
| E10.5 (validation) | heart | 167,864 | 56 | 33 to 111 | 30 |

Depth is not monotone in age: it rises seven-fold from E7.25 to E8.0 and then falls through the heart series.
A knock-out need not match its wild type either (Gata4 KO 82 against E8.75 WT 131).

The expression matrix is `log1p(1e4 · counts / total)`, so at low depth most genes are zero in most cells. A
prediction built from a deep stage for a shallow target therefore differs from it in sparsity even where the
biology matches. mmd_u and the variogram read that as a distribution shift, and DE tests read it as
down-regulation. On our proxies, copying E8.0 (213 counts/cell) as the prediction for E7.25 (35 counts/cell)
gave a variogram skill of 0.04. Thinning the copy to about 60 counts/cell first lifted the proxy headline from
33.5 to 47. In the other direction, depth alone fakes DE: thinning E8.75 from 131 to 90 counts/cell produced 32
"down-regulated" genes. The depth of a hidden target is unknown, so predict it from the trend of the released
stages (`vetk.depth`), not from leaderboard feedback.

### Local proxies can miss what differs in the hidden sample

Proxies built from released stages tracked the validation boards to within about a point and still missed our
first test entries by 7 to 23 points. In each case the hidden target differed in its *sample*, not only its stage:
- the dissected field and the cell-type composition (heart)
- the occupied volume in the canonical frame (embryo shape)
- the severity of the knock-out (T3)

Before spending a one-shot test upload, list how the hidden sample could differ from your proxy, and use your
second upload to hedge against it.

### Small things that cost points

- **A copy of the reference is not exactly the floor.** The server's floor is its own 10% subsample of the
  reference, on which the DE metrics read exactly zero. A copy holding other cells reads noise on them: a
  25k-cell copy of E9.5 scored 48.9 on the heart validation board, not 50.
- **Counts are accepted and scored wrong.** The server checks shape, finiteness and sign only. A counts or
  linear-normalised matrix passes and then scores as nonsense, which `vetk.validate` flags.
- **The prediction is not subsampled.** The server draws 2000 cells for MMD and 1500 for the energy distance
  and the variogram, so any cell count within the board's limits is scored on equal terms.

## Scope and provenance

- **What this repository contains:** code, the 63 server readings used by the tests (board, per-metric skills,
  headline) and nothing else. It holds no challenge data. Get the data from the
  [challenge site](https://virtualembryo.ai/challenge/data).
- **Where the weights and the protocol come from:** the challenge's Evaluation and Data pages.
- **Where the gate's exact form and the reproduction come from:** our own leaderboard readings.
- **What the local headline is, and isn't:** it is exact given the anchors and the raw metrics. It is still a
  proxy when your target is data you already have, because the server scores against a target you have never
  seen.
- **Our neighbourhood metric:** it follows the site's definition (mean expression of the 15 nearest spatial
  neighbours, then veckit's unbiased MMD). veckit does not ship it.
