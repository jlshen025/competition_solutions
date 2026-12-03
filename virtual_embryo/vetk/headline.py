"""The leaderboard headline: per-metric skills -> one number in [0, 100].

Weights are the ones the challenge site states. The T2 "structure gate" (shape credit is multiplied by the
neighbourhood skill) is stated on the site only in words; its exact form, ``shape * min(1, nbr / 0.5)``, was
recovered from server readings, and ``tests/test_headline.py`` checks it against 63 of them (all within 0.005).

Skill of one metric (veckit ``common.core_metrics.skill``): ``d_floor / (d_floor + d(value))`` with
``d_floor = |ceiling - floor|`` and ``d(value)`` the distance of the value from the ceiling on the losing side;
0.5 at the floor, 1 at the ceiling (clipped), tending to 0 as the value gets worse. The site and the server's
submission page show skills x 100.
"""
from __future__ import annotations

import math

# (group weight, {metric: weight within group}); X: challenge site, Evaluation pages.
WEIGHTS = {
    "T1": [(.25, {"de_score": 1}), (.25, {"de_direction": 1}), (.30, {"mmd_u": 1}), (.20, {"variogram": 1})],
    "T2": [(.25, {"de_score": .5, "de_direction": .5}),
           (.25, {"mmd_u": .6, "variogram": .4}),
           (.25, {"d2_shape": 1 / 3, "occupancy_dice": 1 / 3, "scale_log_ratio": 1 / 3}),
           (.25, {"neighborhood_mmd": 1})],
    "T3": [(.30, {"de_score": 1}), (.25, {"de_direction": 1}), (.25, {"severity_slope": 1}),
           (.20, {"mmd_u": .6, "variogram": .4})],
}
T2_SHAPE, T2_LOCAL = 2, 3
LOWER_IS_BETTER = {"mmd_u", "variogram", "d2_shape", "neighborhood_mmd", "scale_log_ratio", "severity_slope"}
SIGNED_LOG = {"scale_log_ratio", "severity_slope"}  # scored on |value|: 0 is perfect, either sign is error


def task_of(board: str) -> str:
    return board.split(":")[0]


def metric_names(task: str) -> list[str]:
    return [m for _, g in WEIGHTS[task] for m in g]


def skill(value, floor, ceiling, lower_is_better=False) -> float:
    """veckit's hyperbolic skill; NaN or a missing value scores 0, as on the server."""
    if value is None or not all(math.isfinite(x) for x in (value, floor, ceiling)):
        return 0.0
    d_floor = abs(ceiling - floor)
    if d_floor < 1e-12:
        return 0.0
    d = (value - ceiling) if lower_is_better else (ceiling - value)
    denom = d_floor + d
    if denom <= 1e-9:
        return 1.0
    return min(d_floor / denom, 1.0)


def skills(task: str, values: dict, floor: dict, ceiling: dict) -> dict:
    """Per-metric skills in [0, 1] from raw metric values and the board's floor/ceiling anchors."""
    out = {}
    for m in metric_names(task):
        v, f, c = values.get(m), floor.get(m), ceiling.get(m)
        if f is None or c is None:
            continue
        if m in SIGNED_LOG:
            v = None if v is None else abs(v)
            f, c = abs(f), abs(c)
        out[m] = skill(v, f, c, lower_is_better=m in LOWER_IS_BETTER)
    return out


def groups(task: str, s: dict) -> list[float]:
    """Group credits in [0, 1], after the T2 structure gate."""
    g = [sum(w * s.get(m, 0.0) for m, w in grp.items()) for _, grp in WEIGHTS[task]]
    if task == "T2":
        g[T2_SHAPE] *= min(1.0, g[T2_LOCAL] / 0.5)
    return g


def headline(task: str, s: dict) -> float:
    """Headline in [0, 100] from per-metric skills in [0, 1] (divide the server's x100 skills by 100)."""
    return 100 * sum(wg * x for (wg, _), x in zip(WEIGHTS[task], groups(task, s)))
