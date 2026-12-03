"""The headline formula reproduces the server's headline from the server's own per-metric skills."""
import json
from pathlib import Path

import pytest

from vetk import headline as hl

ROWS = [json.loads(l) for l in open(Path(__file__).parent / "fixtures" / "server_readings.jsonl")]


@pytest.mark.parametrize("row", ROWS, ids=[f"{r['board']}#{i}" for i, r in enumerate(ROWS)])
def test_server_headline(row):
    s = {k: v / 100 for k, v in row["skills"].items()}
    assert hl.headline(hl.task_of(row["board"]), s) == pytest.approx(row["headline"], abs=5e-3)


def test_floor_and_ceiling():
    for task in hl.WEIGHTS:
        names = hl.metric_names(task)
        assert hl.headline(task, dict.fromkeys(names, 0.5)) == pytest.approx(50)
        assert hl.headline(task, dict.fromkeys(names, 1.0)) == pytest.approx(100)


def test_skill_map():
    assert hl.skill(0.0, 0.0, 0.8) == pytest.approx(0.5)                      # floor
    assert hl.skill(0.9, 0.0, 0.8) == 1.0                                     # past the ceiling: clipped
    assert hl.skill(0.04, 0.08, 0.0, lower_is_better=True) == pytest.approx(2 / 3)
    assert hl.skill(float("nan"), 0.0, 0.8) == 0.0                            # undefined scores 0
    s = hl.skills("T2", {"scale_log_ratio": 0.3}, {"scale_log_ratio": -0.3}, {"scale_log_ratio": 0.0})
    assert s["scale_log_ratio"] == pytest.approx(0.5)                        # signed: |0.3| is as bad as |-0.3|


def test_structure_gate():
    s = dict.fromkeys(hl.metric_names("T2"), 1.0)
    s["neighborhood_mmd"] = 0.25                                              # half the floor's local skill
    assert hl.groups("T2", s)[hl.T2_SHAPE] == pytest.approx(0.5)              # halves the shape credit
