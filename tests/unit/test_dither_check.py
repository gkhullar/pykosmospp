"""scripts/dither_check.py: sources move with the telescope, defects stay (004/T018)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from dither_check import classify, shift


def _frame(name, x, z):
    return dict(frame=name, x=np.array(x, float), z=np.array(z, float), flags=[""] * len(x), extracted=np.array([False] * len(x)))


def test_sources_move_and_defects_stay():
    a = _frame("a", [600, 700, 960, 1200, 1500], [8, 12, 100, 30, 6])           # 600 and 700 are defects, 1500 is noise
    b = _frame("b", [601, 699, 916, 1157, 1380], [9, 11, 90, 28, 6])
    assert abs(shift(a, b) + 44) <= 1
    rows, chance = classify([[a], [b]])
    verdict = {(r["frame"], round(r["column"])): r["verdict"] for r in rows}
    assert [verdict["a", c] for c in (600, 700, 960, 1200, 1500)] == ["detector", "detector", "sky", "sky", "unclear"]
    assert [verdict["b", c] for c in (601, 699, 916, 1157)] == ["detector", "detector", "sky", "sky"]
    assert 0 <= chance < 0.3
