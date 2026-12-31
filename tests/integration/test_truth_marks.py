"""004 SC-002: the observer's marks for two real frames give exactly the objects marked real."""

import csv
from pathlib import Path

import pytest

from src.extraction.review import decisions_path, read_decisions, write_decisions
from src.pipeline import PipelineRunner

ROOT = Path(__file__).resolve().parents[2]
TRUTH = ROOT / "tests" / "fixtures" / "truth"


def marks(frame):
    """Marks with the later rulings applied."""
    rows = {d["column"]: d for d in read_decisions(TRUTH / f"{frame}_decisions.csv")}
    for r in csv.DictReader(open(TRUTH / "resolved.csv")):
        if r["frame"] == frame:
            rows[float(r["column"])].update(decision=r["decision"], same_as=float(r["same_as"]) if r["same_as"] else None)
    return list(rows.values())


@pytest.mark.parametrize("frame", ["science.0025", "science.0028"])
def test_marks_give_the_real_objects(tmp_path, frame):
    truth = marks(frame)
    write_decisions(decisions_path(tmp_path, frame), truth)
    result, = PipelineRunner(ROOT / "data_tests", tmp_path, science=[frame]).run()
    found = sorted(s.meta["TRCX"] for s in result.spectra)
    real = sorted(d["column"] for d in truth if d["decision"] == "real")
    assert len(real) == 5 and len(found) == 5
    assert all(abs(a - b) <= 6 for a, b in zip(found, real))
    listed = [r["column"] for r in result.candidates]
    assert all(min(abs(c - x) for c in listed) <= 6 for x in real)


def test_held_out_marks_give_the_reported_numbers(monkeypatch):
    """004 report section 5: every number there comes from this file."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from score_marks import score
    s = score(TRUTH / "held_out" / "2025-03-03.csv")
    assert {k: (v["total"], v["extracted"]) for k, v in s.items()} == dict(real=(38, 12), not_real=(79, 2), same=(17, 2), unsure=(9, 0))
    assert (s["real"]["defective_column"], s["not_real"]["defective_column"]) == (6, 18)
