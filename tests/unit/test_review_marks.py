"""004 US1/US3: decisions file with 'same', matching of saved files to frames, review state, index page."""

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from src.extraction.review import (apply_decisions, candidate_table, check_same, collect_decision_files, decisions_path, read_decisions,
                                   review_state, traces_to_extract, write_decisions)
from src.models import Trace
from src.quality.review_page import review_frame, write_index

ROWS = 640
OBS = {"science.0001": "2025-01-02T03:04:05.6", "science.0002": "2025-01-02T04:04:05.6"}


def row(x, zl=np.nan, zj=np.nan, trace=None, **kw):
    return dict(dict(column=float(x), found_by="joint" if np.isnan(zl) else "both", status="CANDIDATE", z_loop=zl, z_joint=zj, fwhm=5.0,
                     n_negative=1, flags=[], track=np.full(ROWS, float(x)), trace=trace, extracted=False, decision="", note=""), **kw)


def made_trace(x, i):
    return Trace(i, np.full(ROWS, float(x)), np.arange(ROWS), 40.0)


def mark(column, decision, same_as=None):
    return dict(column=float(column), decision=decision, note="", same_as=same_as)


def test_same_round_trip_and_old_files(tmp_path):
    path = tmp_path / "d.csv"
    write_decisions(path, [mark(130, "same", 100.0), mark(100, "real")], date_obs=OBS["science.0001"])
    got = read_decisions(path)
    assert [(d["column"], d["decision"], d.get("same_as")) for d in got] == [(100.0, "real", None), (130.0, "same", 100.0)]
    path.write_text("column,decision,note\n100,real,\n")                     # v0.3
    assert read_decisions(path)[0]["decision"] == "real"
    path.write_text("column,decision,note\n100,same,\n")
    with pytest.raises(ValueError, match="same_as"):
        read_decisions(path)


def test_same_extracts_the_other_object_only():
    rows = [row(100, 40, 40, made_trace(100, 0)), row(130, 20, 9, made_trace(130, 1)), row(200, zj=8)]
    apply_decisions(rows, [mark(100, "real"), mark(130, "same", 100.0)])
    check_same(rows)
    assert [t.spatial_positions[0] for t in traces_to_extract([r["trace"] for r in rows[:2]], rows)] == [100.0]


@pytest.mark.parametrize("marks", [[mark(130, "same", 300.0)], [mark(130, "same", 131.0)],
                                   [mark(130, "same", 100.0), mark(100, "not_real")],
                                   [mark(130, "same", 100.0), mark(100, "same", 200.0)]])
def test_same_needs_a_valid_target(marks):
    rows = [row(100, 40, 40), row(130, zj=9), row(200, zj=8)]
    apply_decisions(rows, marks)
    with pytest.raises(ValueError, match="same"):
        check_same(rows)


def test_review_state():
    rows = [row(100), row(130)]
    assert review_state(rows) == "none" and review_state([]) == "complete"
    rows[0]["decision"] = "unsure"
    assert review_state(rows) == "partial"
    rows[1]["decision"] = "real"
    assert review_state(rows) == "complete"


def saved(folder, name, frame, column=100, date=None):
    write_decisions(folder / name, [mark(column, "real")], date_obs=OBS[frame] if date is None else date)
    return folder / name


def test_only_files_of_these_frames_are_taken_from_a_folder(tmp_path):
    saved(tmp_path, "science.0001_20250102T030405_decisions.csv", "science.0001", 100)
    newer = saved(tmp_path, "science.0001_20250102T030405_decisions (1).csv", "science.0001", 111)
    import os
    os.utime(newer, (2e9, 2e9))
    saved(tmp_path, "science.0002_20240101T000000_decisions.csv", "science.0002", date="2024-01-01T00:00:00")     # another night
    write_decisions(tmp_path / "science.0002_decisions.csv", [mark(5, "real")])                                    # v0.3: no time
    (tmp_path / "holiday.csv").write_text("a,b\n")
    got, ignored = collect_decision_files([tmp_path], OBS)
    assert {k: v[0]["column"] for k, v in got.items()} == {"science.0001": 111.0}
    assert len(ignored) == 3 and not any("holiday" in i for i in ignored)


def test_a_named_file_must_fit(tmp_path):
    old = tmp_path / "science.0002_decisions.csv"
    write_decisions(old, [mark(5, "real")])
    assert list(collect_decision_files([old], OBS)[0]) == ["science.0002"]
    wrong = saved(tmp_path, "science.0001_x_decisions.csv", "science.0001", date="2024-01-01T00:00:00")
    with pytest.raises(ValueError, match="another exposure"):
        collect_decision_files([wrong], OBS)
    with pytest.raises(FileNotFoundError):
        collect_decision_files([tmp_path / "no.csv"], OBS)


@pytest.fixture
def reduced(tmp_path):
    out = tmp_path / "out"
    (out / "review").mkdir(parents=True)
    (out / "reduced_2d").mkdir()
    rng = np.random.default_rng(0)
    for frame, when in OBS.items():
        head = fits.Header(dict(DATEOBS=when))
        fits.HDUList([fits.PrimaryHDU(header=head), fits.ImageHDU(rng.normal(size=(ROWS, 400)).astype("f4"), name="SKYSUB"),
                      fits.ImageHDU(np.zeros((ROWS, 400), "u1"), name="MASK")]).writeto(out / "reduced_2d" / f"{frame}_skysub.fits")
        rows = [row(300, 40, 50, extracted=True), row(100, zj=6), row(200, 12, 9), row(350, 30)]
        candidate_table(rows).write(out / "review" / f"{frame}_candidates.ecsv")
        review_frame(out, frame, {})
    return out


def test_page_order_command_and_file_name(reduced):
    page = (reduced / "review" / "science.0001_review.html").read_text()
    order = [int(float(p.split('"')[0])) for p in page.split('data-column="')[1:]]
    assert order[:2] == [200, 100] and order[-1] == 300                   # not extracted first, by joint z
    assert page.count("not extracted, please check") == 3
    assert "science.0001_20250102T030405_decisions.csv" in page and OBS["science.0001"] in page
    assert "kosmos-reduce apply" in page and str(reduced) in page
    assert page.count('value="same"') == 4


def test_blind_page_hides_the_evidence(reduced):
    page = review_frame(reduced, "science.0001", {}, blind=True).read_text()
    assert "z joint" not in page and "please check" not in page and 'class="flag"' not in page
    order = [int(float(p.split('"')[0])) for p in page.split('data-column="')[1:]]
    assert order == sorted(order)                                         # the order would give z away


def test_index_lists_all_frames(reduced):
    write_decisions(decisions_path(reduced, "science.0002"), [mark(100, "real")])
    page = write_index(reduced).read_text()
    assert "science.0001_review.html" in page and "science.0002_review.html" in page
    assert "4 of 4 undecided" in page and "3 of 4 undecided" in page and "kosmos-reduce apply" in page
    assert "http" not in page


def test_table_keeps_same_as():
    t = candidate_table([row(100, zj=5, decision="same", same_as=200.0), row(200, zj=9)])
    assert t["same_as"][0] == 200.0 and np.isnan(t["same_as"][1]) and isinstance(t, Table)
