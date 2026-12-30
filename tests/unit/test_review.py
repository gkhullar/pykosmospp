"""003 US2: candidate list, decisions and review page."""

import re
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from src import cli
from src.extraction.joint_search import JointDetection, JointResult
from src.extraction.review import (apply_decisions, build_candidates, candidate_table, decisions_path, merge_decisions,
                                   read_decisions, traces_to_extract, write_decisions)
from src.models import Trace
from src.quality.review_page import review_frame

ROWS = 640


def track(x, drift=16.0):
    return x + drift * (np.arange(ROWS) / (ROWS - 1) - 0.5)


def loop_candidate(cid, x, z, status="CONFIRMED", sign=1, channel="continuum"):
    return SimpleNamespace(cand_id=cid, channel=channel, sign=sign, status=status, z=z, fwhm=6.0, flags=[],
                           x_track=lambda y, n: track(x)[np.asarray(y, int)])


def joint_detection(x, z):
    return JointDetection(x, z, 1.0, 0.0, 5.0, track(x), 0)


@pytest.fixture
def lists():
    """Main search: 100 (confirmed, extracted), 200 (weak), 300 negative. Joint search: 202 and 400."""
    found = [loop_candidate(1, 100.0, 40.0), loop_candidate(2, 200.0, 6.0, "CANDIDATE"), loop_candidate(3, 300.0, 9.0, sign=-1)]
    trace = Trace(0, track(100.0), np.arange(ROWS), 40.0)
    trace.candidate_id = 1
    columns = np.arange(500)
    joint = JointResult([joint_detection(202.0, 9.0), joint_detection(400.0, 7.0)], columns, np.zeros(500), np.zeros(500),
                        np.zeros(500), np.array([6.0]), "brightest trace")
    return build_candidates(SimpleNamespace(candidates=found, traces=[trace]), joint, ROWS), trace


def test_list_is_the_union_of_both_searches(lists):
    rows, _ = lists
    assert [(round(r["column"]), r["found_by"]) for r in rows] == [(100, "loop"), (202, "both"), (400, "joint")]
    assert all(r["status"] != "CONFIRMED" for r in rows if r["found_by"] == "joint")
    assert rows[1]["z_loop"] == 6.0 and rows[1]["z_joint"] == 9.0


def test_without_decisions_the_extracted_set_is_unchanged(lists):
    rows, trace = lists
    kept = traces_to_extract([trace], rows)
    assert kept == [trace] and trace.status != "REVIEWED"
    assert [r["extracted"] for r in rows] == [True, False, False]


def test_decisions_add_and_remove_objects(lists):
    rows, trace = lists
    left = apply_decisions(rows, [dict(column=101.0, decision="not_real", note="ghost"),
                                  dict(column=398.0, decision="real", note=""), dict(column=250.0, decision="real", note="")])
    assert [d["column"] for d in left] == [250.0]
    kept = traces_to_extract([trace], rows)
    assert len(kept) == 1 and kept[0].trace_method == "joint" and kept[0].status == "REVIEWED"
    assert np.allclose(kept[0].spatial_positions, track(400.0))


def test_unsure_changes_nothing(lists):
    rows, trace = lists
    apply_decisions(rows, [dict(column=r["column"], decision="unsure", note="") for r in rows])
    assert traces_to_extract([trace], rows) == [trace]


def test_real_on_an_extracted_object_does_not_duplicate_it(lists):
    rows, trace = lists
    apply_decisions(rows, [dict(column=100.0, decision="real", note="")])
    assert traces_to_extract([trace], rows) == [trace]


def test_decisions_file_round_trip(tmp_path):
    path = decisions_path(tmp_path, "science.0001")
    assert read_decisions(path) == []
    write_decisions(path, [dict(column=400.5, decision="real", note='faint, "blue"'), dict(column=100.0, decision="unsure", note="")])
    back = read_decisions(path)
    assert [d["column"] for d in back] == [100.0, 400.5] and back[1]["note"] == 'faint, "blue"'
    merged = merge_decisions(back, [dict(column=402.0, decision="not_real", note="")])
    assert [(d["column"], d["decision"]) for d in merged] == [(100.0, "unsure"), (402.0, "not_real")]
    path.write_text("column,decision\n100,Not real\n200,\n")
    assert read_decisions(path) == [dict(column=100.0, decision="not_real", note="")]


@pytest.mark.parametrize("text", ["column,decision\n100,maybe\n", "x,y\n1,2\n"])
def test_malformed_decisions_are_an_error(tmp_path, text):
    path = tmp_path / "d.csv"
    path.write_text(text)
    with pytest.raises(ValueError):
        read_decisions(path)


@pytest.fixture
def reduced(tmp_path, lists):
    rows, _ = lists
    rng = np.random.default_rng(0)
    (tmp_path / "review").mkdir()
    (tmp_path / "reduced_2d").mkdir()
    x = np.arange(500)[None]
    data = rng.normal(size=(ROWS, 500)) + 3 * np.exp(-0.5 * ((x - track(400.0)[:, None]) / 2.5) ** 2)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data.astype("f4"), name="SKYSUB"),
                  fits.ImageHDU(np.zeros(data.shape, "u1"), name="MASK")]).writeto(tmp_path / "reduced_2d" / "science.0001_skysub.fits")
    candidate_table(rows).write(tmp_path / "review" / "science.0001_candidates.ecsv")
    return tmp_path


def test_review_page_is_one_static_file(reduced):
    write_decisions(decisions_path(reduced, "science.0001"), [dict(column=400.0, decision="real", note="<b>&")])
    page = review_frame(reduced, "science.0001", {}).read_text()
    assert page.count('class="card"') == 3 and page.count('value="real" checked') == 1
    assert page.count('value=""') == 2 and 'value="--"' not in page         # undecided: empty notes
    assert not re.search(r"https?://", page)                                # works without a network
    assert "&lt;b&gt;&amp;" in page and "<b>&" not in page.split("<main>")[1]


def test_missing_image_does_not_stop_the_page(reduced):
    config = {"identify": {"image_source": "file", "image_path": "/nowhere.fits"}}
    assert "could not be used" in review_frame(reduced, "science.0001", config).read_text()


def test_page_of_an_empty_list(reduced):
    candidate_table([]).write(reduced / "review" / "science.0001_candidates.ecsv", overwrite=True)
    assert "No candidates." in review_frame(reduced, "science.0001", {}).read_text()


def test_cli_records_decisions_and_writes_the_page(reduced, tmp_path):
    saved = tmp_path / "downloaded.csv"
    write_decisions(saved, [dict(column=202.0, decision="unsure", note="look again")])
    assert cli.main(["review", str(reduced), "--frame", "science.0001", "--decisions", str(saved), "--real", "400",
                     "--not-real", "100"]) == cli.EXIT_SUCCESS
    got = read_decisions(decisions_path(reduced, "science.0001"))
    assert [(d["column"], d["decision"]) for d in got] == [(100.0, "not_real"), (202.0, "unsure"), (400.0, "real")]
    assert (reduced / "review" / "science.0001_review.html").exists()


def test_cli_review_reports_missing_files(tmp_path, reduced):
    assert cli.main(["review", str(tmp_path / "no"), "--frame", "x"]) == cli.EXIT_INVALID_INPUT
    assert cli.main(["review", str(reduced), "--frame", "science.0001", "--decisions", "/no.csv"]) == cli.EXIT_INVALID_INPUT


def test_cli_identify_sends_nothing_without_a_choice(reduced, monkeypatch):
    from src.quality import slit_identify
    monkeypatch.setattr(slit_identify, "fetch_legacy_cutout", lambda *a, **k: pytest.fail("download was not asked for"))
    assert cli.main(["identify", str(reduced), "--frame", "science.0001"]) == cli.EXIT_INVALID_INPUT
