"""007: candidates from the image, joint extraction of close pairs, clicked targets."""

import numpy as np
import pytest

from src.extraction.image_candidates import (ImageObject, add_image_candidates, add_targets, anchor, extract_groups, image_objects,
                                             joint_groups)
from src.extraction.review import apply_decisions, candidate_table, read_decisions, traces_to_extract, write_decisions
from src.quality.field_image import FieldImage
from src.quality.slit_identify import SlitSolution

ROWS, COLS, PIX, SCALE = 1200, 700, 0.262, 0.259
PAIR, SHIFT = 16.0, -7.0                       # columns between the two objects; error of the slit placement


def track(x, lean=8.0):
    return x + lean * np.linspace(-0.5, 0.5, ROWS)


def row(column, z, found_by="loop", **more):
    return dict(dict(column=column, found_by=found_by, status="CONFIRMED", z_loop=z, z_joint=np.nan, fwhm=10.0, n_negative=0, flags=[],
                     track=track(column), trace=None, extracted=False, decision="", note=""), **more)


@pytest.fixture
def scene():
    """Bright object at column 350, one 0.4 times as bright 16 columns lower; slit north-south, image offset by 7 columns."""
    rng = np.random.default_rng(3)
    yy, xx = np.indices((801, 801)) - 400.0
    def star(s, f):
        return f * np.exp(-0.5 * (xx ** 2 + (yy - s / PIX) ** 2) / 2.2 ** 2)
    image = star(0, 1.0) + star(-PAIR * SCALE, 0.4) + star(60 * SCALE, 0.02) + rng.normal(0, 0.004, yy.shape)
    field = FieldImage(np.array([image]), ["r"], 10.0, 20.0, 0.02, [22.5], "file")
    slit = SlitSolution(0.0, 0.0, SCALE, 1, 0.0, 350.0 - SHIFT, 0.8, 0.5, 10.0, 20.0, True, 60, 640)
    x = np.arange(COLS)[None]
    def light(c, f):
        return f * np.exp(-0.5 * ((x - track(c)[:, None]) / 4.5) ** 2) / (4.5 * np.sqrt(2 * np.pi))
    noise = 12.0
    data = light(350, 400.0) + light(350 - PAIR, 160.0) + rng.normal(0, noise, (ROWS, COLS))
    return field, slit, data, np.full(data.shape, noise ** 2), np.zeros(data.shape, bool)


def test_objects_of_the_image_are_separate_peaks(scene):
    found = image_objects(scene[0], scene[1], np.arange(60.0, 641))
    near = sorted(o.column for o in found if 320 < o.column < 380)
    assert len(near) == 2 and abs(near[1] - 357) < 1.5 and abs(near[0] - 341) < 2


def test_anchor_ignores_defects():
    objects = [ImageObject(357.0, 100.0), ImageObject(341.0, 40.0)]
    rows = [row(350.0, 30.0), row(330.0, 50.0)]
    assert abs(anchor(objects, rows, [(330, 0.1)], 15.0) + 7) <= 1
    assert anchor(objects, [], [], 15.0) == 0.0


def test_blended_neighbour_is_listed_and_both_are_extracted(scene):
    field, slit, data, var, mask = scene
    rows = [row(349.0, 40.0)]
    moved = add_image_candidates(rows, field, slit, data, var, mask, [])
    assert "in_image" in rows[0]["flags"]
    new = [r for r in rows if r["found_by"] == "image" and abs(r["column"] - 334) < 2.5]
    assert len(new) == 1 and "blended" in new[0]["flags"] and new[0]["z_image"] > 5 and not new[0]["extracted"]
    assert abs(moved.col_ref - 350) <= 1.5
    apply_decisions(rows, [dict(column=r["column"], decision="real", note="") for r in rows[:1] + new])
    traces_to_extract([], rows)
    parts = extract_groups(rows, data, var, mask, reach=24)
    assert len(parts) == 2
    assert np.nanmean(parts[id(rows[0])]["flux"]) == pytest.approx(400, rel=0.1)
    assert np.nanmean(parts[id(new[0])]["flux"]) == pytest.approx(160, rel=0.1)


def test_companion_of_a_weak_detection_is_still_listed(scene):
    field, slit, data, var, mask = scene
    rows = [row(349.0, 5.2)]                       # expected z of the companion is only 2
    add_image_candidates(rows, field, slit, data, var, mask, [])
    assert sum(r["found_by"] == "image" and abs(r["column"] - 334) < 2.5 for r in rows) == 1


def test_neighbour_position_pulled_by_the_blend(scene):
    """The search gives one position between the two objects; the companion must still end on its own light."""
    field, slit, data, var, mask = scene
    rows = [row(346.5, 6.0)]
    add_image_candidates(rows, field, slit, data, var, mask, [])
    new = [r for r in rows if r["found_by"] == "image" and abs(r["column"] - 334) < 2.5]
    assert len(new) == 1 and new[0]["z_image"] > 5


def test_two_unlisted_companions_of_one_object(scene):
    """The second new entry is fitted together with the first one."""
    field, slit, data, var, mask = scene
    yy, xx = np.indices(field.cube.shape[1:]) - 400.0
    field.cube[0] += 0.4 * np.exp(-0.5 * (xx ** 2 + (yy - 18 * SCALE / PIX) ** 2) / 2.2 ** 2)
    rows = [row(350.0, 40.0)]
    add_image_candidates(rows, field, slit, data, var, mask, [])
    assert sum(r["found_by"] == "image" and "blended" in r["flags"] for r in rows) == 2


def test_image_object_without_light_is_not_extracted(scene):
    field, slit, data, var, mask = scene
    rng = np.random.default_rng(8)
    empty = rng.normal(0, 12.0, data.shape) + 0
    rows = [row(349.0, 400.0)]
    add_image_candidates(rows, field, slit, empty, var, mask, [])
    assert all(r["z_image"] < 5 for r in rows if r["found_by"] == "image")
    assert traces_to_extract([], rows) == []


def test_known_objects_are_not_listed_twice(scene):
    field, slit, data, var, mask = scene
    rows = [row(350.0, 40.0), row(334.0, 9.0, "joint")]
    add_image_candidates(rows, field, slit, data, var, mask, [])
    assert sum(abs(r["column"] - 334) < 6 for r in rows) == 1 and "in_image" in rows[1]["flags"]


def test_groups_need_two_extracted_image_objects():
    a, b, far = row(350.0, 40.0, extracted=True, flags=["in_image"]), row(334.0, 5.0, "image"), row(500.0, 9.0, extracted=True)
    assert joint_groups([a, b, far], 24) == []                 # an unmarked candidate changes no spectrum
    b["extracted"] = True
    assert [[r["column"] for r in g] for g in joint_groups([a, b, far], 24)] == [[334.0, 350.0]]


def test_clicked_target_round_trip(tmp_path):
    path = tmp_path / "d.csv"
    write_decisions(path, [dict(column=420.0, decision="real", note="", target="primary", ra=10.1, dec=20.2), dict(column=100.0, decision="real", note="")])
    marks = read_decisions(path)
    assert marks[1]["target"] == "primary" and marks[1]["ra"] == 10.1 and "target" not in marks[0]
    rows = [row(350.0, 40.0)]
    left = add_targets(rows, apply_decisions(rows, marks), ROWS, COLS)
    assert [d["column"] for d in left] == [100.0]
    assert rows[1]["found_by"] == "click" and rows[1]["target"] == "primary"
    assert len(traces_to_extract([], rows)) == 1
    assert list(candidate_table(rows)["target"]) == ["", "primary"]


def test_spectra_of_an_earlier_reduction_are_removed(tmp_path):
    from src.pipeline import PipelineRunner
    runner = PipelineRunner(tmp_path, tmp_path / "out")
    folder = tmp_path / "out" / "spectra_1d"
    for name in ("science.0001_x1017", "science.0001_x1020", "science.0002_x1020"):
        (folder / f"{name}.fits").write_text("")
    runner._remove_outdated("science.0001", {folder / "science.0001_x1017.fits"})
    assert sorted(f.stem for f in folder.iterdir()) == ["science.0001_x1017", "science.0002_x1020"]
