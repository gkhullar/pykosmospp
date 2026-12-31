"""004 US2, US3: defective columns from the flat, and candidates that share light. Flags never change the list."""

import numpy as np
import pytest

from src.conventions import SlitGeometry
from src.extraction.evidence import add_evidence, flat_defects

ROWS, COLS = 4096, 600
CFG = dict(enabled=True, defect_depth=0.03, defect_distance=8.0, defect_share=0.5, overlap_share=0.3)


def drift(x, amount=17.0):
    return x + amount * (np.arange(ROWS) / (ROWS - 1) - 0.5)


def row(track, z=10.0, fwhm=5.0, **kw):
    track = np.asarray(track, float)
    return dict(dict(column=float(track[ROWS // 2]), z_loop=np.nan, z_joint=z, fwhm=fwhm, flags=[], track=track, trace=None), **kw)


@pytest.fixture(scope="module")
def flat():
    rng = np.random.default_rng(5)
    response = 1 + rng.normal(0, 0.01, (ROWS, COLS))
    response *= 1 + 0.02 * np.sin(np.arange(COLS) / 40)             # broad structure is not a defect
    for col, depth in ((150, 0.10), (300, 0.05), (450, 0.015)):
        response[:, col] *= 1 - depth
    response[1000:1200, 500] *= 0.7                                  # a short blemish
    return response.astype("f4"), np.zeros((ROWS, COLS), bool), SlitGeometry(20, 580, ROWS, COLS)


def test_dips_of_the_flat_are_found_with_their_depth(flat):
    got = flat_defects(*flat, depth=0.03)
    assert [c for c, _ in got] == [150, 300]
    assert [d for _, d in got] == pytest.approx([0.10, 0.05], abs=0.005)


def test_saturated_flat_is_not_checked(flat):
    response, _, geometry = flat
    saturated = np.zeros(response.shape, bool)
    saturated[400:] = True
    assert flat_defects(response, saturated, geometry, depth=0.03) is None
    saturated[:] = False
    saturated[1500:2500] = True                                      # red end saturated: the rest is enough
    assert [c for c, _ in flat_defects(response, saturated, geometry, depth=0.03)] == [150, 300]


def test_defect_flag_follows_the_track():
    rows = [row(drift(150)), row(drift(170)), row(drift(150, 80.0))]
    before = [(r["column"], r["z_joint"]) for r in rows]
    add_evidence(rows, [(150, 0.1)], CFG)
    assert ["defective_column" in r["flags"] for r in rows] == [True, False, False]
    assert rows[0]["defect_col"] == 150 and rows[0]["defect_depth"] == pytest.approx(0.1)
    assert [(r["column"], r["z_joint"]) for r in rows] == before          # nothing removed, moved or changed


def test_missing_check_is_said_so():
    rows = [row(drift(150))]
    add_evidence(rows, None, CFG)
    assert "defect" in rows[0]["not_checked"] and "defective_column" not in rows[0]["flags"]


@pytest.mark.parametrize("separation, shared", [(1.0, True), (1.5, False), (2.0, False), (3.0, False)])
def test_close_pairs_stay_listed(separation, shared):
    rows = [row(drift(200), 40.0), row(drift(200 + 5 * separation - 0.1), 12.0)]
    add_evidence(rows, [], CFG)
    assert len(rows) == 2 and "shares_light" not in rows[0]["flags"]
    assert ("shares_light" in rows[1]["flags"]) == shared


def test_a_crossing_track_is_flagged_although_it_is_far_at_mid_frame():
    t = np.arange(ROWS) / (ROWS - 1)
    bright, crossing = drift(300), drift(300) + 13 * np.sin(np.pi * t) ** 3
    rows = [row(crossing, 6.0), row(bright, 27.0)]
    add_evidence(rows, [], CFG)
    assert abs(rows[0]["column"] - rows[1]["column"]) > 10
    assert "shares_light" in rows[0]["flags"] and rows[0]["overlap_with"] == rows[1]["column"]
    assert "shares_light" not in rows[1]["flags"]
