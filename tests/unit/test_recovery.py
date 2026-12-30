"""
Tests for src/validation/recovery.py (002 task T018, User Story 1).

Matching rule (spec.md Success Criteria preamble): a source is recovered by a
CONFIRMED +1 candidate within max(2 px, 0.5 FWHM) of the injected trace at the
candidate's reference row, and for line blobs within max(3 rows, fwhm_spec) of
the line centre.
"""

import time

import numpy as np
import pandas as pd
import pytest

from src.extraction.findobj_types import DetectionCandidate, FindObjConfig, FindObjectsResult
from src.models import Trace
from src.validation.injection import FrameSpec, SourceSpec, make_blank_frame, make_injected_frame
from src.validation.recovery import (
    FAST_GRID,
    FULL_GRID,
    RecoveryTable,
    false_positives,
    make_detector,
    match,
    null_detector,
    oracle_detector,
    run_grid,
    wilson_interval,
)

TINY = dict(shape=(256, 300), col_min=20, col_max=279, row_offset=3200)   # 5577 A at row 186


def tiny_spec(**kw):
    d = dict(TINY)
    d.update(kw)
    return FrameSpec(**d)


def result_with(frame, cands, traces=()):
    return FindObjectsResult(
        candidates=list(cands), traces=list(traces), sky=None, residual=frame.data,
        variance=frame.variance, passes=[], z_profiles={}, dither_offset=None, dither_source=None,
        status="DETECTED" if cands else "NO_DETECTION", best_z=0.0, best_x=float("nan"),
        config=FindObjConfig().to_dict(), mode=frame.mode)


def cand(cid, x, y, sign=1, status="CONFIRMED", drift=0.0, pair_id=None, channel="continuum"):
    return DetectionCandidate(cand_id=cid, sign=sign, channel=channel, x_ref=x, y_ref=y, fwhm=4.0,
                              z=7.0, drift=drift, status=status, pair_id=pair_id)


@pytest.fixture(scope="module")
def cont_frame():
    # fwhm 3 -> tolerance 2 px; fwhm 8 -> tolerance 4 px; drift -> x depends on row
    srcs = [SourceSpec("continuum", 80.0, 3.0, 10.0, drift=6.0),
            SourceSpec("continuum", 200.0, 8.0, 10.0)]
    return make_injected_frame(tiny_spec(seed=1), srcs)


@pytest.fixture(scope="module")
def blob_frame():
    srcs = [SourceSpec("line_blob", 80.0, 4.0, 10.0, y_line=100.0, fwhm_spec=2.0),
            SourceSpec("line_blob", 200.0, 4.0, 10.0, y_line=150.0, fwhm_spec=5.0)]
    return make_injected_frame(tiny_spec(seed=2), srcs)


# ---------------------------------------------------------------------------
# Matching rule
# ---------------------------------------------------------------------------

def test_spatial_tolerance_edges(cont_frame):
    f = cont_frame
    y = 40.0
    x1 = float(np.interp(y, np.arange(256), f.sources[0]["x_trace"]))   # drifting source
    assert abs(x1 - 80.0) > 1.0
    res = result_with(f, [cand(0, x1 + 1.95, y), cand(1, 200.0 - 4.05, 128.0)])
    recs = match(res, f)
    assert recs[0].recovered and recs[0].matched_cand_id == 0
    assert abs(recs[0].dx - 1.95) < 1e-9
    assert not recs[1].recovered                         # 4.05 > max(2, 0.5*8)
    res = result_with(f, [cand(0, x1 - 2.05, y), cand(1, 200.0 + 3.95, 128.0)])
    recs = match(res, f)
    assert not recs[0].recovered and recs[1].recovered


def test_candidate_track_drift_used(cont_frame):
    f = cont_frame
    n = 256
    # candidate track evaluated at its own y_ref: x_track(y_ref) = x_ref regardless of drift
    y = 200.0
    xs = float(np.interp(y, np.arange(n), f.sources[0]["x_trace"]))
    recs = match(result_with(f, [cand(0, xs + 0.5, y, drift=50.0)]), f)
    assert recs[0].recovered and abs(recs[0].dx - 0.5) < 1e-9


def test_status_and_sign_required(cont_frame):
    f = cont_frame
    res = result_with(f, [cand(0, 200.0, 128.0, status="CANDIDATE"), cand(1, 200.0, 128.0, sign=-1)])
    assert not any(r.recovered for r in match(res, f))
    assert false_positives(res, f) == []


def test_closest_candidate_chosen(cont_frame):
    f = cont_frame
    res = result_with(f, [cand(3, 201.5, 128.0), cand(4, 199.6, 128.0), cand(5, 203.0, 128.0)])
    rec = match(res, f)[1]
    assert rec.matched_cand_id == 4 and abs(rec.dx + 0.4) < 1e-9
    assert rec.z == 7.0


def test_line_blob_row_tolerance(blob_frame):
    f = blob_frame
    # fwhm_spec 2 -> row tolerance 3; fwhm_spec 5 -> 5
    ok = result_with(f, [cand(0, 80.0, 102.9, channel="line"), cand(1, 200.0, 154.9, channel="line")])
    recs = match(ok, f)
    assert recs[0].recovered and recs[1].recovered
    assert abs(recs[0].dy - 2.9) < 1e-9 and abs(recs[1].dy - 4.9) < 1e-9
    bad = result_with(f, [cand(0, 80.0, 96.9, channel="line"), cand(1, 200.0, 155.1, channel="line")])
    recs = match(bad, f)
    assert not recs[0].recovered and not recs[1].recovered
    # a mislocated (wrong-row) detection of an injected blob is not a false positive
    assert false_positives(bad, f) == []


def test_trace_rms(cont_frame, blob_frame):
    f = cont_frame
    rows = np.arange(256)
    tr = Trace(trace_id=0, spatial_positions=f.sources[1]["x_trace"] + 0.5, spectral_pixels=rows,
               snr_estimate=7.0, candidate_id=9)
    other = Trace(trace_id=1, spatial_positions=f.sources[1]["x_trace"] + 3.0, spectral_pixels=rows,
                  snr_estimate=7.0, candidate_id=2)
    recs = match(result_with(f, [cand(9, 200.0, 128.0)], [other, tr]), f)
    assert abs(recs[1].trace_rms - 0.5) < 1e-9
    recs = match(result_with(f, [cand(9, 200.0, 128.0)]), f)
    assert np.isnan(recs[1].trace_rms)
    # line blob: rows within y_line +- 2 fwhm_spec only
    g = blob_frame
    xt = g.sources[1]["x_trace"].copy()
    xt[:130] += 50.0                     # far from the blob rows (150 +- 10): ignored
    tr2 = Trace(trace_id=0, spatial_positions=xt + 0.25, spectral_pixels=rows, snr_estimate=7.0,
                candidate_id=1)
    recs = match(result_with(g, [cand(1, 200.0, 150.0, channel="line")], [tr2]), g)
    assert abs(recs[1].trace_rms - 0.25) < 1e-9


def test_negative_counterpart_ab():
    f = make_injected_frame(tiny_spec(mode="ab", dither=60.0, seed=3),
                            [SourceSpec("continuum", 100.0, 4.0, 10.0)])
    pos = cand(0, 100.3, 128.0)
    recs = match(result_with(f, [pos, cand(1, 161.0, 128.0, sign=-1)]), f)
    assert recs[0].recovered and recs[0].neg_found and recs[0].dither == 60.0
    recs = match(result_with(f, [pos, cand(1, 175.0, 128.0, sign=-1)]), f)
    assert recs[0].recovered and recs[0].neg_found is False
    recs = match(result_with(f, [cand(0, 100.3, 128.0, pair_id=7)]), f)
    assert recs[0].neg_found
    s = make_injected_frame(tiny_spec(seed=3), [SourceSpec("continuum", 100.0, 4.0, 10.0)])
    assert match(result_with(s, [pos]), s)[0].neg_found is None


def test_false_positives_and_known_sources():
    f = make_blank_frame(tiny_spec(seed=4))
    res = result_with(f, [cand(0, 150.0, 128.0), cand(1, 60.0, 128.0), cand(2, 250.0, 128.0, status="CANDIDATE")])
    assert len(false_positives(res, f)) == 2
    f.known_sources = [(140.0, 160.0)]
    fps = false_positives(res, f)
    assert [c.cand_id for c in fps] == [1]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def test_wilson_interval():
    lo, hi = wilson_interval(5, 10)
    assert abs(lo - 0.3492) < 1e-3 and abs(hi - 0.6508) < 1e-3
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and 0.0 < hi < 0.15
    lo, hi = wilson_interval(10, 10)
    assert hi == 1.0 and 0.85 < lo < 1.0
    for k in range(0, 21):
        lo, hi = wilson_interval(k, 20)
        assert 0.0 <= lo <= k / 20 <= hi <= 1.0
    w_small = np.subtract(*wilson_interval(5, 10)[::-1])
    w_big = np.subtract(*wilson_interval(50, 100)[::-1])
    assert w_big < w_small


def test_table_statistics_from_records(cont_frame):
    f = cont_frame
    table = RecoveryTable()
    for i, dx in enumerate([0.2, -0.2, 0.6, 9.0]):
        res = result_with(f, [cand(0, float(np.interp(128.0, np.arange(256), f.sources[0]["x_trace"])) + dx, 128.0)])
        table.records.extend(match(res, f, frame_id=f"f{i}"))
    comp = {(r["cls"], r["fwhm"]): r for r in table.completeness(("cls", "fwhm"))}
    assert comp[("continuum", 3.0)]["n"] == 4 and comp[("continuum", 3.0)]["k"] == 3
    assert comp[("continuum", 8.0)]["k"] == 0
    ps = {r["fwhm"]: r for r in table.position_stats(("fwhm",))}
    assert abs(ps[3.0]["dx_bias"] - 0.2) < 1e-9
    assert abs(ps[3.0]["dx_scatter"] - np.std([0.2, -0.2, 0.6], ddof=1)) < 1e-9
    table.frames += [dict(frame_id="b0", mode="single", blank=True, n_fp=1),
                     dict(frame_id="b1", mode="single", blank=True, n_fp=0),
                     dict(frame_id="x", mode="single", blank=False, n_fp=5)]
    fp = table.false_positives_per_frame()
    assert fp == [dict(mode="single", n_frames=2, n_fp=1, fp_per_frame=0.5)]
    assert table.false_positives_per_frame(blank_only=False)[0]["n_fp"] == 6


# ---------------------------------------------------------------------------
# Grid runner and reference detectors
# ---------------------------------------------------------------------------

TINY_GRID = {
    "classes": ["continuum", "line_blob"],
    "modes": ["single", "ab"],
    "snr": [8],
    "fwhm": {"continuum": [5], "line_blob": [4]},
    "fwhm_spec": [5],
    "drift": {"continuum": [4], "line_blob": [0]},
    "cont_snr_opt": {"line_blob": 1.0},
    "dither": [40],
    "n_frames": 1,
    "sources_per_frame": 2,
    "blank_frames": 1,
    "frame": dict(TINY),
}


def test_oracle_and_null_grid(tmp_path):
    t = run_grid(TINY_GRID, oracle_detector, seed=3)
    assert len(t.records) == 2 * 2 * 2
    assert all(r["frac"] == 1.0 for r in t.completeness())
    assert all(r["fp_per_frame"] == 0.0 for r in t.false_positives_per_frame())
    assert {r["mode"] for r in t.false_positives_per_frame()} == {"single", "ab"}
    assert all(r.neg_found for r in t.records if r.mode == "ab")
    assert all(r.dx == 0.0 for r in t.records)
    blobs = [r for r in t.records if r.cls == "line_blob"]
    assert {r.on_skyline for r in blobs} == {True, False}
    paths = t.to_csv(tmp_path / "out")
    for k in ("recovery", "completeness", "false_positives"):
        assert paths[k].exists()
    df = pd.read_csv(paths["recovery"])
    assert len(df) == 8 and df["recovered"].all()
    png = t.plot(tmp_path / "out" / "completeness.png")
    assert png.exists() and png.stat().st_size > 1000

    n = run_grid(TINY_GRID, null_detector, seed=3)
    assert all(r["frac"] == 0.0 for r in n.completeness())
    assert all(r["fp_per_frame"] == 0.0 for r in n.false_positives_per_frame())
    # same placements for the same seed (deterministic)
    assert [r.x0 for r in n.records] == [r.x0 for r in t.records]
    m = run_grid(TINY_GRID, null_detector, seed=4)
    assert [r.x0 for r in m.records] != [r.x0 for r in t.records]


def test_grid_counts_false_positives():
    def spurious(frame):
        res = oracle_detector(frame)
        res.candidates.append(cand(99, frame.geometry.col_min + 3.0, 10.0))
        return res
    t = run_grid(TINY_GRID, spurious, seed=1)
    assert all(r["frac"] == 1.0 for r in t.completeness())
    fp = t.false_positives_per_frame()
    assert all(r["fp_per_frame"] == 1.0 for r in fp)


def test_fast_grid_placement_and_runtime():
    t0 = time.perf_counter()
    t = run_grid(FAST_GRID, oracle_detector, seed=0)
    assert time.perf_counter() - t0 < 30.0
    assert t.meta["t_generate_per_frame_s"] < 1.0
    comp = t.completeness(("cls", "mode", "snr"))
    assert len(comp) == 12 and all(r["n"] == 6 and r["frac"] == 1.0 for r in comp)
    assert sum(f["blank"] for f in t.frames) == 6
    # separation rules: no source overlaps another source or its negative image
    for fid in {r.frame_id for r in t.records}:
        recs = [r for r in t.records if r.frame_id == fid]
        sep = 4 * max(r.fwhm for r in recs)
        for i, a in enumerate(recs):
            assert 50 + 10 <= a.x0 - abs(a.drift) and a.x0 + a.dither + abs(a.drift) <= 649 - 10
            for b in recs[i + 1:]:
                assert abs(a.x0 - b.x0) > sep
                if a.mode == "ab":
                    assert abs(a.x0 - (b.x0 + a.dither)) > sep and abs(b.x0 - (a.x0 + a.dither)) > sep
    blobs = [r for r in t.records if r.cls == "line_blob"]
    on = [r for r in blobs if r.on_skyline]
    assert len(on) == len(blobs) // 2
    # on-sky-line blobs sit on 5577 (row 986) or 6300 (row 223) in the crop, shifted by the smile
    assert all(min(abs(r.y_line - 986), abs(r.y_line - 223)) < 15 for r in on)


def test_full_grid_definition():
    assert FULL_GRID["snr"] == [3, 4, 5, 6, 8, 10, 15, 20, 30]
    assert FULL_GRID["fwhm"]["continuum"] == [3, 5, 8, 12, 20]
    assert FULL_GRID["n_frames"] * FULL_GRID["sources_per_frame"] >= 50
    assert tuple(FULL_GRID["frame"]["shape"]) == (4096, 2148)
    assert tuple(FAST_GRID["frame"]["shape"]) == (1024, 700)


def test_make_detector_is_lazy():
    det = make_detector("pypeit", overrides={"findobj": {"snr_thresh": 6.0}})
    assert callable(det)
    assert det.config.findobj["detection_mode"] == "pypeit"
    assert det.config.findobj["snr_thresh"] == 6.0
    with pytest.raises(ValueError):
        make_detector("bogus")
