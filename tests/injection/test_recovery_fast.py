"""
002 task T021 — fast injection-recovery tier (constitution V; spec SC-001..SC-004).

Runs the success-criterion S/N points of FAST_GRID (continuum S/N_opt 8, line blob 10, both in
single-frame and A/B modes, plus blank frames) through the full object-finding loop with the
default configuration. Completeness must reach the SC value within the Wilson 68% half-width of
the tier's small sample; false positives on blank frames must be zero (<= 0.1/frame budget).

The full grid (all S/N, widths, drifts; both detection modes) is a CLI command:
    kosmos-reduce injection-test --grid full --mode both --detection-mode both --output reports/injection/full
"""

import copy
import warnings

import pytest

from src.validation import recovery as rc

SC = {("continuum", "single"): 0.90, ("continuum", "ab"): 0.90,
      ("line_blob", "single"): 0.90, ("line_blob", "ab"): 0.90}
SC_SNR = {"continuum": 8.0, "line_blob": 10.0}


@pytest.fixture(scope="module")
def table():
    grid = copy.deepcopy(rc.FAST_GRID)
    grid["snr"] = {"continuum": [SC_SNR["continuum"]], "line_blob": [SC_SNR["line_blob"]]}
    grid["blank_frames"] = 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rc.run_grid(grid, rc.make_detector("bank"), tier="fast", seed=0)


@pytest.mark.parametrize("cls,mode", list(SC))
def test_completeness_meets_success_criteria(table, cls, mode):
    rows = [r for r in table.completeness(group_by=("cls", "mode", "snr"))
            if r["cls"] == cls and r["mode"] == mode and float(r["snr"]) == SC_SNR[cls]]
    assert rows, "cell missing from the fast tier"
    r = rows[0]
    half = 0.5 * (r["hi68"] - r["lo68"])
    assert r["frac"] >= SC[(cls, mode)] - half, r


def test_ab_negative_counterparts_found(table):
    rows = [r for r in table.completeness(group_by=("cls", "mode", "snr")) if r["mode"] == "ab"]
    for r in rows:
        if r["k"] > 0:
            assert r["neg_frac"] >= 0.95, r          # SC-003


def test_no_false_positives_on_blank_frames(table):
    for r in table.false_positives_per_frame(group_by=("mode",)):
        assert r["n_fp"] == 0, r                       # SC-004 budget 0.1/frame
