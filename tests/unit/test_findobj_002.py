"""002 tasks T022, T024, T026, T028, T032, T035: detection statistic, traces, loop, A/B, lines, provenance."""

import numpy as np
import pytest
import yaml

from src.conventions import SlitGeometry
from src.extraction.findobj import collapse_blocks, continuum_statistic, detect_continuum, detect_lines, \
    gaussian_kernel_pixels
from src.extraction.findobj_loop import find_objects, find_objects_single
from src.extraction.findobj_types import FindObjConfig
from src.extraction.skymodel import fit_global_sky
from src.extraction.tracefit import fit_trace, crutch_trace
from src.models import Trace
from src.validation.injection import FrameSpec, SourceSpec, make_injected_frame

CROP = dict(shape=(1024, 700), col_min=50, col_max=649, row_offset=2400, smile_rows=8.0)
GEOM = SlitGeometry(50, 649, 1024, 700)


def _residual(fr):
    sky = fit_global_sky(fr.data, fr.variance, fr.mask, fr.geometry, fr.tilt)
    return fr.data - sky.model


def _match(cands, x, n_rows=1024, tol=3.0):
    return [c for c in cands if abs(c.x_track(c.y_ref, n_rows) - x) < tol]


# ---------------------------------------------------------------- continuum statistic

@pytest.mark.parametrize("mode", ["bank", "pypeit"])
def test_pure_noise_z_is_unit_variance(mode):
    cfg = FindObjConfig({"findobj": {"detection_mode": mode, "z_renormalize": False, "max_drift": 0.0,
                                     "highpass_window": 0}})
    stds = []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        R = rng.normal(0, 1, (1024, 700))
        V = np.ones_like(R)
        N, W, br = collapse_blocks(R, V, None, GEOM, n_blocks=1 if mode == "pypeit" else 16)
        cz = continuum_statistic(N, W, br, GEOM, cfg, n_rows=1024)
        z = cz.z[0, 0][cz.z[0, 0] != 0]
        stds.append(z.std())
    if mode == "bank":
        assert abs(np.mean(stds) - 1.0) < 0.08
    else:
        # PypeIt-style smoothed formal S/N is not unit variance: sqrt(sum g^2) of the unit-sum kernel
        prof, _ = gaussian_kernel_pixels(5.0)
        g = prof / prof.sum()
        assert abs(np.mean(stds) - np.sqrt((g ** 2).sum())) < 0.05


def test_bank_z_tracks_snr_opt_and_drift():
    zs = []
    for seed in range(4):
        fr = make_injected_frame(FrameSpec(seed=200 + seed, **CROP),
                                 [SourceSpec("continuum", x0=300, fwhm=5, drift=8, snr_opt=10)])
        c, cz = detect_continuum(_residual(fr), fr.variance, fr.mask, fr.geometry, FindObjConfig(), threshold=3)
        m = _match(c, fr.sources[0]["x_trace"][int(c[0].y_ref)] if c else 300)
        assert m, "S/N_opt=10 source not detected"
        zs.append(m[0].z)
        assert abs(m[0].drift - 16.0) <= 4.5          # end-to-end drift = 2 x half-excursion
    assert 7.5 <= np.mean(zs) <= 11.0                 # efficiency ~0.93 (research §3)


def test_pypeit_mode_loses_drifting_traces_bank_does_not():
    """Benchmark sanity (D4): a 16-px drifting trace is smeared by a single full-frame collapse."""
    fr = make_injected_frame(FrameSpec(seed=210, **CROP),
                             [SourceSpec("continuum", x0=300, fwhm=4, drift=8, snr_opt=12)])
    R = _residual(fr)
    cb, _ = detect_continuum(R, fr.variance, fr.mask, fr.geometry, FindObjConfig(), threshold=3)
    cp, _ = detect_continuum(R, fr.variance, fr.mask, fr.geometry,
                             FindObjConfig({"findobj": {"detection_mode": "pypeit"}}), threshold=3)
    zb = max([c.z for c in _match(cb, 300, tol=4)] or [0])
    zp = max([c.z for c in _match(cp, 300, tol=6)] or [0])
    assert zb > 8 and zb > zp + 2


def test_v021_regression_sky_gradient_and_tilt():
    """SC-009: the v0.2.1 failure case (research §9) — tilted faint trace on a sky gradient."""
    rng = np.random.default_rng(1)
    ny, nx = 2000, 300
    x = np.arange(nx)
    cen = 150 + 0.01 * (np.arange(ny) - ny / 2)
    sky = 100.0 * (1 + 0.0005 * (x - 150))[None, :]
    peak = 1.0                                       # integrated S/N ~ 11 (old detector missed it)
    model = sky + peak * np.exp(-0.5 * ((x[None, :] - cen[:, None]) / 2.5) ** 2)
    img = rng.poisson(model).astype(float) + rng.normal(0, 3.7, model.shape)
    var = np.clip(img, 0, None) + 3.7 ** 2
    g = SlitGeometry.full((ny, nx))
    res = find_objects_single(img, var, geometry=g, config=FindObjConfig({"findobj": {"line_search": False}}))
    conf = res.confirmed
    assert any(abs(c.x_track(1000, ny) - 150) < 3 for c in conf)
    assert not any(c.x_ref > 270 for c in conf)     # no detection at the sky-gradient edge


def test_two_sources_30px_apart_are_separated():
    fr = make_injected_frame(FrameSpec(seed=220, **CROP),
                             [SourceSpec("continuum", x0=300, fwhm=5, drift=6, snr_opt=20),
                              SourceSpec("continuum", x0=330, fwhm=5, drift=6, snr_opt=12)])
    c, _ = detect_continuum(_residual(fr), fr.variance, fr.mask, fr.geometry, FindObjConfig(), threshold=5)
    assert _match(c, 300) and _match(c, 330)


# ---------------------------------------------------------------- line channel

def test_line_blob_recovered_and_cosmic_vetoed():
    src = SourceSpec("line_blob", x0=400, fwhm=4, fwhm_spec=5, y_line=500, snr_opt=12, cont_snr_opt=1.0)
    fr = make_injected_frame(FrameSpec(seed=230, n_cosmic=40, mask_cosmics=False, **CROP), [src])
    lines = detect_lines(_residual(fr), fr.variance, fr.mask, fr.geometry, FindObjConfig(), threshold=6.0)
    hits = [c for c in lines if abs(c.x_ref - 400) < 3 and abs(c.y_ref - 500) < 5]
    assert hits and hits[0].row_window[0] < 500 < hits[0].row_window[1]
    cr_hits = [c for c in lines if any(abs(c.x_ref - cc) < 2 and abs(c.y_ref - rr) < 2 for rr, cc in fr.cosmics)]
    assert not cr_hits


def test_line_blob_on_bright_sky_line():
    # crop row 986 = 5577 A (template row 3386)
    src = SourceSpec("line_blob", x0=250, fwhm=4, fwhm_spec=5, y_line=986, snr_opt=12, cont_snr_opt=0.5)
    fr = make_injected_frame(FrameSpec(seed=231, **CROP), [src])
    res = find_objects(fr.to_findobj_input())
    assert any(c.channel == "line" and c.status == "CONFIRMED" and abs(c.x_ref - 250) < 3
               and abs(c.y_ref - 986) < 6 for c in res.candidates)


# ---------------------------------------------------------------- traces

def test_direct_trace_rms_with_curvature():
    src = SourceSpec("continuum", x0=300, fwhm=5, drift=6, curvature=3, snr_opt=15)
    fr = make_injected_frame(FrameSpec(seed=240, **CROP), [src])
    R = _residual(fr)
    c, _ = detect_continuum(R, fr.variance, fr.mask, fr.geometry, FindObjConfig(), threshold=5)
    cand = _match(c, fr.sources[0]["x_trace"][512], tol=4)[0]
    cand.status = "CONFIRMED"
    t = fit_trace(R, fr.variance, fr.mask, fr.geometry, cand, FindObjConfig())
    rows = np.arange(50, 974)
    assert t.trace_method == "direct"
    assert np.sqrt(np.mean((t.x_at(rows) - fr.sources[0]["x_trace"][rows]) ** 2)) < 1.0


def test_crutch_offset_from_reference_shape():
    src = SourceSpec("continuum", x0=300, fwhm=5, drift=6, curvature=2, snr_opt=7)
    fr = make_injected_frame(FrameSpec(seed=241, **CROP), [src])
    R = _residual(fr)
    xt = fr.sources[0]["x_trace"]
    ref = Trace(99, xt - 120.0, np.arange(1024), 50.0, trace_method="direct")   # same shape, shifted
    c, _ = detect_continuum(R, fr.variance, fr.mask, fr.geometry, FindObjConfig(), threshold=3)
    cand = _match(c, xt[512], tol=4)[0]
    t = crutch_trace(R, fr.variance, fr.mask, fr.geometry, cand, ref, FindObjConfig())
    assert t.trace_method == "std_crutch" and t.reference_trace_id == 99
    assert abs(t.offset - 120.0) < 0.5


def test_slit_parallel_fallback_is_flagged():
    fr = make_injected_frame(FrameSpec(seed=242, **CROP),
                             [SourceSpec("line_blob", x0=400, fwhm=4, fwhm_spec=5, y_line=500, snr_opt=15)])
    lines = detect_lines(_residual(fr), fr.variance, fr.mask, fr.geometry, FindObjConfig(), threshold=6)
    t = fit_trace(fr.data, fr.variance, fr.mask, fr.geometry, lines[0], FindObjConfig(), reference=None)
    assert t.trace_method == "slit_parallel" and "no_reference" in t.flags


# ---------------------------------------------------------------- loop, A/B, provenance

def test_loop_order_convergence_and_determinism():
    fr = make_injected_frame(FrameSpec(seed=250, **CROP), [SourceSpec("continuum", x0=300, fwhm=5, drift=6, snr_opt=12)])
    r1 = find_objects(fr.to_findobj_input())
    r2 = find_objects(fr.to_findobj_input())
    steps = [ln.split(":")[0] for ln in r1.log]
    assert steps[:3] == ["S0", "S1", "S2"] and "S3/S4" in steps and "S5" in steps and "S6" in steps
    assert any(c.status == "CONFIRMED" for c in r1.candidates)
    assert [(c.x_ref, c.z, c.status) for c in r1.candidates] == [(c.x_ref, c.z, c.status) for c in r2.candidates]
    assert any("S8" in ln for ln in r1.log)


def test_ab_confirmation_requires_counterpart():
    fr = make_injected_frame(FrameSpec(seed=260, mode="ab", dither=80, **CROP),
                             [SourceSpec("continuum", x0=250, fwhm=5, drift=6, snr_opt=12),
                              SourceSpec("continuum", x0=600, fwhm=5, drift=0, snr_opt=12)])   # B image off-slit
    res = find_objects(fr.to_findobj_input())
    assert res.dither_source in ("header", "header+measured") and abs(res.dither_offset - 80) < 1.5
    near = [c for c in res.candidates if c.sign > 0 and abs(c.x_track(c.y_ref, 1024) - 250) < 3]
    assert near and near[0].status == "CONFIRMED" and near[0].pair_id is not None
    neg = [c for c in res.candidates if c.sign < 0 and abs(c.x_track(c.y_ref, 1024) - 330) < 3]
    assert neg and neg[0].status == "CONFIRMED"
    off = [c for c in res.candidates if c.sign > 0 and abs(c.x_ref - 600) < 3]
    assert off and off[0].status == "CANDIDATE" and "pair_offslit" in off[0].flags


def test_ab_without_dither_prior_does_not_confirm():
    fr = make_injected_frame(FrameSpec(seed=261, mode="ab", dither=80, **CROP),
                             [SourceSpec("continuum", x0=250, fwhm=5, drift=6, snr_opt=12)])
    inp = fr.to_findobj_input()
    inp.header_dither_px = None
    res = find_objects(inp)
    assert res.dither_offset is None
    assert not res.confirmed and all("no_dither" in c.flags for c in res.candidates)


def test_no_detection_manual_and_provenance(tmp_path):
    fr = make_injected_frame(FrameSpec(seed=270, **CROP), [])
    cfg = FindObjConfig({"findobj": {"manual": ["321.5:512:5"]}})
    res = find_objects(fr.to_findobj_input(cfg))
    assert not res.confirmed
    man = [t for t in res.traces if t.status == "MANUAL"]
    assert len(man) == 1 and man[0].trace_method == "manual" and abs(man[0].x_at(512) - 321.5) < 1e-6
    assert res.status == "DETECTED"           # a manual trace counts as a (user) detection
    res2 = find_objects(fr.to_findobj_input())
    assert res2.status == "NO_DETECTION" and np.isfinite(res2.best_z)
    cards = dict((k, v) for k, v, _ in res.to_header_cards())
    assert cards["TRCMET01"] == "manual" and cards["TRCSTA01"] == "MANUAL"
    p = tmp_path / "log.yaml"
    res.to_yaml(p)
    doc = yaml.safe_load(p.read_text())
    assert doc["traces"][0]["method"] == "manual" and doc["status"] == "DETECTED"


def test_deprecated_001_aliases_warn():
    with pytest.warns(DeprecationWarning):
        cfg = FindObjConfig.from_dict({"trace_detection": {"min_snr": 4.0, "max_traces": 3}})
    assert cfg.findobj["snr_thresh"] == 4.0 and cfg.findobj["maxnumber_sci"] == 3


# ---------------------------------------------------------------- traces parallel to the columns

@pytest.mark.parametrize("drift", [0.0, 0.5])
def test_straight_trace_is_reported_not_lost(drift):
    """The per-column illumination term absorbs a source that stays in its columns (S/N 30 vanished)."""
    fr = make_injected_frame(FrameSpec(seed=1, **CROP),
                             [SourceSpec("continuum", x0=300, fwhm=5, drift=drift, snr_opt=15)])
    r = find_objects(fr.to_findobj_input())
    hits = [c for c in r.straight_candidates() if abs(c.x_ref - 300) < 2]
    assert len(hits) == 1 and hits[0].status == "CANDIDATE" and hits[0].z > 10
    assert all(t.candidate_id != hits[0].cand_id for t in r.traces)      # reported, never extracted
    assert abs(r.to_table().meta["straight_candidates"][0]["x"] - 300) < 2


def test_straight_trace_recovered_without_illumination_term():
    fr = make_injected_frame(FrameSpec(seed=1, **CROP), [SourceSpec("continuum", x0=300, fwhm=5, drift=0, snr_opt=15)])
    r = find_objects(fr.to_findobj_input(FindObjConfig({"skysub": {"illum_columns": False}})))
    assert any(c.status == "CONFIRMED" and abs(c.x_ref - 300) < 2 for c in r.candidates)


def test_no_straight_candidates_on_blank_or_drifting_frames():
    for seed in range(3):
        blank = make_injected_frame(FrameSpec(seed=400 + seed, **CROP), [])
        assert find_objects(blank.to_findobj_input()).straight_candidates() == []
    fr = make_injected_frame(FrameSpec(seed=1, **CROP), [SourceSpec("continuum", x0=300, fwhm=5, drift=6, snr_opt=15)])
    r = find_objects(fr.to_findobj_input())
    assert r.straight_candidates() == [] and any(c.status == "CONFIRMED" for c in r.candidates)
