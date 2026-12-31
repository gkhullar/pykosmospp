"""Detector calibration, arc solution and extraction used to make 1D spectra."""

import numpy as np
import pytest

from src.calibration.detector import (amplifier_sections, build_flat_response, calibrate_frame,
                                      offslit_pedestal, subtract_bias)
from src.conventions import SlitGeometry
from src.extraction.extract import extract_optimal
from src.extraction.object_spectra import local_background, select_traces
from src.models import Trace
from src.wavelength.arc import (LAMP_LINES, SKY_LINES, _template, correct_to_sky, fit_arc, line_center)

ROWS, COLS = 400, 900
SLIT = SlitGeometry(200, 699, ROWS, COLS)


def make_trace(x0=450.0, drift=8.0, n_rows=ROWS, **kw):
    rows = np.arange(n_rows)
    return Trace(0, x0 + drift * rows / n_rows, rows, 20.0, **kw)


def gaussian_source(trace, total, sigma=3.0, cols=COLS):
    d = np.arange(cols)[None, :] - trace.spatial_positions[:, None]
    return total * np.exp(-0.5 * (d / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def slit_response(rng):
    """Pixel response (2%) with a fixed column pattern, 1 outside the slit."""
    r = np.ones((ROWS, COLS))
    r[:, 200:700] = (1 + 0.03 * rng.standard_normal(500)) * (1 + 0.02 * rng.standard_normal((ROWS, 500)))
    return r


def test_overscan_drift_removed_per_amplifier_and_trimmed():
    header = dict(DSEC11="[1:50,1:10]", BSEC11="[101:120,1:10]", DSEC12="[51:100,1:10]", BSEC12="[121:140,1:10]")
    assert amplifier_sections(header) == [(slice(0, 50), slice(100, 120)), (slice(50, 100), slice(120, 140))]
    raw = np.full((10, 140), 1000.0)
    raw[:, :50] += 7 + 100
    raw[:, 100:120] += 7
    raw[:, 50:100] += -4 + 100
    raw[:, 120:140] += -4
    np.testing.assert_allclose(subtract_bias(raw, np.full((10, 140), 1000.0), header), np.full((10, 100), 100.0))


def test_flat_fielding_requires_the_pedestal_to_be_removed():
    """The pedestal is not modulated by the flat; the calibrated sky must come out flat."""
    rng = np.random.default_rng(1)
    resp = slit_response(rng)
    inslit = np.zeros((ROWS, COLS))
    inslit[:, 200:700] = 1
    lamp = np.linspace(20000, 150000, ROWS)[:, None]
    flat = build_flat_response([lamp * resp * inslit + 500.0], saturation=1e9)
    raw = 100.0 * resp * inslit + 150.0
    f = calibrate_frame(raw, np.zeros_like(raw), flat, gain=0.6, readnoise=6.3, saturation=1e9)
    sky = f.data[:, 260:640]
    assert np.median(sky) == pytest.approx(60.0, rel=0.01)
    assert np.std(np.median(sky, axis=0)) / 60.0 < 0.005              # 3% column pattern removed
    wrong = raw / flat.response
    assert np.std(np.median(wrong[:, 260:640], axis=0)) > 0.015 * 150   # skipping the pedestal adds pattern
    np.testing.assert_allclose(offslit_pedestal(raw, SLIT), 150.0)


def test_saturated_flat_rows_have_no_pixel_structure_but_stay_finite():
    rng = np.random.default_rng(2)
    flat = 50000.0 * slit_response(rng)
    flat[:, :200] = flat[:, 700:] = 0.0
    flat[:80] = np.where(flat[:80] > 0, 250000.0, 0.0)
    r = build_flat_response([flat], saturation=235000.0)
    assert r.saturated[:80, 200:700].all() and np.isfinite(r.response).all()
    assert np.ptp(r.response[:80, 450]) < 0.02


def test_variance_excludes_bias_and_matches_scatter():
    rng = np.random.default_rng(3)
    flat = build_flat_response([np.where(SLIT.slit_mask(), 0.0, 50000.0)], saturation=1e9)
    electrons = rng.poisson(np.where(SLIT.slit_mask(), 0.0, 90.0)) + rng.normal(0, 6.3, (ROWS, COLS))
    raw = electrons / 0.6 + 3340.0
    f = calibrate_frame(raw, np.full_like(raw, 3340.0), flat, gain=0.6, readnoise=6.3, saturation=1e9)
    box = (slice(None), slice(250, 650))
    assert np.var(f.data[box]) == pytest.approx(np.mean(f.model_variance(np.full_like(raw, 90.0))[box]), rel=0.03)


@pytest.mark.parametrize("with_mask", [False, True])
def test_optimal_extraction_recovers_total_flux_and_error(with_mask):
    """Horne extraction returns total flux (not a mean pixel value) with correct errors."""
    rng = np.random.default_rng(4)
    trace, total = make_trace(), 500.0
    model = gaussian_source(trace, total)
    var = model + 60.0
    data = model + rng.normal(0, np.sqrt(var))
    mask = np.zeros(data.shape, bool)
    if with_mask:
        hit = rng.random(data.shape) < 0.02
        data[hit] += 5000.0
        mask = hit
    trace.fit_profile(data, var, aperture_width=24, mask=mask)
    assert trace.spatial_profile.width == pytest.approx(3.0 * 2.355, rel=0.05)
    s = extract_optimal(data, var, trace, aperture_width=24, mask=mask)
    flux, err = s.flux.value, s.uncertainty.array
    assert np.nanmean(flux) == pytest.approx(total, rel=0.015)
    assert np.nanstd((flux - total) / err) == pytest.approx(1.0, abs=0.12)


def test_rows_with_masked_profile_are_nan():
    trace = make_trace(drift=0.0)
    data = gaussian_source(trace, 500.0)
    var = data + 60.0
    mask = np.zeros(data.shape, bool)
    mask[100, 445:456] = True
    trace.fit_profile(data, var, aperture_width=24)
    flux = extract_optimal(data, var, trace, aperture_width=24, mask=mask).flux.value
    assert np.isnan(flux[100]) and np.isfinite(np.delete(flux, 100)).all()


def test_local_background_ignores_neighbouring_trace():
    target, other = make_trace(450.0), make_trace(477.0)
    image = 3.0 + gaussian_source(other, 2000.0)
    b = local_background(image, np.zeros(image.shape, bool), target, [other])
    np.testing.assert_allclose(b, 3.0, atol=0.05)


def _synthetic_arc(shift_rows=2.3):
    """Flat-topped lines on a smooth scale (quintic fit to the template's scale, as real arcs follow)."""
    wave, _ = _template(("Ne", "Ar", "Kr"), "2.0-low", "Red")
    rows = np.arange(wave.size, dtype=float)
    wave = np.polynomial.Polynomial.fit(rows, wave, 5)(rows)
    spec = np.full(wave.size, 50.0)
    for lam in np.concatenate([LAMP_LINES[k] for k in LAMP_LINES]):
        if wave.min() + 20 < lam < wave.max() - 20:
            c = np.interp(-lam, -wave, rows) + shift_rows
            spec += 5000.0 / (1 + (np.abs(rows - c) / 3.8) ** 12)
    truth = np.interp(rows - shift_rows, rows, wave)
    return spec + np.random.default_rng(5).normal(0, 5, wave.size), truth


def test_arc_solution_recovers_known_wavelengths_decreasing_with_row():
    spec, truth = _synthetic_arc()
    sol = fit_arc(spec, order=5)
    wave = sol.wavelength(np.arange(spec.size))
    assert np.all(np.diff(wave) < 0)
    inside = (truth > sol.calibrated_range[0]) & (truth < sol.calibrated_range[1])
    assert np.abs(wave - truth)[inside].max() < 0.3
    assert sol.n_lines_identified >= 20


def test_arc_that_does_not_match_the_lamps_is_refused():
    with pytest.raises(ValueError, match="template"):
        fit_arc(np.random.default_rng(6).normal(100, 10, 4096))


def test_sky_lines_remove_a_smooth_arc_to_sky_offset():
    """The sky sits on a scale that differs from the arc by a quadratic of a few Angstrom."""
    spec, _ = _synthetic_arc(0.0)
    sol = fit_arc(spec, order=5)
    rows = np.arange(4096.0)
    u = 2 * rows / 4095 - 1
    truth = sol.wavelength(rows) + 0.8 - 1.5 * u - 2.0 * u ** 2
    sky = np.random.default_rng(7).normal(10, 1, 4096)
    for lam in SKY_LINES:
        sky += 1000.0 / (1 + (np.abs(rows - np.interp(-lam, -truth, rows)) / 3.8) ** 12)
    correct_to_sky(sky, sol)
    assert sol.sky_order == 2 and len(sol.sky_lines[0]) >= 14
    assert np.abs(sol.wavelength(rows) - truth).max() < 0.15


def test_few_sky_lines_give_a_constant_shift_only():
    spec, _ = _synthetic_arc(0.0)
    sol = fit_arc(spec, order=5)
    rows = np.arange(4096.0)
    before = sol.wavelength(rows)
    sky = np.random.default_rng(8).normal(10, 1, 4096)
    for lam in (5577.338, 6300.304):
        sky += 1000.0 / (1 + (np.abs(rows - np.interp(-(lam - 0.8), -before, rows)) / 3.8) ** 12)
    correct_to_sky(sky, sol)
    assert sol.sky_order == 0
    np.testing.assert_allclose(sol.wavelength(rows) - before, 0.8, atol=0.1)


def test_line_center_is_unbiased_for_saturated_lines():
    rows = np.arange(100, dtype=float)
    line = np.minimum(10 + 1e6 * np.exp(-0.5 * ((rows - 50.3) / 2.5) ** 2), 2.5e5)
    assert line_center(line, 50)[0] == pytest.approx(50.3, abs=0.1)


def test_select_traces_keeps_secure_continuum_and_manual_only():
    def tr(i, x, z, **kw):
        t = make_trace(x, candidate_id=i, **kw)
        t.snr_estimate = z
        return t

    class Cand:
        def __init__(self, i, flags):
            self.cand_id, self.flags = i, flags

    traces = [tr(0, 450, 40), tr(1, 452, 30), tr(2, 480, 20), tr(3, 520, 50, channel="line"),
              tr(4, 560, 5), tr(5, 600, 30), tr(6, 640, float("nan"), status="MANUAL")]
    kept = select_traces(traces, [Cand(5, ["not_masked_in_final_sky"])], min_z=15)
    assert [t.candidate_id for t in kept] == [6, 0, 2]


def test_local_background_is_the_mean_of_the_sky_not_its_median():
    """Counts are skewed: the median of a Poisson sky lies below its mean, and every pixel under the profile inherits the difference."""
    rng = np.random.default_rng(3)
    residual = rng.poisson(30.0, (2000, 200)) - 30.0 + rng.normal(0, 2.0, (2000, 200))          # sky and read noise
    residual[rng.integers(0, 2000, 300), rng.integers(0, 200, 300)] += 4000.0            # cosmic rays that the mask missed
    trace = type("T", (), dict(spatial_positions=np.full(2000, 100.0)))()
    level = local_background(residual, np.zeros(residual.shape, bool), trace, [])
    assert abs(level.mean()) < 0.05
