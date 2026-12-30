"""
Tests for src/validation/injection.py (002 task T016, User Story 1).

Synthetic frames are 1024 x 700 crops of the KOSMOS geometry (template rows
2400-3423, containing [O I] 5577 A at template row 3386 and 6300 A at 2623).
Conventions: data[row, col]; rows spectral (wavelength decreases with row).
"""

from pathlib import Path

import numpy as np
import pytest

from src.conventions import SlitGeometry
from src.validation.injection import (
    TEMPLATE_ROW_5577,
    TEMPLATE_ROW_6300,
    FrameSpec,
    SourceSpec,
    inject_into_real,
    load_real_frame,
    load_sky_template,
    make_blank_frame,
    make_injected_frame,
    scale_to_snr,
    snr_opt,
    source_model,
)

ROOT = Path(__file__).resolve().parents[2]
SCIENCE = ROOT / "data_tests" / "science" / "science.0025.fits"
FLAT = ROOT / "data_tests" / "flats" / "flat.0026.fits"

CROP = dict(shape=(1024, 700), col_min=50, col_max=649, row_offset=2400)
RN = 3.7


def crop_spec(**kw):
    d = dict(CROP)
    d.update(kw)
    return FrameSpec(**d)


def _centroid(profile, centre, half=12):
    lo, hi = centre - half, centre + half + 1
    seg = profile[lo:hi] - np.median(profile[max(lo - 40, 0):hi + 40])
    seg = np.clip(seg, 0, None)
    return float(np.sum(seg * np.arange(lo, hi)) / seg.sum())


def _bg(frame, src_spec, rec, which="a"):
    sky = frame.sky_model if which == "a" else frame.sky_model_b
    bg = sky + frame.readnoise ** 2
    if rec["cont_amplitude"] > 0:
        bg = bg + rec["cont_amplitude"] * source_model(src_spec, frame.shape, component="continuum")[0]
    return bg


# ---------------------------------------------------------------------------
# Template and frame conventions
# ---------------------------------------------------------------------------

def test_sky_template_wavelength_decreases_with_row():
    tpl = load_sky_template()
    assert tpl.shape == (4096,)
    med = np.median(tpl)
    # [O I] 5577 (blue) at row 3386 and 6300 (redder) at row 2623 < 3386
    assert tpl[TEMPLATE_ROW_5577 - 3:TEMPLATE_ROW_5577 + 1].max() > 4 * med
    assert tpl[TEMPLATE_ROW_6300 - 3:TEMPLATE_ROW_6300 + 3].max() > 4 * med
    assert TEMPLATE_ROW_6300 < TEMPLATE_ROW_5577
    # 6364/6300 ~ 1/3: 6364 A lies ~62 rows below (smaller row) 6300
    w = tpl[TEMPLATE_ROW_6300 - 80:TEMPLATE_ROW_6300 - 45].max() - med
    assert 0.15 < w / (tpl[TEMPLATE_ROW_6300] - med) < 0.6


def test_blank_frame_conventions_and_outside_slit_readnoise():
    spec = crop_spec(smile_rows=8.0, seed=1)
    f = make_blank_frame(spec)
    g = f.geometry
    assert f.data.shape == (1024, 700) and f.mask.shape == f.data.shape
    assert (g.col_min, g.col_max) == (50, 649)
    # 5577 at frame row 3386 - 2400 = 986 at the slit centre
    r5577 = TEMPLATE_ROW_5577 - spec.row_offset
    c = int(round(g.center))
    centre_prof = np.median(f.data[:, c - 5:c + 6], axis=1)
    assert centre_prof[r5577 - 4:r5577 + 1].max() > 4 * np.median(centre_prof)
    assert abs(int(np.argmax(f.sky_model[:, c])) - r5577) <= 6
    # outside the slit: zero sky model and pure read noise
    out = np.concatenate([f.data[:, :g.col_min], f.data[:, g.col_max + 1:]], axis=1)
    assert np.all(f.sky_model[:, :g.col_min] == 0) and np.all(f.sky_model[:, g.col_max + 1:] == 0)
    assert abs(out.mean()) < 0.05
    assert abs(out.std() / RN - 1.0) < 0.03
    # inside: sky-dominated, variance from data
    assert np.median(f.data[:, g.col_min:g.col_max + 1]) > 50
    np.testing.assert_allclose(f.variance, np.clip(f.data, 0, None) + RN ** 2)
    assert not f.mask.any()


def test_smile_applied():
    spec = crop_spec(smile_rows=8.0, illum_amp=0.0, seed=2)
    f = make_blank_frame(spec)
    g = f.geometry
    r5577 = TEMPLATE_ROW_5577 - spec.row_offset
    c = int(round(g.center))
    y_c = _centroid(f.sky_model[:, c], r5577)
    y_edge_lo = _centroid(f.sky_model[:, g.col_min], r5577 + 8)
    y_edge_hi = _centroid(f.sky_model[:, g.col_max], r5577 + 8)
    assert abs(y_edge_lo - y_c - 8.0) < 0.5
    assert abs(y_edge_hi - y_c - 8.0) < 0.5
    assert abs(float(f.tilt.delta(g.col_min, 500.0)) - 8.0) < 1e-9
    assert abs(float(f.tilt.delta(g.center, 500.0))) < 1e-9
    # same row in the noisy data (sum over a few edge columns)
    edge = f.data[:, g.col_min:g.col_min + 3].sum(axis=1)
    assert abs(_centroid(edge, r5577 + 8) - y_edge_lo) < 1.0


# ---------------------------------------------------------------------------
# S/N_opt
# ---------------------------------------------------------------------------

def test_scale_to_snr_solves_definition():
    rng = np.random.default_rng(0)
    s = rng.uniform(0, 1, 500)
    bg = rng.uniform(50, 500, 500)
    for target in (3.0, 10.0, 100.0):
        a = scale_to_snr(s, bg, target)
        assert abs(np.sqrt(np.sum(a * a * s * s / (bg + a * s))) - target) < 1e-8 * target
    assert scale_to_snr(s, bg, 0.0) == 0.0


@pytest.mark.parametrize("cls,kw", [
    ("continuum", dict(drift=8.0, curvature=2.0, spectral_slope=0.3)),
    ("line_blob", dict(y_line=500.0, fwhm_spec=5.0, cont_snr_opt=1.0)),
    ("line_blob", dict(y_line=986.0, fwhm_spec=5.0)),   # on 5577
])
def test_snr_opt_recomputed_single(cls, kw):
    src = SourceSpec(cls, x0=300.0, fwhm=4.0, snr_opt=10.0, **kw)
    f = make_injected_frame(crop_spec(seed=5), [src])
    rec = f.sources[0]
    model = rec["amplitude"] * source_model(src, f.shape, f.geometry)[0]
    # model variance: noiseless sky + RN^2 (+ continuum for blobs) + source
    assert abs(snr_opt(model, _bg(f, src, rec)) / 10.0 - 1.0) < 0.02
    # realised data-based variance (noisy per pixel; blobs cover few pixels)
    tol = 0.02 if cls == "continuum" else 0.05
    snr_data = np.sqrt(np.sum(model[model > 0] ** 2 / f.variance[model > 0]))
    assert abs(snr_data / 10.0 - 1.0) < tol
    if cls == "line_blob" and kw.get("cont_snr_opt"):
        cont = rec["cont_amplitude"] * source_model(src, f.shape, component="continuum")[0]
        assert abs(snr_opt(cont, f.sky_model + RN ** 2) - 1.0) < 0.02
    # injected electrons consistent with the model (Poisson)
    excess = (f.data - f.sky_model)[model > 1e-3 * model.max()].sum()
    tot = model[model > 1e-3 * model.max()].sum()
    n_pix = (model > 1e-3 * model.max()).sum()
    noise = np.sqrt(f.sky_model[model > 1e-3 * model.max()].sum() + tot + n_pix * RN ** 2)
    assert abs(excess - tot) < 5 * noise


@pytest.mark.parametrize("cls,kw", [
    ("continuum", dict(drift=5.0)),
    ("line_blob", dict(y_line=600.0, fwhm_spec=5.0)),
])
def test_snr_opt_ab_and_b_offset(cls, kw):
    dither = 60.0
    src = SourceSpec(cls, x0=250.0, fwhm=5.0, snr_opt=8.0, **kw)
    f = make_injected_frame(crop_spec(mode="ab", dither=dither, seed=11), [src])
    rec = f.sources[0]
    model_a = rec["amplitude"] * source_model(src, f.shape)[0]
    assert abs(snr_opt(model_a, _bg(f, src, rec, "a")) / 8.0 - 1.0) < 0.02
    src_b = SourceSpec(cls, x0=250.0 + dither, fwhm=5.0, snr_opt=8.0, **kw)
    model_b = rec["amplitude"] * source_model(src_b, f.shape)[0]
    # same amplitude in B -> S/N_B differs only through the B sky (few %)
    assert abs(snr_opt(model_b, _bg(f, src_b, rec, "b")) / 8.0 - 1.0) < 0.05
    np.testing.assert_allclose(rec["x_trace_b"], rec["x_trace"] + dither)


def test_b_source_at_x0_plus_dither():
    dither = 60.0
    src = SourceSpec("continuum", x0=231.3, fwhm=5.0, snr_opt=300.0)
    f = make_injected_frame(crop_spec(mode="ab", dither=dither, seed=3), [src])
    cols = np.arange(f.shape[1])

    def centroid(img, sky, x):
        prof = (img - sky).sum(axis=0)
        sel = np.abs(cols - x) <= 12
        return float(np.sum(prof[sel] * cols[sel]) / prof[sel].sum())

    assert abs(centroid(f.data, f.sky_model, 231.3) - 231.3) < 0.2
    assert abs(centroid(f.data_b, f.sky_model_b, 291.3) - 291.3) < 0.2
    # no B source at the A position and vice versa
    resid_b_at_a = (f.data_b - f.sky_model_b)[:, 220:243].sum()
    assert abs(resid_b_at_a) < 0.05 * (f.data - f.sky_model)[:, 220:243].sum()
    assert f.mode == "ab" and f.dither == dither


# ---------------------------------------------------------------------------
# A/B noise and sky variability
# ---------------------------------------------------------------------------

def test_ab_independent_noise():
    f = make_blank_frame(crop_spec(mode="ab", dither=60.0, sky_line_var=0.0, sky_level_var=0.0, seed=4))
    np.testing.assert_allclose(f.sky_model, f.sky_model_b)
    sl = (slice(None), slice(60, 640))
    ra = (f.data - f.sky_model)[sl].ravel()
    rb = (f.data_b - f.sky_model_b)[sl].ravel()
    assert abs(np.corrcoef(ra, rb)[0, 1]) < 0.01
    d = (f.data - f.data_b)[sl]
    v = (f.sky_model + f.sky_model_b)[sl] + 2 * RN ** 2
    assert abs(np.mean(d ** 2 / v) - 1.0) < 0.02


def test_ab_sky_line_variability():
    f0 = make_blank_frame(crop_spec(mode="ab", dither=60.0, sky_line_var=0.0, sky_level_var=0.0, seed=6))
    f = make_blank_frame(crop_spec(mode="ab", dither=60.0, sky_line_var=0.10, sky_level_var=0.0, seed=6))
    c = int(round(f.geometry.center))
    ratio = f.sky_model_b[:, c] / f.sky_model[:, c]
    r5577 = TEMPLATE_ROW_5577 - 2400
    r6300 = TEMPLATE_ROW_6300 - 2400
    on_line = np.r_[r6300 - 3:r6300 + 2, r5577 - 4:r5577 + 1]
    # lines vary between exposures by ~10%, and differently at 5577 and 6300
    dev = np.abs(ratio[on_line] - 1.0)
    assert dev.max() > 0.01
    assert abs(ratio[r5577 - 2] - ratio[r6300]) > 1e-3
    # continuum-only variation via sky_level_var
    f2 = make_blank_frame(crop_spec(mode="ab", dither=60.0, sky_line_var=0.0, sky_level_var=0.05, seed=6))
    rr = f2.sky_model_b[:, c] / f2.sky_model[:, c]
    # B = continuum*(1+delta) + lines: every row is scaled between 1 and 1+delta
    dev = rr - 1.0
    delta_sign = np.sign(np.median(dev))
    assert abs(np.median(dev)) > 1e-4
    assert np.all(dev * delta_sign >= -1e-12) and np.abs(dev).max() < 0.3
    np.testing.assert_allclose(f0.sky_model_b, f0.sky_model)
    # A-B residual is larger on sky lines when lines vary
    d = (f.data - f.data_b)[:, 300:400]
    v = f.variance[:, 300:400] + f.variance_b[:, 300:400]
    chi_line = np.mean(d[r5577 - 4:r5577 + 1] ** 2 / v[r5577 - 4:r5577 + 1])
    chi_quiet = np.mean(d[600:700] ** 2 / v[600:700])
    assert chi_line > 1.5 * chi_quiet


# ---------------------------------------------------------------------------
# Cosmics, determinism, findobj input
# ---------------------------------------------------------------------------

def test_cosmics_recorded_and_masked():
    f = make_blank_frame(crop_spec(n_cosmic=20, seed=8))
    assert 20 <= len(f.cosmics) <= 60
    rows, cols = zip(*f.cosmics)
    assert f.mask[rows, cols].all()
    assert f.mask.sum() == len(set(f.cosmics))
    assert np.all(f.data[rows, cols] - f.sky_model[rows, cols] > 200)
    g = make_blank_frame(crop_spec(n_cosmic=20, mask_cosmics=False, seed=8))
    assert not g.mask.any() and g.cosmics == f.cosmics


def test_determinism_and_seed_dependence():
    srcs = [SourceSpec("continuum", 200.0, 5.0, 8.0, drift=8.0),
            SourceSpec("line_blob", 450.0, 4.0, 10.0, y_line=300.0, fwhm_spec=5.0, cont_snr_opt=1.0)]
    a = make_injected_frame(crop_spec(mode="ab", dither=60.0, n_cosmic=5, seed=42), srcs)
    b = make_injected_frame(crop_spec(mode="ab", dither=60.0, n_cosmic=5, seed=42), srcs)
    c = make_injected_frame(crop_spec(mode="ab", dither=60.0, n_cosmic=5, seed=43), srcs)
    for name in ("data", "variance", "mask", "data_b", "variance_b", "mask_b"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert a.cosmics == b.cosmics
    assert not np.array_equal(a.data, c.data)
    assert not np.array_equal(a.data_b, c.data_b)
    # amplitudes are deterministic functions of the sky model, not of the noise
    assert a.sources[0]["amplitude"] == c.sources[0]["amplitude"]


def test_variance_from_model():
    src = SourceSpec("continuum", 300.0, 5.0, 10.0)
    f = make_injected_frame(crop_spec(variance_from="model", seed=9), [src])
    model = f.sources[0]["amplitude"] * source_model(src, f.shape)[0]
    np.testing.assert_allclose(f.variance, f.sky_model + model + RN ** 2, rtol=1e-12, atol=1e-9)


def test_to_findobj_input():
    from src.extraction.findobj_types import FindObjConfig, FindObjectsInput
    f = make_injected_frame(crop_spec(mode="ab", dither=60.0, seed=1),
                            [SourceSpec("continuum", 200.0, 5.0, 8.0)])
    inp = f.to_findobj_input()
    assert isinstance(inp, FindObjectsInput) and isinstance(inp.config, FindObjConfig)
    assert inp.mode == "ab" and inp.data_b is f.data_b and inp.variance_b is f.variance_b
    assert inp.geometry is f.geometry and inp.tilt is f.tilt and inp.readnoise == RN
    assert inp.header_dither_px == 60.0
    s = make_blank_frame(crop_spec(seed=1)).to_findobj_input()
    assert s.mode == "single" and s.data_b is None


# ---------------------------------------------------------------------------
# Real frame
# ---------------------------------------------------------------------------

def test_real_frame_injection_adds_electrons():
    from astropy.io import fits
    flat = fits.getdata(FLAT).astype(float)
    geom = SlitGeometry.from_flat(flat - np.median(flat[:, 2100:]))
    assert 430 < geom.col_min < 470 and 1660 < geom.col_max < 1700
    data, var, mask = load_real_frame(SCIENCE, geometry=geom)
    assert data.shape == (4096, 2148)
    np.testing.assert_allclose(var, np.clip(data, 0, None) + RN ** 2)
    # sky dominates in the slit, ~0 outside
    assert np.median(data[:, geom.col_min + 50:geom.col_max - 50]) > 50
    assert abs(np.median(data[:, 100:300])) < 20

    srcs = [SourceSpec("continuum", 700.0, 5.0, 20.0, drift=5.0),
            SourceSpec("line_blob", 1300.0, 4.0, 15.0, y_line=2000.0, fwhm_spec=5.0)]
    data0 = data.copy()
    f = inject_into_real(data, var, srcs, geom, seed=7, known_sources=[(880, 980)], mask=mask)
    assert f.tilt is None and f.known_sources == [(880, 980)] and f.seed == 7
    assert np.array_equal(data, data0)  # input not modified
    for rec, src in zip(f.sources, srcs):
        assert rec["cls"] == src.cls and rec["x0"] == src.x0 and rec["snr_opt"] == src.snr_opt
        assert rec["amplitude"] > 0 and rec["x_trace"].shape == (4096,)
        model = rec["amplitude"] * source_model(src, data.shape)[0]
        sel = model > 1e-4 * model.max()
        added = (f.data - data)[sel].sum()
        assert abs(added - model[sel].sum()) < 5 * np.sqrt(model[sel].sum())
        # variance increased by the expected source counts
        np.testing.assert_allclose((f.variance - var)[sel], model[sel], rtol=1e-9, atol=1e-9)
        # requested S/N_opt with the real variance as background
        assert abs(snr_opt(model, np.clip(var, RN ** 2, None)) / src.snr_opt - 1) < 0.02
    # nothing added far from the sources
    assert np.array_equal(f.data[:, 900:1000], data[:, 900:1000])
    # deterministic
    g = inject_into_real(data, var, srcs, geom, seed=7)
    np.testing.assert_array_equal(f.data, g.data)
