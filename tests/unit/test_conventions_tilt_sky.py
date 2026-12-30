"""002 tasks T006, T011, T014: conventions, tilt model, sky model (physics validation)."""

import glob
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from src.conventions import SlitGeometry, WAVELENGTH_DECREASES_WITH_ROW, SPECTRAL_AXIS, SPATIAL_AXIS
from src.wavelength.tilt import TiltModel, fit_tilt_model
from src.extraction.skymodel import fit_global_sky, object_mask
from src.validation.injection import FrameSpec, SourceSpec, make_injected_frame, source_model

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_tests"
CROP = dict(shape=(1024, 700), col_min=50, col_max=649, row_offset=2400, smile_rows=8.0)


@pytest.fixture(scope="module")
def master_bias():
    return np.median([fits.getdata(f).astype(float) for f in sorted(glob.glob(str(DATA / "biases/*.fits")))], axis=0)


def test_axis_constants():
    assert SPECTRAL_AXIS == 0 and SPATIAL_AXIS == 1
    assert WAVELENGTH_DECREASES_WITH_ROW


def test_slit_geometry_from_real_flat(master_bias):
    flat = fits.getdata(DATA / "flats/flat.0026.fits").astype(float) - master_bias
    g = SlitGeometry.from_flat(flat)
    assert abs(g.col_min - 446) <= 3 and abs(g.col_max - 1682) <= 3
    assert g.shape == (4096, 2148)
    m = g.slit_mask()
    assert m[:, g.col_min - 1].all() and not m[:, g.col_min].any()


def _synthetic_arc(shape, tilt, rows, amp=5000.0, sig=1.5, seed=0):
    rng = np.random.default_rng(seed)
    t = tilt.tilt_image(shape)
    img = np.full(shape, 50.0)
    for r in rows:
        img += amp * np.exp(-0.5 * ((t - r) / sig) ** 2)
    return rng.poisson(img).astype(float)


def test_tilt_recovers_synthetic_smile():
    shape = (1024, 700)
    g = SlitGeometry(50, 649, *shape)
    true = TiltModel.parabolic(shape, g.center, g.length / 2, 8.0)
    arc = _synthetic_arc(shape, true, rows=np.arange(60, 1000, 45))
    fit = fit_tilt_model(arc, g, order_spat=3, order_spec=2, nlines=20, bin_cols=20)
    xs = np.linspace(g.col_min + 10, g.col_max - 10, 25)
    for y in (200, 500, 800):
        err = fit.delta(xs, y) - true.delta(xs, y)
        err -= err.mean()          # reference-column zero point is arbitrary at the 0.1-row level
        assert np.max(np.abs(err)) < 0.3


def test_tilt_from_real_arc_matches_sky_smile(master_bias):
    """Arc smile p2p 10-18 rows across the slit (research 002 §1), consistent with sky lines."""
    flat = fits.getdata(DATA / "flats/flat.0026.fits").astype(float) - master_bias
    g = SlitGeometry.from_flat(flat)
    arc = fits.getdata(DATA / "arcs/arc.0023.fits").astype(float) - master_bias
    m = fit_tilt_model(arc, g)
    xs = np.linspace(g.col_min, g.col_max, 50)
    p2p = np.ptp(m.delta(xs, 2623))
    assert 10.0 <= p2p <= 18.0
    assert m.rms < 0.7


def _chi(frame, sky):
    sl = slice(frame.geometry.col_min, frame.geometry.col_max + 1)
    return ((frame.data - sky) / np.sqrt(frame.variance))[:, sl]


def test_sky_model_noise_limited_with_tilt_and_not_without():
    fr = make_injected_frame(FrameSpec(seed=11, **CROP), [])
    sm = fit_global_sky(fr.data, fr.variance, fr.mask, fr.geometry, fr.tilt)
    chi = _chi(fr, sm.model)
    assert abs(chi.std() - 1.0) < 0.1
    tpl_rows = np.argsort(fr.sky_model[:, int(fr.geometry.center)])[-20:]
    assert chi[tpl_rows].std() < 1.3                  # bright, curved sky lines
    sm0 = fit_global_sky(fr.data, fr.variance, fr.mask, fr.geometry, None)
    assert _chi(fr, sm0.model).std() > 2.0             # research D7: row-parallel sky fails


def test_masked_source_not_absorbed_by_sky():
    """Same-noise comparison: sky fitted on frame+source vs the same blank frame, object masked."""
    src = SourceSpec("continuum", x0=300, fwhm=5, drift=0, snr_opt=40)
    fr = make_injected_frame(FrameSpec(seed=12, **CROP), [src])
    blank = make_injected_frame(FrameSpec(seed=12, **CROP), [])
    m = np.zeros(fr.data.shape, dtype=bool)
    m[:, 285:316] = True
    unit, _ = source_model(src, fr.data.shape)
    src_flux = fr.sources[0]["amplitude"] * unit[:, 285:316].sum()
    for illum in (False, True):
        s1 = fit_global_sky(fr.data, fr.variance, fr.mask | m, fr.geometry, fr.tilt, illum_columns=illum)
        s0 = fit_global_sky(blank.data, blank.variance, blank.mask | m, blank.geometry, blank.tilt,
                            illum_columns=illum)
        absorbed = (s1.model - s0.model)[:, 285:316].sum()
        assert abs(absorbed) < 0.02 * src_flux, (illum, absorbed / src_flux)


def test_ab_residual_sky_removes_sky_line_variability():
    fr = make_injected_frame(FrameSpec(seed=13, mode="ab", dither=60, sky_line_var=0.03, **CROP), [])
    D = fr.data - fr.data_b
    V = fr.variance + fr.variance_b
    sm = fit_global_sky(D, V, fr.mask | fr.mask_b, fr.geometry, fr.tilt)
    sl = slice(fr.geometry.col_min, fr.geometry.col_max + 1)
    chi = ((D - sm.model) / np.sqrt(V))[:, sl]
    raw = (D / np.sqrt(V))[:, sl]
    assert abs(chi.std() - 1.0) < 0.1
    assert raw.std() > chi.std()
