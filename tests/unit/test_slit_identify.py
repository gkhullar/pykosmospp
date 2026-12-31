"""Slit identification, deblending and coaddition, on synthetic data with known truth."""
import io
import urllib.error

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from src import cli
from src.extraction.deblend import coadd, extract_joint, fit_blend, stacked_profile
from src.quality import slit_identify as si

PIX = 0.262


def star_field(seed, n=1300, count=2500):
    """Random field of point sources, peaks 1-100 times the image softening (sparse if count is small)."""
    rng = np.random.default_rng(seed)
    im = np.zeros((n, n))
    im[rng.integers(5, n - 5, count), rng.integers(5, n - 5, count)] = 10 ** rng.uniform(0, 2, count)
    return gaussian_filter(im, 2.0) * (2 * np.pi * 2.0 ** 2) * 0.02 + rng.normal(0, 0.003, (n, n))


def observe(image, pa, offset, scale, direction, seed=0, size=1000, start=None):
    """Noisy detector profile of a slit at a known placement; first column at ``start``."""
    s, p = si.image_slit_profiles(image, PIX, pa, np.array([offset]))
    start = -direction * size * scale / 2 if start is None else start
    prof = np.interp(start + direction * np.arange(size) * scale, s, p[0])
    return prof + np.random.default_rng(seed).normal(0, 0.02, size), start


@pytest.mark.parametrize("pa,offset,scale,direction", [(27.0, -4.0, 0.259, 1), (101.5, 6.5, 0.257, -1)])
def test_match_slit_recovers_known_placement(pa, offset, scale, direction):
    im = star_field(1)
    prof, start = observe(im, pa, offset, scale, direction)
    cols = np.arange(465, 1465)
    sol = si.match_slit(prof, cols, im, PIX, ra0=150.0, dec0=30.0)
    assert sol.secure
    truth = si.SlitSolution(pa, offset, scale, direction, start, 465, 1, 0, 150.0, 30.0)
    for col in (500, 965, 1430):
        assert np.hypot(*(np.array(sol.offsets(col)) - truth.offsets(col))) < 1.0  # arcsec
    ra, dec = sol.sky(965)
    e, n = truth.offsets(965)
    assert abs((ra - 150.0) * 3600 * np.cos(np.radians(30.0)) - e) < 1.0
    assert abs((dec - 30.0) * 3600 - n) < 1.0


@pytest.mark.parametrize("pa,direction", [(117.0, 1), (75.0, -1)])
def test_known_slit_angle_is_kept_when_the_light_cannot_decide(pa, direction):
    """A faint field fits many placements; with the header angle the slit may only shift, not turn or flip."""
    im = star_field(4, count=150)
    scale, zero = 0.259, 1030                     # column of the image centre
    prof, start = observe(im, pa, 1.0, scale, direction, start=-direction * (zero - 465) * 0.259)
    prof = prof + np.random.default_rng(5).normal(0, 0.4, prof.size)
    cols, slit_pa = np.arange(465, 1465), pa if direction > 0 else pa + 180
    sol = si.match_slit(prof, cols, im, PIX, slit_pa=slit_pa)
    assert abs(sol.pa - pa) <= 1.0 and sol.direction == direction and sol.from_header
    s = np.array(sol.offsets(np.array([1008.0])))
    assert np.hypot(*s[:, 0]) < 30                # the pointing stays near the middle of the slit


def test_slit_angle_from_the_header():
    assert si.header_slit_pa({"OBJANGLE": 27.0}) == 117.0
    assert si.header_slit_pa({"OBJANGLE": -15.0}) == 75.0
    assert si.header_slit_pa({}) is None


def test_match_slit_wrong_field_is_not_secure():
    prof, _ = observe(star_field(1), 27.0, -4.0, 0.259, 1)
    for seed in (2, 3):
        assert not si.match_slit(prof, np.arange(1000), star_field(seed), PIX).secure


def test_match_slit_with_too_few_objects_is_not_secure():
    """One or two objects on the slit fit many placements; the match must say so."""
    im = star_field(4, count=150)
    prof, _ = observe(im, 27.0, -4.0, 0.259, 1)
    assert not si.match_slit(prof, np.arange(1000), im, PIX).secure


def test_fetch_retries_when_throttled_then_uses_cache(tmp_path, monkeypatch):
    calls, waits = [], []

    def urlopen(url, timeout):
        calls.append(url)
        if len(calls) < 3:
            raise urllib.error.HTTPError(url, 429, "slow down", {}, None)
        return io.BytesIO(b"SIMPLE  = T")

    monkeypatch.setattr(si.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(si.time, "sleep", waits.append)
    first = si.fetch_legacy_cutout(150.0, 2.0, tmp_path)
    assert len(calls) == 3 and waits == [15.0, 30.0]
    assert si.fetch_legacy_cutout(150.0, 2.0, tmp_path) == first
    assert len(calls) == 3


def test_fetch_rejects_error_page(tmp_path, monkeypatch):
    monkeypatch.setattr(si.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"<html>error</html>"))
    with pytest.raises(ValueError):
        si.fetch_legacy_cutout(150.0, 2.0, tmp_path)
    assert not list(tmp_path.iterdir())


def blend(seed, fluxes=(400.0, 60.0, 120.0), offsets=(0.0, -26.5, -38.6), rows=600):
    """Bright trace with two fainter neighbours: 12 px (~2 FWHM) apart, tilted, Gaussian sigma 2.5."""
    rng = np.random.default_rng(seed)
    track = 100 + 0.01 * np.arange(rows)
    x = np.arange(180)
    model = sum(f * np.exp(-0.5 * ((x - track[:, None] - o) / 2.5) ** 2) / (2.5 * np.sqrt(2 * np.pi))
                for f, o in zip(fluxes, offsets))
    var = 25.0 + model
    return rng.normal(model, np.sqrt(var)), var, np.zeros(model.shape, bool), track


def test_joint_extraction_recovers_faint_neighbour():
    d, v, m, track = blend(0)
    off = np.arange(-55, 30)
    prof, err = stacked_profile(d, v, m, track, off)
    comps = fit_blend(off, prof, err, [0, -25, -40])
    assert np.allclose([c["offset"] for c in comps], [0, -26.5, -38.6], atol=0.4)
    flux, error = extract_joint(d, v, m, track, comps)
    for f, e, truth in zip(flux, error, (400.0, 60.0, 120.0)):
        assert abs(f.mean() / truth - 1) < 0.08
        assert 0.85 < np.std(f) / np.median(e) < 1.15


def test_joint_extraction_of_absent_neighbour_is_zero():
    d, v, m, track = blend(1, fluxes=(400.0, 0.0, 120.0))
    gauss = lambda o: dict(offset=o, profile=lambda x: np.exp(-0.5 * (x / 2.5) ** 2))
    flux, error = extract_joint(d, v, m, track, [gauss(0.0), gauss(-26.5), gauss(-38.6)])
    assert abs(flux[1].mean()) < 4 * np.median(error[1]) / np.sqrt(flux.shape[1])


def test_coadd_scale_is_unbiased_for_noisy_spectra():
    rng = np.random.default_rng(3)
    w, n = np.arange(3000.0), 3000
    a, b = rng.normal(10, 10, n), rng.normal(5, 10, n)   # S/N 1 and 0.5, second at half the flux
    flux, err, scale = coadd(w, [(w, a, np.full(n, 10.0)), (w, b, np.full(n, 10.0))])
    assert scale[0] == 1 and abs(scale[1] / 2.0 - 1) < 0.15
    assert abs(np.nanmean(flux) / 10 - 1) < 0.1
    assert abs(np.nanstd(flux) / np.nanmedian(err) - 1) < 0.1


def test_coadd_removes_single_frame_spike():
    w = np.arange(500.0)
    a, b, e = np.full(500, 10.0), np.full(500, 10.0), np.ones(500)
    b[250] = 500.0
    flux, _, _ = coadd(w, [(w, a, e), (w, b, e)], scale=False)
    assert abs(flux[250] - 10) < 1e-6


def test_cli_subcommands_are_dispatched(monkeypatch, tmp_path):
    """``calibrate`` used to be parsed as the input directory."""
    seen = {}
    monkeypatch.setattr(cli, "cmd_calibrate", lambda a: seen.setdefault("calibrate", a) and 0)
    monkeypatch.setattr(cli, "cmd_identify", lambda a: seen.setdefault("identify", a) and 0)
    cli.main(["calibrate", str(tmp_path), "--output-dir", "x"])
    cli.main(["identify", str(tmp_path), "--frame", "science.0001", "--ra", "150", "--dec", "-2.5"])
    assert seen["calibrate"].input_dir == tmp_path
    assert (seen["identify"].frame, seen["identify"].dec) == ("science.0001", -2.5)


def test_identify_reports_missing_products(tmp_path):
    assert cli.main(["identify", str(tmp_path), "--frame", "nothing", "--ra", "1", "--dec", "1"]) == cli.EXIT_INVALID_INPUT
