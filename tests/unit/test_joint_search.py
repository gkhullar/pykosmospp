"""003 US1, SC-003: injection-recovery of the joint search on synthetic frames with a KOSMOS-like column pattern."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from src.extraction.joint_search import joint_search
from src.extraction.skymodel import fit_global_sky
from src.validation.injection import FrameSpec, SourceSpec, make_injected_frame

ROWS, COLS = 1024, 1240
CROP = dict(shape=(ROWS, COLS), col_min=20, col_max=1219, row_offset=2400, smile_rows=8.0)
PLACES = (130, 260, 540, 700, 880, 1080)


def column_pattern(variance, seed, strength=1.0):
    """Structure along columns that changes slowly with wavelength.

    With strength 1, channels scatter 1.4 times more than photon noise, as measured in science.0025 and 0028.
    """
    rng, pattern = np.random.default_rng(seed), 0
    for weight, length in ((0.6, None), (0.55, 256), (0.6, 60)):
        f = gaussian_filter1d(rng.normal(size=(1 if length is None else ROWS, COLS)), 2.0, axis=1)
        if length:
            f = gaussian_filter1d(f, length, axis=0, mode="wrap")
        pattern = pattern + weight * f / f.std()
    return strength * pattern * np.sqrt(np.median(variance[:, 20:1220], axis=1) / 24)[:, None]


def search(seed, snr, strength=1.0, reference=True, **kw):
    """One frame: a bright object at column 400 and, if ``snr`` > 0, six faint ones that drift like it."""
    sources = [SourceSpec("continuum", x0=400, fwhm=5, drift=8, snr_opt=150)]
    sources += [SourceSpec("continuum", x0=x, fwhm=6, drift=8, snr_opt=snr) for x in PLACES if snr]
    fr = make_injected_frame(FrameSpec(seed=700 + seed, **CROP), sources)
    data = fr.data + column_pattern(fr.variance, 900 + seed, strength)
    track = np.asarray(fr.sources[0]["x_trace"], float)
    near = np.abs(np.arange(COLS)[None] - track[:, None]) < 15
    sky = fit_global_sky(data, fr.variance, near, fr.geometry, fr.tilt, illum_columns=False).model
    return joint_search(data - sky, sky, fr.variance, fr.mask, fr.geometry, bright_tracks=[track],
                        reference=track if reference else None, **kw)


def listed(result, x):
    return any(abs(d.x_mid - x) <= 6 for d in result.detections)


@pytest.fixture(scope="module")
def frames():
    return [search(seed, 30.0) for seed in range(3)]


def test_faint_curved_sources_are_listed(frames):
    found = sum(listed(r, x) for r in frames for x in PLACES)
    assert found / (len(frames) * len(PLACES)) >= 0.9


def test_frame_without_faint_sources_has_almost_no_candidates():
    for seed in range(2):
        assert len(search(seed, 0.0).detections) <= 2


def test_track_width_and_masking(frames):
    for r in frames:
        assert not any(abs(d.x_mid - 400) <= 15 for d in r.detections)      # the bright object is not searched
        for d in r.detections:
            if min(abs(d.x_mid - x) for x in PLACES) <= 2 and d.z > 12:
                assert d.track.shape == (ROWS,) and abs(d.track[ROWS // 2] - d.x_mid) < 1
                assert 8 <= abs(d.track[-1] - d.track[0]) <= 24             # true drift 16 px
        assert np.isfinite(r.z_at(400))                                     # but its strength can still be read


def test_negative_peaks_are_counted(frames):
    for r in frames:
        for d in r.detections:
            assert d.n_negative == r.n_negative(d.z) == (r.negative_peaks >= d.z).sum()


def test_result_is_deterministic(frames):
    again = search(0, 30.0)
    assert [(d.x_mid, d.z) for d in again.detections] == [(d.x_mid, d.z) for d in frames[0].detections]
    assert np.array_equal(again.z, frames[0].z, equal_nan=True)


def test_works_without_a_bright_trace():
    r = search(1, 40.0, reference=False, default_drift=16.0)
    assert r.reference == "straight drift" and sum(listed(r, x) for x in PLACES) >= 5


def test_too_few_free_columns_is_reported():
    tracks = [np.full(ROWS, float(x)) for x in range(20, 1220, 40)]
    fr = make_injected_frame(FrameSpec(seed=1, **CROP), [])
    with pytest.raises(ValueError, match="free columns"):
        joint_search(fr.data, fr.data, fr.variance, fr.mask, fr.geometry, bright_tracks=tracks)
