"""Master bias of a night: levels drift between frames, and some frames contain lamp light."""

import numpy as np
import pytest
from astropy.io import fits

from src.calibration.detector import combine_bias, subtract_bias

HEADER = fits.Header(dict(DSEC11="[1:100,1:80]", BSEC11="[201:250,1:80]", DSEC12="[101:200,1:80]", BSEC12="[251:300,1:80]"))


def frames(n, rng, levels=None, noise=10.0):
    pattern = np.zeros((80, 300))
    pattern[:, 40] = 25.0
    levels = np.linspace(0, 60, n) if levels is None else levels
    return pattern, [3300 + q + pattern + rng.normal(0, noise, pattern.shape) for q in levels]


def test_noise_falls_with_the_number_of_frames_although_the_level_drifts():
    pattern, stack = frames(16, np.random.default_rng(1))
    master, used = combine_bias(stack, [HEADER] * 16)
    residual = (master - pattern)[:, :200]
    assert used.all() and residual.std() < 1.25 * 10 / np.sqrt(16)
    assert np.median(master[:, 40]) - np.median(master[:, 39]) == pytest.approx(25, abs=2)
    assert abs(np.median(subtract_bias(stack[3], master, HEADER))) < 1.5


def test_frames_with_lamp_light_are_left_out():
    _, stack = frames(9, np.random.default_rng(2), levels=np.zeros(9))
    for k in (0, 1, 2, 3):
        stack[k][:, :200] += 10.0                                       # light falls on the pixels, not on the overscan
    _, used = combine_bias(stack, [HEADER] * 9)
    assert list(np.flatnonzero(~used)) == [0, 1, 2, 3]


def test_a_cosmic_ray_does_not_survive():
    _, stack = frames(5, np.random.default_rng(3))
    stack[2][30, 30] += 5000
    master, _ = combine_bias(stack, [HEADER] * 5)
    assert abs(master[30, 30] - np.median(master)) < 40


def test_frames_without_overscan_keywords():
    _, stack = frames(4, np.random.default_rng(4), levels=np.zeros(4))
    master, used = combine_bias(stack, [None] * 4)
    assert used.all() and np.median(master) == pytest.approx(3300, abs=1)


def test_a_warm_detector_is_noticed_and_its_noise_measured():
    from src.calibration.detector import dark_noise
    from src.conventions import SlitGeometry
    rng, geometry = np.random.default_rng(6), SlitGeometry(500, 1500, 400, 2048)
    cold = rng.normal(100, np.sqrt(100 / 0.6 + (6.3 / 0.6) ** 2), (400, 2048))
    level, measured, expected = dark_noise(cold, geometry, gain=0.6, readnoise=6.3)
    assert level == pytest.approx(100, abs=2) and measured == pytest.approx(expected, rel=0.05)
    warm = 2500 + rng.normal(0, 270, (400, 2048))                                # fixed pattern, far above photon noise
    level, measured, expected = dark_noise(warm, geometry, gain=0.6, readnoise=6.3)
    assert measured == pytest.approx(270 * 0.6, rel=0.05) and measured > 3 * expected
