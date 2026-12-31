"""Bright stars = PSF-shaped with several saturated pixels, found in the image itself (004 US4, SC-004, FR-005, FR-008)."""

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import binary_dilation, gaussian_filter

from src.extraction.evidence import add_stars
from src.quality.bright_stars import find_bright_stars
from src.quality.field_image import PIXSCALE, FieldImage, load_images, load_legacy

LEVEL = 10.0


def _sky(seed, fwhm, trails, n=1000, beta=3.0):
    """Grid of saturated stars, normal stars and galaxies. ``trails``: core of a survey coadd (bleeding, empty ring, uneven)."""
    rng = np.random.default_rng(seed)
    image, truth = np.zeros((n, n)), []
    yy, xx = np.indices((n, n))
    alpha = fwhm / 2 / np.sqrt(2 ** (1 / beta) - 1)
    places = [(x + rng.uniform(-9, 9), y + rng.uniform(-9, 9)) for x in range(75, n - 70, 85) for y in range(75, n - 70, 85)]
    rng.shuffle(places)
    for i, (x, y) in enumerate(places):
        s = np.s_[int(y) - 60:int(y) + 61, int(x) - 60:int(x) + 61]
        dx, dy, n_sat, kind = xx[s] - x, yy[s] - y, 0, ("saturated", "star", "galaxy")[i % 3]
        if kind == "galaxy":
            q, angle, re, index = rng.uniform(.12, 1), rng.uniform(0, np.pi), 10 ** rng.uniform(.4, 1.3), rng.choice([.5, 1, 2, 4])
            u, v = dx * np.cos(angle) + dy * np.sin(angle), (dy * np.cos(angle) - dx * np.sin(angle)) / q
            p = np.exp(-(2 * index - 1 / 3) * (np.hypot(u, v) / re) ** (1 / index))
            p = gaussian_filter(p, fwhm / 2.355)
            p *= LEVEL * 10 ** rng.uniform(-1, .8) / p.max()
        else:
            peak = LEVEL * 10 ** (rng.uniform(.05, 3) if kind == "saturated" else rng.uniform(-1.5, -.02))
            p = peak * (1 + (dx ** 2 + dy ** 2) / alpha ** 2) ** -beta
            core = p > LEVEL
            n_sat, p = int(core.sum()), np.minimum(p, LEVEL)
            if trails and n_sat >= 4:
                core = binary_dilation(core, np.ones((1, 2 * max(1, int(rng.uniform(.2, 1) * np.sqrt(n_sat))) + 1)))
                ring = binary_dilation(core, iterations=2) & ~core
                p = np.where(core, LEVEL * rng.normal(1, .07, p.shape), np.where(ring, rng.normal(0, .05 * LEVEL, p.shape), p))
        image[s] += p
        truth.append((kind, x, y, n_sat))
    return image + rng.normal(0, .01, image.shape), truth


@pytest.mark.parametrize("trails", [False, True])
def test_saturated_stars_are_found_and_nothing_else(trails):
    found_of, wrong = [], []
    for fwhm in (3.5, 4.7, 6.5):
        image, truth = _sky(1, fwhm, trails)
        stars = find_bright_stars(image[None], ["r"])
        for kind, x, y, n_sat in truth:
            hit = any(np.hypot(s.x - x, s.y - y) < max(5, .5 * np.sqrt(n_sat / np.pi)) for s in stars)
            if kind == "saturated" and n_sat >= 4:
                found_of.append(hit)
            elif kind != "saturated" and hit:
                wrong.append((kind, fwhm))
    assert len(found_of) > 100
    assert np.mean(found_of) >= 0.95
    assert wrong == []


def _single(n_sat=True, size=1500, x=900, y=700):
    yy, xx = np.indices((size, size))
    rng = np.random.default_rng(4)
    image = np.zeros((size, size))
    for px, py in zip(rng.uniform(100, 1400, 12), rng.uniform(100, 600, 12)):
        image += 3 * (1 + ((xx - px) ** 2 + (yy - py) ** 2) / 4.6 ** 2) ** -3.0
    image += np.minimum((300 if n_sat else 8) * (1 + ((xx - x) ** 2 + (yy - y) ** 2) / 4.6 ** 2) ** -3.0, LEVEL)
    return image + rng.normal(0, .01, image.shape)


@pytest.mark.parametrize("source", ["legacy", "file", "no_wcs"])
def test_every_image_source(source, tmp_path):
    image, path = _single(), tmp_path / "sky.fits"
    wcs = WCS(naxis=2)
    wcs.wcs.ctype, wcs.wcs.crval, wcs.wcs.crpix = ["RA---TAN", "DEC--TAN"], [150.0, 2.0], [750.5, 750.5]
    wcs.wcs.cdelt = [-PIXSCALE / 3600, PIXSCALE / 3600]
    if source == "legacy":
        fits.writeto(path, np.array([image] * 4, "f4"))
        field = load_legacy(path, 150.0, 2.0)
    else:
        fits.writeto(path, image.astype("f4"), wcs.to_header() if source == "file" else None)
        field = load_images([path], pixscale=PIXSCALE)
    stars = find_bright_stars(field.cube, field.bands)
    assert len(stars) == 1 and np.hypot(stars[0].x - 900, stars[0].y - 700) < 2 and stars[0].n_flat >= 4


def _rows(n):
    return [dict(column=float(i), flags="beside_negative", not_checked="") for i in range(n)]


def test_flag_carries_distance_and_pixels_and_never_removes():
    field = FieldImage(_single()[None], ["r"], 150.0, 2.0, 1.0, [22.5], "file")
    stars = find_bright_stars(field.cube, field.bands)
    east, north = (749.5 - 900) * PIXSCALE, (700 - 749.5) * PIXSCALE           # east is left
    rows = _rows(3)
    add_stars(rows, [east + 5, east + 10.5, east + 12], [north] * 3, stars, field, 11.0)
    assert [("bright_star" in r["flags"]) for r in rows] == [True, True, False]
    assert rows[0]["star_distance"] == pytest.approx(5, abs=.4) and rows[0]["star_pixels"] >= 4
    assert all("beside_negative" in r["flags"] for r in rows)
    add_stars(rows, [0, 0, 0], [0, 0, 0], [], field, 11.0)                       # a new check replaces the old one
    assert not any("bright_star" in r["flags"] for r in rows)


def test_unsaturated_star_gives_no_flag():
    assert find_bright_stars(_single(n_sat=False)[None], ["r"]) == []


def test_without_image_it_says_not_checked():
    rows = _rows(2)
    add_stars(rows, (), (), None, None, 11.0)
    assert all(r["not_checked"] == "star" and "bright_star" not in r["flags"] for r in rows)
