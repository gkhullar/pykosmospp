"""003 US3: every kind of image leads to the same slit placement, and nothing is sent without being asked."""

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates

from src.quality import slit_identify as si
from src.quality.field_image import LEGACY_SOFTENING, PIXSCALE, SIZE, field_centre, load_field_image, load_images
from tests.unit.test_slit_identify import observe, star_field

RA, DEC, PA, OFFSET, SCALE = 150.0, 2.0, 27.0, -4.0, 0.259
COLS = np.arange(465, 1465)
HEADER = {"FIELDRA": "10:00:00.0", "FIELDDEC": "+02:00:00.0"}      # = RA, DEC


def wcs(pixscale, shape, rotation=0.0):
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ["RA---TAN", "DEC--TAN"], [RA, DEC], [(shape[1] + 1) / 2, (shape[0] + 1) / 2]
    c, s, p = np.cos(np.radians(rotation)), np.sin(np.radians(rotation)), pixscale / 3600
    w.wcs.cd = [[-p * c, p * s], [p * s, p * c]]
    return w


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    """One sky as cube, rotated 0.3-arcsec frame, single-band directory and frame without WCS; plus its slit profile."""
    root = tmp_path_factory.mktemp("images")
    sky = star_field(1, n=SIZE)
    up = wcs(PIXSCALE, sky.shape).to_header()
    up["BANDS"] = "gr"
    fits.writeto(root / "cube.fits", np.array([0.5 * sky, sky]).astype("f4"), up)

    w = wcs(0.3, (1500, 1500), rotation=35.0)
    j, i = np.indices((1500, 1500), dtype=float)
    x, y = wcs(PIXSCALE, sky.shape).all_world2pix(*w.all_pix2world(i, j, 0), 0)
    own = map_coordinates(sky, [y, x], order=1) * (0.3 / PIXSCALE) ** 2
    rng = np.random.default_rng(5)
    head = w.to_header()
    head["FILTER"], head["MAGZERO"] = "SDSS r", 22.5
    fits.writeto(root / "own.fits", (own + 100 + rng.normal(0, 0.003, own.shape)).astype("f4"), head)

    (root / "many").mkdir()
    for band, gain in (("g", 0.5), ("r", 1.0)):
        head["FILTER"] = band
        fits.writeto(root / "many" / f"{band}.fits", (gain * own + 100).astype("f4"), head)
    (root / "many" / "notes.txt").write_text("not an image")
    fits.writeto(root / "plain.fits", (sky + 7).astype("f4"))
    profile, start = observe(sky, PA, OFFSET, SCALE, 1)
    return root, profile, si.SlitSolution(PA, OFFSET, SCALE, 1, start, 465, 1, 0, RA, DEC)


def match(field, profile):
    return si.match_slit(profile, COLS, field.match_plane, field.pixscale, ra0=field.ra0, dec0=field.dec0,
                         softening=LEGACY_SOFTENING)


@pytest.mark.parametrize("source,path", [("file", "cube.fits"), ("file", "own.fits"), ("directory", "many")])
def test_every_image_with_wcs_gives_the_same_placement(night, source, path):
    root, profile, truth = night
    field = load_field_image({"image_source": source, "image_path": str(root / path)}, HEADER, root / "cache")
    sol = match(field, profile)
    assert sol.secure and abs(sol.pa - PA) < 0.5
    for column in (500, 965, 1430):
        ra, dec = sol.sky(column)
        e, n = truth.offsets(column)
        assert abs((ra - RA) * 3600 * np.cos(np.radians(DEC)) - e) < 1 and abs((dec - DEC) * 3600 - n) < 1
    assert not (root / "cache").exists()


def test_bands_zeropoint_and_flux_survive_the_regrid(night):
    root, _, _ = night
    a = load_images([root / "cube.fits"], ra=RA, dec=DEC)
    b = load_images(sorted((root / "many").glob("*.fits")), ra=RA, dec=DEC)
    assert a.bands == b.bands == ["g", "r"] and b.zeropoints == [22.5, 22.5]
    c = slice(SIZE // 2 - 300, SIZE // 2 + 300)
    x, y = (f.cube[1][c, c].reshape(30, 20, 30, 20).sum(axis=(1, 3)).ravel() for f in (a, b))
    assert np.polyfit(x, y, 1)[0] == pytest.approx(1, abs=0.03)       # slope: free of the sky level


def test_image_without_wcs_matches_but_gives_no_sky_position(night):
    root, profile, _ = night
    settings = {"image_source": "file", "image_path": str(root / "plain.fits")}
    with pytest.raises(ValueError):                                   # the scale must come from the user
        load_field_image(settings, HEADER, root)
    field = load_field_image({**settings, "image_pixscale": PIXSCALE}, HEADER, root)
    sol = match(field, profile)
    assert sol.secure and abs(sol.pa - PA) < 0.5
    assert not field.has_sky and not np.isfinite(sol.sky(965)[0])


def test_only_legacy_uses_the_network(night, monkeypatch, tmp_path):
    root, _, _ = night
    asked = []

    def fetch(ra, dec, cache, layer):
        asked.append((round(ra, 6), round(dec, 6), layer))
        return root / "cube.fits"

    monkeypatch.setattr(si, "fetch_legacy_cutout", fetch)
    for settings in ({}, {"image_source": "none"}, {"image_source": None}):
        assert load_field_image(settings, HEADER, tmp_path) is None
    load_field_image({"image_source": "file", "image_path": str(root / "cube.fits")}, HEADER, tmp_path)
    assert asked == []
    load_field_image({"image_source": "legacy"}, HEADER, tmp_path)
    assert asked == [(RA, DEC, "ls-dr10")]


@pytest.mark.parametrize("settings", [{"image_source": "sdss"}, {"image_source": "file"}, {"image_source": "legacy"},
                                      {"image_source": "file", "image_path": "/nowhere.fits"},
                                      {"image_source": "directory", "image_path": "/nowhere"}])
def test_bad_settings_are_named(settings, tmp_path):
    with pytest.raises(ValueError):
        load_field_image(settings, {}, tmp_path)


def test_field_centre_prefers_the_settings():
    assert field_centre({"ra": 1.0, "dec": -2.0}, HEADER) == (1.0, -2.0)
    assert field_centre({}, HEADER) == pytest.approx((RA, DEC))
    assert field_centre({}, {}) == (None, None)


def test_northern_survey_images_have_three_bands(tmp_path):
    from src.quality.field_image import load_legacy
    header = fits.Header(dict(BANDS="grz"))
    fits.writeto(tmp_path / "n.fits", np.ones((3, 20, 20), "f4"), header)
    assert load_legacy(tmp_path / "n.fits", RA, DEC).bands == ["g", "r", "z"]      # 'griz' was asked for
    fits.writeto(tmp_path / "x.fits", np.ones((3, 20, 20), "f4"))
    with pytest.raises(ValueError, match="planes"):
        load_legacy(tmp_path / "x.fits", RA, DEC)


def test_slit_is_matched_when_nothing_was_extracted(night, tmp_path):
    """The review page must show the sky exactly when the observer has to look for the object."""
    root, profile, _ = night
    rows, grid = 4096, np.arange(2048)
    sky = np.where((grid >= COLS[0] - 15) & (grid <= COLS[-1] + 15), 100.0, 0.0)
    frame = np.array([np.interp(grid - 17 * (r / (rows - 1) - 0.5), COLS, profile, left=0, right=0) for r in range(rows)])
    (tmp_path / "reduced_2d").mkdir()
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(frame.astype("f4"), name="SKYSUB"),
                  fits.ImageHDU(np.zeros(frame.shape, "u1"), name="MASK"),
                  fits.ImageHDU(np.tile(sky, (rows, 1)).astype("f4"), name="SKY")]).writeto(tmp_path / "reduced_2d" / "science.0001_skysub.fits")
    field = load_field_image({"image_source": "file", "image_path": str(root / "cube.fits")}, HEADER, tmp_path)
    solution = si.match_frame(tmp_path, "science.0001", field)
    assert solution.secure and abs(solution.pa - PA) < 1


def test_gaps_of_one_survey_layer_are_filled_from_the_other(monkeypatch, tmp_path):
    """008: a strip without z data made galaxies green."""
    full = np.arange(3 * 20 * 20, dtype="f4").reshape(3, 20, 20) + 1
    gap = full.copy()
    gap[2, 5:8] = 0
    fits.writeto(tmp_path / "new.fits", gap, fits.Header(dict(BANDS="grz")))
    fits.writeto(tmp_path / "old.fits", 2 * full, fits.Header(dict(BANDS="grz")))
    asked = []
    monkeypatch.setattr(si, "fetch_legacy_cutout", lambda ra, dec, cache, layer: asked.append(layer) or tmp_path / ("old.fits" if layer == "ls-dr9" else "new.fits"))
    out = load_field_image({"image_source": "legacy"}, HEADER, tmp_path).cube
    assert asked == ["ls-dr10", "ls-dr9"]
    # the whole band is replaced: the survey image is also wrong for several pixels beside a gap
    assert np.array_equal(out[2], 2 * full[2]) and np.array_equal(out[:2], full[:2])
