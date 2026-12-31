"""005: blue grism, centre slit and 2x2 binning. Synthetic arcs with known wavelengths; binned against unbinned searches."""

import numpy as np
import pytest
from numpy.polynomial import chebyshev as C

from src.conventions import SlitGeometry
from src.extraction.findobj_types import FindObjConfig
from src.extraction.joint_search import joint_search
from src.io.inventory import (arc_sets, check_setup, frame_kind, inventory, setup_name, setup_of, sort_night, target_name,
                              template_of)
from src.wavelength.arc import LAMP_LINES, MORE_LINES, correct_to_sky, fit_arc

HEAD = dict(DISPERSR="red", SLIT="2.0-low", CCDBIN1=1, CCDBIN2=1)
SETUPS = {"red low": (("Red", "2.0-low"), 9030.0, 4950.0, 1), "red centre": (("Red", "1.18-ctr"), 9622.0, 5505.0, 1),
          "blue": (("Blue", "0.86-high"), 7041.0, 4137.0, 1), "blue 2x2": (("Blue", "0.86-high"), 7040.5, 4137.5, 2)}


def wavelengths(top, bottom, n, bend=12.0):
    u = np.linspace(-1, 1, n)
    return top + (bottom - top) * (u + 1) / 2 + bend * (1 - u ** 2)


def lamp(lines, wave, binning, rng, height=4000.0):
    """Flat-topped lines of the 2 arcsec slit, 7 unbinned rows wide."""
    rows, out = np.arange(wave.size), rng.normal(0, 8.0, wave.size)
    fine = np.linspace(-0.5, 0.5, 11)
    for k, lam in enumerate(lines):
        if wave.min() < lam < wave.max():
            y = np.interp(-lam, -wave, rows)
            out += height * (0.3 + (k * 7 % 10) / 10) * np.mean([1 / (1 + (np.abs(rows + f - y) / (3.5 / binning)) ** 12) for f in fine], axis=0)
    return out


@pytest.mark.parametrize("name", ["red centre", "blue", "blue 2x2"])
def test_wavelengths_from_one_frame_per_lamp(name):
    (arm, template), top, bottom, binning = SETUPS[name]
    from src.wavelength.match import load_arc_template
    n, rng, specs = 4096 // binning, np.random.default_rng(3), {}
    # the true scale is the template's own, shifted by a few rows and bent slightly, as measured on real arcs
    t = load_arc_template("Ne", template, arm)[0][::-1]
    wave = np.interp((np.arange(n) + 0.5) * binning - 0.5 - 4, np.arange(t.size), t) + 1.5 * np.linspace(-1, 1, n) ** 2
    for k in ("Kr", "Ne", "Ar"):
        specs[(k,)] = lamp(LAMP_LINES[k] + MORE_LINES[k], wave, binning, rng)
    sol = fit_arc(specs, grating=template, arm=arm, bin_rows=binning, order=5)       # order: wavelength.poly_order
    inside = (wave > sol.calibrated_range[0]) & (wave < sol.calibrated_range[1])
    error = sol.wavelength(np.arange(n)) - wave
    assert np.abs(error[inside]).max() < (0.2 if binning == 1 else 0.3)
    assert sol.n_lines_identified >= 30


def test_wrong_template_is_refused():
    (arm, template), top, bottom, _ = SETUPS["blue"]
    rng = np.random.default_rng(5)
    noise = {(k,): rng.normal(0, 8, 4096) for k in ("Kr", "Ne", "Ar")}
    with pytest.raises(ValueError, match="does not match"):
        fit_arc(noise, grating=template, arm=arm)


def test_red_low_uses_only_the_lines_it_was_tested_with():
    assert not {round(x) for k in LAMP_LINES for x in LAMP_LINES[k]} & {round(x) for k in MORE_LINES for x in MORE_LINES[k]}
    assert template_of(HEAD) == ("Red", "2.0-low")


def test_setups_have_one_name_whatever_the_slit_is_called():
    for slit in ("2.05-high", "2.0-high"):
        h = dict(HEAD, DISPERSR="blue", SLIT=slit)
        assert setup_name(setup_of(h)) == "blue 2.05-high 1x1" and template_of(h) == ("Blue", "0.86-high")
        check_setup([h, dict(h, CCDBIN1=1)])
    check_setup([dict(HEAD, DISPERSR="blue", SLIT="2.05-high", CCDBIN1=2, CCDBIN2=2)])
    assert setup_of(dict(HEAD, SLIT="2.1-ctr")) == setup_of(dict(HEAD, SLIT="2.10-ctr"))
    for bad in (dict(HEAD, CCDBIN1=2, CCDBIN2=2), dict(HEAD, SLIT="0.86-high"), dict(HEAD, DISPERSR="blue", SLIT="1.18-ctr"),
                dict(HEAD, DISPERSR="blue", SLIT="2.05-high", CCDBIN1=2)):
        with pytest.raises(ValueError, match="not supported"):
            check_setup([bad])


def test_setups_are_not_mixed():
    with pytest.raises(ValueError, match="more than one set-up"):
        check_setup([HEAD, dict(HEAD, SLIT="2.10-ctr")])


def test_lamps_taken_one_at_a_time_form_sets():
    def a(minute, *lamps):
        return dict({k: "on" if k in lamps else "off" for k in ("NEON", "ARGON", "KRYPTON")}, EXPTIME=2.0,
                    **{"DATE-OBS": f"2026-01-01T03:{minute:02d}:00"})
    heads = [a(0, "KRYPTON"), a(1, "NEON"), a(2, "ARGON"), a(40, "NEON"), a(50, "KRYPTON"), a(51, "NEON"), a(52, "ARGON")]
    sets = arc_sets(heads)
    assert [sorted(s) for s in sets] == [[0, 1, 2], [4, 5, 6]]                # the lonely neon is not a set
    assert arc_sets([a(0, "KRYPTON"), a(5, "KRYPTON", "NEON", "ARGON")]) == [[1]]
    assert arc_sets([{}, {}]) == [[0], [1]]                                   # frames without lamp keywords: as before
    with pytest.raises(ValueError, match="complete set"):
        arc_sets([a(0, "KRYPTON"), a(1, "NEON")])


def test_target_follows_the_position():
    names = ["FIELDJ1000-0045", "FIELDJ1100+2820"]
    assert target_name("FIELDJ1000-0045", 165.23, 28.344, names) == "FIELDJ1100+2820"
    assert target_name("FIELDJ1000-0045", 150.31, -0.753, names) == "FIELDJ1000-0045"
    assert target_name("FIELDJ1000-0045", 195.3, 4.18, names) == "J1301+0410"
    assert target_name("M31 field", 195.3, 4.18, names) == "M31 field"        # a name without a position is kept


def test_long_frames_called_flat_are_science():
    off = dict(QUARTZ="off", NEON="off", ARGON="off", KRYPTON="off", DISPERSR="red", IMAGETYP="Flat")
    assert frame_kind(dict(off, EXPTIME=1800.0), "flat.0096.fits") == "science"
    assert frame_kind(dict(off, EXPTIME=240.0), "flat.0010.fits") == "flat_truss"
    assert frame_kind(dict(off, EXPTIME=1800.0, **{"BQTZ-TR": "on"}), "flat.0010.fits") == "flat_truss"


def test_pixel_sizes_are_converted_in_one_place():
    g1, g2 = SlitGeometry(450, 1680, 4096, 2048), SlitGeometry(225, 840, 2048, 1024, bin_x=2, bin_y=2)
    assert g1.px(75) == 75 and g1.rows(101) == 101 and g2.px(12.0) == 6.0 and g2.rows(16) == 8
    assert isinstance(g2.px(75), int) and g2.odd_px(151) % 2 == 1 and g1.odd_px(151) == 151
    assert g2.plate_scale == pytest.approx(2 * g1.plate_scale)
    c1, c2 = FindObjConfig.from_dict({}), FindObjConfig.from_dict({}).binned(2, 2)
    assert c2.findobj["find_fwhm"] == [f / 2 for f in c1.findobj["find_fwhm"]]
    assert c2.findobj["max_drift"] == c1.findobj["max_drift"] / 2 and c2.findobj["snr_thresh"] == c1.findobj["snr_thresh"]
    assert c1.binned(1, 1).to_dict() == c1.to_dict()


def test_binning_does_not_change_the_joint_search():
    rng, n, m = np.random.default_rng(11), 4096, 1300
    u = np.linspace(-1, 1, n)[:, None]
    x, model, wanted = np.arange(m)[None, :], np.zeros((n, m)), (200.0, 420.0, 640.0, 900.0, 1130.0)
    for x0, snr in zip(wanted, (25, 30, 40, 60, 30)):
        s = np.exp(-0.5 * ((x - x0 - 8.5 * u - 2 * (1 - u ** 2)) / 2.4) ** 2)
        model += s * snr / np.sqrt((s ** 2 / 100.0).sum())
    sky = np.full((n, m), 100.0)
    data = model + rng.normal(0, 10, (n, m))
    full = joint_search(data, sky, sky, np.zeros((n, m), bool), SlitGeometry(0, m - 1, n, m))

    def b(a):
        return a.reshape(n // 2, 2, m // 2, 2).sum(axis=(1, 3))
    half = joint_search(b(data), b(sky), b(sky), np.zeros((n // 2, m // 2), bool),
                        SlitGeometry(0, m // 2 - 1, n // 2, m // 2, bin_x=2, bin_y=2))
    z1 = [full.z_at(w + 2) for w in wanted]
    z2 = [half.z_at((w + 2) / 2, 3) for w in wanted]
    assert min(z1) > 5 and min(z2) > 5
    np.testing.assert_allclose(z1, z2, rtol=0.2)
    assert abs(len(full.detections) - len(half.detections)) <= 3


def test_too_few_sky_lines_give_a_constant_and_none_is_said():
    (arm, template), top, bottom, _ = SETUPS["blue"]
    from src.wavelength.match import load_arc_template
    rng = np.random.default_rng(2)
    wave = load_arc_template("Ne", template, arm)[0][::-1]
    specs = {(k,): lamp(LAMP_LINES[k] + MORE_LINES[k], wave, 1, rng) for k in ("Kr", "Ne", "Ar")}
    sol = fit_arc(specs, grating=template, arm=arm)
    before = C.chebval(0.0, sol.coefficients)
    correct_to_sky(lamp([5577.338, 6300.304], wave - 0.8, 1, rng, 600.0), sol)
    assert sol.sky_order == 0 and C.chebval(0.0, sol.coefficients) - before == pytest.approx(-0.8, abs=0.1)
    sol2 = fit_arc(specs, grating=template, arm=arm)
    correct_to_sky(rng.normal(0, 5, wave.size), sol2)
    assert sol2.sky_order == -1


def test_a_flat_that_is_far_more_saturated_is_left_out():
    from src.calibration.detector import usable_flats
    flats = [np.full((40, 60), 1000.0) for _ in range(4)]
    flats[2][:30] = 250000.0
    assert list(usable_flats(flats, saturation=235000.0)) == [True, True, False, True]
    assert usable_flats(flats[2:3], saturation=235000.0).all()               # the only flat is kept
