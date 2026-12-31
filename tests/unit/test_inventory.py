"""004 T003/T004: what each raw frame is, from headers, and which set-ups may be reduced."""

import numpy as np
import pytest
from astropy.io import fits

from src import cli
from src.io.inventory import check_setup, frame_kind, inventory, read_header, sort_night
from src.io.organize import discover_fits_files

LAMPS = ("QUARTZ", "NEON", "ARGON", "KRYPTON")


def write(path, time, kind="Object", lamps="", disperser="red", slit="2.0-low", binning=1, exptime=600.0, ra="10:00:00",
          dec="20:00:00", name="A", nan_card=False, cut=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    h = fits.Header(dict(INSTRUME="kosmos", IMAGETYP=kind, DISPERSR=disperser, SLIT=slit, CCDBIN1=binning, CCDBIN2=binning,
                         EXPTIME=exptime, OBJNAME=name, RA=ra, DEC=dec, AIRMASS=1.2))
    h["DATE-OBS"] = f"2025-01-02T{time}"
    for k in LAMPS:
        h[k] = k[0] in lamps
    fits.writeto(path, np.zeros((40, 30), "u2"), h, overwrite=True)
    raw = path.read_bytes()
    if nan_card:                               # some KOSMOS frames carry 'CD1_1 = +NAN', which is not valid FITS
        raw = raw.replace(b"AIRMASS =                  1.2", b"CD1_1   = +NAN                ")
    path.write_bytes(raw[:3000] if cut else raw)
    return path


@pytest.mark.parametrize("header, name, kind", [
    (dict(IMAGETYP="Bias", EXPTIME=0, NEON=True), "bias.0001.fits", "bias"),
    (dict(IMAGETYP="Flat", EXPTIME=10, QUARTZ=True, DISPERSR="red"), "flat.0001.fits", "flat"),
    (dict(IMAGETYP="Comp", EXPTIME=5, NEON=True, DISPERSR="red"), "flat.0001.fits", "arc"),          # name says flat
    (dict(IMAGETYP="Flat", EXPTIME=1, QUARTZ=True, DISPERSR="red"), "arc.0001.fits", "flat"),        # wrong lamp
    (dict(IMAGETYP="Flat", EXPTIME=1800, NEON=False, DISPERSR="red"), "science.0001.fits", "science"),   # type not reset
    (dict(IMAGETYP="Flat", EXPTIME=60, NEON=False, DISPERSR="red"), "flat.0001.fits", "flat_truss"),
    (dict(IMAGETYP="Comp", EXPTIME=60, NEON=False, DISPERSR="red"), "arc.0001.fits", "arc_truss"),
    (dict(IMAGETYP="Object", EXPTIME=30, DISPERSR="empty1"), "science.0001.fits", "image"),
    (dict(IMAGETYP="Flat", EXPTIME=20, NEON=False, DISPERSR="red"), "slitview.0001.fits", "other"),
    (dict(IMAGETYP="Object", EXPTIME=600, DISPERSR="red"), "science.0001.fits", "science"),
])
def test_frame_kind(header, name, kind):
    assert frame_kind(header, name) == kind


@pytest.fixture
def night(tmp_path):
    root = tmp_path / "raw"
    for i in range(4):
        write(root / f"bias.000{i}.fits", f"01:0{i}:00", "Bias", exptime=0, disperser="blue", slit="1.18-ctr")
    write(root / "bias.0009.fits", "01:09:00", "Bias", exptime=0, binning=2)
    write(root / "flat.0010.fits", "02:00:00", "Flat", "Q")
    write(root / "arc.0011.fits", "02:01:00", "Comp", "NAK")
    write(root / "arc.0012.fits", "02:02:00", "Comp", "N")
    write(root / "arc.0013.fits", "02:03:00", "Flat", "Q", exptime=1)
    write(root / "science.0014.fits", "03:00:00", "Flat", nan_card=True)
    write(root / "science.0015.fits", "04:00:00", ra="12:00:00")              # name not changed after slewing
    write(root / "science.0016.fits", "05:00:00", disperser="blue", slit="1.18-low")
    write(root / "copy" / "science.0014.fits", "03:00:00", "Flat")            # the same exposure twice
    write(root / "science.0017.fits", "06:00:00", cut=True)
    return root


def test_inventory_reads_bad_headers_and_ignores_copies(night):
    t = inventory(night)
    assert len(t) == 13 and sum(t["name"] == "science.0014.fits") == 1
    assert list(t["file"][(t["kind"] == "science") & t["usable"]]) == [str(night / f"science.00{n}.fits") for n in (14, 15, 16)]
    assert [bool(x) for x in t["usable"][t["name"] == "science.0017.fits"]] == [False]
    assert read_header(night / "science.0014.fits")["OBJNAME"] == "A"


def test_a_name_that_was_not_changed_is_reported(night):
    t = inventory(night)
    row = t[t["name"] == "science.0015.fits"][0]
    assert "name" in row["note"] and "name" not in t[t["name"] == "science.0014.fits"][0]["note"]


def test_a_night_is_sorted_by_setup_with_all_its_biases(night, tmp_path):
    folders = sort_night(inventory(night), tmp_path / "sorted")
    assert {f.name for f in folders} == {"20250102_red_2.0-low_1x1", "20250102_blue_1.18-low_1x1"}
    red = discover_fits_files(tmp_path / "sorted" / "20250102_red_2.0-low_1x1")
    assert {k: len(v) for k, v in red.items()} == {"bias": 4, "flat": 2, "arc": 1, "science": 2}
    assert sort_night(inventory(night), tmp_path / "sorted") == folders         # may be repeated


def test_only_tested_setups_are_reduced():
    good = dict(DISPERSR="red", SLIT="2.0-low", CCDBIN1=1, CCDBIN2=1)
    check_setup([good, good])
    check_setup([{}])                                                          # synthetic frames without these keywords
    for bad in (dict(good, DISPERSR="blue"), dict(good, SLIT="1.18-ctr"), dict(good, CCDBIN1=2)):
        with pytest.raises(ValueError, match="not supported"):
            check_setup([bad])


def test_cli_inventory(night, tmp_path, capsys):
    assert cli.main(["inventory", str(night), "--sort", str(tmp_path / "s")]) == cli.EXIT_SUCCESS
    out = capsys.readouterr().out
    assert "red 2.0-low 1x1" in out and "not supported" in out
    assert cli.main(["inventory", str(tmp_path / "nothing")]) == cli.EXIT_INVALID_INPUT


def test_a_file_linked_twice_is_used_once(night, tmp_path):
    folder = sort_night(inventory(night), tmp_path / "sorted")[1]
    for kind in ("biases", "science"):                                         # as cloud storage leaves them after a conflict
        link = sorted((folder / kind).iterdir())[0]
        link.with_name(f"{link.stem} 2.fits").symlink_to(link.resolve())
    found = discover_fits_files(folder)
    assert {k: len(v) for k, v in found.items()} == {"bias": 4, "flat": 2, "arc": 1, "science": 2}
    assert not any(" 2" in p.name for v in found.values() for p in v)
