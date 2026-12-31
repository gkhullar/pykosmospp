"""What each raw KOSMOS frame is, from headers alone, and sorting of nights for the pipeline (004 T003, T004).

The lamp keywords are trusted before IMAGETYP, and IMAGETYP before the file name: IMAGETYP is often left over from the
previous exposure, and names are typed by hand.
"""

import logging
from pathlib import Path
from typing import Iterable, List

import numpy as np
from astropy.coordinates import Angle
from astropy.io import fits
from astropy.table import Table

logger = logging.getLogger(__name__)

LAMPS = {"NEON": "Ne", "ARGON": "Ar", "KRYPTON": "Kr"}
SUPPORTED = {("red", "2.0-low", 1, 1)}      # (disperser, slit, binning x, y) with tested wavelengths and detection
MIN_SCIENCE = 100.0                         # s; shorter exposures without lamps are pointing checks
SAME_FIELD = 0.1                            # degrees; one target name should not cover more
FOLDERS = dict(bias="biases", flat="flats", arc="arcs", science="science")


def read_header(path) -> fits.Header:
    """Primary header without cards that are not valid FITS (some frames carry 'CD1_1 = +NAN')."""
    header, out = fits.Header.fromfile(path, endcard=True), fits.Header()
    for card in header.cards:
        try:
            if card.keyword and card.keyword not in ("COMMENT", "HISTORY"):
                out[card.keyword] = card.value
        except (fits.VerifyError, ValueError):
            continue
    return out


def _on(value) -> bool:
    return value is True or str(value).strip().lower() in ("1", "on", "true", "t")


def frame_kind(header, name: str = "") -> str:
    """bias, flat, arc, flat_truss, arc_truss (lamps outside the instrument), science, image or other."""
    label, name = str(header.get("IMAGETYP", "")).lower(), str(name).lower()
    exptime = float(header.get("EXPTIME", 1) or 0)
    if "bias" in label or "zero" in label:
        return "bias"
    if any(_on(header.get(k)) for k in LAMPS):
        return "arc"
    if _on(header.get("QUARTZ")):
        return "flat"
    if str(header.get("DISPERSR", "")).lower().startswith("empty"):
        return "image"
    known = "QUARTZ" in header or "NEON" in header        # the lamps are known to be off
    if "object" in label or "science" in label or (known and name.startswith("science")):
        return "science" if exptime >= MIN_SCIENCE or not known else "other"
    if known and not name.startswith(("flat", "arc")):
        return "other"
    if "flat" in label:
        return "flat_truss" if known else "flat"
    if "arc" in label or "comp" in label:
        return "arc_truss" if known else "arc"
    return "other"


def setup_of(header) -> tuple:
    return (str(header.get("DISPERSR", "")), str(header.get("SLIT", "")), int(header.get("CCDBIN1", 1)), int(header.get("CCDBIN2", 1)))


def setup_name(setup) -> str:
    return f"{setup[0]} {setup[1]} {setup[2]}x{setup[3]}"


def check_setup(headers: Iterable) -> None:
    """Raise ValueError unless all frames were taken with one tested set-up. Headers without DISPERSR are not checked."""
    found = {setup_of(h) for h in headers if "DISPERSR" in h}
    for setup in sorted(found - SUPPORTED):
        raise ValueError(f"The set-up {setup_name(setup)} is not supported yet: its wavelengths have not been tested. "
                         f"Supported: {', '.join(setup_name(s) for s in sorted(SUPPORTED))}")


def _degrees(value, unit) -> float:
    try:
        return float(Angle(str(value), unit=unit).deg)
    except ValueError:
        return np.nan


def inventory(folder) -> Table:
    """One row per KOSMOS exposure below ``folder``, in time order. Copies of an exposure are listed once."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} is not a directory")
    rows, seen = [], {}
    paths = [p for p in folder.rglob("*") if p.name.lower().endswith((".fits", ".fit"))]
    for path in sorted(paths, key=lambda p: (len(p.parts), str(p))):          # the least nested copy wins
        try:
            h = read_header(path)
        except (OSError, ValueError) as exc:
            logger.warning(f"{path} cannot be read: {exc}")
            continue
        if str(h.get("INSTRUME", "")).lower() != "kosmos" or "DATE-OBS" not in h:
            continue
        pixels = int(np.prod([h.get(f"NAXIS{i + 1}", 0) for i in range(h.get("NAXIS", 0))]))
        usable = path.stat().st_size >= pixels * abs(h.get("BITPIX", 8)) // 8 + 2880
        setup, time = setup_of(h), str(h["DATE-OBS"])
        row = dict(time=time, night=time[:10], name=path.name, kind=frame_kind(h, path.name), object=str(h.get("OBJNAME", "")),
                   setup=setup_name(setup), supported=setup in SUPPORTED, binning=f"{setup[2]}x{setup[3]}",
                   exptime=float(h.get("EXPTIME", 0)), lamps="+".join(v for k, v in LAMPS.items() if _on(h.get(k))),
                   ra=_degrees(h.get("RA"), "hourangle"), dec=_degrees(h.get("DEC"), "deg"), airmass=float(h.get("AIRMASS", np.nan)),
                   usable=usable, note="" if usable else "file is cut short", file=str(path))
        if time in seen:
            if usable and not seen[time]["usable"]:      # keep the complete copy
                seen[time].update(row)
            continue
        seen[time] = row
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"No KOSMOS frames below {folder}")
    rows.sort(key=lambda r: r["time"])
    first = {}
    for r in rows:
        if r["kind"] != "science" or not np.isfinite(r["ra"] + r["dec"]):
            continue
        ra, dec = first.setdefault((r["night"], r["object"]), (r["ra"], r["dec"]))
        if np.hypot((r["ra"] - ra) * np.cos(np.radians(dec)), r["dec"] - dec) > SAME_FIELD:
            r["note"] = (r["note"] + "; " if r["note"] else "") + "name does not fit the position"
    return Table(rows=rows, names=list(rows[0]))


def sort_night(table: Table, out) -> List[Path]:
    """Link the usable frames into ``out/<night>_<set-up>/{biases,flats,arcs,science}``.

    Every bias of the night with the same binning goes to each set-up: a bias does not depend on the disperser. Only arcs
    with all three internal lamps are linked, because the wavelength solution is fitted to their sum.
    """
    out, folders = Path(out), []
    good = table[np.asarray(table["usable"], bool)]
    for night, setup in sorted({(r["night"], r["setup"]) for r in good if r["kind"] == "science"}):
        same = good[(good["night"] == night) & (good["setup"] == setup)]
        binning = same["binning"][0]
        folder = out / f"{night.replace('-', '')}_{setup.replace(' ', '_')}"
        for r in good[good["night"] == night]:
            kind = r["kind"]
            wanted = (r["binning"] == binning) if kind == "bias" else (r["setup"] == setup and kind in FOLDERS)
            if not wanted or (kind == "arc" and r["lamps"].count("+") != 2):
                continue
            link = folder / FOLDERS[kind] / r["name"]
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink():
                link.unlink()
            link.symlink_to(Path(r["file"]).resolve())
        folders.append(folder)
    return folders


def summary_lines(table: Table) -> List[str]:
    """Counts per night and set-up, for the command line."""
    lines = []
    for night, setup in sorted({(r["night"], r["setup"]) for r in table if not r["setup"].startswith("empty")}):
        t = table[(table["night"] == night) & (table["setup"] == setup)]
        count = {k: int(np.sum(t["kind"] == k)) for k in ("science", "flat", "arc", "bias")}
        if count["science"] or count["flat"] or count["arc"]:
            lines.append(f"{night}  {setup:20s} " + "  ".join(f"{v:3d} {k}" for k, v in count.items())
                         + ("" if t["supported"][0] else "   not supported yet"))
    lines += [f"  {r['night']} {r['name']}: {r['note']}" for r in table if r["note"]]
    return lines
