"""What each raw KOSMOS frame is, from headers alone, and sorting of nights for the pipeline (004 T003, T004).

The lamp keywords are trusted before IMAGETYP, and IMAGETYP before the file name: IMAGETYP is often left over from the
previous exposure, and names are typed by hand.
"""

import logging
import re
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
from astropy.coordinates import Angle
from astropy.io import fits
from astropy.table import Table

logger = logging.getLogger(__name__)

LAMPS = {"NEON": "Ne", "ARGON": "Ar", "KRYPTON": "Kr"}
TRUSS = ("BQTZ-TR", "HE-TR", "NE-TR", "AR-TR")      # lamps on the telescope truss; in the headers since 2026
SLIT_NAMES = {"2.0-high": "2.05-high", "2.1-ctr": "2.10-ctr"}      # one 2 arcsec slit per position, two spellings
# (disperser, slit, binning x, y) with tested wavelengths and detection -> pyKOSMOS arc template (arm, slit). The slit position
# sets the wavelength range, so the template of a narrower slit at the same position fits (005 research).
TEMPLATES = {("red", "2.0-low", 1, 1): ("Red", "2.0-low"), ("red", "2.10-ctr", 1, 1): ("Red", "1.18-ctr"),
             ("blue", "2.05-high", 1, 1): ("Blue", "0.86-high"), ("blue", "2.05-high", 2, 2): ("Blue", "0.86-high")}
SUPPORTED = set(TEMPLATES)
SET_GAP = 10.0                              # minutes; single-lamp arcs further apart do not belong together
MAX_FLAT = 600.0                            # s; longer frames without a lamp are science, whatever their label says (observer, 2026-12-31)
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
    if known and "flat" in label and exptime > MAX_FLAT and not any(_on(header.get(k)) for k in TRUSS):
        return "science"
    if "flat" in label:
        return "flat_truss" if known else "flat"
    if "arc" in label or "comp" in label:
        return "arc_truss" if known else "arc"
    return "other"


def setup_of(header) -> tuple:
    """(disperser, slit, binning x, y); a slit has one name whatever the header calls it."""
    slit = str(header.get("SLIT", ""))
    return (str(header.get("DISPERSR", "")), SLIT_NAMES.get(slit, slit), int(header.get("CCDBIN1", 1)), int(header.get("CCDBIN2", 1)))


def setup_name(setup) -> str:
    return f"{setup[0]} {setup[1]} {setup[2]}x{setup[3]}"


def check_setup(headers: Iterable) -> None:
    """Raise ValueError unless all frames were taken with one tested set-up. Headers without DISPERSR are not checked."""
    found = {setup_of(h) for h in headers if "DISPERSR" in h}
    for setup in sorted(found - SUPPORTED):
        raise ValueError(f"The set-up {setup_name(setup)} is not supported yet: its wavelengths have not been tested. "
                         f"Supported: {', '.join(setup_name(s) for s in sorted(SUPPORTED))}")
    if len(found) > 1:
        raise ValueError(f"The frames were taken with more than one set-up: {', '.join(setup_name(s) for s in sorted(found))}. "
                         "Sort the night first (kosmos-reduce inventory --sort)")


def template_of(header) -> Tuple[str, str]:
    """(arm, slit) of the arc template; red low for headers without a set-up."""
    return TEMPLATES[setup_of(header)] if "DISPERSR" in header else ("Red", "2.0-low")


def lamps_of(header) -> Tuple[str, ...]:
    """Internal lamps that were on; all three if the header does not say."""
    if not any(k in header for k in LAMPS):
        return tuple(LAMPS.values())
    return tuple(v for k, v in LAMPS.items() if _on(header.get(k)))


def arc_sets(headers: Sequence) -> List[List[int]]:
    """Indices of the arc frames that together show neon, argon and krypton (005 US1).

    Frames with all three lamps are used one by one. Only if there is none are frames of single lamps combined: those that follow each
    other by less than ``SET_GAP`` minutes form a set, and sets without all lamps are left out.
    """
    lamps = [set(lamps_of(h)) for h in headers]
    full = [[i] for i, on in enumerate(lamps) if len(on) == len(LAMPS)]
    if full:
        return full
    from astropy.time import Time
    when = [Time(h["DATE-OBS"]).mjd * 1440.0 for h in headers]
    sets, last = [], -np.inf
    for i in sorted((i for i in range(len(headers)) if lamps[i]), key=lambda i: when[i]):
        if when[i] - last >= SET_GAP - 1e-3:
            sets.append([])
        sets[-1].append(i)
        last = when[i]
    sets = [s for s in sets if len(set().union(*(lamps[i] for i in s))) == len(LAMPS)]
    if not sets:
        raise ValueError("The arcs hold no complete set of neon, argon and krypton")
    return sets


def _name_fits(name: str, ra: float, dec: float):
    """Whether a name like J1234+5678 (minutes of RA, arcmin of Dec, truncated) fits a position; None if it holds none."""
    m = re.search(r"J(\d{2})(\d{2})([+-])(\d{2})(\d{2})", str(name))
    if m is None:
        return None
    r, d = 15.0 * (int(m[1]) + (int(m[2]) + 0.5) / 60.0), (int(m[4]) + (int(m[5]) + 0.5) / 60.0) * (-1 if m[3] == "-" else 1)
    return bool(abs((ra - r + 180) % 360 - 180) < 0.125 + SAME_FIELD / np.cos(np.radians(dec)) and abs(dec - d) < 1 / 120 + SAME_FIELD)


def target_name(name: str, ra: float, dec: float, names: Sequence[str] = ()) -> str:
    """The target at (ra, dec), degrees. ``name`` is kept unless it holds another position; then one of ``names`` that fits, or the position."""
    if not np.isfinite(ra + dec) or _name_fits(name, ra, dec) is not False:
        return name
    for other in names:
        if _name_fits(other, ra, dec):
            return other
    minutes, arcmin = int(ra / 15.0 * 60.0), int(abs(dec) * 60.0)
    return f"J{minutes // 60:02d}{minutes % 60:02d}{'-' if dec < 0 else '+'}{arcmin // 60:02d}{arcmin % 60:02d}"


def header_target(header, names: Sequence[str] = ()) -> str:
    """``target_name`` for a raw header."""
    return target_name(str(header.get("OBJNAME", "")), _degrees(header.get("RA"), "hourangle"), _degrees(header.get("DEC"), "deg"), names)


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
        row = dict(time=time, night=time[:10], name=path.name, kind=frame_kind(h, path.name), object=str(h.get("OBJNAME", "")), target="",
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
    first, names = {}, sorted({r["object"] for r in rows})
    for r in rows:
        r["target"] = target_name(r["object"], r["ra"], r["dec"], names) if r["kind"] == "science" else r["object"]
        if r["kind"] != "science" or not np.isfinite(r["ra"] + r["dec"]):
            continue
        if r["target"] != r["object"]:
            r["note"] = (r["note"] + "; " if r["note"] else "") + "name does not fit the position"
            continue
        ra, dec = first.setdefault((r["night"], r["object"]), (r["ra"], r["dec"]))
        if np.hypot((r["ra"] - ra) * np.cos(np.radians(dec)), r["dec"] - dec) > SAME_FIELD:
            r["note"] = (r["note"] + "; " if r["note"] else "") + "name does not fit the position"
    return Table(rows=rows, names=list(rows[0]))


def sort_night(table: Table, out) -> List[Path]:
    """Link the usable frames into ``out/<night>_<set-up>/{biases,flats,arcs,science}``.

    Every bias of the night with the same binning goes to each set-up: a bias does not depend on the disperser. Arcs
    with all three internal lamps are preferred; the single-lamp frames are linked only if there is none (``arc_sets``).
    """
    out, folders = Path(out), []
    good = table[np.asarray(table["usable"], bool)]
    for night, setup in sorted({(r["night"], r["setup"]) for r in good if r["kind"] == "science"}):
        same = good[(good["night"] == night) & (good["setup"] == setup)]
        full = any(r["kind"] == "arc" and r["lamps"].count("+") == 2 for r in same)
        binning = same["binning"][0]
        folder = out / f"{night.replace('-', '')}_{setup.replace(' ', '_')}"
        for r in good[good["night"] == night]:
            kind = r["kind"]
            wanted = (r["binning"] == binning) if kind == "bias" else (r["setup"] == setup and kind in FOLDERS)
            if not wanted or (kind == "arc" and full and r["lamps"].count("+") != 2):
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
    lines += [f"  {r['night']} {r['name']}: {r['note']}" + (f", target {r['target']}" if r["target"] != r["object"] else "")
              for r in table if r["note"] or r["target"] != r["object"]]
    return lines
