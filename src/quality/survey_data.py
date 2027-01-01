"""Public catalogues and spectra for the objects on the slit: Legacy Surveys photometry and DESI spectra (008).

Only positions are sent. Every answer is kept on disk, so a second run needs no network. DESI data: EDR and DR1, CC BY 4.0,
https://data.desi.lbl.gov/doc/acknowledgments/
"""

import io
import json
import logging
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
from astropy.io import fits
from astropy.table import Table

logger = logging.getLogger(__name__)

VIEWER = "https://www.legacysurvey.org/viewer"
LAYERS = ("ls-dr10", "ls-dr9")                       # DR10 covers the south; the north is in DR9
RELEASES = dict(dr1="iron", edr="fuji")              # preferred first
MIRRORS = ("https://data.desi.lbl.gov/public", "https://desidata.s3.amazonaws.com")
COLUMNS = ("ra", "dec", "type", "flux_g", "flux_r", "flux_i", "flux_z", "flux_ivar_g", "flux_ivar_r", "flux_ivar_i", "flux_ivar_z")
TIMEOUT = 60.0


def _open(url: str, start: Optional[int] = None, end: Optional[int] = None, method: str = "GET", tries: int = 3, pause: float = 5.0):
    head = {"User-Agent": "pykosmospp"} | ({} if start is None else {"Range": f"bytes={start}-{end}"})
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=head, method=method), timeout=TIMEOUT)
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == tries - 1:
                raise
        time.sleep(pause * (attempt + 1))


def read_url(url: str) -> bytes:
    with _open(url) as answer:
        return answer.read()


class RemoteFile(io.RawIOBase):
    """Read-only file on a web server, fetched by byte range. Wrap it in ``io.BufferedReader``."""

    def __init__(self, url: str):
        self.url, self.pos, self.fetched = url, 0, 0
        with _open(url, method="HEAD") as answer:
            self.size = int(answer.headers["Content-Length"])
            if "bytes" not in str(answer.headers.get("Accept-Ranges", "")):
                raise OSError(f"{url} cannot be read in parts")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        with _open(self.url, self.pos, self.pos + n - 1) as answer:
            if answer.status != 206:                             # would be the whole file
                raise OSError(f"{self.url} cannot be read in parts")
            data = answer.read()
        buffer[:len(data)] = data
        self.pos, self.fetched = self.pos + len(data), self.fetched + len(data)
        return len(data)


def _box(ra: float, dec: float, half: float) -> str:
    """Query part for a box of ``half`` arcsec around a position."""
    d = half / 3600
    a = d / np.cos(np.radians(dec))
    return f"ralo={(ra - a) % 360:.5f}&rahi={(ra + a) % 360:.5f}&declo={dec - d:.5f}&dechi={dec + d:.5f}"


def photometry(ra: float, dec: float, cache_dir, half: float = 210.0) -> Optional[Table]:
    """Legacy Surveys (Tractor) sources around a position, with magnitudes ``g``, ``r``, ``i``, ``z`` and their errors; None outside the survey.

    AB, total, not corrected for Milky Way dust.
    """
    path = Path(cache_dir) / f"tractor_{ra:.5f}_{dec:+.5f}_{half:.0f}.fits"
    if path.exists():
        table = Table.read(path)
    else:
        for layer in LAYERS:
            data = read_url(f"{VIEWER}/{layer}/cat.fits?{_box(ra, dec, half)}")
            if not data.startswith(b"SIMPLE"):
                continue
            table = Table.read(io.BytesIO(data), hdu=1)
            if len(table):
                break
        else:
            return None
        table = table[[c for c in COLUMNS if c in table.colnames]]
        table.meta = dict(LAYER=layer)
        path.parent.mkdir(parents=True, exist_ok=True)
        table.write(path, overwrite=True)
    for b in "griz":
        flux, ivar = (np.ma.filled(np.ma.asarray(table[c], float), 0.0) if c in table.colnames else np.zeros(len(table)) for c in (f"flux_{b}", f"flux_ivar_{b}"))
        seen = (flux > 0) & (ivar > 0)
        table[b], table[f"{b}_err"] = np.full(len(table), np.nan), np.full(len(table), np.nan)
        table[b][seen] = 22.5 - 2.5 * np.log10(flux[seen])
        table[f"{b}_err"][seen] = 1.0857 / (flux[seen] * np.sqrt(ivar[seen]))
    return table


def source_through_slit(sources: Table, ra: float, dec: float, pa: float, half_width: float = 1.0) -> Optional[int]:
    """Index of the source that sends most light through the slit at this place (008 D3), or None.

    The centre of a bright galaxy may lie beside the slit; along the slit it must agree with the trace.
    """
    e, n = (np.asarray(sources["ra"]) - ra) * 3600 * np.cos(np.radians(dec)), (np.asarray(sources["dec"]) - dec) * 3600
    t = np.radians(pa)
    along, across = e * np.sin(t) + n * np.cos(t), np.abs(e * np.cos(t) - n * np.sin(t))
    flux = np.nan_to_num(np.ma.filled(np.ma.asarray(sources["flux_r"], float), 0.0))
    light = flux * np.exp(-0.5 * (along / 0.5) ** 2 - 0.5 * (np.clip(across - half_width, 0, None) / 0.8) ** 2)
    light[(np.abs(along) > 2) | (across > 3)] = 0
    return int(np.argmax(light)) if light.size and light.max() > 0 else None


NAME = re.compile(r"(?P<type>[A-Z]+).*?z = (?P<z>-?[\d.]+)(?:.*ZWARN=(?P<warn>0x[0-9a-fA-F]+))?")


def desi_targets(ra: float, dec: float, cache_dir, half: float = 210.0) -> Table:
    """Public DESI spectra around a position. ``z`` is rounded as shown in the viewer; ``desi_spectrum`` reads the exact one."""
    path = Path(cache_dir) / f"desi_{ra:.5f}_{dec:+.5f}_{half:.0f}.ecsv"
    if path.exists():
        return Table.read(path)
    rows = []
    for release in RELEASES:
        found = json.loads(read_url(f"{VIEWER}/desi-spec-{release}/1/cat.json?{_box(ra, dec, half)}"))
        for i, (a, d) in enumerate(found["rd"]):
            name = NAME.match(found["name"][i])
            kind = found["name"][i].split(",")[0].split(":")[0]
            if kind == "SKY":
                continue
            rows.append((a, d, int(found["targetid"][i]), kind, float(name["z"]) if name else np.nan, int(name["warn"] or "0", 16) if name else 0,
                         str(found["survey"][i]), str(found["program"][i]), int(found["healpix"][i]), release))
    table = Table(rows=rows or None, names=("ra", "dec", "targetid", "spectype", "z", "zwarn", "survey", "program", "healpix", "release"),
                  dtype=(float, float, "i8", "U8", float, "i8", "U8", "U8", "i8", "U4"))
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write(path, overwrite=True)
    return table


def nearest_target(targets: Table, ra: float, dec: float, radius: float = 1.0) -> Optional[int]:
    """Index of the DESI spectrum within ``radius`` arcsec; good redshifts first, then the newer release, then the nearest."""
    if not len(targets):
        return None
    d = np.hypot((np.asarray(targets["ra"]) - ra) * np.cos(np.radians(dec)), np.asarray(targets["dec"]) - dec) * 3600
    rank = [(bool(targets["zwarn"][i]), list(RELEASES).index(targets["release"][i]), d[i], i) for i in np.flatnonzero(d <= radius)]
    return int(min(rank)[3]) if rank else None


def vacuum_to_air(wavelength):
    """Morton (1991), as used by SDSS; Angstrom."""
    w = np.asarray(wavelength, float)
    return w / (1.0 + 2.735182e-4 + 131.4182 / w ** 2 + 2.76249e8 / w ** 4)


def _coadd_path(t) -> str:
    return (f"{t['release']}/spectro/redux/{RELEASES[str(t['release'])]}/healpix/{t['survey']}/{t['program']}/{int(t['healpix']) // 100}/"
            f"{t['healpix']}/coadd-{t['survey']}-{t['program']}-{t['healpix']}.fits")


def read_coadd(handle, targetid: int) -> Table:
    """One object of an open DESI coadd file: the three arms joined, air wavelengths, 1e-17 erg/s/cm2/A."""
    with fits.open(handle, memmap=False, lazy_load_hdus=True) as hdus:
        row = np.flatnonzero(hdus["FIBERMAP"].data["TARGETID"] == targetid)
        if not row.size:
            raise OSError(f"TARGETID {targetid} is not in the file")
        wave, top, weight = [], [], []
        for arm in "BRZ":
            flux, ivar = (np.asarray(hdus[f"{arm}_{k}"].section[int(row[0])], float) for k in ("FLUX", "IVAR"))
            wave.append(np.asarray(hdus[f"{arm}_WAVELENGTH"].data, float))
            top.append(flux * ivar)
            weight.append(ivar)
    grid, at = np.unique(np.round(np.concatenate(wave), 2), return_inverse=True)           # the arms share one 0.8 A grid
    ivar, total = np.bincount(at, np.concatenate(weight)), np.bincount(at, np.concatenate(top))
    good = ivar > 0
    flux, error = np.full(grid.size, np.nan), np.full(grid.size, np.nan)
    flux[good], error[good] = total[good] / ivar[good], 1 / np.sqrt(ivar[good])
    return Table(dict(wavelength=vacuum_to_air(grid), flux=flux, error=error))


def desi_spectrum(target, cache_dir) -> Table:
    """Spectrum of a row of ``desi_targets``, read by byte range from the public coadd (008 FR-004)."""
    path = Path(cache_dir) / f"desi_{target['release']}_{target['survey']}_{target['program']}_{target['targetid']}.fits"
    if path.exists():
        return Table.read(path)
    for i, base in enumerate(MIRRORS):
        url = f"{base}/{_coadd_path(target)}"
        try:
            table = read_coadd(io.BufferedReader(RemoteFile(url), 2 ** 17), int(target["targetid"]))
            break
        except (OSError, ValueError) as exc:
            if i == len(MIRRORS) - 1:
                raise
            logger.warning(f"DESI mirror failed, trying the next: {exc}")
    table.meta = dict(RELEASE=str(target["release"]), TARGETID=str(target["targetid"]), SPECTYPE=str(target["spectype"]),
                      ZWARN=int(target["zwarn"]), SRCURL=url, AIRVAC="air", BUNIT="1e-17 erg/s/cm2/A", LICENSE="CC BY 4.0")
    if np.isfinite(target["z"]):                                 # stars are listed without one
        table.meta["Z"] = float(target["z"])
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write(path, overwrite=True)
    return table
