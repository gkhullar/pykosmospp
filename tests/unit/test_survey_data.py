"""Survey catalogues, DESI spectra and colours of spectra; the network is replaced (008 SC-004)."""
import functools
import http.server
import io
import json
import re
import threading
import urllib.error

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from src.quality import survey_data as sd
from src.quality import synthetic_colors as sc

RA, DEC = 150.0, 30.0


def at(east, north):
    return RA + east / 3600 / np.cos(np.radians(DEC)), DEC + north / 3600


# --- photometry -------------------------------------------------------------------------------------------------------
def catalogue_bytes(places, flux):
    ra, dec = np.array([at(*p) for p in places]).T
    t = Table(dict(ra=ra, dec=dec, type=["SER"] * len(ra), extra=np.zeros(len(ra))))
    for b, k in zip("grz", (0.5, 1.0, 2.0)):
        t[f"flux_{b}"], t[f"flux_ivar_{b}"] = np.array(flux) * k, np.full(len(ra), 1e4)
    buf = io.BytesIO()
    t.write(buf, format="fits")
    return buf.getvalue()


def test_photometry_uses_the_first_layer_that_covers_the_field_and_the_cache(monkeypatch, tmp_path):
    asked = []

    def read(url):
        asked.append(url)
        return b"<html>" if "ls-dr10" in url else catalogue_bytes([(0, 0)], [10.0])

    monkeypatch.setattr(sd, "read_url", read)
    t = sd.photometry(RA, DEC, tmp_path)
    assert t["r"][0] == pytest.approx(20.0) and t["g"][0] - t["r"][0] == pytest.approx(0.753, abs=1e-3)
    assert t["r_err"][0] == pytest.approx(1.0857 / 1000) and np.isnan(t["i"][0])       # no i band in the north
    assert len(asked) == 2 and "extra" not in t.colnames
    again = sd.photometry(RA, DEC, tmp_path)
    assert len(asked) == 2 and again["r"][0] == t["r"][0]
    assert all(re.fullmatch(r"https://www\.legacysurvey\.org/viewer/ls-dr\d+/cat\.fits\?[a-z]+=[-\d.]+(&[a-z]+=[-\d.]+){3}", u) for u in asked)


def test_source_is_the_one_whose_light_enters_the_slit(monkeypatch, tmp_path):
    """Slit along north-south: a bright centre 1.8 arcsec beside it wins over a faint neighbour on it, not over one further along."""
    monkeypatch.setattr(sd, "read_url", lambda u: catalogue_bytes([(1.8, 0), (0, 0.3), (0, 8.0)], [100.0, 1.0, 1000.0]))
    t = sd.photometry(RA, DEC, tmp_path)
    assert sd.source_through_slit(t, RA, DEC, pa=0.0) == 0
    assert sd.source_through_slit(t, RA, DEC, pa=90.0) == 1                            # now the bright one is 1.8 arcsec along the slit
    assert sd.source_through_slit(t, *at(0, 20), pa=0.0) is None


# --- DESI -------------------------------------------------------------------------------------------------------------
def test_desi_targets_and_choice(monkeypatch, tmp_path):
    near, far = at(0.3, 0), at(0.6, 0)
    answer = dict(rd=[near, far, near, at(40, 0)], name=["GALAXY, z = 0.300 (ZWARN=0x4)", "GALAXY, z = 0.301", "SKY", "QSO: HIZ, z = 2.155"],
                  targetid=["39627719494862718", "12", "13", "14"], healpix=[22920] * 4, survey=["main"] * 4, program=["dark"] * 4)
    monkeypatch.setattr(sd, "read_url", lambda u: json.dumps(answer if "dr1" in u else dict(rd=[], name=[], color=[])).encode())
    t = sd.desi_targets(RA, DEC, tmp_path)
    assert list(t["targetid"]) == [39627719494862718, 12, 14] and list(t["spectype"]) == ["GALAXY", "GALAXY", "QSO"]
    assert list(t["zwarn"]) == [4, 0, 0] and t["z"][2] == 2.155
    assert sd.nearest_target(t, RA, DEC) == 1                                          # a secure redshift before the nearer fibre
    assert sd.nearest_target(t, *at(20, 0)) is None
    again = sd.desi_targets(RA, DEC, tmp_path)
    assert list(again["targetid"]) == list(t["targetid"])


def test_field_without_spectra(monkeypatch, tmp_path):
    monkeypatch.setattr(sd, "read_url", lambda u: b'{"rd": [], "name": [], "color": []}')
    t = sd.desi_targets(RA, DEC, tmp_path)
    assert len(t) == 0 and sd.nearest_target(t, RA, DEC) is None
    assert sd.nearest_target(sd.desi_targets(RA, DEC, tmp_path), RA, DEC) is None      # from the cache


class RangeHandler(http.server.BaseHTTPRequestHandler):
    """A web server that serves parts of one file, or only the whole file."""
    data, ranges = b"", True

    def log_message(self, *a):
        pass

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.data)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def do_GET(self):
        a, b = map(int, self.headers["Range"][6:].split("-"))
        self.send_response(206 if self.ranges else 200)
        part = self.data[a:b + 1]
        self.send_header("Content-Length", str(len(part)))
        self.end_headers()
        self.wfile.write(part)


def coadd_bytes(n=400):
    hdus = [fits.PrimaryHDU(), fits.BinTableHDU(Table(dict(TARGETID=np.arange(n) + 10 ** 16)), name="FIBERMAP")]
    for arm, lo, hi in (("B", 3600, 5800), ("R", 5760, 7620), ("Z", 7520, 9824)):
        w = np.arange(lo, hi + 0.1, 0.8)
        hdus += [fits.ImageHDU(w, name=f"{arm}_WAVELENGTH"), fits.ImageHDU(np.outer(np.arange(n), np.ones(w.size)).astype("f4"), name=f"{arm}_FLUX"),
                 fits.ImageHDU(np.full((n, w.size), 4.0, "f4"), name=f"{arm}_IVAR")]
    buf = io.BytesIO()
    fits.HDUList(hdus).writeto(buf)
    return buf.getvalue()


@pytest.fixture
def server(monkeypatch):
    handler = type("H", (RangeHandler,), dict(data=coadd_bytes(), ranges=True))
    web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    monkeypatch.setattr(sd, "MIRRORS", (f"http://127.0.0.1:{web.server_port}",))
    yield handler
    web.shutdown()
    web.server_close()


TARGET = dict(release="dr1", survey="main", program="dark", healpix=22920, targetid=10 ** 16 + 7, spectype="GALAXY", z=0.3, zwarn=0)


def test_one_spectrum_is_read_in_parts(server, tmp_path, monkeypatch):
    read, real = [], sd.RemoteFile.readinto
    monkeypatch.setattr(sd.RemoteFile, "readinto", lambda self, b: read.append(real(self, b)) or read[-1])
    t = sd.desi_spectrum(TARGET, tmp_path)
    assert np.nanmedian(t["flux"]) == pytest.approx(7.0) and t["error"][0] == pytest.approx(0.5)
    both = (t["wavelength"] > 5765) & (t["wavelength"] < 5795)                         # two arms overlap: smaller error, one value per wavelength
    assert np.allclose(t["error"][both], 1 / np.sqrt(8)) and np.all(np.diff(t["wavelength"]) > 0.7)
    assert sum(read) < 0.3 * len(server.data)
    assert t.meta["TARGETID"] == str(10 ** 16 + 7) and t.meta["SRCURL"].endswith("healpix/main/dark/229/22920/coadd-main-dark-22920.fits")
    server.data = b""
    assert len(sd.desi_spectrum(TARGET, tmp_path)) == len(t)                           # from the cache


def test_a_server_that_sends_whole_files_is_refused(server, tmp_path):
    server.ranges = False
    with pytest.raises(OSError, match="in parts"):
        sd.desi_spectrum(TARGET, tmp_path)


def test_vacuum_to_air():
    assert sd.vacuum_to_air([5008.24, 6564.61]) == pytest.approx([5006.84, 6562.80], abs=0.02)


# --- colours ----------------------------------------------------------------------------------------------------------
def spectrum(slope, counts=300.0, lo=4950, hi=9050):
    """Counts of a source with f_nu proportional to wavelength ** slope and an instrument with flat response."""
    w = np.arange(lo, hi, 1.03)
    f = counts * (w / 7000) ** (slope - 1)
    return Table(dict(wavelength=w, flux=f, error=np.sqrt(f + 100), good=np.ones(w.size, bool)))


def test_flat_spectrum_has_the_colour_of_the_constant_and_red_ones_are_redder():
    flat, red = sc.synthetic_colors(spectrum(0), "red 2.0-low 1x1"), sc.synthetic_colors(spectrum(2), "red 2.0-low 1x1")
    for name, (constant, scatter) in sc.CONSTANTS["red 2.0-low"].items():
        assert flat[name][0] == pytest.approx(constant, abs=0.01) and flat[name][1] >= scatter
        assert red[name][0] > flat[name][0] + 0.2


def test_faint_spectra_have_larger_errors():
    t = spectrum(0)
    bright = sc.synthetic_colors(t, "red 2.0-low")["r-i"][1]
    t.meta["MEDSNR"] = 2.0
    assert sc.synthetic_colors(t, "red 2.0-low")["r-i"][1] > 2 * bright


def test_colours_only_where_the_spectrum_reaches():
    assert set(sc.synthetic_colors(spectrum(0, lo=4160, hi=6930), "blue 2.05-high 2x2")) == {"g-r"}
    assert sc.synthetic_colors(spectrum(0, lo=5500, hi=7200), "red 2.0-low 1x1") == {}
    assert sc.synthetic_colors(spectrum(0), "unknown grism") == {}
    assert 0.35 < sc.coverage("z", 4950, 9050) < 0.5 < 0.99 < sc.coverage("r", 4950, 9050)


def test_faint_spectra_give_no_colour():
    assert sc.synthetic_colors(spectrum(0, counts=4.0), "red 2.0-low 1x1") == {}
