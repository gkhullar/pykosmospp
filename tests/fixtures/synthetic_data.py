"""
Synthetic raw KOSMOS frames with known content (001 T113, rewritten for constitution IV, VI and VII).

Everything a test may want to check is known: the wavelength of every row, the slit, the traces and their flux. The frames
follow the detector convention of ``src/conventions.py`` (rows spectral, wavelength decreasing with row; columns spatial,
overscan in the last 100 columns) and carry the header keywords of real frames. Noise is Poisson plus read noise, and every
generator takes a ``seed``: the same call gives the same file.

    wavelength of a row          true_wavelength(rows), from the pyKOSMOS template of the red 2.0-low set-up
    lamps                        Ne, Ar and Kr lines at laboratory wavelengths, curved along the slit
    sky                          continuum and line strengths of a real 1800 s frame, lines at laboratory wavelengths,
                                 moved by FLEXURE rows with respect to the lamps
    sources                      columns SOURCE_COLUMNS, spatial FWHM 6 px, one emission line at EMISSION_LINE
"""

from pathlib import Path
from typing import Dict, List

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from scipy.ndimage import median_filter

from src.conventions import KOSMOS_PLATE_SCALE, KOSMOS_SHAPE, MEASURED_GAIN, MEASURED_READNOISE
from src.validation.injection import load_sky_template
from src.wavelength.arc import LAMP_LINES, SKY_LINES
from src.wavelength.match import load_arc_template

KOSMOS_GAIN = MEASURED_GAIN                # e- / ADU
KOSMOS_READNOISE = MEASURED_READNOISE      # e-
KOSMOS_BIAS_LEVEL = 3346.0                 # ADU
KOSMOS_SATURATE = 262143                   # ADU, 18-bit converter
N_DATA = 2048                              # columns with light; the other 100 are overscan
SLIT_COLUMNS = (446, 1682)                 # first and last lit column
SMILE_ROWS = 8.0                           # curvature of the lines, centre to end of the slit
FLEXURE = 1.5                              # rows between lamps and sky
SOURCE_COLUMNS = (900.0, 1250.0)           # at the middle row
HOT_COLUMNS = (1400, 1402)                 # first and last, see generate_science_frame
SLIT_ANGLE = 70.0                          # degrees on the sky
SOURCE_DRIFT = 4.0                         # columns, middle to end of the frame
SOURCE_FWHM = 6.0                          # columns
EMISSION_LINE = 6800.0                     # Angstrom, in every source
LINE_FLUX = 30.0                           # times the continuum per row


def true_wavelength(rows) -> np.ndarray:
    """Wavelength (Angstrom) of lamp light at the slit centre; for the sky and the sources use ``rows - FLEXURE``."""
    wave = load_arc_template("Ne", "2.0-low", "Red")[0][::-1]
    return np.interp(rows, np.arange(wave.size), wave)


def _line_row(wavelength: float) -> float:
    rows = np.arange(KOSMOS_SHAPE[0], dtype=float)
    return float(np.interp(-wavelength, -true_wavelength(rows), rows))


def _line_shape(rows: np.ndarray, centre: float, width: float = 7.0, soft: float = 1.0) -> np.ndarray:
    """Image of the wide slit: a box with soft edges, peak 1."""
    return 0.5 * (np.tanh((rows - centre + width / 2) / soft) - np.tanh((rows - centre - width / 2) / soft))


def _bend(spectrum: np.ndarray) -> np.ndarray:
    """2D image (data columns) of a spectrum that fills the slit, with curved lines."""
    rows, image = np.arange(KOSMOS_SHAPE[0], dtype=float), np.zeros((KOSMOS_SHAPE[0], N_DATA))
    c0, c1 = SLIT_COLUMNS
    for col in range(c0, c1 + 1):
        u = (col - 0.5 * (c0 + c1)) / (0.5 * (c1 - c0))
        image[:, col] = np.interp(rows - SMILE_ROWS * u ** 2, rows, spectrum) * (1.0 - 0.1 * u ** 2)
    return image


def _response() -> np.ndarray:
    """Relative sensitivity of the pixels (1% scatter), the same in every frame."""
    return 1.0 + 0.01 * np.random.default_rng(12345).standard_normal((KOSMOS_SHAPE[0], N_DATA))


def _write(path: Path, kind: str, electrons, exptime: float, seed: int, *, objname: str = "", airmass: float = 1.0,
           number: int = 0) -> Path:
    """Digitise an image of expected electrons (data columns) and write it with the header of a KOSMOS frame."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, "bias flat arc science".split().index(kind)]))
    signal = np.zeros(KOSMOS_SHAPE)
    if electrons is not None:
        signal[:, :N_DATA] = rng.poisson(np.clip(electrons, 0, None))
    signal += rng.normal(0.0, KOSMOS_READNOISE, KOSMOS_SHAPE)
    raw = np.clip(np.rint(KOSMOS_BIAS_LEVEL + signal / KOSMOS_GAIN), 0, KOSMOS_SATURATE).astype(np.int32)
    head = fits.Header()
    head["TELESCOP"], head["INSTRUME"] = "3.5m", "kosmos"
    head["IMAGETYP"] = dict(bias="Bias", flat="Flat", arc="Comp", science="Object")[kind]
    head["OBJNAME"], head["EXPTIME"], head["AIRMASS"] = objname, exptime, airmass
    head["DATE-OBS"] = Time(60676.1 + number * 0.03, format="mjd").isot
    head["TIMESYS"], head["CCDTEMP"], head["CCDBIN1"], head["CCDBIN2"] = "TAI", 165.4, 1, 1
    head["DISPERSR"], head["SLIT"], head["FILTER1"] = "red", "2.0-low", "empty1"
    head["QUARTZ"] = "on" if kind == "flat" else "off"
    for lamp in ("NEON", "ARGON", "KRYPTON"):
        head[lamp] = "on" if kind == "arc" else "off"
    for n, (data, over) in enumerate((("1:1024", "2049:2098"), ("1025:2048", "2099:2148")), start=1):
        head[f"CSEC1{n}"] = head[f"DSEC1{n}"] = f"[{data},1:4096]"
        head[f"BSEC1{n}"] = f"[{over},1:4096]"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(raw, head).writeto(path, overwrite=True)
    return path


def generate_bias_frame(output_path: Path, seed: int = 0, number: int = 0) -> Path:
    """Bias level and read noise."""
    return _write(output_path, "bias", None, 0.0, seed, number=number)


def generate_flat_frame(output_path: Path, mean_counts: float = 30000.0, seed: int = 0, number: int = 0) -> Path:
    """Quartz lamp: a smooth spectrum with ``mean_counts`` ADU at the centre, and 1% pixel-to-pixel response."""
    u = np.linspace(-1.0, 1.0, KOSMOS_SHAPE[0])
    return _write(output_path, "flat", _bend(mean_counts * KOSMOS_GAIN * (1.0 - 0.2 * u ** 2)) * _response(), 30.0, seed, number=number)


def generate_arc_frame(output_path: Path, seed: int = 0, number: int = 0) -> Path:
    """Ne, Ar and Kr lines; relative strengths from the pyKOSMOS templates, peak 40000 ADU."""
    rows, spectrum = np.arange(KOSMOS_SHAPE[0], dtype=float), np.full(KOSMOS_SHAPE[0], 50.0)
    for lamp, lines in LAMP_LINES.items():
        template = load_arc_template(lamp, "2.0-low", "Red")[1][::-1]
        for wavelength in lines:
            centre = _line_row(wavelength)
            if not 10 < centre < rows.size - 10:
                continue
            k = int(round(centre))
            peak = max(template[k - 6:k + 7].max() - np.median(template), 0.0) / template.max()
            spectrum += 40000.0 * KOSMOS_GAIN * peak * _line_shape(rows, centre)
    return _write(output_path, "arc", _bend(spectrum), 5.0, seed, number=number)


def _sky_spectrum(exptime: float) -> np.ndarray:
    """Electrons per pixel and row."""
    real = load_sky_template() * KOSMOS_GAIN / 1.4 * exptime / 1800.0       # the template was made with gain 1.4
    smooth, rows = median_filter(real, 101, mode="nearest"), np.arange(real.size, dtype=float)
    spectrum = smooth.copy()
    for wavelength in SKY_LINES:
        centre = _line_row(wavelength) + FLEXURE
        k = int(round(centre))
        if 10 < k < rows.size - 10:
            spectrum += max((real - smooth)[k - 8:k + 9].max(), 0.0) * _line_shape(rows, centre)
    return spectrum


def source_flux(trace_snr: float, sky: float) -> float:
    """Electrons per row of a continuum with S/N ``trace_snr`` per row, for a sky of ``sky`` electrons per pixel."""
    noise = np.sqrt(4 * np.pi) * SOURCE_FWHM / 2.355 * (sky + KOSMOS_READNOISE ** 2)
    return 0.5 * (trace_snr ** 2 + np.sqrt(trace_snr ** 4 + 4 * trace_snr ** 2 * noise))


def source_column(index: int, rows) -> np.ndarray:
    """True column of a source at every row."""
    half = 0.5 * KOSMOS_SHAPE[0]
    return SOURCE_COLUMNS[index] + SOURCE_DRIFT * (np.asarray(rows, float) - half) / half


def cosmic_rays(n: int, seed: int):
    """(rows, columns, electrons) of ``n`` hits; each is a bright pixel, and a fainter one that may be next to it."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 99]))
    r, c = rng.integers(1, KOSMOS_SHAPE[0] - 1, n), rng.integers(1, N_DATA - 1, n)
    return (np.concatenate([r, r + rng.integers(-1, 2, n)]), np.concatenate([c, c + rng.integers(-1, 2, n)]),
            np.concatenate([rng.uniform(1500.0, 30000.0, n), rng.uniform(500.0, 5000.0, n)]))


def generate_science_frame(output_path: Path, num_traces: int = 1, trace_snr=10.0, exposure_time: float = 1800.0,
                           n_cosmic: int = 300, hot_columns: float = 0.0, seed: int = 0, number: int = 0, object_name: str = "synthetic",
                           offset: float = 0.0, pointing: bool = False) -> Path:
    """Night sky with 0 to 2 sources of constant flux, an emission line and cosmic rays.

    ``trace_snr``: S/N per row, one value or one per source. ``hot_columns``: electrons added to each pixel of HOT_COLUMNS,
    a straight feature of the detector that is not a source. ``offset``: arcsec the telescope moved along the slit, which moves the
    sources to lower columns. ``pointing``: write RA, DEC and OBJANGLE (slit at 70 degrees).
    """
    if not 0 <= num_traces <= len(SOURCE_COLUMNS):
        raise ValueError(f"num_traces must be 0 to {len(SOURCE_COLUMNS)}")
    sky, rows = _sky_spectrum(exposure_time), np.arange(KOSMOS_SHAPE[0], dtype=float)
    image, columns = _bend(sky), np.arange(N_DATA, dtype=float)
    sigma, wanted = SOURCE_FWHM / 2.355, np.broadcast_to(trace_snr, num_traces)
    for i in range(num_traces):
        continuum = source_flux(float(wanted[i]), float(np.median(sky)))
        x = source_column(i, rows) - offset / KOSMOS_PLATE_SCALE
        u = (x - 0.5 * sum(SLIT_COLUMNS)) / (0.5 * (SLIT_COLUMNS[1] - SLIT_COLUMNS[0]))
        line = np.exp(-0.5 * ((rows - (_line_row(EMISSION_LINE) + FLEXURE + SMILE_ROWS * u ** 2)) / 3.0) ** 2)
        flux = continuum * (1.0 + LINE_FLUX * line)
        image += flux[:, None] * np.exp(-0.5 * ((columns - x[:, None]) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    image *= _response()
    image[:, HOT_COLUMNS[0]:HOT_COLUMNS[1] + 1] += hot_columns
    r, c, electrons = cosmic_rays(n_cosmic, seed)
    np.add.at(image, (r, c), electrons)
    _write(output_path, "science", image, exposure_time, seed, objname=object_name, airmass=1.2, number=number)
    if pointing:
        pa = np.radians(SLIT_ANGLE)
        place = SkyCoord(150 + offset * np.sin(pa) / 3600 / np.cos(np.radians(20)), 20 + offset * np.cos(pa) / 3600, unit="deg")
        with fits.open(output_path, mode="update") as h:
            h[0].header["RA"], h[0].header["DEC"] = (c.to_string(sep=":", precision=4, unit=u) for c, u in ((place.ra, "hourangle"), (place.dec, "deg")))
            h[0].header["OBJANGLE"] = SLIT_ANGLE - 90.0
    return output_path


def generate_test_dataset(output_dir: Path, num_bias: int = 10, num_flat: int = 3, num_arc: int = 1, num_science: int = 1,
                          num_traces: int = 2, trace_snr=10.0, hot_columns: float = 0.0, seed: int = 0) -> Dict[str, List[Path]]:
    """One night in the folders that the pipeline reads: biases, flats, arcs and science."""
    out, files, n = Path(output_dir), {}, 0
    makers = dict(bias=("biases", num_bias, generate_bias_frame, {}), flat=("flats", num_flat, generate_flat_frame, {}),
                  arc=("arcs", num_arc, generate_arc_frame, {}),
                  science=("science", num_science, generate_science_frame, dict(num_traces=num_traces, trace_snr=trace_snr, hot_columns=hot_columns)))
    for kind, (folder, count, make, options) in makers.items():
        files[kind] = []
        for _ in range(count):
            n += 1
            files[kind].append(make(out / folder / f"{kind}.{n:04d}.fits", seed=seed + n, number=n, **options))
    return files
