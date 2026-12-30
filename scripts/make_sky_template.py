"""
Build the KOSMOS night-sky spectrum template used by the injection harness.

002 task T008. Reads a real science frame, subtracts the bias level, converts
to electrons, and computes the median sky per tilt-corrected row over slit
columns that avoid known sources. Output: tests/fixtures/kosmos_sky_spectrum.npy
(1D array, e-/px per row for the exposure time of the input frame; row 0 = red).

Usage:
    python scripts/make_sky_template.py [science.fits] [flat.fits] [arc.fits] [bias_dir]
"""

import glob
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.conventions import SlitGeometry, KOSMOS_GAIN  # noqa: E402
from src.wavelength.tilt import fit_tilt_model  # noqa: E402

# Provisional source exclusion zone (columns) until human truth exists (002 T012)
EXCLUDE = [(880, 980)]


def main(sci=None, flat=None, arc=None, bias_dir=None, out=None):
    d = ROOT / "data_tests"
    sci = sci or d / "science/science.0025.fits"
    flat = flat or d / "flats/flat.0026.fits"
    arc = arc or d / "arcs/arc.0023.fits"
    bias_dir = bias_dir or d / "biases"
    out = out or ROOT / "tests/fixtures/kosmos_sky_spectrum.npy"

    bias = np.median([fits.getdata(f).astype(float) for f in sorted(glob.glob(str(Path(bias_dir) / "*.fits")))], axis=0)
    data = (fits.getdata(sci).astype(float) - bias) * KOSMOS_GAIN
    geom = SlitGeometry.from_flat(fits.getdata(flat).astype(float) - bias)
    tilt = fit_tilt_model(fits.getdata(arc).astype(float) - bias, geom)

    cols = np.arange(geom.col_min + 10, geom.col_max - 9)
    for lo, hi in EXCLUDE:
        cols = cols[(cols < lo) | (cols > hi)]
    rows = np.arange(data.shape[0])
    R, C = np.meshgrid(rows, cols, indexing="ij")
    t = tilt.tilt_coordinate(C, R)
    vals = data[:, cols]
    k = np.round(t).astype(int).ravel()
    ok = (k >= 0) & (k < data.shape[0])
    order = np.argsort(k[ok], kind="stable")
    ks, vs = k[ok][order], vals.ravel()[ok][order]
    bounds = np.searchsorted(ks, np.arange(data.shape[0] + 1))
    sky = np.array([np.median(vs[bounds[i]:bounds[i + 1]]) if bounds[i + 1] > bounds[i] else np.nan
                    for i in range(data.shape[0])])
    sky = np.interp(rows, rows[np.isfinite(sky)], sky[np.isfinite(sky)])
    np.save(out, sky.astype(np.float32))
    print(f"wrote {out}: median {np.median(sky):.1f} e-/px, max {sky.max():.1f}, exptime {fits.getheader(sci).get('EXPTIME')}")


if __name__ == "__main__":
    main(*sys.argv[1:])
