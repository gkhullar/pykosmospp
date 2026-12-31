"""
KOSMOS detector conventions (constitution v1.2.0, Principle IV).

Single source of truth for array orientation used by every 002 module.

* Arrays are indexed ``data[row, col]``.
* Rows are the SPECTRAL (dispersion) axis: FITS NAXIS2, 4096 px. Dispersion is
  always vertical ("up-down").
* Columns are the SPATIAL axis along the slit: FITS NAXIS1, 2148 px.
* Wavelength DECREASES with increasing row index. Measured 2026-12-29 on
  data_tests/arcs (red disperser, SLIT='2.0-low'): row 0 ~ 9030 A,
  row 4095 ~ 4950 A, ~ -1.03 A/px; confirmed with night-sky lines.
* A trace is the column position as a function of row, ``x_trace(row)``.
* The illuminated slit range is measured from a flat, never hard-coded.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

SPECTRAL_AXIS = 0
SPATIAL_AXIS = 1
WAVELENGTH_DECREASES_WITH_ROW = True
KOSMOS_SHAPE = (4096, 2148)
KOSMOS_PLATE_SCALE = 0.259  # arcsec / px along the slit (measured against Legacy Surveys images, 2026-12-29)
KOSMOS_GAIN = 1.4          # e- / ADU, documented value; kept for the 002 injection grids, whose results were published with it
KOSMOS_READNOISE = 3.7     # e-, documented value; as above
MEASURED_GAIN = 0.6        # e- / ADU, photon transfer on flats (config/kosmos_defaults.yaml)
MEASURED_READNOISE = 6.3   # e-, from pairs of bias frames
MEASURED_SATURATE = 255000 # ADU, 18-bit converter


def binned(n, factor: int):
    """A length in detector pixels as a length in binned pixels. Integers stay integers (at least 1); lists are converted per item."""
    if n is None or factor == 1:
        return n
    if isinstance(n, (list, tuple)):
        return type(n)(binned(v, factor) for v in n)
    return max(1, int(round(n / factor))) if isinstance(n, (int, np.integer)) else n / factor


def frame_binning(header) -> tuple:
    """(columns, rows) of the detector in one pixel of the file, from a raw header (CCDBIN1/2) or one of our products (BINX/Y)."""
    return tuple(int(header.get(raw, header.get(own, 1))) for raw, own in (("CCDBIN1", "BINX"), ("CCDBIN2", "BINY")))


@dataclass
class SlitGeometry:
    """Illuminated long-slit region on the detector.

    Attributes
    ----------
    col_min, col_max : int
        First and last illuminated columns (inclusive, 0-based).
    n_rows, n_cols : int
        Frame shape (rows = spectral, cols = spatial).
    plate_scale : float
        Arcsec per pixel along the slit.
    """

    col_min: int
    col_max: int
    n_rows: int
    n_cols: int
    plate_scale: Optional[float] = None      # default: KOSMOS_PLATE_SCALE x bin_x
    bin_x: int = 1                           # detector pixels per file pixel along the slit
    bin_y: int = 1                           # and along the dispersion

    def __post_init__(self):
        if self.plate_scale is None:
            self.plate_scale = KOSMOS_PLATE_SCALE * self.bin_x

    def px(self, n):
        """Length along the slit, given in detector pixels, in columns of this file."""
        return binned(n, self.bin_x)

    def rows(self, n):
        """Length along the dispersion, given in detector pixels, in rows of this file."""
        return binned(n, self.bin_y)

    def odd_px(self, n: int) -> int:
        """As ``px``, but odd: for windows."""
        return self.px(n) if self.bin_x == 1 else self.px(n) | 1

    def odd_rows(self, n: int) -> int:
        return self.rows(n) if self.bin_y == 1 else self.rows(n) | 1

    @property
    def shape(self):
        return (self.n_rows, self.n_cols)

    @property
    def length(self) -> int:
        """Illuminated slit length in pixels."""
        return self.col_max - self.col_min + 1

    @property
    def center(self) -> float:
        return 0.5 * (self.col_min + self.col_max)

    @classmethod
    def full(cls, shape) -> "SlitGeometry":
        """Whole frame treated as illuminated (synthetic tests)."""
        n_rows, n_cols = shape
        return cls(0, n_cols - 1, n_rows, n_cols)

    @classmethod
    def from_flat(cls, flat: np.ndarray, frac: float = 0.5,
                  row_frac: tuple = (0.25, 0.75), binning: tuple = (1, 1)) -> "SlitGeometry":
        """Measure the illuminated slit from a flat field.

        The spatial profile is the median over the central rows; illuminated
        columns are those above ``frac`` x the 95th percentile of the profile.
        The largest contiguous run is returned.
        """
        flat = np.asarray(flat, dtype=float)
        n_rows, n_cols = flat.shape
        r0, r1 = int(row_frac[0] * n_rows), int(row_frac[1] * n_rows)
        prof = np.nanmedian(flat[r0:r1], axis=0)
        good = prof > frac * np.nanpercentile(prof, 95)
        if not good.any():
            raise ValueError("No illuminated columns found in flat")
        # largest contiguous run of True
        edges = np.diff(np.concatenate([[0], good.astype(int), [0]]))
        starts = np.where(edges == 1)[0]
        stops = np.where(edges == -1)[0] - 1
        k = int(np.argmax(stops - starts))
        return cls(int(starts[k]), int(stops[k]), n_rows, n_cols, bin_x=binning[0], bin_y=binning[1])

    def slit_mask(self) -> np.ndarray:
        """Boolean mask, True outside the illuminated slit."""
        m = np.ones(self.shape, dtype=bool)
        m[:, self.col_min:self.col_max + 1] = False
        return m

    def to_dict(self) -> dict:
        return dict(col_min=self.col_min, col_max=self.col_max, n_rows=self.n_rows,
                    n_cols=self.n_cols, plate_scale=self.plate_scale)
