"""Gain, read noise and saturation of KOSMOS from pairs of raw flats and biases (005 FR-007).

    python scripts/photon_transfer.py BIAS_DIR FLAT [FLAT ...]

Method (Massey, CCD reductions): the variance of the difference of two equal flats grows with the level as level / gain + noise^2.
Levels are taken from small boxes; each flat is first scaled to the other one per box, so that a change of the lamp cancels.
Prints, per amplifier, the gain in levels, the read noise, and the level above which the variance stops growing.
"""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.calibration.detector import amplifier_sections  # noqa: E402
from src.io.inventory import read_header, setup_name, setup_of  # noqa: E402

BOX = (16, 16)


def boxes(a):
    r, c = a.shape[0] // BOX[0], a.shape[1] // BOX[1]
    return a[:r * BOX[0], :c * BOX[1]].reshape(r, BOX[0], c, BOX[1]).transpose(0, 2, 1, 3).reshape(r * c, -1)


def robust_var(a):
    """Variance per box from the interquartile range; cosmic rays do not matter."""
    q = np.percentile(a, [25, 75], axis=1)
    return ((q[1] - q[0]) / 1.349) ** 2


def pair(a, b, half: slice, over: slice):
    """(level, variance of one frame) per box of the data section."""
    x, y = (f[:, half].astype(float) - np.median(f[:, over], axis=1)[:, None] for f in (a, b))
    X, Y = boxes(x), boxes(y)
    mx, my = X.mean(axis=1), Y.mean(axis=1)
    ratio = (mx / np.where(np.abs(my) < 1, np.nan, my))[:, None]
    slope = np.abs(X - mx[:, None]).max(axis=1)
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(ratio[:, 0]) & (mx > 200) & (slope < 0.35 * mx)
    diff = X[ok] - ratio[ok] * Y[ok]
    return 0.5 * (mx + my)[ok], robust_var(diff) / (1 + ratio[ok, 0] ** 2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bias_dir", type=Path)
    p.add_argument("flats", nargs="+", type=Path)
    a = p.parse_args()
    head = read_header(a.flats[0])
    biases = sorted(f for f in a.bias_dir.glob("*.fits"))[:8]
    sections = amplifier_sections(head)
    print(setup_name(setup_of(head)), f"{len(a.flats)} flats, {len(biases)} biases")
    flats, bias = [fits.getdata(f) for f in a.flats], [fits.getdata(f).astype(float) for f in biases]
    for amp, (data, over) in enumerate(sections):
        noise = np.median([np.sqrt(np.median(robust_var(boxes(x[:, data] - y[:, data])))) / np.sqrt(2)
                           for x, y in zip(bias[::2], bias[1::2])])
        parts = [pair(x, y, data, over) for x, y in itertools.combinations(flats, 2)]
        level, var = (np.concatenate(v) for v in zip(*parts))
        print(f"amplifier {amp + 1}: read noise {noise:.1f} ADU, highest value {max(f[:, data].max() for f in flats)} ADU")
        edges = np.append(np.geomspace(500, 1e5, 12), np.arange(1.15e5, 2.7e5, 1.5e4))
        for lo, hi in zip(edges[:-1], edges[1:]):
            use = (level >= lo) & (level < hi)
            if use.sum() < 20:
                continue
            m, v = np.median(level[use]), np.median(var[use])
            print(f"  {m:9.0f} ADU: gain {m / max(v - noise ** 2, 1e-9):.3f} e-/ADU, read noise {noise * m / max(v - noise ** 2, 1e-9):.1f} e-   ({use.sum()} boxes)")


if __name__ == "__main__":
    main()
