"""Add sources of known strength to a raw frame, reduce it, and count how many are listed (005 SC-003).

    python scripts/source_recovery.py SORTED_NIGHT REDUCED science.0001 OUT.csv [--seed 1] [--snr 15 30 30 60]

REDUCED is a normal reduction of the same frame: its variance and mask define S/N_opt, its flat response the light lost in the instrument,
its candidates the places to keep away from, its best track the shape of the traces. Sources enter the raw frame, so sky fit, mask and
searches all act on them. Nothing in SORTED_NIGHT or REDUCED is changed. No image is used, so only the two searches are tested.
"""

import argparse
import csv
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from numpy.polynomial import legendre

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.conventions import KOSMOS_PLATE_SCALE, frame_binning  # noqa: E402
from src.io.config import load_config  # noqa: E402
from src.pipeline import PipelineRunner  # noqa: E402


def places(lit, taken, z, n, rng, bx):
    """``n`` columns at least 12 detector px from candidates, 40 from those with z > 100, and 60 from each other."""
    free = [x for x in range(lit[0] + 40 // bx, lit[1] - 40 // bx) if all(abs(x - c) >= (40 if s > 100 else 12) / bx for c, s in zip(taken, z))]
    for _ in range(2000):
        x = np.sort(rng.choice(free, n, replace=False))
        if np.diff(x).min(initial=999) >= 60 / bx:
            return rng.permutation(x).astype(float) + rng.uniform(-0.5, 0.5, n)
    raise ValueError("Not enough free places on the slit; ask for fewer sources")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("night", type=Path)
    p.add_argument("reduced", type=Path)
    p.add_argument("frame")
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--snr", type=float, nargs="+", default=[15, 30, 30, 60])
    p.add_argument("--fwhm", type=float, default=1.8, help="arcsec")
    a = p.parse_args(argv)
    logging.disable(logging.WARNING)
    rng = np.random.default_rng(a.seed)
    raw = a.night / "science" / f"{a.frame}.fits"
    with fits.open(a.reduced / "reduced_2d" / f"{a.frame}_skysub.fits") as h:
        head, sky, var, mask = h[0].header, h["SKY"].data, h["VARIANCE"].data.astype(float), h["MASK"].data > 0
    response = fits.getdata(a.reduced / "calibrations" / "flat_response.fits").astype(float)
    bx, by = frame_binning(head)
    table = Table.read(a.reduced / "review" / f"{a.frame}_candidates.ecsv")
    n, m = var.shape
    level = np.median(sky[int(0.44 * n):int(0.8 * n)], axis=0)
    lit = np.flatnonzero(level > 0.3 * np.percentile(level, 90))
    u = np.linspace(-1, 1, n)
    z = np.nanmax([np.array(table["z_loop"], float), np.array(table["z_joint"], float), np.zeros(len(table))], axis=0)
    track = legendre.legval(u, np.asarray(table["track"][int(np.argmax(np.where(np.array(table["extracted"]), z, -1)))], float))
    lean, sigma = track - track[n // 2], a.fwhm / KOSMOS_PLATE_SCALE / bx / 2.355
    x = places((lit[0], lit[-1]), np.array(table["column"], float), z, len(a.snr), rng, bx)
    added, rows, col = np.zeros((n, m)), [], np.arange(m)[None]
    for x0, snr in zip(x, a.snr):
        shape = np.exp(-0.5 * ((col - x0 - lean[:, None]) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
        flux = snr / np.sqrt(np.where(mask | (var <= 0), 0, shape ** 2 / np.where(var > 0, var, 1)).sum())
        added += flux * shape
        rows.append(dict(setup=head["SETUP"], frame=a.frame, seed=a.seed, column=round(float(x0), 1), snr_opt=snr, electrons_per_row=round(flux, 1)))
    with tempfile.TemporaryDirectory() as tmp:
        night = Path(tmp) / "night"
        for kind in ("biases", "flats", "arcs", "science"):
            (night / kind).mkdir(parents=True)
            for f in (a.night / kind).glob("*.fits") if kind != "science" else ():
                (night / kind / f.name).symlink_to(f.resolve())
        with fits.open(raw, ignore_missing_end=True) as h:
            data = h[0].data.astype(float)
            data[:, :m] += rng.poisson(added * np.where(np.isfinite(response), response, 0)) / head["GAIN"]
            fits.writeto(night / "science" / raw.name, np.rint(data).astype("i4"), h[0].header, output_verify="silentfix")
        config = load_config(Path(__file__).resolve().parents[1] / "config" / "kosmos_defaults.yaml")
        config["review"]["enabled"], config["extraction"]["min_z"] = False, 1e9      # the lists are enough
        result = PipelineRunner(night, Path(tmp) / "out", config=config).run()[0]
    for r in rows:
        near = [c for c in result.candidates if abs(c["column"] - r["column"]) <= 6 / bx]
        best = max(near, key=lambda c: np.nanmax([c["z_loop"], c["z_joint"], 0]), default=None)
        r.update(listed=best is not None, z_loop=round(float(best["z_loop"]), 1) if best else "", z_joint=round(float(best["z_joint"]), 1) if best else "",
                 shift=round(best["column"] - r["column"], 1) if best else "")
        print(r)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
