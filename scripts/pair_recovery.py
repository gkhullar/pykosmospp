#!/usr/bin/env python
"""Injection-recovery for blended pairs (007 SC-001, SC-003, SC-004): are both objects listed, and is each flux right?

    python scripts/pair_recovery.py REDUCED/reduced_2d/science.0001_skysub.fits [--out results.ecsv]

Pairs are added to the sky-subtracted frame at positions without candidates; losses in the sky fit are therefore not included. The
image is simulated: it shows the pair, the slit placement is wrong by a random shift of up to 5 columns, and the search is
represented by one entry at the light centre of the blend. S/N_opt is that of the fainter object alone, over the whole frame.
Columns "empty": the image shows a companion that sends no light (false alarm test).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.extraction.image_candidates import add_image_candidates, extract_groups  # noqa: E402
from src.extraction.review import traces_to_extract  # noqa: E402
from src.quality.field_image import FieldImage  # noqa: E402
from src.quality.slit_identify import SlitSolution  # noqa: E402

SIGMA, SCALE, PIX = 4.5, 0.259, 0.262          # px, set by --fwhm; arcsec


def unit(track, n_cols):
    x = np.arange(n_cols)[None]
    return np.exp(-0.5 * ((x - track[:, None]) / SIGMA) ** 2) / (SIGMA * np.sqrt(2 * np.pi))


def image_of(offsets, strengths, rng, n=1001):
    yy, xx = np.indices((n, n)) - n // 2
    s = SIGMA * SCALE / PIX
    im = sum(f * np.exp(-0.5 * (xx ** 2 + (yy - o * SCALE / PIX) ** 2) / s ** 2) for o, f in zip(offsets, strengths))
    return FieldImage(np.array([im + rng.normal(0, 0.004, im.shape)]), ["r"], 0.0, 0.0, 0.02, [22.5], "simulated")


def trial(data, var, mask, x, gap, snr, ratio, light, rng):
    """One pair: bright object at ``x``, companion ``gap`` columns lower and ``ratio`` times as bright."""
    n, n_cols = data.shape
    lean = rng.uniform(4, 16)
    tb, tf = (c + lean * np.linspace(-0.5, 0.5, n) for c in (x, x - gap))
    shape = unit(tf, n_cols)
    flux = snr / np.sqrt((shape ** 2 / np.where(mask | (var <= 0), np.inf, var)).sum())           # e- per row, companion
    added = flux * ratio ** -1 * unit(tb, n_cols) + (flux * shape if light else 0)
    frame = data + rng.poisson(np.maximum(added, 0))
    centre = x - (gap * ratio / (1 + ratio) if light and gap < 14 else 0)
    row = dict(column=centre, found_by="loop", status="CONFIRMED", z_loop=snr / ratio / 3, z_joint=np.nan, fwhm=10.0, n_negative=0,
               flags=[], track=tb - x + centre, trace=None, extracted=False, decision="", note="")
    slit = SlitSolution(0.0, 0.0, SCALE, 1, 0.0, x + rng.uniform(-5, 5), 0.8, 0.5, 0.0, 0.0, True, int(x - 300), int(x + 300))
    rows = [row]
    add_image_candidates(rows, image_of((0, -gap), (1.0, ratio), rng), slit, frame, var + added, mask, [])
    new = [r for r in rows[1:] if abs(r["column"] - (x - gap)) <= 4]
    out = dict(gap=gap, snr=snr, light=light, listed=bool(new), z=new[0]["z_image"] if new else np.nan, dx=new[0]["column"] - x + gap if new else np.nan,
               companion=np.nan, bright=np.nan)
    if new and light:
        row["decision"] = new[0]["decision"] = "real"
        traces_to_extract([], rows)
        part = extract_groups(rows, frame, var + added, mask, reach=24)
        for name, r, true in (("companion", new[0], flux), ("bright", row, flux / ratio)):
            if id(r) in part:
                f, e = part[id(r)]["flux"], part[id(r)]["error"]
                ok = np.isfinite(f) & np.isfinite(e) & (np.abs(f - np.nanmedian(f)) < 8 * e)
                out[name] = float((f[ok] / e[ok] ** 2).sum() / (1 / e[ok] ** 2).sum() / true)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frame", type=Path)
    ap.add_argument("--places", type=int, nargs="+", default=[575, 1120, 1210, 1430], help="columns of the bright object, away from candidates")
    ap.add_argument("--ratio", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--fwhm", type=float, default=2.7, help="arcsec, of both objects, in the image and on the detector")
    a = ap.parse_args(argv)
    global SIGMA
    SIGMA = a.fwhm / 2.355 / SCALE
    with fits.open(a.frame) as h:
        data, var, mask = h["SKYSUB"].data.astype(float), h["VARIANCE"].data.astype(float), h["MASK"].data > 0
    res = []
    for i, x in enumerate(a.places):
        for j, gap in enumerate((12, 16, 20)):
            for k, (snr, light) in enumerate(((10, True), (15, True), (20, True), (30, True), (60, True), (30, False))):
                res.append(trial(data, var, mask, x, float(gap), snr, a.ratio, light, np.random.default_rng([a.seed, i, j, k])))
    t = Table(rows=res)
    print(f"{'separation':>10} {'S/N_opt':>8} {'listed':>8} {'z':>6} {'shift':>6} {'flux companion':>16} {'flux bright':>14}")
    for gap in (12, 16, 20):
        for snr, light in ((10, True), (15, True), (20, True), (30, True), (60, True), (30, False)):
            q = t[(t["gap"] == gap) & (t["snr"] == snr) & (t["light"] == light)]
            m = lambda c: np.nanmedian(q[c]) if np.isfinite(q[c]).any() else np.nan                      # noqa: E731
            s = lambda c: 0.5 * np.ptp(np.nan_to_num(q[c], nan=m(c))) if np.isfinite(q[c]).any() else np.nan          # noqa: E731
            print(f"{gap:>10} {snr if light else 'empty':>8} {q['listed'].sum():>4}/{len(q)} {m('z'):6.1f} {m('dx'):+6.1f} "
                  f"{m('companion'):9.2f} +-{s('companion'):4.2f} {m('bright'):9.2f} +-{s('bright'):4.2f}")
    if a.out:
        t.write(a.out, overwrite=True)


if __name__ == "__main__":
    main()
