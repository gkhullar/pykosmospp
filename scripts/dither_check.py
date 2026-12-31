"""Judgement-free test of the candidate list: sources move with the telescope, detector defects do not.

    python scripts/dither_check.py REDUCED_DIR "science.0001,science.0002 | science.0003,science.0004" --offset 11.5

Frames of one telescope position are joined by commas; positions are separated by ``|``. ``--offset`` is the
distance along the slit in arcsec, from the log or the header; only its sign and the last few columns are then taken from the data.
Without it the shift is measured from the candidates alone, which fails if defects outnumber the sources. Writes PREFIX.csv and PREFIX.png and prints how the flags compare. It changes no reduction.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
COLOURS = dict(sky="#2a78d6", detector="#e34948", unclear="#8a8a86")
SCALE = 0.259     # arcsec per detector column
MARKERS = dict(sky="o", detector="s", unclear="x")
LABELS = dict(sky="repeats at the shifted column (source)", detector="repeats at the same column (defect)", unclear="neither, or both")


def load(folder: Path, frame: str) -> dict:
    t = Table.read(folder / "review" / f"{frame}_candidates.ecsv")
    z = np.array([np.nanmax([a, b]) for a, b in zip(np.array(t["z_loop"], float), np.array(t["z_joint"], float))])
    flags = ["" if f is np.ma.masked else str(f) for f in t["flags"]]
    return dict(frame=frame, binx=int(t.meta.get("binx", 1)), x=np.array(t["column"], float), z=z, flags=flags, extracted=np.array([str(e) == "True" for e in t["extracted"]]))


def shift(a: dict, b: dict, expected: float = None, limit: float = None) -> float:
    """Columns from ``a`` to ``b`` that line up the most significant candidates, within 5 of +-``expected`` if given."""
    limit = 120.0 / a.get("binx", 1) if limit is None else limit
    grid = np.arange(-limit, limit + .1, .5)
    if expected is not None:
        grid = grid[np.abs(np.abs(grid) - expected) <= 5 / a.get("binx", 1)]
    score = [sum(np.exp(-.5 * (np.abs(b["x"] - x - s).min() / (3 / a.get("binx", 1))) ** 2) * min(z, 40) for x, z in zip(a["x"], a["z"])) for s in grid]
    return float(grid[int(np.argmax(score))])


def classify(positions, expected: float = None, tol: float = None):
    """Rows (frame, column, z, flags, extracted, verdict, matches at the sky shift, at the same column, frames compared)."""
    tol = 6.0 / positions[0][0].get("binx", 1) if tol is None else tol
    rows, chance, rng = [], [], np.random.default_rng(0)
    for i, group in enumerate(positions):
        others = [f for j, g in enumerate(positions) if j != i for f in g]
        for a in group:
            moves = {b["frame"]: shift(a, b, expected) for b in others}
            hit = lambda b, x: np.abs(b["x"] - x).min() <= tol
            chance.append(np.mean([all(hit(b, c) for b in others) for c in rng.uniform(a["x"].min(), a["x"].max(), 2000)]))
            for x, z, flags, ext in zip(a["x"], a["z"], a["flags"], a["extracted"]):
                sky = sum(hit(b, x + moves[b["frame"]]) for b in others)
                det = sum(hit(b, x) for b in others)
                n = len(others)
                verdict = "sky" if sky == n and det < n else "detector" if det == n and sky < n else "unclear"
                rows.append(dict(frame=a["frame"], column=round(float(x), 1), z=round(float(z), 1), extracted=bool(ext), flags=flags,
                                 verdict=verdict, at_sky_shift=sky, at_same_column=det, frames_compared=n))
    return rows, float(np.mean(chance))


def plot(rows, path, chance, bin_x=1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.quality.spectrum_plots import use_project_style
    use_project_style()
    frames = sorted({r["frame"] for r in rows})
    fig, axes = plt.subplots(len(frames), 1, figsize=(14, 1 + 2.4 * len(frames)), sharex=True, squeeze=False)
    for ax, frame in zip(axes[:, 0], frames):
        for kind in COLOURS:
            sel = [r for r in rows if r["frame"] == frame and r["verdict"] == kind]
            ax.plot([r["column"] for r in sel], [r["z"] for r in sel], MARKERS[kind], color=COLOURS[kind], ms=9, mew=2,
                    label=LABELS[kind])
        flagged = [r for r in rows if r["frame"] == frame and "defective_column" in r["flags"]]
        ax.plot([r["column"] for r in flagged], [r["z"] for r in flagged], "o", mfc="none", mec="k", ms=19, mew=1.3,
                label="flagged as defective column")
        ax.set(yscale="log", ylim=(2.5, 400), xlim=(430 / bin_x, 1700 / bin_x))
        ax.text(.985, .82, frame.replace("_", r"\_"), transform=ax.transAxes, ha="right", va="center")
    axes[-1, 0].set_xlabel("Detector column (pixels)")
    fig.supylabel("Significance", fontsize=20)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(.02, 0, 1, 1 - 1.0 / fig.get_figheight()))
    fig.savefig(path, dpi=110)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("positions")
    p.add_argument("--offset", type=float, help="arcsec between two positions")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    positions = [[load(a.folder, f.strip()) for f in g.split(",")] for g in a.positions.split("|")]
    if len(positions) < 2:
        p.error("give at least two telescope positions, separated by |")
    if a.offset is not None and len(positions) != 2:
        p.error("--offset needs exactly two positions")
    expected = None if a.offset is None else abs(a.offset) / SCALE / positions[0][0].get("binx", 1)
    rows, chance = classify(positions, expected)
    out = Path(a.out) if a.out else a.folder / "review" / "dither_check"
    with open(f"{out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    plot(rows, f"{out}.png", chance, positions[0][0].get("binx", 1))
    for f in positions[1]:
        print(f"shift {positions[0][0]['frame']} -> {f['frame']}: {shift(positions[0][0], f, expected):+.1f} columns")
    print(f"chance of a match in every compared frame: {chance:.0%}")
    for kind in COLOURS:
        sel = [r for r in rows if r["verdict"] == kind]
        print(f"{LABELS[kind]:42s} {len(sel):3d} candidates, {sum(r['extracted'] for r in sel):2d} extracted, "
              f"{sum('defective_column' in r['flags'] for r in sel):2d} flagged as defective column, "
              f"{sum('bright_star' in r['flags'] for r in sel):2d} near a bright star")


if __name__ == "__main__":
    main()
