"""Add faint sources to every raw frame of a real group, reduce, stack, mark and extract them (006 SC-001 to SC-003).

    python scripts/stack_recovery.py SORTED_NIGHT REDUCED GROUP OUT.csv [--seed 1] [--snr 20 20 20 20 20 20] [--processes 3]

REDUCED is a normal reduction on which ``kosmos-reduce stack`` was run: its ``stacks/groups.csv`` gives the frames of GROUP and their shifts.
``--snr`` is S/N_opt in the average frame of the group, from the variance and mask of the reduced frames. The sources have the same light in
every frame, scaled with exposure time, and move with the telescope. They enter the raw frames, so everything acts on them. No image is used.
Places keep 12 detector px from candidates with z >= 8 of any frame, 40 px from those with z > 100, and 60 px from each other; this rule was
fixed before the first run. ``flux_ratio`` is measured over added flux; ``added_ratio`` the same after subtracting what the frames show at
that place without added light. Nothing in SORTED_NIGHT or REDUCED is changed.
"""

import argparse
import csv
import logging
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.source_recovery import places  # noqa: E402
from src.conventions import KOSMOS_PLATE_SCALE  # noqa: E402
from src.extraction.review import decisions_path, write_decisions  # noqa: E402
from src.extraction.stack import extract_stack, lit_columns, load_frames, read_groups, run_stack, set_shifts, write_groups  # noqa: E402
from src.io.config import load_config  # noqa: E402


def reduce_one(job):
    from src.pipeline import PipelineRunner
    logging.disable(logging.WARNING)
    night, out, config, frame = job
    PipelineRunner(night, out, config=config, science=[frame]).run()


def mean_flux(paths) -> dict:
    """Column -> (weighted mean flux, its error, number of frames) of combined spectra."""
    out = {}
    for t in (Table.read(p) for p in paths if p.suffix == ".fits"):
        ok = np.isfinite(t["flux"]) & np.isfinite(t["error"]) & (t["error"] > 0)
        w = 1 / np.asarray(t["error"][ok], float) ** 2
        out[t.meta["TRCX"]] = np.sum(w * t["flux"][ok]) / w.sum(), 1 / np.sqrt(w.sum()), len(t.meta["STACKFR"].split(","))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("night", type=Path)
    p.add_argument("reduced", type=Path)
    p.add_argument("group")
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--snr", type=float, nargs="+", default=[20.0] * 6)
    p.add_argument("--fwhm", type=float, default=1.8, help="arcsec")
    p.add_argument("--groups", type=Path, help="edited groups file; shifts are measured again (default: that of REDUCED/stacks)")
    p.add_argument("--processes", type=int, default=3)
    a = p.parse_args(argv)
    logging.disable(logging.WARNING)
    rng = np.random.default_rng(a.seed)
    group = next(g for g in read_groups(a.groups or a.reduced / "stacks" / "groups.csv", load_frames(a.reduced)) if g[0].group == a.group)
    response = fits.getdata(a.reduced / "calibrations" / "flat_response.fits").astype(float)
    response = np.where(np.isfinite(response), response, 0)
    bx = group[0].binning[0]
    time = np.array([float(f.header["EXPTIME"]) for f in group])
    share, edges, taken, strength, tracks = time / time.mean(), [], [], [], []
    for f in group:
        c0, c1 = lit_columns(f.sky)
        edges.append((c0 + f.shift, c1 + f.shift))
        for r in f.rows:
            z = np.nanmax([r["z_loop"], r["z_joint"], 0.0])
            if z >= 8:
                taken.append(r["column"] + f.shift)
                strength.append(z)
            tracks.append((z if r["extracted"] else -1.0, r["track"]))
    n, m = response.shape
    best = max(tracks, key=lambda t: t[0])[1]
    lean, sigma = best - best[n // 2], a.fwhm / KOSMOS_PLATE_SCALE / bx / 2.355
    x = places((int(max(e[0] for e in edges)), int(min(e[1] for e in edges))), np.array(taken), strength, len(a.snr), rng, bx)
    col, unit = np.arange(m)[None], np.zeros((len(group), len(x)))          # S/N_opt for one electron per row in the average frame

    def shape(x0, f):
        return np.exp(-0.5 * ((col - (x0 - f.shift) - lean[:, None]) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    for i, f in enumerate(group):
        good, var = ~f.mask & (f.variance > 0), f.variance
        for j, x0 in enumerate(x):
            unit[i, j] = share[i] * np.sqrt((shape(x0, f) ** 2 / np.where(good, var, np.inf)).sum())
    flux = np.array(a.snr) / np.sqrt((unit ** 2).mean(axis=0))
    ideal = flux * np.sqrt((unit ** 2).sum(axis=0))
    with tempfile.TemporaryDirectory() as tmp:
        night, out = Path(tmp) / "night", Path(tmp) / "out"
        for kind in ("biases", "flats", "arcs", "science"):
            (night / kind).mkdir(parents=True)
            for f in (a.night / kind).glob("*.fits") if kind != "science" else ():
                (night / kind / f.name).symlink_to(f.resolve())
        for f, s in zip(group, share):
            light = sum(s * v * shape(x0, f) for v, x0 in zip(flux, x))
            with fits.open(a.night / "science" / f"{f.name}.fits", ignore_missing_end=True) as h:
                data = h[0].data.astype(float)
                data[:, :m] += rng.poisson(light * response) / f.header["GAIN"]
                fits.writeto(night / "science" / f"{f.name}.fits", np.rint(data).astype("i4"), h[0].header, output_verify="silentfix")
        config = load_config(Path(__file__).resolve().parents[1] / "config" / "kosmos_defaults.yaml")
        config["review"]["enabled"] = False
        jobs = [(night, out, config, f.name) for f in group]
        with ProcessPoolExecutor(a.processes, mp_context=get_context("spawn")) as pool:
            list(pool.map(reduce_one, jobs))
        single = load_frames(out)
        for f in single:                                    # the same frames, with shifts measured on the new frames
            f.group = a.group
        set_shifts(single)
        write_groups(out / "groups.csv", [single])
        stack = run_stack(out, config=config, groups_file=out / "groups.csv")[0]
        first, zero = stack.frames[0].name, {f.name: f.shift for f in group}
        x = x - zero[first]
        shifts = ", ".join(f"{f.name} {f.shift:+.1f} ({f.shift_source}; used {zero[f.name] - zero[first]:+.1f})" for f in stack.frames)
        print("Shifts measured again: " + shifts)
        defects = [sum("defective_column" in r["flags"] for r in f.rows) for f in single]
        print(f"Candidates on defective columns: single frames {defects}, stack {sum('defective_column' in r['flags'] for r in stack.candidates)}")
        print(f"Candidates: single frames {[len(f.rows) for f in single]}, stack {len(stack.candidates)}")
        rows, marks = [], []
        for x0, snr, v, top in zip(x, a.snr, flux, ideal):
            near = [r for r in stack.candidates if abs(r["column"] - x0) <= 6 / bx]
            r = min(near, key=lambda r: abs(r["column"] - x0), default=None)
            in_one = sum(any(abs(q["column"] - (x0 - (zero[f.name] - zero[first]))) <= 6 / bx for q in f.rows) for f in single)
            rows.append(dict(group_frames=len(group), seed=a.seed, column=round(float(x0), 1), snr_frame=snr, electrons_per_row=round(float(v), 2),
                             listed_stack=r is not None, listed_frames=in_one, z_joint=round(float(r["z_joint"]), 1) if r else ""))
            if r is not None:
                marks.append(dict(column=round(float(r["column"]), 1), decision="real", note=""))
        write_decisions(decisions_path(out / "stacks", stack.name), marks, stack.frames[0].header["DATEOBS"])
        # the same places without added light: an empty part of a real field is never quite empty
        plain, bare = Path(tmp) / "plain", Path(tmp) / "bare"
        shutil.copytree(night, plain, symlinks=True)
        for f in group:
            shutil.copyfile(a.night / "science" / f"{f.name}.fits", plain / "science" / f"{f.name}.fits")
        shutil.copytree(out / "stacks", bare / "stacks", symlinks=True)
        for path in out.glob("provenance_*.yaml"):
            (bare / path.name).write_text(path.read_text().replace(str(night), str(plain)).replace(str(night.resolve()), str(plain.resolve())))
        found, before = mean_flux(extract_stack(out / "stacks", stack.name, processes=a.processes)), \
            mean_flux(extract_stack(bare / "stacks", stack.name, processes=a.processes))
        for column, (got, error, used) in found.items():
            j = int(np.argmin(np.abs(x - column)))
            base = next((v for c, v in before.items() if abs(c - column) < 1), (np.nan, np.nan, 0))
            rows[j].update(flux_ratio=round(float(got / flux[j]), 3), added_ratio=round(float((got - base[0]) / flux[j]), 3),
                           snr_ratio=round(float(flux[j] / error / ideal[j]), 3), frames_used=used)
    keys = list(rows[0]) + ["flux_ratio", "added_ratio", "snr_ratio", "frames_used"]
    for r in rows:
        print({k: r.get(k, "") for k in keys})
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(dict.fromkeys(keys)), restval="")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
