"""Test the wavelength solution of every arc set of a sorted night at five places along the slit (005 SC-001).

    python scripts/arc_check.py SORTED_NIGHT

SORTED_NIGHT comes from ``kosmos-reduce inventory --sort``. Each line used is left out once and predicted from the others. Prints one row
per arc set and place, then the largest difference between the first and the last set (flexure).
"""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from numpy.polynomial import chebyshev as C

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.calibration.detector import combine_bias, subtract_bias  # noqa: E402
from src.conventions import SlitGeometry, binned, frame_binning  # noqa: E402
from src.io.inventory import arc_sets, lamps_of, read_header, setup_name, setup_of, template_of  # noqa: E402
from src.wavelength.arc import extract_along_trace, fit_arc  # noqa: E402

PLACES = (0.05, 0.25, 0.5, 0.75, 0.95)
LIMIT = {1: 0.2, 2: 0.3}               # Angstrom, by binning


def left_out(fit, n, order):
    """RMS error of lines that did not take part in the fit."""
    u, lam = 2.0 * fit.rows[fit.used] / (n - 1) - 1.0, fit.wavelengths[fit.used]
    keep = ~np.eye(u.size, dtype=bool)
    return float(np.sqrt(np.mean([(lam[i] - C.chebval(u[i], C.chebfit(u[k], lam[k], order))) ** 2 for i, k in enumerate(keep)])))


def main(folder: Path, order: int = 5) -> int:
    paths = {k: sorted((folder / k).glob("*.fits")) for k in ("biases", "flats", "arcs")}
    if not paths["biases"]:
        sys.exit(f"{folder} holds no bias frames; link those of another night with the same binning")
    heads = [read_header(p) for p in paths["arcs"]]
    bias, _ = combine_bias([fits.getdata(p) for p in paths["biases"][:10]], [read_header(p) for p in paths["biases"][:10]])
    (bx, by), (arm, grating) = frame_binning(heads[0]), template_of(heads[0])
    g = SlitGeometry.from_flat(subtract_bias(fits.getdata(paths["flats"][-1]), bias, fits.getheader(paths["flats"][-1])), binning=(bx, by))
    print(f"{setup_name(setup_of(heads[0]))}, template {arm} {grating}, polynomial order {order}")
    print(f"{'arcs':38s} {'column':>6} {'corr.':>6} {'next':>6} {'shift':>6} {'lines':>6} {'scatter':>8} {'left out':>9} {'range':>12} {'widest gap':>18}")
    worst, first = 0.0, {}
    for s in arc_sets(heads):
        frames = {}
        for i in s:
            frames.setdefault(lamps_of(heads[i]), []).append(subtract_bias(fits.getdata(paths["arcs"][i]), bias, fits.getheader(paths["arcs"][i])))
        name = "+".join(paths["arcs"][i].name.split(".")[-2] for i in s)
        for place in PLACES:
            x = g.col_min + place * (g.col_max - g.col_min)
            sol = fit_arc({k: extract_along_trace(np.mean(v, axis=0), np.full(g.n_rows, x), binned(4, bx)) for k, v in frames.items()},
                          grating=grating, arm=arm, bin_rows=by, order=order)
            error, lam = left_out(sol.line_fit, g.n_rows, order), np.sort(sol.line_fit.wavelengths[sol.line_fit.used])
            k, worst = int(np.argmax(np.diff(lam))), max(worst, error)
            wave = sol.wavelength(np.arange(g.n_rows))
            print(f"{name:38s} {x:6.0f} {sol.template_corr:6.2f} {sol.template_next:6.2f} {sol.template_lag:+6d} {sol.n_lines_identified:6d} "
                  f"{sol.rms_residual:8.3f} {error:9.3f} {wave.min():6.0f}-{wave.max():<5.0f} {lam[k + 1] - lam[k]:5.0f} at {lam[k]:.0f}-{lam[k + 1]:.0f}")
            first.setdefault(place, []).append(wave)
    moved = max(float(np.abs(w[-1] - w[0]).max()) for w in first.values())
    passed = worst <= LIMIT[by]
    print(f"worst left-out error {worst:.2f} A, limit {LIMIT[by]} A: {'passed' if passed else 'FAILED'}; "
          f"first to last arc set: up to {moved:.2f} A")
    return int(not passed)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
