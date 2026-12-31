"""Compare two reductions of the same frames value by value (005 SC-005).

    python scripts/compare_products.py OLD_DIR NEW_DIR

Exit status 0 if every candidate table, spectrum and 2D frame of OLD_DIR has the same values in NEW_DIR.
"""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table


def same(a, b) -> bool:
    a, b = np.ma.filled(np.ma.asarray(a), 0), np.ma.filled(np.ma.asarray(b), 0)
    return a.shape == b.shape and (np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else np.array_equal(a, b))


def main(old: Path, new: Path) -> int:
    bad = n = 0
    for f in sorted(old.rglob("*")):
        rel = f.relative_to(old)
        if rel.parts[0] == "images" or not (f.suffix == ".fits" or f.name.endswith("_candidates.ecsv")):
            continue
        n += 1
        if not (new / rel).exists():
            print(f"missing: {rel}")
            bad += 1
            continue
        if f.suffix == ".ecsv" or rel.parts[0] == "spectra_1d":
            a, b = Table.read(f), Table.read(new / rel)
            differ = [c for c in a.colnames if c not in b.colnames or not same(a[c], b[c])]
        else:
            with fits.open(f) as a, fits.open(new / rel) as b:
                differ = [x.name for x, y in zip(a, b) if x.data is not None and not same(x.data, y.data)]
        if differ:
            print(f"different: {rel}: {', '.join(differ)}")
            bad += 1
    extra = [f for f in new.glob("spectra_1d/*.fits") if not (old / f.relative_to(new)).exists()]
    for f in extra:
        print(f"only in the new reduction: {f.name}")
    print(f"{n} files compared, {bad + len(extra)} differ")
    return int(bool(bad or extra))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
