"""Write a small synthetic KOSMOS night for practice: a bright source, a faint one and a detector defect.

    python scripts/practice_night.py practice/raw
    kosmos-reduce practice/raw --output-dir practice/reduced

Used by the tutorial docs/source/tutorials/review.rst, which says what is in the frame.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.fixtures.synthetic_data import HOT_COLUMNS, SOURCE_COLUMNS, generate_test_dataset  # noqa: E402

SNR = (8.0, 0.5)          # per row: bright and faint source
HOT = 5.0                 # electrons per pixel in the hot columns

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path, help="new folder for the raw frames")
    folder = p.parse_args().folder
    if folder.exists() and any(folder.iterdir()):
        sys.exit(f"{folder} is not empty")
    files = generate_test_dataset(folder, trace_snr=SNR, hot_columns=HOT, seed=1)
    print(f"{sum(map(len, files.values()))} frames in {folder}. Sources at columns {SOURCE_COLUMNS[0]:.0f} (S/N {SNR[0]} per row) and "
          f"{SOURCE_COLUMNS[1]:.0f} (S/N {SNR[1]}); hot columns {HOT_COLUMNS[0]}-{HOT_COLUMNS[1]}")
