#!/usr/bin/env python
"""Compare extraction and warnings with the observer's marks (004/T025).

    python scripts/score_marks.py tests/fixtures/truth/held_out/2025-03-03.csv
"""

import argparse
import csv

FLAGS = ("defective_column", "beside_negative", "shares_light", "nearly_straight")


def score(path) -> dict:
    """``decision -> {total, extracted, <flag>...}``; ``z`` holds the largest significance of every row."""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            d = out.setdefault(r["decision"], dict(total=0, extracted=0, z=[], **{k: 0 for k in FLAGS}))
            d["total"] += 1
            d["extracted"] += r["extracted"] == "1"
            d["z"].append(max([float(r[k]) for k in ("z_loop", "z_joint") if r[k]], default=0.0))
            for k in FLAGS:
                d[k] += k in r["flags"].split("|")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("marks")
    names = ("total", "extracted") + FLAGS
    result = score(ap.parse_args(argv).marks)
    print(f"{'':10}" + "".join(f"{n:>18}" for n in names) + f"{'median z':>10}")
    for k in ("real", "not_real", "same", "unsure"):
        if k in result:
            z = sorted(result[k]["z"])
            print(f"{k:10}" + "".join(f"{result[k][n]:>18}" for n in names) + f"{z[len(z) // 2]:10.1f}")


if __name__ == "__main__":
    main()
