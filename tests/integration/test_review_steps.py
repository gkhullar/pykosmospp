"""004 SC-001, SC-003: from a crowded slit to all its spectra, using only what the pipeline prints."""

import re
import shlex
from pathlib import Path

import numpy as np
from astropy.io import fits

from src import cli

DATA = Path(__file__).resolve().parents[2] / "data_tests"
FRAME, GAIN, NOISE = "science.0025", 0.6, 6.3
KNOWN = (917.0, 944.0, 880.0, 1015.0, 1293.0)
ADDED = (575.0, 640.0, 1120.0, 1190.0, 1410.0, 1560.0)          # empty parts of the slit


def crowded_night(folder, snr=100.0):
    """The real night, with six curved sources of the given S/N_opt added to the raw science frame."""
    for kind in ("biases", "flats", "arcs", "science"):
        (folder / kind).mkdir(parents=True)
        for f in (DATA / kind).glob("*.fits"):
            if kind != "science":
                (folder / kind / f.name).symlink_to(f)
    raw, head = fits.getdata(DATA / "science" / f"{FRAME}.fits", header=True)
    rng = np.random.default_rng(4)
    u = np.linspace(-1, 1, raw.shape[0])[:, None]
    sky = np.clip(raw[:, :2048].astype(float) - 3300, 0, None) * GAIN
    model = np.zeros(sky.shape)
    for x in ADDED:
        s = np.exp(-0.5 * ((np.arange(2048) - x - 8.5 * u - 2 * (1 - u ** 2)) / 2.3) ** 2)
        model += s * snr / np.sqrt((s ** 2 / (sky + NOISE ** 2)).sum())
    data = raw.astype(float)
    data[:, :2048] += rng.poisson(model) / GAIN
    fits.writeto(folder / "science" / f"{FRAME}.fits", np.round(data).astype("i4"), head)
    return folder


def test_follow_the_printed_steps(tmp_path, capsys, monkeypatch):
    night, out, home = crowded_night(tmp_path / "night"), tmp_path / "my output", tmp_path / "home"
    (home / "Downloads").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    assert cli.main([str(night), "--output-dir", str(out)]) == cli.EXIT_SUCCESS               # step 1
    printed = capsys.readouterr().out
    index = Path(re.search(r"^1\. Open +(.*)$", printed, re.M).group(1))
    command = shlex.split(re.search(r"^3\. Run +(.*)$", printed, re.M).group(1))
    assert "1 need your review" in printed and "not reviewed" in printed
    first = list((out / "spectra_1d").glob("*.fits"))
    assert all(fits.getval(f, "REVSTAT", ext=1) == "none" for f in first)

    page = index.parent / re.search(r'href="([^"]+_review.html)"', index.read_text()).group(1)  # step 2
    text = page.read_text()
    columns = [float(c) for c in re.findall(r'data-column="([\d.]+)"', text)]
    wanted = KNOWN + ADDED
    assert all(min(abs(c - x) for c in columns) <= 6 for x in wanted)                          # everything is on the page

    name, when = re.search(r'FILE="([^"]+)",OBS="([^"]+)"', text).groups()                     # step 3, as the button does
    best = {min(columns, key=lambda c: abs(c - x)) for x in wanted}
    lines = [f'{c},{"real" if c in best else "not_real"},,"",{when}' for c in columns]
    (home / "Downloads" / name).write_text("column,decision,same_as,note,date_obs\n" + "\n".join(lines) + "\n")

    assert command[0] == "kosmos-reduce" and cli.main(command[1:]) == cli.EXIT_SUCCESS        # step 4
    printed = capsys.readouterr().out
    assert "none needs review" in printed and "(reviewed)" in printed
    spectra = list((out / "spectra_1d").glob("*.fits"))
    got = sorted(fits.getval(f, "TRCX", ext=1) for f in spectra)
    assert len(got) == len(wanted) and all(abs(a - b) <= 6 for a, b in zip(got, sorted(wanted)))
    assert {fits.getval(f, "REVSTAT", ext=1) for f in spectra} == {"complete"}
    assert fits.getval(out / "reduced_2d" / f"{FRAME}_skysub.fits", "REVSTAT") == "complete"

    assert cli.main(command[1:]) == cli.EXIT_SUCCESS                                          # the same file again
