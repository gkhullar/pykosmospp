"""006: two exposures at two telescope positions, from raw frames to one spectrum, using only what the pipeline prints."""

import re
import shlex
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from src import cli
from src.conventions import KOSMOS_PLATE_SCALE
from tests.fixtures.synthetic_data import (EMISSION_LINE, SOURCE_COLUMNS, generate_science_frame, generate_test_dataset, source_flux, _sky_spectrum)

OFFSET = 10.0                         # arcsec
SNR = (3.0, 0.6)                      # per row: a bright and a faint source


@pytest.fixture(scope="module")
def stacked(tmp_path_factory):
    base = tmp_path_factory.mktemp("stack")
    generate_test_dataset(base / "night", num_bias=5, num_flat=2, num_science=0)
    for n, offset in ((31, 0.0), (32, OFFSET)):
        generate_science_frame(base / "night" / "science" / f"science.{n:04d}.fits", num_traces=2, trace_snr=SNR, seed=n, number=n, offset=offset,
                               pointing=True, hot_columns=8.0)
    out = base / "out"
    assert cli.main([str(base / "night"), "--output-dir", str(out)]) == cli.EXIT_SUCCESS
    before = {p: p.read_bytes() for p in (out / "reduced_2d").iterdir()}
    assert cli.main(["stack", str(out)]) == cli.EXIT_SUCCESS
    assert all(p.read_bytes() == b for p, b in before.items())                                   # FR-001
    return out


def page_of(stacked):
    path = next((stacked / "stacks" / "review").glob("stack_*_review.html"))
    return path, path.read_text()


def test_group_and_shift(stacked):
    t = Table.read(stacked / "stacks" / "groups.csv")
    assert list(t["frame"]) == ["science.0031", "science.0032"] and len(set(t["group"])) == 1
    assert t["shift"][1] == pytest.approx(OFFSET / KOSMOS_PLATE_SCALE, abs=1.0) and t["shift_source"][1] == "trace"


def test_page_names_every_strip(stacked):
    _, text = page_of(stacked)
    for label in ("SKY STACK", "POSITION A", "POSITION B", "DETECTOR at position A", "DETECTOR at position B", "A MINUS B", "dark copies", "z per telescope position"):
        assert label in text, label
    assert 'href="../../review/science.0031_review.html"' in text
    columns = [float(c) for c in re.findall(r'data-column="([\d.]+)"', text)]
    assert all(min(abs(c - x) for c in columns) <= 6 for x in SOURCE_COLUMNS)


def test_blind_page_hides_the_evidence(stacked):
    from src.quality.review_page import review_frame
    path, _ = page_of(stacked)
    name = path.name[:-len("_review.html")]
    text = review_frame(stacked / "stacks", name, blind=True).read_text()
    assert "z per telescope position" not in text and "z joint" not in text
    review_frame(stacked / "stacks", name)


def test_marks_on_the_stack_give_one_spectrum(stacked, tmp_path, capsys):
    path, text = page_of(stacked)
    name, when = re.search(r'FILE="([^"]+)",OBS="([^"]+)"', text).groups()
    columns = [float(c) for c in re.findall(r'data-column="([\d.]+)"', text)]
    best = {min(columns, key=lambda c: abs(c - x)) for x in SOURCE_COLUMNS}
    lines = [f'{c},{"real" if c in best else "not_real"},,"",{when}' for c in columns]
    (tmp_path / name).write_text("column,decision,same_as,note,date_obs\n" + "\n".join(lines) + "\n")
    command = shlex.split(re.search(r'<code id="cmd">([^<]+)</code>', text).group(1).replace("~/Downloads", str(tmp_path)).replace("&#x27;", "'"))
    capsys.readouterr()
    assert cli.main(command[1:]) == cli.EXIT_SUCCESS
    assert "none needs review" in capsys.readouterr().out
    files = sorted((stacked / "stacks" / "spectra_1d").glob("*.fits"))
    assert len(files) == 2
    sky = float(np.median(_sky_spectrum(1800.0)))
    for f, x, snr in zip(files, SOURCE_COLUMNS, SNR):
        t = Table.read(f)
        assert abs(t.meta["TRCX"] - x) <= 3 and t.meta["STACKFR"] == "science.0031,science.0032" and t.meta["REVSTAT"] == "complete"
        ok = t["good"] & (np.abs(t["wavelength"] - EMISSION_LINE) > 60) & (t["wavelength"] > 5600) & (t["wavelength"] < 7200)
        w = 1 / t["error"][ok] ** 2
        assert np.sum(t["flux"][ok] * w) / np.sum(w) == pytest.approx(source_flux(snr, sky), rel=0.05 if snr > 1 else 0.10)
        line = np.abs(t["wavelength"] - EMISSION_LINE) < 40
        assert abs(np.average(t["wavelength"][line], weights=np.clip(t["flux"][line], 0, None)) - EMISSION_LINE) < 2.0
    assert fits.getval(next((stacked / "stacks" / "reduced_2d").glob("*.fits")), "REVSTAT") == "complete"
    assert cli.main(command[1:]) == cli.EXIT_SUCCESS                                             # the same file again
    assert len(list((stacked / "stacks" / "spectra_1d").glob("*.fits"))) == 2


def test_a_night_without_repeats_says_so(tmp_path, capsys):
    from src.extraction.stack import run_stack
    with pytest.raises(FileNotFoundError):
        run_stack(Path(tmp_path))
