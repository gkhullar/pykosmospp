"""003 US2 on a real night: a decision file changes what is extracted, and is recorded in the products."""

from pathlib import Path

import numpy as np
import yaml
from astropy.io import fits
from astropy.table import Table

from src.extraction.review import decisions_path, write_decisions
from src.pipeline import PipelineRunner

DATA = Path(__file__).resolve().parents[2] / "data_tests"


def test_decisions_are_obeyed_and_recorded(tmp_path):
    frame = "science.0028"
    # by default column 1292 is extracted and 1171 (joint search only, z = 5) is not
    write_decisions(decisions_path(tmp_path, frame), [dict(column=1292.0, decision="not_real", note="test"),
                                                      dict(column=1171.0, decision="real", note="")])
    result, = PipelineRunner(DATA, tmp_path, science=[frame]).run()
    columns = {round(s.meta["TRCX"]): s.meta["REVIEW"] for s in result.spectra}
    assert any(abs(c - 1171) <= 6 and v == "real" for c, v in columns.items())
    assert not any(abs(c - 1292) <= 6 for c in columns)
    assert sum(v == "" for v in columns.values()) == 4                       # the other four are untouched

    files = list((tmp_path / "spectra_1d").glob(f"{frame}_x*.fits"))
    assert sorted(fits.getval(f, "REVIEW", ext=1) for f in files) == ["", "", "", "", "real"]
    record, = tmp_path.glob("provenance_*.yaml")                             # constitution III
    record = yaml.safe_load(record.read_text())
    assert record["config"]["joint"]["snr_thresh"] == 5.0 and record["files"]["science"][0].endswith("science.0028.fits")
    assert {"numpy", "scipy", "astropy", "pykosmospp"} <= set(record["versions"])
    assert fits.getval(files[0], "PIPEVER", ext=1) == record["versions"]["pykosmospp"]
    table = Table.read(tmp_path / "review" / f"{frame}_candidates.ecsv")
    assert set(np.array(table["decision"].filled(""))[~np.array(table["extracted"])]) == {"", "not_real"}
    page = (tmp_path / "review" / f"{frame}_review.html").read_text()
    assert page.count('class="card"') == len(table) and "No image was chosen" in page
