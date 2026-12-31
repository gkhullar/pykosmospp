"""
End-to-end test of the command line on a synthetic night whose content is known (001 T114).

Raw frames go in, products are read back from disk and compared with what was put in: positions, flux, errors, wavelengths,
cosmic rays. The night is reduced once for the module.
"""

import logging
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from astropy.io import fits
from astropy.table import Table

from src.cli import EXIT_SUCCESS, main
from src.io.config import load_config
from src.pipeline import CriticalPipelineError, PipelineRunner
from tests.fixtures.synthetic_data import (EMISSION_LINE, KOSMOS_SHAPE, SLIT_COLUMNS, _sky_spectrum, cosmic_rays,
                                           generate_test_dataset, source_column, source_flux)

SEED, SNR = 0, 10.0
DEFAULTS = Path(__file__).resolve().parents[2] / "config" / "kosmos_defaults.yaml"


@pytest.fixture(scope="module")
def reduced(tmp_path_factory):
    """Raw folder, output folder, exit code and duration of one reduction from the command line."""
    folder = tmp_path_factory.mktemp("night")
    files = generate_test_dataset(folder / "raw", num_traces=2, trace_snr=SNR, seed=SEED)
    config = load_config(DEFAULTS)
    config["image_candidates"]["enabled"] = False                  # there is no sky image of a synthetic field
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    root = logging.getLogger()
    handlers, level, start = root.handlers[:], root.level, time.time()
    code = main([str(folder / "raw"), "--output-dir", str(folder / "out"), "--config", str(folder / "config.yaml"),
                 "--log-file", str(folder / "run.log")])
    seconds = time.time() - start
    root.handlers[:] = handlers
    root.setLevel(level)
    spectra = [Table.read(p, hdu=1) for p in sorted((folder / "out" / "spectra_1d").glob("*.fits"))]
    return SimpleNamespace(files=files, out=folder / "out", log=folder / "run.log", code=code, seconds=seconds, spectra=spectra,
                           name=files["science"][0].stem)


def test_exit_code_and_log(reduced):
    assert reduced.code == EXIT_SUCCESS
    assert "2 spectra" in reduced.log.read_text()


def test_output_files_created(reduced):
    name = reduced.name
    for path in ("calibrations/master_bias.fits", "calibrations/flat_response.fits", f"reduced_2d/{name}_skysub.fits",
                 f"reduced_2d/{name}_candidates.ecsv", f"review/{name}_candidates.ecsv", f"diagnostic_plots/{name}_spectra.png",
                 f"diagnostic_plots/{name}_2d.png", f"diagnostic_plots/{name}_arc.png"):
        assert (reduced.out / path).stat().st_size > 0, path


def test_provenance_names_every_input(reduced):
    record = yaml.safe_load(next(reduced.out.glob("provenance_*.yaml")).read_text())
    for kind, paths in reduced.files.items():
        assert sorted(record["files"][kind]) == sorted(map(str, paths))


def test_multiple_traces(reduced):
    """Both sources and nothing else, at the right columns."""
    assert len(reduced.spectra) == 2
    for i, t in enumerate(reduced.spectra):
        assert np.max(np.abs(t["column"] - source_column(i, t["row"]))) < 0.5


def test_flux_and_errors(reduced):
    """The continuum is within 5%, the S/N is what was asked for, and the errors are the scatter."""
    truth = source_flux(SNR, float(np.median(_sky_spectrum(1800.0))))
    for t in reduced.spectra:
        good = np.asarray(t["good"], bool) & (np.abs(t["wavelength"] - EMISSION_LINE) > 30)
        flux, error = np.asarray(t["flux"])[good], np.asarray(t["error"])[good]
        assert abs(np.median(flux) / truth - 1) < 0.05
        assert abs(np.median(flux / error) / SNR - 1) < 0.1
        pull = (flux - truth) / error
        assert abs(1.4826 * np.median(np.abs(pull - np.median(pull))) - 1) < 0.1


def test_wavelength_calibration_accuracy(reduced):
    """An emission line put in at a known wavelength comes out there; the arc fit is better than 0.1 Angstrom (SC-003)."""
    for t in reduced.spectra:
        assert t.meta["WAVERMS"] < 0.1
        assert np.all(np.diff(t["wavelength"]) > 0)
        good = np.asarray(t["good"], bool)
        near = good & (np.abs(t["wavelength"] - EMISSION_LINE) < 25)
        flux = np.asarray(t["flux"])[near] - np.median(np.asarray(t["flux"])[good])
        assert abs(np.sum(np.asarray(t["wavelength"])[near] * flux) / flux.sum() - EMISSION_LINE) < 0.5


def test_cosmic_ray_detection(reduced):
    """At least 95% of the hits on the slit are masked, and hardly anything else."""
    with fits.open(reduced.out / "reduced_2d" / f"{reduced.name}_skysub.fits") as f:
        mask = f["MASK"].data.astype(bool)
    number = int(reduced.name.split(".")[1])
    rows, columns, _ = (v[:300] for v in cosmic_rays(300, SEED + number))        # the bright pixel of each hit
    lit = (columns > SLIT_COLUMNS[0] + 5) & (columns < SLIT_COLUMNS[1] - 5)
    assert mask.shape[0] == KOSMOS_SHAPE[0]
    assert mask[rows[lit], columns[lit]].mean() >= 0.95
    assert mask.mean() < 0.005


def test_pipeline_performance(reduced):
    """SC-001 asks for 30 minutes per 10 frames; one frame must stay well below 5 minutes."""
    assert reduced.seconds < 300


def test_error_handling_missing_calibrations(tmp_path):
    (tmp_path / "raw").mkdir()
    with pytest.raises(CriticalPipelineError, match="No FITS files"):
        PipelineRunner(input_dir=tmp_path / "raw", output_dir=tmp_path / "out").run()
