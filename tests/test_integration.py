"""
Integration tests for the pipeline and the command line (001 T060, T061).

The night is synthetic (tests/fixtures/synthetic_data.py). A complete reduction of it is checked in
tests/integration/test_pipeline_e2e.py; here is everything that does not need one.
"""

import shutil

import numpy as np
import pytest
from astropy.io import fits

from src.cli import EXIT_MISSING_CALIBRATIONS, EXIT_SUCCESS, main
from src.models import ObservationSet
from src.pipeline import CriticalPipelineError, PipelineRunner
from tests.fixtures.synthetic_data import KOSMOS_BIAS_LEVEL, KOSMOS_SHAPE, generate_test_dataset


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    folder = tmp_path_factory.mktemp("night")
    generate_test_dataset(folder, seed=10)
    return folder


@pytest.fixture
def without_bias(night, tmp_path):
    """The same night without its bias frames."""
    folder = tmp_path / "incomplete"
    folder.mkdir()
    for sub in ("flats", "arcs", "science"):
        (folder / sub).symlink_to(night / sub)
    return folder


class TestPipelineRunner:
    """PipelineRunner (T060)"""

    def test_pipeline_initialization(self, night, tmp_path):
        runner = PipelineRunner(input_dir=night, output_dir=tmp_path / "output")
        assert (runner.input_dir, runner.output_dir, runner.mode) == (night, tmp_path / "output", 'batch')
        for sub in ('calibrations', 'reduced_2d', 'spectra_1d'):
            assert (tmp_path / "output" / sub).is_dir()

    def test_pipeline_missing_calibrations(self, without_bias, tmp_path):
        with pytest.raises(CriticalPipelineError, match="0 bias frames found"):
            PipelineRunner(without_bias, tmp_path / "output").run()

    def test_pipeline_wrong_setup(self, night, tmp_path):
        """Frames of a set-up that was never tested are refused, not reduced badly."""
        folder = tmp_path / "other"
        shutil.copytree(night / "arcs", folder / "arcs")
        for sub in ("biases", "flats", "science"):
            (folder / sub).symlink_to(night / sub)
        fits.setval(next((folder / "arcs").glob("*.fits")), "SLIT", value="0.86-high")
        with pytest.raises(CriticalPipelineError, match="0.86-high"):
            PipelineRunner(folder, tmp_path / "output").run()

    def test_observation_set(self, night):
        """Every frame is found and read, with the measured detector values."""
        obs_set = ObservationSet.from_directory(night)
        counts = [len(getattr(obs_set, k + "_frames")) for k in ("bias", "flat", "arc", "science")]
        assert counts == [10, 3, 1, 1]
        assert obs_set.target_name == "synthetic"
        assert obs_set.science_frames[0].gain == 0.6
        assert obs_set.validate_completeness()


class TestCLI:
    """Command line (T061)"""

    def test_cli_help(self, capsys):
        with pytest.raises(SystemExit) as exc_info:
            main(['--help'])
        assert exc_info.value.code == 0
        assert "calibrate" in capsys.readouterr().out

    def test_cli_calibrate_command(self, night, tmp_path):
        """Both masters are written on the full detector and name their input; a second run replaces them."""
        for _ in range(2):
            assert main(['calibrate', str(night), '--output-dir', str(tmp_path)]) == EXIT_SUCCESS
        with fits.open(tmp_path / 'calibrations' / 'master_bias.fits') as f:
            assert f[0].data.shape == KOSMOS_SHAPE
            assert abs(np.median(f[0].data) - KOSMOS_BIAS_LEVEL) < 1
            assert "bias.0001.fits" in str(f[0].header["HISTORY"]).replace("\n", "")
        with fits.open(tmp_path / 'calibrations' / 'master_flat.fits') as f:
            assert f[0].data.shape == KOSMOS_SHAPE
            assert abs(np.median(f[0].data[1000:3000, 600:1500]) - 1) < 0.1
            assert "flat.0011.fits" in str(f[0].header["HISTORY"]).replace("\n", "")

    def test_cli_validate_only(self, night, without_bias, tmp_path):
        """Says whether the night is complete, and reduces nothing."""
        options = ['--output-dir', str(tmp_path / "out"), '--validate-only']
        assert main([str(night), *options]) == EXIT_SUCCESS
        assert main([str(without_bias), *options]) == EXIT_MISSING_CALIBRATIONS
        assert not list((tmp_path / "out").rglob("*.fits"))

    def test_cli_missing_calibrations_exit_code(self, without_bias, tmp_path):
        (tmp_path / "empty").mkdir()
        for folder in (tmp_path / "empty", without_bias):
            assert main([str(folder), '--output-dir', str(tmp_path / "out")]) == EXIT_MISSING_CALIBRATIONS
            assert main(['calibrate', str(folder), '--output-dir', str(tmp_path / "out")]) == EXIT_MISSING_CALIBRATIONS
