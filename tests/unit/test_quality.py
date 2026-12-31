"""
Unit tests for quality assessment module.

Per T118: Tests validation functions, metrics computation,
plot generation functions.
"""

import pytest
import numpy as np
import tempfile
from pathlib import Path
import shutil
from astropy import units as u
from astropy.nddata import StdDevUncertainty
from specutils import Spectrum1D

from src.quality.validate import validate_calibrations, generate_validation_report
from src.calibration.combine import create_master_bias, create_master_flat
from src.models import (ArcFrame, BiasFrame, FlatFrame, QualityMetrics, ScienceFrame, Spectrum2D, Trace,
                        WavelengthSolution)
from src.quality.plots import (
    setup_latex_plots,
    plot_2d_spectrum,
    plot_wavelength_residuals,
    plot_extraction_profile,
    plot_sky_subtraction
)
from tests.fixtures.synthetic_data import generate_bias_frame, generate_flat_frame


@pytest.fixture
def temp_dir():
    """Temporary directory for plot outputs."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


def mock_spectrum_2d():
    """Rows spectral, columns spatial, with a source at column 50."""
    columns = np.arange(100)
    data = np.random.default_rng(0).normal(1000, 30, (500, 100)) + 500 * np.exp(-0.5 * ((columns - 50) / 2.5)**2)
    return Spectrum2D(data=data, variance=np.full(data.shape, 900.0), source_frame=ScienceFrame(Path("mock.fits")))


def mock_trace():
    return Trace(trace_id=0, spatial_positions=np.full(500, 50.0), spectral_pixels=np.arange(500), snr_estimate=50.0)


class TestCalibrationValidation:
    """Test calibration validation."""

    @pytest.fixture(scope="class")
    def validated(self, tmp_path_factory):
        folder = tmp_path_factory.mktemp("validation")
        bias = BiasFrame.from_fits(generate_bias_frame(folder / "bias.fits", seed=1000))
        master_bias = create_master_bias([bias] * 3)
        results = {}
        for counts in (30000, 3000):
            flat = FlatFrame.from_fits(generate_flat_frame(folder / f"flat_{counts}.fits", mean_counts=counts, seed=1001))
            results[counts] = validate_calibrations(master_bias, create_master_flat([flat], master_bias)[0])
        return results

    def test_validate_calibrations(self, validated):
        """The exposure level is judged, although the master flat is normalised to 1."""
        assert abs(validated[30000]['flat_median'] / 30000 - 1) < 0.1
        assert validated[30000]['flat_valid'] is True
        assert abs(validated[3000]['flat_median'] / 3000 - 1) < 0.1
        assert validated[3000]['flat_valid'] is False and validated[3000]['overall_valid'] is False

    def test_generate_validation_report(self, validated):
        """The report states the verdict on each part."""
        assert "Master Flat: PASS" in generate_validation_report(validated[30000])
        assert "Master Flat: FAIL" in generate_validation_report(validated[3000])


class TestQualityMetrics:
    """Test quality metrics computation."""
    
    def test_quality_metrics_initialization(self):
        """Test QualityMetrics initialization."""
        metrics = QualityMetrics()
        
        assert hasattr(metrics, 'median_snr')
        assert hasattr(metrics, 'overall_grade')
    
    def test_quality_metrics_compute(self):
        """Test quality metrics computation."""
        # Create mock spectrum
        wavelength = np.linspace(4000, 6000, 1000) * u.Angstrom
        flux = np.random.default_rng(0).normal(1000, 100, 1000) * u.electron
        uncertainty = np.ones(1000) * 100 * u.electron
        
        spectrum = Spectrum1D(
            flux=flux,
            spectral_axis=wavelength,
            uncertainty=StdDevUncertainty(uncertainty)
        )
        
        spectrum.meta['wavelength_rms'] = 0.15
        metrics = QualityMetrics()
        metrics.compute(spectrum, mock_spectrum_2d())

        assert abs(metrics.median_snr - 10) < 1
        assert metrics.overall_grade in ('Good', 'Fair')        # S/N 10 is the limit between the two (data-model section 14)


class TestPlotGeneration:
    """Test diagnostic plot generation."""
    
    def test_setup_latex_plots(self):
        """Test LaTeX plot setup."""
        # Should not raise error
        setup_latex_plots()
    
    def test_plot_2d_spectrum(self, temp_dir):
        """The dispersion is vertical, as on the detector, and the trace lies on the source."""
        spectrum_2d = mock_spectrum_2d()
        spectrum_2d.traces = [mock_trace()]
        figure = plot_2d_spectrum(spectrum_2d, temp_dir / "test_2d.png", title="Test")

        assert (temp_dir / "test_2d.png").exists()
        axis = figure.axes[0]
        assert np.allclose(axis.lines[0].get_xdata(), 50)
        assert axis.get_xlabel().startswith("Spatial") and axis.get_ylabel().startswith("Spectral")

    def test_plot_wavelength_residuals(self, temp_dir):
        """Residuals of the identified lines are drawn."""
        solution = WavelengthSolution(
            coefficients=np.array([1.0, 4000.0]),
            order=1,
            arc_frame=ArcFrame(Path("mock.fits")),
            n_lines_identified=20,
            rms_residual=0.05,
            wavelength_range=(4000.0, 8000.0),
            poly_type='polynomial'
        )
        pixels = np.linspace(100, 3900, 20)
        offsets = np.random.default_rng(0).normal(0, 0.05, 20)
        solution.identified_lines = {'pixel': pixels, 'wavelength': 4000 + pixels + offsets}
        figure = plot_wavelength_residuals(solution, temp_dir / "test_wavelength.png")

        assert (temp_dir / "test_wavelength.png").exists()
        assert np.allclose(figure.axes[1].collections[0].get_offsets()[:, 1], offsets)

    def test_plot_extraction_profile(self, temp_dir):
        """The fitted profile is drawn at the trace."""
        spectrum_2d, trace = mock_spectrum_2d(), mock_trace()
        trace.fit_profile(spectrum_2d.data - 1000, spectrum_2d.variance)
        figure = plot_extraction_profile(trace, spectrum_2d, temp_dir / "test_profile.png")

        assert (temp_dir / "test_profile.png").exists()
        model = figure.axes[0].lines[1]
        assert abs(model.get_xdata()[np.argmax(model.get_ydata())] - 50) < 1

    def test_plot_sky_subtraction(self, temp_dir):
        """Data, sky and residual are drawn."""
        spectrum_2d = mock_spectrum_2d()
        plot_sky_subtraction(spectrum_2d, np.full(spectrum_2d.data.shape, 500.0), temp_dir / "test_sky.png")

        assert (temp_dir / "test_sky.png").exists()


class TestQualityGrading:
    """Test quality grading logic."""

    @pytest.mark.parametrize("snr, grade", [(50.0, 'Excellent'), (2.0, 'Poor')])
    def test_grade_assignment(self, snr, grade):
        """The grade follows the S/N if the wavelengths are good (data-model section 14)."""
        flux = np.full(1000, 100.0 * snr)
        spectrum = Spectrum1D(flux=flux * u.electron, spectral_axis=np.linspace(4000, 6000, 1000) * u.Angstrom,
                              uncertainty=StdDevUncertainty(np.full(1000, 100.0)), meta={'wavelength_rms': 0.05})
        metrics = QualityMetrics()
        metrics.compute(spectrum)
        assert metrics.overall_grade == grade
