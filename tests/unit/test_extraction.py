"""
Unit tests for extraction module.

Per T116: Tests trace detection, profile fitting, sky subtraction,
optimal extraction with known inputs.
"""

import pytest
import numpy as np
from astropy.nddata import CCDData
import astropy.units as u

from src.extraction.trace import detect_traces_cross_correlation
from src.models import Trace
from src.extraction.profile import fit_spatial_profile
from src.extraction.sky import estimate_sky_background
from src.extraction.extract import extract_optimal, extract_boxcar, bin_spatial


def straight_trace(column, n_rows):
    return Trace(trace_id=0, spatial_positions=np.full(n_rows, float(column)), spectral_pixels=np.arange(n_rows), snr_estimate=50.0)


class TestTraceDetection:
    """Test spectral trace detection."""
    
    def test_detect_single_trace(self):
        """Test detection of single spectral trace."""
        # Create synthetic 2D spectrum with one trace
        data = np.zeros((1000, 100))
        
        # Add Gaussian trace at y=50
        x = np.arange(1000)
        y = np.arange(100)
        y_center = 50
        for i, xi in enumerate(x):
            spatial_profile = np.exp(-((y - y_center) / 2)**2)
            data[i, :] = spatial_profile * 1000
        
        traces = detect_traces_cross_correlation(data, expected_fwhm=4.0)
        
        assert len(traces) >= 1, "Should detect at least one trace"
        # rows = spectral, columns = spatial (constitution IV); Trace.x_at gives the column
        assert np.abs(traces[0].x_at(500) - y_center) < 5, "Trace should be near column 50"
    
    def test_detect_multiple_traces(self):
        """Test detection of multiple traces."""
        data = np.zeros((1000, 100))
        
        # Add two traces
        x = np.arange(1000)
        y = np.arange(100)
        
        for y_center in [30, 70]:
            for i in range(1000):
                spatial_profile = np.exp(-((y - y_center) / 2)**2)
                data[i, :] += spatial_profile * 1000
        
        traces = detect_traces_cross_correlation(data, max_traces=5)
        
        assert len(traces) >= 2, "Should detect two traces"


class TestProfileFitting:
    """Test spatial profile fitting."""
    
    def test_fit_gaussian_profile(self):
        """Test Gaussian profile fitting."""
        true_fwhm = 4.0
        columns = np.arange(50)
        rng = np.random.default_rng(0)
        model = np.tile(1000 * np.exp(-0.5 * ((columns - 25) / (true_fwhm / 2.355))**2), (200, 1))
        data = model + rng.normal(0, 10, model.shape)

        result = fit_spatial_profile(data, np.full(data.shape, 100.0), straight_trace(25, 200), profile_type='gaussian')

        assert result.profile_type == 'gaussian'
        assert np.abs(result.center) < 0.1          # relative to the trace
        assert np.abs(result.width - true_fwhm) < 0.1


class TestSkySubtraction:
    """Test sky background estimation."""
    
    def test_estimate_sky_background(self):
        """Test sky background estimation."""
        # Create 2D data with trace and sky
        data = np.ones((1000, 100)) * 500  # Sky level
        
        # Add trace at center
        y = np.arange(100)
        for i in range(1000):
            trace_profile = np.exp(-((y - 50) / 3)**2) * 1000
            data[i, :] += trace_profile
        
        # Create mock trace
        trace = straight_trace(50, 1000)
        
        sky = estimate_sky_background(data, [trace], sky_buffer=30)
        
        # Sky should be approximately 500
        assert sky.shape == data.shape
        assert np.abs(np.median(sky) - 500) < 1


class TestOptimalExtraction:
    """Test optimal spectral extraction."""
    
    def test_extract_optimal_basic(self):
        """Test basic optimal extraction."""
        # Create synthetic 2D spectrum
        data = np.zeros((100, 50))
        variance = np.ones_like(data) * 10
        
        # Add trace
        y = np.arange(50)
        for i in range(100):
            profile = np.exp(-((y - 25) / 2)**2)
            data[i, :] = profile * 100
        
        trace = straight_trace(25, 100)
        trace.fit_profile(data, variance)
        
        spectrum = extract_optimal(data, variance, trace)
        
        assert len(spectrum.flux) == 100
        assert len(spectrum.spectral_axis) == 100
        assert np.allclose(spectrum.flux.value, 100 * 2 * np.sqrt(np.pi), rtol=0.01)      # all the light of the profile


class TestBoxcarExtraction:
    """Test boxcar extraction."""
    
    def test_extract_boxcar(self):
        """Test boxcar extraction."""
        data = np.ones((100, 50)) * 10
        variance = np.ones_like(data)
        
        trace = straight_trace(25, 100)
        
        spectrum = extract_boxcar(data, variance, trace, aperture_width=10)
        
        assert len(spectrum.flux) == 100
        # 10 counts in each of the 11 columns within 5 of the trace
        assert np.allclose(spectrum.flux.value, 110)
        assert np.allclose(spectrum.uncertainty.array, np.sqrt(11))


class TestSpatialBinning:
    """Test spatial binning."""
    
    def test_bin_spatial(self):
        """Test spatial binning reduces noise."""
        data = np.random.default_rng(0).normal(1000, 100, (100, 100))
        variance = np.ones_like(data) * 100**2
        
        binned_data, binned_var = bin_spatial(data, variance, bin_factor=2)
        
        assert binned_data.shape == (100, 50)
        assert binned_var.shape == (100, 50)
        # Variance should increase (sum when binning)
        assert np.median(binned_var) > np.median(variance)
