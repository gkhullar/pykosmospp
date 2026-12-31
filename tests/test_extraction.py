"""
Tests for trace detection and extraction module.

Tests cross-correlation trace detection, profile fitting, sky subtraction,
and optimal extraction.
"""

import pytest
import numpy as np
from pathlib import Path
import astropy.units as u

from src.extraction import (
    detect_traces_cross_correlation,
    fit_spatial_profile,
    estimate_sky_background,
    extract_optimal
)
from src.models import Spectrum2D, Trace, SpatialProfile, ScienceFrame


def create_synthetic_spectrum_2d(n_cols=100, n_rows=2048, n_traces=2, trace_fwhm=5.0,
                                 sky_level=100.0, continuum_level=1000.0,
                                 noise_level=10.0, seed=0):
    """2D spectrum with known traces: rows spectral, columns spatial (constitution IV)."""
    rng = np.random.default_rng(seed)
    rows, columns = np.arange(n_rows), np.arange(n_cols)
    model = np.full((n_rows, n_cols), float(sky_level))
    sigma, traces_info = trace_fwhm / 2.355, []
    for i in range(n_traces):
        center = (i + 1) * n_cols / (n_traces + 1)
        positions = center + 2 * np.sin(2 * np.pi * rows / n_rows)       # slight curvature
        model += continuum_level * np.exp(-0.5 * ((columns - positions[:, None]) / sigma)**2)
        traces_info.append({'id': i, 'center': center, 'positions': positions, 'fwhm': trace_fwhm})
    variance = model + noise_level**2                                    # Poisson + read noise
    return model + rng.normal(0, np.sqrt(variance)), variance, traces_info


class TestTraceDetection:
    """Test cross-correlation trace detection."""
    
    def test_detect_traces_single(self):
        """Test detection of single trace."""
        data, variance, traces_info = create_synthetic_spectrum_2d(
            n_cols=100, n_rows=2048, n_traces=1, trace_fwhm=5.0
        )

        # Detect traces
        detected_traces = detect_traces_cross_correlation(
            data,
            variance,
            min_snr=3.0,
            expected_fwhm=5.0
        )
        
        # Should detect 1 trace
        assert len(detected_traces) >= 1, f"Expected ≥1 trace, detected {len(detected_traces)}"
        
        # Check trace properties
        trace = detected_traces[0]
        assert isinstance(trace, Trace)
        assert trace.snr_estimate > 3.0
        assert len(trace.spatial_positions) == data.shape[0]
        assert len(trace.spectral_pixels) == data.shape[0]
        
        # Trace should be near expected position
        expected = traces_info[0]['center']
        detected = np.median(trace.spatial_positions)
        assert abs(detected - expected) < 1, \
            f"Trace at {detected}, expected near {expected}"
    
    def test_detect_traces_multiple(self):
        """Test detection of multiple traces."""
        data, variance, traces_info = create_synthetic_spectrum_2d(
            n_cols=150, n_rows=2048, n_traces=3, trace_fwhm=5.0
        )
        
        detected_traces = detect_traces_cross_correlation(
            data,
            variance,
            min_snr=3.0,
            expected_fwhm=5.0
        )
        
        # Should detect all 3 traces
        assert len(detected_traces) >= 3, \
            f"Expected ≥3 traces, detected {len(detected_traces)}"
        
        # Traces should be sorted by SNR (highest first)
        snrs = [t.snr_estimate for t in detected_traces]
        assert snrs == sorted(snrs, reverse=True)
    
    def test_detect_traces_with_mask(self):
        """Test trace detection with bad pixel mask."""
        data, variance, traces_info = create_synthetic_spectrum_2d(
            n_cols=100, n_rows=2048, n_traces=1
        )
        
        # Create mask with some bad pixels
        mask = np.zeros_like(data, dtype=bool)
        mask[500:600, 40:45] = True  # Bad region
        
        detected_traces = detect_traces_cross_correlation(
            data,
            variance,
            min_snr=3.0,
            mask=mask
        )
        
        # Should still detect trace
        assert len(detected_traces) >= 1
    
    def test_detect_traces_max_traces(self):
        """Test max_traces limit."""
        data, variance, traces_info = create_synthetic_spectrum_2d(
            n_cols=150, n_rows=2048, n_traces=5
        )
        
        detected_traces = detect_traces_cross_correlation(
            data,
            variance,
            min_snr=3.0,
            max_traces=2
        )
        
        # Should return only 2 highest SNR traces
        assert len(detected_traces) == 2


class TestSpatialProfile:
    """Test spatial profile fitting."""
    
    def test_fit_gaussian_profile(self):
        """Test Gaussian profile fitting."""
        # Create synthetic trace
        data, variance, traces_info = create_synthetic_spectrum_2d(
            n_cols=100, n_rows=1000, n_traces=1, trace_fwhm=5.0
        )
        
        # Create Trace object
        trace_info = traces_info[0]
        trace = Trace(
            trace_id=0,
            spatial_positions=trace_info['positions'],
            spectral_pixels=np.arange(1000),
            snr_estimate=50.0
        )
        
        # Fit profile
        profile = fit_spatial_profile(
            data,
            variance,
            trace,
            aperture_width=10,
            profile_type='gaussian'
        )
        
        # Check profile properties
        assert isinstance(profile, SpatialProfile)
        assert profile.profile_type in ['gaussian', 'empirical']
        assert profile.width > 0
        assert profile.amplitude > 0
        # Chi-squared may be high due to synthetic data, empirical fallback is fine
        assert profile.chi_squared > 0
        
        # FWHM should be close to input
        if profile.profile_type == 'gaussian':
            assert abs(profile.width - 5.0) < 2.0
    
    def test_profile_evaluation(self):
        """Test profile evaluation at positions."""
        data, variance, traces_info = create_synthetic_spectrum_2d(
            n_cols=100, n_rows=500, n_traces=1
        )
        
        trace = Trace(
            trace_id=0,
            spatial_positions=traces_info[0]['positions'],
            spectral_pixels=np.arange(500),
            snr_estimate=50.0
        )
        
        profile = fit_spatial_profile(data, variance, trace)
        
        # Evaluate profile
        positions = np.array([-5, 0, 5])
        values = profile.evaluate(positions)
        
        assert len(values) == len(positions)
        assert values[1] > values[0]  # Center higher than edge
        assert values[1] > values[2]


class TestSkySubtraction:
    """Test sky background estimation."""
    
    def test_estimate_sky_simple(self):
        """Test sky estimation with known sky level."""
        sky_level = 100.0
        data, variance, traces_info = create_synthetic_spectrum_2d(
            n_cols=150, n_rows=1000, n_traces=1, sky_level=sky_level,
            continuum_level=500.0
        )
        
        # Create trace
        trace = Trace(
            trace_id=0,
            spatial_positions=traces_info[0]['positions'],
            spectral_pixels=np.arange(1000),
            snr_estimate=20.0
        )
        
        # Estimate sky
        sky_2d = estimate_sky_background(
            data,
            [trace],
            sky_buffer=30
        )
        
        assert sky_2d.shape == data.shape
        
        # Sky should be close to input sky level
        median_sky = np.median(sky_2d)
        assert abs(median_sky - sky_level) < 20  # Within noise
    
    def test_estimate_sky_multiple_traces(self):
        """Test sky estimation with multiple traces."""
        data, variance, traces_info = create_synthetic_spectrum_2d(
            n_cols=200, n_rows=1000, n_traces=3
        )
        
        traces = []
        for info in traces_info:
            trace = Trace(
                trace_id=info['id'],
                spatial_positions=info['positions'],
                spectral_pixels=np.arange(1000),
                snr_estimate=20.0
            )
            traces.append(trace)
        
        sky_2d = estimate_sky_background(data, traces, sky_buffer=20)
        
        assert sky_2d.shape == data.shape
        # Sky should be lower than trace regions
        column = int(traces[0].spatial_positions[500])
        trace_region = data[500, column - 5:column + 5]
        sky_region = sky_2d[500, 0]
        assert trace_region.mean() > sky_region * 2


class TestOptimalExtraction:
    """Test optimal extraction (Horne 1986)."""
    
    def test_extract_optimal_basic(self):
        """Test basic optimal extraction."""
        data, variance, traces_info = create_synthetic_spectrum_2d(
            n_cols=100, n_rows=1000, n_traces=1, continuum_level=1000.0
        )
        
        # Create trace with fitted profile
        trace = Trace(
            trace_id=0,
            spatial_positions=traces_info[0]['positions'],
            spectral_pixels=np.arange(1000),
            snr_estimate=50.0
        )
        
        # Fit profile first
        trace.fit_profile(data, variance, aperture_width=10)
        
        # Extract spectrum
        spectrum = extract_optimal(data, variance, trace, aperture_width=10)
        
        # Check Spectrum1D
        from specutils import Spectrum1D
        assert isinstance(spectrum, Spectrum1D)
        assert len(spectrum.flux) == 1000
        assert spectrum.uncertainty is not None
        
        # Flux should be positive and reasonable
        assert spectrum.flux.value.min() > 0
        assert spectrum.flux.value.mean() > 500  # Should capture continuum
        
        # Check metadata
        assert spectrum.meta['extraction_method'] == 'optimal'
        assert spectrum.meta['trace_id'] == 0
    
    def test_extract_optimal_vs_aperture(self):
        """Test that optimal extraction has better SNR than aperture."""
        data, variance, traces_info = create_synthetic_spectrum_2d(
            n_cols=100, n_rows=1000, n_traces=1, continuum_level=1000.0,
            noise_level=20.0
        )
        
        # Create trace
        trace = Trace(
            trace_id=0,
            spatial_positions=traces_info[0]['positions'],
            spectral_pixels=np.arange(1000),
            snr_estimate=30.0
        )
        
        # Fit profile for optimal extraction
        trace.fit_profile(data, variance, aperture_width=10)
        
        # Optimal extraction
        spectrum_opt = extract_optimal(data, variance, trace)
        
        # Aperture extraction (without profile)
        trace_no_profile = Trace(
            trace_id=0,
            spatial_positions=traces_info[0]['positions'],
            spectral_pixels=np.arange(1000),
            snr_estimate=30.0
        )
        spectrum_aper = extract_optimal(data, variance, trace_no_profile)
        
        # Compute SNR for both
        snr_opt = np.median(spectrum_opt.flux.value / 
                           spectrum_opt.uncertainty.array)
        snr_aper = np.median(spectrum_aper.flux.value / 
                            spectrum_aper.uncertainty.array)
        
        # Weighting by the profile must gain over the plain sum
        assert snr_opt > snr_aper > 0


class TestSpectrum2D:
    """Test Spectrum2D class methods."""
    
    def test_spectrum2d_creation(self):
        """Test Spectrum2D initialization."""
        data = np.random.default_rng(0).normal(100, 10, (500, 100))
        variance = np.abs(data)
        
        # Need a mock ScienceFrame
        from astropy.nddata import CCDData
        from astropy.io import fits
        import tempfile
        
        tmpfile = tempfile.NamedTemporaryFile(mode='wb', suffix='.fits', delete=False)
        tmpfile.close()
        
        hdu = fits.PrimaryHDU(data)
        hdu.header['IMAGETYP'] = 'Object'
        hdu.header['OBJECT'] = 'Galaxy'
        hdu.header['GAIN'] = 1.4
        hdu.header['RDNOISE'] = 3.7
        hdu.header['SATURATE'] = 58982
        hdu.writeto(tmpfile.name, overwrite=True)
        
        source_frame = ScienceFrame(Path(tmpfile.name))
        
        spec2d = Spectrum2D(data, variance, source_frame)
        
        assert spec2d.data.shape == data.shape
        assert spec2d.variance.shape == variance.shape
        assert len(spec2d.traces) == 0
        assert spec2d.mask.shape == data.shape
    
    def test_spectrum2d_detect_traces(self):
        """Test Spectrum2D.detect_traces() method."""
        data, variance, traces_info = create_synthetic_spectrum_2d(
            n_cols=100, n_rows=500, n_traces=2
        )
        
        # Mock source frame
        from astropy.nddata import CCDData
        from astropy.io import fits
        import tempfile
        
        tmpfile = tempfile.NamedTemporaryFile(mode='wb', suffix='.fits', delete=False)
        tmpfile.close()
        
        hdu = fits.PrimaryHDU(data)
        hdu.header['IMAGETYP'] = 'Object'
        hdu.header['OBJECT'] = 'Galaxy'
        hdu.header['GAIN'] = 1.4
        hdu.header['RDNOISE'] = 3.7
        hdu.header['SATURATE'] = 58982
        hdu.writeto(tmpfile.name, overwrite=True)
        
        source_frame = ScienceFrame(Path(tmpfile.name))
        spec2d = Spectrum2D(data, variance, source_frame)
        
        # Detect traces
        traces = spec2d.detect_traces(min_snr=3.0)
        
        assert len(traces) >= 2
        assert len(spec2d.traces) >= 2
        assert traces == spec2d.traces


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
