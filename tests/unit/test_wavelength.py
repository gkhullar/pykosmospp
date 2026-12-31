"""
Unit tests for wavelength calibration module.

Per T117: Tests arc line identification, line matching,
polynomial fitting, wavelength application with pyKOSMOS linelists.
"""

import pytest
import numpy as np
from pathlib import Path
from astropy import units as u
from specutils import Spectrum1D

from src.wavelength.identify import detect_arc_lines
from src.wavelength.match import match_lines_to_catalog, load_linelist
from src.wavelength.fit import fit_wavelength_solution
from src.wavelength.apply import apply_wavelength_to_spectrum, bin_spectral


class TestArcLineIdentification:
    """Test arc line detection."""
    
    def test_detect_arc_lines_basic(self):
        """Test basic arc line detection."""
        # Create synthetic arc spectrum with known lines
        data = np.random.default_rng(0).normal(100, 5, (1000, 50))  # Background; the lamp fills the slit
        
        # Add emission lines at known positions
        line_positions = [200, 400, 600, 800]
        for pos in line_positions:
            data += 5000 * np.exp(-((np.arange(1000) - pos) / 1.5)**2)[:, None]
        
        from astropy.nddata import CCDData
        ccd_data = CCDData(data, unit='adu')
        pixel_positions, intensities = detect_arc_lines(ccd_data, detection_threshold=5.0)
        
        np.testing.assert_allclose(pixel_positions, line_positions, atol=0.1)


class TestLineMatching:
    """Test line matching to catalog."""
    
    def test_match_lines_to_catalog(self):
        """Test matching detected lines to catalog."""
        catalog, _ = load_linelist('cuar')
        lines = catalog = np.unique(catalog[(catalog > 4000) & (catalog < 6000)])
        lines = np.concatenate([lines[:1], lines[1:][np.diff(lines) > 6]])       # no blends
        true_pixels = (lines - lines[0]) / 1.03
        # one line that is not in the catalogue: more than the tolerance away from every line
        gap = np.argmax(np.diff(catalog))
        stray = (0.5 * (catalog[gap] + catalog[gap + 1]) - lines[0]) / 1.03

        pixels, waves, intensities = match_lines_to_catalog(
            np.sort(np.append(true_pixels, stray)), lamp_type='cuar', initial_dispersion=1.03,
            wavelength_range=(lines[0], 6000), match_tolerance=2.0)

        assert len(pixels) == len(lines) >= 10
        assert stray not in pixels
        np.testing.assert_allclose(waves, lines)


class TestWavelengthSolutionFitting:
    """Test wavelength solution fitting."""
    
    def test_fit_wavelength_solution_linear(self):
        """Test linear wavelength solution fit."""
        # Create perfect linear relationship with enough points
        pixels = np.array([100, 200, 300, 400, 500, 600, 700, 800, 900, 1000])
        wavelengths = 4000 + pixels * 1.0  # 1 Å/pixel
        
        from src.models import ArcFrame
        mock_arc = ArcFrame(Path("mock.fits"))
        
        # Fit with order=1 explicitly to skip BIC
        solution = fit_wavelength_solution(
            pixels, wavelengths, 
            arc_frame=mock_arc, 
            order=1, 
            use_bic=False,
            strict_rms=False  # Allow higher RMS for test
        )
        
        assert solution.order >= 1
        assert solution.rms_residual < 0.1  # Should fit perfectly
        
        # Test prediction
        predicted = solution.wavelength(np.array([500]))[0]
        assert np.abs(predicted - 4500) < 1
    
    def test_fit_wavelength_solution_polynomial(self):
        """Test polynomial wavelength solution."""
        # Create nonlinear relationship
        pixels = np.linspace(0, 1000, 20)
        wavelengths = 4000 + pixels * 1.0 + 0.0001 * pixels**2
        
        from src.models import ArcFrame
        mock_arc = ArcFrame(Path("mock.fits"))
        
        solution = fit_wavelength_solution(
            pixels, wavelengths, 
            arc_frame=mock_arc, 
            max_order=3,
            strict_rms=False  # Allow higher RMS for test
        )
        
        assert solution.order >= 2  # Should use polynomial
        assert solution.rms_residual < 1.0


class TestWavelengthApplication:
    """Test applying wavelength solutions to spectra."""
    
    def test_apply_wavelength_to_spectrum(self):
        """Test applying wavelength solution to spectrum data."""
        from src.models import WavelengthSolution, ArcFrame

        flux = np.random.default_rng(0).normal(1000, 100, 500)
        solution = WavelengthSolution(
            coefficients=np.array([0.0001, 1.0, 4000.0]),        # 4000 + x + 0.0001 x^2, highest power first
            order=2,
            arc_frame=ArcFrame(Path("mock.fits")),
            n_lines_identified=20,
            rms_residual=0.05,
            wavelength_range=(4000.0, 5000.0),
            poly_type='polynomial'
        )

        calibrated = apply_wavelength_to_spectrum(flux, np.sqrt(np.abs(flux)), solution)

        pixels = np.arange(500)
        np.testing.assert_allclose(calibrated.spectral_axis.value, 4000 + pixels + 0.0001 * pixels**2)
        np.testing.assert_allclose(calibrated.flux.value, flux)


class TestSpectralBinning:
    """Test spectral binning."""
    
    def test_bin_spectral(self):
        """Test spectral binning."""
        # Create high-res spectrum
        wavelength = np.linspace(4000, 6000, 2000) * u.Angstrom
        flux = np.random.default_rng(0).normal(1000, 100, 2000) * u.electron
        
        spectrum = Spectrum1D(flux=flux, spectral_axis=wavelength)
        
        # Bin to lower resolution
        binned = bin_spectral(spectrum, bin_width_angstrom=5.0)
        
        # Should have fewer pixels
        assert len(binned.flux) < len(spectrum.flux)
        # Wavelength range should be preserved
        assert np.abs(binned.wavelength[0].value - 4000) < 10
        assert np.abs(binned.wavelength[-1].value - 6000) < 10
