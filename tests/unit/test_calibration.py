"""
Unit tests for calibration module.

Per T115: Tests frame combination, bias/flat creation,
cosmic ray detection independently with synthetic data.
"""

import pytest
import numpy as np
from astropy.nddata import CCDData
import astropy.units as u

from src.calibration.combine import (
    sigma_clipped_median_combine,
    create_master_bias,
    create_master_flat
)
from src.calibration.cosmic import detect_cosmic_rays
from src.models import BiasFrame, FlatFrame
from tests.fixtures.synthetic_data import (
    generate_bias_frame,
    generate_flat_frame,
    KOSMOS_BIAS_LEVEL,
    KOSMOS_READNOISE,
    KOSMOS_GAIN,
    KOSMOS_SHAPE,
    SLIT_COLUMNS
)


@pytest.fixture(scope="module")
def calibrations(tmp_path_factory):
    """Five bias frames and five flats of one synthetic night, and the masters made from them."""
    folder = tmp_path_factory.mktemp("calibrations")
    biases = [BiasFrame.from_fits(generate_bias_frame(folder / f"bias_{i}.fits", seed=100 + i)) for i in range(5)]
    flats = [FlatFrame.from_fits(generate_flat_frame(folder / f"flat_{i}.fits", mean_counts=30000, seed=400 + i)) for i in range(5)]
    master_bias = create_master_bias(biases, method='median')
    master_flat, edges = create_master_flat(flats, master_bias, method='median')
    return dict(folder=folder, biases=biases, flats=flats, master_bias=master_bias, master_flat=master_flat, edges=edges)


class TestFrameCombination:
    """Test sigma-clipped median combination."""
    
    def test_median_combine_basic(self):
        """Test basic median combination."""
        # Create 5 frames with known values
        data1 = np.ones((100, 100)) * 100
        data2 = np.ones((100, 100)) * 102
        data3 = np.ones((100, 100)) * 98
        data4 = np.ones((100, 100)) * 101
        data5 = np.ones((100, 100)) * 99
        
        frames = [
            CCDData(data1, unit=u.electron),
            CCDData(data2, unit=u.electron),
            CCDData(data3, unit=u.electron),
            CCDData(data4, unit=u.electron),
            CCDData(data5, unit=u.electron)
        ]
        
        combined = sigma_clipped_median_combine(frames)
        
        # Median should be 100
        assert combined.data.shape == (100, 100)
        assert np.abs(np.median(combined.data) - 100) < 1
        assert 'NCOMBINE' in combined.header
        # Header value might be tuple (value, comment) or just value
        ncombine = combined.header['NCOMBINE']
        if isinstance(ncombine, tuple):
            assert ncombine[0] == 5
        else:
            assert ncombine == 5
    
    def test_median_combine_rejects_outliers(self):
        """Test that sigma clipping rejects outliers."""
        # Create frames with one outlier
        rng = np.random.default_rng(1)
        data_clean = [np.ones((50, 50)) * 100 + rng.normal(0, 1, (50, 50)) for _ in range(4)]
        data_outlier = np.ones((50, 50)) * 1000  # Extreme outlier
        
        frames = [CCDData(d, unit=u.electron) for d in data_clean] + [CCDData(data_outlier, unit=u.electron)]
        
        combined = sigma_clipped_median_combine(frames, sigma=3.0)
        
        # Should reject outlier and return ~100
        assert np.abs(np.median(combined.data) - 100) < 5
    
    def test_combine_inconsistent_shapes_raises_error(self):
        """Test that combining frames with different shapes raises error."""
        frame1 = CCDData(np.ones((100, 100)), unit=u.electron)
        frame2 = CCDData(np.ones((50, 50)), unit=u.electron)
        
        with pytest.raises(ValueError, match="shape"):
            sigma_clipped_median_combine([frame1, frame2])
    
    def test_combine_empty_list_raises_error(self):
        """Test that combining empty list raises error."""
        with pytest.raises(ValueError, match="empty"):
            sigma_clipped_median_combine([])


class TestMasterBias:
    """Test master bias creation."""

    def test_create_master_bias(self, calibrations):
        """The master has the shape and level of its input and names it."""
        master_bias = calibrations["master_bias"]
        assert master_bias.data.shape == KOSMOS_SHAPE
        assert abs(master_bias.bias_level - KOSMOS_BIAS_LEVEL) < 1
        assert master_bias.source_frames == [f"bias_{i}.fits" for i in range(5)]
        assert master_bias.combination_method == 'median'

    def test_unknown_method_is_refused(self, calibrations):
        """'mean' used to be recorded as the method although the median was taken."""
        with pytest.raises(ValueError, match="Unknown combination method"):
            create_master_bias(calibrations["biases"], method='mean')

    def test_master_bias_reduces_noise(self, calibrations):
        """The median of N frames has sqrt(pi / 2N) of the noise of one: 0.54 for N = 5 (0.56 for a normal median)."""
        single = np.std(calibrations["biases"][0].data.data)
        assert np.std(calibrations["master_bias"].data.data) < 0.6 * single


class TestMasterFlat:
    """Test master flat creation."""

    def test_create_master_flat(self, calibrations):
        """The flat is normalised, clipped to the slit and names its input."""
        master_flat, (x_min, x_max) = calibrations["master_flat"], calibrations["edges"]
        assert master_flat.data.shape == (KOSMOS_SHAPE[0], x_max - x_min)
        assert abs(x_min - SLIT_COLUMNS[0]) <= 12 and abs(x_max - SLIT_COLUMNS[1]) <= 12
        assert len(master_flat.source_frames) == 5
        assert abs(np.median(master_flat.data.data) - 1.0) < 0.1

    def test_master_flat_removes_bias(self, calibrations):
        """The level that was divided out is that of the lamp, without the bias."""
        assert abs(calibrations["master_flat"].normalization / 30000 - 1) < 0.05

    def test_real_labels_are_accepted(self, calibrations, tmp_path):
        """KOSMOS often leaves IMAGETYP = 'Comp' on flats; the lamp keywords decide."""
        from astropy.io import fits
        path = generate_flat_frame(tmp_path / "flat.fits", seed=1)
        fits.setval(path, "IMAGETYP", value="Comp")
        assert FlatFrame.from_fits(path).exposure_time == 30.0
        with pytest.raises(ValueError, match="not a flat frame"):
            FlatFrame.from_fits(calibrations["folder"] / "bias_0.fits")


class TestCosmicRayDetection:
    """Test cosmic ray detection algorithm."""
    
    def test_detect_cosmic_rays_basic(self):
        """Test basic cosmic ray detection."""
        # Create synthetic data with artificial cosmic rays
        data = np.ones((100, 100)) * 1000  # Background
        
        # Add cosmic rays
        data[25, 25] = 50000  # Strong CR
        data[50, 50] = 20000  # Moderate CR
        data[75, 75] = 15000  # Weak CR
        
        ccd = CCDData(data, unit=u.electron)
        
        # Detect cosmic rays
        cr_mask = detect_cosmic_rays(
            ccd,
            sigma_clip=5.0,
            readnoise=KOSMOS_READNOISE,
            gain=KOSMOS_GAIN
        )
        
        # Should detect cosmic rays
        assert cr_mask[25, 25], "Should detect strong CR"
        assert cr_mask[50, 50], "Should detect moderate CR"
    
    def test_cosmic_ray_mask_shape(self):
        """Test that cosmic ray mask has correct shape."""
        data = np.random.default_rng(2).normal(1000, 10, (200, 150))
        ccd = CCDData(data, unit=u.electron)
        
        cr_mask = detect_cosmic_rays(ccd)
        
        assert cr_mask.shape == data.shape
        assert cr_mask.dtype == bool
    
    def test_no_false_positives_on_clean_data(self):
        """Test that clean data doesn't trigger false CR detections."""
        # Smooth data with no cosmic rays
        data = np.random.default_rng(3).poisson(1000.0, (100, 100)) + np.random.default_rng(4).normal(0, KOSMOS_READNOISE, (100, 100))
        
        ccd = CCDData(data, unit=u.electron)
        
        cr_mask = detect_cosmic_rays(ccd, sigma_clip=5.0, gain=1.0)      # the data are electrons
        
        # Should have very few false positives (<1%)
        false_positive_rate = cr_mask.sum() / cr_mask.size
        assert false_positive_rate < 0.01
    
    def test_cosmic_ray_parameters(self):
        """Test different cosmic ray detection parameters."""
        data = np.ones((100, 100)) * 1000
        data[50, 50] = 10000  # Moderate cosmic ray
        
        ccd = CCDData(data, unit=u.electron)
        
        # Strict threshold (high sigma) - might miss CR
        cr_mask_strict = detect_cosmic_rays(ccd, sigma_clip=10.0)
        
        # Lenient threshold (low sigma) - should detect CR
        cr_mask_lenient = detect_cosmic_rays(ccd, sigma_clip=3.0)
        
        # Lenient should detect more (or equal) CRs
        assert cr_mask_lenient.sum() >= cr_mask_strict.sum()
    
    def test_cosmic_ray_iteration_convergence(self):
        """Test that iterative CR detection converges."""
        data = np.ones((100, 100)) * 1000
        
        # Add multiple cosmic rays
        rng = np.random.default_rng(5)
        for i in range(10):
            x, y = rng.integers(10, 90, 2)
            data[x, y] = rng.uniform(10000, 50000)
        
        ccd = CCDData(data, unit=u.electron)
        
        # With max_iterations, should converge
        cr_mask = detect_cosmic_rays(ccd, max_iterations=5)
        
        # Should detect cosmic rays
        assert cr_mask.sum() > 0
        assert cr_mask.sum() < 100  # But not flag everything


class TestCalibrationIntegration:
    """Test integration of calibration steps."""

    def test_full_calibration_workflow(self, calibrations):
        """Both masters pass the checks of data-model sections 7 and 8."""
        assert calibrations["master_bias"].validate()
        assert calibrations["master_flat"].validate()

    def test_calibration_with_cosmic_rays(self, calibrations):
        """A cosmic ray in one flat does not reach the master."""
        flats = list(calibrations["flats"])
        clean = flats[0].data.data
        flats[0].data = CCDData(clean.copy(), unit=u.adu)
        flats[0].data.data[500, 1000] = 200000
        hit, (x_min, _) = create_master_flat(flats, calibrations["master_bias"])
        flats[0].data = CCDData(clean, unit=u.adu)
        assert abs(hit.data.data[500, 1000 - x_min] / calibrations["master_flat"].data.data[500, 1000 - x_min] - 1) < 0.02

    def test_applied_uncertainty_is_the_scatter(self, calibrations, tmp_path):
        """CalibrationSet: the quoted error of a calibrated frame is the scatter that the frame has (FR-014)."""
        from src.models import CalibrationSet, ScienceFrame
        from tests.fixtures.synthetic_data import generate_science_frame
        flat, _ = create_master_flat(calibrations["flats"], calibrations["master_bias"], clip_edges=False)
        frame = ScienceFrame.from_fits(generate_science_frame(tmp_path / "science.fits", num_traces=0, n_cosmic=0, seed=5))
        done = CalibrationSet(calibrations["master_bias"], flat).apply_to_frame(frame)
        window = (slice(1000, 3000), slice(1000, 1200))
        steps = np.diff(done.data[window], axis=1) / np.sqrt(2)
        quoted = np.median(done.uncertainty.array[window])
        assert abs(1.4826 * np.median(np.abs(steps)) / quoted - 1) < 0.1
