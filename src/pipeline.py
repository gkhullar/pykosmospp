"""
Pipeline orchestration for automated spectral reduction.

Per data-model.md §18: Coordinates end-to-end workflow from
raw FITS files to wavelength-calibrated 1D spectra.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, List, Sequence
import logging

import numpy as np
from astropy.io import fits
from astropy.nddata import CCDData

from .calibration.cosmic import detect_cosmic_rays
from .calibration.detector import build_flat_response, calibrate_frame, subtract_bias
from .extraction.findobj_loop import find_objects_single
from .extraction.findobj_types import FindObjConfig
from .extraction.object_spectra import ObjectSpectrum, extract_object, select_traces
from .io.config import load_config
from .io.organize import discover_fits_files
from .wavelength.tilt import fit_tilt_model


logger = logging.getLogger(__name__)


class CriticalPipelineError(Exception):
    """
    Critical error that halts pipeline execution.
    
    Per FR-018: Raised for missing calibrations, invalid FITS headers,
    or other unrecoverable errors.
    """
    pass


class QualityWarning(Warning):
    """
    Quality warning that allows pipeline to continue.
    
    Per FR-018: Issued for poor wavelength RMS, low SNR,
    or other quality concerns.
    """
    pass


@dataclass
class FrameResult:
    """Products of one reduced science frame."""
    path: Path
    status: str                          # DETECTED / NO_DETECTION
    spectra: List[ObjectSpectrum] = field(default_factory=list)
    files: List[Path] = field(default_factory=list)
    findobj: object = None


class PipelineRunner:
    """
    Orchestrates end-to-end spectral reduction workflow.
    
    Per data-model.md §18: Coordinates calibration, wavelength
    calibration, spectral extraction, and quality assessment.
    
    Attributes
    ----------
    input_dir : Path
        Input directory containing raw FITS files
    output_dir : Path
        Output directory for reduced data products
    config : Dict
        Pipeline configuration parameters
    mode : str
        Execution mode ('batch' or 'interactive')
    """
    
    def __init__(
        self,
        input_dir: Path,
        output_dir: Path,
        config: Optional[Dict] = None,
        mode: str = 'batch',
        science: Optional[Sequence[str]] = None
    ):
        """
        Initialize pipeline runner.
        
        Parameters
        ----------
        input_dir : Path
            Input directory
        output_dir : Path
            Output directory
        config : Dict, optional
            Configuration (loads from default if None)
        mode : str
            'batch' or 'interactive'
        science : sequence of str, optional
            Reduce only science frames whose file stem is listed
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.mode = mode
        self.science = set(science) if science else None
        
        # Load configuration
        if config is None:
            config_path = Path(__file__).parent.parent / 'config' / 'kosmos_defaults.yaml'
            self.config = load_config(config_path)
        else:
            self.config = config
        
        for sub in ('calibrations', 'spectra_1d', 'reduced_2d', 'diagnostic_plots'):
            (self.output_dir / sub).mkdir(exist_ok=True, parents=True)

        logger.info(f"Pipeline initialized: {input_dir} -> {output_dir}")
        logger.info(f"Mode: {mode}")
    
    def run(self) -> List[FrameResult]:
        """Reduce every science frame to wavelength-calibrated 1D spectra.

        Raises
        ------
        CriticalPipelineError
            If calibrations are missing or unusable.
        """
        try:
            files = {k: sorted(v) for k, v in discover_fits_files(self.input_dir).items()}
        except (FileNotFoundError, ValueError) as exc:
            raise CriticalPipelineError(str(exc)) from exc
        for kind, need in (('bias', 3), ('flat', 1), ('arc', 1), ('science', 1)):
            if len(files[kind]) < need:
                raise CriticalPipelineError(f"Missing calibration or science data: {len(files[kind])} "
                                            f"{kind} frames found, need {need}")
        science = [p for p in files['science'] if self.science is None or p.stem in self.science]
        if not science:
            raise CriticalPipelineError(f"No science frame matches {sorted(self.science)}")
        logger.info("Input: " + ", ".join(f"{len(v)} {k}" for k, v in files.items()))

        det = self.config['detector']
        bias = np.median([fits.getdata(p).astype(float) for p in files['bias']], axis=0)
        flats = [self._bias_subtracted(p, bias) for p in files['flat']]
        flat = build_flat_response(flats, saturation=det['flat_saturate'])
        fits.writeto(self.output_dir / 'calibrations' / 'master_bias.fits', bias.astype('f4'), overwrite=True)
        fits.writeto(self.output_dir / 'calibrations' / 'flat_response.fits', flat.response.astype('f4'), overwrite=True)
        frac = flat.saturated[:, flat.geometry.col_min:flat.geometry.col_max + 1].mean()
        logger.info(f"Slit columns {flat.geometry.col_min}-{flat.geometry.col_max}; "
                    f"{100 * frac:.0f}% of the flat is saturated")
        arcs = [(self._mid_exposure(p), p) for p in files['arc']]
        return [self._reduce_frame(p, bias, flat, arcs) for p in science]

    @staticmethod
    def _bias_subtracted(path: Path, bias: np.ndarray) -> np.ndarray:
        return subtract_bias(fits.getdata(path), bias, fits.getheader(path))

    @staticmethod
    def _mid_exposure(path: Path) -> float:
        """Mid-exposure time (MJD, header time scale)."""
        from astropy.time import Time
        h = fits.getheader(path)
        return Time(h['DATE-OBS']).mjd + 0.5 * h['EXPTIME'] / 86400.0

    def _reduce_frame(self, path: Path, bias, flat, arcs) -> FrameResult:
        name, det, ext = path.stem, self.config['detector'], self.config['extraction']
        logger.info(f"--- {name}")
        frame = calibrate_frame(fits.getdata(path), bias, flat, fits.getheader(path), gain=det['gain'],
                                readnoise=det['readnoise'], saturation=det['saturate'])
        cr_cfg = self.config['calibration']['cosmic_rays']
        counts = CCDData(frame.data * frame.response + frame.pedestal, unit='electron')
        cr = detect_cosmic_rays(counts, sigma_clip=cr_cfg['sigma_clip'], contrast=cr_cfg['contrast'],
                                max_iterations=cr_cfg['max_iterations'], gain=1.0, readnoise=det['readnoise'])
        mask = cr | frame.mask
        logger.info(f"Cosmic rays: {100 * cr.mean():.1f}% of pixels")

        t_mid = self._mid_exposure(path)
        arc_path = min(arcs, key=lambda a: abs(a[0] - t_mid))[1]
        arc = self._bias_subtracted(arc_path, bias)

        cfg = FindObjConfig.from_dict(self.config)
        # Tilt from the frame's own sky lines; the arc is offset by flexure (002 research F9)
        try:
            tilt = fit_tilt_model(frame.data, flat.geometry, source='sky')
        except ValueError as exc:
            logger.warning(f"Tilt from sky lines failed ({exc}); using the arc")
            tilt = fit_tilt_model(arc, flat.geometry, source='arc')
        fo = find_objects_single(frame.data, frame.variance, mask, geometry=flat.geometry, tilt=tilt,
                                 config=cfg, readnoise=det['readnoise'])
        result = FrameResult(path, fo.status, findobj=fo)
        result.files.append(self.output_dir / 'reduced_2d' / f"{name}_candidates.ecsv")
        fo.to_table().write(result.files[-1], overwrite=True)

        traces = select_traces(fo.traces, fo.candidates, min_z=ext['min_z'])
        logger.info(f"{fo.status}: {len(traces)} continuum objects to extract, {len(fo.candidates)} candidates")
        if not traces:
            logger.warning(f"{name}: nothing extracted (best z={fo.best_z:.1f} at column {fo.best_x:.0f})")
            return result
        for t in traces:
            others = [o for o in traces if o is not t]
            obj = extract_object(frame, fo.sky.model, mask, t, others, arc,
                                 aperture_width=ext['aperture_width'], arc_order=self.config['wavelength']['poly_order'])
            result.spectra.append(obj)
            logger.info(f"  column {obj.meta['TRCX']:.0f}: z={obj.meta['TRCZ']}, median S/N/px={obj.meta['MEDSNR']}, "
                        f"FWHM={obj.meta['PROFFWHM']} px, arc RMS={obj.meta['WAVERMS']} A, "
                        f"sky RMS={obj.meta['SKYRMS']} A ({obj.meta['SKYNLIN']} lines)")
        self._write(result, frame, fo, mask, arc_path)
        return result

    def _write(self, result: FrameResult, frame, fo, mask, arc_path: Path) -> None:
        """1D spectra (FITS table), sky-subtracted 2D frame and QA figures."""
        from .quality.spectrum_plots import plot_2d, plot_arc_solution, plot_spectra, use_project_style
        name, head = result.path.stem, fits.getheader(result.path)
        prov = dict(OBJNAME=head.get('OBJNAME', ''), SRCFILE=result.path.name, ARCFILE=arc_path.name,
                    DATEOBS=head['DATE-OBS'], EXPTIME=head['EXPTIME'], AIRMASS=head.get('AIRMASS', 0.0),
                    GAIN=self.config['detector']['gain'], RDNOISE=self.config['detector']['readnoise'])
        for obj in result.spectra:
            out = self.output_dir / 'spectra_1d' / f"{name}_x{obj.meta['TRCX']:04.0f}.fits"
            obj.table.meta.update(prov)
            obj.table.write(out, overwrite=True)
            result.files.append(out)
        out = self.output_dir / 'reduced_2d' / f"{name}_skysub.fits"
        hdr = fits.Header({k: v for k, v in prov.items()})
        fits.HDUList([fits.PrimaryHDU(header=hdr),
                      fits.ImageHDU((frame.data - fo.sky.model).astype('f4'), name='SKYSUB'),
                      fits.ImageHDU(frame.model_variance(fo.sky.model).astype('f4'), name='VARIANCE'),
                      fits.ImageHDU(fo.sky.model.astype('f4'), name='SKY'),
                      fits.ImageHDU(mask.astype('u1'), name='MASK')]).writeto(out, overwrite=True)
        result.files.append(out)
        use_project_style()
        plots = self.output_dir / 'diagnostic_plots'
        plot_spectra(result.spectra, plots / f"{name}_spectra.png", name)
        plot_2d(frame.data - fo.sky.model, mask, result.spectra, plots / f"{name}_2d.png", name)
        plot_arc_solution(result.spectra[0], plots / f"{name}_arc.png", f"{name} ({arc_path.stem})")
        result.files += [plots / f"{name}_{k}.png" for k in ('spectra', '2d', 'arc')]
