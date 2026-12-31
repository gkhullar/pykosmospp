"""
Pipeline orchestration for automated spectral reduction.

Per data-model.md §18: Coordinates end-to-end workflow from
raw FITS files to wavelength-calibrated 1D spectra.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, List, Sequence
import logging
import os

import numpy as np
from astropy.io import fits
from astropy.nddata import CCDData

from . import __version__
from .calibration.cosmic import detect_cosmic_rays
from .calibration.detector import build_flat_response, calibrate_frame, combine_bias, dark_noise, subtract_bias
from .extraction.findobj_loop import find_objects_single
from .extraction.findobj_types import FindObjConfig
from .extraction.object_spectra import ObjectSpectrum, extract_object, select_traces
from .extraction.evidence import add_evidence, flat_defects
from .extraction.image_candidates import DEFAULTS, add_image_candidates, add_targets, extract_groups, group_trace
from .extraction.review import (apply_decisions, build_candidates, candidate_table, check_same, decisions_path, read_decisions,
                                review_state, run_joint_search, traces_to_extract)
from .io.config import load_config
from .io.inventory import check_setup, read_header
from .io.organize import discover_fits_files
from .wavelength.tilt import fit_tilt_model


logger = logging.getLogger(__name__)
WARM_NOISE = 2.0      # noise outside the slit, relative to photon and read noise, above which a frame is called warm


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
    detector: Dict = field(default_factory=dict)           # state of the detector, for the headers
    joint: object = None
    candidates: List[dict] = field(default_factory=list)   # union of both searches, for review
    slit: object = None                                    # placement of the slit on the image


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
        
        for sub in ('calibrations', 'spectra_1d', 'reduced_2d', 'diagnostic_plots', 'review'):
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

        try:
            check_setup(read_header(p) for k in ('flat', 'arc') for p in files[k])
            check_setup(read_header(p) for p in science)
        except ValueError as exc:
            raise CriticalPipelineError(str(exc)) from exc

        det = self.config['detector']
        bias, used = combine_bias([fits.getdata(p) for p in files['bias']], [read_header(p) for p in files['bias']])
        logger.info(f"Master bias from {used.sum()} of {used.size} frames")
        if not used.all():
            logger.warning("Bias frames with lamp light left out: "
                           + ", ".join(p.name for p, ok in zip(files['bias'], used) if not ok))
        flats = [self._bias_subtracted(p, bias) for p in files['flat']]
        flat = build_flat_response(flats, saturation=det['flat_saturate'])
        for calib, values in (('master_bias', bias), ('flat_response', flat.response)):
            target = self.output_dir / 'calibrations' / f'{calib}.fits'      # moved into place whole: runs may share the folder
            part = target.with_name(f'{calib}_{os.getpid()}.part')
            fits.writeto(part, values.astype('f4'), overwrite=True)
            os.replace(part, target)
        frac = flat.saturated[:, flat.geometry.col_min:flat.geometry.col_max + 1].mean()
        logger.info(f"Slit columns {flat.geometry.col_min}-{flat.geometry.col_max}; "
                    f"{100 * frac:.0f}% of the flat is saturated")
        arcs = [(self._mid_exposure(p), p) for p in files['arc']]
        ev = self.config.get('evidence') or {}
        self._defects = flat_defects(flat.response, flat.saturated, flat.geometry, depth=ev['defect_depth']) if ev.get('enabled') else None
        self._write_provenance(files, science)
        return [self._reduce_frame(p, bias, flat, arcs) for p in science]

    def _write_provenance(self, files, science) -> None:
        """Settings, software versions and input files of this run (constitution III)."""
        import platform
        from datetime import datetime, timezone
        from importlib.metadata import PackageNotFoundError, version
        import yaml
        versions = dict(python=platform.python_version(), pykosmospp=__version__)
        for package in ('numpy', 'scipy', 'astropy', 'specutils', 'matplotlib', 'astroscrappy'):
            try:
                versions[package] = version(package)
            except PackageNotFoundError:
                continue
        used = {k: [str(p) for p in v] for k, v in files.items() if k != 'science'}
        used['science'] = [str(p) for p in science]
        used['input_dir'] = str(self.input_dir.resolve())
        stamp = datetime.now(timezone.utc)
        path = self.output_dir / f"provenance_{stamp:%Y%m%dT%H%M%S%f}.yaml"       # parallel runs share the directory
        path.write_text(yaml.safe_dump(dict(date=stamp.isoformat(timespec='seconds'), versions=versions, files=used,
                                            config=self.config), sort_keys=False))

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
        level, measured, expected = dark_noise(self._bias_subtracted(path, bias), flat.geometry, gain=det['gain'],
                                               readnoise=det['readnoise'])
        readnoise, warm = det['readnoise'], measured > WARM_NOISE * expected
        if warm:                                 # the fixed pattern of the dark signal acts as extra read noise
            readnoise = float(np.sqrt(max(measured ** 2 - max(level, 0.0) * det['gain'], readnoise ** 2)))
            logger.warning(f"{name}: WARM DETECTOR (CCDTEMP={read_header(path).get('CCDTEMP', 'unknown')} K). Noise outside the slit is "
                           f"{measured:.0f} e-, expected {expected:.0f}. Faint sources are lost; dark frames of the same length are needed")
        frame = calibrate_frame(fits.getdata(path), bias, flat, fits.getheader(path), gain=det['gain'],
                                readnoise=readnoise, saturation=det['saturate'])
        cr_cfg = self.config['calibration']['cosmic_rays']
        counts = CCDData(frame.data * frame.response + frame.pedestal, unit='electron')
        cr = detect_cosmic_rays(counts, sigma_clip=cr_cfg['sigma_clip'], contrast=cr_cfg['contrast'],
                                max_iterations=cr_cfg['max_iterations'], gain=1.0, readnoise=readnoise)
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
                                 config=cfg, readnoise=readnoise)
        for c in fo.straight_candidates():
            logger.warning(f"{path.name}: possible straight trace at column {c.x_ref:.0f} (z={c.z:.1f}) was absorbed "
                           "by the sky model; see skysub.illum_columns in the documentation")
        result = FrameResult(path, fo.status, findobj=fo, detector=dict(DARKLVL=round(level, 1), NOISEOFF=round(measured, 1), WARMDET=bool(warm)))
        result.files.append(self.output_dir / 'reduced_2d' / f"{name}_candidates.ecsv")
        fo.to_table().write(result.files[-1], overwrite=True)

        # A second search for faint sources, and the decisions a person has made about the list (003)
        joint = run_joint_search(frame, mask, flat.geometry, fo, self.config)
        rows = build_candidates(fo, joint, frame.data.shape[0])
        residual, model_var = frame.data - fo.sky.model, frame.model_variance(fo.sky.model)
        result.slit = self._image_step(name, fits.getheader(path), rows, fo, residual, model_var, mask)
        unmatched = apply_decisions(rows, read_decisions(decisions_path(self.output_dir, name)))
        for d in add_targets(rows, unmatched, *frame.data.shape):
            logger.warning(f"{name}: the decision about column {d['column']:.0f} matches no candidate and is ignored")
        try:
            check_same(rows)
        except ValueError as exc:
            raise CriticalPipelineError(f"{name}: {exc}") from exc
        if (self.config.get('evidence') or {}).get('enabled'):
            for r in rows:
                r['amplifier_joint'] = frame.data.shape[1] / 2
            add_evidence(rows, self._defects, self.config['evidence'])
        for r in rows:
            if r['decision'] == 'same' and not any(q['decision'] == 'real' or (q['trace'] is not None and q['status'] == 'CONFIRMED')
                                                   for q in rows if abs(q['column'] - r['same_as']) <= 6):
                logger.warning(f"{name}: column {r['column']:.0f} is the same as {r['same_as']:.0f}, which may not be extracted")
        result.joint, result.candidates = joint, rows

        traces = traces_to_extract(select_traces(fo.traces, fo.candidates, min_z=ext['min_z']), rows)
        self._remove_rejected(name, rows)
        result.files.append(self.output_dir / 'review' / f"{name}_candidates.ecsv")
        table = candidate_table(rows)
        if result.slit is not None:
            table.meta['slit'] = {k: v.item() if hasattr(v, 'item') else v for k, v in vars(result.slit).items()}
        table.write(result.files[-1], overwrite=True)
        logger.info(f"{fo.status}: {len(traces)} continuum objects to extract, {len(rows)} candidates to review "
                    f"({sum(r['found_by'] == 'joint' for r in rows)} only in the joint search)")
        if not traces:
            logger.warning(f"{name}: nothing extracted (best z={fo.best_z:.1f} at column {fo.best_x:.0f})")
        groups = extract_groups(rows, residual, model_var, mask, reach=ext['aperture_width'])
        parts = {}
        for r in (r for r in rows if id(r) in groups):
            t = min(traces, key=lambda t: abs(t.x_at(frame.data.shape[0] // 2) - r['column']))
            parts[id(t)] = groups[id(r)]
            group_trace(t, groups[id(r)])
        for t in traces:
            others = [o for o in traces if o is not t]
            obj = extract_object(frame, fo.sky.model, mask, t, others, arc,
                                 aperture_width=ext['aperture_width'], arc_order=self.config['wavelength']['poly_order'],
                                 joint=parts.get(id(t)))
            near = [r for r in rows if r['extracted'] and abs(r['column'] - obj.meta['TRCX']) <= 6 and r['decision']]
            obj.table.meta['REVIEW'] = obj.meta['REVIEW'] = near[0]['decision'] if near else ''
            if near and near[0].get('target'):
                obj.table.meta['TARGET'] = obj.meta['TARGET'] = near[0]['target']
            result.spectra.append(obj)
            logger.info(f"  column {obj.meta['TRCX']:.0f}: z={obj.meta['TRCZ']}, median S/N/px={obj.meta['MEDSNR']}, "
                        f"FWHM={obj.meta['PROFFWHM']} px, arc RMS={obj.meta['WAVERMS']} A, "
                        f"sky RMS={obj.meta['SKYRMS']} A ({obj.meta['SKYNLIN']} lines)")
        self._write(result, frame, fo, mask, arc_path)
        if self.config.get('review', {}).get('enabled', False):
            self._review(result)
        return result

    def _image_step(self, name, head, rows, fo, residual, variance, mask):
        """Place the slit on the image and add the objects it shows (007). Never stops the reduction."""
        from .quality.field_image import load_field_image
        from .quality.slit_identify import header_slit_pa, place_slit
        cfg = dict(DEFAULTS, **(self.config.get('image_candidates') or {}))
        if not cfg['enabled']:
            return None
        try:
            field_image = load_field_image(self.config.get('identify') or {}, dict(FIELDRA=str(head.get('RA', '')), FIELDDEC=str(head.get('DEC', ''))),
                                           self.output_dir / 'images')
            if field_image is None:
                return None
            best = max((t for t in fo.traces if t.channel == 'continuum' and t.sign > 0 and t.status == 'CONFIRMED'),
                       key=lambda t: t.snr_estimate, default=None)
            slit = place_slit(residual, mask.astype(float), fo.sky.model, None if best is None else best.spatial_positions, field_image,
                              header_slit_pa(head), name)
            if not (slit.secure or slit.from_header):
                return None
            return add_image_candidates(rows, field_image, slit, residual, variance, mask, self._defects, cfg)
        except (OSError, ValueError) as exc:
            logger.warning(f"{name}: no candidates from the image ({exc})")
            return None

    def _remove_rejected(self, name: str, rows) -> None:
        """Delete spectra of an earlier reduction whose object was since judged not real."""
        gone = [r['column'] for r in rows if r['decision'] in ('not_real', 'same')]
        for f in (self.output_dir / 'spectra_1d').glob(f"{name}_x*.fits"):
            if any(abs(fits.getval(f, 'TRCX', ext=1) - c) <= 6 for c in gone):
                logger.info(f"Removing {f.name}: judged not real")
                f.unlink()

    def _remove_outdated(self, name: str, current) -> None:
        """Delete spectra of this frame that the present run did not write; the folder must show one reduction, not two."""
        for f in (self.output_dir / 'spectra_1d').glob(f"{name}_x*.fits"):
            if f not in current:
                logger.info(f"Removing {f.name}: from an earlier reduction of this frame")
                f.unlink()

    def _review(self, result: FrameResult) -> None:
        """Slit match (if an image is configured) and review page. Never stops the reduction."""
        from .quality.review_page import review_frame, write_index
        try:
            result.files.append(review_frame(self.output_dir, result.path.stem, self.config))
            write_index(self.output_dir)
        except (OSError, ValueError) as exc:
            logger.warning(f"{result.path.stem}: no review page ({exc})")

    def _write(self, result: FrameResult, frame, fo, mask, arc_path: Path) -> None:
        """1D spectra (FITS table), sky-subtracted 2D frame and QA figures."""
        from .quality.slit_identify import header_slit_pa
        from .quality.spectrum_plots import plot_2d, plot_arc_solution, plot_spectra, use_project_style
        name, head = result.path.stem, fits.getheader(result.path)
        prov = dict(OBJNAME=head.get('OBJNAME', ''), SRCFILE=result.path.name, ARCFILE=arc_path.name, PIPEVER=__version__,
                    REVSTAT=review_state(result.candidates),
                    DATEOBS=head['DATE-OBS'], EXPTIME=head['EXPTIME'], AIRMASS=head.get('AIRMASS', 0.0),
                    GAIN=self.config['detector']['gain'], RDNOISE=self.config['detector']['readnoise'],
                    **result.detector,
                    FIELDRA=str(head.get('RA', '')), FIELDDEC=str(head.get('DEC', '')))
        slit_pa = header_slit_pa(head)
        if slit_pa is not None:
            prov['SLITPA'] = slit_pa                 # degrees; detector columns increase this way
        for obj in result.spectra:
            out = self.output_dir / 'spectra_1d' / f"{name}_x{obj.meta['TRCX']:04.0f}.fits"
            obj.table.meta.update(prov)
            obj.table.write(out, overwrite=True)
            result.files.append(out)
        self._remove_outdated(name, set(result.files))
        out = self.output_dir / 'reduced_2d' / f"{name}_skysub.fits"
        hdr = fits.Header({k: v for k, v in prov.items()})
        fits.HDUList([fits.PrimaryHDU(header=hdr),
                      fits.ImageHDU((frame.data - fo.sky.model).astype('f4'), name='SKYSUB'),
                      fits.ImageHDU(frame.model_variance(fo.sky.model).astype('f4'), name='VARIANCE'),
                      fits.ImageHDU(fo.sky.model.astype('f4'), name='SKY'),
                      fits.ImageHDU(mask.astype('u1'), name='MASK')]).writeto(out, overwrite=True)
        result.files.append(out)
        if not result.spectra:
            return
        use_project_style()
        plots = self.output_dir / 'diagnostic_plots'
        plot_spectra(result.spectra, plots / f"{name}_spectra.png", name)
        plot_2d(frame.data - fo.sky.model, mask, result.spectra, plots / f"{name}_2d.png", name)
        plot_arc_solution(result.spectra[0], plots / f"{name}_arc.png", f"{name} ({arc_path.stem})")
        result.files += [plots / f"{name}_{k}.png" for k in ('spectra', '2d', 'arc')]
