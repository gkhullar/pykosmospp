"""
Command-line interface for KOSMOS spectral reduction pipeline.

Per contracts/cli-spec.yaml: Provides kosmos-reduce command
with calibrate subcommand and comprehensive error handling.
"""

import argparse
import sys
import logging
from pathlib import Path

from .pipeline import PipelineRunner, CriticalPipelineError, QualityWarning
from .io.config import load_config
from .calibration.combine import create_master_bias, create_master_flat
from .models import ObservationSet


# Exit codes per contracts/cli-spec.yaml
EXIT_SUCCESS = 0
EXIT_MISSING_CALIBRATIONS = 1
EXIT_INVALID_INPUT = 2
EXIT_WAVELENGTH_FAILED = 3
EXIT_NO_TRACES = 4
EXIT_USER_CANCELED = 5


def setup_logging(verbose: bool = False, log_file: Path = None):
    """
    Configure logging for the pipeline.
    
    Parameters
    ----------
    verbose : bool
        Enable verbose (DEBUG) logging
    log_file : Path, optional
        Log file path
    """
    level = logging.DEBUG if verbose else logging.INFO
    
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers,
        force=True               # a program that calls main() may have set up logging already
    )


def cmd_calibrate(args):
    """
    Generate master calibrations only.
    
    Per contracts/cli-spec.yaml: Creates master bias and flat,
    saves to output_dir/calibrations/
    
    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments
    
    Returns
    -------
    int
        Exit code
    """
    logger = logging.getLogger(__name__)
    
    try:
        logger.info("Creating master calibrations...")
        
        # Discover frames
        try:
            obs_set = ObservationSet.from_directory(args.input_dir)
        except (FileNotFoundError, ValueError) as exc:
            logger.error(f"Calibration frames cannot be used: {exc}")
            return EXIT_MISSING_CALIBRATIONS
        
        # Check for required frames
        if len(obs_set.bias_frames) == 0:
            logger.error("No bias frames found")
            return EXIT_MISSING_CALIBRATIONS
        
        if len(obs_set.flat_frames) == 0:
            logger.error("No flat frames found")
            return EXIT_MISSING_CALIBRATIONS
        
        # Create master bias
        logger.info(f"Creating master bias from {len(obs_set.bias_frames)} frames...")
        master_bias = create_master_bias(obs_set.bias_frames, method='median')
        
        # Save bias
        output_dir = Path(args.output_dir)
        calib_dir = output_dir / 'calibrations'
        calib_dir.mkdir(exist_ok=True, parents=True)
        
        from .io.fits import write_fits_with_provenance
        bias_path = calib_dir / 'master_bias.fits'
        write_fits_with_provenance(master_bias.data, bias_path, master_bias.provenance, overwrite=True)
        logger.info(f"  Saved: {bias_path}")
        
        # Create master flat
        logger.info(f"Creating master flat from {len(obs_set.flat_frames)} frames...")
        # Kept on the full detector, so that it lines up with raw frames
        master_flat, _ = create_master_flat(obs_set.flat_frames, master_bias, method='median', clip_edges=False)
        
        # Save flat
        flat_path = calib_dir / 'master_flat.fits'
        write_fits_with_provenance(master_flat.data, flat_path, master_flat.provenance, overwrite=True)
        logger.info(f"  Saved: {flat_path}")
        
        logger.info("✓ Calibrations complete")
        return EXIT_SUCCESS
    
    except Exception as e:
        logger.error(f"Calibration failed: {e}", exc_info=True)
        return EXIT_INVALID_INPUT


def cmd_reduce(args):
    """
    Execute full reduction pipeline.
    
    Per contracts/cli-spec.yaml: Runs end-to-end workflow from
    raw FITS to wavelength-calibrated 1D spectra.
    
    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments
    
    Returns
    -------
    int
        Exit code
    """
    logger = logging.getLogger(__name__)
    
    try:
        # Load configuration
        if args.config:
            config = load_config(args.config)
        else:
            config_path = Path(__file__).parent.parent / 'config' / 'kosmos_defaults.yaml'
            config = load_config(config_path)
        
        # Override config with command-line options
        if args.max_traces:
            config['findobj']['maxnumber_sci'] = args.max_traces
        
        # Create pipeline runner
        runner = PipelineRunner(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            config=config,
            mode=args.mode,
            science=getattr(args, 'science', None)
        )
        
        # Validate only mode
        if args.validate_only:
            logger.info("Validation mode: checking inputs only")
            try:
                ObservationSet.from_directory(args.input_dir, config).validate_completeness()
            except (FileNotFoundError, ValueError) as exc:
                logger.error(f"Incomplete observation set: {exc}")
                return EXIT_MISSING_CALIBRATIONS
            
            logger.info("✓ Validation passed")
            return EXIT_SUCCESS
        
        # Run pipeline
        reduced_data_list = runner.run()
        
        logger.info(f"✓ Reduced {len(reduced_data_list)} frames, {sum(len(r.spectra) for r in reduced_data_list)} spectra")
        if config.get('review', {}).get('enabled', False):
            from .quality.review_page import closing_lines
            print('\n'.join(closing_lines(args.output_dir)))
        return EXIT_SUCCESS
    
    except CriticalPipelineError as e:
        logger.error(f"Pipeline error: {e}")
        
        # Determine appropriate exit code
        error_msg = str(e).lower()
        if 'calibration' in error_msg or 'missing' in error_msg:
            return EXIT_MISSING_CALIBRATIONS
        elif 'wavelength' in error_msg:
            return EXIT_WAVELENGTH_FAILED
        elif 'trace' in error_msg:
            return EXIT_NO_TRACES
        else:
            return EXIT_INVALID_INPUT
    
    except KeyboardInterrupt:
        logger.info("Pipeline canceled by user")
        return EXIT_USER_CANCELED
    
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return EXIT_INVALID_INPUT


# ---------------------------------------------------------------------------
# 002 injection-recovery harness (User Story 1, task T020)
# ---------------------------------------------------------------------------

DEFAULT_KNOWN_SOURCES = [(880.0, 980.0)]   # provisional zone for science.0025 until T012 truth exists
TRUTH_DIR = Path(__file__).resolve().parent.parent / 'tests' / 'fixtures' / 'truth'


def add_injection_test_arguments(p):
    """Arguments of ``kosmos-reduce injection-test`` (002 contracts/python-api.md)."""
    p.add_argument('--grid', choices=['fast', 'full'], default='fast',
                   help='Injection grid tier (default: fast)')
    p.add_argument('--mode', choices=['single', 'ab', 'both'], default='both',
                   help='Frame mode(s) to run (default: both)')
    p.add_argument('--detection-mode', choices=['pypeit', 'bank', 'both'], default='bank',
                   help='Detector configuration (default: bank)')
    p.add_argument('--real-frame', type=Path, default=None,
                   help='Real KOSMOS science frame to inject into (A frame)')
    p.add_argument('--real-frame-b', type=Path, default=None,
                   help='Real B frame for A/B injection (with the grid dither)')
    p.add_argument('--flat', type=Path, default=None,
                   help='Flat field used to measure the illuminated slit of real frames '
                        '(default: estimated from the science frame sky)')
    p.add_argument('--bias-dir', type=Path, default=None,
                   help='Directory of bias frames for real frames (default: per-row level '
                        'from columns outside the slit)')
    p.add_argument('--output', type=Path, required=True, help='Output directory')
    p.add_argument('--seed', type=int, default=0, help='Base random seed (default: 0)')
    p.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    p.add_argument('--log-file', type=Path, help='Log file path')
    return p


def _known_sources_for(frame_path):
    """Exclusion zones from tests/fixtures/truth/<stem>.yaml, else the provisional default."""
    import yaml
    truth = TRUTH_DIR / (Path(frame_path).stem + '.yaml')
    if not truth.exists():
        return list(DEFAULT_KNOWN_SOURCES), 'provisional'
    doc = yaml.safe_load(truth.read_text()) or {}
    zones = [tuple(map(float, z)) for z in doc.get('exclusion_zones', [])]
    for src in doc.get('sources', []) or []:
        cols = src.get('columns', src.get('x', src.get('col')))
        if isinstance(cols, dict):
            cols = list(cols.values())
        cols = [float(c) for c in (cols if isinstance(cols, (list, tuple)) else [cols]) if c is not None]
        if not cols:
            continue
        pad = 3.0 * float(src.get('fwhm', 10.0))
        zones.append((min(cols) - pad, max(cols) + pad))
    return zones, str(truth)


def _load_real(args, logger):
    import glob
    import numpy as np
    from astropy.io import fits
    from .conventions import SlitGeometry
    from .validation.injection import load_real_frame

    bias_frames = None
    if args.bias_dir is not None:
        bias_frames = sorted(glob.glob(str(Path(args.bias_dir) / '*.fits')))
    if args.flat is not None:
        flat = fits.getdata(args.flat).astype(float)
        if bias_frames:
            flat = flat - np.median([fits.getdata(b).astype(float) for b in bias_frames], axis=0)
        else:
            flat = flat - np.median(flat[:, -48:])
        geometry = SlitGeometry.from_flat(flat)
    else:
        geometry = None
    data, var, mask = load_real_frame(args.real_frame, bias_frames, geometry=geometry)
    if geometry is None:
        geometry = SlitGeometry.from_flat(data)
        logger.warning('No --flat given: illuminated slit estimated from the science sky '
                       f'(columns {geometry.col_min}-{geometry.col_max})')
    known, origin = _known_sources_for(args.real_frame)
    logger.info(f'Known-source exclusion zones ({origin}): {known}')
    real = dict(data=data, variance=var, mask=mask, geometry=geometry, known_sources=known,
                readnoise=3.7, path=str(args.real_frame), known_origin=origin)
    if args.real_frame_b is not None:
        db, vb, mb = load_real_frame(args.real_frame_b, bias_frames, geometry=geometry)
        real.update(data_b=db, variance_b=vb, mask_b=mb, path_b=str(args.real_frame_b))
    return real


def cmd_injection_test(args):
    """Run the injection-recovery grid (002 User Story 1) and write CSV/PNG reports."""
    import json
    import time
    from .validation.recovery import GRIDS, make_detector, run_grid

    logger = logging.getLogger(__name__)
    grid = GRIDS[args.grid]
    modes = ['single', 'ab'] if args.mode == 'both' else [args.mode]
    det_modes = ['pypeit', 'bank'] if args.detection_mode == 'both' else [args.detection_mode]
    if args.real_frame_b is not None and args.real_frame is None:
        logger.error('--real-frame-b requires --real-frame')
        return EXIT_INVALID_INPUT
    real = _load_real(args, logger) if args.real_frame is not None else None
    if real is not None and 'ab' in modes and real.get('data_b') is None:
        logger.warning('A/B mode on real frames needs --real-frame-b; running single mode only')
        modes = [m for m in modes if m != 'ab']
        if not modes:
            return EXIT_INVALID_INPUT

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(grid=args.grid, modes=modes, seed=args.seed, real_frame=None if real is None else real['path'],
                   real_frame_b=None if real is None else real.get('path_b'),
                   known_sources=None if real is None else real['known_sources'], results={})
    for dm in det_modes:
        t0 = time.perf_counter()
        logger.info(f'Injection grid {args.grid} | detection_mode={dm} | modes={modes}')
        try:
            table = run_grid(grid, make_detector(dm), tier=args.grid, seed=args.seed, modes=modes, real=real)
        except ImportError as exc:
            logger.error(f'Object finding is not available ({exc}); implement '
                         'src/extraction/findobj_loop.py (002 US2) first')
            return EXIT_INVALID_INPUT
        sub = out / dm / ('real' if real is not None else 'synthetic')
        table.to_csv(sub)
        table.plot(sub / 'completeness.png')
        summary['results'][dm] = dict(
            output=str(sub), runtime_s=time.perf_counter() - t0,
            completeness=table.completeness(), false_positives=table.false_positives_per_frame(),
            meta={k: v for k, v in table.meta.items() if k != 'grid'})
        for row in table.completeness():
            logger.info(f"  {row['cls']:9s} {row['mode']:6s} S/N={row['snr']:5.1f}: "
                        f"{row['k']}/{row['n']} = {row['frac']:.2f} [{row['lo68']:.2f}, {row['hi68']:.2f}]")
        for row in table.false_positives_per_frame():
            logger.info(f"  false positives ({row['mode']}): {row['fp_per_frame']:.3f}/frame "
                        f"over {row['n_frames']} blank frames")
    with open(out / 'summary.json', 'w') as fh:
        json.dump(summary, fh, indent=2, default=str)
    logger.info(f'Wrote {out}')
    return EXIT_SUCCESS


def add_calibrate_arguments(p):
    """Arguments of ``kosmos-reduce calibrate``."""
    p.add_argument('input_dir', type=Path, help='Input directory containing raw FITS files')
    p.add_argument('--output-dir', type=Path, default=Path('./calibrations'),
                   help='Output directory (default: ./calibrations)')
    p.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    p.add_argument('--log-file', type=Path, help='Log file path')
    return p


def add_image_arguments(p):
    """Image choice shared by ``identify`` and ``review``; each option overrides the ``identify`` config section."""
    p.add_argument('--config', type=Path, help='Configuration file (default: config/kosmos_defaults.yaml)')
    p.add_argument('--image-source', choices=['none', 'legacy', 'file', 'directory'],
                   help='legacy downloads from legacysurvey.org, which sends it the field position')
    p.add_argument('--image', type=Path, help='Your own FITS image, or a directory of them')
    p.add_argument('--image-pixscale', type=float, help='arcsec/px, for an image without WCS')
    p.add_argument('--ra', type=float, help='Field centre, degrees (default: header of the science frame)')
    p.add_argument('--dec', type=float, help='Field centre, degrees')
    p.add_argument('--layer', help='Legacy Surveys layer (default: ls-dr10)')
    p.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    p.add_argument('--log-file', type=Path, help='Log file path')
    return p


def image_config(args) -> dict:
    """Configuration with the image options of the command line applied."""
    config = load_config(args.config or Path(__file__).parent.parent / 'config' / 'kosmos_defaults.yaml')
    ident = config['identify'] = dict(config.get('identify') or {})
    if args.image is not None:
        ident.update(image_path=str(args.image), image_source='directory' if args.image.is_dir() else 'file')
    for key, value in (('image_source', args.image_source), ('image_pixscale', args.image_pixscale),
                       ('ra', args.ra), ('dec', args.dec), ('layer', args.layer)):
        if value is not None:
            ident[key] = value
    return config


def add_identify_arguments(p):
    """Arguments of ``kosmos-reduce identify``."""
    p.add_argument('reduced_dir', type=Path, help='Output directory of a previous reduction')
    p.add_argument('--frame', required=True, metavar='STEM', help='Science frame, e.g. science.0025')
    p.add_argument('--extra-column', type=float, action='append', default=[], metavar='COLUMN',
                   help='Also mark this detector column (repeatable)')
    return add_image_arguments(p)


def cmd_identify(args):
    """Match the slit to a sky image and list the object behind each trace."""
    from astropy.io import fits
    from .quality.field_image import load_field_image
    from .quality.slit_identify import identify_frame
    logger = logging.getLogger(__name__)
    try:
        settings = image_config(args)['identify']
        if (settings.get('image_source') or 'none') == 'none':
            if args.ra is None or args.dec is None:
                raise ValueError('no image chosen; use --image-source legacy, or --image FILE_OR_DIRECTORY')
            settings['image_source'] = 'legacy'        # --ra --dec alone has always meant a download
        header = fits.getheader(args.reduced_dir / 'reduced_2d' / f'{args.frame}_skysub.fits')
        field = load_field_image(settings, header, args.reduced_dir / 'images')
        sol, objects = identify_frame(args.reduced_dir, args.frame, field=field, extra_columns=args.extra_column)
    except (OSError, ValueError) as exc:   # includes missing files and network errors
        logger.error(f'Identification failed: {exc}')
        return EXIT_INVALID_INPUT
    logger.info(f'Slit PA {sol.pa:.1f} deg, scale {sol.scale:.4f} arcsec/px, correlation {sol.correlation:.2f} '
                f'(next placement {sol.runner_up:.2f}): {"secure" if sol.secure else "AMBIGUOUS"}')
    for r in objects:
        logger.info(f"  column {r['column']:.0f}: RA {r['ra']:.5f} Dec {r['dec']:+.5f}  "
                    + "  ".join(f"{b}={r[b]:.2f}" for b in field.bands))
    return EXIT_SUCCESS


def add_review_arguments(p):
    """Arguments of ``kosmos-reduce review``."""
    p.add_argument('reduced_dir', type=Path, help='Output directory of a previous reduction')
    p.add_argument('--frame', required=True, metavar='STEM', help='Science frame, e.g. science.0025')
    p.add_argument('--decisions', type=Path, metavar='CSV', help='Add the decisions saved from the review page')
    p.add_argument('--blind', action='store_true', help='Hide significances and flags on the page')
    p.add_argument('--real', type=float, action='append', default=[], metavar='COLUMN', help='Mark as real (repeatable)')
    p.add_argument('--not-real', type=float, action='append', default=[], metavar='COLUMN',
                   help='Mark as not real (repeatable)')
    return add_image_arguments(p)


def cmd_review(args):
    """Record decisions about candidates and write the review page of one frame."""
    from astropy.table import Table
    from .extraction.review import MATCH_TOLERANCE, decisions_path, match_tolerance, merge_decisions, read_decisions, write_decisions
    from .quality.review_page import review_frame
    logger = logging.getLogger(__name__)
    try:
        if args.decisions is not None and not args.decisions.exists():
            raise FileNotFoundError(f'{args.decisions} does not exist')
        new = read_decisions(args.decisions) if args.decisions is not None else []
        listed = args.reduced_dir / 'review' / f'{args.frame}_candidates.ecsv'
        tolerance = match_tolerance(Table.read(listed)) if listed.exists() else MATCH_TOLERANCE
        new = merge_decisions(new, [dict(column=c, decision='real', note='') for c in args.real]
                              + [dict(column=c, decision='not_real', note='') for c in args.not_real], tolerance)
        if new:
            path = decisions_path(args.reduced_dir, args.frame)
            write_decisions(path, merge_decisions(read_decisions(path), new, tolerance))
            logger.info(f'{len(new)} decisions recorded in {path}. Reduce the frame again to apply them.')
        logger.info(f'Review page: {review_frame(args.reduced_dir, args.frame, image_config(args), blind=args.blind or None)}')
    except (OSError, ValueError) as exc:
        logger.error(f'Review failed: {exc}')
        return EXIT_INVALID_INPUT
    return EXIT_SUCCESS


def add_apply_arguments(p):
    """Arguments of ``kosmos-reduce apply``."""
    p.add_argument('reduced_dir', type=Path, help='Output directory of a previous reduction')
    p.add_argument('--decisions', type=Path, nargs='+', default=[], metavar='PATH',
                   help='Saved decision files, or the folder that contains them (default: files already in review/)')
    p.add_argument('--processes', type=int, default=2, metavar='N', help='For stacks: frames reduced at the same time (default: 2)')
    return p


def cmd_apply(args):
    """Store saved decisions and reduce the frames again whose decisions changed. Nothing changes if a file is wrong."""
    from astropy.io import fits
    from astropy.table import Table
    from .extraction.review import apply_decisions, check_same, collect_decision_files, decisions_path, match_tolerance, merge_decisions, read_decisions, write_decisions
    from .io.organize import last_run
    from .quality.review_page import closing_lines
    logger, out = logging.getLogger(__name__), args.reduced_dir
    stacks = (out / 'groups.csv').exists()            # the folder holds stacks (006)
    try:
        tables = {p.name[:-len('_candidates.ecsv')]: p for p in sorted((out / 'review').glob('*_candidates.ecsv'))}
        if not tables:
            raise FileNotFoundError(f'{out} contains no reduced frames')
        observed = {f: str(fits.getheader(out / 'reduced_2d' / f'{f}_skysub.fits').get('DATEOBS', '')) for f in tables}
        new, ignored = collect_decision_files(args.decisions, observed)
        for line in ignored:
            print(f'Ignored {line}')
        todo = {}
        for frame, path in tables.items():
            table = Table.read(path)
            tolerance = match_tolerance(table)
            marks = merge_decisions(read_decisions(decisions_path(out, frame)), new.get(frame, []), tolerance)
            rows = [dict(column=float(c), decision='', note='', same_as=float('nan')) for c in table['column']]
            for d in (d for d in apply_decisions(rows, marks, tolerance) if not d.get('target')):      # clicked places become candidates
                logger.warning(f"{frame}: the decision about column {d['column']:.0f} matches no candidate")
            check_same(rows, tolerance)
            before = ['' if hasattr(d, 'mask') else str(d) for d in table['decision']]
            if frame in new or [r['decision'] for r in rows] != before:
                todo[frame] = marks
        runs = {} if stacks else {frame: last_run(out, frame) for frame in todo}
    except (OSError, ValueError) as exc:
        logger.error(f'Nothing was changed: {exc}')
        return EXIT_INVALID_INPUT
    if not todo:
        print('No new decisions.')
    try:
        for frame, marks in todo.items():
            write_decisions(decisions_path(out, frame), marks, observed[frame])
            if stacks:
                from .extraction.stack import extract_stack
                from .quality.review_page import review_frame, write_index
                extract_stack(out, frame, processes=args.processes)
                review_frame(out, frame, last_run(out.parent, fits.getheader(out / 'reduced_2d' / f'{frame}_skysub.fits')['STACKFR'].split(',')[0])[1])
                write_index(out)
                continue
            raw, config = runs[frame]
            PipelineRunner(raw, out, config=config, science=[frame]).run()
    except (CriticalPipelineError, FileNotFoundError) as exc:
        logger.error(f'Pipeline error: {exc}')
        return EXIT_INVALID_INPUT
    print('\n'.join(closing_lines(out)))
    return EXIT_SUCCESS


def add_stack_arguments(p):
    """Arguments of ``kosmos-reduce stack``."""
    p.add_argument('reduced_dir', type=Path, help='Output directory of a previous reduction')
    p.add_argument('--groups', type=Path, metavar='FILE', help='Your edited copy of stacks/groups.csv')
    p.add_argument('--only', metavar='GROUP', help='Stack one group only')
    p.add_argument('--config', type=Path, help='Configuration file (default: that of the reduction)')
    return p


def cmd_stack(args):
    """Stack the frames of each target that show the same strip of sky, search the stacks, write their review pages (006)."""
    from .extraction.stack import run_stack
    from .quality.review_page import closing_lines
    try:
        done = run_stack(args.reduced_dir, groups_file=args.groups, only=args.only, config=load_config(args.config) if args.config else None)
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).error(str(exc))
        return EXIT_INVALID_INPUT
    if not done:
        print('Nothing to stack: no two frames show the same strip of sky.')
        return EXIT_SUCCESS
    for s in done:
        print(f"{s.name}: " + ", ".join(f"{f.name} ({f.shift:+.1f} columns, from {f.shift_source})" for f in s.frames))
        print("".join(f"  {n}\n" for n in s.notes), end="")
    print('Stacks are experimental until version 1.0: check them against the single frames.')
    print(f"Groups and shifts, which you can edit: {(args.reduced_dir / 'stacks' / 'groups.csv').resolve()}")
    print('\n'.join(closing_lines(args.reduced_dir / 'stacks')))
    return EXIT_SUCCESS


def add_sheets_arguments(p):
    """Arguments of ``kosmos-reduce sheets``."""
    p.add_argument('reduced_dir', type=Path, help='Output directory of a previous reduction')
    p.add_argument('--target', action='append', metavar='NAME', help='Only this target (repeatable)')
    p.add_argument('--no-desi', action='store_true', help='Do not look for DESI spectra')
    p.add_argument('--processes', type=int, default=2, metavar='N', help='Targets drawn at the same time (default: 2)')
    return add_image_arguments(p)


def cmd_sheets(args):
    """One PDF per target: every object with its spectra, place on the sky, colours and DESI spectrum (008)."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from .io.organize import last_run
    from .quality.object_sheets import targets, write_sheets
    logger = logging.getLogger(__name__)
    try:
        todo = targets(args.reduced_dir)
        if not todo:
            raise FileNotFoundError(f'No reduced frames in {args.reduced_dir}')
        unknown = set(args.target or ()) - set(todo)
        if unknown:
            raise ValueError(f"no target {', '.join(sorted(unknown))}; there are {', '.join(todo)}")
        config = image_config(args)
        chosen = any((args.config, args.image, args.image_source))
        config['sheets'] = {**(config.get('sheets') or {}), **({'desi': False} if args.no_desi else {})}
        jobs = []
        for name, frames in todo.items():
            if args.target and name not in args.target:
                continue
            own = config if chosen else {**config, 'identify': last_run(args.reduced_dir, frames[0])[1].get('identify') or {}}
            jobs.append((args.reduced_dir, name, frames, own))
        if args.processes > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(min(args.processes, len(jobs)), mp_context=get_context('spawn')) as pool:
                done = list(pool.map(write_sheets, *zip(*jobs)))
        else:
            done = [write_sheets(*j) for j in jobs]
    except (OSError, ValueError) as exc:
        logger.error(f'Sheets failed: {exc}')
        return EXIT_INVALID_INPUT
    for (_, name, _, own), path in zip(jobs, done):
        print(f'{name}: {path.resolve() if path else "no spectra"}')
    if all((j[3].get('identify') or {}).get('image_source') in (None, 'none') for j in jobs):
        print('No sky images: the reduction used none. Add --image-source legacy, or --image FILE.')
    return EXIT_SUCCESS


def add_inventory_arguments(p):
    """Arguments of ``kosmos-reduce inventory``."""
    p.add_argument('folder', type=Path, help='Folder with raw data of one or more nights')
    p.add_argument('--sort', type=Path, metavar='DIR', help='Link each night and set-up into DIR, ready to reduce')
    p.add_argument('--table', type=Path, metavar='FILE', help='Write one row per exposure (.csv or .ecsv)')
    return p


def cmd_inventory(args):
    """List nights, set-ups and problems from the headers; optionally sort the frames with links."""
    from .io.inventory import inventory, sort_night, summary_lines
    try:
        table = inventory(args.folder)
    except FileNotFoundError as exc:
        logging.getLogger(__name__).error(str(exc))
        return EXIT_INVALID_INPUT
    print("\n".join(summary_lines(table)))
    if args.table is not None:
        table.write(args.table, overwrite=True)
    if args.sort is not None:
        print("\n".join(f"Sorted: {folder}" for folder in sort_night(table, args.sort)))
    return EXIT_SUCCESS


def main(argv=None):
    """
    Main entry point for kosmos-reduce CLI.
    
    Per contracts/cli-spec.yaml: Provides main command with
    calibrate subcommand and comprehensive options.
    """
    parser = argparse.ArgumentParser(
        prog='kosmos-reduce',
        description='KOSMOS Spectroscopy Reduction Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Full reduction
  kosmos-reduce /path/to/data --output-dir ./reduced
  
  # Generate calibrations only
  kosmos-reduce calibrate /path/to/data --output-dir ./calibrations
  
  # Which sky object is each trace?
  kosmos-reduce identify ./reduced --frame science.0025 --image-source legacy

  # Which candidates are real?
  kosmos-reduce review ./reduced --frame science.0025 --image my_images/

  # Validate inputs
  kosmos-reduce /path/to/data --validate-only
  
  # Custom configuration
  kosmos-reduce /path/to/data --config my_config.yaml --max-traces 3
        '''
    )
    
    # Global arguments
    parser.add_argument(
        'input_dir',
        type=Path,
        help='Input directory containing raw FITS files'
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('./reduced'),
        help='Output directory (default: ./reduced)'
    )
    parser.add_argument(
        '--config',
        type=Path,
        help='Configuration file (default: config/kosmos_defaults.yaml)'
    )
    parser.add_argument(
        '--mode',
        choices=['batch', 'interactive'],
        default='batch',
        help='Execution mode (default: batch)'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    parser.add_argument(
        '--log-file',
        type=Path,
        help='Log file path'
    )
    parser.add_argument(
        '--validate-only',
        action='store_true',
        help='Validate inputs without processing'
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Overwrite existing output files'
    )
    parser.add_argument(
        '--max-traces',
        type=int,
        help='Maximum number of traces to extract'
    )
    parser.add_argument(
        '--science',
        action='append',
        metavar='STEM',
        help='Reduce only this science frame, e.g. science.0025 (repeatable)'
    )
    
    # Subcommands
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # calibrate subcommand
    add_calibrate_arguments(subparsers.add_parser(
        'calibrate',
        help='Generate master calibrations only'
    ))

    # injection-test subcommand (002 US1); listed here for --help. Because the
    # top-level parser has a required positional input_dir, it is dispatched
    # before parsing (see below).
    add_injection_test_arguments(subparsers.add_parser(
        'injection-test',
        help='Injection-recovery grid for faint trace detection (002)'
    ))

    add_identify_arguments(subparsers.add_parser(
        'identify',
        help='Identify each trace on a sky image'
    ))

    add_review_arguments(subparsers.add_parser(
        'review',
        help='Review page: decide which candidates are real'
    ))

    add_apply_arguments(subparsers.add_parser('apply', help='Apply the decisions saved from the review pages'))
    add_stack_arguments(subparsers.add_parser('stack', help='Experimental: stack repeated exposures, search the stacks, write review pages'))
    add_sheets_arguments(subparsers.add_parser('sheets', help='One PDF per target: spectra, sky image, colours, DESI'))
    add_inventory_arguments(subparsers.add_parser('inventory', help='List nights and set-ups of raw data'))

    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == 'apply':
        setup_logging()
        return cmd_apply(add_apply_arguments(argparse.ArgumentParser(
            prog='kosmos-reduce apply', description='Apply the decisions saved from the review pages')).parse_args(argv[1:]))
    if argv and argv[0] == 'stack':
        setup_logging()
        return cmd_stack(add_stack_arguments(argparse.ArgumentParser(
            prog='kosmos-reduce stack', description='Stack repeated exposures, search the stacks, write review pages')).parse_args(argv[1:]))
    if argv and argv[0] == 'sheets':
        sheet_args = add_sheets_arguments(argparse.ArgumentParser(
            prog='kosmos-reduce sheets', description='One PDF per target: spectra, sky image, colours, DESI')).parse_args(argv[1:])
        setup_logging(verbose=sheet_args.verbose, log_file=sheet_args.log_file)
        return cmd_sheets(sheet_args)
    if argv and argv[0] == 'inventory':
        setup_logging()
        return cmd_inventory(add_inventory_arguments(argparse.ArgumentParser(
            prog='kosmos-reduce inventory', description='List nights and set-ups of raw data')).parse_args(argv[1:]))
    if argv and argv[0] == 'calibrate':
        cal_args = add_calibrate_arguments(argparse.ArgumentParser(
            prog='kosmos-reduce calibrate',
            description='Generate master calibrations only')).parse_args(argv[1:])
        setup_logging(verbose=cal_args.verbose, log_file=cal_args.log_file)
        return cmd_calibrate(cal_args)
    if argv and argv[0] == 'identify':
        id_args = add_identify_arguments(argparse.ArgumentParser(
            prog='kosmos-reduce identify',
            description='Match the slit to a sky image and identify each trace')).parse_args(argv[1:])
        setup_logging(verbose=id_args.verbose, log_file=id_args.log_file)
        return cmd_identify(id_args)
    if argv and argv[0] == 'review':
        rev_args = add_review_arguments(argparse.ArgumentParser(
            prog='kosmos-reduce review',
            description='Record decisions about candidates and write the review page')).parse_args(argv[1:])
        setup_logging(verbose=rev_args.verbose, log_file=rev_args.log_file)
        return cmd_review(rev_args)
    if argv and argv[0] == 'injection-test':
        inj_parser = add_injection_test_arguments(argparse.ArgumentParser(
            prog='kosmos-reduce injection-test',
            description='Injection-recovery grid for faint trace detection (002 User Story 1)'))
        inj_args = inj_parser.parse_args(argv[1:])
        setup_logging(verbose=inj_args.verbose, log_file=inj_args.log_file)
        return cmd_injection_test(inj_args)

    # Parse arguments
    args = parser.parse_args(argv)
    
    # Setup logging
    setup_logging(verbose=args.verbose, log_file=args.log_file)
    
    # Execute command
    if args.command == 'calibrate':
        return cmd_calibrate(args)
    else:
        return cmd_reduce(args)


if __name__ == '__main__':
    sys.exit(main())
