"""Compare this pipeline with the original pyKOSMOS on the same frames (003 US4).

    python scripts/compare_pykosmos.py run  DATA_DIR REDUCED_DIR OUT_DIR [--workers 10]
    python scripts/compare_pykosmos.py plot OUT_DIR FIGURE_DIR

``run`` needs raw data, a finished reduction of it, and ``pip install pykosmos``. It writes one JSON file per
experiment, with fixed seeds. pyKOSMOS receives flat-fielded frames with cosmic rays already replaced, cropped to the slit.

Experiments
  control     what does ``pykosmos.trace`` follow when no position is given?
  objects     traces of the objects in the frame, position given
  tracing     synthetic sources, true position given: is the trace right?
  detection   synthetic sources, position unknown: are they listed? (pyKOSMOS has no detection step)
  extraction  synthetic sources, true trace given: scatter and errors of the spectrum
  windows     where does pykosmos.BoxcarExtract put its sky windows?
"""

import argparse
import copy
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration.detector import build_flat_response, calibrate_frame, subtract_bias  # noqa: E402
from src.extraction.extract import extract_optimal  # noqa: E402
from src.extraction.findobj_loop import find_objects_single  # noqa: E402
from src.extraction.findobj_types import FindObjConfig  # noqa: E402
from src.extraction.object_spectra import local_background  # noqa: E402
from src.extraction.review import build_candidates, run_joint_search  # noqa: E402
from src.extraction.skymodel import fit_global_sky  # noqa: E402
from src.io.config import load_config  # noqa: E402
from src.models import Trace  # noqa: E402
from src.wavelength.tilt import fit_tilt_model  # noqa: E402

CONFIG = load_config(Path(__file__).resolve().parent.parent / "config" / "kosmos_defaults.yaml")
WINDOW = 20
PYKOSMOS_EXTRACTIONS = dict(default=dict(apwidth=8, skysep=7, skywidth=3), wide_sky=dict(apwidth=8, skysep=16, skywidth=14),
                            wide_all=dict(apwidth=12, skysep=16, skywidth=14))


class Frame:
    """One calibrated science frame with the traces of its extracted objects."""

    def __init__(self, data_dir, reduced_dir, name):
        data_dir, reduced_dir, det = Path(data_dir), Path(reduced_dir), CONFIG["detector"]
        bias = fits.getdata(reduced_dir / "calibrations" / "master_bias.fits").astype(float)
        flats = [subtract_bias(fits.getdata(f), bias, fits.getheader(f)) for f in sorted((data_dir / "flats").glob("*.fits"))]
        self.flat = build_flat_response(flats, saturation=det["flat_saturate"])
        raw = data_dir / "science" / f"{name}.fits"
        self.cal = calibrate_frame(fits.getdata(raw), bias, self.flat, fits.getheader(raw), gain=det["gain"],
                                   readnoise=det["readnoise"], saturation=det["saturate"])
        self.geometry, self.name = self.flat.geometry, name
        self.mask = fits.getdata(reduced_dir / "reduced_2d" / f"{name}_skysub.fits", "MASK") > 0
        self.objects = []
        for f in sorted((reduced_dir / "spectra_1d").glob(f"{name}_x*.fits")):
            t = Table.read(f)
            t.sort("row")
            self.objects.append((float(t.meta["TRCZ"]), np.array(t["column"], float)))
        self.objects.sort(key=lambda o: -o[0])
        self.n_rows, self.n_cols = self.cal.data.shape
        self.u = np.linspace(-1, 1, self.n_rows)
        self.cols = slice(self.geometry.col_min, self.geometry.col_max + 1)
        self.near_objects = np.zeros(self.cal.data.shape, bool)
        for _, track in self.objects:
            self.near_objects |= np.abs(np.arange(self.n_cols)[None] - track[:, None]) <= 22

    def shape(self, i):
        t = self.objects[i][1]
        return t - t[self.n_rows // 2]

    def sky(self, data, extra=None, illum=True):
        mask = self.mask | self.near_objects if extra is None else self.mask | self.near_objects | extra
        return fit_global_sky(data, self.cal.variance, mask, self.geometry, t_image=self.tilt.tilt_image(data.shape), illum_columns=illum)

    @property
    def tilt(self):
        if not hasattr(self, "_tilt"):
            self._tilt = fit_tilt_model(self.cal.data, self.geometry, source="sky")
        return self._tilt

    def cleaned(self, data):
        """Bad pixels replaced by the median of their neighbours in the row."""
        out = data.copy()
        out[self.mask] = median_filter(data, (1, 9))[self.mask]
        return out

    def source(self, track, fwhm, spectrum, snr):
        """Model image with the given S/N_opt = sqrt(sum s^2 / V)."""
        s = fwhm / 2.3548
        p = np.exp(-0.5 * ((np.arange(self.n_cols)[None] - track[:, None]) / s) ** 2) / (s * np.sqrt(2 * np.pi))
        p *= spectrum[:, None]
        return p * snr / np.sqrt((p ** 2 / self.cal.variance)[~self.mask].sum())

    def places(self, rng, n, gap):
        """Random columns away from the slit ends, the objects and each other."""
        out = []
        while len(out) < n:
            x = rng.uniform(self.geometry.col_min + 30, self.geometry.col_max - 30)
            if (all(abs(x - t[self.n_rows // 2]) > 45 for _, t in self.objects) and all(abs(x - o) > gap for o in out)):
                out.append(float(x))
        return out

    def pykosmos_trace(self, image, **kw):
        import pykosmos
        lo = self.geometry.col_min
        if "guess" in kw:
            kw["guess"] = kw["guess"] - lo
        return np.asarray(pykosmos.trace(image[:, self.cols], Saxis=1, **kw), float) + lo

    def search(self, cal):
        """Both searches of this pipeline, exactly as ``PipelineRunner`` runs them; no position is given."""
        fo = find_objects_single(cal.data, cal.variance, self.mask, geometry=self.geometry,
                                 tilt=fit_tilt_model(cal.data, self.geometry, source="sky"),
                                 config=FindObjConfig.from_dict(CONFIG), readnoise=CONFIG["detector"]["readnoise"])
        joint = run_joint_search(cal, self.mask, self.geometry, fo, CONFIG)
        return build_candidates(fo, joint, self.n_rows), joint


def rms(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def control(fr, seed):
    from astropy.modeling import fitting, models
    data, rng = fr.cleaned(fr.cal.data), np.random.default_rng(seed)
    sky = fr.sky(fr.cal.data).model
    noise = rng.normal(size=data.shape) * np.sqrt(np.maximum(sky, 0) + 40)
    erased = np.where(fr.near_objects, sky + noise, data)
    best = fr.objects[0][1]
    own = np.abs(np.arange(fr.n_cols)[None] - best[:, None]) <= 12
    t = dict(observed=fr.pykosmos_trace(data), erased=fr.pykosmos_trace(erased), sky_only=fr.pykosmos_trace(sky))
    out = dict(brightest=best[::16].tolist(), traces={k: v[::16].tolist() for k, v in t.items()},
               corr_erased=float(np.corrcoef(t["observed"], t["erased"])[0, 1]),
               corr_sky=float(np.corrcoef(t["observed"], t["sky_only"])[0, 1]), brighter={})
    for f in (1, 3, 10, 30, 100):
        out["brighter"][f] = rms(fr.pykosmos_trace(data + (f - 1) * np.where(own, data - sky, 0)), best)
    many = {k: fr.pykosmos_trace(im, nbins=55) for k, im in (("observed", data), ("erased", erased))}
    out["bins55"] = dict(error=rms(many["observed"], best), corr_erased=float(np.corrcoef(many["observed"], many["erased"])[0, 1]))
    out["with_position"] = rms(fr.pykosmos_trace(data, guess=best[fr.n_rows // 2], window=WINDOW), best)
    # the fit specreduce makes in each of the 20 row blocks (specreduce.tracing.FitTrace, peak_method='gaussian')
    image, x, fitter = data[:, fr.cols], np.arange(fr.geometry.length), fitting.LevMarLSQFitter()
    edges, widths = np.linspace(0, fr.n_rows, 21, dtype=int), []
    for i in range(20):
        z = image[edges[i]:edges[i + 1]].sum(axis=0)
        g = fitter(models.Gaussian1D(z.max(), z.argmax(), (z > z.max() / 2).sum() / 2.3548) + models.Const1D(np.median(z)), x, z)
        widths.append(float(abs(g.stddev_0.value) * 2.3548))
        if i == 9:
            n = edges[i + 1] - edges[i]
            out["block"] = dict(columns=(x + fr.geometry.col_min).tolist(), light=(z / n).tolist(), fit=(g(x) / n).tolist(),
                                centre=float(g.mean_0.value + fr.geometry.col_min), object=float(best[(edges[i] + edges[i + 1]) // 2]))
    out["block_fwhm"] = widths
    return out


def objects(fr, seed):
    from src.quality.review_page import straighten
    data = fr.cleaned(fr.cal.data)
    residual, out = data - fr.sky(fr.cal.data).model, []
    for z, track in fr.objects:
        mid = fr.n_rows // 2
        row = dict(column=float(track[mid]), z=z, strip=np.round(straighten(residual, np.zeros_like(fr.mask), track, half=30), 2).tolist())
        for key, image in (("sky_in", data), ("sky_removed", residual)):
            row[key] = (fr.pykosmos_trace(image, guess=track[mid], window=WINDOW) - track)[16::32].tolist()
        out.append(row)
    return out


def tracing(fr, seed):
    """pyKOSMOS is told the true position; this pipeline has to find the source itself."""
    rng, data, out, cal = np.random.default_rng(100 + seed), fr.cleaned(fr.cal.data), [], copy.copy(fr.cal)
    sky, places = fr.sky(fr.cal.data, illum=False).model, fr.places(rng, 6, 75)
    tracks = [x + fr.shape(i % len(fr.objects)) for i, x in enumerate(places)]       # shapes of real objects
    for snr in (30, 60, 125, 250, 500, 1000):
        models_ = [fr.source(t, 6.0, np.ones(fr.n_rows), snr) for t in tracks]
        image, cal.data = data + sum(models_), fr.cal.data + sum(models_)
        rows, _ = fr.search(cal)
        for x, t, m in zip(places, tracks, models_):
            row = dict(snr=snr, column=x, peak_over_sky=float(np.median(m.max(axis=1)) / np.median(sky[:, int(x)])),
                       ours=min([rms(r["track"], t) for r in rows if abs(r["column"] - x) <= 12], default=None))
            for key, im in (("sky_in", image), ("sky_removed", image - sky)):
                for bins in (20, 8):
                    row[f"{key}_{bins}"] = rms(fr.pykosmos_trace(im, guess=x, window=WINDOW, nbins=bins), t)
            out.append(row)
    return out


def detection(fr, seed):
    snr = (0, 15, 20, 30, 60)[seed % 5]
    rng, u = np.random.default_rng(1000 + seed), fr.u
    cal, sources = copy.copy(fr.cal), []
    for i, x in enumerate(fr.places(rng, 6, 75) if snr else []):
        a, k = (1.0, 1.0, 1.0, 0.5, 0.5, 0.0)[i], int(rng.integers(len(fr.objects)))
        kind = ("flat", "red", "blue", "break")[rng.integers(4)]
        spectrum = dict(flat=np.ones_like(u), red=1 - 0.85 * u, blue=1 + 0.85 * u,
                        **{"break": np.where(u < rng.uniform(-0.4, 0.4), 1.0, 0.25)})[kind]
        track, fwhm = x + a * fr.shape(k) + rng.normal() * u ** 2, float(rng.choice([4, 6, 9]))
        cal.data = cal.data + fr.source(track, fwhm, spectrum, snr)
        sources.append(dict(column=float(track[fr.n_rows // 2]), share_of_curve=a, spectrum=kind, fwhm=fwhm))
    rows, joint = fr.search(cal)
    for s in sources:
        near = [r for r in rows if abs(r["column"] - s["column"]) <= 6]
        s.update(loop=any(r["found_by"] != "joint" for r in near), joint=any(r["found_by"] != "loop" for r in near),
                 confirmed=any(r["status"] == "CONFIRMED" for r in near), listed=bool(near),
                 z_joint=joint.z_at(s["column"]))
    other = [r for r in rows if all(abs(r["column"] - s["column"]) > 12 for s in sources)
             and all(abs(r["column"] - t[fr.n_rows // 2]) > 12 for _, t in fr.objects)]
    return dict(snr=snr, sources=sources, other=len(other), other_loop=sum(r["found_by"] != "joint" for r in other),
                negative_peaks=len(joint.negative_peaks))


def extraction(fr, seed):
    import pykosmos
    rng, out, data = np.random.default_rng(500 + seed), [], fr.cal.data
    places, u = fr.places(rng, 3, 150), fr.u
    lines = np.median(fr.sky(data).model[:, fr.cols], axis=1)
    lines = lines > 2 * median_filter(lines, 201)
    for snr in (60, 125, 250, 500):
        tracks = [x + fr.shape(0) for x in places]
        sources = [fr.source(t, 6.0, np.ones(fr.n_rows), snr) for t in tracks]
        image = data + sum(sources)
        near = np.zeros(image.shape, bool)
        for t in tracks:
            near |= np.abs(np.arange(fr.n_cols)[None] - t[:, None]) <= 14
        sky, cleaned = fr.sky(image, near).model, fr.cleaned(image)
        for t, s in zip(tracks, sources):
            truth, row = s.sum(axis=1), dict(snr=snr, column=float(t[fr.n_rows // 2]))
            results = {}
            trace = Trace(0, t, np.arange(fr.n_rows), snr)
            residual = image - sky
            residual = residual - local_background(residual, fr.mask, trace, [])[:, None]
            var = fr.cal.model_variance(sky, median_filter(np.where(fr.mask, 0.0, residual), 5))
            trace.fit_profile(residual, var, aperture_width=24, mask=fr.mask)
            spec = extract_optimal(residual, var, trace, aperture_width=24, mask=fr.mask)
            results["ours"] = (spec.flux.value, spec.uncertainty.array)
            for key, kw in PYKOSMOS_EXTRACTIONS.items():
                p = pykosmos.BoxcarExtract(cleaned[:, fr.cols], t - fr.geometry.col_min, Saxis=1, **kw)
                results[key] = (np.asarray(p.flux.value, float), np.asarray(p.uncertainty.array, float))
            for key, (flux, err) in results.items():
                ok = np.isfinite(flux) & np.isfinite(err) & (err > 0) & (np.abs(u) < 0.98)
                scale = np.median(flux[ok] / truth[ok])                       # light outside a box is not a fault
                d = flux - scale * truth
                scatter = lambda k: float(1.4826 * np.median(np.abs(d[k] - np.median(d[k]))))
                row[key] = dict(scale=float(scale), snr_pix=float(scale * np.median(truth[ok]) / scatter(ok & ~lines)),
                                snr_pix_lines=float(scale * np.median(truth[ok]) / scatter(ok & lines)),
                                error_ratio=float(scatter(ok & ~lines) / np.median(err[ok & ~lines])))
            out.append(row)
    return out


def windows(fr, seed):
    """Share of the flux pyKOSMOS returns for a noiseless source on flat sky, for several sky windows."""
    import pykosmos
    x, out = np.arange(200.0), []
    for fwhm in (4.0, 6.0, 9.0):
        s = fwhm / 2.3548
        image = np.tile(500 + 1000 * np.exp(-0.5 * ((x - 100) / s) ** 2) / (s * np.sqrt(2 * np.pi)), (50, 1))
        for ap, sep, width in ((8, 7, 3), (8, 16, 14), (10, 3, 2)):
            p = pykosmos.BoxcarExtract(image, np.full(50, 100.0), apwidth=ap, skysep=sep, skywidth=width, Saxis=1)
            out.append(dict(fwhm=fwhm, apwidth=ap, skysep=sep, skywidth=width, flux=float(np.median(p.flux.value) / 1000)))
    return out


EXPERIMENTS = dict(windows=(windows, 1), control=(control, 1), objects=(objects, 1), tracing=(tracing, 4), detection=(detection, 20), extraction=(extraction, 4))


def job(args):
    kind, name, seed, data_dir, reduced_dir = args
    warnings.simplefilter("ignore")
    return kind, name, seed, EXPERIMENTS[kind][0](Frame(data_dir, reduced_dir, name), seed)


def run(a):
    names = sorted(f.stem.replace("_skysub", "") for f in (Path(a.reduced) / "reduced_2d").glob("*_skysub.fits"))
    kinds = a.only or list(EXPERIMENTS)
    jobs = [(k, n, s, a.data, a.reduced) for k in kinds for n in names for s in range(EXPERIMENTS[k][1])]
    results = {k: [] for k in kinds}
    with ProcessPoolExecutor(a.workers) as pool:
        for kind, name, seed, r in pool.map(job, jobs):
            results[kind].append(dict(frame=name, seed=seed, result=r))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for k, r in results.items():
        (Path(a.out) / f"{k}.json").write_text(json.dumps(r))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("data"), r.add_argument("reduced"), r.add_argument("out")
    r.add_argument("--workers", type=int, default=10)
    r.add_argument("--only", nargs="+", choices=list(EXPERIMENTS))
    r.set_defaults(func=run)
    q = sub.add_parser("plot")
    q.add_argument("out"), q.add_argument("figures")
    q.set_defaults(func=lambda a: __import__("compare_pykosmos_plots").plot(a.out, a.figures))
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
