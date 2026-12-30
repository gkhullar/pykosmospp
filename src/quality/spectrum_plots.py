"""QA figures for a reduced frame: 2D cut-out with traces, arc solution, 1D spectra."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d

SKY_MARKS = (5577.3, 6300.3, 6863.0, 7600.0)


def use_project_style():
    """Project figure style (astroML text, thick ticks, LaTeX labels)."""
    for ax in ("xtick", "ytick"):
        plt.rcParams.update({f"{ax}.major.pad": 7.0, f"{ax}.major.size": 7.5, f"{ax}.major.width": 1.5,
                             f"{ax}.minor.pad": 7.0, f"{ax}.minor.size": 3.5, f"{ax}.minor.width": 1.0,
                             f"{ax}.color": "k"})
    plt.rcParams.update({"font.size": 30, "axes.linewidth": 2, "patch.linewidth": 2, "figure.figsize": (10, 5)})
    from astroML.plotting import setup_text_plots
    setup_text_plots(fontsize=20, usetex=True)


def smooth_ivar(flux, error, n):
    """Inverse-variance running mean over n pixels and its error, ignoring NaN."""
    ok = np.isfinite(flux) & np.isfinite(error) & (error > 0)
    w = np.zeros(flux.size)
    w[ok] = 1.0 / error[ok] ** 2
    sw = uniform_filter1d(w, n, mode="constant") * n
    sf = uniform_filter1d(np.where(ok, flux, 0.0) * w, n, mode="constant") * n
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sw > 0, sf / sw, np.nan), np.where(sw > 0, 1.0 / np.sqrt(sw), np.nan)


def plot_spectra(objects, path: Path, title: str, smooth: int = 15):
    """One panel per object: smoothed flux with its error band, noise-weighted."""
    fig, axes = plt.subplots(len(objects), 1, figsize=(16, 4.6 * len(objects)), sharex=True, squeeze=False)
    for ax, o in zip(axes[:, 0], objects):
        t = o.table
        w = np.asarray(t["wavelength"])
        f, e = smooth_ivar(np.asarray(t["flux"]), np.asarray(t["error"]), smooth)
        ax.fill_between(w, f - e, f + e, color="0.75", lw=0)
        ax.plot(w, f, "k-", lw=1.2)
        ax.axhline(0, color="C3", lw=1, ls="--")
        ax.axvspan(w.min(), t.meta["WAVEMIN"], color="C0", alpha=0.10, lw=0)
        for m in SKY_MARKS:
            ax.axvline(m, color="C0", lw=1, ls=":")
        good = f[np.isfinite(f)]
        lo, hi = np.percentile(good, [1, 99.3])
        ax.set_ylim(min(0, lo) - 0.12 * (hi - lo), hi + 0.25 * (hi - lo))
        ax.set_xlim(w.min(), w.max())
        ax.set_ylabel(r"Flux (e$^-$ pix$^{-1}$)")
        ax.text(0.015, 0.9, rf"column {t.meta['TRCX']:.0f}, median S/N {t.meta['MEDSNR']:.1f} per pixel",
                transform=ax.transAxes, va="top")
    axes[-1, 0].set_xlabel(r"Observed wavelength, air (\AA)")
    axes[0, 0].set_title(title.replace("_", r"\_"))
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_2d(residual, mask, objects, path: Path, title: str, pad: int = 60, bin_rows: int = 8):
    """Sky-subtracted cut-out around the objects, wavelength increasing to the right."""
    xs = np.concatenate([o.trace.spatial_positions for o in objects])
    lo, hi = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad, residual.shape[1])
    cut = np.where(mask, np.nan, residual)[:, lo:hi]
    n = cut.shape[0] // bin_rows
    with np.errstate(invalid="ignore"):
        good = np.isfinite(cut[:n * bin_rows]).reshape(n, bin_rows, -1).sum(1)
        img = np.nansum(cut[:n * bin_rows].reshape(n, bin_rows, -1), axis=1) / np.maximum(good, 1)
    s = 1.4826 * np.median(np.abs(img - np.median(img)))
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.imshow(img[::-1].T, origin="lower", aspect="auto", cmap="gray_r", vmin=-3 * s, vmax=8 * s,
              extent=[residual.shape[0], 0, lo, hi], interpolation="nearest")
    for i, o in enumerate(objects):
        rows = np.arange(residual.shape[0])
        for sgn in (-1, 1):
            ax.plot(rows, o.trace.spatial_positions + sgn * o.aperture_width / 2, color=f"C{i}", lw=1.2)
    ax.set_xlim(residual.shape[0], 0)
    ax.set_xlabel(r"Detector row (wavelength increases to the right)")
    ax.set_ylabel(r"Column")
    ax.set_title(title.replace("_", r"\_"))
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_arc_solution(obj, path: Path, title: str):
    """Residuals of the arc lines and of the night-sky lines after the sky correction."""
    fit = obj.solution.line_fit
    fig, ax = plt.subplots()
    ax.plot(fit.wavelengths[fit.used], fit.residuals[fit.used], "ko", label="arc, used")
    ax.plot(fit.wavelengths[~fit.used], fit.residuals[~fit.used], "x", color="0.6", ms=9, label="arc, rejected")
    lam, res = obj.solution.sky_lines
    if len(lam):
        ax.plot(lam, res, "C3s", ms=7, label="night sky, after correction")
    ax.axhline(0, color="k", lw=1)
    ax.set_ylim(-0.8, 0.8)
    ax.set_xlabel(r"Wavelength, air (\AA)")
    ax.set_ylabel(r"Residual (\AA)")
    ax.legend(fontsize=14, ncol=3, loc="lower center")
    ax.set_title(title.replace("_", r"\_") + rf", arc RMS {obj.solution.rms_residual:.3f} \AA, sky {obj.solution.sky_rms:.2f} \AA")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
