"""Figures of the documentation page "Comparison with pyKOSMOS", from the JSON files of compare_pykosmos.py."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
LIMIT = 2.0          # px; a trace closer than this to the truth counts as right


def style():
    for a in "xy":
        plt.rcParams.update({f"{a}tick.major.pad": 7, f"{a}tick.major.size": 7.5, f"{a}tick.major.width": 1.5,
                             f"{a}tick.minor.pad": 7, f"{a}tick.minor.size": 3.5, f"{a}tick.minor.width": 1.0,
                             f"{a}tick.color": "k"})
    plt.rcParams.update({"font.size": 30, "axes.linewidth": 2, "patch.linewidth": 2, "figure.figsize": (10, 5)})
    from astroML.plotting import setup_text_plots
    setup_text_plots(fontsize=20, usetex=True)


def wilson(k, n):
    """Fraction with the distance to its 68% limits."""
    p, d = k / n, 1 + 1 / n
    c, h = (p + 0.5 / n) / d, np.sqrt(p * (1 - p) / n + 0.25 / n ** 2) / d
    return p, max(p - c + h, 0), max(c + h - p, 0)


def fractions(ax, x, sets, n, **kw):
    v = np.array([wilson(k, n) for k in sets]).T
    ax.errorbar(x, 100 * v[0], yerr=100 * v[1:], marker="o", ms=9, lw=2.5, capsize=4, **kw)


def control(data, out):
    """What pyKOSMOS follows when it is given no position."""
    fig, axes = plt.subplots(1, len(data), figsize=(8 * len(data), 6.4), sharey=True, squeeze=False)
    for ax, r in zip(axes[0], data):
        c, rows = r["result"], np.arange(len(r["result"]["brightest"])) * 16
        ax.plot(rows, c["brightest"], color="k", lw=2.5, ls="--", label="pyKOSMOS++, frame as observed")
        ax.plot(rows, c["traces"]["observed"], color=ORANGE, lw=3.5, label="pyKOSMOS, frame as observed")
        ax.plot(rows, c["traces"]["erased"], color=BLUE, lw=2.5, label="pyKOSMOS, all objects erased")
        ax.plot(rows, c["traces"]["sky_only"], color=AQUA, lw=2.5, label="pyKOSMOS, sky model alone")
        ax.set_title(r["frame"])
        ax.set_xlabel(r"Detector row (wavelength direction)")
        ax.set_xlim(0, rows[-1])
    lo = min(min(min(t) for t in r["result"]["traces"].values()) for r in data)
    hi = max(max(max(t) for t in r["result"]["traces"].values()) for r in data)
    axes[0][0].set_ylim(min(lo, 900) - 15, max(hi, 930) + 15)
    axes[0][0].set_ylabel(r"Detector column")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=18, bbox_to_anchor=(0.5, -0.17))
    fig.savefig(out / "no_position.png", dpi=80, bbox_inches="tight")
    plt.close(fig)


def block(data, out):
    """The fit behind one point of that trace, and how bright an object has to be to take over."""
    c = data[0]["result"]
    b = c["block"]
    fig, (a, d) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw=dict(wspace=0.25))
    a.plot(b["columns"], b["light"], color=GRAY, lw=1.5, label="Light in one block of rows")
    a.plot(b["columns"], b["fit"], color=ORANGE, lw=3.5, label="Gaussian fitted by pyKOSMOS")
    a.axvline(b["centre"], color=ORANGE, lw=2, ls=":")
    top = np.percentile(b["light"], 99.9)
    a.set_ylim(0, 1.35 * top)
    a.annotate("Brightest object", (b["object"], np.interp(b["object"], b["columns"], b["light"])),
               (b["object"] - 40, 1.22 * top), ha="right", va="center", arrowprops=dict(arrowstyle="-", lw=1.5))
    a.set_xlim(b["columns"][0], b["columns"][-1])
    a.set_xlabel(r"Detector column")
    a.set_ylabel(r"e$^-$ per pixel")
    a.legend(loc="lower center", fontsize=18)
    for r, color, marker in zip(data, (BLUE, AQUA), "os"):
        f = r["result"]["brighter"]
        d.loglog([float(k) for k in f], list(f.values()), color=color, marker=marker, ms=9, lw=2.5, label="pyKOSMOS, " + r["frame"])
        d.plot(1, f["100"], marker=marker, ms=15, mfc="none", mec="k", mew=2.5, ls="none", label="pyKOSMOS++, " + r["frame"])      # see the page
    d.axhline(LIMIT, color=GRAY, ls="--", lw=2)
    d.text(110, LIMIT * 1.15, r"2 px", ha="right", color="#555555", fontsize=18)
    d.set_xlim(0.8, 130)
    d.set_ylim(0.0003, 300)
    d.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    d.set_xlabel(r"Brightest object multiplied by")
    d.set_ylabel(r"Trace error (px rms)")
    d.legend(loc="lower right", fontsize=16)
    fig.savefig(out / "one_block.png", dpi=80, bbox_inches="tight")
    plt.close(fig)


def objects(data, out):
    """Straightened strips of the real objects with the pyKOSMOS traces."""
    rows = data[-1]["result"]
    fig, axes = plt.subplots(len(rows), 1, figsize=(14, 2.5 * len(rows)), sharex=True, sharey=True)
    for ax, o in zip(axes, rows):
        im = np.array(o["strip"])
        im = im - np.median(im, axis=0)
        s, half, n = 1.4826 * np.median(np.abs(im)), im.shape[0] // 2, im.shape[1] * 32
        ax.imshow(im, origin="lower", aspect="auto", cmap="gray_r", vmin=-3 * s, vmax=8 * s, extent=[0, n, -half - 0.5, half + 0.5])
        x = np.arange(len(o["sky_in"])) * 32 + 16
        ax.plot(x, o["sky_in"], color=ORANGE, lw=3, label="pyKOSMOS, frame as observed")
        ax.plot(x, o["sky_removed"], color=BLUE, lw=3, ls="--", label="pyKOSMOS, sky subtracted first")
        ax.text(0.01, 0.92, rf"column {o['column']:.0f}, $z={o['z']:.0f}$", transform=ax.transAxes, va="top",
                fontsize=18, bbox=dict(fc="w", ec="none", alpha=0.8, pad=3))
        ax.set_ylim(-half, half)
        ax.set_xlim(0, n)
    axes[-1].set_xlabel(r"Detector row (wavelength direction)")
    fig.supylabel(r"Offset from the pyKOSMOS++ trace (px)", fontsize=20, x=0.06)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=18, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(out / "real_objects.png", dpi=75, bbox_inches="tight")
    plt.close(fig)


def tracing(data, out):
    t = [q for r in data for q in r["result"]]
    snr = sorted({q["snr"] for q in t})
    n = sum(q["snr"] == snr[0] for q in t)
    count = lambda key: [sum(q["snr"] == s and q[key] is not None and q[key] < LIMIT for q in t) for s in snr]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    fractions(ax, snr, count("ours"), n, color=BLUE, label="pyKOSMOS++, no position given")
    fractions(ax, snr, count("sky_removed_8"), n, color=AQUA, label="pyKOSMOS, position given, our sky subtracted first")
    fractions(ax, snr, count("sky_in_8"), n, color=ORANGE, label="pyKOSMOS, position given")
    ax.set_xscale("log")
    ax.set_xticks(snr, [str(s) for s in snr])
    ax.set_xticks([], minor=True)
    ax.set_xlim(26, 1150)
    ax.set_ylim(-3, 105)
    ax.set_xlabel(r"S/N$_{\rm opt}$ of the injected source")
    ax.set_ylabel(r"Traces right to 2 px (\%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=18)
    fig.savefig(out / "tracing.png", dpi=80, bbox_inches="tight")
    plt.close(fig)
    return {s: dict(peak=float(np.median([q["peak_over_sky"] for q in t if q["snr"] == s])), n=n,
                    **{k: count(k)[i] for k in ("ours", "sky_in_8", "sky_in_20", "sky_removed_8", "sky_removed_20")})
            for i, s in enumerate(snr)}


def detection(data, out):
    s = [dict(q, snr=r["result"]["snr"]) for r in data for q in r["result"]["sources"] if q["share_of_curve"] > 0]
    snr = sorted({q["snr"] for q in s})
    n = sum(q["snr"] == snr[0] for q in s)
    count = lambda key: [sum(q["snr"] == v and q[key] for q in s) for v in snr]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    fractions(ax, snr, count("listed"), n, color=BLUE, label="Listed for review (both searches)")
    fractions(ax, snr, count("loop"), n, color=AQUA, label="Listed by the main search alone")
    fractions(ax, snr, count("confirmed"), n, color=GRAY, label="Confirmed automatically")
    ax.set_xlim(12, 63)
    ax.set_ylim(-3, 105)
    ax.set_xticks(snr)
    ax.set_xlabel(r"S/N$_{\rm opt}$ of the injected source")
    ax.set_ylabel(r"Sources (\%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=18)
    fig.savefig(out / "detection.png", dpi=80, bbox_inches="tight")
    plt.close(fig)
    empty = {r["frame"]: r["result"] for r in data if r["result"]["snr"] == 0}
    return {**{v: {k: count(k)[i] for k in ("confirmed", "loop", "joint", "listed")} | {"n": n} for i, v in enumerate(snr)},
            "empty": {k: {q: v[q] for q in ("other", "other_loop", "negative_peaks")} for k, v in empty.items()}}


def extraction(data, out):
    e = [q for r in data for q in r["result"]]
    snr = sorted({q["snr"] for q in e})
    med = lambda k, m: [float(np.median([q[k][m] for q in e if q["snr"] == s])) for s in snr]
    names = (("ours", BLUE, "pyKOSMOS++"), ("wide_sky", AQUA, "pyKOSMOS, wide sky windows"),
             ("default", ORANGE, "pyKOSMOS, default settings"))
    fig, axes = plt.subplots(1, 3, figsize=(20, 6), gridspec_kw=dict(wspace=0.28))
    x = np.arange(len(snr))
    for ax, m, title in zip(axes, ("snr_pix", "snr_pix_lines", "error_ratio"),
                            ("Between sky lines", "On sky lines", "Size of the errors")):
        for i, (k, color, label) in enumerate(names):
            v = np.array(med(k, m))
            if m != "error_ratio":
                v = v / np.array(med("ours", m))
            ax.bar(x + (i - 1) * 0.27, v, 0.25, color=color, label=label)
        ax.axhline(1, color="k", lw=1.5, ls="--")
        ax.set_title(title)
        ax.set_xticks(x, [str(s) for s in snr])
        ax.set_xticks([], minor=True)
        ax.set_xlim(-0.55, len(snr) - 0.45)
        ax.set_xlabel(r"S/N$_{\rm opt}$ of the injected source")
        ax.set_ylabel(r"Real scatter / quoted error" if m == "error_ratio" else r"S/N per pixel, relative to pyKOSMOS++")
        ax.set_ylim(0, 1.15 * max(p.get_height() for p in ax.patches))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.15))
    fig.savefig(out / "extraction.png", dpi=75, bbox_inches="tight")
    plt.close(fig)
    return {k: {m: dict(zip(map(str, snr), np.round(med(k, m), 2).tolist())) for m in ("scale", "snr_pix", "snr_pix_lines", "error_ratio")}
            for k in ("ours", "default", "wide_sky", "wide_all")}


def plot(results, figures):
    """Draw every figure whose data exist, and write the numbers quoted in the text to ``summary.json``."""
    results, out = Path(results), Path(figures)
    out.mkdir(parents=True, exist_ok=True)
    style()
    load = lambda k: json.loads((results / f"{k}.json").read_text())
    c = load("control")
    control(c, out)
    block(c, out)
    objects(load("objects"), out)
    rms = lambda v: round(float(np.sqrt(np.mean(np.square(v)))), 1)
    summary = dict(
        windows=load("windows")[0]["result"],
        control={r["frame"]: {**{k: r["result"][k] for k in ("corr_erased", "corr_sky", "brighter", "with_position", "bins55")},
                              "narrowest_fit": min(r["result"]["block_fwhm"])} for r in c},
        objects={r["frame"]: {f"{o['column']:.0f}": [rms(o["sky_in"]), rms(o["sky_removed"])] for o in r["result"]}
                 for r in load("objects")},
        tracing=tracing(load("tracing"), out), detection=detection(load("detection"), out),
        extraction=extraction(load("extraction"), out))
    (results / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
