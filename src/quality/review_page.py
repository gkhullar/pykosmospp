"""One self-contained HTML page per frame for deciding which candidates are real (003 US2)."""

import base64
import html
import io
import json
import logging
import warnings
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from astropy.io import fits
from astropy.table import Table
from numpy.polynomial import legendre
from scipy.ndimage import gaussian_filter1d

from ..extraction.review import DECISIONS, apply_decisions, decisions_path, read_decisions
from .field_image import load_field_image

logger = logging.getLogger(__name__)

HALF = 40          # columns shown on each side of a track
BIN = 32           # rows averaged
FLAG_TEXT = {
    "beside_negative": "Beside a negative peak, which cannot be a source: often a defective column.",
    "nearly_straight": "Nearly parallel to the detector columns, like the column pattern.",
    "straight_trace": "Parallel to the detector columns, like the column pattern.",
    "near_bright_or_edge": "Close to a bright object or the end of the slit: may be left-over light.",
}
FOUND_TEXT = dict(loop="main search only", joint="joint search only", both="both searches")

CSS = """body{font:16px/1.45 system-ui,sans-serif;margin:0;color:#191919;background:#f5f5f5}
header,main{max-width:1180px;margin:auto;padding:16px}header p{max-width:75ch}img{max-width:100%}
.card{background:#fff;border:1px solid #ddd;border-left:6px solid #bbb;border-radius:6px;padding:12px 16px;margin:14px 0}
.card.real{border-left-color:#0a7d1a}.card.not_real{border-left-color:#c62f30}.card.unsure{border-left-color:#c98500}
.card h2{font-size:18px;margin:0 0 4px}.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.strip{flex:1 1 560px;min-width:0}.thumb{flex:0 0 230px;width:230px}.facts{margin:2px 0;color:#444}
.flag{color:#8a4b00;margin:2px 0}label{margin-right:16px;white-space:nowrap}
input[type=text]{width:min(420px,90%);font:inherit;padding:3px 6px}
#bar{position:sticky;bottom:0;background:#fff;border-top:1px solid #ccc;padding:10px 16px;text-align:center}
button{font:inherit;padding:6px 16px}"""

SCRIPT = """const FILE=__FILE__,cards=[...document.querySelectorAll('.card')];
function choice(c){const r=c.querySelector('input[type=radio]:checked');return r?r.value:''}
function show(){let n=0;cards.forEach(c=>{const d=choice(c);c.className='card '+d;if(d)n++});
document.getElementById('count').textContent=n+' of '+cards.length+' decided'}
document.addEventListener('change',show);show();
document.getElementById('save').onclick=()=>{let t='column,decision,note\\n';
cards.forEach(c=>{const d=choice(c);if(!d)return;const q=c.querySelector('input[type=text]').value.replace(/"/g,'""');
t+=c.dataset.column+','+d+',"'+q+'"\\n'});const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download=FILE;a.click()};"""


def _png(fig) -> str:
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=80, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def straighten(skysub, mask, track, half: int = HALF, bin_rows: int = BIN) -> np.ndarray:
    """(offset, row bin) image around a track: a source on the track is a horizontal line at offset 0."""
    n, offsets = track.size // bin_rows, np.arange(-half, half + 1)
    lo = max(int(track.min()) - half - 2, 0)
    hi = min(int(track.max()) + half + 3, skysub.shape[1])
    data = np.where(mask[:n * bin_rows, lo:hi] > 0, np.nan, skysub[:n * bin_rows, lo:hi])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # rows of a bin that are all masked
        rows = np.nan_to_num(np.nanmean(data.reshape(n, bin_rows, -1), axis=1))
    mid = track[np.arange(n) * bin_rows + bin_rows // 2]
    return np.array([np.interp(m + offsets, np.arange(lo, hi), r, left=0, right=0) for m, r in zip(mid, rows)]).T


def _strip(skysub, mask, track) -> str:
    import matplotlib.pyplot as plt
    im = straighten(skysub, mask, track)
    im = gaussian_filter1d(im - np.median(im, axis=0), 1.5, axis=0)
    s = 1.4826 * np.median(np.abs(im)) + 1e-9
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 3.6), sharey=True, gridspec_kw=dict(width_ratios=[5, 1], wspace=0.03))
    a.imshow(im[:, ::-1], origin="lower", aspect="auto", cmap="gray_r", vmin=-2.5 * s, vmax=6 * s,
             extent=[track.size, 0, -HALF - 0.5, HALF + 0.5], interpolation="nearest")
    for y in (-10, 10):
        a.axhline(y, color="C1", lw=1.5, ls="--")
    a.set_xlabel(r"Detector row (red to the right)")
    a.set_ylabel(r"Offset (px)")
    b.plot(np.mean(im, axis=1), np.arange(-HALF, HALF + 1), "k-")
    b.axvline(0, color="0.6", lw=1)
    b.axhline(0, color="C1", lw=1.5, ls="--")
    b.set_xticks([])
    b.set_xlabel(r"Mean")
    b.set_ylim(-HALF, HALF)
    return _png(fig)


def _sky_panels(solution, field, columns):
    """Whole slit with numbered candidates, and one thumbnail per candidate."""
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from .slit_identify import display_image
    rgb = display_image(field.cube, field.bands)
    h, t = field.cube.shape[-1] / 2 * field.pixscale, np.radians(solution.pa)
    e, n = solution.offsets(np.asarray(columns, float))
    halo = [patheffects.withStroke(linewidth=3, foreground="k")]

    def draw(ax):
        ax.imshow(rgb, extent=[h, -h, -h, h], origin="lower", cmap="gray")
        s = np.array([-2 * h, 2 * h])
        for q in (solution.offset - 1, solution.offset + 1):
            ax.plot(s * np.sin(t) + q * np.cos(t), s * np.cos(t) - q * np.sin(t), "w-", lw=1, alpha=0.7)

    fig, ax = plt.subplots(figsize=(12, 12))
    draw(ax)
    ax.plot(e, n, "o", mfc="none", mec="C1", ms=14, mew=2)
    side = np.empty(len(e))
    side[np.argsort(columns)] = np.where(np.arange(len(e)) % 2, 1, -1)       # neighbours on opposite sides
    for i in range(len(e)):
        ax.annotate(f"{i + 1}", (e[i], n[i]), xytext=(28 * side[i], 0), textcoords="offset points", color="w",
                    ha="center", va="center", path_effects=halo)
    half = min(max(np.ptp(e), np.ptp(n)) / 2 + 20, h)
    ax.set_xlim((e.max() + e.min()) / 2 + half, (e.max() + e.min()) / 2 - half)
    ax.set_ylim((n.max() + n.min()) / 2 - half, (n.max() + n.min()) / 2 + half)
    ax.set_xlabel(r"East offset (arcsec)")
    ax.set_ylabel(r"North offset (arcsec)")
    whole, thumbs = _png(fig), []
    for a, b in zip(e, n):
        fig, ax = plt.subplots(figsize=(3.6, 3.6))
        draw(ax)
        ax.plot(a, b, "o", mfc="none", mec="C1", ms=40, mew=2)
        ax.set_xlim(a + 10, a - 10)
        ax.set_ylim(b - 10, b + 10)
        ax.set_xticks([])
        ax.set_yticks([])
        thumbs.append(_png(fig))
    return whole, thumbs


def _number(v) -> str:
    return f"{v:.1f}" if np.isfinite(v) else "&ndash;"


def _card(i, row, strip, thumb, objects, bands, mask_z) -> str:
    column = float(row["column"])
    found = FOUND_TEXT[str(row["found_by"])]
    if str(row["found_by"]) == "loop" and row["z_loop"] >= mask_z:
        found = "main search (too bright for the joint search, which looks for faint sources beside it)"
    facts = [f"Found by {found}", f"z main {_number(row['z_loop'])}",
             f"z joint {_number(row['z_joint'])}", "extracted" if row["extracted"] else "not extracted"]
    if row["n_negative"] >= 0:
        facts.append(f"{row['n_negative']} negative peaks in this frame are at least as strong")
    if objects is not None:
        if np.isfinite(objects["ra"][i]):
            facts.append(f"RA {objects['ra'][i]:.5f}, Dec {objects['dec'][i]:+.5f}")
        facts += [f"{html.escape(b)} = {objects[b][i]:.1f}" for b in bands if np.isfinite(objects[b][i])]
    flags = "".join(f'<p class="flag">{FLAG_TEXT[f]}</p>'
                    for f in dict.fromkeys(str(row["flags"]).split(",")) if f in FLAG_TEXT)
    radios = "".join(f'<label><input type="radio" name="d{i}" value="{v}"{" checked" if row["decision"] == v else ""}> '
                     f'{v.replace("_", " ")}</label>' for v in DECISIONS)
    sky = f'<img class="thumb" src="{thumb}" alt="Sky image at candidate {i + 1}">' if thumb else ""
    return (f'<section class="card" data-column="{column:.1f}"><h2>{i + 1}. Column {column:.0f}</h2>'
            f'<p class="facts">{" &middot; ".join(facts)}</p>{flags}<div class="row">'
            f'<img class="strip" src="{strip}" alt="2D frame along candidate {i + 1}">{sky}</div><p>{radios}</p>'
            f'<input type="text" aria-label="Note" placeholder="Note" value="{html.escape(str(row["note"]), quote=True)}">'
            "</section>")


def review_frame(reduced_dir, frame: str, config: Optional[Dict] = None) -> Path:
    """Write ``review/<frame>_review.html`` from the products of a reduction and return its path."""
    from .slit_identify import identify_objects, match_frame
    from .spectrum_plots import use_project_style
    reduced_dir, config = Path(reduced_dir), config or {}
    table_path = reduced_dir / "review" / f"{frame}_candidates.ecsv"
    if not table_path.exists():
        raise FileNotFoundError(f"No candidate table {table_path}; reduce the frame first")
    table = Table.read(table_path)
    with fits.open(reduced_dir / "reduced_2d" / f"{frame}_skysub.fits") as h:
        head, skysub, mask = h[0].header, h["SKYSUB"].data.astype(float), h["MASK"].data
    u = np.linspace(-1, 1, skysub.shape[0])
    rows = [{k: "" if v is np.ma.masked else v for k, v in zip(table.colnames, r)} for r in table]     # empty text reads as masked
    apply_decisions(rows, read_decisions(decisions_path(reduced_dir, frame)))

    objects, bands, whole, thumbs = None, [], "", []
    note = "No image was chosen (<code>identify.image_source</code>), so only the 2D frame is shown."
    use_project_style()
    try:
        field = load_field_image(config.get("identify") or {}, head, reduced_dir / "images")
        if field is not None and rows:
            solution, bands = match_frame(reduced_dir, frame, field), field.bands
            columns = [float(r["column"]) for r in rows]
            objects = identify_objects(solution, columns, field.cube, field.pixscale, bands, zeropoints=field.zeropoints)
            whole, thumbs = _sky_panels(solution, field, columns)
            note = (f"Slit matched to the image ({html.escape(field.source)}): position angle {solution.pa:.1f}&deg;, "
                    f"correlation {solution.correlation:.2f}, next best {solution.runner_up:.2f}.")
            if not solution.secure:
                note += " <b>The match is ambiguous: do not trust the sky images below.</b>"
            if not field.has_sky:
                note += " The image has no WCS, so there are no sky positions."
    except (OSError, ValueError) as exc:
        logger.warning(f"{frame}: no sky image on the review page ({exc})")
        note = f"The sky image could not be used: {html.escape(str(exc))}"

    cards = [_card(i, r, _strip(skysub, mask, legendre.legval(u, np.asarray(r["track"], float))),
                   thumbs[i] if thumbs else "", objects, bands, (config.get("joint") or {}).get("mask_z", 25.0)) for i, r in enumerate(rows)]
    name, csv_name = html.escape(frame), decisions_path(reduced_dir, frame).name
    whole = f'<img src="{whole}" alt="Slit on the sky image with numbered candidates">' if whole else ""
    script = SCRIPT.replace("__FILE__", json.dumps(csv_name))
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Review {name}</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>{CSS}</style></head><body><header>
<h1>{name}: which candidates are real?</h1>
<p>The list is meant to be complete, not pure: expect false ones. Each strip follows the candidate's own track, so a real
source is a <b>horizontal</b> line between the dashes along most of the frame. Detector columns cross at an angle.</p>
<p>{note}</p>
<p>When done, press <b>Save decisions</b>, move the file to <code>review/{html.escape(csv_name)}</code> in the output
directory, and reduce the frame again: candidates marked real are extracted, those marked not real are dropped.</p>
{whole}</header><main>{"".join(cards) or "<p>No candidates.</p>"}</main>
<div id="bar"><span id="count"></span> <button id="save">Save decisions</button></div>
<script>{script}</script></body></html>"""
    out = reduced_dir / "review" / f"{frame}_review.html"
    out.write_text(page, encoding="utf-8")
    return out
