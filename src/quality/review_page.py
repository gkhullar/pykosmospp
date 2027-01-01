"""One self-contained HTML page per frame for deciding which candidates are real (003 US2)."""

import base64
import html
import io
import json
import logging
import shlex
import warnings
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from astropy.io import fits
from astropy.table import Table
from numpy.polynomial import legendre
from scipy.ndimage import gaussian_filter1d

from ..extraction.evidence import add_stars
from ..conventions import binned, frame_binning
from ..extraction.review import DECISIONS, MATCH_TOLERANCE, apply_decisions, decisions_path, match_tolerance, read_decisions, review_state
from .bright_stars import find_bright_stars
from .field_image import load_field_image

logger = logging.getLogger(__name__)

HALF = 40          # detector columns shown on each side of a track
BIN = 32           # detector rows averaged
FLAG_TEXT = {
    "beside_negative": "Beside a negative peak, which cannot be a source: often a defective column.",
    "nearly_straight": "Nearly parallel to the detector columns, like the column pattern.",
    "straight_trace": "Parallel to the detector columns, like the column pattern.",
    "in_image": "The image shows an object here.",
    "blended": "Blended with a brighter neighbour: fitted together with it, and extracted together if marked real.",
    "amplifier_joint": "Beside the joint between the two amplifiers (the middle columns): bumps can appear here without light from the sky.",
    "near_bright_or_edge": "Close to a bright object or the end of the slit: may be left-over light.",
}
NOT_CHECKED = {"defect": "Defective columns: not checked, too much of the flat is saturated.",
               "star": "Bright stars: not checked, there is no image or no secure slit match."}
FOUND_TEXT = dict(loop="main search only", joint="joint search only", both="both searches", image="the image only (no separate peak in the spectrum)", click="your click on the image",
                  frames="a single frame, where it was extracted", stack="a stack")

CSS = """body{font:16px/1.45 system-ui,sans-serif;margin:0;color:#191919;background:#f5f5f5}
header,main{max-width:1180px;margin:auto;padding:16px}header p{max-width:75ch}img{max-width:100%}
.card{background:#fff;border:1px solid #ddd;border-left:6px solid #bbb;border-radius:6px;padding:12px 16px;margin:14px 0}
.card.real{border-left-color:#0a7d1a}.card.not_real{border-left-color:#c62f30}.card.same{border-left-color:#5b6bbf}.card.unsure{border-left-color:#c98500}
.card h2{font-size:18px;margin:0 0 4px}.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.strip{flex:1 1 560px;min-width:0}.strips{flex:1 1 560px;min-width:0;display:grid;grid-template-columns:1fr 1fr;gap:4px 14px}.wide{grid-column:1/-1}figure{margin:0 0 10px}figcaption{margin:2px 0}.thumb{flex:0 0 230px;width:230px}.facts{margin:2px 0;color:#444}
.flag{color:#8a4b00;margin:2px 0}label{margin-right:16px;white-space:nowrap}
input[type=text]{width:min(420px,90%);font:inherit;padding:3px 6px}
#bar{position:sticky;bottom:0;background:#fff;border-top:1px solid #ccc;padding:10px 16px;text-align:center}
button,select{font:inherit;padding:6px 16px}.check{color:#a32a00;font-weight:600}
code{background:#eee;padding:2px 6px;border-radius:4px;word-break:break-all}table{border-collapse:collapse;width:100%;background:#fff}
td,th{border:1px solid #ddd;padding:8px 12px;text-align:left}ol{max-width:75ch}"""

SCRIPT = """const FILE=__FILE__,OBS=__OBS__,cards=[...document.querySelectorAll('.card')];
function choice(c){const r=c.querySelector('input[type=radio]:checked');return r?r.value:''}
function show(){let n=0;cards.forEach(c=>{const d=choice(c);c.className='card '+d;if(d)n++});
document.getElementById('count').textContent=n==cards.length?'All '+n+' decided':(cards.length-n)+' of '+cards.length+' undecided'}
cards.forEach(c=>c.querySelector('select').addEventListener('change',()=>{c.querySelector('[value=same]').checked=true;show()}));
const copy=document.getElementById('copy');if(copy)copy.onclick=()=>navigator.clipboard.writeText(document.getElementById('cmd').textContent);
document.addEventListener('change',show);show();
document.getElementById('save').onclick=()=>{let t='column,decision,same_as,note,date_obs,target,ra,dec\\n',bad='';
cards.forEach(c=>{const d=choice(c);if(!d)return;const s=d=='same'?c.querySelector('select').value:'';
if(d=='same'&&!Number(s))bad=c.querySelector('h2').textContent;const q=c.querySelector('input[type=text]').value.replace(/"/g,'""');
const k=c.dataset;t+=k.column+','+d+','+s+',"'+q+'",'+OBS+','+(k.target||'')+','+(k.ra||'')+','+(k.dec||'')+'\\n'});
if(window.clicked)clicked.filter(p=>p.fresh).forEach(p=>{t+=p.col.toFixed(1)+',real,,"clicked on the image",'+OBS+','+p.kind+','+p.ra+','+p.dec+'\\n'});
if(bad){alert('Choose the other object for: '+bad);return}const a=document.createElement('a');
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


def _strip(skysub, mask, track, binning=(1, 1), copies=(), colour="C1") -> str:
    """``copies``: offsets at which dark copies of sources are expected (A-B stacks)."""
    import matplotlib.pyplot as plt
    half, aperture = binned(HALF, binning[0]), 10 / binning[0]
    im = straighten(skysub, mask, track, half, binned(BIN, binning[1]))
    im = gaussian_filter1d(im - np.median(im, axis=0), 1.5 / binning[0], axis=0)
    s = 1.4826 * np.median(np.abs(im)) + 1e-9
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 3.6), sharey=True, gridspec_kw=dict(width_ratios=[5, 1], wspace=0.03))
    a.imshow(im[:, ::-1], origin="lower", aspect="auto", cmap="gray_r", vmin=-2.5 * s, vmax=6 * s,
             extent=[track.size, 0, -half - 0.5, half + 0.5], interpolation="nearest")
    for y in (-aperture, aperture):
        a.axhline(y, color=colour, lw=1.5, ls="--")
    for y in (y for y in copies if abs(y) <= half):
        a.axhline(y, color="C0", lw=2, ls=":")
        b.axhline(y, color="C0", lw=2, ls=":")
    a.set_ylim(-half - 0.5, half + 0.5)
    a.set_xlabel(r"Detector row (red to the right)")
    a.set_ylabel(r"Offset (px)")
    b.plot(np.mean(im, axis=1), np.arange(-half, half + 1), "k-")
    b.axvline(0, color="0.6", lw=1)
    b.axhline(0, color=colour, lw=1.5, ls="--")
    b.set_xticks([])
    b.set_xlabel(r"Mean")
    b.set_ylim(-half, half)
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


CLICK_SCRIPT = """const K=__K__,clicked=window.clicked=[],pic=document.getElementById('sky'),svg=document.getElementById('over'),
box=document.getElementById('skybox'),list=document.getElementById('clicks');
function place(e,n){const t=K.pa*Math.PI/180,s=e*Math.sin(t)+n*Math.cos(t),q=e*Math.cos(t)-n*Math.sin(t);
return {col:K.col+K.dir*(s-K.s)/K.scale,off:q-K.offset}}
function xy(e,n){return [(K.n/2-e/K.pix)*K.zoom,(K.n/2-n/K.pix)*K.zoom]}
function draw(){let h='';const t=K.pa*Math.PI/180;for(const w of [-1,1]){const q=K.offset+w,a=xy(-300*Math.sin(t)+q*Math.cos(t),-300*Math.cos(t)-q*Math.sin(t)),
b=xy(300*Math.sin(t)+q*Math.cos(t),300*Math.cos(t)-q*Math.sin(t));h+=`<line x1=${a[0]} y1=${a[1]} x2=${b[0]} y2=${b[1]} stroke=white opacity=.6 />`}
K.objects.forEach((o,i)=>{const p=xy(o[1],o[2]);h+=`<circle cx=${p[0]} cy=${p[1]} r=9 fill=none stroke=orange stroke-width=1.5 /><text x=${p[0]+12} y=${p[1]-8} fill=orange font-size=15>${i+1}</text>`});
clicked.forEach((p,i)=>{const c=xy(p.e,p.n);h+=`<circle cx=${c[0]} cy=${c[1]} r=6 fill=none stroke=cyan stroke-width=2.5 /><text x=${c[0]+9} y=${c[1]+16} fill=cyan font-size=16>${'ABCDEFGHIJKLMNOPQRSTUVWXYZ'[i%26]}</text>`});
svg.innerHTML=h;
list.innerHTML=clicked.map((p,i)=>`<li>${'ABCDEFGHIJKLMNOPQRSTUVWXYZ'[i%26]}: `+(p.ra?`RA ${p.ra}, Dec ${p.dec}, `:'')+`column ${p.col.toFixed(0)}, ${Math.abs(p.off).toFixed(1)}&Prime; from the slit centre. <b>${p.say}</b> `+
(p.on?`<label><select data-i=${i}><option${p.kind=='primary'?' selected':''}>primary</option><option${p.kind=='secondary'?' selected':''}>secondary</option></select></label>`:'')+(p.near&&p.gap>K.same?` <button data-s=${i}>${p.fresh?'It is that candidate':'No, a separate object'}</button>`:'')+`<button data-x=${i}>Remove</button></li>`).join('')}
function tag(p,on){if(!p.card)return;if(on)p.card.dataset.target=p.kind;else delete p.card.dataset.target}
pic.parentNode.addEventListener('click',ev=>{const r=pic.getBoundingClientRect(),e=(K.n/2-(ev.clientX-r.left)/K.zoom)*K.pix,n=(K.n/2-(ev.clientY-r.top)/K.zoom)*K.pix,
w=place(e,n),p={e,n,...w,kind:clicked.some(c=>c.on)?'secondary':'primary',ra:'',dec:''};
if(K.ra!==null){p.dec=(K.dec+n/3600).toFixed(6);p.ra=(K.ra+e/3600/Math.cos(K.dec*Math.PI/180)).toFixed(6)}
p.on=Math.abs(p.off)<=K.reach&&p.col>=K.min&&p.col<=K.max;p.fresh=false;
if(!p.on)p.say='Not on the slit: nothing is saved.';else{let b=null,d=K.near;cards.forEach(c=>{const x=Math.abs(Number(c.dataset.column)-p.col);if(x<=d){d=x;b=c}});
if(b){p.near=b;p.gap=d;use(p,true)}else use(p,false)}clicked.push(p);draw()});
function use(p,same){tag(p,false);if(!same&&p.auto){p.near.querySelector('[value=real]').checked=false;p.auto=false;show()}p.card=same?p.near:null;p.fresh=!same;if(same){tag(p,true);if(!choice(p.near)){p.near.querySelector('[value=real]').checked=true;p.auto=true}
p.say='Same as candidate '+p.near.querySelector('h2').textContent+' (marked '+choice(p.near).replace('_',' ')+').';show()}else p.say='New object: will be extracted here.'}
list.addEventListener('click',ev=>{if(ev.target.dataset.s!==undefined){const p=clicked[Number(ev.target.dataset.s)];use(p,p.fresh);draw()}else if(ev.target.dataset.x!==undefined){tag(clicked.splice(Number(ev.target.dataset.x),1)[0],false);draw()}});
list.addEventListener('change',ev=>{const p=clicked[Number(ev.target.dataset.i)];p.kind=ev.target.value;tag(p,true)});
box.scrollLeft=K.n*K.zoom/2-box.clientWidth/2;box.scrollTop=K.n*K.zoom/2-box.clientHeight/2;draw();"""
CLICK_ZOOM = 2.5         # screen pixels per image pixel
CLICK_NEAR = 12.0        # detector columns; a click this close to a candidate means that candidate unless the observer says otherwise
CLICK_REACH = 2.0        # arcsec from the slit centre: half the slit plus half the seeing


def _click_panel(solution, field, columns, bin_x: int = 1) -> str:
    """Zoomed sky image on which the observer marks objects; clicks are turned into detector columns (007 US3)."""
    import matplotlib.pyplot as plt
    from .slit_identify import display_image
    buf, n = io.BytesIO(), field.cube.shape[-1]
    rgb = display_image(field.cube, field.bands)
    plt.imsave(buf, rgb, format="png", origin="lower", cmap=None if rgb.ndim == 3 else "gray")
    e, north = solution.offsets(np.asarray(columns, float))
    side = CLICK_ZOOM * n
    known = dict(n=n, zoom=CLICK_ZOOM, pix=field.pixscale, pa=solution.pa, offset=solution.offset, s=solution.s_ref, col=solution.col_ref,
                 dir=solution.direction, scale=solution.scale, reach=CLICK_REACH, near=CLICK_NEAR / bin_x, same=MATCH_TOLERANCE / bin_x, min=solution.col_min, max=solution.col_max or 1e9,
                 ra=float(solution.ra0) if np.isfinite(solution.ra0) else None, dec=float(solution.dec0) if np.isfinite(solution.dec0) else None,
                 objects=[[float(c), float(a), float(b)] for c, a, b in zip(columns, e, north)])
    data = base64.b64encode(buf.getvalue()).decode()
    return (f'<h2>Click your targets</h2><p>Optional. Scroll the image and click an object: the page shows which detector column it falls on. '
            f'Orange: listed candidates. Cyan: your clicks. Clicked objects are saved with the decisions and extracted.</p>'
            f'<div id="skybox" style="height:560px;overflow:auto;border:1px solid #ccc"><div style="position:relative;width:{side:.0f}px;height:{side:.0f}px;'
            f'cursor:crosshair"><img id="sky" alt="Sky image to click on" src="data:image/png;base64,{data}" style="width:{side:.0f}px;height:{side:.0f}px;'
            f'max-width:none;image-rendering:pixelated;display:block"><svg id="over" style="position:absolute;left:0;top:0" width="{side:.0f}" height="{side:.0f}">'
            f'</svg></div></div><ul id="clicks"></ul>'
            '<script type="application/json" id="clickdata">' + json.dumps(known) + '</script>')


def _number(v) -> str:
    return f"{v:.1f}" if np.isfinite(v) else "&ndash;"


def _evidence(row, stacked: bool = False) -> str:
    """Flags in plain words with their numbers."""
    flags, out = set(str(row["flags"]).split(",")), []
    if "defective_column" in flags:
        out.append(f"Runs along {'a defective detector column, here at' if stacked else 'detector column'} {row['defect_col']:.0f}, where the flat is {100 * row['defect_depth']:.0f}% low: "
                   "may be a detector defect.")
    if "shares_light" in flags:
        out.append(f"Overlaps the stronger candidate at column {row['overlap_with']:.0f} over {100 * row['overlap_share']:.0f}% of "
                   "the frame: may be the same light.")
    if "bright_star" in flags:
        out.append(f"{row['star_distance']:.1f}&Prime; from a bright star ({int(row['star_pixels'])} saturated pixels in the image): may be "
                   "its scattered light.")
    out += [text for f, text in FLAG_TEXT.items() if f in flags]
    out += [text for f, text in NOT_CHECKED.items() if f in str(row.get("not_checked", "")).split(",")]
    return "".join(f'<p class="flag">{t}</p>' for t in out)


def _apply_command(reduced_dir: Path) -> str:
    return f"kosmos-reduce apply {shlex.quote(str(reduced_dir.resolve()))} --decisions ~/Downloads"


def _order(row):
    """Not extracted and undecided first, by joint z; main-search z is unreliable in a crowded slit."""
    zj, zl = float(row["z_joint"]), float(row["z_loop"])
    zi = float(row.get("z_image", np.nan))
    return (bool(row["extracted"]), not np.isfinite(zj), -zj if np.isfinite(zj) else -zl if np.isfinite(zl) else -np.nan_to_num(zi))


def _card(i, row, strip, thumb, objects, bands, mask_z, columns, blind, tolerance=MATCH_TOLERANCE, stacked=False) -> str:
    column = float(row["column"])
    found = FOUND_TEXT[str(row["found_by"])]
    if str(row["found_by"]) == "loop" and row["z_loop"] >= mask_z:
        found = "main search (too bright for the joint search, which looks for faint sources beside it)"
    facts = [f"Found by {found}", f"z main {_number(row['z_loop'])}",
             f"z joint {_number(row['z_joint'])}", "extracted" if row["extracted"] else "not extracted"]
    if np.isfinite(float(row.get("z_image", np.nan))):
        facts.insert(1, f"z at the image position {_number(row['z_image'])}")
    if str(row.get("target", "") or ""):
        facts.insert(0, f"<b>{html.escape(str(row['target']))} target</b>")
    if blind:
        facts = []
    elif row["n_negative"] >= 0:
        facts.append(f"{row['n_negative']} negative peaks in this frame are at least as strong")
    if objects is not None:
        if np.isfinite(objects["ra"][i]):
            facts.append(f"RA {objects['ra'][i]:.5f}, Dec {objects['dec'][i]:+.5f}")
        facts += [f"{html.escape(b)} = {objects[b][i]:.1f}" for b in bands if np.isfinite(objects[b][i])]
    if stacked and not blind and row.get("position_text"):
        facts.append(f"z per telescope position: {html.escape(row['position_text'])}")
    flags = "" if blind else _evidence(row, stacked)
    if stacked and not blind and row.get("frame_marks"):
        from ..extraction.stack import conflict
        flags += f'<p class="facts">Your marks on single frames: {html.escape(row["frame_marks"])}</p>'
        if conflict(row["decision"], row["frame_marks"]):
            flags += '<p class="check">The mark here differs from a mark on a single frame. The mark on the stack counts.</p>'
    if not blind and not row["extracted"] and not row["decision"]:
        flags = '<p class="check">not extracted, please check</p>' + flags
    chosen = float(row.get("same_as", np.nan))
    if not np.isfinite(chosen) and not blind:
        chosen = float(row.get("overlap_with", np.nan))
    options = "".join(f'<option value="{c:.1f}"{" selected" if abs(c - chosen) <= tolerance else ""}>column {c:.0f}</option>'
                      for c in sorted(columns) if c != column)
    radios = "".join(f'<label><input type="radio" name="d{i}" value="{v}"{" checked" if row["decision"] == v else ""}> '
                     f'{v.replace("_", " ")}</label>' for v in DECISIONS)
    radios = radios.replace("> same</label>", f"> same as</label> <select aria-label=\"Same object as\"><option>choose</option>{options}</select>&emsp;")
    pictures = strip if stacked else f'<img class="strip" src="{strip}" alt="2D frame along candidate {i + 1}">'
    sky = f'<img class="thumb" src="{thumb}" alt="Sky image at candidate {i + 1}">' if thumb else ""
    tag = f' data-target="{html.escape(str(row["target"]), quote=True)}"' if str(row.get("target", "") or "") else ""
    return (f'<section class="card" data-column="{column:.1f}"{tag}><h2>{i + 1}. Column {column:.0f}</h2>'
            f'<p class="facts">{" &middot; ".join(facts)}</p>{flags}<div class="row">'
            f'{pictures}{sky}</div><p>{radios}</p>'
            f'<input type="text" aria-label="Note" placeholder="Note" value="{html.escape(str(row["note"]), quote=True)}">'
            "</section>")


def _stack_strips(i, row, planes, mask, track, binning, head, strong) -> str:
    """Labelled strips of one candidate: aligned stack, each telescope position, the detector, A-B (006)."""
    names = [p.split(":")[0].strip() for p in str(head["POSITION"]).split(";")]
    frames = [p.split(":")[1].strip().split(", ") for p in str(head["POSITION"]).split(";")]
    moved = dict(zip(str(head["STACKFR"]).split(","), (float(s) for s in str(head["SHIFTS"]).split(","))))
    shifts, none = [moved[f[0]] for f in frames], np.zeros_like(mask)
    total, out = int(head["STACKN"]), [("SKY STACK", f"all {int(head['STACKN'])} frames, aligned on the sky. A source is brightest here.", planes["SKYSUB"], mask, 0.0, ())]
    many = len(names) > 1
    for name, group, shift in zip(names, frames, shifts) if many else ():
        out.append((f"POSITION {name}", f"{len(group)} of {total} frames ({', '.join(f.split('.')[-1] for f in group)}). A source is in every position.",
                    planes[f"POS_{name}"], none, 0.0, ()))
        out.append((f"DETECTOR at position {name}", "all frames, nothing shifted. A defect is as strong here as on the left; a source is weaker.",
                    planes["DETECTOR"], none, shift, ()))
    if "DIFF" in planes and many:
        gaps = sorted({round(a - b, 1) for a in shifts for b in shifts if a != b})
        copies = sorted({round(c + g - float(row["column"]), 1) for c in [*strong, float(row["column"])] for g in gaps})
        title = f"{names[0]} MINUS {names[1]}" if len(names) == 2 else "EACH POSITION MINUS THE OTHERS"
        out.append((title, f"Defects cancel. Every source has dark copies {' and '.join(f'{g:+.0f}' for g in gaps[:4])} columns away: "
                    "blue dots mark where copies of this and of the strong candidates fall.", planes["DIFF"], none, 0.0, copies))
    text = ""
    for title, caption, image, bad, shift, copies in out:
        picture = _strip(image, bad, track - shift, binning, copies, "0.45" if title.startswith("DETECTOR") else "C1")
        wide = "" if title.startswith(("POSITION", "DETECTOR")) else ' class="wide"'
        text += (f'<figure{wide}><figcaption><b>{title}</b>: {caption}</figcaption>'
                 f'<img src="{picture}" alt="{title.lower()} along candidate {i + 1}"></figure>')
    return f'<div class="strips">{text}</div>'


def _stack_note(head, notes) -> str:
    """Frames, shifts and positions of a stack, with links to the pages of the single frames."""
    columns = [str(head[k]).split(",") for k in ("STACKFR", "SHIFTS", "SHIFTSRC", "WEIGHTS")]
    where = {f.strip(): p.split(":")[0].strip() for p in str(head["POSITION"]).split(";") for f in p.split(":")[1].split(",")}
    source = dict(trace="common objects", image="slit on the image", header="header only", first="reference", observer="you")
    lines = "".join(f'<tr><td><a href="../../review/{html.escape(f)}_review.html">{html.escape(f)}</a></td><td>{where[f]}</td><td>{float(s):+.1f}</td>'
                    f'<td>{html.escape(source.get(q, q))}</td><td>{100 * float(w):.0f}%</td></tr>' for f, s, q, w in zip(*columns))
    return ('<p class="check">Stacks are experimental until version 1.0: check them against the pages of the single frames.</p>'
            f'<p><b>This is a stack of {head["STACKN"]} frames</b>, {head["EXPTIME"] / 60:.0f} minutes in total. Each frame has its own page, linked below.</p>'
            f'<table><tr><th>Frame</th><th>Telescope position</th><th>Shift (columns)</th><th>Shift from</th><th>Weight</th></tr>{lines}</table>'
            + "".join(f'<p class="flag">{html.escape(n)}.</p>' for n in notes)
            + '<p>A wrong shift or group? Edit <code>groups.csv</code> in the stacks folder and run <code>kosmos-reduce stack</code> with <code>--groups</code>.</p>')


def _frame_note(head) -> str:
    """Set-up, binning, arc and limits of the wavelengths, in plain words (005)."""
    if not head.get("SETUP"):
        return ""
    out = [f"Set-up: {html.escape(str(head['SETUP']))}."]
    if tuple(frame_binning(head)) != (1, 1):
        out.append(f"The frame is binned {head['BINX']}&times;{head['BINY']}: columns are those of the file.")
    if head.get("ARCDT") is not None:
        out.append(f"Arc: {html.escape(str(head['ARCFILE']).replace('+', ', '))}, taken {abs(head['ARCDT']):.0f} minutes "
                   f"{'before' if head['ARCDT'] < 0 else 'after'} this exposure.")
    if head.get("ORDER2"):
        out.append(f"No order-blocking filter was used: beyond about {head['ORDER2']:.0f} &Aring; a blue object may show light of half the wavelength.")
    return f"<p>{' '.join(out)}</p>"


def _check_stars(rows, objects, field, solution, settings: dict, table: Table, path: Path) -> None:
    """Flag candidates beside saturated stars (004 US4) and store the result in the candidate table."""
    checked = objects is not None and solution.secure
    stars = find_bright_stars(field.cube, field.bands) if checked else None
    add_stars(rows, objects["east"] if checked else (), objects["north"] if checked else (), stars, field, settings.get("star_radius", 11.0))
    by_column = {float(r["column"]): r for r in rows}
    for key in ("star_distance", "star_pixels", "flags", "not_checked"):
        table[key] = [by_column[float(c)][key] for c in table["column"]]
    table.write(path, overwrite=True)


def _light_fits(reduced_dir, frame, solution, field, head) -> bool:
    """Light check (008) on the spectra that exist already; True if there are none."""
    from .slit_identify import identify_objects, light_check
    tables = [Table.read(f) for f in sorted((Path(reduced_dir) / "spectra_1d").glob(f"{frame}_x*.fits"))]
    if not tables:
        return True
    objects = identify_objects(solution, [t.meta["TRCX"] for t in tables], field.cube, field.pixscale, field.bands, zeropoints=field.zeropoints)
    return light_check(tables, objects, str(head.get("SETUP", "red")))[0]


def review_frame(reduced_dir, frame: str, config: Optional[Dict] = None, blind: Optional[bool] = None) -> Path:
    """Write ``review/<frame>_review.html`` from the products of a reduction and return its path.

    ``blind`` (default: ``review.blind``) hides significances and flags and sorts by column, for marks used as a test.
    """
    from .slit_identify import SlitSolution, identify_objects, match_frame
    from .spectrum_plots import use_project_style
    reduced_dir, config = Path(reduced_dir), config or {}
    table_path = reduced_dir / "review" / f"{frame}_candidates.ecsv"
    if not table_path.exists():
        raise FileNotFoundError(f"No candidate table {table_path}; reduce the frame first")
    table = Table.read(table_path)
    with fits.open(reduced_dir / "reduced_2d" / f"{frame}_skysub.fits") as h:
        head, skysub, mask = h[0].header, h["SKYSUB"].data.astype(float), h["MASK"].data
        stacked = "STACKN" in head
        planes = {x.name: x.data.astype(float) for x in h[1:] if x.name not in ("MASK", "VARIANCE", "SKY")} if stacked else {}
    u, binning, tolerance = np.linspace(-1, 1, skysub.shape[0]), frame_binning(head), match_tolerance(table)
    rows = [{k: "" if v is np.ma.masked else v for k, v in zip(table.colnames, r)} for r in table]     # empty text reads as masked
    apply_decisions(rows, read_decisions(decisions_path(reduced_dir, frame)), tolerance)
    blind = bool((config.get("review") or {}).get("blind", False)) if blind is None else blind
    rows.sort(key=(lambda r: float(r["column"])) if blind else _order)

    warm = ("<p class=\"check\">The detector was warm: the dark signal is far above normal and hides faint sources. An empty list "
            "does not mean an empty slit.</p>" if head.get("WARMDET") else "")
    objects, bands, whole, thumbs, field, solution, click = None, [], "", [], None, None, ""
    note = "No image was chosen (<code>identify.image_source</code>), so only the 2D frame is shown."
    use_project_style()
    try:
        field = load_field_image(config.get("identify") or {}, head, reduced_dir / "images")
        if field is not None and rows:
            stored = table.meta.get("slit")              # placement used by the reduction (007)
            solution = SlitSolution(**stored) if stored else match_frame(reduced_dir, frame, field)
            bands = field.bands
            columns = [float(r["column"]) for r in rows]
            objects = identify_objects(solution, columns, field.cube, field.pixscale, bands, zeropoints=field.zeropoints)
            whole, thumbs = _sky_panels(solution, field, columns)
            click = _click_panel(solution, field, columns, binning[0])
            how = "Slit angle and direction taken from the header, position fitted to the image" if solution.from_header else "Slit matched to the image"
            note = (f"{how} ({html.escape(field.source)}): position angle {solution.pa:.1f}&deg;, "
                    f"correlation {solution.correlation:.2f}, next best {solution.runner_up:.2f}.")
            if not solution.secure:
                note += (" <b>The position along the slit is only the best guess: the circles may be shifted along or across it.</b>"
                         if solution.from_header else " <b>The match is ambiguous: do not trust the sky images below.</b>")
            if not _light_fits(reduced_dir, frame, solution, field, head):
                note += (" <b>The brightest spectrum has far more light than the image shows at its place. The sky images below are "
                         "wrong: do not use them.</b>")
            if not field.has_sky:
                note += " The image has no WCS, so there are no sky positions."
    except (OSError, ValueError) as exc:
        logger.warning(f"{frame}: no sky image on the review page ({exc})")
        note = f"The sky image could not be used: {html.escape(str(exc))}"
    evidence = config.get("evidence") or {}
    if rows and evidence.get("enabled", True):
        _check_stars(rows, objects, field, solution, evidence, table, table_path)

    strong = [float(r["column"]) for r in rows if np.nanmax([0.0, r["z_loop"], r["z_joint"]]) >= 15 and "defective_column" not in str(r["flags"])]

    def picture(i, r):
        track = legendre.legval(u, np.asarray(r["track"], float))
        return _stack_strips(i, r, planes, mask, track, binning, head, strong) if stacked else _strip(skysub, mask, track, binning)
    cards = [_card(i, r, picture(i, r),
                   thumbs[i] if thumbs else "", objects, bands, (config.get("joint") or {}).get("mask_z", 25.0),
                   [float(q["column"]) for q in rows], blind, tolerance, stacked) for i, r in enumerate(rows)]
    when = str(head.get("DATEOBS", ""))
    stamp = "".join(c for c in when.split(".")[0] if c.isalnum())
    name, csv_name = html.escape(frame), f"{frame}_{stamp}_decisions.csv" if stamp else decisions_path(reduced_dir, frame).name
    command = html.escape(_apply_command(reduced_dir))
    whole = f'<img src="{whole}" alt="Slit on the sky image with numbered candidates">' if whole else ""
    script = SCRIPT.replace("__FILE__", json.dumps(csv_name)).replace("__OBS__", json.dumps(when))
    clicker = CLICK_SCRIPT.replace("__K__", "JSON.parse(document.getElementById('clickdata').textContent)") if click else ""
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Review {name}</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>{CSS}</style></head><body><header>
<h1>{name}: which candidates are real?</h1>
<p>The list is meant to be complete, not pure: expect false ones. Each strip follows the candidate's own track, so a real
source is a <b>horizontal</b> line between the dashes along most of the frame. Detector columns cross at an angle.</p>
<p>{note}</p>{_stack_note(head, table.meta.get('notes', [])) if stacked else ''}{_frame_note(head)}{warm}
<ol><li>Mark each candidate. Use <b>same as</b> for a second track on the light of another one, and <b>unsure</b> freely.</li>
<li>Press <b>Save decisions</b> at the bottom. The file goes to your downloads folder.</li>
<li>Do the same on the other pages (<a href="index.html">all frames</a>), then run:<br><code id="cmd">{command}</code>
<button id="copy">Copy</button><br>Objects marked real are extracted{' from every frame at their own column, and combined' if stacked else ''}; those marked not real or same are dropped.</li></ol>
{whole}{click}</header><main>{"".join(cards) or "<p>No candidates.</p>"}</main>
<div id="bar"><span id="count"></span> <button id="save">Save decisions</button></div>
<script>{script}{clicker}</script></body></html>"""
    out = reduced_dir / "review" / f"{frame}_review.html"
    out.write_text(page, encoding="utf-8")
    return out


def frame_states(reduced_dir) -> list:
    """Per reduced frame: name, target, candidates, undecided, extracted, review state."""
    reduced_dir, out = Path(reduced_dir), []
    for path in sorted((reduced_dir / "review").glob("*_candidates.ecsv")):
        frame = path.name[:-len("_candidates.ecsv")]
        table = Table.read(path)
        rows = [dict(column=float(r["column"]), decision="", note="") for r in table]
        apply_decisions(rows, read_decisions(decisions_path(reduced_dir, frame)), match_tolerance(table))
        image = reduced_dir / "reduced_2d" / f"{frame}_skysub.fits"
        head = fits.getheader(image) if image.exists() else {}
        out.append(dict(frame=frame, target=str(head.get("OBJNAME", "")), warm=bool(head.get("WARMDET", False)), candidates=len(rows),
                        undecided=sum(not r["decision"] for r in rows), extracted=int(np.sum(table["extracted"])) if len(table) else 0,
                        state=review_state(rows)))
    return out


STATE_TEXT = dict(none="not reviewed", partial="partly reviewed", complete="reviewed")


def closing_lines(reduced_dir) -> list:
    """What was found and what to do next, for the end of a run."""
    reduced_dir, states = Path(reduced_dir), frame_states(reduced_dir)
    todo = [s for s in states if s["undecided"]]
    lines = [f"{len(states)} frames reduced, {len(todo)} need your review:" if todo else f"{len(states)} frames reduced, none needs review."]
    lines += [f"  {s['frame']:16s} {s['candidates']:3d} candidates, {s['undecided']:3d} undecided, {s['extracted']:2d} extracted "
              f"({STATE_TEXT[s['state']]})" + ("   WARM DETECTOR" if s["warm"] else "") for s in states]
    if todo:
        lines += [f"1. Open     {reduced_dir.resolve() / 'review' / 'index.html'}",
                  '2. Mark every candidate, then press "Save decisions" on each page', f"3. Run      {_apply_command(reduced_dir)}"]
    return lines


def write_index(reduced_dir) -> Path:
    """``review/index.html``: every frame of the folder with what is left to decide."""
    reduced_dir = Path(reduced_dir)
    rows = "".join(
        f'<tr><td><a href="{html.escape(s["frame"])}_review.html">{html.escape(s["frame"])}</a></td><td>{html.escape(s["target"])}</td>'
        f'<td>{s["undecided"]} of {s["candidates"]} undecided</td><td>{s["extracted"]}</td><td>{STATE_TEXT[s["state"]]}{"; warm detector" if s["warm"] else ""}</td></tr>'
        for s in frame_states(reduced_dir))
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Review</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>{CSS}</style></head><body><header>
<h1>Frames to review</h1><ol><li>Open each frame below and mark its candidates.</li><li>Press <b>Save decisions</b> on each page.</li>
<li>Run: <code>{html.escape(_apply_command(reduced_dir))}</code></li></ol>
<p>The numbers show the state after the last run, not marks that were not applied yet.</p></header><main>
<table><tr><th>Frame</th><th>Target (from the header)</th><th>To decide</th><th>Extracted</th><th>State</th></tr>{rows}</table>
</main></body></html>"""
    out = reduced_dir / "review" / "index.html"
    out.write_text(page, encoding="utf-8")
    return out
