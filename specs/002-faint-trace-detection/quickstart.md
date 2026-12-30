# Quickstart — 002 Faint Trace Detection

## 1. Check detection limits first (User Story 1)

```bash
# fast tier (same grid pytest runs; ~2 min)
kosmos-reduce injection-test --grid fast --mode both --detection-mode both --output reports/injection/fast

# full grid (slow; commit the report)
kosmos-reduce injection-test --grid full --mode both --detection-mode both --output reports/injection/full

# inject into a real frame (and a real second frame for A/B)
kosmos-reduce injection-test --grid fast --mode both \
    --real-frame data_tests/science/science.0025.fits \
    --real-frame-b data_tests/science/science.0028.fits --output reports/injection/real
```

Outputs: `recovery.csv` (one row per injection), `completeness.csv`, `false_positives.csv`, `completeness.png`.

## 2. Find objects in a frame

```python
from src.conventions import SlitGeometry
from src.wavelength.tilt import fit_tilt_model
from src.extraction.findobj_loop import find_objects_single, find_objects_ab

geom = SlitGeometry.from_flat(master_flat)                 # columns 446–1682 on 2025-02-01
tilt = fit_tilt_model(arc_e, geom)                          # sky/arc line smile
res = find_objects_single(sci_e, sci_var, cr_mask, geometry=geom, tilt=tilt)
for t in res.traces:
    print(t.trace_id, t.status, t.trace_method, t.snr_estimate, t.spatial_positions[2048])

# A/B pair (A − B); positive and negative traces, confirmed by the counterpart
res_ab = find_objects_ab(a_e, a_var, b_e, b_var, a_mask, b_mask, geometry=geom, tilt=tilt)
print(res_ab.dither_offset, [(c.sign, c.status, round(c.z, 1)) for c in res_ab.candidates])
```

## 3. Line-only source

Nothing to configure: the line channel runs by default (`findobj.line_search: true`). A line candidate carries `row_window`; its trace passes through the blob with the reference-trace shape (or slit-parallel, flagged).

## 4. Non-detections and manual traces

```yaml
findobj:
  manual: ["1012:2300:5"]     # spat:spec:fwhm (PypeIt syntax), flagged MANUAL
trace:
  std_trace_file: reduced/std_traces.fits
```

`res.status == "NO_DETECTION"` reports `best_z` and `best_x`; nothing is skipped silently.

## 5. Choosing between PypeIt-style and bank detection

```yaml
findobj:
  detection_mode: pypeit      # single width (pypeit_fwhm), smoothed S/N — PypeIt baseline
  # detection_mode: bank      # matched-filter width bank with drift search
```

The injection benchmark (task T040) decides the default and records it in research.md D4.
