"""006: which frames belong together, how far they are shifted, and what the stacks show. Synthetic reduced frames."""

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from src.extraction.deblend import coadd
from src.extraction.review import candidate_table
from src.extraction.stack import (column_term, conflict, force_rows, header_offsets, load_frames, make_groups, read_groups, set_shifts,
                                  stack_group, write_groups)

ROWS, COLS, SCALE = 1024, 1300, 0.259
LIT = (100, 1200)


def reduced(folder, number, along=0.0, across=0.0, sources=(), hidden=0.0, defect=True, pa=70.0, seed=None, exptime=1800.0, name="A",
            table=True, columns=0.0):
    """One reduced frame. ``sources``: (column at offset 0, S/N_opt). The telescope moved ``along``/``across`` arcsec, plus
    ``hidden`` along the slit that the header does not show."""
    rng = np.random.default_rng(number if seed is None else seed)
    u, x = np.linspace(-1, 1, ROWS)[:, None], np.arange(COLS)[None]
    sky = np.full((ROWS, COLS), 100.0) * (1 + columns * np.sin(np.arange(COLS) / 2.0))
    data, rows = rng.normal(0, 10.0, (ROWS, COLS)), []
    shift = -(along + hidden) / SCALE
    for column, snr in sources:
        track = column + shift + 8 * u + 2 * u ** 2
        s = np.exp(-0.5 * ((x - track) / 3.0) ** 2)
        data += s * snr / np.sqrt((s ** 2 / 100.0).sum())
        if snr >= 60:
            rows.append(dict(column=column + shift, found_by="loop", status="CONFIRMED", z_loop=snr / 2, z_joint=np.nan, fwhm=7.0, n_negative=0,
                             flags=[], track=track[:, 0], trace=None, extracted=True, decision="", note=""))
    if defect:
        data[:, 700] += 6.0
    t, a = np.radians(pa), np.array([along, across])
    east, north = a[0] * np.sin(t) + a[1] * np.cos(t), a[0] * np.cos(t) - a[1] * np.sin(t)
    mask = np.zeros(data.shape, "u1")
    mask[:, :LIT[0]] = mask[:, LIT[1] + 1:] = 1
    lit = np.where(mask > 0, 0.0, 1.0)
    from astropy.coordinates import Angle
    head = fits.Header(dict(OBJNAME=name, SETUP="red 2.0-low 1x1", SLITPA=pa, EXPTIME=exptime, BINX=1, BINY=1, GAIN=0.6, RDNOISE=6.3, REVSTAT="none",
                            DATEOBS=f"2026-01-01T03:{number:02d}:00", SRCFILE=f"science.{number:04d}.fits",
                            FIELDRA=Angle((150 + east / 3600 / np.cos(np.radians(20))) / 15, "hourangle").to_string(sep=":", precision=4),
                            FIELDDEC=Angle(20 + north / 3600, "deg").to_string(sep=":", precision=3)))
    for sub in ("reduced_2d", "review"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(header=head)] + [fits.ImageHDU(d.astype(k), name=n) for n, d, k in (
        ("SKYSUB", data * lit, "f4"), ("VARIANCE", np.full(data.shape, 100.0), "f4"), ("SKY", sky * lit, "f4"),
        ("MASK", mask, "u1"))]).writeto(folder / "reduced_2d" / f"science.{number:04d}_skysub.fits")
    candidate_table(rows).write(folder / "review" / f"science.{number:04d}_candidates.ecsv")


def test_offsets_along_and_across_the_slit(tmp_path):
    reduced(tmp_path, 1)
    reduced(tmp_path, 2, along=11.4)
    reduced(tmp_path, 3, across=12.0)
    reduced(tmp_path, 4, along=-5.0, across=12.3)
    frames = load_frames(tmp_path)
    got = np.array([header_offsets(f, frames[0]) for f in frames])
    np.testing.assert_allclose(got, [(0, 0), (11.4, 0), (0, 12.0), (-5.0, 12.3)], atol=0.05)
    groups = make_groups(frames)
    assert [[f.name for f in g] for g in groups] == [["science.0001", "science.0002"], ["science.0003", "science.0004"]]


def test_other_targets_setups_and_angles_are_kept_apart(tmp_path):
    reduced(tmp_path, 1)
    reduced(tmp_path, 2, name="B")
    reduced(tmp_path, 3, pa=75.0)
    assert [len(g) for g in make_groups(load_frames(tmp_path))] == [1, 1, 1]


def test_a_sum_of_exposures_is_not_counted_again(tmp_path):
    for n in (1, 2, 3):
        reduced(tmp_path, n, exptime=5400.0 if n == 3 else 1800.0)
    with fits.open(tmp_path / "reduced_2d" / "science.0003_skysub.fits", mode="update") as h:      # made of 1 and 2
        h[0].header["DATEOBS"] = "2026-01-01T03:01:00"
    assert [f.name for f in load_frames(tmp_path)] == ["science.0001", "science.0002"]


def test_marks_that_disagree():
    assert conflict("real", "0001 not real, 0002 real") == "not real" and conflict("not_real", "0002 real") == "real"
    assert conflict("not_real", "0001 not real") == conflict("real", "0001 unsure") == conflict("", "0001 real") == ""


def test_shift_from_a_common_trace_shows_drift_the_header_misses(tmp_path):
    bright = [(400.0, 100), (850.0, 80)]
    reduced(tmp_path, 1, sources=bright)
    reduced(tmp_path, 2, along=11.4, sources=bright)
    reduced(tmp_path, 3, along=11.4, hidden=5.0, sources=bright)
    g = make_groups(load_frames(tmp_path))[0]
    set_shifts(g)
    np.testing.assert_allclose([f.shift for f in g], [0, 11.4 / SCALE, 16.4 / SCALE], atol=0.6)
    assert [f.shift_source for f in g[1:]] == ["trace", "trace"]
    assert "" == g[1].note and "header" in g[2].note                       # 5 arcsec apart: the observer is told


def test_without_a_common_trace_the_header_is_used_and_named(tmp_path):
    reduced(tmp_path, 1)
    reduced(tmp_path, 2, along=8.0)
    g = make_groups(load_frames(tmp_path))[0]
    set_shifts(g)
    assert g[1].shift == pytest.approx(8.0 / SCALE, abs=0.3) and g[1].shift_source == "header"


def test_the_observer_can_regroup(tmp_path):
    for n in (1, 2, 3):
        reduced(tmp_path, n, along=4.0 * n)
    frames = load_frames(tmp_path)
    groups = make_groups(frames)
    for g in groups:
        set_shifts(g)
    path = tmp_path / "groups.csv"
    write_groups(path, groups)
    text = path.read_text().replace("science.0002,A_1", "science.0002,").replace("science.0003,A_1", "science.0003,mine")
    path.write_text(text)
    again = read_groups(path, load_frames(tmp_path))
    assert [[f.name for f in g] for g in again] == [["science.0001"], ["science.0003"]]
    assert again[1][0].group == "mine"


def test_column_term_is_recovered_from_the_sky_model(tmp_path):
    reduced(tmp_path, 1, columns=0.03)
    f = load_frames(tmp_path)[0]
    term = column_term(f.sky, f.mask)[:, 150:1150]
    truth = 100 * 0.03 * np.sin(np.arange(COLS) / 2.0)[150:1150]
    assert np.std(term[500] - truth) < 0.1 * np.std(truth)


def test_stack_shows_what_one_frame_cannot(tmp_path):
    faint = [(400.0, 100), (560.0, 18), (900.0, 18), (1050.0, 18)]
    for n, along in ((1, 0.0), (2, 11.4), (3, 11.4), (4, 0.0)):
        reduced(tmp_path, n, along=along, sources=faint)
    g = make_groups(load_frames(tmp_path))[0]
    set_shifts(g)
    s = stack_group(g)
    assert s.positions == {"A": ["science.0001", "science.0004"], "B": ["science.0002", "science.0003"]}
    at = lambda im, c: im[480:545, int(c) - 3:int(c) + 4].mean() - im[480:545, int(c) + 25:int(c) + 60].mean()          # noqa: E731
    assert at(s.sky_stack, 900) > 2 * at(s.detector_stack, 900)               # aligned light adds up, unaligned light does not
    assert abs(s.sky_stack[:, 700 - 44].mean() - s.sky_stack[:, 700].mean()) < 3.5      # the defect is spread over two places
    assert s.detector_stack[:, 700].mean() > 4.5
    noise = np.std(s.sky_stack[:, 200:300])
    assert noise == pytest.approx(5.0, rel=0.05)                              # four frames of noise 10
    assert np.sqrt(np.median(s.variance[:, 200:300])) == pytest.approx(noise, rel=0.05)
    found = {round(r["column"]) for r in s.candidates}
    assert all(any(abs(c - w) <= 6 for c in found) for w, _ in faint), found
    row = min(s.candidates, key=lambda r: abs(r["column"] - 900))
    assert set(row["position_z"]) == {"A", "B", "A-B"}
    assert abs(s.difference[:, 895:906].mean()) > 0 and abs(s.difference[:, 700].mean()) < 2.0          # A-B removes the defect


def test_cosmic_rays_do_not_reach_the_stack(tmp_path):
    for n in (1, 2, 3):
        reduced(tmp_path, n, defect=False)
    with fits.open(tmp_path / "reduced_2d" / "science.0002_skysub.fits", mode="update") as h:
        h["SKYSUB"].data[300:303, 500:503] = 5000.0
    g = make_groups(load_frames(tmp_path))[0]
    set_shifts(g)
    s = stack_group(g)
    assert s.sky_stack[295:308, 495:508].max() < 40 and not s.mask[301, 501]


def test_one_position_is_said(tmp_path):
    for n in (1, 2):
        reduced(tmp_path, n)
    g = make_groups(load_frames(tmp_path))[0]
    set_shifts(g)
    s = stack_group(g)
    assert list(s.positions) == ["A"] and s.difference is None and any("one position" in t for t in s.notes)


def test_a_short_frame_is_named(tmp_path):
    for n, t in ((1, 1800.0), (2, 1800.0), (3, 100.0)):
        reduced(tmp_path, n, exptime=t)
    g = make_groups(load_frames(tmp_path))[0]
    set_shifts(g)
    s = stack_group(g)
    assert any("science.0003" in t and "adds" in t for t in s.notes)


def test_weights_follow_common_objects(tmp_path):
    """Clouds: the second frame has half of the light. A lost pixel in a spectrum must not spoil the weights."""
    (tmp_path / "spectra_1d").mkdir()
    for n, flux in ((1, 400.0), (2, 200.0)):
        reduced(tmp_path, n, sources=[(400.0, 100)])
        t = Table(dict(flux=np.r_[np.nan, np.full(99, flux)]), meta=dict(TRCX=400.0, MEDSNR=5.0))
        t.write(tmp_path / "spectra_1d" / f"science.{n:04d}_x0400.fits")
    g = make_groups(load_frames(tmp_path))[0]
    set_shifts(g)
    s = stack_group(g)
    assert [f.throughput for f in g] == pytest.approx([4 / 3, 2 / 3]) and g[0].weight == pytest.approx(2 * g[1].weight, rel=0.01)
    assert not s.mask[500, 500]


def test_a_defect_never_sets_the_curve_of_the_search(tmp_path, monkeypatch):
    from src.extraction import stack
    for n in (1, 2):
        reduced(tmp_path, n, sources=[(850.0, 100), (400.0, 80)])
    g, used = make_groups(load_frames(tmp_path))[0], []
    set_shifts(g)
    for f in g:
        next(r for r in f.rows if r["column"] == 850.0)["flags"].append("defective_column")
    monkeypatch.setattr(stack, "joint_search", lambda *a, **k: used.append(k["reference"][512]) or (_ for _ in ()).throw(ValueError("stop")))
    stack_group(g)
    assert used and set(np.round(used)) == {400.0}


def test_constant_weights_do_not_follow_the_noise_of_a_pixel():
    rng, w = np.random.default_rng(0), np.arange(5000.0, 6000.0)
    spectra = [(w, 10 + rng.normal(0, e, w.size), np.full(w.size, e) * rng.uniform(0.5, 1.5, w.size)) for e in (5.0, 5.0, 10.0)]
    flux, err, _ = coadd(w, spectra, scale=False, weights="constant")
    k = np.array([1 / 25, 1 / 25, 1 / 100])
    best = np.sum([a * s[1] for a, s in zip(k / k.sum(), spectra)], axis=0)
    assert np.corrcoef(flux, best)[0, 1] > 0.98
    spectra[0][1][500] = 900.0                                                # a cosmic ray in one of three
    flux, _, _ = coadd(w, spectra, scale=False, weights="constant")
    assert abs(flux[500] - 10) < 40


def test_places_from_the_stack_replace_weak_candidates_only():
    def row(column, z, status):
        return dict(column=column, found_by="loop", status=status, z_loop=z, z_joint=np.nan, fwhm=7.0, n_negative=0, flags=[],
                    track=np.full(50, column), trace=None, extracted=False, decision="", note="")
    rows = [row(200.0, 40.0, "CONFIRMED"), row(303.0, 6.0, "CANDIDATE")]
    force_rows(rows, [dict(column=201.0, track=np.full(50, 201.0), fwhm=7.0), dict(column=300.0, track=np.full(50, 300.0), fwhm=6.0)])
    assert [(r["column"], r["decision"]) for r in sorted(rows, key=lambda r: r["column"])] == [(200.0, "real"), (300.0, "real")]


def test_tables_are_readable(tmp_path):
    reduced(tmp_path, 1, sources=[(400.0, 100)])
    assert len(Table.read(tmp_path / "review" / "science.0001_candidates.ecsv")) == 1


def test_a_known_object_is_not_taken_for_sky():
    """A faint object that runs along the columns is absorbed by the sky fit, unless its place is known from the stack."""
    from src.conventions import SlitGeometry
    from src.extraction.findobj_loop import find_objects_single
    x = np.arange(500)[None]
    track = 250 + 3 * np.linspace(-1, 1, 1500)
    light = 8.0 * np.exp(-0.5 * ((x - track[:, None]) / 3.0) ** 2) / (3.0 * np.sqrt(2 * np.pi))
    kept = []
    for seed in range(4):
        data = np.random.default_rng(seed).poisson(100 + light).astype(float)
        for known in ((), [(track, 7.0)]):
            fo = find_objects_single(data, np.full(data.shape, 100.0), geometry=SlitGeometry.full(data.shape), known=known)
            r = data - fo.sky.for_extraction
            level = np.r_[r[:, 200:230].ravel(), r[:, 271:300].ravel()].mean()                # as the extraction does
            kept.append((r[:, 238:263] - level).sum(axis=1).mean() / 8.0)
    kept = np.reshape(kept, (4, 2))
    assert kept[:, 0].mean() < 0.75, kept
    assert kept[:, 1].mean() == pytest.approx(1.0, abs=0.15) and kept[:, 1].std() < 0.3, kept       # photon noise alone: 0.16 each
