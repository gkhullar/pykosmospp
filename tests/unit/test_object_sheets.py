"""Pages per object: which spectra, where on the sky, what is claimed (008)."""
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from src.quality import object_sheets as os_
from src.quality import slit_identify as si
from src.quality.field_image import FieldImage

RA, DEC, PA = 150.0, 30.0, 75.0


def solution(**kw):
    return si.SlitSolution(**{**dict(pa=PA, offset=0.0, scale=0.259, direction=1, s_ref=0.0, col_ref=1000.0, correlation=0.9, runner_up=0.3, ra0=RA,
                                     dec0=DEC, col_min=450, col_max=1680), **kw})


def table(column, mag, snr, exptime=900.0):
    w = np.linspace(9020, 4960, 3900)
    flux = np.full(w.size, exptime * 10 ** (-0.4 * (mag - si.LIGHT_BANDS["red"][3])))
    return Table(dict(wavelength=w, flux=flux, error=flux / snr, good=np.ones(w.size, bool)),
                 meta=dict(TRCX=column, MEDSNR=snr, EXPTIME=exptime))


def field(objects):
    """Image with point sources: (detector column, r magnitude)."""
    n, pix = 1400, 0.262
    y, x = np.indices((n, n))
    image = np.zeros((n, n))
    for column, mag in objects:
        e, north = solution().offsets(column)
        r2 = (x - ((n - 1) / 2 - e / pix)) ** 2 + (y - ((n - 1) / 2 + north / pix)) ** 2
        image += 10 ** (0.4 * (22.5 - mag)) * np.exp(-r2 / 8) / (8 * np.pi)
    return FieldImage(np.array([image * 0.5, image, image * 2]), ["g", "r", "z"], RA, DEC, 0.02, [22.5] * 3, "test")


@pytest.fixture
def reduction(tmp_path, monkeypatch):
    """Two frames of one target, the second moved by 40 columns, and one frame of another target."""
    for d in ("reduced_2d", "spectra_1d", "review"):
        (tmp_path / d).mkdir()
    pages = {"science.0001": ("TARGET_A", 0.0), "science.0002": ("TARGET_A", 40.0), "science.0003": ("TARGET B", 0.0)}
    for name, (target, shift) in pages.items():
        head = fits.Header(dict(OBJNAME=target, FIELDRA="10:00:00.0", FIELDDEC="30:00:00.0", SLITPA=PA, SETUP="red 2.0-low 1x1", BINX=1, BINY=1))
        fits.PrimaryHDU(header=head).writeto(tmp_path / "reduced_2d" / f"{name}_skysub.fits")
        for column, mag, snr in ((900 + shift, 18.0, 30.0), (1100 + shift, 20.0, 8.0)):
            table(column, mag, snr).write(tmp_path / "spectra_1d" / f"{name}_x{column:04.0f}.fits")
        listed = Table(dict(column=[900.0]))
        listed.meta["slit"] = {k: v for k, v in vars(solution(col_ref=1000.0 + shift)).items()}
        listed.write(tmp_path / "review" / f"{name}_candidates.ecsv")
    monkeypatch.setattr("src.quality.field_image.load_field_image", lambda *a: field([(900, 18.0), (1100, 20.0)]))
    return tmp_path


def test_frames_are_grouped_by_target(reduction):
    assert os_.targets(reduction) == {"TARGET_A": ["science.0001", "science.0002"], "TARGETB": ["science.0003"]}


def test_same_object_of_two_frames_is_one_entry(reduction):
    spectra = [s for f in ("science.0001", "science.0002") for s in os_.frame_spectra(reduction, f, {})]
    assert [s.place for s in spectra] == ["secure"] * 4 and max(abs(s.excess) for s in spectra) < 0.4
    objects = os_.join(spectra)
    assert [[s.column for s in o.spectra] for o in objects] in ([[900, 940], [1100, 1140]], [[940, 900], [1140, 1100]])


def test_marks_of_the_observer(reduction):
    from src.extraction.review import decisions_path, write_decisions
    write_decisions(decisions_path(reduction, "science.0001"), [dict(column=901.0, decision="real", note=""), dict(column=1100.0, decision="not_real", note="")])
    spectra = os_.frame_spectra(reduction, "science.0001", {})
    assert [(s.column, s.marked) for s in spectra] == [(900.0, True)]


def test_wrong_placement_claims_nothing(reduction, monkeypatch):
    """The stored place has no light at the brightest spectrum, and a new match is no better."""
    monkeypatch.setattr("src.quality.field_image.load_field_image", lambda *a: field([(1400, 18.0)]))
    monkeypatch.setattr(os_, "match_frame", lambda *a, **k: solution())
    spectra = os_.frame_spectra(reduction, "science.0001", {})
    assert {s.place for s in spectra} == {"refused"}
    asked = []
    monkeypatch.setattr(os_, "source_through_slit", lambda *a: asked.append(a))
    objects = [os_.describe(o, {}, reduction) for o in os_.join(spectra)]
    assert len(objects) == 2 and not asked and all(not o.magnitudes and o.desi is None for o in objects)


def test_wrong_stored_placement_is_matched_again(reduction, monkeypatch):
    listed = Table.read(reduction / "review" / "science.0001_candidates.ecsv")
    listed.meta["slit"]["s_ref"] = 60.0
    listed.write(reduction / "review" / "science.0001_candidates.ecsv", overwrite=True)
    monkeypatch.setattr(os_, "match_frame", lambda *a, **k: solution())
    spectra = os_.frame_spectra(reduction, "science.0001", {})
    assert spectra[0].place == "secure" and spectra[0].solution.s_ref == 0.0


def test_weak_bump_without_sky_light_gets_a_note_and_no_identity(reduction):
    table(1400.0, 21.0, 1.5).write(reduction / "spectra_1d" / "science.0001_x1400.fits")
    o = [os_.describe(o, {}, reduction) for o in os_.join(os_.frame_spectra(reduction, "science.0001", {}))][-1]
    assert o.spectra[0].column == 1400 and "More light" in o.notes[0] and not o.magnitudes


def test_inset_shows_image_and_spectrum_colour():
    o = os_.SkyObject([], magnitudes=dict(g=20.5, r=19.0, z=18.25, i=np.nan), colors={"r-z": (0.8, 0.16), "r-i": (0.3, 0.1)})
    assert os_.inset_text(o) == ["$r = 19.00$", r"$r-z = 0.75$; spectrum $0.80 \pm 0.16$", "$g-r = 1.50$", r"$r-i$: spectrum $0.30 \pm 0.10$"]


def test_pdf_and_table_with_desi(reduction, monkeypatch):
    """One page per object; the DESI spectrum goes to the matching object only. No network."""
    e, n = solution().sky(np.array([900.0]))
    cat = Table(dict(ra=e, dec=n, flux_r=[63.0], g=[18.9], r=[18.0], i=[np.nan], z=[17.3]), meta=dict(LAYER="ls-dr9"))
    desi = Table(dict(ra=e, dec=n, targetid=[42], spectype=["GALAXY"], z=[0.3], zwarn=[0], release=["dr1"]))
    w = np.arange(3600, 9800, 0.8)
    found = Table(dict(wavelength=w, flux=np.ones(w.size), error=np.full(w.size, 0.1)), meta=dict(RELEASE="dr1", TARGETID="42", SPECTYPE="GALAXY", Z=0.3, ZWARN=0))
    monkeypatch.setattr(os_, "photometry", lambda *a: cat)
    monkeypatch.setattr(os_, "desi_targets", lambda *a: desi)
    monkeypatch.setattr(os_, "desi_spectrum", lambda *a: found)
    pdf = os_.write_sheets(reduction, "TARGET_A", ["science.0001", "science.0002"], dict(identify=dict(image_source="legacy")))
    assert pdf == reduction / "sheets" / "TARGET_A.pdf" and pdf.read_bytes().count(b"/Type /Page\n") + pdf.read_bytes().count(b"/Type /Page ") == 2
    t = Table.read(pdf.with_suffix(".ecsv"))
    assert list(t["desi_targetid"].filled("") if hasattr(t["desi_targetid"], "filled") else t["desi_targetid"]) == ["42", ""]
    assert t["r"][0] == 18.0 and t["magnitudes"][0] == "ls-dr9" and t["frames"][0].count("science") == 2


def test_no_network_unless_the_observer_chose_it(reduction, monkeypatch):
    def refuse(*a):
        raise AssertionError("asked a survey")
    monkeypatch.setattr(os_, "photometry", refuse)
    monkeypatch.setattr(os_, "desi_targets", refuse)
    assert os_.write_sheets(reduction, "TARGETB", ["science.0003"], dict(identify=dict(image_source="file"))).exists()


def test_survey_failure_does_not_stop_the_sheet(reduction, monkeypatch):
    def fail(*a):
        raise OSError("no network")
    monkeypatch.setattr(os_, "photometry", fail)
    monkeypatch.setattr(os_, "desi_targets", fail)
    assert os_.write_sheets(reduction, "TARGETB", ["science.0003"], dict(identify=dict(image_source="legacy"))).exists()


def test_review_page_checks_the_light_too(reduction):
    from src.quality.review_page import _light_fits
    head = dict(SETUP="red 2.0-low 1x1")
    assert _light_fits(reduction, "science.0001", solution(), field([(900, 18.0), (1100, 20.0)]), head)
    assert not _light_fits(reduction, "science.0001", solution(), field([(1400, 18.0)]), head)
    assert _light_fits(reduction, "science.0099", solution(), field([(1400, 18.0)]), head)         # nothing extracted yet
