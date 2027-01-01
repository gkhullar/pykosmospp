# pyKOSMOS++

![Python Version](https://img.shields.io/badge/Python-3.10+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
[![Documentation Status](https://readthedocs.org/projects/pykosmospp/badge/?version=latest)](https://pykosmospp.readthedocs.io/en/latest/)

My attempts at using a Spec-Driven Development Framework with LLMs to test and augment pyKOSMOS, the spectroscopic reduction pipeline for the optical spectrograph KOSMOS at the 3.5m telescope at APO. Built upon the foundation of [**pyKOSMOS**](https://github.com/jradavenport/pykosmos) (by James Davenport, UWashington).

*Built with modern spec-driven development and LLM assistance*

---

## Overview

**pyKOSMOS++** is an AI-assisted spectroscopic reduction pipeline designed for APO-KOSMOS longslit observations. This project demonstrates modern spec-driven development practices, combining traditional astronomical data reduction techniques with LLM assistance to streamline the workflow from raw CCD images to science-ready, wavelength-calibrated 1D spectra.

**Author:** Gourav Khullar (University of Washington)
**Version:** 0.3.0 (in development)  

### Built Upon pyKOSMOS

**pyKOSMOS++** is built upon the foundation of [**pyKOSMOS**](https://github.com/jradavenport/pykosmos) by **James R. A. Davenport** (University of Washington), with key contributions from **Francisca Chabour Barra** (University of Washington), **Azalee Bostroem**, and **Erin Howard**. pyKOSMOS itself evolved from [**PyDIS**](https://github.com/StellarCartography/pydis), demonstrating a lineage of Python-based spectroscopic reduction tools.

This project extends the original pyKOSMOS with AI-assisted development, spec-driven architecture, and enhanced automation while maintaining compatibility with pyKOSMOS reference data and following established astronomical reduction standards.

**Key References:**
- **pyKOSMOS**: Davenport, J. R. A. et al. (2023). *pyKOSMOS: Longslit Spectroscopy Reduction*. [DOI:10.5281/zenodo.10152905](https://doi.org/10.5281/zenodo.10152905)
- **PyDIS**: Davenport, J. R. A. (2016). *PyDIS: Python Spectroscopy Reduction Suite*. [Zenodo](https://ui.adsabs.harvard.edu/abs/2016zndo.....58753D/abstract)
- **specreduce**: [Astropy specreduce](https://github.com/astropy/specreduce) (inherited methods from PyDIS and pyKOSMOS)

### What Makes pyKOSMOS++ Special?

**AI-Augmented Development**: Entire pipeline built using LLM assistance (Claude Sonnet and Claude Opus) following rigorous spec-driven methodology

**Spec-First Architecture**: Comprehensive specification documents drive implementation, ensuring consistency and maintainability

**End-to-End Pipeline**: From raw FITS to wavelength-calibrated 1D spectra, run on real KOSMOS data

**Transparent & Educational**: Every reduction step documented and visualized with diagnostic plots

**Tested with Artificial Sources**: Detection is measured by injecting sources of known brightness; failing tests are listed in [KNOWN_ISSUES.md](KNOWN_ISSUES.md)

---

## Key Features

- **Detector calibration**: bias, per-amplifier overscan, scattered-light pedestal, saturated-flat handling
- **Faint-object finding**: matched filters and sky modelling in one loop, tested by source injection
- **Optimal extraction**: Horne (1986) weights with cosmic rays masked (L.A.Cosmic)
- **Wavelengths per trace**: Ne+Ar+Kr arc fit, corrected with night-sky lines
- **Candidate review**: a second search lists faint sources against the detector's column structure; you decide on a web page which are real
- **Slit identification**: matches the slit to a Legacy Surveys download, your own image, or a directory of images
- **Close neighbours**: joint extraction
- **One PDF per target**: `kosmos-reduce sheets` shows each object with its spectra, sky image and slit, magnitudes, colours and its public DESI spectrum
- **Repeated exposures** (experimental until 1.0): `kosmos-reduce stack` aligns, searches and reviews them together

Not included: flux calibration. Four set-ups are supported: red 2.0-low and 2.10-ctr, blue 2.05-high unbinned and 2×2. See [What Is New](https://pykosmospp.readthedocs.io/en/latest/changelog.html).

---

## Quick Start

### Installation

**Requirements:** Python ≥ 3.10

```bash
# Clone repository
git clone https://github.com/gkhullar/pykosmospp.git
cd pykosmospp

# Install package
pip install -e .

# Or with development dependencies
pip install -e ".[dev,docs]"
```

**Recommended: Conda Environment**

```bash
conda create -n pykosmospp python=3.10
conda activate pykosmospp
conda install -c conda-forge astropy scipy numpy matplotlib
pip install -e .
```

### Basic Usage

**1. Organize your data**

```
data/
├── biases/     # ≥3
├── flats/      # ≥1
├── arcs/       # ≥1 (Ne+Ar+Kr)
└── science/    # ≥1
```

**2. Reduce, identify the traces, and review faint candidates**

```bash
kosmos-reduce data/ --output-dir reduced/
kosmos-reduce identify reduced/ --frame science.0001 --image-source legacy    # or --image my_frames/
# open reduced/review/index.html, mark the candidates, save, then:
kosmos-reduce apply reduced/ --decisions ~/Downloads
```

**3. Read a spectrum**

```python
from astropy.table import Table
t = Table.read("reduced/spectra_1d/science.0001_x0917.fits")   # wavelength, flux, error, sky, ...
```

```
reduced/
├── calibrations/          # Master bias, flat response
├── reduced_2d/            # Sky-subtracted 2D frames, candidate tables
├── spectra_1d/            # One wavelength-calibrated spectrum per object
└── diagnostic_plots/      # QA figures
```

---

## Documentation

### Complete Documentation

**Read the Docs**: [pykosmospp.readthedocs.io](https://pykosmospp.readthedocs.io/)

#### User Guides

- **[CLI Reference](https://pykosmospp.readthedocs.io/en/latest/user_guide/cli.html)**: Complete command-line interface documentation
- **[Python API](https://pykosmospp.readthedocs.io/en/latest/user_guide/python_api.html)**: Programmatic usage with examples
- **[Configuration](https://pykosmospp.readthedocs.io/en/latest/user_guide/configuration.html)**: Parameter reference for all pipeline stages
- **[Output Products](https://pykosmospp.readthedocs.io/en/latest/user_guide/output_products.html)**: FITS format specifications

#### Getting Started

- **[Installation](https://pykosmospp.readthedocs.io/en/latest/installation.html)**: Detailed setup for all platforms
- **[Quick Start](https://pykosmospp.readthedocs.io/en/latest/quickstart.html)**: 5-minute first reduction
- **[Tutorial Notebook](examples/tutorial.ipynb)**: Interactive 8-section walkthrough

#### API Reference

- **[Calibration Module](https://pykosmospp.readthedocs.io/en/latest/api/calibration.html)**: Detector calibration, cosmic ray detection
- **[Wavelength Module](https://pykosmospp.readthedocs.io/en/latest/api/wavelength.html)**: Arc line detection and fitting
- **[Extraction Module](https://pykosmospp.readthedocs.io/en/latest/api/extraction.html)**: Trace detection and optimal extraction
- **[Quality Module](https://pykosmospp.readthedocs.io/en/latest/api/quality.html)**: Slit identification, figures, metrics

#### Algorithms

- **[Trace Detection](https://pykosmospp.readthedocs.io/en/latest/algorithms/trace_detection.html)**: Object finding and sky subtraction
- **[Wavelength Fitting](https://pykosmospp.readthedocs.io/en/latest/algorithms/wavelength_fitting.html)**: Arc and sky-line calibration
- **[Optimal Extraction](https://pykosmospp.readthedocs.io/en/latest/algorithms/optimal_extraction.html)**: Horne 1986 algorithm
- **[Cosmic Ray Detection](https://pykosmospp.readthedocs.io/en/latest/algorithms/cosmic_ray_detection.html)**: L.A.Cosmic method
- **[Slit Identification](https://pykosmospp.readthedocs.io/en/latest/algorithms/slit_identification.html)**: Matching traces to sky images

#### Support

- **[Troubleshooting](https://pykosmospp.readthedocs.io/en/latest/troubleshooting.html)**: Common errors and solutions
- **[Contributing](https://pykosmospp.readthedocs.io/en/latest/contributing.html)**: Developer guide and workflow


### Tutorial Notebook

Launch the interactive Jupyter tutorial (written for v0.2; it calls the older step-by-step functions):

```bash
jupyter notebook examples/tutorial.ipynb
```

**Tutorial covers:**
1. Introduction & Setup
2. Data Exploration (FITS inspection, visualization)
3. Calibration Creation (master bias/flat)
4. Wavelength Calibration (arc lines, polynomial fitting)
5. Trace Detection & Extraction (cross-correlation, optimal extraction)
6. Quality Assessment (metrics, grading)
7. Advanced Parameters (sensitivity tuning, custom configs)
8. Batch Processing (automated pipeline, summary stats)

**Estimated time:** 15-20 minutes

---

## Project Structure

```
pykosmospp/
├── src/
│   ├── calibration/       # Bias, flat, cosmic ray modules
│   ├── wavelength/        # Arc line detection, fitting
│   ├── extraction/        # Trace detection, optimal extraction
│   ├── quality/           # Slit identification, figures, metrics
│   ├── validation/        # Source injection and recovery
│   ├── io/                # FITS I/O, configuration
│   ├── pipeline.py        # Main pipeline orchestration
│   └── models.py          # Data models (frames, spectra)
├── tests/                 # Unit tests (pytest)
├── examples/
│   ├── tutorial.ipynb     # Interactive tutorial
│   └── data/              # Example FITS data (user-provided)
├── docs/                  # Sphinx documentation
├── specs/                 # Specification documents
│   └── 001-galaxy-spec-pipeline/
│       ├── spec.md        # Feature requirements
│       ├── plan.md        # Technical architecture
│       ├── tasks.md       # Implementation tasks
│       └── research.md    # Algorithm research
├── config/                # YAML configuration files
├── resources/             # Reference data (linelists, etc.)
└── pyproject.toml         # Package metadata
```

---

## Scientific Background

### APO-KOSMOS Spectrograph

**KOSMOS** (Kitt Peak Ohio State Multi-Object Spectrograph) is a longslit imaging spectrograph on the Apache Point Observatory (APO) 3.5m telescope.

**Key Specifications:**
- **Wavelength Range**: 3700–10,000 Å
- **Dispersion**: ~1.0 Å/pixel (typical)
- **Slit Width**: 1.0–2.0 arcsec
- **CCD**: 2048×4096 pixels
- **Primary Use Cases**: Galaxy spectroscopy, stellar classification, emission-line objects

### Reduction Workflow

1. **Calibrate**: bias, overscan, pedestal, flat, gain
2. **Mask cosmic rays**
3. **Find objects and model the sky**, iterating
4. **Extract** with optimal weights
5. **Calibrate wavelengths** along each trace; typical residuals 0.02–0.06 Å (arc) and 0.11–0.14 Å (sky lines)
6. **Identify** each trace on a sky image
7. **Review** the faint candidates, and reduce again with your decisions

What is better than pyKOSMOS, and what is not: [Comparison with pyKOSMOS](https://pykosmospp.readthedocs.io/en/latest/comparison.html)

---

## Testing

```bash
pytest tests/
```

Tests are never skipped or marked as expected failures. Currently 198 of 238 pass, 34 fail and 6 cannot run. The failures are older tests of v0.2 functions; each is listed in [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

---

## Spec-Driven Development

New to the idea? Read the [primer on spec-driven development](docs/source/spec_driven_development.rst), which uses this pipeline as the example, including what went wrong.

The workflow and templates come from [GitHub Spec Kit](https://github.com/github/spec-kit) (version 0.0.90, December 2025).

### Specification Documents

Each feature has its own folder in `specs/`. For the main pipeline, `specs/001-galaxy-spec-pipeline/`:

1. **[spec.md](specs/001-galaxy-spec-pipeline/spec.md)**: Feature requirements, success criteria, constraints
2. **[plan.md](specs/001-galaxy-spec-pipeline/plan.md)**: Technical architecture, tech stack, algorithms
3. **[tasks.md](specs/001-galaxy-spec-pipeline/tasks.md)**: 174 granular implementation tasks
4. **[research.md](specs/001-galaxy-spec-pipeline/research.md)**: Algorithm research, citations

### Development Principles

From [`.specify/memory/constitution.md`](.specify/memory/constitution.md):

1. **Physics-Validated Packages**: Use established astronomy packages; custom algorithms need a written justification
2. **Spectroscopy Standards Alignment**: Follow pyKOSMOS and PypeIt terminology, and check their latest releases before planning a feature
3. **Data Provenance & Reproducibility**: Record inputs, parameters and versions with every product
4. **Modular Pipeline Architecture**: Independent, testable stages that share one set of measured detector conventions
5. **Scientific Validation**: Test the physics; anything that detects or extracts sources is tested by injection and recovery
6. **Learning Resources**: Consult the reference notebooks and papers before implementing
7. **No Skipped Tests**: A test passes or visibly fails; no release until all pass

### AI-Assisted Development

**Built with Claude Sonnet 4.5 (v0.1–0.2) and Claude Opus 5.6 (v0.3)**, demonstrating:
- LLMs can accelerate scientific software development
- Spec-driven approach maintains rigor despite AI assistance
- Comprehensive testing catches LLM errors
- Human oversight ensures scientific validity

---

## Contributing

Contributions welcome! Please follow the spec-driven workflow:

1. **Read the Constitution**: [`.specify/memory/constitution.md`](.specify/memory/constitution.md)
2. **Check Existing Specs**: Review `specs/001-galaxy-spec-pipeline/`
3. **Propose Changes**: Open an issue describing the feature/fix
4. **Write Specs First**: Update `spec.md`, `plan.md`, `tasks.md`
5. **Implement with Tests**: Follow TDD practices
6. **Document**: Update docstrings and user guides
7. **Submit PR**: Include spec changes and test evidence

### Development Setup

```bash
# Clone repo
git clone https://github.com/gkhullar/pykosmospp.git
cd pykosmospp

# Create development environment
conda create -n pykosmospp-dev python=3.10
conda activate pykosmospp-dev

# Install with dev dependencies
pip install -e ".[dev,docs]"

# Run tests
pytest tests/ -v

# Build docs
cd docs && make html
```

---

## Citation

If you use pyKOSMOS++ in your research, please cite:

```bibtex
@software{pykosmospp,
  author       = {Gourav Khullar},
  title        = {pyKOSMOS++: AI-Assisted Spectroscopic Reduction Pipeline},
  year         = {2025},
  version      = {0.3.0.dev0},
  url          = {https://github.com/gkhullar/pykosmospp}
}
```

**Please also cite the original pyKOSMOS:**

```bibtex
@software{pykosmos,
  author       = {James R. A. Davenport and
                  Francisca Chabour Barra and
                  Azalee Bostroem and
                  Erin Howard},
  title        = {pyKOSMOS: An easy to use reduction package for 
                  one-dimensional longslit spectroscopy},
  year         = {2023},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.10152905},
  url          = {https://github.com/jradavenport/pykosmos}
}
```

**And PyDIS (predecessor to pyKOSMOS):**

```bibtex
@software{pydis,
  author       = {James R. A. Davenport},
  title        = {PyDIS: Python Longslit Spectroscopy Reduction Suite},
  year         = {2016},
  publisher    = {Zenodo},
  url          = {https://ui.adsabs.harvard.edu/abs/2016zndo.....58753D/abstract}
}
```
**Key References:**

- **Optimal Extraction**: Horne, K. 1986, PASP, 98, 609
- **Cosmic Ray Rejection**: van Dokkum, P. G. 2001, PASP, 113, 1420
- **Wavelength Calibration**: BIC model selection (Schwarz 1978)

---

## License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2025 Gourav Khullar

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
```

---

## Support & Contact

- **Issues**: [GitHub Issues](https://github.com/gkhullar/pykosmospp/issues)
- **Discussions**: [GitHub Discussions](https://github.com/gkhullar/pykosmospp/discussions)
- **Documentation**: [Read the Docs](https://pykosmospp.readthedocs.io/)
- **Author**: Gourav Khullar

---

## Roadmap

### Version 0.6.0
- [x] Pipeline rebuilt: raw frames to 1D spectra on real data
- [x] Faint-object finding tested by source injection
- [x] Slit identification on survey images or your own
- [x] Joint search for faint sources, with human review
- [x] Blue grism, centre slit, 2×2 binning
- [x] One PDF per target with sky image, colours and DESI spectra

### Planned
- [ ] Version 1.0: repeated and dithered exposures (`kosmos-reduce stack` is experimental)
- [ ] Other dispersers and slit positions
- [ ] Flux calibration using standard stars
- [ ] Multi-object slit support
- [ ] Performance optimization (parallel processing)
- [ ] CLI with rich terminal UI
- [ ] Web-based dashboard for quality monitoring
- [ ] Integration with observatory data archives
- [ ] Machine learning trace detection
- [ ] Automated bad pixel masking
