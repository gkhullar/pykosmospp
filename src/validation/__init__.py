"""
Injection-recovery framework for 002 faint trace detection (User Story 1).

Constitution v1.2.0 Principle V: every detection feature is validated by
injecting synthetic sources with known S/N_opt into synthetic or real KOSMOS
frames and measuring recovery.

Modules
-------
injection : synthetic KOSMOS frames, source models, injection into real frames.
recovery  : matching detections to injections, completeness tables, grids.
"""

from .injection import (  # noqa: F401
    FrameSpec,
    InjectedFrame,
    SourceSpec,
    inject,
    inject_into_real,
    load_real_frame,
    load_sky_template,
    make_blank_frame,
    make_injected_frame,
    scale_to_snr,
    source_model,
)
