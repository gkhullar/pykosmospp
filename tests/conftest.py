"""
Test-suite policy hooks.

Constitution v1.2.0, Principle VII (No Skipped Tests): a test either runs and
passes, or runs and fails visibly. This module enforces that rule:

* collection fails if any test carries a skip / skipif / xfail marker;
* any runtime skip (pytest.skip, pytest.importorskip, skip raised by a fixture)
  or xfail outcome is reported as a FAILURE.

Do not weaken these hooks. Expensive validation belongs in a CLI command
(e.g. ``kosmos-reduce injection-test --grid full``), not in a skipped test.
"""

import pytest

FORBIDDEN_MARKERS = ("skip", "skipif", "xfail")


def pytest_collection_modifyitems(config, items):
    offenders = []
    for item in items:
        for name in FORBIDDEN_MARKERS:
            if item.get_closest_marker(name) is not None:
                offenders.append(f"{item.nodeid} [@pytest.mark.{name}]")
    if offenders:
        raise pytest.UsageError(
            "Constitution VII forbids skip/skipif/xfail markers. Offending tests:\n  "
            + "\n  ".join(offenders)
        )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.skipped or hasattr(report, "wasxfail"):
        reason = getattr(report, "wasxfail", None) or str(report.longrepr)
        report.outcome = "failed"
        if hasattr(report, "wasxfail"):
            del report.wasxfail
        report.longrepr = (
            f"Constitution VII: test was skipped/xfailed at runtime, which counts as a failure.\n"
            f"Reason given: {reason}"
        )
