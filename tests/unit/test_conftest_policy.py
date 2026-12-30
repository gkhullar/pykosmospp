"""Self-test for the no-skip policy hooks in tests/conftest.py (constitution VII)."""

import subprocess
import sys
import textwrap
from pathlib import Path

CONFTEST = Path(__file__).resolve().parents[1] / "conftest.py"


def _run(tmp_path, body):
    (tmp_path / "conftest.py").write_text(CONFTEST.read_text())
    (tmp_path / "test_policy_case.py").write_text(textwrap.dedent(body))
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path)],
        capture_output=True, text=True, cwd=tmp_path,
    )
    return proc.returncode, proc.stdout + proc.stderr


def test_skip_marker_is_a_collection_error(tmp_path):
    code, out = _run(tmp_path, """
        import pytest
        @pytest.mark.skip(reason="no")
        def test_a():
            assert True
    """)
    assert code != 0
    assert "Constitution VII" in out


def test_runtime_skip_is_a_failure(tmp_path):
    code, out = _run(tmp_path, """
        import pytest
        def test_a():
            pytest.skip("hidden")
    """)
    assert code != 0
    assert "1 failed" in out


def test_passing_test_still_passes(tmp_path):
    code, out = _run(tmp_path, """
        def test_a():
            assert True
    """)
    assert code == 0, out
