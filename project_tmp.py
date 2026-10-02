"""Keep this project's temporary files on the project's own drive.

The owner runs the project from an external NVMe and does not want it
writing to the Mac's internal disk. Left to themselves the tests wrote to
$TMPDIR (internal): ~600 MB of simulated I/Q per test_live run, and by
2026-10-02 ~20 GB of forgotten runs had pushed the internal disk under the
GUI's 5 GB raw-recording cutoff -- which then failed test_live itself.

use() points `tempfile` (and $TMPDIR, so child processes follow) at a fresh
per-run folder under the repo's `.tmp/` (git-ignored); cleanup() removes it.
Tests call cleanup() only when they pass, so a failing run stays inspectable.
"""
import os
import shutil
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".tmp")
_run_dir = None


def use(label="run"):
    """Send this process's (and its children's) temp files to .tmp/<label>-*."""
    global _run_dir
    os.makedirs(ROOT, exist_ok=True)
    _run_dir = tempfile.mkdtemp(prefix=f"{label}-", dir=ROOT)
    tempfile.tempdir = _run_dir
    os.environ["TMPDIR"] = _run_dir
    return _run_dir


def cleanup():
    """Remove this run's temp folder (call on success)."""
    global _run_dir
    if _run_dir and os.path.isdir(_run_dir):
        shutil.rmtree(_run_dir, ignore_errors=True)
    _run_dir = None
