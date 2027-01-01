#!/usr/bin/env python3
"""The verdict of ci/test_runner.py: a run fails on a non-zero exit code, and on
FAILED! in its output even if the exit code is 0 (256 errors exit with 0)."""
import contextlib
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testcase as tc  # noqa: E402
import test_runner  # noqa: E402

PERF = ("echo 'PERF: instrs=10, cycles=20, IPC=0.500'; "
        "echo 'PERF: launches=2, busy cycles=30, each: 20 10'; ")
RUNS = [
    ("no error, exit 0", "echo 'PASSED!'", True),
    ("exit 1 without a word", "exit 1", False),
    ("error line, exit 1", "echo 'FAILED!'; exit 1", False),
    ("256 errors as exit code", "echo 'FAILED! - 256 errors'; exit 256", False),
    ("error line on stderr, exit 0", "echo 'FAILED!' >&2", False),
]


def passes(run, *args):
    # The runner judges this script by its output too, so the inner runs stay silent.
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            run(*args)
            return True
        except AssertionError:
            return False


bad = 0
for name, script, want in RUNS:
    case = tc.Spec("unittest", {"id": "verdict", "via": "script", "run": PERF + script}, None, {})
    extra = [None] * (test_runner.test_case.__code__.co_argcount - 1)
    for kind, got in (("plain", passes(test_runner.test_case, case, *extra)),
                      ("parity leg", passes(test_runner._run_one, case, 64, None))):
        ok = got == want
        bad += not ok
        print("{}: {} ({}): {}".format("ok" if ok else "WRONG", name, kind,
                                       "passes" if got else "fails"))
sys.exit(1 if bad else 0)
