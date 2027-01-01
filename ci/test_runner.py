"""The Vortex test case.

Every catalog entry becomes one `test_case` item (parametrization, markers and
the sim_build fixture live in ci/conftest.py). The body shells out to the
existing executor (blackbox.sh / make) and asserts a clean exit and no
"FAILED!" in the output, so those stay the execution primitives. See
docs/designs/continuous_integration.md.

Every failure (and every warning the build escalates to an error) is a real, red
failure — the one exception is a case carrying a `known_issue:` reason in the
catalog, which conftest turns into a tracked xfail: it still builds and runs, but
its failure is expected and does not fail CI (and an unexpected pass shows as
XPASS). Use it only for triaged, documented breakage.

A `check: model_parity` case runs the same app/args/configs on simx and rtlsim
and compares the runtime's final `PERF: instrs=…` summary and the simulator's busy
cycles over all launches: retired
instructions must match exactly (both are deterministic ISA-level executions,
so any delta is functional divergence) and cycles must agree within the case's
`tolerance` (SimX is the timing model of the RTL, not just a functional oracle).
"""

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testcase as tc  # noqa: E402

# The device-level summary vx_device_dump_perf always prints (per-core lines
# have a `coreN:` prefix and don't match). Its cycles are the largest counter of
# any SM, which stands still while that SM is idle: with several launches on
# several SMs it depends on where each launch ran, so the parity check takes the
# simulators' own busy time per launch.
_PERF_RE = re.compile(r"^PERF: instrs=(\d+), cycles=\d+, IPC=", re.M)
_BUSY_RE = re.compile(r"^PERF: launches=\d+, busy cycles=(\d+), each:([ \d]*)$", re.M)


def _run(argv, env, name):
    """Run argv and return its output. The exit code alone does not decide: it
    keeps 8 bits, so a program that returns 256 errors exits with 0."""
    rc, out = tc.execute_capture(argv, env)
    assert rc == 0, "{} failed (exit {}): {}".format(name, rc, " ".join(argv))
    assert "FAILED!" not in out, "{} printed FAILED! but exited with 0: {}".format(
        name, " ".join(argv))
    return out


def _run_one(case, xlen, driver):
    """One parity leg: run under `driver`, return (instrs, cycles, cycles of each launch)."""
    argv, env = case.run_command(xlen, driver=driver)
    out = _run(argv, env, "{} [{}]".format(case.id, driver))
    perf = _PERF_RE.findall(out)
    assert perf, "{} [{}]: no 'PERF: instrs=…, cycles=…' summary in output " \
                 "(app must call vx_device_dump_perf)".format(case.id, driver)
    busy = _BUSY_RE.findall(out)
    assert busy, "{} [{}]: no 'PERF: launches=…, busy cycles=…' line of the " \
                 "simulator".format(case.id, driver)
    cycles, each = busy[-1]
    return int(perf[-1]), int(cycles), [int(c) for c in each.split()]


def _model_parity(case, xlen):
    simx_instrs, simx_cycles, simx_each = _run_one(case, xlen, "simx")
    rtl_instrs, rtl_cycles, rtl_each = _run_one(case, xlen, "rtlsim")
    gap = abs(rtl_cycles - simx_cycles) / float(rtl_cycles)
    print("PARITY: {}: instrs simx={} rtlsim={}, cycles simx={} rtlsim={}, "
          "gap={:.2%} (tolerance {:.0%})".format(
              case.id, simx_instrs, rtl_instrs, simx_cycles, rtl_cycles,
              gap, case.tolerance))
    # Launches of opposite sign cancel in the sum, so their gaps are shown.
    if len(rtl_each) > 1 and len(rtl_each) == len(simx_each):
        print("PARITY: {}: SimX against rtlsim per launch: {}".format(case.id, " ".join(
            "{:+.1%}".format((s - r) / float(r)) for s, r in zip(simx_each, rtl_each))))
    assert len(simx_each) == len(rtl_each), "{}: {} launches on simx, {} on rtlsim".format(
        case.id, len(simx_each), len(rtl_each))
    assert simx_instrs == rtl_instrs, \
        "{}: retired-instruction mismatch (simx={}, rtlsim={}) — functional " \
        "divergence, not a timing gap".format(case.id, simx_instrs, rtl_instrs)
    assert gap <= case.tolerance, \
        "{}: cycle gap {:.2%} exceeds tolerance {:.0%} (simx={}, rtlsim={})".format(
            case.id, gap, case.tolerance, simx_cycles, rtl_cycles)


def test_case(case, sim_build):
    xlen = int(os.environ.get("VX_XLEN", "64"))
    if case.check == "model_parity":
        _model_parity(case, xlen)
        return
    argv, env = case.run_command(xlen)
    _run(argv, env, case.id)
