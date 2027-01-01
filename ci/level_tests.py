#!/usr/bin/env python3
"""Whole-GPU tests of the memory levels: bytes and steady rates, on SimX and on the RTL.

  level_tests.py list                  the tests, what each loads and the rate it should reach
  level_tests.py run [TEST ...]        builds both models in the current build directory, runs the
                                       tests on both and prints one table; exit code 1 on a failure
                                       that is not marked with the package that owns it, that is
                                       worse than its mark was recorded at, or on a test that did
                                       not run. --merge leaves out the daily ones. The results of
                                       an earlier run in --out are removed first. The design is
                                       SHAPE below, or CONFIGS from the environment
  level_tests.py report DIR            the table again from the files of a run
  level_tests.py propose DIR           what a run gives for the recorded rates (RECORDED below), on
                                       standard output; a person decides whether it goes into the file
  level_tests.py counters FILE LOG     the counters against hand counts: FILE is the TRAFFIC_STATS
                                       file and LOG the output of tests/regression/traffic

A test passes when both models carry the same bytes at every level (1 %), at the same steady rates
(5 %), and each of them reaches 95 % of the rate that the widths and counts of the design allow.
Beside that, a run is compared with the recorded one of the same design, if there is one: bytes 1 %,
rates not more than 2 % lower, latencies not more than 2 % higher.
What one of the two models cannot count is "not compared", which is not a pass. A program that ends no
launch is "NOT RUN": it has shown nothing, so no mark applies to it and it is counted apart. H100 values are
printed for orientation, never judged.
"""
import argparse
import concurrent.futures
import hashlib
import os
import re
import subprocess
import sys
import time
import typing

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "hw", "scripts"))
import traffic_stats as ts  # noqa: E402

SECTOR = 32
ANY = None   # moves with the timing (polls) or with the level's own choice; printed, not judged


def hand_counts(phase, size, shape):
    """What `size` bytes of 4 bytes per lane cost at each level: {(level, client, class): value or
    {field: value}}. Derived from the program and the design's rules, not from either model.
    A level that is not named must see nothing."""
    parts = shape["NUM_PARTITIONS"]
    away = size * (parts - 1) // parts                      # equal shares per home partition
    one = size * SECTOR // (shape["NUM_THREADS"] * 4)       # one sector of every row
    quarter = size // 4                                     # one byte of every word
    if phase == "lds":
        return {("sm_mem", "lsu", "read"): size}
    if phase == "sts":
        return {("sm_mem", "lsu", "write"): size}
    if phase == "lds_atomic":
        return {("sm_mem", "lsu", "atomic"): size}
    if phase == "load":
        return {("l1", "lsu", "read"): size, ("sm_mem", "l1", "read"): size, ("sm_mem", "l1_fill", "write"): size,
                ("sm_port", "l1", "read"): {"bytes": size, "other": away},
                ("l2", "sm", "read"): {"bytes": size, "other": away}, ("dram", "l2", "read"): size}
    if phase == "load_sector":
        return {("l1", "lsu", "read"): one, ("sm_mem", "l1", "read"): one, ("sm_mem", "l1_fill", "write"): one,
                ("sm_port", "l1", "read"): one, ("l2", "sm", "read"): one, ("dram", "l2", "read"): ANY}
    if phase == "store":
        return {("l1", "lsu", "write"): size, ("sm_mem", "l1", "write"): size,
                ("sm_port", "l1", "write"): {"bytes": size, "wire": size, "other": away},
                ("l2", "sm", "write"): {"bytes": size, "wire": size, "other": away}, ("dram", "l2", "write"): size}
    if phase == "store_byte":
        # every sector is partial: its flit, and one for the mask of each line
        lines = size // 128
        return {("l1", "lsu", "write"): quarter, ("sm_mem", "l1", "write"): quarter,
                ("sm_port", "l1", "write"): {"bytes": quarter, "wire": size + lines * SECTOR},
                ("l2", "sm", "write"): {"bytes": quarter, "wire": size},
                ("dram", "l2", "read"): ANY, ("dram", "l2", "write"): ANY}
    if phase == "atomic":
        return {("l1", "lsu", "atomic"): size, ("sm_port", "l1", "atomic"): {"bytes": size, "other": away},
                ("l2", "sm", "atomic"): {"bytes": size, "other": away},
                ("dram", "l2", "read"): size, ("dram", "l2", "write"): size}
    if phase == "sm2sm":
        return {("sm2sm", "request", "write"): size, ("sm_mem", "sm2sm", "write"): size}
    if phase == "copy":
        return {("sm_port", "tma", "read"): {"bytes": size, "other": away}, ("sm_mem", "tma", "write"): size,
                ("l2", "sm", "read"): {"bytes": size, "other": away}, ("dram", "l2", "read"): size,
                ("sm_mem", "tma", "atomic"): size // 4096 * 8,   # each copy of 4 KB reports to the barrier once
                ("sm_mem", "lsu", "atomic"): ANY, ("sm_mem", "lsu", "read"): ANY, ("sm_mem", "lsu", "write"): ANY}
    if phase == "multicast":
        # one read for the two SMs of a cluster; the peer's half crosses the network between the SMs and
        # goes into its memory by the port of the peer's own copy engine. For each 8 KB the peer tells
        # the issuing SM that the place is free. Whether two warps that miss on the arguments make one
        # request or two varies.
        return {("sm_port", "tma", "read"): {"bytes": size // 2, "other": away // 2},
                ("sm_mem", "tma", "write"): size, ("sm2sm", "tma", "write"): size // 2,
                ("sm2sm", "request", "atomic"): size // 2 // 8192 * 8,
                ("dram", "l2", "read"): size // 2, ("sm_mem", "tma", "atomic"): size // 2 // 4096 * 8,
                ("l2", "sm", "read"): ANY, ("sm_port", "l1", "read"): ANY, ("sm_mem", "l1_fill", "write"): ANY,
                ("sm_mem", "sm2sm", "atomic"): ANY,
                ("sm_mem", "lsu", "atomic"): ANY, ("sm_mem", "lsu", "read"): ANY, ("sm_mem", "lsu", "write"): ANY}
    if phase == "reread":
        return {("l1", "lsu", "read"): 2 * size, ("l1", "lsu", "write"): size // 2,
                ("sm_mem", "l1", "read"): 2 * size, ("sm_mem", "l1_fill", "write"): 2 * size,
                ("sm_mem", "l1", "write"): size // 2,
                ("sm_port", "l1", "read"): {"bytes": 2 * size, "other": 2 * away},
                ("sm_port", "l1", "write"): size // 2,
                ("l2", "sm", "read"): {"bytes": 2 * size, "other": 2 * away}, ("l2", "sm", "write"): size // 2,
                ("dram", "l2", "read"): size, ("dram", "l2", "write"): size // 2,
                # the second pass hits every line of the others, half of them are written afterwards
                "shadow": {"bytes": 2 * away, "hit_bytes": away, "ro_bytes": away // 2, "written_bytes": away // 2}}
    sys.exit(f"no hand count for phase '{phase}'")


def check_counters(path, log):
    run = ts.Run(path)
    phases = [l.split() for l in open(log, errors="replace") if l.startswith("TRAFFIC ")]
    if not phases:
        sys.exit("not compared: the program reported no phase")
    good, bad, rows = 0, 0, []
    for _, phase, _, a, b, _, _, _, size, *_ in phases:
        want = hand_counts(phase, int(size), run.shape)
        shadow = want.pop("shadow", None)
        ca, cb = run.cells(int(a)), run.cells(int(b))
        for key in sorted(set(want) | set(ca) | set(cb), key=ts.order):
            level, client, cls = key
            if level not in run.levels:
                sys.exit(f"not compared: this build has no counters at {level}")
            if cls == "other":
                continue
            x, y = ca.get(key, ts.Cell()), cb.get(key, ts.Cell())
            expect = want.get(key, 0)
            if not isinstance(expect, dict):
                expect = {"bytes": expect}
            for field, value in expect.items():
                got = getattr(y, field) - getattr(x, field)
                if value is ANY:
                    rows.append([phase, *key, field, got, "-", ""])
                elif got == value:
                    good += value != 0
                else:
                    bad += 1
                    rows.append([phase, *key, field, got, value, "WRONG"])
        if shadow is not None and run.shadow:
            fields = ("reads", "bytes", "hits", "hit_bytes", "ro_hits", "ro_bytes", "written_hits", "written_bytes")
            for field, value in shadow.items():
                i = 2 + fields.index(field)
                got = sum((1 if r[0] == int(b) else -1) * r[i] for r in run.shadow if r[0] in (int(a), int(b)))
                if got == value:
                    good += 1
                else:
                    bad += 1
                    rows.append([phase, "shadow tags", "", "", field, got, value, "WRONG"])
    if rows:
        ts.table(["phase", "level", "client", "class", "", "counted", "by hand", ""], rows, 5)
    print(f"counters: {good} values as counted by hand, {bad} wrong")
    return 1 if bad else 0


# ---- the tests ----

# The smallest GPU with more than one of everything between an SM and the DRAM: 2 CPCs with 2 SMs
# each, one memory partition with 2 LTCs of 2 slices. None of ci/preset.py fits: the crossbars refuse
# two partitions, and the preset with one has 16 SMs.
SHAPE = " ".join("-DVX_CFG_" + s for s in """
    NUM_THREADS=32 NUM_WARPS=16 ISSUE_WIDTH=4 LMEM_LOG_SIZE=18 NUM_BARRIERS=16
    EXT_A_ENABLE EXT_ZACAS_ENABLE EXT_FPAMO_ENABLE EXT_DXA_ENABLE
    CPCS_PER_GPC=2 SMS_PER_TPC=2 NOC_XBAR_ENABLE
    L2_ENABLE LTCS_PER_MP=2 SLICES_PER_LTC=2 L2_SIZE=2097152""".split())

# The address hashes, one of each kind that SHAPE leaves plain or takes from the H100.
HASHES = " ".join("-DVX_CFG_HASH_%s=1" % p for p in "HOME SLICE L2_SET L1_SET DRAM_BANK".split())

BYTES_LIMIT = 1.0    # percent, SimX against RTL, per level, client and class
RATE_LIMIT = 5.0     # percent, SimX against RTL
REACH = 95.0         # percent of what the design allows
SHARE = 90.0         # percent that the least served warp of an SM gets of what the best served gets
RECORDED_LIMIT = 2.0 # percent, against the recorded run of the same model, and against the value of a mark

# Tab separated: design, test, model, level, client, class, bytes, rate. A number that the program
# prints is a line of level "value" with its name as client.
RECORDED = os.path.join(os.path.dirname(os.path.realpath(__file__)), "level_rates.tsv")


def capacity(shape):
    """Bytes per SM cycle that each level can carry, from the widths and counts of the design."""
    sms, f = shape["NUM_SMS"], shape["SM_CLOCK_MHZ"]
    cap = {
        "sm_mem": sms * shape["SM_DATAPATH_BYTES"],
        "sm_out": sms * shape["SM_EGRESS_BYTES"],
        "sm_in": sms * shape["SM_INGRESS_BYTES"],
        "sm2sm": sms * shape["SM2SM_FLIT_BYTES"],
        "l2": shape["NUM_SLICES"] * shape["L3_SECTOR_SIZE"],
        "dram": shape["DRAM_CHANNELS"] * shape["DRAM_CHANNEL_BITS"] / 8 * shape["DRAM_DATA_RATE_MTS"] / f,
    }
    cap["l2_in"] = cap["l2"]
    if "NOC_XBAR_ENABLED" in shape:
        # Lanes join every CPC with every memory partition of its GPU partition: a flit with 32 B of
        # data towards the L2, one with 128 B back. A slice takes and sends one such flit per cycle.
        lanes = (shape["NUM_PARTITIONS"] * shape["GPCS_PER_PARTITION"] * shape["CPCS_PER_GPC"] * shape["MPS_PER_PARTITION"]
                 * shape["NOC_LANES"] * shape["NOC_LINK_CLK_MUL"] / (shape["NOC_LINK_SER"] * shape["NOC_LINK_CLK_DIV"]))
        cap["l2"] = min(shape["NUM_SLICES"], lanes) * 128
        cap["l2_in"] = min(shape["NUM_SLICES"], lanes) * 32
    return cap


class Fail(typing.NamedTuple):
    kind: str
    text: str
    where: str = ""        # the model or the stream
    value: float = None    # what a mark is held against


class Mark:
    """A failure that has an owner. `values` are what it was at when it was recorded, per model for a
    reach or a share, per stream for the percent between the models. They bound the mark, they are no goal:
    a failure that is worse, or in another place, counts as a new one."""
    APART = ("own rate", "rate")

    def __init__(self, owner, values):
        self.owner, self.values = owner, values

    def better(self, fail):
        """How far the failure is from the recorded value, in percent; negative if worse."""
        was = self.values[fail.where]
        return was - fail.value if fail.kind in self.APART else 100 * (fail.value / was - 1)

    def covers(self, fail):
        return fail.where in self.values and self.better(fail) >= -RECORDED_LIMIT

    def note(self, fail):
        if fail.where not in self.values:
            return "NOT MARKED for this one"
        what = "" if self.covers(fail) else "WORSE than "
        if self.better(fail) > RECORDED_LIMIT:
            what = "better than recorded, renew the mark; "
        return f"{self.owner}, {what}recorded at {self.values[fail.where]:g}{' % apart' if fail.kind in self.APART else ''}"


class Test:
    """`rate` is the (level, client, class) whose steady rate counts and the rate that the design
    allows there, from capacity(). `values` are numbers that the program prints. `known` has a Mark per
    kind of failure (own rate, rate of the other streams, reach, share); the test stays red. Owner "front
    end": one instruction cache port per TPC gives an SM half an instruction per cycle, so no more than
    half a shared-memory row per cycle; the user decides on it. `polls` are the (level, client) whose
    accesses the program repeats until something else is done. `startup` are streams that come only from
    the start-up code, which saves two registers per lane on the stack: their bytes are judged, their rate
    is that of the launch. `flags`: what the design has besides SHAPE or in place of it. `one_channel`: the
    program's bytes all belong to one DRAM channel. `share`: the program prints what the least served warp
    of an SM got, in percent of the best served. `daily`: too slow on the RTL for every merge."""
    def __init__(self, name, loads, app, args, rate=None, why="", values=(), h100="", known=None, polls=(), startup=(), daily=False,
                 flags="", one_channel=False, share=""):
        self.name, self.loads, self.app, self.args = name, loads, app, args
        self.rate, self.why, self.values, self.h100, self.known = rate, why, values, h100, known or {}
        self.polls, self.startup, self.daily, self.flags, self.one_channel = polls, startup, daily, flags, one_channel
        self.share = share


# What the start-up code's stack leaves at each level.
STACK = (("l1", "lsu", "write"), ("sm_mem", "l1", "write"), ("sm_port", "l1", "write"), ("l2", "sm", "write"),
         ("l1", "lsu", "read"), ("sm_mem", "l1", "read"))

# Launches of 12,000 to 23,000 cycles were too short for a rate: at a quarter of its length "fence"
# showed the models 19 % apart over the window, at this one 2 %.
TESTS = [
    Test("dram-read", "cold lines, every SM", "traffic", "-p load -n 256 -r 1",
         ("dram", "l2", "read", lambda c: min(c["dram"], c["l2"], c["sm_in"])), "all channels busy",
         known={"reach": Mark("tests", {"simx": 84.6, "rtlsim": 85.3})}),
    Test("dram-latency", "one load at a time", "dram_bench", "chase -n 16",
         values=tuple((name, rf"chase {key} median=(\d+)")
                      for name, key in (("DRAM miss", "dram_miss"), ("L2 hit", "l2_hit"), ("L1 hit", "l1_hit"))),
         h100="DRAM miss - L2 hit 242 cycles"),
    # An SM's front end supplies a load every two cycles (smem-read), 64 B per cycle. These loads reach 80 % of
    # that; what holds back the rest is not traced.
    Test("l2-read", "loads that miss the L1 and hit the L2, one every two cycles (front end)", "traffic", "-p l2_load -n 32 -r 1",
         ("l2", "sm", "read", lambda c: min(c["l2"], c["sm_in"])), "all slices busy",
         known={"reach": Mark("lsuq, front end", {"simx": 204.3, "rtlsim": 205.1})}),
    Test("l2-write", "full-line stores within the L2", "traffic", "-p l2_store -n 32 -r 1",
         ("l2", "sm", "write", lambda c: min(c["l2_in"], c["sm_out"])), "the SMs' links out are full"),
    Test("l2-atomic", "atomics on full lines within the L2", "traffic", "-p l2_atomic -n 16 -r 1",
         ("l2", "sm", "atomic", lambda c: min(c["l2_in"], c["sm_out"])), "the SMs' links out are full",
         known={"reach": Mark("lsuq", {"simx": 12.5, "rtlsim": 13.0}),
                "rate": Mark("tests", {"SM memory port l1_fill write": 5.8, "L2 sm read": 15.5})}, daily=True),
    Test("tma-read", "copy engine, L2 to shared memory", "traffic", "-p l2_copy -n 64 -r 8 -b 16384",
         ("l2", "sm", "read", lambda c: min(c["l2"], c["sm_in"])), "all slices busy",
         polls=(("sm_mem", "lsu"),)),
    # The SMs of a cluster are fed by one of them, and there by one warp, as programs do it. That warp is
    # the limit: each 8-KB phase takes a fixed part of its time and each copy another 200 cycles.
    Test("multicast", "copy engine, one read for the SMs of a cluster, asked by one warp", "traffic", "-p multicast -n 16 -r 1",
         ("dram", "l2", "read", lambda c: min(c["dram"], c["l2"], c["sm_in"] / 2)), "all channels busy",
         polls=(("sm_mem", "lsu"),),
         known={"own rate": Mark("multicast", {"DRAM l2 read": 6.3}),
                "rate": Mark("multicast", {"SM memory port tma write": 7.1, "SM port tma read": 9.2}),
                "reach": Mark("the program: one warp asks", {"simx": 20.8, "rtlsim": 19.5})}),
    Test("sm-to-sm", "full-row stores to the next SM's shared memory", "traffic", "-p sm2sm -n 16 -r 1",
         ("sm2sm", "request", "write", lambda c: c["sm2sm"]), "the SMs' links in are full",
         known={"reach": Mark("lsuq: one word per packet", {"simx": 8.1, "rtlsim": 7.9})},
         startup=STACK),
    Test("smem-read", "full-row loads from shared memory", "traffic", "-p lds -n 256 -r 1",
         ("sm_mem", "lsu", "read", lambda c: c["sm_mem"]), "the SMs' arrays are busy",
         known={"reach": Mark("lsuq, front end", {"simx": 250.0, "rtlsim": 250.0})}, daily=True),
    Test("warps", "the same without a barrier, every warp its own pace", "traffic", "-p warps -r 1",
         share=r"^WARPS the least of an SM's warps got ([\d.]+) %",
         polls=(("sm_mem", "lsu"),), startup=STACK, daily=True),
    Test("fence", "shared-memory loads beside warps that fence", "traffic", "-p lds_fence -n 1024 -r 1",
         ("sm_mem", "lsu", "read", lambda c: c["sm_mem"]), "a fence holds only its own warp",
         polls=(("l1", "lsu"), ("sm_mem", "l1"), ("sm_mem", "l1_fill"), ("sm_port", "l1"), ("l2", "sm"), ("dram", "l2")),
         known={"reach": Mark("lsuq, front end", {"simx": 204.1, "rtlsim": 203.4})}, daily=True),
    Test("hashes", "lines of one slice, by the address hashes", "traffic", "-p one_slice -n 256 -r 1",
         daily=True, flags=HASHES, one_channel=True),
    # A block of the program is 36 warps. The smallest problem, on one SM: the launch is 195,000 cycles
    # long in SimX, and with four SMs 349,000, of which the depth of the product adds little.
    Test("tensor", "tensor unit, operands from shared memory", "tk_bf16_gemm", "-m 128 -n 256 -k 128 -g 1",
         polls=(("sm_mem", "lsu"),), daily=True,
         flags="-DVX_CFG_NUM_WARPS=64 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_FP8_ENABLE"),
    Test("reduction", "a kernel with several launches", "credit_reduction", "-k softmax -c 256 -n 2 -p 2", daily=True),
]


def design_folder(flags):
    return hashlib.sha256(flags.encode()).hexdigest()[:8] if flags else ""


def libraries(driver, flags):
    """Each model of each design is built in a folder of its own, so that both can be built at the same time."""
    return os.path.realpath(os.path.join("level_tests_build", design_folder(flags), driver))


def configs(flags):
    """A switch in `flags` takes the place of the same one in the shape: a second -D is not the same to every tool."""
    named = {f.split("=")[0] for f in flags.split()}
    return " ".join([f for f in os.environ.get("CONFIGS", SHAPE).split() if f.split("=")[0] not in named] + flags.split())


def make(what, commands, out, flags):
    env = dict(os.environ, CONFIGS=configs(flags))
    env["TRAFFIC_STATS"] = os.path.join(out, "build.tsv")
    env["FAST_BUILD"] = "1"
    log = os.path.join(out, f"build-{what}{'-' + design_folder(flags) if flags else ''}.log")
    start = time.time()
    with open(log, "w") as f:
        for cmd in commands:
            if subprocess.run(["make", "-s"] + cmd, stdout=f, stderr=f, env=env).returncode:
                f.flush()
                return f"not compared: make {' '.join(cmd)} failed, see {log}\n" + "".join(open(log).readlines()[-20:])
    print(f"{what}: built in {time.time() - start:.0f} s", flush=True)
    return None


def build(tests, drivers, out, jobs, flags):
    errors = [make("programs", [["-C", "sw/kernel"], ["-C", "sw/runtime/stub"]]
                   + [["-C", f"tests/regression/{a}"] for a in sorted({t.app for t in tests})], out, flags)]
    if not any(errors):
        with concurrent.futures.ThreadPoolExecutor(len(drivers)) as pool:
            errors = list(pool.map(
                lambda d: make(d, [[f"-j{jobs}", "-C", f"sw/runtime/{d}", f"DESTDIR={libraries(d, flags)}"]], out, flags), drivers))
    if any(errors):
        sys.exit("\n".join(e for e in errors if e))


def execute(test, driver, out):
    base = os.path.join(out, f"{test.name}-{driver}")
    lib = libraries(driver, test.flags) + ":" + os.path.realpath("sw/runtime")
    env = dict(os.environ, TRAFFIC_STATS=base + ".tsv", VORTEX_DRIVER=driver,
               LD_LIBRARY_PATH=lib + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    start = time.time()
    with open(base + ".log", "w") as f:
        rc = subprocess.run([f"./{test.app}"] + test.args.split(), cwd=f"tests/regression/{test.app}",
                            stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        f.write(f"\nEXIT {rc} SECONDS {time.time() - start:.0f}\n")


def design(run):
    text = " ".join(f"{k}={v}" for k, v in sorted(run.shape.items()))
    return hashlib.sha256(text.encode()).hexdigest()[:10]


def measured(test, driver, out, small=True):
    """{(design, test, model, level, client, class): (bytes, rate)} of one run and the numbers that the
    program prints. Without `small`, a stream of less than a tenth of the largest one has no rate."""
    base = os.path.join(out, f"{test.name}-{driver}")
    if not os.path.exists(base + ".tsv") or not os.path.exists(base + ".log"):
        return {}
    text = open(base + ".log", errors="replace").read()
    if not re.search(r"^EXIT 0 ", text, re.M):
        return {}
    run, found = ts.Run(base + ".tsv"), {}
    cells = run.cells()
    large = 0 if small else max([c.bytes for c in cells.values()] or [0]) / 10
    for key, c in cells.items():
        if key[2] != "other" and key[:2] not in test.polls:
            steady = c.rate is not None and c.cycles >= 512 and c.bytes >= large
            found[(design(run), test.name, driver, *key)] = (c.bytes, c.rate if steady else None)
    for name, pattern in test.values:
        m = re.search(pattern, text)
        if m:
            found[(design(run), test.name, driver, "value", name, "-")] = (None, float(m.group(1)))
    return found


def recorded(path):
    found = {}
    if os.path.exists(path):
        for line in open(path):
            if line.strip() and not line.startswith("#"):
                *key, size, rate = line.rstrip("\n").split("\t")
                found[tuple(key)] = tuple(None if v == "-" else float(v) for v in (size, rate))
    return found


def propose(tests, out):
    print("# " + "\t".join(["design", "test", "model", "level", "client", "class", "bytes", "rate"]))
    for test in tests:
        for driver in ("simx", "rtlsim"):
            for key, (size, rate) in measured(test, driver, out, small=False).items():
                print("\t".join([*key, "-" if size is None else str(size), "-" if rate is None else f"{rate:.2f}"]))
    return 0


def against_recorded(test, out, old):
    """The failures, and the number of models with a recorded run of this design."""
    fails, compared = [], 0
    for driver in ("simx", "rtlsim"):
        now = measured(test, driver, out)
        if not now:
            continue
        head = next(iter(now))[:3]
        before = {k: v for k, v in old.items() if k[:3] == head}
        if not before:
            continue
        compared += 1
        for key in sorted(set(before) | set(now)):
            (b0, r0), (b1, r1) = before.get(key, (0, None)), now.get(key, (0, None))
            where = f"{driver}: {' '.join(key[3:])}"
            if ts.off(b0 or 0, b1 or 0) > BYTES_LIMIT:
                fails.append(Fail("recorded", f"{where}: {b1 or 0:.0f} bytes, recorded {b0 or 0:.0f}"))
            if r0 is None:
                continue
            if r1 is None:
                fails.append(Fail("recorded", f"{where}: no steady rate, recorded {r0:g}"))
            elif key[3] == "value" and r1 > r0 * (1 + RECORDED_LIMIT / 100):
                fails.append(Fail("recorded", f"{where}: {r1:g} cycles, recorded {r0:g}"))
            elif key[3] != "value" and r1 < r0 * (1 - RECORDED_LIMIT / 100):
                fails.append(Fail("recorded", f"{where}: {r1:.2f} B/cycle, recorded {r0:g}"))
    return fails, compared


def channels(run, text):
    """What is wrong with the bytes per DRAM channel: the counters take the channel from the address,
    the DRAM model counts what each of its channels moved, over all launches and what follows them."""
    model = {int(c): [int(r), int(w)] for c, r, w in
             re.findall(r"^PERF: dram-channel (\d+) rd_bytes=(\d+) wr_bytes=(\d+)$", text, re.M)}
    if len(model) != run.shape["DRAM_CHANNELS"]:
        return [Fail("not compared", f"the DRAM model reported {len(model)} of {run.shape['DRAM_CHANNELS']} channels")]
    return [Fail("channel", f"DRAM channel {c}: {a} bytes read and {b} written by the counters, "
                                f"{model[c][0]} and {model[c][1]} by the DRAM model")
            for c in sorted(model) for a, b in [run.channels.get(c, [0, 0])] if [a, b] != model[c]]


def judge(test, out):
    """Rows for the table, the findings, and the failures as Fail."""
    runs, texts, fails, notes = {}, {}, [], []
    for driver in ("simx", "rtlsim"):
        base = os.path.join(out, f"{test.name}-{driver}")
        texts[driver] = open(base + ".log", errors="replace").read() if os.path.exists(base + ".log") else ""
        end = re.search(r"^EXIT (-?\d+) SECONDS (\d+)$", texts[driver], re.M)
        if not end or not re.search(r"^PERF: launches=[1-9]", texts[driver], re.M):
            fails.append(Fail("not run", f"{driver}: no launch ended ({base}.log)"))
        elif end.group(1) != "0":
            fails.append(Fail("program", f"{driver}: the program failed ({base}.log)"))
        elif not os.path.exists(base + ".tsv"):
            fails.append(Fail("not compared", f"{driver} counted nothing"))
        else:
            runs[driver] = ts.Run(base + ".tsv")
            fails += [Fail(kind, f"{driver}: {text}") for kind, text in channels(runs[driver], texts[driver])]
            if test.one_channel:
                size = sum(int(b) for b in re.findall(r"^TRAFFIC .* bytes (\d+) ", texts[driver], re.M))
                most = [max([c[k] for c in runs[driver].channels.values()] or [0]) for k in (0, 1)]
                notes.append(f"{driver}: {size} bytes on one channel; the busiest one read {most[0]} and wrote {most[1]}")
                if size == 0 or min(most) < size:
                    fails.append(Fail("channel", notes[-1]))
    row = {"simx": "-", "rtlsim": "-", "allowed": "-", "models": "-", "bytes": "-", "slice": "-"}
    if len(runs) == 2:
        a, b = runs["simx"], runs["rtlsim"]
        if a.shape != b.shape:
            fails.append(Fail("not compared", "the models were built as different designs"))
        rows, _ = ts.compare(a, b, BYTES_LIMIT, RATE_LIMIT, polls=test.polls)
        worst = 0.0
        for r in rows:
            mark, where = r[-1], " ".join(r[:3])
            if mark.startswith("NOT COMPARED"):
                fails.append(Fail("not compared", f"{where}: one model has no counters here"))
                continue
            if r[2] != "other" and mark != "polls":
                worst = max(worst, float(r[5].split()[0]))
            if "BYTES" in mark:
                fails.append(Fail("bytes", f"{where}: bytes {r[3]} and {r[4]}, {r[5]}"))
            # The accesses of a latency test wait for each other: its values are the latencies,
            # a rate over its middle mixes the levels that it visits in turn.
            def among(streams):
                return tuple(r[:3]) in {(ts.LEVELS[level], *rest) for level, *rest in streams}
            if "RATE" in mark and not test.values and not among(test.startup):
                own = test.rate and among([test.rate[:3]])
                fails.append(Fail("own rate" if own else "rate", f"{where}: rate {r[6]} and {r[7]}, {r[8]}",
                                  where, float(r[8].split()[0])))
        row["bytes"] = f"{worst:.2f} %"
    for run in runs.values():
        spread = run.spread("l2")
        if spread is not None:
            row["slice"] = f"{spread:.2f}"
    if test.rate:
        level, client, cls, allowed = test.rate
        got = {}
        for driver, run in runs.items():
            limit = allowed(capacity(run.shape))
            row["allowed"] = f"{limit:.1f}"
            cell = run.cells().get((level, client, cls))
            if cell is None or cell.rate is None or cell.cycles < 512:
                fails.append(Fail("not compared", f"{driver}: no steady rate at {ts.LEVELS[level]}"))
                continue
            got[driver] = cell.rate
            row[driver] = f"{cell.rate:.1f}"
            if ts.off(*cell.halves) > RATE_LIMIT:
                notes.append(f"{driver}: not steady, {cell.halves[0]:.1f} B/cycle in the first half of the window and "
                             f"{cell.halves[1]:.1f} in the second")
            if cell.rate < REACH / 100 * limit:
                fails.append(Fail("reach", f"{driver}: {ts.LEVELS[level]} {cls} at {cell.rate:.1f} of {limit:.1f} B/cycle, "
                                           f"{100 * cell.rate / limit:.0f} % ({test.why})", driver, cell.rate))
        if len(got) == 2:
            row["models"] = f"{ts.off(*got.values()):.1f} %"
    for name, pattern in test.values:
        got = [re.search(pattern, texts[d]) for d in ("simx", "rtlsim")]
        if None in got:
            fails.append(Fail("not compared", f"{name}: not printed by both"))
            continue
        x, y = (float(m.group(1)) for m in got)
        notes.append(f"{name}: {x:g} and {y:g} cycles, {ts.off(x, y):.1f} %")
        if ts.off(x, y) > RATE_LIMIT:
            fails.append(Fail("value", notes[-1]))
    for driver, text in texts.items() if test.share else ():
        if driver not in runs:
            continue
        m = re.search(test.share, text, re.M)
        if not m:
            fails.append(Fail("not compared", f"{driver}: no share printed"))
            continue
        notes.append(f"{driver}: the least served warp of an SM got {m.group(1)} % of the best served one's instructions")
        if float(m.group(1)) < SHARE:
            fails.append(Fail("share", notes[-1], driver, float(m.group(1))))
    seconds = [re.search(r"SECONDS (\d+)", texts[d]) for d in ("simx", "rtlsim")]
    row["time"] = " + ".join(m.group(1) if m else "-" for m in seconds)
    return row, notes, fails


def report(tests, out):
    rows, details, old, compared = [], [], recorded(RECORDED), 0
    count = dict.fromkeys(("pass", "known", "new", "not run"), 0)
    for test in tests:
        row, notes, fails = judge(test, out)
        slower, models = against_recorded(test, out, old)
        fails += slower
        compared += models
        kinds = {f.kind for f in fails}
        marked = [test.known[f.kind] if f.kind in test.known and test.known[f.kind].covers(f) else None for f in fails]
        if not fails:
            result, verdict = "pass", "pass"
        elif "not run" in kinds:
            result, verdict = "not run", "NOT RUN"
        elif None in marked:
            result, verdict = "new", "NOT COMPARED" if kinds == {"not compared"} else "FAIL"
        else:
            result, verdict = "known", "FAIL, known: " + ", ".join(sorted({m.owner for m in marked}))
        count[result] += 1
        rows.append([test.name, test.loads, row["simx"], row["rtlsim"], row["allowed"], row["models"], row["bytes"],
                     row["slice"], row["time"], verdict])
        if fails or notes:
            details.append(f"\n{test.name}:")
            details += [f"  {f.text}" + (f"  [{test.known[f.kind].note(f)}]" if f.kind in test.known else "") for f in fails]
            details += [f"  {n}" for n in notes]
            places = {(f.kind, f.where) for f in fails}
            for kind, mark in test.known.items() if not kinds & {"not run", "not compared", "program"} else ():
                details += [f"  no longer fails on '{kind}', {where}: remove the mark"
                            for where in mark.values if (kind, where) not in places]
        if test.h100:
            details.append(f"  H100: {test.h100}")
    ts.table(["test", "loads", "SimX", "RTL", "allowed", "apart", "bytes", "slice", "seconds", ""], rows, 2)
    print("SimX, RTL and allowed in bytes per SM cycle; bytes: largest difference of any level; "
          "slice: busiest L2 slice over the average")
    print("\n".join(details))
    print(f"\ncompared with a recorded run: {compared} of {2 * len(tests)} runs")
    print(f"{len(tests)} tests: {count['pass']} pass, {count['known']} fail with a known owner, "
          f"{count['new']} fail without, {count['not run']} NOT RUN")
    return 1 if count["new"] or count["not run"] else 0


def run_tests(tests, models, out, jobs):
    os.makedirs(out, exist_ok=True)
    # The verdict is about this run: what it does not run must show as missing.
    for test in TESTS:
        for driver in ("simx", "rtlsim"):
            for kind in (".log", ".tsv"):
                if os.path.exists(os.path.join(out, f"{test.name}-{driver}{kind}")):
                    os.remove(os.path.join(out, f"{test.name}-{driver}{kind}"))
    # One design after the other: the programs are built for a design too.
    for flags in sorted({t.flags for t in tests}):
        mine = [t for t in tests if t.flags == flags]
        build(mine, models, out, jobs, flags)
        # the slow model first, so that its runs overlap
        work = [(t, d) for d in reversed(models) for t in mine]
        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            for _ in pool.map(lambda w: execute(*w, out), work):
                pass
    return report(tests, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what")
    sub.required = True
    sub.add_parser("list")
    p = sub.add_parser("run")
    p.add_argument("tests", nargs="*", metavar="TEST")
    p.add_argument("--merge", action="store_true")
    p.add_argument("--models", default="simx,rtlsim")
    p.add_argument("--out", default="level_tests")
    p.add_argument("--jobs", type=int, default=int(os.environ.get("THREADS", os.cpu_count() or 1)))
    p = sub.add_parser("report")
    p.add_argument("out")
    p = sub.add_parser("propose")
    p.add_argument("out")
    p = sub.add_parser("counters")
    p.add_argument("file")
    p.add_argument("log")
    args = ap.parse_args()
    if args.what == "counters":
        return check_counters(args.file, args.log)
    if args.what == "list":
        ts.table(["test", "loads", "program", "limited by", "runs"],
                 [[t.name, t.loads, f"{t.app} {t.args}", t.why, "daily" if t.daily else "merge"] for t in TESTS], 5)
        return 0
    if args.what == "report":
        return report(TESTS, args.out)
    if args.what == "propose":
        return propose(TESTS, args.out)
    unknown = set(args.tests) - {t.name for t in TESTS}
    if unknown:
        ap.error(f"no test {', '.join(sorted(unknown))}")
    daily = {t.name for t in TESTS if t.daily}
    if args.merge and daily & set(args.tests):
        ap.error(f"--merge leaves out {', '.join(sorted(daily & set(args.tests)))}")
    models = args.models.split(",")
    if not set(models) <= {"simx", "rtlsim"}:
        ap.error(f"--models {args.models}: simx, rtlsim or both")
    tests = [t for t in TESTS if (not args.tests or t.name in args.tests) and not (args.merge and t.daily)]
    return run_tests(tests, models, os.path.realpath(args.out), args.jobs)


if __name__ == "__main__":
    sys.exit(main())
