#!/usr/bin/env python3
"""The GPU shapes this project studies, as compiler flags.

A shape is named partitions x GPCs x CPCs x TPCs x SMs, each per level above.
The memory side follows from it: one 512-KB L2 slice and one DRAM channel per
SM, in groups of up to eight slices. Flags after the name replace the shape's
flags of the same name.

    CONFIGS="$(ci/preset.py 2x1x1x1x2)" make -C sim/simx
    CONFIGS="$(ci/preset.py 2x1x1x1x2 -DVX_CFG_HASH_HOME=1)" ...
    ./ci/blackbox.sh --preset=2x1x1x1x2 --app=sgemm
"""
import re
import sys

PRESETS = ("2x1x1x1x2", "1x1x4x2x2", "2x1x4x2x2", "2x4x4x2x2")

SLICE_BYTES = 512 << 10
SLICES_PER_LTC = 2
LTCS_PER_MP = 4
L2_BLOCKS = 2  # of a partition, where it has an MP for each

# The same SM in every preset. Atomics include native compare-and-swap: without
# Zacas the compiler builds it from lr/sc, which a lock shared by all SMs makes slow.
SM = ("-DVX_CFG_NUM_WARPS=64 -DVX_CFG_NUM_THREADS=32 -DVX_CFG_NUM_BARRIERS=16 "
      "-DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_ZACAS_ENABLE -DVX_CFG_EXT_FPAMO_ENABLE "
      "-DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_FP8_ENABLE")


def flags(name):
    if name not in PRESETS:
        raise ValueError("unknown preset {!r}, one of: {}".format(name, " ".join(PRESETS)))
    parts, gpcs, cpcs, tpcs, sms = (int(n) for n in name.split("x"))
    slices = gpcs * cpcs * tpcs * sms
    ltcs = slices // SLICES_PER_LTC
    mps = max(1, ltcs // LTCS_PER_MP)
    blocks = min(mps, L2_BLOCKS)
    levels = [("NUM_PARTITIONS", parts), ("GPCS_PER_PARTITION", gpcs), ("CPCS_PER_GPC", cpcs),
              ("TPCS_PER_CPC", tpcs), ("SMS_PER_TPC", sms),
              ("L2_BLOCKS_PER_PARTITION", blocks), ("MPS_PER_L2_BLOCK", mps // blocks),
              ("LTCS_PER_MP", min(ltcs, LTCS_PER_MP)), ("SLICES_PER_LTC", SLICES_PER_LTC),
              ("NUM_ICACHES", sms),  # of one TPC: every SM has its own
              ("L3_SIZE", parts * slices * SLICE_BYTES)]
    return " ".join(["-DVX_CFG_{}={}".format(k, v) for k, v in levels] + ["-DVX_CFG_L3_ENABLE", SM])


def merge(flags, extra):
    """The compiler refuses a macro defined twice, so the later flag of a name stays."""
    kept = {}
    for flag in flags.split() + extra:
        name = re.sub("_(ENABLE|DISABLE)$", "", flag.split("=")[0])
        kept.pop(name, None)
        kept[name] = flag
    return " ".join(kept.values())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: preset.py " + "|".join(PRESETS) + " [flags]")
    try:
        print(merge(flags(sys.argv[1]), sys.argv[2:]))
    except ValueError as e:
        sys.exit(str(e))
