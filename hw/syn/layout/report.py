#!/usr/bin/env python3
"""report.py RESULT_DIR: the one line of a run. Numbers appear only for stages that passed."""
import glob
import os
import re
import sys

d = sys.argv[1]


def text(path):
    try:
        with open(os.path.join(d, path), errors='replace') as f:
            return f.read()
    except OSError:
        return ''


def find(pattern, path):
    m = re.search(pattern, text(path), re.M)
    return m.group(1) if m else None


run = dict(x.split(' ', 1) for x in text('run.txt').splitlines())
passed = {x.split()[0] for x in text('times.txt').splitlines() if x.split()[1] == 'ok'}
target = float(run['period'])
expect = [x.split() for x in text('ram/expect.txt').splitlines()]
marks = text('ram/marks.txt')
at = run.get('corner', 'tt')
out = [run['block'], f'optimised at {at} for {target:.0f} ps']


def slowest_macro(corner):
    cycles = [float(m) for x in expect for m in re.findall(r'min_period : ([\d.]+)', text(f'ram/{corner}/{x[0]}.lib'))]
    return max(cycles, default=0)


def period(path, corner, pattern):
    slack = find(pattern, path)
    if slack is None:
        return 'no reg-to-reg path found'
    p = target - float(slack)
    cycle = slowest_macro(corner)
    return f'{max(p, cycle):.0f} ps' + (f' (macro cycle; paths {p:.0f})' if cycle > p else '')


def provisional(c):
    """Paths from and to memories without a qualified drawn macro, the rest, and the first with a later access."""
    slack = r'= Slack Time\s+(-?[\d.]+)'

    def of(name):
        v = find(slack, f'rpt/{name}.rpt')
        return f'{target - float(v):.0f}' if v else 'none'
    if not text(f'rpt/sta_{c}.rest.rpt'):
        return []
    res = f'{c} PROVISIONAL paths from assumed memories {of(f"sta_{c}.prov_from")}, to them {of(f"sta_{c}.prov_to")}; all others {of(f"sta_{c}.rest")} ps'
    late = find(r'^LATE_PS (\d+)', f'late_{c}.log')
    if 'late_' + c in passed:
        res += f'; with {late} ps more access time on them {of(f"late_{c}.reg2reg")} ps'
    return [res]


if 'pnr' in passed:
    drc = text('rpt/drc.rpt')
    drcs = 0 if 'No DRC violations' in drc else len(re.findall(r'^Bounds', drc, re.M))
    broken = [f for f in ('conn', 'conn_power') if 'Found no problems or warnings' not in text(f'rpt/{f}.rpt')]
    place = text('rpt/checkplace.rpt')
    placed = 'Unplaced Instances = 0' in place and 'Overlapping' not in place
    clean = not drcs and drc and not broken and placed
    for c in ('tt', 'ss', 'ff'):
        if 'sta_' + c in passed and c != 'ff':
            out.append(f'{c} ' + period(f'rpt/sta_{c}.reg2reg.rpt', c, r'= Slack Time\s+(-?[\d.]+)'))
            out += provisional(c)
        hold = find(r'Slack Time\s+(-?[\d.]+)', f'rpt/sta_{c}.hold_reg2reg.rpt')
        if hold is None:
            out.append(f'{c} hold NOT CHECKED')
            clean = False
        else:
            out.append(f'{c} hold slack {float(hold):.0f} ps' + (' FAILS at every clock' if float(hold) < 0 else ''))
            clean = clean and float(hold) >= 0
    log = 'pnr.log'
else:
    if 'syn' in passed:
        out.append(f'{at} before layout ' + period('rpt/syn_reg2reg.rpt', at, r'Slack:=\s*(-?[\d.]+)') + ' (no wires: too short near memories)')
    log = 'syn.log'
for what in ('die', 'cells', 'macros'):
    v = find(rf'^AREA .*{what}_um2=([\d.]+)', log)
    if v:
        out.append(f'{what} {float(v):.0f} um2')
two = 0
for name, n, _ in expect:
    if '_1r1w_' in name:
        m = re.search(r'\bSIZE ([\d.]+) BY ([\d.]+)', text(f'ram/lef/{name}.lef'))
        if not m:
            out.append(f'NO LAYOUT VIEW of {name}')
            continue
        two += int(n) * float(m.group(1)) * float(m.group(2)) / 16
if two:
    out.append(f'of it {two:.0f} in two-port macros, area assumed (model fitted to three small drawn ones)')
if 'pnr' in passed:
    wire = find(r'^Total wire length\D*([\d.]+)', 'rpt/wire.rpt') or find(r'Total wire length\s*=\s*([\d.]+)', 'pnr.log')
    out.append(f'wire {float(wire) / 4e6:.2f} m' if wire else 'wire length not found')
    out.append(f'violations {drcs}, ' + ('nets connected' if not broken else 'NOT CONNECTED, see ' + ' '.join(broken)) + ('' if placed else ', PLACEMENT NOT LEGAL'))
checks = [s for s, f in (('synthesis', 'syn'), ('layout', 'pnr')) if os.path.exists(f'{d}/rpt/macros_{f}.txt.diff') and not text(f'rpt/macros_{f}.txt.diff')]
total = sum(int(x[1]) for x in expect)
out.append(f'macros {total} of {sum(int(x[1]) * int(x[2]) for x in expect)} bits ' + ('match after ' + ' and '.join(checks) if checks else 'NOT COMPARED') if expect else 'no macros')
bad = [f for f in ('syn', 'pnr') if text(f'rpt/macros_{f}.txt.diff')]
if bad:
    out.append('MACROS DIFFER after ' + ' '.join(bad))
if 'pnr' in passed:
    mark = 'laid out' if clean else 'laid out, NOT CLEAN: do not use'
elif 'syn' in passed:
    mark = 'synthesised'
else:
    mark = 'FAILED before a netlist'
if expect:
    drawn = sum(int(x[1]) for x in expect if f'{x[0]}: drawn' in marks)
    # A result carries the lowest mark it depends on, and no macro is qualified: writes are lost with weak cells.
    mark = mark.replace('laid out', 'assumed (laid out with assumed memories)').replace('synthesised', 'assumed (synthesised with assumed memories)')
    mark += f'; memories: {drawn} drawn (simulated from layout, partial; typical corner at tt, slow corner at ss), {total - drawn} assumed'
out += ['mark: ' + mark, 'shape: ' + run['shape'], run['source']]
if run.get('note', '-') != '-':
    out.append('NOTE: ' + run['note'])
failed = [x.split()[0] for x in text('times.txt').splitlines() if x.split()[1] != 'ok']
if failed:
    out.append('STAGE FAILED: ' + ' '.join(failed))
print(' | '.join(out))
