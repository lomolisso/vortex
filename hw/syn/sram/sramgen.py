#!/usr/bin/env python3
"""SRAM views from one analytic model, for any kit: LEF + LIB + Verilog.
usage: sramgen.py <kit folder> <words> <bits> <1rw|1r1w> <write lanes> <out dir>
The kit folder's sram.json holds the only process data: bit cell, edge sizes, timing constants, pin layer.
These are MODELS (no bit cells, no transistors): good for area, pin position and clock-to-output in P&R, not for DRC/LVS of the macro.
Every output is therefore marked ASSUMED, and a result that uses it carries that mark."""
import json, math, os, sys
kd, words, bits, ports, lanes, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6]
k = json.load(open(kd + '/sram.json')); k.update(k.get('port_geometry', {}).get(ports, {})); s = k['lef_scale']
# column mux: the split whose macro is closest to square, within the row limits; one that has been drawn goes first
best, every = None, (1, 2, 4, 8, 16)
for drawn, mux in [(True, m) for m in k.get('drawn_mux', [])] + [(False, m) for m in every]:
    if best and not drawn and k.get('drawn_mux'): break
    rows, cols = words / mux, bits * mux
    if rows != int(rows) or rows > k['max_rows'] or cols > k['max_cols'] or rows < k['min_rows']: continue
    f = k['port_area_factor'][ports] ** 0.5 * k['efficiency_factor'] ** 0.5
    w, h = (rows * k['cell_x'] * f + k['edge_x']), (cols * k['cell_y'] * f + k['edge_y'])
    if best is None or max(w / h, h / w) < best[0]: best = (max(w / h, h / w), mux, int(rows), cols, w, h)
if not best: sys.exit('no legal split: split the array into banks')
_, mux, rows, cols, w, h = best
ceil = lambda v, g: math.ceil(v / g - 1e-9) * g
w, h = ceil(w, k['snap_x']), ceil(h, k['snap_y'])
# access time at the reference input slew and output load; a cycle adds the time to restore the bitlines, whatever the size
tacc = (k['t0'] + k['t_row'] * rows + k['t_col'] * cols) * k['port_access_factor'][ports] * k['speed']; cyc = tacc + k['t_restore'] * k['speed']
# clk high: a share of the cycle, or what a drawn macro of this shape needs at the corner this kit file is for ("corner", tt without it)
high = max(cyc * k['clk_high'], k.get('clk_high_ps', {}).get(f'{words}x{bits}_{ports}', {}).get(k.get('corner', 'tt'), 0))
su, ho = ({n: v * k['speed'] for n, v in k[c].items()} for c in ('setup', 'hold')); kind = dict(ce='en', re='en', we='we', a='addr', ra='addr', wa='addr', d='data', wm='data')
aw = math.ceil(math.log2(words)); name = f"sram_{words}x{bits}_{ports}_w{lanes}"
if ports == '1r1w': pins = [('clk', 1, 'i'), ('re', 1, 'i'), ('ra', aw, 'i'), ('we', 1, 'i'), ('wm', lanes, 'i'), ('wa', aw, 'i'), ('d', bits, 'i'), ('q', bits, 'o')]
else: pins = [('clk', 1, 'i'), ('ce', 1, 'i'), ('we', 1, 'i'), ('wm', lanes, 'i'), ('a', aw, 'i'), ('d', bits, 'i'), ('q', bits, 'o')]
flat = [(n if b == 1 else f'{n}[{i}]', d) for n, b, d in pins for i in range(b)]
step = max(1, int((h * 0.9) / k['pin_pitch'] / len(flat))); need = len(flat) * k['pin_pitch']
if need > h * 0.95: sys.exit(f'pins need {need} um of edge, macro has {h}')
os.makedirs(out, exist_ok=True); F = lambda v: f'{v * s:.4f}'
with open(f'{out}/{name}.lef', 'w') as o:
    o.write(f"# ASSUMED: analytic model, not a drawn macro\nVERSION 5.7 ;\nBUSBITCHARS \"[]\" ;\nMACRO {name}\n  CLASS BLOCK ;\n  ORIGIN 0 0 ;\n  FOREIGN {name} 0 0 ;\n  SIZE {F(w)} BY {F(h)} ;\n  SYMMETRY X Y ;\n")
    y = ceil(h * 0.04, k['pin_pitch']) + k['pin_offset']; hw = k['pin_w'] / 2
    for n, d in flat:
        o.write(f"  PIN {n}\n    DIRECTION {'INPUT' if d == 'i' else 'OUTPUT'} ;\n    USE {'CLOCK' if n == 'clk' else 'SIGNAL'} ;\n    PORT\n      LAYER {k['pin_layer']} ;\n        RECT 0.0000 {F(y - hw)} {F(k['pin_len'])} {F(y + hw)} ;\n    END\n  END {n}\n"); y += step * k['pin_pitch']
    o.write('  OBS\n')
    for l in k['obs_layers']: o.write(f"    LAYER {l} ;\n      RECT {F(k['pin_len'] * 1.5 if l == k['pin_layer'] else 0)} 0.0000 {F(w)} {F(h)} ;\n")
    o.write(f"  END\nEND {name}\nEND LIBRARY\n")
sl, ld = [5, 20, 80], k['loads']; mark = f"ASSUMED: analytic model, not a drawn or simulated macro. {k['source']}"
if f'{words}x{bits}_{ports}' in k.get('clk_high_ps', {}): mark += ' The drawn macro of this shape is valid for equal transistors only: it loses writes with 3-sigma weak cells (62.5 mV per transistor: A_VT 1.1 mV um of V. Vashishtha, dissertation, ASU 2019, chapter 5, on an ASSUMED fin surface of 71 x 20 nm).'
tab = lambda f: ', \\\n'.join('          "' + ', '.join(f'{f(a, b):.3f}' for b in ld) + '"' for a in sl)
delay = tab(lambda a, b: tacc + k['d_slew'] * (a - k['ref_slew']) + k['r_out'] * (b - k['ref_load'])); tran = tab(lambda a, b: 8 * k['speed'] + k['tran_load'] * b)
T = f'(io) {{ index_1 ("{sl[0]}, {sl[1]}, {sl[2]}"); index_2 ("{ld[0]}, {ld[1]}, {ld[2]}"); values ( \\\n'
with open(f'{out}/{name}.lib', 'w') as o:
    o.write(f"""library ({name}) {{
  comment : "{mark}";
  delay_model : table_lookup; time_unit : "1ps"; voltage_unit : "1V"; current_unit : "1mA"; pulling_resistance_unit : "1kohm"; leakage_power_unit : "1nW"; capacitive_load_unit (1, ff);
  nom_process : 1; nom_voltage : 0.7; nom_temperature : 25;
  slew_lower_threshold_pct_rise : 10; slew_upper_threshold_pct_rise : 90; slew_lower_threshold_pct_fall : 10; slew_upper_threshold_pct_fall : 90;
  input_threshold_pct_rise : 50; input_threshold_pct_fall : 50; output_threshold_pct_rise : 50; output_threshold_pct_fall : 50;
  operating_conditions (tt) {{ process : 1; voltage : 0.7; temperature : 25; }} default_operating_conditions : tt;
  lu_table_template (io) {{ variable_1 : input_net_transition; variable_2 : total_output_net_capacitance; index_1 ("5,20,80"); index_2 ("{ld[0]},{ld[1]},{ld[2]}"); }}
""")
    for n, b, _ in pins:
        if b > 1: o.write(f'  type ({n}_t) {{ base_type : array; data_type : bit; bit_width : {b}; bit_from : {b-1}; bit_to : 0; downto : true; }}\n')
    o.write(f"  cell ({name}) {{\n    area : {w * h * s * s:.3f}; dont_touch : true; dont_use : true; interface_timing : true; is_macro_cell : true;\n    memory () {{ type : ram; address_width : {aw}; word_width : {bits}; }}\n")
    for n, b, d in pins:
        o.write(f"    {'bus' if b > 1 else 'pin'} ({n}) {{ " + (f"bus_type : {n}_t; " if b > 1 else ''))
        if n == 'clk': o.write(f"direction : input; clock : true; capacitance : {k['c_clk']}; min_period : {cyc:.2f}; min_pulse_width_high : {high:.2f}; min_pulse_width_low : {cyc * k['clk_low']:.2f}; }}\n")
        elif d == 'i':
            o.write(f"direction : input; capacitance : {k['c_in']};\n")
            for t, v in (('setup_rising', su[kind[n]]), ('hold_rising', ho[kind[n]])): o.write(f"      timing () {{ related_pin : \"clk\"; timing_type : {t}; rise_constraint (scalar) {{ values (\"{v:.2f}\"); }} fall_constraint (scalar) {{ values (\"{v:.2f}\"); }} }}\n")
            o.write('    }\n')
        else:
            o.write(f"direction : output; max_capacitance : {ld[-1]};\n      timing () {{ related_pin : \"clk\"; timing_type : rising_edge; timing_sense : non_unate;\n")
            for a, t in (('cell_rise', delay), ('cell_fall', delay), ('rise_transition', tran), ('fall_transition', tran)): o.write(f"        {a} {T}{t}); }}\n")
            o.write('      }\n    }\n')
    o.write('  }\n}\n')
with open(f'{out}/{name}.v', 'w') as o:
    dcl = ', '.join(f"{'input' if d == 'i' else 'output reg'} {'[%d:0] ' % (b-1) if b > 1 else ''}{n}" for n, b, d in pins); g = bits // lanes
    rd = 'if (re) q <= m[ra];' if ports == '1r1w' else 'if (ce && !we) q <= m[a];'; wr = 'we' if ports == '1r1w' else 'ce && we'; wa = 'wa' if ports == '1r1w' else 'a'
    o.write(f"// {mark}\nmodule {name} ({dcl});\n  reg [{bits-1}:0] m [0:{words-1}]; integer i;\n  always @(posedge clk) begin {rd}\n    if ({wr}) for (i = 0; i < {lanes}; i = i + 1) if (wm{'[i]' if lanes > 1 else ''}) m[{wa}][i*{g} +: {g}] <= d[i*{g} +: {g}];\n  end\nendmodule\n")
rec = dict(name=name, mark='assumed', words=words, bits=bits, ports=ports, lanes=lanes, mux=mux, rows=rows, cols=cols, w_um=round(w, 3), h_um=round(h, 3), area_um2=round(w*h, 1), um2_per_bit=round(w*h/words/bits, 4), access_ps=round(tacc, 1), cycle_ps=round(cyc, 1), source=k['source'])
json.dump(rec, open(f'{out}/{name}.json', 'w'), indent=1); print(json.dumps({a: b for a, b in rec.items() if a != 'source'}))
