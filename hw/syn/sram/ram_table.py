#!/usr/bin/env python3
"""The macro table (macros.tsv): which macros build each memory of VX_ram.

  ram_table.py gen   --backend provisional|asap7|flops|estimate --out DIR [--views DIR] TABLE...
      Writes DIR/VX_ram_array.v, the module that VX_ram instantiates with ASIC defined. A shape without a row
      refers to a module that does not exist, so elaboration stops.
      flops and estimate do not use the table. flops: the behavioural models of hw/syn/libs/no_mem, which synthesis
      turns into flip-flops. estimate: the same modules without contents.
      --views also puts one Verilog model per macro there: provisional, the views of sramgen.py; asap7, a stand-in
      with the generator's pins for each macro that DIR does not hold yet.
  ram_table.py check --backend ... --netlist FILE --top TOP --have MEMORY=N [--have ...] [--flops FILE] TABLE...
      Compares the netlist's macros with the table: names, counts, bits. N is the number of times the design holds
      the row's memory (its column `per`). Every other macro in the netlist is an error.
      --flops: what reg_arrays.py found, repeated in the closing lines.

A row counts if its column `option` is `chosen`. Columns and units: see the header of macros.tsv.
The optional column `cell` is the name a drawn macro has in its library; without it the cell is called as in `macro`.
"""
import argparse, collections, csv, glob, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NO_MEM = os.path.join(HERE, '..', 'libs', 'no_mem')

# Pins per backend and port type. Active-low enables start with '~'. mask: None if the macro has no write mask.
PINS = {
    ('provisional', '1RW'):  dict(clk='clk', ce='ce', we='we', mask='wm', addr='a', d='d', q='q'),
    ('provisional', '1R1W'): dict(clk='clk', re='re', raddr='ra', we='we', mask='wm', waddr='wa', d='d', q='q'),
    # asap7-sram (commit 4417f62)
    ('asap7', '1RW'):        dict(clk='clk', ce='ce_in', we='we_in', mask='w_mask_in', addr='addr_in', d='wd_in', q='rd_out'),
    # chipforge_asap7 (commit 4199e0e)
    ('asap7', '1R1W'):       dict(clk='CLK', re='~REB', raddr='RADDR', we='~WEB', mask=None, waddr='WADDR', d='DIN', q='DOUT'),
}


def die(message):
    sys.exit('ram_table: ' + message)


def log2up(n):
    return max(1, (n - 1).bit_length())


class Row:
    def __init__(self, line, where):
        def number(key):
            return 0 if line[key] == '-' else int(line[key])
        self.memory, self.backend, self.ports, self.macro = (line[k] for k in ('memory', 'backend', 'ports', 'macro'))
        self.cell = self.macro if (line.get('cell') or '-') == '-' else line['cell']
        self.words, self.width, self.mask = number('words'), number('width'), number('mask_bits') or number('width')
        self.mwords, self.mbits, self.mmask = number('macro_words'), number('macro_bits'), number('macro_mask_bits')
        self.deep, self.wide, self.banks = number('macros_deep'), number('macros_wide'), number('logical_banks')
        self.lanes, self.macro_lanes = self.width // self.mask, self.mbits // (self.mmask or self.mbits)
        self.key = (self.words, self.width, self.lanes, self.ports)
        self.bits = self.words * self.width * self.banks
        bad = []
        if self.width % self.mask or self.mbits % (self.mmask or self.mbits):
            bad.append('mask lanes do not divide the word')
        if self.mwords & (self.mwords - 1) or not self.mwords * (self.deep - 1) < self.words <= self.mwords * self.deep:
            bad.append('depth')
        elif log2up(self.words) < log2up(self.mwords):
            bad.append('macro deeper than the memory')
        if not self.mbits * (self.wide - 1) < self.width <= self.mbits * self.wide:
            bad.append('width')
        if number('macros_per_bank') != self.deep * self.wide or number('macros_total') != self.deep * self.wide * self.banks:
            bad.append('macro counts')
        if number('bits_total') != self.bits:
            bad.append('bits_total')
        name = f'sram_{self.mwords}x{self.mbits}_{self.ports.lower()}_w{self.macro_lanes}'
        if self.macro != name:
            bad.append(f'macro name, should be {name}')
        if self.mmask and PINS[self.backend, self.ports]['mask'] is None:
            bad.append('this macro has no write mask')
        if not bad:
            bad += [f'macro lane {m} covers two mask lanes' for m in range(self.wide * self.macro_lanes) if self.lane(m) is None]
        if bad:
            die(f'{where}: {self.memory}: ' + '; '.join(bad))

    def lane(self, m):
        """The memory's mask lane that the macro lane m writes, counted over the whole word; -1 if it is padding."""
        size = self.mmask or self.mbits
        low, high = m * size, min((m + 1) * size, self.width) - 1
        if low >= self.width:
            return -1
        return low // self.mask if low // self.mask == high // self.mask else None


def read(tables, backend):
    rows = []
    for table in tables:
        with open(table) as f:
            for number, line in enumerate(csv.DictReader(f, delimiter='\t'), 2):
                if line['option'] == 'chosen' and line['backend'] == backend:
                    rows.append(Row(line, f'{table}:{number}'))
    names = [r.memory for r in rows]
    twice = {n for n in names if names.count(n) > 1}
    if twice:
        die('two chosen rows: ' + ', '.join(sorted(twice)))
    shapes = {}
    for r in rows:
        same = shapes.setdefault(r.key, r)
        if (same.macro, same.deep, same.wide) != (r.macro, r.deep, r.wide):
            die(f'{same.memory} and {r.memory} have one shape and different macros')
    cells = {}
    for r in rows:
        if cells.setdefault(r.macro, r.cell) != r.cell:
            die(f'{r.macro} has two cell names')
    return rows, shapes


def no_macros(backend, out):
    for path in glob.glob(os.path.join(NO_MEM, '*ram*.v')):
        with open(path) as f:
            text = f.read()
        if backend == 'estimate':
            end = '\n);\n'  # of the port list
            text = text[:text.index(end) + len(end)] + 'endmodule\n'
        with open(os.path.join(out, os.path.basename(path)), 'w') as f:
            f.write(f'// Backend: {backend}\n{text}')


def emit(shapes, backend):
    o = ['// Written by hw/syn/sram/ram_table.py from the macro table. Do not edit.', f'// Backend: {backend}', '',
         'module VX_ram_array #(', '    parameter DATAW = 1,', '    parameter SIZE = 1,', '    parameter MASKW = 1,',
         '    parameter ONE_PORT = 0,', '    parameter ADDRW = (SIZE > 1) ? $clog2(SIZE) : 1', ') (',
         '    input  wire             clk,', '    input  wire             read,', '    input  wire             write,',
         '    input  wire [MASKW-1:0] wmask,', '    input  wire [ADDRW-1:0] raddr,', '    input  wire [ADDRW-1:0] waddr,',
         '    input  wire [DATAW-1:0] wdata,', '    output wire [DATAW-1:0] rdata', ');', '    generate']
    word = 'if'
    for key in sorted(shapes):
        r = shapes[key]
        one, pins = r.ports == '1RW', PINS[backend, r.ports]
        total, aw = r.wide * r.mbits, log2up(r.mwords)
        o.append(f'    {word} (SIZE == {r.words} && DATAW == {r.width} && MASKW == {r.lanes} && ONE_PORT == {int(one)}) begin : g_{r.memory}')
        word = 'end else if'
        o.append(f'        wire [{total - 1}:0] d = ' + (f"{{{total - r.width}'b0, wdata}};" if total > r.width else 'wdata;'))
        o.append(f'        wire [{total * r.deep - 1}:0] q;')
        if r.deep > 1:
            top = f'[ADDRW-1:{aw}]'
            o.append(f'        reg [ADDRW-1:{aw}] picked;')
            o.append(f'        always @(posedge clk) if (read) picked <= raddr{top};')
            o.append(f'        wire [{total - 1}:0] q_picked = q[picked * {total} +: {total}];')
        else:
            o.append(f'        wire [{total - 1}:0] q_picked = q;')
        o.append(f'        assign rdata = q_picked[{r.width - 1}:0];')
        for y in range(r.deep):
            def at(port):
                return f' && {port}[ADDRW-1:{aw}] == {y}' if r.deep > 1 else ''
            for x in range(r.wide):
                lanes = [r.lane(x * r.macro_lanes + i) for i in range(r.macro_lanes)]
                lanes = [f'wmask[{n}]' if n >= 0 else "1'b0" for n in lanes]
                own = pins['mask'] is not None and r.mmask != 0  # the macro has mask pins
                gate = '' if own else f' && {lanes[0]}'
                wire = {'clk': 'clk', 'd': f'd[{x * r.mbits} +: {r.mbits}]', 'q': f'q[{(y * r.wide + x) * r.mbits} +: {r.mbits}]'}
                if one:
                    # one address, which VX_ram has already chosen
                    wire['ce'] = f'(read || (write{gate})){at("raddr")}'
                    wire['we'] = 'write'
                    wire['addr'] = f'raddr[{aw - 1}:0]'
                else:
                    wire['re'], wire['raddr'] = 'read' + at('raddr'), f'raddr[{aw - 1}:0]'
                    wire['we'], wire['waddr'] = f'write{gate}{at("waddr")}', f'waddr[{aw - 1}:0]'
                if own:
                    wire['mask'] = '{' + ', '.join(reversed(lanes)) + '}'
                elif pins['mask'] is not None and backend == 'provisional':
                    wire['mask'] = "1'b1"  # its models always have the pin
                joined = []
                for role, net in wire.items():
                    pin = pins[role]
                    joined.append(f'.{pin[1:]}(~({net}))' if pin.startswith('~') else f'.{pin}({net})')
                o.append(f'        {r.cell} m_{y}_{x} ({", ".join(joined)});')
    o += ['    end else begin : g_no_macro' if shapes else '    if (1) begin : g_no_macro',
          '        VX_ram_shape_has_no_macro #(.SIZE(SIZE), .DATAW(DATAW), .MASKW(MASKW), .ONE_PORT(ONE_PORT)) missing ();',
          '    end', '    endgenerate', 'endmodule', '']
    return '\n'.join(o)


def stand_in(r):
    """Behaviour of a macro that has not been generated yet, with the pins of its generator."""
    p, aw, lanes = PINS['asap7', r.ports], log2up(r.mwords), r.macro_lanes
    size = r.mbits // lanes
    head = f'// Stand-in: no such macro has been generated. Behaviour only.\n'
    if r.ports == '1RW':
        mask = f'input [{lanes - 1}:0] {p["mask"]}, ' if r.mmask else ''
        write = f'for (i = 0; i < {lanes}; i = i + 1) if ({p["mask"]}[i]) m[{p["addr"]}][i*{size} +: {size}] <= {p["d"]}[i*{size} +: {size}];' \
            if r.mmask else f'm[{p["addr"]}] <= {p["d"]};'
        return head + f"""module {r.cell} (input {p['clk']}, input {p['ce']}, input {p['we']}, {mask}input [{aw - 1}:0] {p['addr']},
    input [{r.mbits - 1}:0] {p['d']}, output reg [{r.mbits - 1}:0] {p['q']});
  reg [{r.mbits - 1}:0] m [0:{r.mwords - 1}];
  integer i;
  // as in the drawn macros, a write also drives the output, with the old word
  always @(posedge {p['clk']}) if ({p['ce']}) begin
    if ({p['we']}) begin
      {write}
    end
    {p['q']} <= m[{p['addr']}];
  end
endmodule
"""
    return head + f"""module {r.cell} (input CLK, input REB, input [{aw - 1}:0] RADDR, input WEB, input [{aw - 1}:0] WADDR,
    input [{r.mbits - 1}:0] DIN, output reg [{r.mbits - 1}:0] DOUT);
  reg [{r.mbits - 1}:0] m [0:{r.mwords - 1}];
  always @(posedge CLK) begin
    if (!WEB) m[WADDR] <= DIN;
    if (!REB) DOUT <= m[RADDR];
  end
endmodule
"""


def views(rows, backend, out):
    os.makedirs(out, exist_ok=True)
    for r in {r.macro: r for r in rows}.values():
        path = os.path.join(out, r.cell + '.v')
        if backend == 'provisional':
            run = subprocess.run([sys.executable, os.path.join(HERE, 'sramgen.py'), os.path.join(HERE, 'asap7'), str(r.mwords), str(r.mbits),
                                  r.ports.lower(), str(r.macro_lanes), out], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
            if run.returncode or not os.path.exists(path):
                die(f'{r.memory}: {r.macro}: {run.stdout.strip()}')
        elif not os.path.exists(path):
            with open(path, 'w') as f:
                f.write(stand_in(r))


MACRO = re.compile(r'a?sram_\d+x\d+_\w*|VX_ram_shape_has_no_macro')


def count(netlist, top, macros):
    """Macros below top, every instance of a module counted."""
    with open(netlist) as f:
        text = re.sub(r'/\*.*?\*/|//[^\n]*|\(\*.*?\*\)', ' ', f.read(), flags=re.S)
    bodies = {}
    name = None
    tokens = [t.lstrip('\\') for t in re.findall(r'\\\S+|[\w$]+|\S', text)]
    for i, t in enumerate(tokens):
        if t == 'module':
            name = tokens[i + 1]
            bodies[name] = i + 2
        elif t == 'endmodule':
            bodies[name] = range(bodies[name], i)
    if top not in bodies:
        die(f'{netlist} has no module {top}')
    memo = {}

    def below(name):
        if name not in memo:
            total = collections.Counter()
            for i in bodies[name]:
                cell = tokens[i]
                # A cell is a type followed by its parameters or by its instance name; a net name never is.
                if not (tokens[i + 1] == '#' or re.match(r'[\w$]', tokens[i + 1])):
                    continue
                if cell in macros or MACRO.fullmatch(cell):
                    total[cell] += 1
                elif cell in bodies:
                    total.update(below(cell))
            memo[name] = total
        return memo[name]
    return below(top)


def check(rows, netlist, top, have, flops):
    arrays = ['arrays in flip-flops not counted']
    if flops:
        with open(flops) as f:
            arrays = f.read().splitlines()
        if not arrays:
            die(f'{flops} is empty')
    known = {r.memory: r for r in rows}
    want = collections.Counter()
    for item in have:
        name, _, n = item.partition('=')
        if name not in known:
            die(f'the table has no memory {name}')
        r = known[name]
        want[r.cell] += r.deep * r.wide * r.banks * int(n or 1)
    size = {r.cell: r.mwords * r.mbits for r in rows}
    got = count(netlist, top, size)
    bad = 0
    for macro in sorted(set(want) | set(got)):
        ok = want[macro] == got[macro]
        bad += not ok
        bits = size.get(macro, 0)
        print(f'{"ok   " if ok else "WRONG"} {macro}: table {want[macro]} ({want[macro] * bits} bits), netlist {got[macro]} ({got[macro] * bits} bits)')
    if not want and not got:
        die('nothing to compare')
    print('\n'.join(arrays[:-1] + [f'{"FAILED" if bad else "PASSED"}: {sum(got.values())} macros in {top}; {arrays[-1]}']))
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['gen', 'check'])
    p.add_argument('tables', nargs='+')
    p.add_argument('--backend', choices=['provisional', 'asap7', 'flops', 'estimate'], required=True)
    p.add_argument('--out')
    p.add_argument('--views')
    p.add_argument('--netlist')
    p.add_argument('--top')
    p.add_argument('--flops')
    p.add_argument('--have', action='append', default=[])
    a = p.parse_args()
    if a.backend in ('flops', 'estimate'):
        if a.command == 'check' or a.views or not a.out:
            p.error(f'{a.backend} has no macros: only gen --out')
        os.makedirs(a.out, exist_ok=True)
        no_macros(a.backend, a.out)
        return
    rows, shapes = read(a.tables, a.backend)
    if a.command == 'check':
        if not (a.netlist and a.top):
            p.error('check needs --netlist and --top')
        sys.exit(1 if check(rows, a.netlist, a.top, a.have, a.flops) else 0)
    if not a.out:
        p.error('gen needs --out')
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'VX_ram_array.v'), 'w') as f:
        f.write(emit(shapes, a.backend))
    if a.views:
        views(rows, a.backend, a.views)
    print(f'{a.backend}: {len(rows)} memories, {len(shapes)} shapes, {len({r.macro for r in rows})} macros')


if __name__ == '__main__':
    main()
