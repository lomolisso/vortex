#!/usr/bin/env python3
"""The memories of an elaborated design and the macros behind them.

  macros.py TREE TOP OUT "MODULE ..." "WORDSxBITSxLANES ..."
      TREE   folder with Verilator's --json-only output
      MODULE modules the design must contain (a feature that is switched off leaves an empty file and no error)
      WORDS.. two-port memories of the RTL whose client never reads and writes in one cycle: they get one-port macros
Writes in OUT: shapes.txt, the memories; lef/, tt/, ss/ and ff/, the views; rtl/, the modules that instantiate macros;
expect.txt, one line per macro (name, count, bits) for the comparison after synthesis and after layout;
marks.txt, where the numbers of each macro come from.

VX_ram_array gets its macros from the table hw/syn/sram/macros.tsv. The older VX_dp_ram_asic and VX_sp_ram_asic have no
row there; they are split here. A drawn macro is used where one fits (asap7/drawn.json), else the model of sramgen.py.
"""
import collections, glob, json, math, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRAM = os.path.join(HERE, '..', 'sram')
KIT = os.path.join(HERE, os.environ.get('KIT', 'asap7'))
sys.path.insert(0, SRAM)
import ram_table

ARRAYS = {'VX_ram_array': ('SIZE', 'DATAW', 'MASKW', 'ONE_PORT'), 'VX_dp_ram_asic': ('SIZE', 'DATAW', 'WRENW'), 'VX_sp_ram_asic': ('SIZE', 'DATAW', 'WRENW')}
PINS = {'1RW': dict(clk='clk', ce='ce_in', we='we_in', wm='w_mask_in', a='addr_in', d='wd_in', q='rd_out'),
        '1R1W': dict(clk='CLK', re='REB', ra='RADDR', we='WEB', wm='WMASK', wa='WADDR', d='DIN', q='DOUT')}


def walk(node, visit):
    if isinstance(node, dict):
        visit(node)
        node = list(node.values())
    if isinstance(node, list):
        for child in node:
            if isinstance(child, (dict, list)):
                walk(child, visit)


def number(text):
    m = re.fullmatch(r"(?:\d+'s?([hdb]))?([0-9a-fA-F]+)", str(text).strip())
    return int(m.group(2), {None: 10, 'd': 10, 'h': 16, 'b': 2}[m.group(1)]) if m else None


def elaborated(tree, top):
    """Counter of (module, parameters) of every memory below top, and the set of modules in the design."""
    path, = [f for f in glob.glob(tree + '/*.tree.json') if 'meta' not in f]
    with open(path) as f:
        modules = {m['addr']: m for m in json.load(f)['modulesp']}
    cells = {a: [] for a in modules}
    for a, m in modules.items():
        walk(m.get('stmtsp', []), lambda n, a=a: cells[a].append(n.get('modp')) if n.get('type') == 'CELL' else None)
    memo, used = {}, set()

    def below(a):
        if a not in memo:
            m = modules[a]
            name = m.get('origName', m['name'])
            used.add(name)
            if name in ARRAYS:
                value = {}
                for s in m['stmtsp']:
                    if s.get('type') == 'VAR' and s['name'] in ARRAYS[name] and s.get('valuep'):
                        value[s['name']] = number(s['valuep'][0].get('name'))
                shape = tuple(value.get(p) for p in ARRAYS[name])
                if None in shape:
                    sys.exit(f'macros: cannot read the parameters of {name}: {value}')
                memo[a] = collections.Counter({(name,) + shape: 1})
            else:
                memo[a] = collections.Counter()
                for c in cells[a]:
                    if c in modules:
                        memo[a].update(below(c))
        return memo[a]
    root, = [a for a, m in modules.items() if m.get('origName', m['name']) == top]
    return below(root), used


class Views:
    def __init__(self, out):
        self.out, self.done = out, {}
        with open(KIT + '/drawn.json') as f:
            self.info = json.load(f)
        with open(SRAM + '/asap7/sram.json') as f:
            self.model = json.load(f)
        self.drawn = self.info['macros']
        for d in ('lef', 'tt', 'ss', 'ff', 'rtl', 'tmp'):
            os.makedirs(f'{out}/{d}', exist_ok=True)

    def generate(self, kit, words, bits, ports, lanes):
        folder = f'{self.out}/tmp'
        with open(folder + '/sram.json', 'w') as f:
            json.dump(kit, f)
        run = subprocess.run([sys.executable, SRAM + '/sramgen.py', folder, str(words), str(bits), ports.lower(), str(lanes), folder],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        if run.returncode:
            sys.exit(f'macros: {words}x{bits} {ports}: {run.stdout}')
        return folder

    def times(self, corner):
        """Access and cycle of the drawn 512x32 at a corner."""
        return self.drawn['sram_512x32_1rw_w4'][corner]

    def add(self, words, bits, ports, lanes):
        name = f'sram_{words}x{bits}_{ports.lower()}_w{lanes}'
        if name in self.done:
            return name
        marks = []
        for corner in ('tt', 'ss', 'ff'):
            kit = dict(self.model, corner=corner)
            cell = self.drawn.get(name)
            ref = self.times(corner)
            base = self.model['t0'] + 256 * self.model['t_row'] + 64 * self.model['t_col']  # the model's own 512x32
            # Every constant of the model grows as the drawn 512x32 did against the model.
            kit['speed'] = ref['access'] / base
            kit['t_restore'] = (ref['cycle'] - ref['access']) / kit['speed']
            t = cell.get(corner) if cell else None
            if cell:
                kit['max_cols'] = 4 * bits  # only its LIB is used
            if t:
                kit.update(t0=t['access'] / kit['speed'], t_row=0, t_col=0, t_restore=(t['cycle'] - t['access']) / kit['speed'])
                marks.append(f'{corner}: access {t["access"]} and cycle {t["cycle"]} ps simulated from layout, setup, hold and loads assumed')
            else:
                marks.append(f'{corner}: assumed, model scaled to the drawn 512x32')
            folder = self.generate(kit, words, bits, ports, lanes)
            with open(f'{folder}/{name}.lib') as f:
                lib = self.rename(f.read(), ports, lanes, r'(bus|pin) \((\w+)\)( \{)')
            volt, temp = self.info['corners'][corner]
            lib = re.sub(r'(voltage : )0\.7;', rf'\g<1>{volt};', re.sub(r'(temperature : )25;', rf'\g<1>{temp};', lib))
            if cell:
                if not os.environ.get('SRAM_KIT'):
                    sys.exit(f'macros: SRAM_KIT is not set: the folder with {cell["lef"]}')
                with open(os.path.join(os.environ['SRAM_KIT'], cell['lef'])) as f:
                    lef = f.read()
                size = re.search(r'\bSIZE ([\d.]+) BY ([\d.]+)', lef)
                lib = re.sub(r'area : [\d.]+;', f'area : {float(size.group(1)) * float(size.group(2)):.3f};', lib, count=1)
                lef = re.sub(rf'\b{cell["cell"]}\b', name, lef)
            else:
                with open(f'{folder}/{name}.lef') as f:
                    lef = self.rename(f.read(), ports, lanes, r'(PIN|END) (\w+)(\b)')
            with open(f'{self.out}/{corner}/{name}.lib', 'w') as f:
                f.write(lib)
        with open(f'{self.out}/lef/{name}.lef', 'w') as f:
            f.write(lef)
        self.done[name] = (words * bits, ('drawn ' + cell['cell'] if cell else 'model') + '; ' + '; '.join(marks))
        return name

    @staticmethod
    def rename(text, ports, lanes, where):
        """The generator's pin names become those of the drawn macros; one lane means no mask pin."""
        if lanes == 1:
            text = re.sub(r'  PIN wm\n.*?  END wm\n', '', text, flags=re.S)
            text = re.sub(r'    pin \(wm\) \{.*?\n    \}\n', '', text, flags=re.S)
        text = text.replace('"clk"', f'"{PINS[ports]["clk"]}"')
        return re.sub(where, lambda m: m.group(0).replace(m.group(2), PINS[ports][m.group(2)]) if m.group(2) in PINS[ports] else m.group(0), text)

    def fits(self, words, bits, lane):
        """A drawn macro that divides this one-port memory: whole words, whole mask lanes."""
        for name, cell in sorted(self.drawn.items(), key=lambda x: -x[1]['words'] * x[1]['bits']):
            if words % cell['words'] == 0 and bits % cell['bits'] == 0 and lane % cell['mask_bits'] == 0:
                return cell['words'], cell['bits'], cell['bits'] // cell['mask_bits']


def split(views, words, bits, lanes, ports):
    """Words, bits and mask lanes of one macro, macros deep, and the first memory bit of each macro across."""
    lane = bits // lanes
    fit = views.fits(words, bits, lane) if ports == '1RW' else None
    if fit:
        return (*fit, words // fit[0], [x * fit[1] for x in range(bits // fit[1])])
    mw = min(1 << ram_table.log2up(words), 2048)
    widest = min(256, 320 // max(1, mw // 256))
    deep = math.ceil(words / mw)
    if lane <= widest:
        per = math.ceil(lanes / math.ceil(bits / (widest // lane * lane)))
        return mw, per * lane, per, deep, [x * per * lane for x in range(math.ceil(lanes / per))]
    parts = math.ceil(lane / widest)
    mb = math.ceil(lane / parts)
    return mw, mb, 1, deep, [i * lane + j * mb for i in range(lanes) for j in range(parts)]


def emit(module, shapes, views, expect, single):
    address = ['addr'] if module == 'VX_sp_ram_asic' else ['waddr', 'raddr']
    o = ['// Written by hw/syn/layout/macros.py. Do not edit.', f'module {module} #(parameter DATAW = 1, parameter SIZE = 1, parameter WRENW = 1, parameter ADDRW = $clog2(SIZE)) (',
         '  input wire clk, input wire reset, input wire read, input wire write, input wire [WRENW-1:0] wren,'] + [f'  input wire [ADDRW-1:0] {a},' for a in address]
    o += ['  input wire [DATAW-1:0] wdata, output wire [DATAW-1:0] rdata);', '  generate']
    word = 'if'
    for (words, bits, lanes), n in sorted(shapes.items()):
        one = len(address) == 1 or (words, bits, lanes) in single
        ports = '1RW' if one else '1R1W'
        p = PINS[ports]
        mw, mb, ml, deep, first = split(views, words, bits, lanes, ports)
        name = views.add(mw, mb, ports, ml)
        expect[name] += n * deep * len(first)
        lane, aw, maw, wide = bits // lanes, ram_table.log2up(words), ram_table.log2up(mw), len(first)
        o.append(f'  {word} (SIZE == {words} && DATAW == {bits} && WRENW == {lanes}) begin : g_{words}x{bits}_w{lanes}')
        word = 'end else if'
        o.append(f'    wire [{mb * wide * deep - 1}:0] q;')
        if one:
            o.append(f'    wire [{aw - 1}:0] a = ' + ('addr;' if len(address) == 1 else 'write ? waddr : raddr;'))
        row = '0'
        if deep > 1:
            o += [f'    reg [{aw - 1}:{maw}] row;', f'    always @(posedge clk) if (read) row <= {address[-1]}[{aw - 1}:{maw}];']
            row = 'row'
        for x, low in enumerate(first):
            end = min(low + mb, bits, (low // lane + 1) * lane if mb < lane else bits)  # a macro inside one lane never reaches into the next
            pad = low + mb - end
            o.append(f'    wire [{mb - 1}:0] d{x} = ' + (f"{{{pad}'b0, wdata[{end - 1}:{low}]}};" if pad else f'wdata[{end - 1}:{low}];'))
            o.append(f'    wire [{mb - 1}:0] q{x} = q[({row} * {wide} + {x}) * {mb} +: {mb}];')
            o.append(f'    assign rdata[{end - 1}:{low}] = q{x}[{end - low - 1}:0];')
            size = mb // ml
            mask = [f'wren[{(low + i * size) // lane}]' if low + i * size < end else "1'b0" for i in range(ml)]
            for y in range(deep):
                def at(port):
                    return f' && {port}[{aw - 1}:{maw}] == {y}' if deep > 1 else ''

                def low_bits(port):
                    return f'{port}[{maw - 1}:0]' if aw >= maw else port
                write = 'write' if ml > 1 else f'(write && {mask[0]})'
                if one:
                    pins = {'ce': f'(read || {write}){at("a")}', 'we': 'write', 'a': low_bits('a')}
                else:
                    pins = {'re': f'~(read{at("raddr")})', 'ra': low_bits('raddr'), 'we': f'~({write}{at("waddr")})', 'wa': low_bits('waddr')}
                if ml > 1:
                    pins['wm'] = '{' + ', '.join(reversed(mask)) + '}'
                pins.update(clk='clk', d=f'd{x}', q=f'q[{(y * wide + x) * mb} +: {mb}]')
                o.append(f'    {name} m_{y}_{x} (' + ', '.join(f'.{p[k]}({v})' for k, v in pins.items()) + ');')
    o += [('  end else begin' if shapes else '  if (1) begin') + ' : g_no_macro', f'    {module}_shape_has_no_macro #(.SIZE(SIZE), .DATAW(DATAW), .WRENW(WRENW)) missing ();',
          '  end', '  endgenerate', 'endmodule', '']
    return '\n'.join(o)


def main():
    tree, top, out, must, single = sys.argv[1:6]
    single = {tuple(int(x) for x in s.split('x')) for s in single.split() if s != '-'}
    shutil.rmtree(out, ignore_errors=True)
    found, used = elaborated(tree, top)
    missing = [m for m in must.split() if m != '-' and m not in used]
    if missing:
        sys.exit('macros: not in the elaborated design: ' + ' '.join(missing))
    views, expect = Views(out), collections.Counter()
    with open(out + '/shapes.txt', 'w') as f:
        for (module, *shape), n in sorted(found.items()):
            f.write(f'{n} x {module} ' + ' '.join(f'{p} {v}' for p, v in zip(ARRAYS[module], shape)) + '\n')
    for module in ('VX_dp_ram_asic', 'VX_sp_ram_asic'):
        shapes = {k[1:]: n for k, n in found.items() if k[0] == module}
        with open(f'{out}/rtl/{module}.v', 'w') as f:
            f.write(emit(module, shapes, views, expect, single))
    _, rows = ram_table.read([SRAM + '/macros.tsv', HERE + '/rams.tsv'], 'asap7')
    mine = {}
    for (module, *shape), n in found.items():
        if module == 'VX_ram_array':
            words, bits, lanes, one = shape
            key = (words, bits, lanes, '1RW' if one else '1R1W')
            if key not in rows:
                sys.exit(f'macros: neither macros.tsv nor layout/rams.tsv has an asap7 row for {key}')
            r = mine[key] = rows[key]
            name = r.cell = views.add(r.mwords, r.mbits, r.ports, r.macro_lanes)
            expect[name] += n * r.deep * r.wide
    if mine:
        with open(out + '/rtl/VX_ram_array.v', 'w') as f:
            f.write(ram_table.emit(mine, 'asap7'))
    with open(out + '/expect.txt', 'w') as f, open(out + '/marks.txt', 'w') as g:
        for name in sorted(expect):
            f.write(f'{name} {expect[name]} {views.done[name][0]}\n')
            g.write(f'{name}: {views.done[name][1]}\n')
    shutil.rmtree(out + '/tmp')
    print(f'{sum(expect.values())} macros, {sum(n * views.done[m][0] for m, n in expect.items())} bits')


if __name__ == '__main__':
    main()
