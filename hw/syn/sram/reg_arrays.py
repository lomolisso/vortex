#!/usr/bin/env python3
"""Memory arrays that synthesis builds from flip-flops, whatever module or wrapper they are written in.

  reg_arrays.py names FILE [--head TEXT] [--area RPT]
      FILE: the full name of every register bit, one per line (DC). RPT: DC's area report of the finished design;
      no name beside sequential cells means that the names were not found, not that there are no registers.
  reg_arrays.py json  FILE --top TOP [--head TEXT]   FILE: yosys' write_json, after `proc` and before `memory`

One line per array with module path, words x bits and "flip-flops"; the last line is the sum.
An array counts as a memory from 64 words and 2048 bits on, the limits of RAM_IS_LARGE in VX_platform.vh.
Everything else of 2048 bits or more is listed too: arrays of fewer words, rows of a generate loop, and vectors, which
may be flattened arrays or wide pipeline registers. Names cannot tell these apart, nor a pipeline register of 64 lanes
from a memory. An array whose rows are instances of another module only shows in the sum of all register bits.
Registers are counted before optimisation.
"""
import argparse, collections, json, re, sys

WORDS, BITS = 64, 2048
INDEX = re.compile(r'\[([^\][]*)\]')
TAIL = re.compile(r'((?:\[[^\][]*\])*)$')


class Module:
    """The registers of one module: a name and its indices per bit, or a whole array at once."""
    def __init__(self):
        self.groups = {}  # name with generate indices -> [bits, one set of values per index]
        self.arrays = []  # (name, words, bits, indices)

    def add(self, leaf, n=1):
        tail = TAIL.search(leaf)
        name, index = leaf[:tail.start()], INDEX.findall(tail.group(1))
        group = self.groups.setdefault(name, [0, []])
        group[0] += n
        while len(group[1]) < len(index):
            group[1].append(set())
        for values, i in zip(group[1], index):
            values.add(i)

    def close(self):
        """Arrays first; what is left over is merged over the generate loops of the module."""
        self.large = [(re.sub('_reg$', '', name), words, bits, '') for name, words, bits in self.arrays if words >= WORDS and bits >= BITS]
        self.total = sum(a[2] for a in self.arrays) + sum(g[0] for g in self.groups.values())
        rest = [(name, bits, [words, bits // words]) for name, words, bits in self.arrays if words < WORDS or bits < BITS]
        for name, (bits, index) in self.groups.items():
            sizes = [len(values) for values in index]
            words = next((n for n in sizes[:-1] if n >= WORDS), 0)
            if words and bits >= BITS:
                shape = ' x '.join(map(str, sizes)) if len(sizes) > 2 else ''
                self.large.append((re.sub('_reg$', '', name), words, bits, shape))
            else:
                rest.append((name, bits, sizes))
        merged = {}
        for name, bits, sizes in rest:
            loops = INDEX.findall(name)
            group = merged.setdefault(INDEX.sub('[*]', name), [0, [set() for _ in loops], []])
            group[0] += bits
            for values, i in zip(group[1], loops):
                values.add(i)
            group[2] = max(group[2], sizes)
        self.rest = [(re.sub('_reg$', '', name), bits, ' x '.join(map(str, [len(v) for v in loops] + sizes)))
                     for name, (bits, loops, sizes) in merged.items() if bits >= BITS]
        return self


def from_names(path):
    modules = collections.defaultdict(Module)
    with open(path) as f:
        for line in f:
            where, _, leaf = line.strip().rpartition('/')
            if leaf:
                modules[where].add(leaf)
    for where, module in modules.items():
        yield where, module.close()


STORE = re.compile(r'\$_?\w*(dff|latch|sr)|\$_?ff', re.I)


def from_json(path, top):
    with open(path) as f:
        design = json.load(f)['modules']
    if top not in design:
        sys.exit(f'reg_arrays: {path} has no module {top}')
    memo = {}

    def module(name):
        if name not in memo:
            body, m, inside = design[name], Module(), []
            cells = body['cells'].items()
            black = int(str(body.get('attributes', {}).get('blackbox', '0')), 2)
            stores, written = [], set()
            for cell, c in cells if not black else ():
                if c['type'] in design:
                    inside.append((cell, c['type']))
                elif c['type'].startswith(('$memwr', '$mem_v2')) or c['type'] == '$mem':
                    written.add(c['parameters']['MEMID'].lstrip('\\'))
                elif STORE.match(c['type']):
                    stores += [b for b in c['connections']['Q'] if isinstance(b, int)]
            for mem, a in body.get('memories', {}).items():
                if mem.lstrip('\\') in written:
                    m.arrays.append((mem, a['size'], a['size'] * a['width']))
            # A bit has many names. A word of an array comes first, then the widest name of the source.
            nets = sorted(body['netnames'].items(), key=lambda n: (n[1]['hide_name'], not n[0].endswith(']'), -len(n[1]['bits']), n[0]))
            stored, names = set(stores), {}
            for net, a in nets if stores else ():
                for i, b in enumerate(a['bits']):
                    if b in stored:
                        names.setdefault(b, f'{net}[{i}]')
            for b in stores:
                m.add(names.get(b, 'unnamed'))
            memo[name] = m.close(), inside
        return memo[name]

    todo = [('', top)]
    while todo:
        where, name = todo.pop()
        m, inside = module(name)
        yield where, m
        todo += [(f'{where}/{cell}' if where else cell, kind) for cell, kind in inside]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('kind', choices=['names', 'json'])
    p.add_argument('file')
    p.add_argument('--top')
    p.add_argument('--head', default='')
    p.add_argument('--area')
    a = p.parse_args()
    if a.kind == 'json' and not a.top:
        p.error('json needs --top')
    large, rest, total = collections.Counter(), collections.Counter(), 0
    for where, module in from_json(a.file, a.top) if a.kind == 'json' else from_names(a.file):
        total += module.total
        path = INDEX.sub('[*]', where) + '/' if where else ''
        for name, words, bits, shape in module.large:
            large[path + INDEX.sub('[*]', name), words, bits, shape] += 1
        for name, bits, shape in module.rest:
            rest[path + name, bits, shape] += 1
    if a.area:
        with open(a.area) as f:
            cells = re.search(r'^Number of sequential cells:\s*(\d+)', f.read(), re.M)
        if not cells:
            sys.exit(f'ERROR: {a.area} does not count the sequential cells')
        if not total and int(cells.group(1)):
            sys.exit(f'ERROR: {a.file} names no register, {a.area} has {cells.group(1)} sequential cells')

    def times(n):
        return f', {n} times' if n > 1 else ''
    for (name, bits, shape), n in sorted(rest.items(), key=lambda x: (-x[0][1] * x[1], x[0])):
        print(f'  other: {name}: {shape}{times(n)}: {bits * n} bits in flip-flops')
    for (name, words, bits, shape), n in sorted(large.items(), key=lambda x: (-x[0][2] * x[1], x[0])):
        width = f'{bits // words}' if bits % words == 0 else f'{bits / words:.1f}'
        print(f'  memory: {name}: {words} x {width}{" (" + shape + ")" if shape else ""}{times(n)}: {bits * n} bits in flip-flops')
    print(f'{a.head + ": " if a.head else ""}{sum(large.values())} memory arrays with {sum(k[2] * n for k, n in large.items())} bits became '
          f'flip-flops; {sum(rest.values())} other registers of {BITS} bits or more with {sum(k[1] * n for k, n in rest.items())} bits; '
          f'{total} register bits in all')


if __name__ == '__main__':
    main()
