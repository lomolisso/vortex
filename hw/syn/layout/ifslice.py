#!/usr/bin/env python3
"""ifslice.py DIR: rewrite slices of interface arrays in the generated sources.

Genus refuses x_if[A +: N] and accepts x_if[A : A+N-1]. Both name the same elements: every interface array here is
declared [N], which counts upwards."""
import glob
import re
import sys

count = 0
for path in glob.glob(sys.argv[1] + '/*.sv'):
    with open(path, errors='replace') as f:
        text = f.read()
    out, done = [], 0
    for m in re.finditer(r'\b\w+_if\s*\[', text):
        if m.start() < done:
            continue
        depth, at, plus = 1, m.end(), None
        while depth:
            c = text[at]
            if c in '[({':
                depth += 1
            elif c in '])}':
                depth -= 1
            elif depth == 1 and text.startswith('+:', at):
                plus = at
            at += 1
        if plus is None or re.match(r'\s*\.', text[at:at + 5]):
            continue
        low, n = text[m.end():plus].strip(), text[plus + 2:at - 1].strip()
        out += [text[done:m.end()], f'({low}) : ({low}) + ({n}) - 1]']
        done = at
        count += 1
    if out:
        with open(path, 'w') as f:
            f.write(''.join(out) + text[done:])
print('interface slices rewritten:', count)
