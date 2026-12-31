#!/usr/bin/env python3
"""Compare the console of the printf program byte for byte with what its tasks write.

check_lines.py LOG TASKS
Task t writes "cid=C: task=t, value=V\\n" with V = 'A' + t modulo 256, and no byte
where V is 0. Rings must not overflow. A write that is lost, torn, late or in the
wrong place shows as a missing, doubled or changed byte in the ring of its hart.
"""
import re
import sys

log = open(sys.argv[1], 'rb').read()
tasks = int(sys.argv[2])
rings = {}
for slot, text in re.findall(rb'#(\d+): ([^\n]*\n)', log):
    rings.setdefault(int(slot), []).append(text)

errors = []
if b' bytes]' in log:
    errors.append('a ring was full: choose fewer tasks')
seen = {}
for slot, texts in sorted(rings.items()):
    ring = b''.join(texts)
    at = 0
    while at < len(ring):
        m = re.compile(rb'cid=(\d+): task=(\d+), value=').match(ring, at)
        value = bytes([(ord('A') + int(m.group(2))) % 256]).replace(b'\0', b'') if m else b''
        if not m or not ring.startswith(value + b'\n', m.end()):
            errors.append('ring %d, byte %d: %r' % (slot, at, ring[at:at + 40]))
            break
        seen[int(m.group(2))] = seen.get(int(m.group(2)), 0) + 1
        at = m.end() + len(value) + 1
for t in range(tasks):
    if seen.get(t, 0) != 1:
        errors.append('task %d written %d times' % (t, seen.get(t, 0)))
errors += ['task %d is not one of the program' % t for t in seen if t >= tasks]
for e in errors[:10]:
    print('ERROR', e)
print('%s: %d of %d lines in %d rings, %d errors'
      % ('FAILED' if errors else 'PASSED', len(seen), tasks, len(rings), len(errors)))
sys.exit(1 if errors else 0)
