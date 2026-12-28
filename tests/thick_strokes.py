#!/usr/bin/env python3
"""Lines stroked wider than their segments are long, rings and curls, against the answer worked out point by point.

    python3 tests/thick_strokes.py ./build/boquitapdf
"""
import math
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

CELL, GRID, SCALE, SUB, SHEETS, MOST_MEAN, MOST_BAD = 60, 6, 2, 6, 2, 0.3, 40


def line(r):
    """A ring, a curl or a zigzag around the middle of its cell: points, closed or not, half the width, the join."""
    kind, w = r.randrange(3), r.uniform(1, 9)
    if kind == 0:
        n, size, turn = r.randrange(3, 13), r.uniform(0.3, 1.8) * w, r.uniform(0, 7)
        p = [(size * math.cos(turn + 2 * math.pi * i / n), size * math.sin(turn + 2 * math.pi * i / n)) for i in range(n)]
    elif kind == 1:
        p, a, bend, step = [(0, 0)], r.uniform(0, 7), r.uniform(-0.5, 0.5), w * r.uniform(0.1, 1.0)
        for _ in range(24):
            a += bend + r.uniform(-0.15, 0.15)
            p.append((p[-1][0] + step * math.cos(a), p[-1][1] + step * math.sin(a)))
    else:
        step = w * r.uniform(0.2, 1.2)
        p = [(i * step * 0.7, (i % 2) * step * r.uniform(0.3, 1.5)) for i in range(12)]
    p = np.array(p)
    p -= (p.max(0) + p.min(0)) / 2
    most = np.abs(p).max()
    if most > CELL / 2 - 3 * w:
        k = (CELL / 2) / (most + 3 * w)
        p, w = p * k, w * k
    return np.round(p + CELL / 2, 4), kind == 0 or r.random() < 0.3, round(w, 4), r.choice([0, 2])


def ink(p, closed, w, join, x, y):
    """Which points are in the rectangle of a segment or in the wedge of a join."""
    out = np.zeros(x.shape, bool)
    q = [p[0]] + [b for a, b in zip(p, p[1:]) if (a != b).any()]
    n = len(q)
    segs = [(q[i], q[(i + 1) % n]) for i in range(n if closed else n - 1)]
    u = [(b - a) / np.hypot(*(b - a)) for a, b in segs]
    for (a, b), d in zip(segs, u):
        s, t = (x - a[0]) * d[0] + (y - a[1]) * d[1], (y - a[1]) * d[0] - (x - a[0]) * d[1]
        out |= (s >= 0) & (s <= np.hypot(*(b - a))) & (np.abs(t) <= w)
    for i in range(0 if closed else 1, len(segs)):
        d, e, v = u[i - 1], u[i], segs[i][0]
        cross, both = d[0] * e[1] - d[1] * e[0], 1 + d @ e
        if abs(cross) < 1e-9:
            continue
        side = -math.copysign(w, cross)  # the outside of the turn
        a, b = v + side * np.array([-d[1], d[0]]), v + side * np.array([-e[1], e[0]])
        poly = [v, a, v + (a + b - 2 * v) / both, b] if join == 0 and 100 * both >= 2 else [v, a, b]
        c = [(k[0] - h[0]) * (y - h[1]) - (k[1] - h[1]) * (x - h[0]) for h, k in zip(poly, poly[1:] + poly[:1])]
        out |= np.logical_and.reduce([k >= 0 for k in c]) | np.logical_and.reduce([k <= 0 for k in c])
    return out


def main():
    exe, side = os.path.abspath(sys.argv[1]), CELL * GRID
    px = CELL * SCALE
    at = (np.arange(px * SUB) + 0.5) / (SCALE * SUB)
    x, y = np.meshgrid(at, CELL - at)
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for sheet in range(SHEETS):
            r = random.Random(sheet)
            lines, ops = [line(r) for _ in range(GRID * GRID)], ['10 M']
            for i, (p, closed, w, join) in enumerate(lines):
                gx, gy = i % GRID * CELL, (GRID - 1 - i // GRID) * CELL
                ops.append('q %d %d %d %d re W n 1 0 0 1 %d %d cm %.4f w %d j ' % (gx, gy, CELL, CELL, gx, gy, 2 * w, join) +
                           ' '.join('%.4f %.4f %s' % (*v, 'l' if k else 'm') for k, v in enumerate(p)) + (' s Q' if closed else ' S Q'))
            body = '\n'.join(ops).encode()
            objs = [b'<</Type/Catalog/Pages 2 0 R>>', b'<</Type/Pages/Kids[3 0 R]/Count 1>>',
                    b'<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d %d]/Contents 4 0 R>>' % (side, side),
                    b'<</Length %d>>stream\n' % len(body) + body + b'\nendstream']
            pdf, off = b'%PDF-1.4\n', []
            for i, o in enumerate(objs, 1):
                off.append(len(pdf))
                pdf += b'%d 0 obj' % i + o + b'endobj\n'
            tail = b'xref\n0 5\n0000000000 65535 f \n' + b''.join(b'%010d 00000 n \n' % o for o in off)
            path = os.path.join(tmp, 'a.pdf')
            with open(path, 'wb') as f:
                f.write(pdf + tail + b'trailer<</Size 5/Root 1 0 R>>startxref\n%d\n%%%%EOF' % len(pdf))
            subprocess.run([exe, path, str(side * SCALE), os.path.join(tmp, 'o'), '1'], check=True, stdout=subprocess.DEVNULL)
            with open(os.path.join(tmp, 'o_p1.ppm'), 'rb') as f:
                raw = f.read()
            got = np.frombuffer(raw, np.uint8, -1, raw.index(b'255\n') + 4).reshape(side * SCALE, side * SCALE, 3)[..., 0].astype(float)
            for i, l in enumerate(lines):
                want = 255 * (1 - ink(*l, x, y).reshape(px, SUB, px, SUB).mean((1, 3)))
                gy, gx = i // GRID * px, i % GRID * px
                d = np.abs(got[gy:gy + px, gx:gx + px] - want)
                if d.mean() > MOST_MEAN or d.max() > MOST_BAD:
                    failed += 1
                    print('sheet %d line %d: mean %.2f worst %.0f' % (sheet, i, d.mean(), d.max()))
    print('%d thick strokes, %d failed' % (SHEETS * GRID * GRID, failed))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
