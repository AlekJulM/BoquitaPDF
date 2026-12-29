#!/usr/bin/env python3
"""Groups inside groups inside groups, each layer turned, blended and masked, against the answer worked out point by point:
every point of a pixel goes through the whole tree, and only then are the points averaged.

    python3 tests/trees.py ./build/boquitapdf
"""
import concurrent.futures
import math
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

PAGE, SUB, MOST_MEAN, MOST_BIAS = 120, 12, 0.2, 0.15
LUM = np.array([.3, .59, .11], np.float32)
MODES = ['Normal', 'Multiply', 'Screen', 'Difference', 'Exclusion', 'Darken', 'Lighten', 'Overlay', 'HardLight', 'Luminosity', 'Color']


def set_lum(c, l):
    c = c + (l - c @ LUM)[:, None]
    m, lo, hi = (c @ LUM)[:, None], c.min(1, keepdims=True), c.max(1, keepdims=True)
    c = np.where(lo < 0, m + (c - m) * m / np.maximum(m - lo, 1e-9), c)
    return np.where(hi > 1, m + (c - m) * (1 - m) / np.maximum(hi - m, 1e-9), c)


def blend(mode, b, s):
    hard = lambda b, s: np.where(s <= .5, 2 * b * s, b + (2 * s - 1) - b * (2 * s - 1))
    return {'Normal': lambda: s, 'Multiply': lambda: b * s, 'Screen': lambda: b + s - b * s, 'Difference': lambda: abs(b - s),
            'Exclusion': lambda: b + s - 2 * b * s, 'Darken': lambda: np.minimum(b, s), 'Lighten': lambda: np.maximum(b, s),
            'Overlay': lambda: hard(s, b), 'HardLight': lambda: hard(b, s), 'Luminosity': lambda: set_lum(b, s @ LUM),
            'Color': lambda: set_lum(s, b @ LUM)}[mode]()


def over(b, ab, s, a, mode):
    """Formulas 11.3.6 of ISO 32000: colours are not premultiplied."""
    a, ab = a[:, None], ab[:, None]
    ar = a + ab - a * ab
    k = a / np.maximum(ar, 1e-9)
    return (1 - k) * b + k * ((1 - ab) * s + ab * blend(mode, b, s)), ar[:, 0]


def leaf(r):
    """Rectangles, one over another."""
    return [([r.random() for _ in range(3)], [r.uniform(0, 70), r.uniform(0, 70), r.uniform(8, 60), r.uniform(8, 60)]) for _ in range(r.randint(2, 4))]


def tree(r, depth):
    if depth == 0:
        return leaf(r)
    kids = [tree(r, depth - 1) for _ in range(r.randint(1, 2))]
    out = []
    for _ in range(r.randint(3, 4)):
        turn, s = r.uniform(-.7, .7), r.uniform(.45, .8)
        m = [s * math.cos(turn), s * math.sin(turn), -s * math.sin(turn), s * math.cos(turn), r.uniform(0, 45), r.uniform(0, 45)]
        mask = [r.uniform(0, .6), r.uniform(.5, 1), r.uniform(0, 40), r.uniform(0, 40), 50, 50] if r.random() < .25 else None
        out.append((r.choice(kids), m, r.choice(MODES), r.choice([1, r.uniform(.3, 1)]), mask))
    return out


def paint(node, x, y):
    """Colour and opacity of a group at the points x, y of its own space."""
    c, a = np.zeros((len(x), 3), np.float32), np.zeros(len(x), np.float32)
    for item in node:
        if len(item) == 2:
            rgb, (x0, y0, w, h) = item
            c, a = over(c, a, np.float32(rgb), ((x >= x0) & (x < x0 + w) & (y >= y0) & (y < y0 + h)).astype(np.float32), 'Normal')
            continue
        kid, m, mode, alpha, mask = item
        det = m[0] * m[3] - m[1] * m[2]
        px, py = x - m[4], y - m[5]
        u, v = (m[3] * px - m[2] * py) / det, (m[0] * py - m[1] * px) / det
        s, k = np.zeros_like(c), np.zeros_like(a)
        box = (u >= 0) & (u < 100) & (v >= 0) & (v < 100)
        s[box], k[box] = paint(kid, u[box], v[box])
        k = k * np.float32(alpha)
        if mask:
            out, ins, x0, y0, w, h = mask
            k = k * np.where((x >= x0) & (x < x0 + w) & (y >= y0) & (y < y0 + h), ins, out).astype(np.float32)
        c, a = over(c, a, s, k, mode)
    return c, a


def document(root):
    objs, seen = [b'<</Type/Catalog/Pages 2 0 R>>', b'<</Type/Pages/Kids[3 0 R]/Count 1>>', b''], {}

    def add(head, body):
        objs.append(('<<%s/Length %d>>stream\n%s\nendstream' % (head, len(body), body)).encode())
        return len(objs)

    def form(node):
        if id(node) in seen:
            return seen[id(node)]
        gs, xo, body = '', '', []
        for i, item in enumerate(node):
            if len(item) == 2:
                body.append('%.6f %.6f %.6f rg %.6f %.6f %.6f %.6f re f' % (*item[0], *item[1]))
                continue
            kid, m, mode, alpha, mask = item
            xo += '/X%d %d 0 R' % (i, form(kid))
            soft = ''
            if mask:
                g = add('/Type/XObject/Subtype/Form/BBox[0 0 100 100]/Group<</S/Transparency/CS/DeviceGray>>',
                        '%.6f g 0 0 100 100 re f %.6f g %.6f %.6f %.6f %.6f re f' % tuple(mask))
                soft = '/SMask<</S/Luminosity/G %d 0 R>>' % g
            gs += '/G%d<</ca %.6f/BM/%s%s>>' % (i, alpha, mode, soft)
            body.append('q /G%d gs %.6f %.6f %.6f %.6f %.6f %.6f cm /X%d Do Q' % (i, *m, i))
        seen[id(node)] = add('/Type/XObject/Subtype/Form/BBox[0 0 100 100]/Group<</S/Transparency/I true>>/Resources<</ExtGState<<%s>>/XObject<<%s>>>>' % (gs, xo), '\n'.join(body))
        return seen[id(node)]

    top = form(root)
    page = add('', '.8 .6 1 rg 0 0 %d %d re f q 1.1 0 0 1.1 5 5 cm /R Do Q' % (PAGE, PAGE))
    objs[2] = b'<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d %d]/Contents %d 0 R/Resources<</XObject<</R %d 0 R>>>>>>' % (PAGE, PAGE, page, top)
    out, at = b'%PDF-1.7\n', []
    for i, o in enumerate(objs):
        at.append(len(out))
        out += b'%d 0 obj\n%s\nendobj\n' % (i + 1, o)
    return (out + b'xref\n0 %d\n0000000000 65535 f \n' % (len(objs) + 1) + b''.join(b'%010d 00000 n \n' % a for a in at) +
            b'trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF' % (len(objs) + 1, len(out)))


def right(root):
    xy = ((np.arange(PAGE * SUB) + .5) / SUB).astype(np.float32)
    x, y = (a.ravel() for a in np.meshgrid(xy, PAGE - xy))
    u, v = (x - 5) / 1.1, (y - 5) / 1.1
    s, k = np.zeros((len(x), 3), np.float32), np.zeros(len(x), np.float32)
    box = (u >= 0) & (u < 100) & (v >= 0) & (v < 100)
    s[box], k[box] = paint(root, u[box], v[box])
    c, _ = over(np.tile(np.float32([.8, .6, 1]), (len(x), 1)), np.ones(len(x), np.float32), s, k, 'Normal')
    return c.reshape(PAGE, SUB, PAGE, SUB, 3).mean((1, 3)) * 255


def drawn(exe, pdf, out, threads):
    subprocess.run([exe, pdf, str(PAGE), out, '1'], check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, PGB_THREADS=str(threads)))
    raw = open(out + '_p1.ppm', 'rb').read()
    return np.frombuffer(raw[-PAGE * PAGE * 3:], np.uint8).reshape(PAGE, PAGE, 3)


def main():
    exe = os.path.abspath(sys.argv[1])
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        def one(seed):
            root = tree(random.Random(seed), 2 + seed % 2)
            pdf = os.path.join(tmp, '%d.pdf' % seed)
            with open(pdf, 'wb') as f:
                f.write(document(root))
            img = [drawn(exe, pdf, os.path.join(tmp, '%d_%d' % (seed, t)), t) for t in (1, 2, 5)]
            d = img[0] - right(root)
            return seed, abs(d).mean(), abs(d.mean((0, 1))).max(), all((i == img[0]).all() for i in img)
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            for seed, mean, bias, same in pool.map(one, range(16)):
                ok = mean <= MOST_MEAN and bias <= MOST_BIAS and same
                failed += not ok
                print('%s tree %2d: mean error %.3f (at most %.2f), bias %.3f (at most %.2f)%s' %
                      ('ok  ' if ok else 'FAIL', seed, mean, MOST_MEAN, bias, MOST_BIAS, '' if same else ', changes with the threads'))
    print('trees: %d failed' % failed)
    return failed != 0


if __name__ == '__main__':
    sys.exit(main())
