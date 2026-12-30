#!/usr/bin/env python3
"""A page twice as wide has four times the pixels, and should take about four times as long at most. Where it takes far more, a
method gave up at some size. The two sizes must also give the same drawing.

    python3 tests/grows.py EXE
"""
import math, os, re, subprocess, sys, tempfile
import numpy as np

EXE = os.path.abspath(sys.argv[1])
SMALL, LARGE, MOST = 1000, 3000, 9 * 2.5


def pdf(path, content):
    objs = [b'<</Type/Catalog/Pages 2 0 R>>', b'<</Type/Pages/Kids[3 0 R]/Count 1>>',
            b'<</Type/Page/Parent 2 0 R/MediaBox[0 0 1000 1000]/Contents 4 0 R/Resources<<>>>>',
            b'<</Length %d>>stream\n' % len(content) + content + b'\nendstream']
    out, off = b'%PDF-1.7\n', []
    for i, o in enumerate(objs):
        off.append(len(out))
        out += b'%d 0 obj\n' % (i + 1) + o + b'\nendobj\n'
    at = len(out)
    out += b'xref\n0 5\n0000000000 65535 f \n' + b''.join(b'%010d 00000 n \n' % o for o in off)
    out += b'trailer<</Size 5/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF' % at
    with open(path, 'wb') as f:
        f.write(out)


def circle(x, y, r):
    k = 0.5522847498 * r
    p = lambda *v: ' '.join('%.2f' % c for c in v)
    return ' '.join([p(x + r, y), 'm', p(x + r, y + k, x + k, y + r, x, y + r), 'c', p(x - k, y + r, x - r, y + k, x - r, y), 'c',
                     p(x - r, y - k, x - k, y - r, x, y - r), 'c', p(x + k, y - r, x + r, y - k, x + r, y), 'c h'])


def onion(n):
    out = []
    for i in range(n):
        a = i * 2.399963
        out.append('%s W n %.3f %.3f %.3f rg 0 0 1000 1000 re f' % (circle(500 + 9 * math.cos(a), 500 + 9 * math.sin(a), 480 - 440 * i / n),
                                                                  i % 7 / 6, i % 5 / 4, i % 3 / 2))
    return '\n'.join(out).encode()


def dots(n):
    out, x = ['1 J .3 w'], 12345
    for i in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        a, b = 50 + (x >> 8) % 90000 / 100, 50 + (x >> 4) % 89989 / 100
        if i % 4096 == 0:
            out.append('%.2f %.2f %.2f RG' % (i / n, .2, 1 - i / n))
        out.append('%.2f %.2f m %.2f %.2f l S' % (a, b, a, b))
    return '\n'.join(out).encode()


def draw(path, px, d):
    best = 1e9
    for _ in range(3):
        p = subprocess.run([EXE, path, str(px), os.path.join(d, 'o'), '1'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120)
        best = min(best, float(re.findall(rb'"n":1,"s":([\d.]+)', p.stdout)[0]))
    with open(os.path.join(d, 'o_p1.ppm'), 'rb') as f:
        data = f.read()
    return best, np.frombuffer(data, np.uint8)[-px * px * 3:].reshape(px, px, 3).astype(float)


bad = 0
with tempfile.TemporaryDirectory() as d:
    for name, content in (('clips one within another', onion(4000)), ('dots', dots(400000))):
        path = os.path.join(d, 'a.pdf')
        pdf(path, content)
        (t, a), (u, b) = draw(path, SMALL, d), draw(path, LARGE, d)
        k = LARGE // SMALL
        off = abs(a - b.reshape(SMALL, k, SMALL, k, 3).mean((1, 3))).mean()
        ok = u <= t * MOST + 0.05 and off < 1.0
        bad += not ok
        print('%-26s %4d px %6.0f ms, %4d px %6.0f ms, difference %.3f%s' % (name, SMALL, t * 1e3, LARGE, u * 1e3, off, '' if ok else '  BAD'))
sys.exit(1 if bad else 0)
