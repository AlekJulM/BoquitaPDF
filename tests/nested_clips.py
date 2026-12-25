#!/usr/bin/env python3
"""Thousands of clips one inside another, each with the page painted under it, against the answer worked out point by point.

    python3 tests/nested_clips.py ./build/boquitapdf
"""
import concurrent.futures
import math
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

PAGE, SUB, MOST_MEAN, MOST_BAD = 96, 6, 0.7, 0.002
XY = (np.arange(PAGE * SUB) + 0.5) / SUB
X, Y = (a.astype(np.float32) for a in np.meshgrid(XY, PAGE - XY))


def inside(p, x, y):
    """A star, or a regular polygon: which side of the edge in its direction each point is on."""
    n, (cx, cy), radii, turn = p
    a = (np.arctan2(y - cy, x - cx) - turn) % (2 * math.pi)
    k = np.minimum((a * n / (2 * math.pi)).astype(int), n - 1)
    v = np.array([(cx + radii[i % 2] * math.cos(turn + 2 * math.pi * i / n), cy + radii[i % 2] * math.sin(turn + 2 * math.pi * i / n))
                  for i in range(n + 1)], np.float32)
    p0, p1 = v[k], v[k + 1]
    return (p1[:, 0] - p0[:, 0]) * (y - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (x - p0[:, 0]) > 0


def text(p, r):
    n, (cx, cy), radii, turn = p
    v = [(cx + radii[i % 2] * math.cos(turn + 2 * math.pi * i / n), cy + radii[i % 2] * math.sin(turn + 2 * math.pi * i / n)) for i in range(n)]
    first = r.randrange(n)
    v = v[first:] + v[:first]
    if r.random() < 0.5:
        v.reverse()
    return ' '.join('%.5f %.5f %s' % (*q, 'l' if i else 'm') for i, q in enumerate(v)) + ' h W n'


def case(name, count, seed):
    r = random.Random(seed)
    img = np.ones((PAGE * SUB * PAGE * SUB, 3), np.float32)
    live = np.arange(len(img))
    x, y = X.ravel(), Y.ravel()
    out, saved = [], None
    for i in range(count):
        f = i / count
        turn, away = 2 * math.pi * i / 377, 22 * f if name == 'moves' else 0
        star = name == 'stars' or (name == 'mixed' and i // 200 % 2)
        R = 46 - 30 * f
        c = (48 + away + 3 * math.cos(turn), 48 - away / 2 + 3 * math.sin(turn))
        if name == 'empties' and i == count * 3 // 4:
            c, R = (90, 90), 4
        p = (16 if star else r.choice((6, 12, 16)), c, (R * 1.25, R) if star else (R, R), 0.3 * turn)
        if name == 'saved' and i == count // 2:
            out.append('q')
            saved = live
        out.append(text(p, r))
        live = live[inside(p, x[live], y[live])]
        colour = [round(0.5 + 0.45 * math.sin(k * f + k), 4) for k in (5, 8, 11)]   # little by little, or the points would not be enough
        out.append('%g %g %g rg' % tuple(colour))
        if name == 'partial' and i % 700 == 250:
            out.append('30 20 25 50 re f')
            at = live[(x[live] > 30) & (x[live] < 55) & (y[live] > 20) & (y[live] < 70)]
        else:
            out.append('-5 -5 200 200 re f')
            at = live
        img[at] = colour
        if name == 'saved' and i == count - 1:
            out.append('Q 0.2 0.5 0.1 rg 0 0 96 48 re f')
            img[saved[y[saved] < 48]] = (0.2, 0.5, 0.1)
    want = img.reshape(PAGE, SUB, PAGE, SUB, 3).mean((1, 3)) * 255
    return '\n'.join(out).encode(), want


def pdf(content):
    objs = [b'<< /Type /Catalog /Pages 2 0 R >>', b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
            b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] /Resources << >> /Contents 4 0 R >>' % (PAGE, PAGE),
            b'<< /Length %d >>\nstream\n%s\nendstream' % (len(content), content)]
    out, at = b'%PDF-1.7\n', []
    for i, o in enumerate(objs):
        at.append(len(out))
        out += b'%d 0 obj\n%s\nendobj\n' % (i + 1, o)
    start = len(out)
    out += b'xref\n0 5\n0000000000 65535 f \n' + b''.join(b'%010d 00000 n \n' % a for a in at)
    return out + b'trailer << /Size 5 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n' % start


def run(job):
    exe, name, count, seed = job
    content, want = case(name, count, seed)
    got = []
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'a.pdf')
        with open(path, 'wb') as f:
            f.write(pdf(content))
        for threads in '1', '3', '8':
            subprocess.run([exe, path, str(PAGE), os.path.join(tmp, 'o'), '1'], stdout=subprocess.DEVNULL, timeout=60,
                           env=dict(os.environ, PGB_THREADS=threads))
            with open(os.path.join(tmp, 'o_p1.ppm'), 'rb') as f:
                got.append(f.read()[-PAGE * PAGE * 3:])
    d = np.abs(np.frombuffer(got[0], np.uint8).reshape(PAGE, PAGE, 3) - want)
    mean, far, same = float(d.mean()), float((d.max(2) > 24).mean()), got[0] == got[1] == got[2]
    # After a paint of only a part, or a q, each clip covers a pixel by its own area and no longer by what is left of them all
    loose = 4 if name in ('partial', 'saved') and count > 300 else 1
    ok = mean <= MOST_MEAN * loose and far <= (0.05 if loose > 1 else MOST_BAD) and same
    print('%s %-9s %5d clips: mean %.3f, far %.4f%s' % ('ok  ' if ok else 'FAIL', name, count, mean, far, '' if same else ', the threads change it'), flush=True)
    return ok


def main():
    exe = os.path.abspath(sys.argv[1])
    kinds = 'polygons', 'stars', 'mixed', 'moves', 'partial', 'empties', 'saved'
    jobs = [(exe, name, count, 3 * i + j) for i, name in enumerate(kinds) for j, count in enumerate((40, 300, 3000))]
    with concurrent.futures.ProcessPoolExecutor() as pool:
        good = sum(pool.map(run, jobs))
    print('%d nested clips, %d failed' % (len(jobs), len(jobs) - good))
    return good < len(jobs)


if __name__ == '__main__':
    sys.exit(main())
