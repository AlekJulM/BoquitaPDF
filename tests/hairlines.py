#!/usr/bin/env python3
"""Thousands of hairlines in one path, against what they cover.

Lines much thinner than a pixel are added up instead of outlined, and what lies on another line must not count twice. Each page is a
map of lines whose coverage is worked out here on its own: each line is cut lengthwise into strips, and what the lines of a direction
cover of a strip is a union of intervals.

  python3 tests/hairlines.py ./boquitapdf [pages] [seed]
"""
import math
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

SIDE = 200  # of the page, in points and in pixels
TOLERANCE = 4.0  # levels of 255: the crossings, that the answer only estimates
STRIPS = 8


def document(content):
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] /Contents 4 0 R /Resources << >> >>" % (SIDE, SIDE),
               b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content)]
    out, at = bytearray(b"%PDF-1.7\n"), []
    for i, o in enumerate(objects):
        at.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i + 1, o)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(at) + 1) + b"".join(b"%010d 00000 n \n" % x for x in at)
    return bytes(out + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(at) + 1, xref))


def draw(program, content, threads):
    with tempfile.TemporaryDirectory() as folder:
        pdf = os.path.join(folder, "p.pdf")
        with open(pdf, "wb") as f:
            f.write(document(content.encode()))
        subprocess.run([program, pdf, str(SIDE), os.path.join(folder, "o"), "1"], stdout=subprocess.DEVNULL, check=True, timeout=60,
                       env=dict(os.environ, PGB_THREADS=str(threads)))
        with open(os.path.join(folder, "o_p1.ppm"), "rb") as f:
            data = f.read()
    return np.frombuffer(data[-SIDE * SIDE * 3:], np.uint8).reshape(SIDE, SIDE, 3).astype(float)


def add_length(plane, a, b, times=1.0):
    """Adds to each pixel how much of the line from a to b is in it."""
    (x0, y0), (x1, y1) = a, b
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    cuts = {0.0, 1.0}
    for p, d in ((x0, dx), (y0, dy)):
        if d:
            for g in range(math.ceil(min(p, p + d)), math.floor(max(p, p + d)) + 1):
                cuts.add(min(1.0, max(0.0, (g - p) / d)))
    cuts = sorted(cuts)
    for s, t in zip(cuts, cuts[1:]):
        x, y = int(x0 + (s + t) / 2 * dx), int(y0 + (s + t) / 2 * dy)
        if 0 <= x < SIDE and 0 <= y < SIDE:
            plane[y, x] += (t - s) * length * times


def union(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


class Map:
    """Pieces of the lines of two directions, at right angles: (which, place across, from, to)."""

    def __init__(self, r, width):
        self.r, self.width, self.pieces, self.paths = r, width, [], []
        self.angle = r.choice([0.0, r.uniform(0, math.pi)])
        self.u = (math.cos(self.angle), math.sin(self.angle))
        self.v = (-self.u[1], self.u[0])

    def snap(self, at):
        """A place across the lines that is the side of a strip, so that the answer has no rounding."""
        return round(at / self.width * STRIPS) * self.width / STRIPS

    def point(self, s, t):
        return (100 + s * self.u[0] + t * self.v[0], 100 + s * self.u[1] + t * self.v[1])

    def piece(self, way, at, a, b):
        first = round(at / self.width * STRIPS) - STRIPS // 2
        for k in range(STRIPS):
            self.pieces.append((way, first + k, min(a, b), max(a, b)))

    def box(self, x0, y0, x1, y1):
        x0, y0, x1, y1 = (self.snap(q) for q in (x0, y0, x1, y1))
        c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        k = self.r.randrange(4)
        c = c[k:] + c[:k]
        if self.r.random() < 0.5:
            c.reverse()
        self.paths.append((c, True))
        for at in (y0, y1):
            self.piece(0, at, x0, x1)
        for at in (x0, x1):
            self.piece(1, at, y0, y1)

    def line(self, way, at, a, b):
        at = self.snap(at)
        self.paths.append(([(a, at), (b, at)] if way == 0 else [(at, a), (at, b)], False))
        self.piece(way, at, a, b)

    def content(self, paint):
        out = ["1 j %.6f w 0 0 0 RG" % self.width]
        for points, closed in self.paths:
            q = [self.point(*p) for p in points]
            out.append(" ".join("%.6f %.6f %s" % (x, y, "l" if i else "m") for i, (x, y) in enumerate(q)) + (" h" if closed else ""))
        return "\n".join(out + [paint])

    def cover(self):
        lines = {}
        for way, at, a, b in self.pieces:
            lines.setdefault((way, at), []).append((a, b))
        planes = np.zeros((2, SIDE, SIDE))
        for (way, strip), intervals in lines.items():
            at = (strip + 0.5) * self.width / STRIPS
            for a, b in union(intervals):
                p, q = (self.point(a, at), self.point(b, at)) if way == 0 else (self.point(at, a), self.point(at, b))
                add_length(planes[way], (p[0], SIDE - p[1]), (q[0], SIDE - q[1]))
        a, b = np.minimum(planes * self.width / STRIPS, 1.0)
        return a + b - a * b  # they cross at right angles


def grid(m, r):  # boxes apart
    step = r.uniform(1.6, 2.4)
    n = int(140 / step / 2)
    for i in range(-n, n):
        for j in range(-n, n):
            m.box(i * step, j * step, (i + 0.7) * step, (j + 0.7) * step)


def tiles(m, r):  # boxes that share their sides: each side is written twice
    step = r.uniform(1.6, 2.4)
    n = int(140 / step / 2)
    for i in range(-n, n):
        for j in range(-n, n):
            m.box(i * step, j * step, (i + 1) * step, (j + 1) * step)


def bricks(m, r):  # the sides are shared in part
    wide, high = r.uniform(2.5, 4), r.uniform(1.4, 2)
    for j in range(-int(70 / high), int(70 / high)):
        off = r.uniform(0, wide)
        for i in range(-int(70 / wide), int(70 / wide)):
            m.box(i * wide + off, j * high, (i + 1) * wide + off, (j + 1) * high)


def again(m, r):  # the same lines many times, whole and in pieces
    places = [r.uniform(-70, 70) for _ in range(120)]
    for _ in range(6000):
        a = r.uniform(-70, 60)
        m.line(r.randrange(2), r.choice(places), a, a + r.uniform(1, 10))


def loose(m, r):  # short lines wherever
    for _ in range(9000):
        a = r.uniform(-70, 66)
        m.line(r.randrange(2), r.uniform(-70, 70), a, a + r.uniform(1, 4))


def pieces(m, r):  # a few lines, each in a thousand short pieces that overlap
    places = [r.uniform(-70, 70) for _ in range(12)]
    for _ in range(12000):
        a = r.uniform(-70, 69)
        m.line(0, r.choice(places), a, a + r.uniform(0.05, 1))


KINDS = [grid, tiles, bricks, again, loose, pieces]


def side_by_side(r):
    """Pairs of lines less than their width apart: what the two share counts once."""
    width, angle = r.uniform(0.02, 0.05), r.uniform(0, math.pi)
    u, v = (math.cos(angle), math.sin(angle)), (-math.sin(angle), math.cos(angle))
    out, plane = ["%.6f w 0 0 0 RG" % width], np.zeros((SIDE, SIDE))
    for i in range(-36, 36):
        for j in range(-36, 36):
            x, y, d, l = 100 + i * 2.0, 100 + j * 2.0, r.choice([0.25, 0.5, 0.75, 1.0]) * width, r.uniform(1.0, 1.8)
            for k in (0.0, d):
                p = (x + k * v[0], y + k * v[1])
                out.append("%.6f %.6f m %.6f %.6f l" % (*p, p[0] + l * u[0], p[1] + l * u[1]))
            for s in range(STRIPS):
                k = -width / 2 + (s + 0.5) / STRIPS * (width + d)
                p = (x + k * v[0], y + k * v[1])
                add_length(plane, (p[0], SIDE - p[1]), (p[0] + l * u[0], SIDE - (p[1] + l * u[1])), (width + d) / STRIPS)
    return "\n".join(out + ["S"]), np.minimum(plane, 1.0)


def main():
    program = os.path.abspath(sys.argv[1])
    pages = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    failed, worst = 0, 0.0
    for i in range(pages):
        r = random.Random("hairlines:%d:%d" % (seed, i))
        kind = i % (len(KINDS) + 1)
        if kind < len(KINDS):
            m = Map(r, r.choice([0.006, 0.012, 0.024, 0.04, 0.06]))
            KINDS[kind](m, r)
            name, content, cover, lines = KINDS[kind].__name__, m.content("S"), m.cover(), len(m.paths)
        else:
            name, lines = "side_by_side", 2 * 72 * 72
            content, cover = side_by_side(r)
        one, four = draw(program, content, 1), draw(program, content, 4)
        off = np.abs(one[:, :, 0] - 255.0 * (1.0 - cover))
        worst = max(worst, off.max())
        good = off.max() <= TOLERANCE and np.array_equal(one, four)
        failed += not good
        if not good or "-v" in sys.argv:
            print("%3d %-12s %6d lines, off by %.2f at most, %.3f as a mean%s" % (i, name, lines, off.max(), off.mean(),
                  "" if np.array_equal(one, four) else ", and not the same with four threads"))
    print("%d pages of hairlines, off by %.2f levels at most, %d failed" % (pages, worst, failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
