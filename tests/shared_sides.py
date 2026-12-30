#!/usr/bin/env python3
"""Opaque shapes that share a side, all of it or only a part, and pictures painted in pieces, each within its own rectangle.
Together they cover the pixels that their sides go through, so the background must not be seen between them. Against the same
page resolved at 256 points in each pixel. With one thread and with three it has to be the same.
Usage: shared_sides.py CLI [pages of each kind]"""
import os
import subprocess
import sys
import tempfile

import numpy as np

SIDE, FINE = 120, 16
AT = np.arange(SIDE * FINE)
MOVED = AT * 0.6180339887 % 1.0  # the points of a pixel are not in line, for sides that are upright or level
X, Y = (AT[None, :] + MOVED[:, None]) / FINE, (AT[:, None] + MOVED[None, :]) / FINE


def write_pdf(path, body):
    objects = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
               b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d %d]/Contents 4 0 R/Resources<<>>>>" % (SIDE, SIDE),
               b"<</Length %d>>stream\n" % len(body) + body + b"\nendstream"]
    out, at = b"%PDF-1.7\n", []
    for i, o in enumerate(objects):
        at.append(len(out))
        out += b"%d 0 obj" % (i + 1) + o + b"endobj\n"
    end = len(out)
    out += b"xref\n0 5\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % k for k in at)
    with open(path, "wb") as f:
        f.write(out + b"trailer<</Size 5/Root 1 0 R>>startxref %d\n%%%%EOF" % end)


def paint(seen, outlines, even_odd, color):
    """The points of the page that are inside take the color"""
    v = np.concatenate(outlines)
    x0, y0 = np.maximum(np.floor(v.min(0) * FINE).astype(int) - 1, 0)
    x1, y1 = np.minimum(np.ceil(v.max(0) * FINE).astype(int) + 1, SIDE * FINE)
    x, y = X[y0:y1, x0:x1], Y[y0:y1, x0:x1]
    turns = np.zeros(x.shape, np.int32)
    for p in outlines:
        for (ax, ay), (bx, by) in zip(p, np.roll(p, -1, 0)):
            if ay != by:
                turns += np.where((y >= min(ay, by)) & (y < max(ay, by)) & (ax + (y - ay) * (bx - ax) / (by - ay) > x), 1 if by > ay else -1, 0)
    seen[y0:y1, x0:x1][(turns & 1) == 1 if even_odd else turns != 0] = color


def mesh(rng, n, side, noise):
    p = np.stack(np.meshgrid(np.arange(n + 1), np.arange(n + 1)), -1).astype(float)
    p += rng.uniform(-noise, noise, p.shape)
    a = rng.uniform(0, 6.28)
    p = ((p - n / 2) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])) * side + 60 + rng.uniform(-1, 1, 2)
    out = []
    for j in range(n):
        for i in range(n):
            q = [p[j, i], p[j, i + 1], p[j + 1, i + 1], p[j + 1, i]]
            out += [[np.array([q[0], q[1], q[2]])], [np.array([q[0], q[2], q[3]])]] if rng.random() < 0.5 else [[np.array(q)]]
    return out


def fan(rng):
    c, n = rng.uniform(40, 80, 2), rng.integers(3, 12)
    t, r = np.sort(rng.uniform(0, 6.283, n)), rng.uniform(20, 55, n)
    v = c + np.stack([r * np.cos(t), r * np.sin(t)], 1)
    return [[np.array([c, v[i], v[(i + 1) % n]])] for i in range(n)]


def repeated(rng):
    n = rng.integers(3, 9)
    t = np.sort(rng.uniform(0, 6.283, n))
    p = 60 + np.stack([rng.uniform(15, 50, n) * np.cos(t), rng.uniform(15, 50, n) * np.sin(t)], 1)
    return [[p] for _ in range(rng.integers(2, 6))]


def holes(rng):
    outer = 60 + np.array([[-45, -40], [42, -44], [47, 41], [-41, 46]]) + rng.uniform(-4, 4, (4, 2))
    hole = 60 + np.array([[-20, -18], [22, -21], [17, 23], [-24, 19]]) + rng.uniform(-4, 4, (4, 2))
    return [[outer, hole[::-1]], [hole if rng.random() < 0.5 else hole[::-1]]]


def strips(rng):
    a = rng.uniform(0.05, 1.5)
    d, q = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    x = np.cumsum(rng.uniform(0.15, 3, 40))
    x -= x.mean()
    return [[np.array([60 + q * x[i] - d * 45, 60 + q * x[i + 1] - d * 45, 60 + q * x[i + 1] + d * 45, 60 + q * x[i] + d * 45])] for i in range(39)]


def covered(rng):
    f = mesh(rng, 3, 22, 0.2)
    return f + [[k[0]] for k in f if rng.random() < 0.5]


def with_rectangles(rng):
    x, y0, y1, out = np.sort(rng.uniform(10, 110, 6)), rng.uniform(20, 30), rng.uniform(80, 95), []
    for a, b in zip(x, x[1:]):
        out.append([np.array([[a, y0], [b, y0], [b, y1], [a, y1]])])
        out.append([np.array([[a, y1], [b, y1], [(a + b) / 2, y1 + 15]])])
    return out


def in_part(rng):
    a, out = rng.uniform(0.1, 1.4), []
    d, q = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    for k in range(-3, 3):
        c = np.concatenate([[-50], np.sort(rng.uniform(-45, 45, 4)), [50]])
        for u, v in zip(c, c[1:]):
            out.append([60 + np.array([q * k * 9 + d * u, q * k * 9 + d * v, q * (k + 1) * 9 + d * v, q * (k + 1) * 9 + d * u])])
    return out


def curves(rng):
    t = np.linspace(0, 1, 33)[:, None]
    p = [60 + rng.uniform(-1, 1, 2) + np.array(v) * rng.uniform(0.9, 1.1) for v in ((-40, 0), (-20, 45), (20, -45), (40, 0))]
    c = (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t * t * p[2] + t ** 3 * p[3]
    return [[np.concatenate([c, [[100, 110], [20, 110]]])], [np.concatenate([c, [[100, 8], [20, 8]]])]]


def pieces(rng):
    """Rectangles in a row or in a column, to be clips. What is painted in them goes all over"""
    cuts, a, b = np.cumsum(rng.uniform(2, 14, 7)) + rng.uniform(4, 9), rng.uniform(10, 40), rng.uniform(60, 100)
    level = rng.random() < 0.5
    box = lambda u, v: np.array([[u, a], [v, a], [v, b], [u, b]] if level else [[a, u], [b, u], [b, v], [a, v]])
    return [[box(u, v)] for u, v in zip(cuts, cuts[1:])]


KINDS = {  # and the most that a page of each may be off by, the mean of its levels
    "mesh": (lambda r: mesh(r, 5, 17, 0.25), 0.1), "fine mesh": (lambda r: mesh(r, 16, 3.3, 0.2), 0.2),
    "tiny mesh": (lambda r: mesh(r, 14, 0.7, 0.15), 0.3), "fan": (fan, 0.05), "repeated": (repeated, 0.03), "holes": (holes, 0.05),
    "strips": (strips, 0.35), "covered": (covered, 0.06), "with rectangles": (with_rectangles, 0.08), "in part": (in_part, 0.12),
    "curves": (curves, 0.03), "pieces": (pieces, 0.03),
}


def page(rng, kind):
    shapes = KINDS[kind][0](rng)
    seen, even_odd, out = np.full((SIDE * FINE, SIDE * FINE, 3), 255, np.uint8), rng.random() < 0.3, b""
    if rng.random() < 0.5:
        c = rng.integers(0, 256, 3)
        out += b"%.4f %.4f %.4f rg 0 0 %d %d re f\n" % (*(c / 255), SIDE, SIDE)
        seen[:] = c
    for k in rng.permutation(len(shapes)) if kind != "covered" else range(len(shapes)):
        c = rng.integers(0, 256, 3)
        lines = [np.round(p, 3) for p in shapes[k]]
        lines = [p[::-1] if len(lines) == 1 and rng.random() < 0.5 else p for p in lines]
        paint(seen, lines, even_odd, c)
        path = b" h ".join(b" ".join(b"%.3f %.3f %s" % (x, SIDE - y, b"l" if i else b"m") for i, (x, y) in enumerate(p)) for p in lines) + b" h "
        ink = b"%.4f %.4f %.4f rg " % tuple(c / 255)
        if kind == "pieces":
            once = b"0 0 m 400 -3 l 400 400 l -5 400 l f "
            under = b"%.4f %.4f %.4f rg " % tuple(rng.random(3)) + once if rng.random() < 0.5 else b""
            out += b"q " + path + b"W n " + under + ink + once + b"Q\n"
        else:
            out += ink + path + (b"f*\n" if even_odd else b"f\n")
    return out, seen.reshape(SIDE, FINE, SIDE, FINE, 3).mean((1, 3), dtype=float)


def main():
    cli, pages, failed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4, 0
    with tempfile.TemporaryDirectory() as tmp:
        pdf, base = os.path.join(tmp, "a.pdf"), os.path.join(tmp, "a")

        def draw(threads):
            subprocess.run([cli, pdf, str(SIDE), base, "1"], stdout=subprocess.DEVNULL, check=True, env=dict(os.environ, PGB_THREADS=str(threads)))
            with open(base + "_p1.ppm", "rb") as f:
                return np.frombuffer(f.read()[-SIDE * SIDE * 3:], np.uint8).reshape(SIDE, SIDE, 3)

        for kind, (_, most) in KINDS.items():
            worst = 0.0
            for seed in range(pages):
                body, right = page(np.random.default_rng([seed, len(kind)]), kind)
                write_pdf(pdf, body)
                one = draw(1)
                if not np.array_equal(one, draw(3)):
                    print("%s %d: it depends on the threads" % (kind, seed))
                    failed += 1
                worst = max(worst, float(np.abs(one - right).mean()))
            print("%-16s %.3f of %.2f%s" % (kind, worst, most, "" if worst <= most else "  WRONG"))
            failed += worst > most
    print("shared sides: %s" % ("all right" if not failed else "%d wrong" % failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
