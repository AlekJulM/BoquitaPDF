#!/usr/bin/env python3
"""Paths filled and stroked at once with one colour (B), or only stroked, against the same page drawn eight times as big and
averaged. There both paints go one after the other, since their colours are not quite the same number, and what two borders in one
pixel may do to each other is eight times smaller.
Usage: both.py CLI [pages]"""
import math
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

SIDE, FINE = 120, 8
MOST_MEAN, MOST_WORST = 1.6, 20  # over the pixels at the borders, in levels of 255


def ring(rng, cx, cy, r, n, rough):
    """An outline around a point, that does not meet itself"""
    at = sorted(rng.uniform(0, 2 * math.pi) for _ in range(n))
    return [(cx + r * math.cos(a) * rng.uniform(1 - rough, 1), cy + r * math.sin(a) * rng.uniform(1 - rough, 1)) for a in at]


def smooth(p):
    n = len(p)
    out = "%.4f %.4f m" % p[0]
    for i in range(n):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % n], p[(i + 2) % n]
        out += " %.4f %.4f %.4f %.4f %.4f %.4f c" % (b[0] + (c[0] - a[0]) / 6, b[1] + (c[1] - a[1]) / 6,
                                                      c[0] - (d[0] - b[0]) / 6, c[1] - (d[1] - b[1]) / 6, *c)
    return out + " h"


def straight(p):
    return " ".join("%.4f %.4f %s" % (*q, "l" if i else "m") for i, q in enumerate(p)) + " h"


def page(rng):
    kind = rng.choice(["star", "holes", "pile", "knot", "thin", "notch", "tiny"])
    draw, whole = rng.choice([smooth, straight]), rng.random() < 0.7
    cx, cy, r = rng.uniform(25, 95), rng.uniform(25, 95), rng.uniform(8, 34)
    if kind == "star":
        path = [ring(rng, cx, cy, r, rng.randrange(3, 14), 0.8)]
    elif kind == "holes":
        path = [ring(rng, cx, cy, r, 24, 0.1), ring(rng, cx, cy, r * 0.6, 12, 0.4)[::-1], ring(rng, cx, cy, r * 0.2, 7, 0.2)]
    elif kind == "pile":
        path = [ring(rng, cx + rng.uniform(-9, 9), cy + rng.uniform(-9, 9), r * rng.uniform(0.4, 1), rng.randrange(3, 10), 0.5) for _ in range(rng.randrange(2, 6))]
    elif kind == "knot":
        path = [[(cx + rng.uniform(-r, r), cy + rng.uniform(-r, r)) for _ in range(rng.randrange(4, 8))]]
    elif kind == "thin":
        a, w = rng.uniform(0, 6.3), rng.uniform(0.05, 1.5)
        u, v = (math.cos(a) * r, math.sin(a) * r), (-math.sin(a) * w, math.cos(a) * w)
        path = [[(cx - u[0], cy - u[1]), (cx + u[0], cy + u[1]), (cx + u[0] * rng.uniform(0.7, 1) + v[0], cy + u[1] + v[1]), (cx - u[0] + v[0], cy - u[1] + v[1])]]
    elif kind == "notch":
        d = rng.uniform(0.05, 3)
        path = [[(cx - r, cy - 8), (cx + r, cy - 8), (cx + r, cy + 8), (cx + rng.uniform(0.3, 4), cy + 8), (cx, cy - 8 + d), (cx - rng.uniform(0.3, 4), cy + 8), (cx - r, cy + 8)]]
    else:
        path = [ring(rng, cx + 4 * i, cy, rng.uniform(0.2, 2.5), rng.randrange(3, 9), 0.5) for i in range(5)]
    if rng.random() < 0.5:
        path = [p[::-1] for p in path]
    turn, wide = rng.uniform(-0.6, 0.6), rng.choice([1, 1, rng.uniform(0.5, 1.6)])
    pen = ("q %d j %.3f M %.3f w 1 0 0 1 %.4f %.4f cm %.5f %.5f %.5f %.5f 0 0 cm 1 0 0 1 %.4f %.4f cm" % (
        rng.choice([0, 0, 1, 2]), rng.choice([10, 4, 1.5]), rng.choice([0.05, 0.4, 0.9, 1.7, 3, 6]) * rng.uniform(0.8, 1.2), cx, cy,
        wide * math.cos(turn), wide * math.sin(turn), -math.sin(turn), math.cos(turn) * rng.choice([1, -1]), -cx, -cy))
    return "\n".join([pen] + [draw(p) if whole else draw(p)[:-2] for p in path] + [rng.choice(["B", "B", "B*", "S"]) + " Q"])


def pdf(path, content):
    body = content.encode()
    objs = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d %d]/Contents 4 0 R/Resources<<>>>>" % (SIDE, SIDE),
            b"<</Length %d>>stream\n%s\nendstream" % (len(body), body)]
    out, at = b"%PDF-1.7\n", []
    for i, o in enumerate(objs):
        at.append(len(out))
        out += b"%d 0 obj%s endobj\n" % (i + 1, o)
    start = len(out)
    out += b"xref\n0 5\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % a for a in at)
    with open(path, "wb") as f:
        f.write(out + b"trailer<</Size 5/Root 1 0 R>>startxref\n%d\n%%%%EOF" % start)


def draw(cli, path, px, to, threads):
    subprocess.run([cli, path, str(px), to, "1"], check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, PGB_THREADS=str(threads)))
    with open(to + "_p1.ppm", "rb") as f:
        data = f.read()
    return np.frombuffer(data[-px * px * 3:], np.uint8).reshape(px, px, 3)[:, :, 0].astype(np.float32)


def main():
    cli, pages = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100
    failed, means, worst = 0, [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(pages):
            content = page(random.Random(i))
            pdf(tmp + "/one.pdf", "0 g 0 G\n" + content)
            pdf(tmp + "/two.pdf", "0 g 0.0001 G\n" + content)
            got = draw(cli, tmp + "/one.pdf", SIDE, tmp + "/a", 1)
            same = np.array_equal(got, draw(cli, tmp + "/one.pdf", SIDE, tmp + "/b", 3))
            true = draw(cli, tmp + "/two.pdf", SIDE * FINE, tmp + "/c", 2).reshape(SIDE, FINE, SIDE, FINE).mean((1, 3))
            rim = (true > 1) & (true < 254) | (np.abs(got - true) > 2)
            off = np.abs(got - true)[rim]
            mean, most = (float(off.mean()), float(off.max())) if off.size else (0.0, 0.0)
            means.append(mean)
            worst = max(worst, most)
            if not same or mean > MOST_MEAN or most > MOST_WORST:
                failed += 1
                print("page %d: mean %.2f, worst %.0f%s" % (i, mean, most, "" if same else ", and it depends on the threads"))
    print("%d pages, %d failed; mean %.2f, worst pixel %.0f" % (pages, failed, sum(means) / len(means), worst))
    return failed > 0


if __name__ == "__main__":
    sys.exit(main())
