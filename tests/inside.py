#!/usr/bin/env python3
"""What is painted inside clips, one within another or many times within the same one, against points: numpy draws the same
pages with 256 points in each pixel. A pixel at the border of a clip has a part inside and a part outside, and what is
painted later only changes the first: the background must not be seen again through every paint.
Usage: inside.py CLI [pages]"""
import math
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

SIDE, FINE = 96, 16
MOST_MEAN, MOST_BIAS = 2.5, 1.5  # over the pixels at the borders, in levels of 255


def points():
    at = np.arange(SIDE * FINE)
    moved = at * 0.6180339887 % 1.0
    return (at[None, :] + moved[:, None]) / FINE, SIDE - (at[:, None] + moved[None, :]) / FINE


X, Y = points()


def circle(cx, cy, r):
    k = r * 0.5522847498
    p = "%.4f %.4f m %.4f %.4f %.4f %.4f %.4f %.4f c %.4f %.4f %.4f %.4f %.4f %.4f c %.4f %.4f %.4f %.4f %.4f %.4f c %.4f %.4f %.4f %.4f %.4f %.4f c h" % (
        cx + r, cy, cx + r, cy + k, cx + k, cy + r, cx, cy + r, cx - k, cy + r, cx - r, cy + k, cx - r, cy,
        cx - r, cy - k, cx - k, cy - r, cx, cy - r, cx + k, cy - r, cx + r, cy - k, cx + r, cy)
    dx, dy = np.abs(X - cx), np.abs(Y - cy)
    s = np.linspace(0, 1, 2001)[:, None]
    q = (1 - s) ** 3 * [r, 0] + 3 * s * (1 - s) ** 2 * [r, k] + 3 * s * s * (1 - s) * [k, r] + s ** 3 * [0, r]
    return p, np.hypot(dx, dy) < np.interp(np.arctan2(dy, dx), np.arctan2(q[:, 1], q[:, 0]), np.hypot(q[:, 0], q[:, 1]))


def polygon(cx, cy, r, n, turn):
    pts = [(cx + r * math.cos(turn + 2 * math.pi * i / n), cy + r * math.sin(turn + 2 * math.pi * i / n)) for i in range(n)]
    inside = np.ones_like(X, bool)
    for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
        inside &= (bx - ax) * (Y - ay) - (by - ay) * (X - ax) > 0
    return " ".join("%.4f %.4f %s" % (*p, "l" if i else "m") for i, p in enumerate(pts)) + " h", inside


def box(x, y, w, h):
    return "%.4f %.4f %.4f %.4f re" % (x, y, w, h), (X >= x) & (X < x + w) & (Y >= y) & (Y < y + h)


def page(rng):
    seen = np.zeros(X.shape + (3,), np.float32)
    color = lambda: [rng.choice([0, 255, rng.randrange(256)]) for _ in range(3)]
    fill = lambda c: "%s rg" % " ".join("%.6f" % (v / 255) for v in c)
    back = color()
    seen[:] = back
    out = [fill(back), "0 0 %d %d re f" % (SIDE, SIDE)]
    kind = rng.choice(["nested", "nested", "many", "many", "boxes", "crossed"])
    cx, cy, r = rng.uniform(42, 54), rng.uniform(42, 54), rng.uniform(25, 38)
    n, turn = rng.randrange(3, 7), rng.uniform(0, 6.3)
    shape = (lambda dx, dy, dr, dt: circle(cx + dx, cy + dy, r + dr)) if rng.random() < 0.5 else (lambda dx, dy, dr, dt: polygon(cx + dx, cy + dy, r + dr, n, turn + dt))
    clip = np.ones_like(X, bool)
    out.append("q")

    def paint(what):
        c = color()
        path, inside = what
        out.append("%s %s f" % (fill(c), path))
        seen[inside & clip] = c

    if kind == "many":
        path, clip = shape(0, 0, 0, 0)
        out.append(path + " W n")
        for _ in range(rng.randrange(2, 7)):
            paint(rng.choice([box(0, 0, SIDE, SIDE), box(rng.randrange(-20, 40), rng.randrange(-20, 40), 60, 60)]))
    elif kind == "crossed":
        for _ in range(2):
            path, inside = polygon(cx + rng.uniform(-9, 9), cy + rng.uniform(-9, 9), r, rng.randrange(3, 6), rng.uniform(0, 6.3))
            clip = clip & inside
            out.append(path + " W n")
        paint(box(0, 0, SIDE, SIDE))
    else:
        step = rng.choice([0.02, 0.1, 0.4])
        for i in range(rng.randrange(2, 7)):
            if kind == "boxes":
                path, inside = box(*(v + rng.uniform(-step, step) for v in (cx - r, cy - r / 2, 2 * r, r)))
            else:
                path, inside = shape(rng.uniform(-step, step), rng.uniform(-step, step), -step * rng.random(), 0)
            clip = clip & inside
            out.append(path + " W n")
            paint(box(0, 0, SIDE, SIDE))
    out.append("Q")
    part = clip.reshape(SIDE, FINE, SIDE, FINE).mean((1, 3))
    return kind, " ".join(out).encode(), seen.reshape(SIDE, FINE, SIDE, FINE, 3).mean((1, 3)), (part > 0) & (part < 1)


def document(content):
    parts = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Count 1/Kids[3 0 R]>>",
             b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d %d]/Contents 4 0 R/Resources<<>>>>" % (SIDE, SIDE),
             b"<</Length %d>>stream\n%s\nendstream" % (len(content), content)]
    out, at = b"%PDF-1.7\n", []
    for i, p in enumerate(parts):
        at.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i + 1, p)
    start = len(out)
    out += b"xref\n0 5\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % a for a in at)
    return out + b"trailer<</Size 5/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % start


def main():
    cli, pages = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60
    rng, failed, all_of = random.Random(11), 0, {}
    with tempfile.TemporaryDirectory() as d:
        for i in range(pages):
            kind, content, seen, border = page(rng)
            name = os.path.join(d, "p.pdf")
            with open(name, "wb") as f:
                f.write(document(content))
            looks = []
            for threads in ("1", "3"):
                subprocess.run([cli, name, str(SIDE), os.path.join(d, "o"), "1"], stdout=subprocess.DEVNULL, check=True, timeout=30,
                               env=dict(os.environ, PGB_THREADS=threads))
                with open(os.path.join(d, "o_p1.ppm"), "rb") as f:
                    looks.append(f.read())
            got = np.frombuffer(looks[0][-SIDE * SIDE * 3:], np.uint8).reshape(SIDE, SIDE, 3).astype(np.float32)
            off = (got - seen)[border]
            mean, bias = float(np.abs(off).mean()), float(np.abs(off.mean(0)).max())
            all_of.setdefault(kind, []).append(mean)
            if mean > MOST_MEAN or bias > MOST_BIAS or looks[0] != looks[1]:
                failed += 1
                print("page %d (%s): off by %.2f in the mean, bias %.2f%s" % (i, kind, mean, bias, "" if looks[0] == looks[1] else ", and not the same with threads"))
    print("%d pages, %d failed; mean and worst: %s" % (pages, failed, ", ".join("%s %.2f %.2f" % (k, sum(v) / len(v), max(v)) for k, v in sorted(all_of.items()))))
    return failed > 0


if __name__ == "__main__":
    sys.exit(main())
