#!/usr/bin/env python3
"""Curves against themselves in 2000 chords, filled and stroked: with a cusp, a loop, both ends at the same point, all in a line or
coming back past their ends, that are easily taken for a straight line.
Usage: curves.py CLI [curves]"""
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

from waiting import SIDE, document

MOST = 20  # levels of 255 that a pixel may differ
KINDS = "any", "cusp", "loop", "ends meet", "in a line", "comes back"
PAINT = {"filled": (b"", b"f"), "stroked": (b"2 w 1 j ", b"S")}


def between(a, b, t):
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t


def curve(kind, r):
    def anywhere():
        return r.uniform(60, 440), r.uniform(60, 440)

    a, b, c, d = (anywhere() for _ in range(4))
    if kind == "cusp":  # the control points go past each other, so that it stops halfway
        k = r.uniform(.6, 1.6)
        b, c = ((p[0] + (b[0] + q[0] - 2 * p[0]) * k, p[1] + (b[1] + q[1] - 2 * p[1]) * k) for p, q in ((a, d), (d, a)))
    elif kind == "loop":
        b, c = (d[0] + r.uniform(0, 200), d[1] + r.uniform(0, 200)), (a[0] - r.uniform(0, 50), a[1] + r.uniform(0, 200))
    elif kind == "ends meet":
        d = a
    elif kind == "in a line":
        b, c = between(a, d, r.uniform(-1, 2)), between(a, d, r.uniform(-1, 2))
    elif kind == "comes back":
        b, c = between(a, d, 1.7), between(a, d, -.7)
        b = b[0], b[1] + 5
    return [np.round(p, 3) for p in (a, b, c, d)]


def main():
    cli, n, failed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 120, 0
    worst = {}
    with tempfile.TemporaryDirectory() as tmp:
        name, base = os.path.join(tmp, "a.pdf"), os.path.join(tmp, "a")

        def draw(content):
            with open(name, "wb") as f:
                f.write(document(content))
            subprocess.run([cli, name, str(SIDE), base, "1"], stdout=subprocess.DEVNULL, check=True, timeout=30)
            with open(base + "_p1.ppm", "rb") as f:
                return np.frombuffer(f.read()[-3 * SIDE * SIDE:], np.uint8).astype(int)

        for i in range(n):
            kind = KINDS[i % len(KINDS)]
            a, b, c, d = curve(kind, random.Random(i))
            t = np.linspace(0, 1, 2001)[:, None]
            chords = (1 - t) ** 3 * a + 3 * t * (1 - t) ** 2 * b + 3 * t * t * (1 - t) * c + t ** 3 * d
            whole = b"%.3f %.3f m %.3f %.3f %.3f %.3f %.3f %.3f c " % (*a, *b, *c, *d)
            cut = b"%.4f %.4f m " % tuple(chords[0]) + b"".join(b"%.4f %.4f l " % tuple(p) for p in chords[1:])
            for how, (before, after) in PAINT.items():
                off = int(np.abs(draw(before + whole + after) - draw(before + cut + after)).max())
                worst[how, kind] = max(worst.get((how, kind), 0), off)
                if off > MOST:
                    failed += 1
                    print("curve %d, %s, %s: off by %d" % (i, kind, how, off))
    print("%d curves, %d failed; the worst: %s" % (n, failed, ", ".join("%s %s %d" % (h, k, v) for (h, k), v in sorted(worst.items()))))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
