#!/usr/bin/env python3
"""Fills may wait, to be painted together. A clip that is set after them is not theirs: whatever is painted inside it, they stay
as they were. Against the page without that clip, with one thread and with four.
Usage: waiting.py CLI"""
import os
import subprocess
import sys
import tempfile

import numpy as np

SIDE = 500


def document(content):
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d %d]/Contents 4 0 R/Resources<</Font<</F 5 0 R>>/ExtGState<</G<</ca .5>>>>>>>>" % (SIDE, SIDE),
        b"<</Length %d>>stream\n%s\nendstream" % (len(content), content), b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    out, at = b"%PDF-1.4\n", []
    for i, body in enumerate(objects):
        at.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i + 1, body)
    table = b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1) + b"".join(b"%010d 00000 n \n" % x for x in at)
    return out + table + b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, len(out))


def square(i):
    return b"%d %d 7 6 re f " % (20 + i % 50 * 9, 20 + i // 50 * 8)


def triangle(i):
    x, y = 20 + i % 50 * 9, 20 + i // 50 * 8
    return b"%d %d m %d %d l %d %d l h f " % (x, y, x + 7, y, x + 3, y + 6)


FILLS = {
    "squares": square, "triangles": triangle,
    "squares and triangles": lambda i: (square, triangle)[i % 2](i),
    "forty of each": lambda i: (square, triangle)[i // 40 % 2](i),
    "squares of seven colours": lambda i: b"%.2f 0 .5 rg " % (i % 7 / 7) + square(i)}
CLIPS = {"square": b"0 0 9 9 re W n ", "round": b"0 0 m 9 0 9 9 0 9 c h W n ", "turned": b"5 0 m 10 5 l 5 10 l 0 5 l h W n "}
INSIDE = {
    "text": b"0 0 1 rg BT /F 5 Tf (AB) Tj ET ", "a square": b"0 0 1 rg 0 0 400 400 re f ", "a clear square": b"/G gs 0 0 400 400 re f ",
    "a line": b"0 0 m 400 400 l S ", "a triangle": b"0 0 m 400 0 l 0 400 l f "}


def main():
    cli, pages, failed = sys.argv[1], 0, 0
    with tempfile.TemporaryDirectory() as tmp:
        name, base = os.path.join(tmp, "a.pdf"), os.path.join(tmp, "a")

        def draw(content, threads):
            with open(name, "wb") as f:
                f.write(document(content))
            subprocess.run([cli, name, str(SIDE), base, "1"], stdout=subprocess.DEVNULL, check=True, timeout=30, env=dict(os.environ, PGB_THREADS=str(threads)))
            with open(base + "_p1.ppm", "rb") as f:
                return np.frombuffer(f.read()[-3 * SIDE * SIDE:], np.uint8).reshape(SIDE, SIDE, 3).astype(int)

        for kind, fill in FILLS.items():
            for n in (1, 40, 255, 256, 257, 1200):
                content = b"1 0 0 rg " + b"".join(fill(i) for i in range(n))
                want = draw(content, 1)
                for clip, w in CLIPS.items():
                    for what, p in INSIDE.items():
                        threads = 1 if pages % 2 else 4
                        pages += 1
                        off = np.abs(draw(content + b"q " + w + p + b"Q", threads) - want).max(2)
                        off[-11:, :11] = 0  # where the clip is
                        if off.any():
                            failed += 1
                            print("%d %s, then %s in a %s clip, %d threads: %d pixels change" % (n, kind, what, clip, threads, (off > 0).sum()))
    print("%d pages with fills that wait, %d failed" % (pages, failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
