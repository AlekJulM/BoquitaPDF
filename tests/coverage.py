#!/usr/bin/env python3
"""Exact-coverage checks on small PDFs made here: what each one must look like is known beforehand.

Usage: coverage.py path/to/boquitapdf
"""
import os
import random
import subprocess
import sys
import tempfile
import numpy as np

EXE = os.path.abspath(sys.argv[1])
TMP = tempfile.mkdtemp()
FONT = b"/Font<</A<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>>>"
failed = 0


def draw(content, box=64, side=None, threads=None):
    """Darkness of each pixel, 0 to 255."""
    objs = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d %d]/Contents 4 0 R/Resources<<%s>>>>" % (box, box, FONT),
            b"<</Length %d>>stream\n" % len(content) + content + b"\nendstream"]
    out, at = b"%PDF-1.7\n", []
    for i, o in enumerate(objs):
        at.append(len(out))
        out += b"%d 0 obj\n" % (i + 1) + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 5\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % k for k in at)
    out += b"trailer<</Size 5/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % xref
    pdf, img = os.path.join(TMP, "t.pdf"), os.path.join(TMP, "t")
    with open(pdf, "wb") as f:
        f.write(out)
    env = dict(os.environ, **({"PGB_THREADS": str(threads)} if threads else {}))
    subprocess.run([EXE, pdf, str(side or box), img, "1"], check=True, capture_output=True, env=env)
    with open(img + "_p1.ppm", "rb") as f:
        magic, size, _, data = f.read().split(b"\n", 3)
    w, h = map(int, size.split())
    return 255.0 - np.frombuffer(data, np.uint8, w * h * 3).reshape(h, w, 3)[:, :, 0]


def check(name, got, want, tol):
    global failed
    err = float(np.max(np.abs(np.asarray(got, float) - want)))
    failed += err > tol
    print("%-4s %-52s error %.2f (at most %.2f)" % ("ok" if err <= tol else "FAIL", name, err, tol))


def against_large(name, content, tol, k=16):
    """The page must be what the same page k times larger gives when each k x k block is averaged."""
    big = draw(content, 64, 64 * k).reshape(64, k, 64, k).mean((1, 3))
    check(name, draw(content), big, tol)


# Text: the same appearance, with the size in Tf, in Tm or in Tz
def text(a, z):
    return b"BT /A 1 Tf %s Tz " % z + b" ".join(b"%s 0 0 40 5 %d Tm (Hola) Tj" % (a, y) for y in (10, 60, 110)) + b" ET"


plain = draw(text(b"40", b"100"), 160)
check("text is there", plain.mean() > 5, True, 0)
check("text: width from Tz", draw(text(b"1", b"4000"), 160), plain, 1)
check("text: width mostly from Tz", draw(text(b"0.25", b"16000"), 160), plain, 1)

# Tiny triangles over two pixels
tri = b" ".join(b"%d.8 %d.1 m %d.2 %d.1 l %d.8 %d.5 l h" % (x, y, x + 1, y, x, y)
                for y in range(10, 50, 2) for x in range(10, 50, 2)) + b" f"
got = draw(tri)
check("tiny triangle, left pixel", got[15:53:2, 10:50:2], 15.3, 1)
check("tiny triangle, right pixel", got[15:53:2, 11:51:2], 5.1, 1)

# The same shape again adds nothing
for n in (1, 2, 5):
    got = draw(b"10.5 10 20 20 re " * n + b"f")
    check("square drawn %d times in a path" % n, got[40, 10], 127.5, 1)
got = draw(b"10.5 10 20 20 re 20 10 20.5 20 re f")
check("two that overlap", got[40, [10, 25, 40]], [127.5, 255, 127.5], 1)

# Thin rectangles, few and very many in one path
for n in (1, 40):
    got = draw(b" ".join(b"2 %.2f 500 0.1 re" % (y + 0.45) for y in range(2, 502, 2) for _ in range(n)) + b" f", 512)
    check("%d thin rectangles" % (250 * n), got[11:509:2, 100], 25.5, 1.5)

random.seed(7)
for t in range(6):
    rects = " ".join("%.3f %.3f %.3f %.3f re" % (random.uniform(2, 50), random.uniform(2, 50),
                     *random.choice(((9, 0.23), (0.17, 9), (5, 4)))) for _ in range(120))
    against_large("rectangles at random %d" % t, rects.encode() + (b" f*" if t & 1 else b" f"), 2)
for t in range(6):
    polys = " ".join(" ".join("%.3f %.3f %s" % (random.uniform(4, 60), random.uniform(4, 60), "l" if i else "m")
                     for i in range(5)) + " h" for _ in range(1 + t))
    against_large("polygons at random %d" % t, polys.encode() + (b" f*" if t & 1 else b" f"), 5)

# Strokes: joins and ends of any kind
for t in range(9):
    pts = " ".join("%.3f %.3f %s" % (random.uniform(12, 52), random.uniform(12, 52), "l" if i else "m") for i in range(4))
    stroke = "%d J %d j %s w %s 10 50 50 60 40 15 c %s" % (t % 3, t // 3, (2.5, 5, 9)[t % 3], pts, "s" if t & 1 else "S")
    against_large("stroke, ends %d, joins %d" % (t % 3, t // 3), stroke.encode(), 6)
end = draw(b"2 J 30 w 24 24 m 40 40 l S")
check("corner of a wide square end", end[63 - 32, 63 - 8 - 1] >= 0 and end[63 - 24 + 20, 24], 255, 1)

# One thread or several
many = b"\n".join(b"BT /A 9 Tf 1 0 0 1 %.2f %.2f Tm (ab) Tj ET %.2f %.2f 3 2 re f" % (i * 37.3 % 560, i * 11.7 % 580, i * 3.1 % 590, i * 7.7 % 590)
                  for i in range(20000))
check("one thread or four", draw(many, 600, threads=1), draw(many, 600, threads=4), 0)

print("%d failed" % failed)
sys.exit(1 if failed else 0)
