#!/usr/bin/env python3
"""Where images and stencils end, against the area that they cover: numpy draws the same pages by points, 16 by 16 in each
pixel. Images and masks at any angle, some under a clip that goes along their border, and stencils cut in strips.
Usage: borders.py CLI [pages]"""
import math
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

SIDE, FINE = 96, 16
MOST_MEAN, MOST_BIAS = 3.0, 1.0  # over the pixels at the borders, in levels of 255


def document(content, objects):
    parts = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Count 1/Kids[3 0 R]>>"]
    names = " ".join("/I%d %d 0 R" % (i, 5 + i) for i in range(len(objects)))
    parts.append(("<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d %d]/Contents 4 0 R/Resources<</XObject<<%s>>>>>>" % (SIDE, SIDE, names)).encode())
    parts.append(b"<</Length %d>>stream\n%s\nendstream" % (len(content), content))
    for head, data in objects:
        parts.append(b"<<%s/Length %d>>stream\n%s\nendstream" % (head.encode(), len(data), data))
    out, at = b"%PDF-1.7\n", []
    for i, p in enumerate(parts):
        at.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i + 1, p)
    start = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(parts) + 1) + b"".join(b"%010d 00000 n \n" % a for a in at)
    return out + b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (len(parts) + 1, start)


def points():
    """Each row of points is moved along by another part of a step, and each column too: no straight border takes many at once"""
    at = np.arange(SIDE * FINE)
    moved = at * 0.6180339887 % 1.0
    return (at[None, :] + moved[:, None]) / FINE, SIDE - (at[:, None] + moved[None, :]) / FINE


def unit(m, x, y):
    a, b, c, d, e, f = m
    det = a * d - b * c
    return (d * (x - e) - c * (y - f)) / det, (a * (y - f) - b * (x - e)) / det


def page(rng):
    """The content, its images, and what it looks like"""
    x, y = points()
    seen = np.full((SIDE * FINE, SIDE * FINE, 3), 255, np.float32)
    border = np.zeros((SIDE * FINE, SIDE * FINE), bool)
    content, objects = [], []
    back = [rng.randrange(256) for _ in range(3)]
    content.append("%s rg 0 0 %d %d re f" % (" ".join("%.6f" % (v / 255) for v in back), SIDE, SIDE))
    seen[:] = back
    kind = rng.choice(["image", "stencil", "strips", "full strips"])
    angle = rng.choice([0, 0, 90, 180]) if "strips" in kind else rng.uniform(0, 360) if kind == "image" or rng.random() < 0.5 else 0
    w, h = rng.uniform(30, 55), rng.uniform(30, 55)
    co, si = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    mx, my = rng.uniform(44, 52), rng.uniform(44, 52)
    m = [round(v, 5) for v in (w * co, w * si, -h * si, h * co)]
    m += [round(mx - (m[0] + m[2]) / 2, 5), round(my - (m[1] + m[3]) / 2, 5)]
    u, v = unit(m, x, y)
    inside = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    paint = [(v + 128) % 256 for v in back]
    if kind == "image":
        objects.append(("/Subtype/Image/Width 1/Height 1/ColorSpace/DeviceRGB/BitsPerComponent 8", bytes(paint)))
    else:
        objects.append(("/Subtype/Image/Width 8/Height 4/ImageMask true/BitsPerComponent 1", bytes([0b00011000, 0, 0, 0b01100110])))
        bits = np.unpackbits(np.frombuffer(objects[-1][1], np.uint8)).reshape(4, 8)
        n = rng.randrange(2, 7)
        if kind == "strips":  # one sample of each is not painted
            objects[-1] = (objects[-1][0], bytes([0, 16, 0, 0]))
            inside &= ~((np.floor((v * n) % 1 * 4) == 2) & (np.floor(u * 8) == 3))
        elif kind == "stencil":
            inside &= bits[np.clip(((1 - v) * 4).astype(int), 0, 3), np.clip((u * 8).astype(int), 0, 7)] == 0
        else:
            objects[-1] = (objects[-1][0], bytes(4))
            mu, mv = unit(m, np.arange(SIDE)[None, :] + 0.5, SIDE - np.arange(SIDE)[:, None] - 0.5)
            whole = (mu >= 0) & (mu < 1) & (mv >= 0) & (mv < 1)
    content.append("%s rg q" % " ".join("%.6f" % (p / 255) for p in paint))
    if angle != 0:
        kind = {"image": "image turned", "stencil": "stencil turned"}.get(kind, kind)
    if "strips" not in kind and rng.random() < 0.5:
        kind += " and clipped"
        corner = [(m[4], m[5]), (m[4] + m[0], m[5] + m[1]), (m[4] + m[0] + m[2], m[5] + m[1] + m[3]), (m[4] + m[2], m[5] + m[3])]
        content.append(" ".join("%.5f %.5f %s" % (*p, "l" if i else "m") for i, p in enumerate(corner)) + " h W n")
    if "strips" in kind:
        for i in range(n):
            s = (m[0], m[1], m[2] / n, m[3] / n, m[4] + m[2] * i / n, m[5] + m[3] * i / n)
            content.append("q %s cm /I0 Do Q" % " ".join("%.6f" % t for t in s))
    else:
        content.append("%s cm /I0 Do" % " ".join("%.5f" % t for t in m))
    content.append("Q")
    seen[inside] = paint
    part = inside.reshape(SIDE, FINE, SIDE, FINE).mean((1, 3))
    seen = seen.reshape(SIDE, FINE, SIDE, FINE, 3).mean((1, 3))
    border = (part > 0) & (part < 1)
    if kind == "full strips":  # without holes it takes whole pixels, those with their middle in it
        seen = np.where(whole[:, :, None], np.array(paint, np.float32), np.array(back, np.float32))
    if "strips" in kind:  # where two of them meet
        border |= inside.reshape(SIDE, FINE, SIDE, FINE).all((1, 3))
    return kind, " ".join(content).encode(), objects, seen, border


def main():
    cli, pages = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60
    rng, failed, worst = random.Random(7), 0, {}
    with tempfile.TemporaryDirectory() as d:
        for i in range(pages):
            kind, content, objects, seen, border = page(rng)
            name = os.path.join(d, "p.pdf")
            with open(name, "wb") as f:
                f.write(document(content, objects))
            subprocess.run([cli, name, str(SIDE), os.path.join(d, "o"), "1"], stdout=subprocess.DEVNULL, check=True, timeout=30)
            with open(os.path.join(d, "o_p1.ppm"), "rb") as f:
                data = f.read()
            got = np.frombuffer(data[-SIDE * SIDE * 3:], np.uint8).reshape(SIDE, SIDE, 3).astype(np.float32)
            off = (got - seen)[border]
            mean, bias = float(np.abs(off).mean()), float(np.abs(off.mean(0)).max())
            worst[kind] = max(worst.get(kind, 0.0), mean)
            if mean > MOST_MEAN or bias > MOST_BIAS:
                failed += 1
                print("page %d (%s): off by %.2f in the mean, bias %.2f" % (i, kind, mean, bias))
    print("%d pages, %d failed; the worst of each kind: %s" % (pages, failed, ", ".join("%s %.2f" % k for k in sorted(worst.items()))))
    return failed > 0


if __name__ == "__main__":
    sys.exit(main())
