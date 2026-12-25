#!/usr/bin/env python3
"""Exact-coverage checks on small PDFs made here: what each one must look like is known beforehand.

Usage: coverage.py path/to/boquitapdf
"""
import os
import random
import re
import subprocess
import sys
import zlib
import tempfile
import numpy as np

EXE = os.path.abspath(sys.argv[1])
TMP = tempfile.mkdtemp()
FONT = b"/Font<</A<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>/B<</Type/Font/Subtype/Type1/BaseFont/Times-Bold>>>>"
failed = 0


def draw(content, box=64, side=None, threads=None, res=b"", extra=(), packed=None, media=None):
    """Darkness of each pixel, 0 to 255. `packed` is the content compressed, to go in its place."""
    objs = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %g %g]/Rotate %d/Contents 4 0 R/Resources<<%s>>>>" % ((media or (box, box, 0)) + (FONT + res,)),
            b"<</Length %d>>stream\n" % len(content) + content + b"\nendstream"] + list(extra)
    if packed:
        objs[3] = b"<</Filter/FlateDecode/Length %d>>stream\n" % len(packed) + packed + b"\nendstream"
    out, at = b"%PDF-1.7\n", []
    for i, o in enumerate(objs):
        at.append(len(out))
        out += b"%d 0 obj\n" % (i + 1) + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % k for k in at)
    out += b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, xref)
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
    against_large("stroke, ends %d, joins %d" % (t % 3, t // 3), stroke.encode(), 26)  # wide, along a curve with a cusp
end = draw(b"2 J 30 w 24 24 m 40 40 l S")
check("corner of a wide square end", end[63 - 32, 63 - 8 - 1] >= 0 and end[63 - 24 + 20, 24], 255, 1)

# Single segments, of any width and end
for t in range(30):
    ends = tuple(random.uniform(12, 52) for _ in range(4))
    seg = "%d J %d j %s w %.3f %.3f m %.3f %.3f l %s" % ((t % 3, t // 9 % 3, (0.3, 0.7, 1, 1.7, 6, 14)[t % 6]) + ends + ("sS"[t % 5 > 0],))
    against_large("segment " + seg.split(" m")[0], seg.encode(), 4)
against_large("segment, flat and round", b"1 J 0.5 w 19.317 37.922 m 43.95 37.781 l S", 4)

# A stroke that the matrix widens in one direction only, and dashes of more than a few lengths
check("stroke wider than high", draw(b"q 4 0 0 1 0 0 cm 8 w 4 30 m 12 30 l S Q"), draw(b"16 26 32 8 re f"), 0)
check("dashes of 82 lengths", draw(b"[" + b"1 " * 80 + b"9 9] 0 d 8 w 2 30 m 122 30 l S", 128),
      draw(b" ".join(b"%d 26 1 8 re" % (2 + 2 * i) for i in range(40)) + b" 82 26 9 8 re 100 26 1 8 re " +
           b" ".join(b"%d 26 1 8 re" % (102 + 2 * i) for i in range(10)) + b" f", 128), 0)
check("tiny outline that crosses itself", draw(b"16.125 16.125 m 16.875 16.875 l 16.125 16.875 l 16.875 16.125 l h f")[47, 16], 71.7, 1)

# A path in one stroke or cut in two calls to l: the same
check("a line cut in pieces", draw(b"6 w 5 9 m " + b" ".join(b"%.4f %.4f l" % (5 + .5 * i, 9 + .4 * i) for i in range(1, 101)) + b" S"),
      draw(b"6 w 5 9 m 55 49 l S"), 1)

# Thousands of hairlines in a path: each pixel takes the length in it
for width, n in ((0.0001, 14000), (0.0002, 7000), (0.001, 3000), (0.001, 14000)):
    hair = b" ".join(b"4 %.4f m 60 %.4f l" % (y, y) for y in (4 + 56 * (i + 0.5) / n for i in range(n)))
    check("%d hairlines %s wide" % (n, width), draw(b"%.4f w " % width + hair + b" S")[6:58, 6:58], 255 * n / 56 * width, 1)

# Values written apart, as objects of their own
check("line width in an object", draw(b"/G gs 5 30 m 55 30 l S", res=b"/ExtGState<</G<</LW 5 0 R>>>>", extra=[b"8"]),
      draw(b"8 w 5 30 m 55 30 l S"), 0)
none = b"/ColorSpace<</N[/Separation/None/DeviceGray<</FunctionType 2/Domain[0 1]/C0[1]/C1[0]/N 1>>]>>"
check("the colorant None paints nothing", draw(b"/N cs 1 scn 9 9 40 40 re f", res=none), 0, 0)

# Many round clips, one inside another, over a mask that is not one of them
ring = b" ".join(b"q 32 %d m %d 32 l 32 %d l %d 32 l h W n %.4f g 0 0 64 64 re f" % (62 - i, 62 - i, 2 + i, 2 + i, (i & 1) * 0.5) for i in range(24))
for name, first in (("alone", b""), ("over a mask", b"2 2 m 62 2 l 62 40 l 40 62 l 2 62 l h W n ")):
    against_large("clips one in another, " + name, first + ring, 6)


# Functions of type 4 with no shape to recognise, against the same worked out here
def shade(program):
    code = program.encode()
    return draw(b"/S sh", res=b"/Shading<</S<</ShadingType 1/ColorSpace/DeviceGray/Domain[0 64 0 64]/Function 5 0 R>>>>",
                extra=[b"<</FunctionType 4/Domain[0 64 0 64]/Range[0 1]/Length %d>>stream\n" % len(code) + code + b"\nendstream"])


x, y = np.meshgrid(np.arange(64), np.arange(63, -1, -1))
for t in range(12):
    program, a, b = ["{ cvi exch cvi exch"], x.astype(np.int64), y.astype(np.int64)
    for _ in range((3, 40, 400)[t % 3]):
        k, p, r = random.randint(1, 60000), random.choice((4096, 4093, 60013, 65536, 1021)), random.randrange(4)
        if r == 0:
            program.append("dup %d mul 3 -1 roll add %d add %d mod" % (k, k, p))
            a, b = b, (b * k + a + k) % p
        elif r == 1:
            program.append("dup dup mul %d add 65535 and 3 -1 roll xor" % k)
            a, b = b, ((b * b + k) & 65535) ^ a
        elif r == 2:
            program.append("2 copy gt { exch %d add } { %d mod } ifelse" % (k % 99, p))
            a, b = np.where(a > b, b, a), np.where(a > b, a + k % 99, b % p)
        else:
            program.append("dup 7 idiv 3 -1 roll sub abs")
            a, b = b, np.abs(b // 7 - a)
    program.append("add 256 mod 255 div }")
    check("function of %d characters" % len(" ".join(program)), shade(" ".join(program)), 255 - (a + b) % 256, 0)
check("function that runs out of operands", shade("{ pop pop pop add }").shape == (64, 64), True, 0)

# More of them: residues of several moduli, quotients, shifts, masks of signed differences, products of 32 bits, branches
def steps(rnd, n):
    out, a, b = ["{ cvi 37 mul exch cvi 509 mul exch"], y.astype(np.int64) * 37, x.astype(np.int64) * 509
    a, b = b, a
    for _ in range(n):
        p, r = rnd.choice((3, 7, 251, 1021, 3617, 4093, 8191, 16381, 16411, 60013, 65521, 99991, 256, 4096, 65536)), rnd.randrange(12)
        k, c = rnd.randrange(p + 5), rnd.randrange(p + 5)
        if r == 0:
            out.append("dup %d mul %d add 3 -1 roll add %d mod" % (k, c, p))
            a, b = b, (b * k + c + a) % p
        elif r == 1:
            out.append("dup dup mul %d mul 1 index %d mul add %d add 3 -1 roll add %d mod" % (k, c, k, p))
            a, b = b, (b * b * k + b * c + k + a) % p
        elif r == 2:
            out.append("2 copy mul %d mul %d add exch dup mul add %d mod" % (k, c, p))
            b = (a * b * k + c + b * b) % p
        elif r == 3:
            out.append("%d mod exch %d mod 1 index sub %d add %d mod" % (p, p, p, p))
            a, b = b % p, (a % p - b % p + p) % p
        elif r == 4:
            out.append("dup -%d bitshift 3 -1 roll %d idiv xor" % (k % 9 + 1, c + 1))
            a, b = b, (b >> (k % 9 + 1)) ^ (a // (c + 1))
        elif r == 5:
            m = rnd.choice((65535, 4095, 16777215))
            out.append("2 copy sub %d and %d idiv 3 1 roll exch sub %d and %d mod" % (m, k % 77 + 1, m, c + 1))
            a, b = ((a - b) & m) // (k % 77 + 1), ((b - a) & m) % (c + 1)
        elif r == 6:
            out.append("exch %d mod dup 100 gt { 1 index 7 mul } { dup 3 bitshift } ifelse add %d mod" % (p, p))
            a = a % p
            a, b = b, (np.where(a > 100, b * 7, a * 8) + a) % p
        elif r == 7:
            out.append("65535 and exch 65535 and exch 2 copy mul %d mod 3 1 roll pop" % p)
            a, b = (a & 65535) * (b & 65535) % p, a & 65535
        elif r == 8:
            out.append("%d mod dup dup mul exch 3 -1 roll 65535 and mul add dup %d mod exch %d idiv 1023 and" % (p, p, p))
            t = (b % p) ** 2 + (b % p) * (a & 65535)
            a, b = t % p, (t // p) & 1023
        elif r == 9:
            out.append("dup %d ge { %d sub } if exch dup %d lt { %d add } { 2 idiv } ifelse" % (k, k, c, c))
            a, b = np.where(b >= k, b - k, b), np.where(a < c, a + c, a // 2)
        elif r == 10:
            out.append("dup %d mul %d add 3 -1 roll xor 65535 and" % (k, c))
            a, b = b, ((b * k + c) ^ a) & 65535
        else:
            out.append("dup %d mul %d sub abs 3 -1 roll add %d mod" % (k, c, p))
            a, b = b, (abs(b * k - c) + a) % p
    out.append("add 251 mod 255 div }")
    return " ".join(out), 255 - (a + b) % 251


worst = 0
for t in range(150):
    program, want = steps(random.Random(t), (1, 2, 3, 6, 40, 200)[t % 6])
    worst = max(worst, np.abs(shade(program) - want).max())
check("150 functions of whole numbers", worst, 0, 0)

# Images that get smaller: each pixel is the mean of all that falls in it, whatever the depth, also through masks
def shrunk(w, h, bits, kind, seed):
    rnd = np.random.default_rng(seed)
    gy, gx = np.mgrid[0:h, 0:w]
    v = (rnd.random((h, w)) < 0.5 + 0.4 * np.sin(gx * 9.0 / w) * np.cos(gy * 7.0 / h)).astype(np.int64) * ((1 << bits) - 1)
    if bits == 8:
        data = v.astype(np.uint8).tobytes()
    elif bits == 16:
        data = v.astype(">u2").tobytes()
    else:
        data = np.packbits(((v[..., None] >> np.arange(bits - 1, -1, -1)) & 1).reshape(h, w * bits).astype(np.uint8), axis=1).tobytes()
    size = b"/Type/XObject/Subtype/Image/Width %d/Height %d" % (w, h)
    head = size + b"/ColorSpace/DeviceGray/BitsPerComponent %d" % bits
    c = np.zeros((h + 1, w + 1))
    c[1:, 1:] = (v / ((1 << bits) - 1)).cumsum(0).cumsum(1)
    ye, xe = np.linspace(0, h, 101), np.linspace(0, w, 101)
    rows = np.array([np.interp(ye, np.arange(h + 1), c[:, i]) for i in range(w + 1)]).T
    t = np.array([np.interp(xe, np.arange(w + 1), row) for row in rows])
    mean = (t[1:, 1:] - t[:-1, 1:] - t[1:, :-1] + t[:-1, :-1]) * 10000.0 / (h * w)
    extra = []
    if kind == "stencil":
        head, data = size + b"/ImageMask true/BitsPerComponent 1", data
    elif kind == "smask":
        extra = [(head, data)]
        head, data, mean = b"/Type/XObject/Subtype/Image/Width 1/Height 1/ColorSpace/DeviceGray/BitsPerComponent 8/SMask 6 0 R", b"\0", 1 - mean
    objs = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 100 100]/Contents 4 0 R/Resources<</XObject<</I 5 0 R>>>>>>"]
    for d, b in [(b"", b"100 0 0 100 0 0 cm /I Do"), (head, data)] + extra:
        z = zlib.compress(b, 1)
        objs.append(b"<<" + d + b"/Filter/FlateDecode/Length %d>>stream\n" % len(z) + z + b"\nendstream")
    out, at = b"%PDF-1.7\n", []
    for i, o in enumerate(objs):
        at.append(len(out))
        out += b"%d 0 obj\n" % (i + 1) + o + b"\nendobj\n"
    x = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(at) + 1) + b"".join(b"%010d 00000 n \n" % k for k in at)
    out += b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (len(at) + 1, x)
    with tempfile.TemporaryDirectory() as tmp:
        with open(tmp + "/a.pdf", "wb") as f:
            f.write(out)
        subprocess.run([EXE, tmp + "/a.pdf", "100", tmp + "/o", "1"], check=True, capture_output=True)
        with open(tmp + "/o_p1.ppm", "rb") as f:
            got = np.frombuffer(f.read()[-30000:], np.uint8).reshape(100, 100, 3)[..., 0].astype(float)
    return np.abs(got - 255 * mean)[1:-1, 1:-1].max()


for w, h, tol in ((130, 170, 1.0), (530, 1210, 1.0), (2503, 2101, 9.0)):
    for bits, kind in ((1, "plain"), (4, "plain"), (8, "plain"), (16, "plain"), (1, "stencil"), (1, "smask"), (8, "smask")):
        check("%dx%d image, %d bits, %s" % (w, h, bits, kind), shrunk(w, h, bits, kind, w + bits), 0, tol)

# A page whose width is not a whole number of pixels: what it draws is not stretched to fill the last one
for turn, w, h in ((0, 66.55, 100), (90, 100, 66.55), (180, 66.55, 100), (270, 100, 66.55)):
    got = draw(b"0 0 0 rg 60 0 1 100 re f" if turn in (0, 180) else b"0 0 0 rg 0 60 100 1 re f", 100, 100, media=(w, h, turn))
    at = 60 if turn in (0, 90) else 5  # from the other side, 66.55 - 61 = 5.55
    check("page of 66.55 x 100, turned %d" % turn, got[50, at:at + 2], [255, 0] if at == 60 else [114.75, 140.25], 1)

# A form that many pages show, kept from the second on: it must look as if drawn each time, whatever each page sets before
def pages(contents, form, box="0 0 64 64", res=b""):
    n = len(contents)
    objs = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Count %d/Kids[%s]>>" % (n, b" ".join(b"%d 0 R" % (4 + 2 * i) for i in range(n))),
            b"<</Type/XObject/Subtype/Form/BBox[%s]%s/Length %d>>stream\n%s\nendstream" % (box.encode(), res, len(form), form)]
    for i, c in enumerate(contents):
        objs += [b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 64 64]/Contents %d 0 R/Resources<</XObject<</F 3 0 R>>/ExtGState<</G<</ca .5/CA .5>>>>>>>>" % (5 + 2 * i),
                 b"<</Length %d>>stream\n%s\nendstream" % (len(c), c)]
    out, at = b"%PDF-1.7\n", []
    for i, o in enumerate(objs):
        at.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i + 1, o)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % k for k in at)
    out += b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, out.rindex(b"xref\n0 "))
    pdf, img = os.path.join(TMP, "p.pdf"), os.path.join(TMP, "p")
    with open(pdf, "wb") as f:
        f.write(out)

    def show(which):
        subprocess.run([EXE, pdf, "64", img] + [str(k + 1) for k in which], check=True, capture_output=True)
        pics = []
        for k in which:
            with open("%s_p%d.ppm" % (img, k + 1), "rb") as f:
                pics.append(np.frombuffer(f.read().split(b"\n", 3)[3], np.uint8).astype(float))
        return pics
    return max(np.abs(a - show([k])[0]).max() for k, a in enumerate(show(range(n))))


border = b" ".join(b"%d %d m %d %d l %d %d l h f" % (x, y, x + 9, y + 2, x + 3, y + 8) for x in range(0, 60, 5) for y in range(0, 60, 5))
befores = [b"", b"1 0 0 rg", b"1 0 0 rg", b"0 0 1 rg", b"0 0 1 rg", b".5 g 0 0 40 40 re f", b".5 g 0 0 40 40 re f", b"/G gs", b"/G gs", b"1 0 0 1 7.3 2.1 cm",
           b"1 0 0 1 7.3 2.1 cm", b"0 0 30 30 re W n 1 0 0 rg", b"0 0 30 30 re W n 1 0 0 rg", b"1 0 0 rg", b"0 0 1 rg"]
for name, form in ((b"colour inherited", border), (b"stroked", border.replace(b"h f", b"s")), (b"own colour", b"0 .6 .2 rg " + border)):
    for box in ("0 0 64 64", "10 10 45.5 50"):
        check("form on many pages, %s, %s" % (name.decode(), box), pages([b"q %s /F Do Q 1 0 1 rg 20 20 9 9 re f" % b for b in befores], form, box), 0, 2)

# A group takes colours, widths, dashes, patterns and text state from whoever draws it (8.10.1): the same as one that is not
symbol = b"8 8 20 20 re f 6 40 m 30 58 l 56 40 l S 34 10 20 22 re B"
cell = b"<</PatternType 1/PaintType 1/TilingType 1/BBox[0 0 8 8]/XStep 8/YStep 8/Resources<<>>/Length 32>>stream\n1 0 0 rg 0 0 4 8 re f 0 0 4 4 re f\nendstream"
sets = {"colours": b".2 .5 .7 rg .8 .1 .1 RG 5 w", "joins": b"6 w 1 j 1 J .6 G", "dashes": b"4 w [7 5] 2 d .3 G", "pattern": b"/Pattern cs /P scn /Pattern CS /P SCN 6 w",
        "opacity": b"/H gs .3 0 .9 rg 3 w", "text": b".4 g /F1 20 Tf 3 Tc"}
for name, before in sets.items():
    body = b"BT 4 24 Td (Hx) Tj ET" if name == "text" else symbol.replace(b"B", b"f") if name == "opacity" else symbol
    for kind in (b"/I true", b"/I false", b"/K true"):
        for inside in (False, True):
            got = []
            for group in (b"/Group<</S/Transparency%s>>" % kind, b""):
                form = b"<</Type/XObject/Subtype/Form/BBox[0 0 64 64]%s/Resources<<%s%s>>/Length %d>>stream\n%s\nendstream"
                extra = [form % (group, b"", FONT, len(body), body), form % (group, b"/XObject<</F 5 0 R>>", FONT, 5, b"/F Do"), cell]
                res = b"/XObject<</F %d 0 R>>/Pattern<</P 7 0 R>>/ExtGState<</H<</ca .5/CA .5>>>>" % (6 if inside else 5)
                got.append(draw(b"q %s /F Do Q q .5 0 0 .5 30 30 cm 1 0 0 rg /F Do Q" % before, 64, 256, res=res, extra=extra))
            # A form is drawn apart and laid on the page, so only edges may differ
            off = np.abs(got[0] - got[1])
            check("group %s inherits %s%s" % (kind.decode(), name, ", nested" if inside else ""), 100.0 * (off > 40).mean(), 0, 1.5)

# Patterns seen from very far, down to their mean, and from very near
def tiled(cell, size, step=100):
    pat = b"<</Type/Pattern/PatternType 1/PaintType 1/TilingType 2/BBox[0 0 %d %d]/XStep %d/YStep %d" % ((step,) * 4)
    pat += b"/Matrix[%.6f 0 0 %.6f 0 0]/Resources<<>>/Length %d>>stream\n" % (size, size, len(cell)) + cell + b"\nendstream"
    return draw(b"/Pattern cs /P scn 0 0 64 64 re f", res=b"/Pattern<</P 5 0 R>>", extra=[pat])


disc = b"0 g 80 50 m 80 66.57 66.57 80 50 80 c 33.43 80 20 66.57 20 50 c 20 33.43 33.43 20 50 20 c 66.57 20 80 33.43 80 50 c h f"
frame = b" 0 G 3 w 1.5 1.5 97 97 re S"
check("mean of a cell with a disc and a frame", tiled(b"1 g 0 0 100 100 re f " + disc + frame, 0.001),
      255 * (np.pi * 0.09 + 1 - 0.94 ** 2), 1)
near = b"q 1 0 0 1 -72 -37 cm " + disc + b" Q"  # centre (-22, 13), radius 30: its edge crosses the page
grid = (np.arange(64 * 16) + 0.5) / 16
gx, gy = np.meshgrid(grid, 64 - grid)
inside = (np.hypot(gx / 6 + 22, gy / 6 - 13) < 30).reshape(64, 16, 64, 16).mean((1, 3))
check("the edge of a disc, 6 times larger", tiled(b"1 g 0 0 100 100 re f " + near, 6), 255 * inside, 16)  # four curves are 0.05 px off a circle here
check("the edge of a disc, 6 times larger, no pattern", draw(b"q 6 0 0 6 0 0 cm " + near + b" Q"), 255 * inside, 16)
# Cells that overlap: each one 40 wide, every 20
rings = b"<</Type/Pattern/PatternType 1/PaintType 1/TilingType 1/BBox[0 0 40 40]/XStep 20/YStep 20/Resources<<>>/Length %d>>stream\n%s\nendstream"
ring = b"4 w 20 2 m 38 20 l 20 38 l 2 20 l h S"
copies = b"".join(b"q 1 0 0 1 %d %d cm %s Q " % (i, j, ring) for j in range(-40, 80, 20) for i in range(-40, 80, 20))
check("cells that overlap", draw(b"/Pattern cs /P scn 0 0 64 64 re f", res=b"/Pattern<</P 5 0 R>>", extra=[rings % (len(ring), ring)]),
      draw(copies), 3)

# Dots that lie on one another, each a stroke of its own: together they are the union of all
def dots(step, width, n):
    at = [(10.3 + i * step, 12.6 + j * step) for j in range(n) for i in range(n)]
    got = draw(b"0 G 1 J %.4f w " % width + b"".join(b"%.4f %.4f m %.4f %.4f l S\n" % (x, y, x + 0.004, y) for x, y in at))
    k = (np.arange(64 * 24) + 0.5) / 24
    held = np.zeros((64 * 24, 64 * 24), bool)
    for x, y in at:
        i0, i1 = int((64 - y - 1) * 24), int((64 - y + 1) * 24)
        j0, j1 = int((x - 1) * 24), int((x + 1) * 24)
        held[i0:i1, j0:j1] |= np.hypot(k[None, j0:j1] - x - 0.002, (64 - k[i0:i1])[:, None] - y) <= width / 2
    return got, 255 * held.reshape(64, 24, 64, 24).mean((1, 3))


for step, width, n, most in ((0.075, 0.24, 60, 14), (0.3, 0.24, 20, 10), (1.7, 0.6, 12, 4), (0.5, 1.0, 20, 14)):
    got, want = dots(step, width, n)
    check("dots of %.2f px every %.3f" % (width, step), got, want, most)

# Images too large to be held whole, with a predictor: undone as they come
def big_image(pred, colors, indirect, cut=1.0):
    w, h = 4096, 4000
    rnd = np.random.default_rng(pred * 10 + colors)
    img = np.repeat(np.repeat(rnd.integers(0, 256, (h // 500, w // 512, colors), np.uint8), 500, 0), 512, 1)
    img = img ^ rnd.integers(0, 8, img.shape, np.uint8)
    x = img.reshape(h, -1).astype(np.int16)
    left, up = np.zeros_like(x), np.zeros_like(x)
    left[:, colors:] = x[:, :-colors]
    up[1:] = x[:-1]
    if pred == 2:
        data = (x - left).astype(np.uint8)
    else:
        corner = np.zeros_like(x)
        corner[:, colors:] = up[:, :-colors]
        pa, pb, pc = abs(up - corner), abs(left - corner), abs(left + up - 2 * corner)
        paeth = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, corner))
        kind = rnd.integers(0, 5, h)
        kind[1000:3000] = np.maximum(kind[1000:3000], 2)  # a long way without a row that starts afresh
        by = np.choose(kind[:, None], [0 * x, left, up, (left + up) >> 1, paeth])
        data = np.concatenate([kind[:, None].astype(np.uint8), (x - by).astype(np.uint8)], 1)
    raw = zlib.compress(data.tobytes(), 1)
    raw = raw[:int(len(raw) * cut)]
    parms = b"<</Predictor %d/Colors %d/Columns %d>>" % (pred, colors, w)
    space = {1: b"/DeviceGray", 3: b"/DeviceRGB"}[colors]
    obj = b"<</Subtype/Image/Width %d/Height %d/BitsPerComponent 8/ColorSpace%s" % (w, h, space)
    obj += b"/Filter 6 0 R/DecodeParms[7 0 R]" if indirect else b"/Filter/FlateDecode/DecodeParms" + parms
    obj += b"/Length %d>>stream\n" % len(raw) + raw + b"\nendstream"
    got = draw(b"q 64 0 0 64 0 0 cm /I Do Q", res=b"/XObject<</I 5 0 R>>", extra=[obj, b"[/FlateDecode]", parms])
    rows = np.add.reduceat(img[:, :, 0].astype(float), np.arange(0, w, w // 64), 1) / (w // 64)
    edge = np.arange(65) * h / 64
    part = np.array([[max(0.0, min(b, r + 1) - max(a, r)) for r in range(int(a), int(np.ceil(b)))] + [0] * 65
                     for a, b in zip(edge[:-1], edge[1:])], dtype=object)
    want = np.array([sum(p * rows[int(a) + k] for k, p in enumerate(q) if p) for a, q in zip(edge, part)]) / (h / 64)
    return got, 255 - want


for pred, colors, indirect in ((15, 3, False), (15, 1, True), (2, 3, True), (2, 1, False)):
    check("large image, predictor %d, %d colours" % (pred, colors), *big_image(pred, colors, indirect), 1.5)
got, want = big_image(15, 3, False, 0.5)
check("large image, only half of it", got[:28], want[:28], 1.5)

# A line of width 0 is the thinnest of the device, one pixel, whatever the CTM does
for name, m in (("plain", b""), ("small CTM", b"0.01 0 0 0.01 0 0 cm "), ("CTM that stretches", b"8 0 0 0.5 0 0 cm ")):
    a, d = {b"": (1, 1), b"0": (0.01, 0.01), b"8": (8, 0.5)}[m[:1]]
    line = m + b"0 w %.3f %.3f m %.3f %.3f l %.3f %.3f m %.3f %.3f l S" % (
        8 / a, 20.5 / d, 56 / a, 20.5 / d, 30.5 / a, 30 / d, 30.5 / a, 60 / d)
    got = draw(line)
    check("width 0, %s: lying down" % name, got[42:45, 20], [0, 255, 0], 1)
    check("width 0, %s: upright" % name, got[20, 29:32], [0, 255, 0], 1)
check("width 0 with dashes", draw(b"0 w [4 4] 0 d 8 20.5 m 56 20.5 l S")[43, 8:16], [255] * 4 + [0] * 4, 1)

# Clips: the same one twice changes nothing, and two that only share a side leave nothing
half = b"10.5 10 40 40 re W n "
fill = b"0 0 64 64 re f"
check("the same clip twice", draw(half + half + fill)[40, [9, 10, 11]], [0, 127.5, 255], 1)
check("two clips side by side", draw(half + b"0 10 10.5 40 re W n " + fill), 0, 1)
star = b"32 60 m 44 6 l 4 40 l 60 40 l 20 6 l h W n "
check("a star as clip, twice", draw(star + star + fill), draw(star + fill), 1)
check("a star as clip, again further in", draw(star + b"q " + star + b"q 5 5 50 50 re W n " + star + fill + b" Q Q"),
      draw(star + b"5 5 50 50 re W n " + fill), 1)
check("a star filled inside itself", draw(star + star[:-4] + b"f"), draw(star[:-4] + b"f"), 1)

# Contours add up with their sign: two one way and one the other still leave one
one, back = b"10 10 m 40 10 l 40 40 l 10 40 l h ", b"10 10 m 10 40 l 40 40 l 40 10 l h "
check("contours + + -", draw(one + one + back + b"f")[30, 20], 255, 0)
check("contours + -", draw(one + back + b"f")[30, 20], 0, 0)
check("two equal contours, even-odd", draw(one + one + b"f*")[30, 20], 0, 0)
check("sides written as curves", draw(b"10.3 10 m 10.3 10 41 12 41 12 c 41 12 30 44 30 44 c h f"),
      draw(b"10.3 10 m 41 12 l 30 44 l h f"), 1)

# Seen whole from its middle, or not quite: one turn around, two, and one with a loop at a tip
def around(n, turns, loop=False):
    pts = []
    for i in range(n):
        ang, rad = 2 * np.pi * turns * i / n, 28.0 if i % 2 else 11.0
        pts.append((32.3 + rad * np.cos(ang), 31.8 + rad * np.sin(ang)))
        if loop and i == 5:
            pts += [(pts[-1][0] + 4, pts[-1][1] + 5), (pts[-1][0] - 4, pts[-1][1] + 5)]
    return pts


def covered(pts, k=32):
    """Winding other than 0, by k x k points per pixel."""
    x, y = np.meshgrid((np.arange(64 * k) + 0.5) / k, 64 - (np.arange(64 * k) + 0.5) / k)
    wind = np.zeros(x.shape, int)
    for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
        if ay != by:
            hit = ((ay <= y) != (by <= y)) & (ax + (y - ay) * (bx - ax) / (by - ay) > x)
            wind += np.where(hit, 1 if by > ay else -1, 0)
    return 255.0 * (wind != 0).reshape(64, k, 64, k).mean((1, 3))


for name, pts in (("once", around(40, 1)), ("twice", around(41, 2)), ("once, with a loop", around(40, 1, True))):
    for way in (pts, pts[::-1]):
        path = b" l ".join(b"%.6f %.6f" % q for q in way).replace(b" l ", b" m ", 1) + b" l h f"
        check("outline around a point, %s" % name, draw(path), covered(way), 4)

# A dash phase with more digits than the period can see, and a dash that starts far outside
check("huge dash phase", draw(b"6 w [3 2] 1000000000000003 d 4 20 m 60 20 l S"), draw(b"6 w [3 2] 3 d 4 20 m 60 20 l S"), 1)
check("dashes from far away", draw(b"6 w [3 2] 0 d -4999996 20 m 60 20 l S"), draw(b"6 w [3 2] 0 d 4 20 m 60 20 l S")[:, :] +
      draw(b"6 w [3 2] 0 d -1 20 m 4 20 l S"), 1)

# The function of an axial shading has one input: with another number the shading is not valid and paints nothing
for n, want in ((1, 255), (2, 0)):
    fn = b"<</FunctionType 4/Domain[%s]/Range[0 1]/Length 8>>stream\n%-8s\nendstream" % (b"0 1 " * n, b"{pop 0}" if n == 1 else b"{pop }")
    got = draw(b"/S sh", res=b"/Shading<</S<</ShadingType 2/ColorSpace/DeviceGray/Coords[0 0 64 0]/Function 5 0 R/Extend[true true]>>>>", extra=[fn])
    check("axial shading, function of %d inputs" % n, got, want, 1)

# One thread or several
many = b"\n".join(b"BT /A 9 Tf 1 0 0 1 %.2f %.2f Tm (ab) Tj ET %.2f %.2f 3 2 re f" % (i * 37.3 % 560, i * 11.7 % 580, i * 3.1 % 590, i * 7.7 % 590)
                  for i in range(20000))
check("one thread or four", draw(many, 600, threads=1), draw(many, 600, threads=4), 0)
leaf = b"/S1 gs 4 60 m 4 20 30 4 60 4 c 60 40 40 60 4 60 c h W n 0.2 g 0 0 64 64 re f 32 32 m 60 30 40 60 32 32 c h W n 0.7 g 0 0 64 64 re f"
check("clips, one thread or three", draw(leaf, 64, 1000, threads=1), draw(leaf, 64, 1000, threads=3), 0)

# A compressed content is read piece by piece: wherever the cuts fall, it is what it is when read whole
STATE = (b"q 80 90 400 380 re W n", b"Q", b"q 0.96 0 0 0.83 5 7 cm", b"0.2 0.6 0.4 rg", b"1 0 0 RG", b"[5 3] 0 d", b"[] 0 d", b"1 J", b"0 J", b"Q Q Q")
WORDS = (b"to", b"f", b" ET ", b"S\n", b"(a f b)", b"\\)", b"\\101", b"%no", b"1 0 0 rg", b"<<", b"q", b"]")


def long_content(size, words, seed):
    rnd = random.Random(seed)
    out, n = [], 0
    while n < size:
        k, x, y = rnd.random(), rnd.uniform(0, 590), rnd.uniform(0, 590)
        if k < 0.0004:
            s = rnd.choice(STATE)
        elif k < words:
            t = b" ".join(rnd.choice(WORDS) for _ in range(rnd.randrange(2, 40)))
            s = (b"BT /A %.1f Tf %.2f %.2f Td (%s) Tj [(%s) -50 <41 4\n2>] TJ ET %% f (\n" % (rnd.uniform(4, 12), x, y, t, t[:9].replace(b"(", b"").replace(b"\\", b"")
                 .replace(b")", b"")))
        elif k < 0.5:
            s = b"%.3f %.3f %.3f %.3f re f" % (x, y, rnd.uniform(0.01, 3), rnd.uniform(0.01, 3))
        elif k < 0.6:
            s = b"%.3f %.3f m %.3f %.3f l %.3f %.3f l h f" % (x, y, x + 0.6, y + 0.2, x + 0.1, y + 0.7)
        elif k < 0.65:
            s = b"%.3f %.3f m %.3f %.3f %.3f %.3f %.3f %.3f c S" % (x, y, x + 1, y, x + 2, y + rnd.random(), x + 3, y)
        else:
            s = b"%.3f %.3f m %.3f %.3f l S" % (x, y, x + rnd.uniform(-2, 2), y + rnd.uniform(-2, 2))
        out.append(s)
        n += len(s) + 1
    return b"\n".join(out)


for size, words, seed in ((2 << 20, 0.35, 1), (2 << 20, 0.35, 2), (22 << 20, 0.05, 3)):
    whole = long_content(size, words, seed)
    packed = zlib.compress(whole, 1)
    want = draw(whole, 600, threads=1)
    for n in (1, 2, 4):
        check("content of %d MB in pieces, %d threads" % (size >> 20, n), draw(b"", 600, threads=n, packed=packed), want, 0)
half = packed[:len(packed) * 6 // 10]
want = draw(zlib.decompressobj().decompress(half), 600, threads=1)
for n in (1, 4):
    check("long content that breaks off, %d threads" % n, draw(b"", 600, threads=n, packed=half), want, 0)

# Fill and stroke at once are one object: the stroke hides the fill it covers (ISO 32000-1, 11.7.4.4), in a group too
SEE = b"/ExtGState<</K<</CA .4/ca .9>>/M<</CA .4/ca .9/BM/Multiply>>/N<</CA 1/ca 1/BM/Normal>>>>"
FORM = b"<</Type/XObject/Subtype/Form/BBox[0 0 64 64]/Group<</S/Transparency/K %s>>/Resources<<%s%s>>/Length %d>>stream\n%s\nendstream"
for gs in (b"/K gs ", b"/M gs "):
    INK = b".9 g 0 0 64 64 re f " + gs + b".1 g .6 G 12 w "
    alone = draw(INK + b"16 16 32 32 re S", res=SEE)
    inner = draw(INK + b"16 16 32 32 re f", res=SEE)
    want = np.where(np.pad(np.ones((20, 20), bool), 22), inner, alone)
    check("fill and stroke, %s" % gs.decode(), draw(INK + b"16 16 32 32 re B", res=SEE), want, 1)
    for k in (b"true", b"false"):
        body = INK[20:] + b"16 16 32 32 re B"
        form = FORM % (k, FONT, SEE, len(body), body)
        check("fill and stroke in a group, /K %s, %s" % (k.decode(), gs.decode()), draw(INK[:20] + b"/F Do", res=SEE + b"/XObject<</F 5 0 R>>", extra=[form]), want, 1)
text = b".9 g 0 0 64 64 re f /K gs .1 g .6 G 9 w BT /A 90 Tf %d Tr 4 2 Td (I) Tj ET"
check("fill and stroke of text", draw(text % 2, res=SEE)[30, 16:18], draw(text % 1, res=SEE)[30, 16:18], 1)

# What a piece sets lasts beyond it, even when set among marks that leave no ink
TINY = b"\n".join(b"%d.3 %d.6 m %d.9 %d.6 l %d.5 %d.9 l h f" % ((300 + i * 7 % 280, 300 + i * 13 % 280) * 3) for i in range(30000))
LASTS = ((b"font of tiny text", b"BT /A 40 Tf ET BT /B .3 Tf 10 10 Td (abc) Tj ET", b"BT 60 0 0 60 40 40 Tm (Hola) Tj ET"),
         (b"size from before", b"/A 40 Tf", b"BT .5 0 0 .5 40 40 Tm (Hola) Tj ET"),
         (b"TD of tiny text", b"BT /A .3 Tf 1 -33 TD (abc) Tj ET", b"BT /A 30 Tf 40 200 Td (Uno) Tj T* (Dos) Tj ET"),
         (b"cs", b"1 0 0 rg /DeviceRGB cs", b"40 40 100 100 re f"), (b"CS", b"1 0 0 RG /DeviceRGB CS 6 w", b"40 40 100 100 re S"),
         (b"k", b"0 .2 .9 .5 k", b"40 40 100 100 re f"), (b"w", b"[.5] 0 d 1.286 w 2 J .823 G", b"\n".join(b"%d.06 232.33 m 65.96 68.45 l 20.17 143.06 547.53 3%d.62 92.86 308.23 c h S" % (i, i) for i in range(10, 99))),
         (b"curve", b"0 J", b"349.12 49.23 m 542.35 142.24 l 272.41 420.55 545.73 381.22 256.52 82.90 c f 9 w 100 300 m 150 500 250 500 280 300 c h S"),
         (b"cusp", b"2 j", b"\n".join(b"9 w 3%d.26 51.884 m 1%d 250 550 260 340 %d c S" % (i, i, i) for i in range(10, 99))))
for name, sets, uses in LASTS:
    page = zlib.compress(b"\n".join((TINY, sets, TINY, uses, TINY)), 1)
    one = draw(b"", 600, 300, threads=1, packed=page)
    for n in (2, 4):
        check("%s, set in one piece and used in another, %d threads" % (name.decode(), n), draw(b"", 600, 300, threads=n, packed=page), one, 0)

# A form that is not a group is its content written in place of the Do (ISO 32000-1, 8.10.1): it inherits, and each of
# its objects blends on its own
PLAIN = b"<</Type/XObject/Subtype/Form/BBox[0 0 64 64]/Resources<<>>/Length %d>>stream\n%s\nendstream"
TWO = b"0 1 0 rg 6 6 32 32 re f .4 0 1 rg 26 26 32 32 re f"
for name, sets, body in ((b"opacity", b"/K gs", TWO), (b"multiply", b".6 1 1 rg 0 0 64 64 re f /M gs", TWO),
                         (b"colour", b".5 0 0 rg", b"6 6 32 32 re 26 26 32 32 re f"), (b"stroke", b"9 w 1 J .3 1 0 RG", b"10 30 m 50 40 l S"),
                         (b"dash", b"4 w [5 3] 0 d", b"10 30 m 50 40 l S")):
    for m in (b"", b".7 0 0 .7 10 10 cm", b".7 .1 -.1 .7 15 10 cm", b".3 0 0 .3 5 5 cm q /F Do Q 1 0 0 1 90 90 cm"):
        page = sets + b" " + m + b" /F Do"
        want = draw(page.replace(b"/F Do", b"q 0 0 64 64 re W n " + body + b" Q"), res=SEE)
        check("form in place, %s, %s" % (name.decode(), m.decode()[:20]), draw(page, res=SEE + b"/XObject<</F 5 0 R>>", extra=[PLAIN % (len(body), body)]), want, 1)

# Nor does what it leaves unbalanced reach whoever draws it
for name, body in (("Q", b"Q Q 0 1 0 rg 6 6 32 32 re f"), ("q", b"q .5 0 0 .5 0 0 cm 0 1 0 rg 6 6 32 32 re f"), ("path", b"0 1 0 rg 6 6 32 32 re f 0 0 64 64 re"),
                   ("clip", b"0 1 0 rg 6 6 32 32 re f 0 0 9 9 re W"), ("text", b"0 1 0 rg 6 6 32 32 re f BT 9 0 0 9 5 5 Tm"), ("EMC", b"EMC 0 1 0 rg 6 6 32 32 re f")):
    page = b".5 0 0 rg q .8 0 0 .8 9 9 cm %s Q 40 40 20 20 re f"
    want = draw(page % (b"q " + body.replace(b"Q Q", b"").replace(b"EMC", b"").replace(b"0 0 64 64 re", b"").replace(b"0 0 9 9 re W", b"").replace(b"BT 9 0 0 9 5 5 Tm", b"") + b" Q" * (1 + body.startswith(b"q"))))
    check("form that leaves open or closes too much, " + name, draw(page % b"/F Do", res=b"/XObject<</F 5 0 R>>", extra=[PLAIN % (len(body), body)]), want, 1)

# Dots, lines of next to no length and tiny squares of one colour that lie on one another cover their union
def specks(n, step, wide, seed):
    rnd, out = random.Random(seed), []
    for j in range(n):
        kind = rnd.randrange(4)
        for i in range(n):
            x, y, d = 20.2 + i * step, 20.3 + j * step, 0.9 * wide
            out.append(("%.4f %.4f m %.4f %.4f l S" % (x, y, x, y), "%.4f %.4f m %.4f %.4f l S" % (x, y, x + .004, y),
                        "%.4f %.4f %.4f %.4f re f" % (x - d / 2, y - d / 2, d, d),
                        "%.4f %.4f m %.4f %.4f l %.4f %.4f l %.4f %.4f l h f" % (x - d / 2, y - d / 2, x + d / 2, y - d / 2, x + d / 2, y + d / 2, x - d / 2, y + d / 2))[kind])
    return "\n".join(out).encode()


for step, wide in ((0.08, 0.24), (0.3, 0.25), (0.3, 0.5), (0.45, 0.8)):
    against_large("specks of %.2f every %.2f" % (wide, step), b"1 J %.2f w " % wide + specks(int(20 / step) + 1, step, wide, 5), 24)
for name, first in (("", b""), (" in a rectangle", b"30.3 40.4 500 490.7 re W n ")):
    marks = [first + b"1 J .3 w 0 1 0 RG 0 1 0 rg"]
    for k in range(12):
        marks.append(re.sub(rb"(\d+\.\d+) (\d+\.\d+)(?= [ml]| \d)", lambda m: b"%.4f %.4f" % (float(m[1]) + k * 40, float(m[2]) + k * 38), specks(60, 0.4, 0.3, k)))
        marks.append((b".5 0 1 rg", b".6 w", b".5 0 1 RG", b"100 100 80 80 re f", b"2 w 50 60 m 400 300 l S .3 w", b"0 1 0 RG 0 1 0 rg")[k % 6])
    page = zlib.compress(b"\n".join(marks), 1)
    one = draw(b"", 600, 300, threads=1, packed=page)
    for n in (2, 4):
        check("specks in pieces%s, %d threads" % (name, n), draw(b"", 600, 300, threads=n, packed=page), one, 0)

# However far a dashed line goes, what is on the page is the same
for cap in (0, 1, 2):
    for wide, dash in ((3, b"[8 8]"), (.5, b"[8 8]"), (2, b"[0 8]"), (4, b"[9 7 0 16]")):
        style = b"%d J %g w %s 0 d " % (cap, wide, dash)
        near = draw(style + b"-3.75 31.3 m 123.8 31.3 l S")
        check("dashes to far away, cap %d, %g wide, %s" % (cap, wide, dash.decode()), draw(style + b"-3.75 31.3 m 9999996.25 31.3 l S"), near, 1)
        if (cap, dash) != (0, b"[0 8]"): check("dashes from far away, cap %d, %g wide, %s" % (cap, wide, dash.decode()), draw(style + b"-3200003.75 31.3 m 123.8 31.3 l S"), near, 1)

# High-frequency and sharp-edge Type 1 function shadings integrate over the pixel area instead of aliasing
hi_exact = shade("{ pop 1440 mul sin 1 add 2 div }")
check("type 1 shading 4-cycles/px integrates to exact mean", hi_exact[2:-2, 2:-2], 127.5, 2)
w977 = float(np.radians(977.0))
k977 = np.arange(2, 62, dtype=float)
want977 = 255.0 * (0.5 - (np.cos(w977 * k977) - np.cos(w977 * (k977 + 1.0))) / (2.0 * w977))
hi_977 = shade("{ pop 977 mul sin 1 add 2 div }")
check("type 1 shading non-integer Nyquist wave matches integral", hi_977[2:-2, 2:-2], want977[None, :], 2)
diag = shade("{ sub 0 gt { 1 } { 0 } ifelse }")
diag_vals = np.array([diag[63 - i, i] for i in range(4, 60)], dtype=float)
check("type 1 shading diagonal edge antialiased", diag_vals, 127.5, 20)
diag_t1 = draw(b"/S sh", res=b"/Shading<</S<</ShadingType 1/ColorSpace/DeviceGray/Domain[0 64 0 64]/Function 5 0 R>>>>",
               extra=[b"<</FunctionType 4/Domain[0 64 0 64]/Range[0 1]/Length 31>>stream\n{ sub 0 gt { 1 } { 0 } ifelse }\nendstream"], threads=1)
diag_t4 = draw(b"/S sh", res=b"/Shading<</S<</ShadingType 1/ColorSpace/DeviceGray/Domain[0 64 0 64]/Function 5 0 R>>>>",
               extra=[b"<</FunctionType 4/Domain[0 64 0 64]/Range[0 1]/Length 31>>stream\n{ sub 0 gt { 1 } { 0 } ifelse }\nendstream"], threads=4)
check("type 1 shading antialiased identical across threads", diag_t4, diag_t1, 0)

print("%d failed" % failed)
sys.exit(1 if failed else 0)
