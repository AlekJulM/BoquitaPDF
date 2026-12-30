#!/usr/bin/env python3
"""Pages that are extreme or broken: they have to end, and soon, without a crash or a report of the sanitizers.

    broken.py READER [PAGES [SEED]]     READER takes FILE SIDE PREFIX PAGE

Best with a build with -fsanitize=address,undefined,float-cast-overflow. What fails is left in ./broken."""
import os, random, re, shutil, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

exe, pages, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300, int(sys.argv[3]) if len(sys.argv) > 3 else 1
rnd = random.Random(seed)


def stream(data, entries=b""):
    return b"<<%s/Length %d>>stream\n%s\nendstream" % (entries, len(data), data)


def pdf(content, res=b"", extra=()):
    objs = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 500 500]/Contents 4 0 R/Resources<<%s>>>>" % res, stream(content), *extra]
    out, at = b"%PDF-1.7\n", []
    for i, o in enumerate(objs):
        at.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i + 1, o)
    return out + b"xref\n0 %d\n0000000000 65535 f \n%strailer\n<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (
        len(at) + 1, b"".join(b"%010d 00000 n \n" % a for a in at), len(at) + 1, len(out))


def num():
    k = rnd.random()
    if k < .45: v = rnd.uniform(-50, 650)
    elif k < .6: v = rnd.choice([0, 1e-9, -1e-9, 1e-5, 1, -1])
    else: v = rnd.choice([-1, 1]) * 10 ** (rnd.uniform(3, 9.6) if k < .8 else rnd.uniform(9, 38))
    return b"%.6f" % v


def nums(n): return b" ".join(num() for _ in range(n))


def matrix():
    m = [rnd.choice([1, 1, 1, .5, 2, -1, 0, 1e-6, 1e6, 1e9, -1e7, rnd.uniform(-3, 3)]) for _ in range(4)]
    if rnd.random() < .6: m[1] = m[2] = 0
    return b"%.7f %.7f %.7f %.7f " % tuple(m) + nums(2)


def path():
    parts = [nums(2) + b" m"]
    for _ in range(rnd.randint(1, 6)):
        n, op = rnd.choice([(2, b" l"), (6, b" c"), (4, b" v"), (4, b" re"), (0, b" h")])
        parts.append(nums(n) + op)
    return b" ".join(parts)


OPS = [b"dup", b"add", b"mul", b"exch", b"sub", b"1 index", b"0.5", b"sin", b"neg", b"abs", b"sqrt", b"cvi", b"2 copy add", b"dup 0.3 gt { dup mul } if"]
CHAINS = [b"exch 1 index add ", b"dup add ", b"2 copy add 3 1 roll pop ", b"dup mul exch dup mul add 1 index "]


def program():
    if rnd.random() < .4:
        body = rnd.choice(CHAINS) * rnd.choice([10, 40, 70])
        return b"{ " + (b"1 index 0.5 gt { " + body + b"} if ") * rnd.randint(1, 3) + b" dup dup }"
    return b"{ " + b" ".join(rnd.choice(OPS) for _ in range(rnd.choice([3, 20, 80]))) + b" pop dup dup }"


def extreme():
    c = []
    for _ in range(rnd.randint(2, 7)):
        c.append(b"q")
        if rnd.random() < .5: c.append(matrix() + b" cm")
        if rnd.random() < .4: c.append(b"[" + nums(rnd.choice([1, 2, 2, 3])) + b"] " + num() + b" d")
        if rnd.random() < .6: c.append(num() + b" w %d J %d j " % (rnd.randint(0, 2), rnd.randint(0, 2)) + num() + b" M")
        c.append(b"%.2f %.2f %.2f rg %.2f 0 1 RG" % tuple(rnd.random() for _ in range(4)))
        if rnd.random() < .3: c.append(b"/G gs")
        k = rnd.random()
        if k < .6: c.append(path() + b" " + rnd.choice([b"S", b"S", b"s", b"f", b"f*", b"B", b"b*", b"W n", b"W* n"]))
        elif k < .7: c.append(b"/S%d sh" % rnd.randint(1, 3))
        elif k < .8: c.append(b"BT /F " + num() + b" Tf " + matrix() + b" Tm " + num() + b" Tc " + num() + b" Tz %d Tr (Text) Tj ET" % rnd.randint(0, 7))
        elif k < .85: c.append(b"/I cs " + num() + b" sc 0 0 99 99 re f")
        elif k < .92: c.append(b"/Pattern cs /P scn " + path() + b" f")
        else: c.append(matrix() + b" cm /Im Do")
        c.append(b"Q")
    fade = b"/Function<</FunctionType 2/Domain[0 1]/C0[1 0 0]/C1[0 0 1]/N %s>>" % rnd.choice([b"1", b"0", b"0.01", b"500", b"-1"])
    res = (b"/ExtGState<</G<</ca .5/CA .4/BM/Multiply>>>>/Font<</F<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>>>"
           b"/ColorSpace<</I[/Indexed/DeviceRGB 1<000000ff0000>]>>/Pattern<</P 6 0 R>>/XObject<</Im 5 0 R>>/Shading<<"
           b"/S1<</ShadingType 2/ColorSpace/DeviceRGB/Extend[true true]/Coords[" + nums(4) + b"]" + fade + b">>"
           b"/S2<</ShadingType 3/ColorSpace/DeviceRGB/Extend[true true]/Coords[" + nums(6) + b"]" + fade + b">>"
           b"/S3<</ShadingType 1/ColorSpace/DeviceRGB/Function 7 0 R/Domain[" + nums(4) + b"]/Matrix[" + matrix() + b"]>>>>")
    cell = b"/PatternType 1/PaintType 1/TilingType 1/Resources<<>>/BBox[0 0 " + rnd.choice([b"8 8", nums(2)]) + b"]/XStep " + num() + b"/YStep " + num() + b"/Matrix[" + matrix() + b"]"
    return pdf(b"\n".join(c), res, [stream(bytes(range(48)), b"/Type/XObject/Subtype/Image/Width 4/Height 4/BitsPerComponent 8/ColorSpace/DeviceRGB"),
                                    stream(b"1 0 0 rg 1 1 3 3 re f", cell), stream(program(), b"/FunctionType 4/Domain[0 1 0 1]/Range[0 1 0 1 0 1]")])


def fax(k, columns, bits):
    data = int(bits + "0" * (-len(bits) % 8), 2).to_bytes((len(bits) + 7) // 8, "big")
    return pdf(b"500 0 0 500 0 0 cm /Im Do", b"/XObject<</Im 5 0 R>>",
               [stream(data, b"/Type/XObject/Subtype/Image/Width %d/Height 8/BitsPerComponent 1/ColorSpace/DeviceGray/Filter/CCITTFaxDecode"
                       b"/DecodeParms<</K %d/Columns %d/Rows 8>>" % (columns, k, columns))])


def tiled(cell, box=b"0 0 5 5"):
    return pdf(b"/Pattern cs /P scn 0 0 500 500 re f", b"/Pattern<</P 5 0 R>>",
               [stream(cell, b"/PatternType 1/PaintType 1/TilingType 1/XStep 5/YStep 5/Resources<<>>/BBox[" + box + b"]")])


def shaded(prog): return pdf(b"/S sh", b"/Shading<</S<</ShadingType 1/ColorSpace/DeviceRGB/Domain[0 1 0 1]/Matrix[500 0 0 500 0 0]/Function 5 0 R>>>>",
                             [stream(prog, b"/FunctionType 4/Domain[0 1 0 1]/Range[0 1 0 1 0 1]")])


def mesh(row): return pdf(b"/S sh", b"/Shading<</S 5 0 R>>", [stream(bytes(range(70)), b"/ShadingType 5/ColorSpace/DeviceRGB/BitsPerCoordinate 16"
                                                                      b"/BitsPerComponent 8/Decode[0 600 0 600 0 1 0 1 0 1]/VerticesPerRow %d" % row)])


CASES = {
    "fax-empty-runs": fax(0, 8, "00110101" "0000110111" * 8000), "fax-empty-pairs": fax(-1, 8, "001" "00110101" "0000110111" * 8000),
    "fax-back-and-forth": fax(-1, 64, "010" * 9000), "mesh-long-row": mesh(1 << 40), "mesh-million-row": mesh(1000000),
    "ps-squares": shaded(b"{ pop " + (b"dup 0.5 gt { " + b"dup mul " * 60 + b"} if ") * 2 + b"dup dup }"),
    "ps-sums": shaded(b"{ pop " + (b"dup 0.5 gt { " + b"dup add " * 60 + b"} if ") * 2 + b"dup dup }"),
    "cell-lone-sign": tiled(b"0 0 3 3 re - f"), "cell-lone-point": tiled(b". 0 0 3 3 re f"), "cell-far-box": tiled(b"q 0 0 3 3 re W n (a) Tj Q", b"1e38 0 60 60"),
    "cell-far-box-digits": tiled(b"BT ET 0 0 3 3 re f", b"1" + b"0" * 38 + b" 0 60 60"),
    "indexed-far": pdf(b"/I cs 1" + b"0" * 30 + b" sc 0 0 99 99 re f", b"/ColorSpace<</I[/Indexed/DeviceRGB 1<000000ff0000>]>>"),
    "render-mode-far": pdf(b"BT /F 12 Tf 1" + b"0" * 30 + b" Tr (a) Tj ET 1" + b"0" * 30 + b" J 0 0 m 9 9 l S", b"/Font<</F<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>>>"),
    **{"inline-image-cut-%d" % n: pdf(b"BI /W 8 /H 8 /BPC 1 /IM true /D [1 0] /F /AHx ID 00>"[:n]) for n in range(2, 50)},
    **{"dashes-%d-%d" % (cap, far): pdf(b"%d J [3 2] 0 d 1 w 20 40 m %d 60 l 9 w 20 90 m -%d 99999 l 400 400 l S" % (cap, 10 ** far, 10 ** far))
       for cap in (0, 1, 2) for far in (4, 6, 9, 12, 18, 30)},
}


def cff(offsets, body):
    def index(items):
        out, at = struct.pack(">HB", len(items), 1) + b"\x01", 1
        for i in items: at += len(i); out += bytes([at])
        return out + b"".join(items)
    letters = struct.pack(">HB", len(offsets) - 1, 4) + b"".join(struct.pack(">I", o) for o in offsets) + body
    top = lambda a, b: index([b"\x1d" + struct.pack(">i", a) + b"\x0f" + b"\x1d" + struct.pack(">i", b) + b"\x11"])
    head = b"\x01\x00\x04\x01" + index([b"A"])
    after = len(head + top(0, 0)) + 4
    return head + top(after, after + 5) + b"\0\0" + b"\0\0" + b"\0\0\x22\0\x23" + letters


for far in (100, 1 << 20, 1 << 30, (1 << 32) - 20):
    CASES["cff-far-glyph-%d" % far] = pdf(b"BT /F 200 Tf 100 100 Td (AB) Tj ET", b"/Font<</F 5 0 R>>",
        [b"<</Type/Font/Subtype/Type1/BaseFont/A/FirstChar 65/LastChar 66/Widths[600 600]/FontDescriptor 6 0 R>>",
         b"<</Type/FontDescriptor/FontName/A/Flags 32/FontBBox[0 0 9 9]/ItalicAngle 0/Ascent 9/Descent 0/CapHeight 9/StemV 9/FontFile3 7 0 R>>",
         stream(cff([1, far, far + 10, 4], b"\x0e" * 3), b"/Subtype/Type1C")])
# What contains itself, or what each part of makes read again the rest of the file
CASES["layer-in-itself"] = pdf(b"/OC /L BDC 9 9 200 200 re f EMC " * 50, b"/Properties<</L 5 0 R>>",
    [b"<</Type/OCMD/VE 6 0 R>>", b"[/And" + b" 6 0 R" * 8 + b"]"])
CASES["layer-or-not"] = pdf(b"/OC /L BDC 9 9 200 200 re f EMC", b"/Properties<</L 5 0 R>>",
    [b"<</Type/OCMD/VE 6 0 R>>", b"[/Or" + b" 7 0 R" * 9 + b"]", b"[/Not 6 0 R]"])
page = pdf(b"9 9 200 200 re f").split(b"xref\n")[0]
for name, piece in (("trailer-string", b"trailer("), ("trailer-dictionary", b"trailer<</A("), ("object-string", b"7 0 obj("),
                    ("object-dictionary", b"7 0 obj<</A("), ("object-hex", b"7 0 obj<</A<"), ("object-array", b"7 0 obj<</A["),
                    ("object-nested", b"7 0 obj<</A")):
    CASES["repair-" + name] = page + piece * 200000
CASES["pattern-in-itself"] = pdf(b"/Pattern cs /P scn 0 0 500 500 re f", b"/Pattern<</P 5 0 R>>/Font<</F 6 0 R>>",
    [stream(b"/Pattern cs /P scn BT /F 30 Tf 5 5 Td (ABC) Tj ET 0 0 20 20 re f",
            b"/Type/Pattern/PatternType 1/PaintType 1/TilingType 1/BBox[0 0 60 60]/XStep 60/YStep 60"
            b"/Resources<</Pattern<</P 5 0 R>>/Font<</F 6 0 R>>>>"), b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"])
CASES["pattern-ring"] = pdf(b"/Pattern cs /P0 scn 0 0 500 500 re f", b"/Pattern<</P0 5 0 R>>",
    [stream(b" ".join(b"/Pattern cs /P%d scn %d 0 9 60 re f 0 1 m 5 5 l 9 1 l S" % (k, 9 * k) for k in range(6)) + b" [2] 0 d",
            b"/Type/Pattern/PatternType 1/PaintType 1/TilingType 1/BBox[0 0 60 60]/XStep 60/YStep 60/Resources<</Pattern<<" +
            b"".join(b"/P%d %d 0 R" % (k, 5 + k) for k in range(6)) + b">>>>") for _ in range(6)])
for dash, matrix_, line in ((b"[7.5e-13]", b"1e10 0 0 1e10 0 0", b"0 0 m 5e-8 5e-8 l"), (b"[0 1e-30]", b"1 0 0 1 0 0", b"0 0 m 500 500 l"),
                            (b"[1e-20 0]", b"1e18 0 0 1e18 0 0", b"0 0 m 5e-16 5e-16 l"), (b"[0 0 0 1e-9]", b"1e8 0 0 1e8 0 0", b"0 0 m 5e-6 5e-6 l")):
    for cap in range(3):
        CASES["dash-tiny-%s-%d" % (dash.decode().strip("[]").replace(" ", "-"), cap)] = pdf(
            b"q " + matrix_ + b" cm %d J 1e-9 w " % cap + dash + b" 0 d " + line + b" S Q")
for deep in (200, 300, 200000):
    CASES["function-braces-%d" % deep] = pdf(b"/S sh", b"/Shading<</S<</ShadingType 1/ColorSpace/DeviceGray/Domain[0 500 0 500]/Function 5 0 R>>>>",
        [stream(b"{pop " + b"dup 9 gt {" * deep + b"1 add" + b"} if " * deep + b" 500 div}", b"/FunctionType 4/Domain[0 500 0 500]/Range[0 1]")])


def truetype(glyphs):
    """A TrueType font whose A is the glyph 1."""
    glyf, loca = b"", [0]
    for g in glyphs:
        glyf += g + b"\0" * (-len(g) % 4)
        loca.append(len(glyf))
    n = len(glyphs)
    tables = {b"cmap": struct.pack(">HHHHIHHH", 0, 1, 1, 0, 12, 6, 262, 0) + bytes(1 if c == 65 else 0 for c in range(256)),
              b"glyf": glyf, b"head": struct.pack(">IIIIHHQQhhhhHHhhh", 0x10000, 0, 0, 0x5F0F3CF5, 0, 1000, 0, 0, 0, 0, 1000, 1000, 0, 8, 2, 1, 0),
              b"hhea": struct.pack(">IhhhHhhhhhhhhhhhH", 0x10000, 800, -200, 0, 600, 0, 0, 600, 1, 0, 0, 0, 0, 0, 0, 0, 1),
              b"hmtx": struct.pack(">Hh", 600, 0) + b"\0\0" * (n - 1), b"loca": b"".join(struct.pack(">I", v) for v in loca),
              b"maxp": struct.pack(">IH", 0x10000, n) + b"\0" * 26}
    head, body, at = struct.pack(">IHHHH", 0x10000, len(tables), 64, 2, 32), b"", 12 + 16 * len(tables)
    for tag, data in sorted(tables.items()):
        head += tag + struct.pack(">III", 0, at + len(body), len(data))
        body += data + b"\0" * (-len(data) % 4)
    return head + body


def composite(*parts):
    return struct.pack(">hhhhh", -1, 0, 0, 500, 500) + b"".join(
        struct.pack(">HHbb", 0x22 if i + 1 < len(parts) else 2, g, 1, 1) for i, g in enumerate(parts))


def with_font(data, key): return pdf(b"BT /F 80 Tf 9 100 Td (AAAA) Tj /F .8 Tf (AAAA) Tj ET", b"/Font<</F 5 0 R>>",
    [b"<</Type/Font/Subtype/%s/BaseFont/A/FirstChar 65/LastChar 65/Widths[600]/FontDescriptor 6 0 R>>" % (b"TrueType" if key == b"FontFile2" else b"Type1"),
     b"<</Type/FontDescriptor/FontName/A/Flags 32/FontBBox[0 0 9 9]/ItalicAngle 0/Ascent 9/Descent 0/CapHeight 9/StemV 9/%s 7 0 R>>" % key,
     stream(data, b"/Subtype/Type1C" if key == b"FontFile3" else b"")])


box = struct.pack(">hhhhh", 1, 0, 0, 500, 500) + struct.pack(">HH", 3, 0) + b"\1" * 4 + struct.pack(">hhhhhhhh", 0, 500, 0, -500, 0, 0, 500, 0)
CASES["glyph-in-itself"] = with_font(truetype([b"", composite(*[1] * 60)]), b"FontFile2")
CASES["glyph-tower"] = with_font(truetype([b""] + [composite(*[k + 2] * 60) for k in range(7)] + [box]), b"FontFile2")


def subroutines(levels, calls):
    """A CFF font whose A calls subroutines that call others."""
    def index(items):
        off = [1]
        for i in items: off.append(off[-1] + len(i))
        return struct.pack(">HB", len(items), 4) + b"".join(struct.pack(">I", o) for o in off) + b"".join(items)
    call = lambda k: bytes([139 + k - 107]) + b"\x1d"
    subrs = [call(k + 1) * calls + b"\x0b" for k in range(levels)] + [b"\x8c\x8c\x05" * 20 + b"\x0b"]
    letters = index([b"\x0e", b"\x8b\x8b\x15" + call(0) * calls + b"\x0e"])
    head = b"\1\0\4\1" + index([b"A"])
    top = lambda a, b: index([b"\x1d" + struct.pack(">i", a) + b"\x0f" + b"\x1d" + struct.pack(">i", b) + b"\x11"])
    rest = b"\0\0" + index(subrs)
    at = len(head + top(0, 0) + rest)
    return head + top(at, at + 3) + rest + b"\0\0\x22" + letters


CASES["subroutine-tower"] = with_font(subroutines(9, 100), b"FontFile3")
# Repeated Form XObjects with huge indirect numeric arrays (empty and non-empty)
CASES["form-huge-bbox-empty"] = pdf(b"/X Do " * 60000, b"/XObject<</X 5 0 R>>",
    [stream(b"", b"/Type/XObject/Subtype/Form/BBox 6 0 R/Matrix 7 0 R/Resources<<>>"),
     b"[0 0 1 1" + b" 0" * 20000 + b"]", b"[1 0 0 1 0 0" + b" 0" * 20000 + b"]"])
CASES["form-huge-bbox-drawn"] = pdf(b"/X Do " * 20000, b"/XObject<</X 5 0 R>>",
    [stream(b"0 0 1 1 re f", b"/Type/XObject/Subtype/Form/BBox 6 0 R/Matrix 7 0 R/Resources<<>>"),
     b"[0 0 1 1" + b" 0" * 20000 + b"]", b"[1 0 0 1 0 0" + b" 0" * 20000 + b"]"])
# Thick micro-dashed multi-subpath strokes: identical, shifted parallel, rotated, and sparse rotated
CASES["dash-thick-repeat"] = pdf(b"0 0 1 RG 1000 w [.016 .016] 0 d\n" + b"0 250 m 500 250 l\n" * 6600 + b"S")
CASES["dash-thick-shifted"] = pdf(b"0 0 1 RG 1000 w [.016 .016] 0 d\n" +
    b"".join(b"0 %.3f m 500 %.3f l\n" % (250 + 0.01 * k, 250 + 0.01 * k) for k in range(4000)) + b"S")
CASES["dash-thick-rotated"] = pdf(b"0 0 1 RG 1000 w [.016 .016] 0 d\n" +
    b"".join(b"%.3f %.3f m %.3f %.3f l\n" % (250 - 250 * __import__('math').cos(k * 0.01),
             250 - 250 * __import__('math').sin(k * 0.01),
             250 + 250 * __import__('math').cos(k * 0.01),
             250 + 250 * __import__('math').sin(k * 0.01)) for k in range(3000)) + b"S")
CASES["dash-thick-sparse-rot"] = pdf(b"0 0 1 RG 1000 w [.0001 1] 0 d\n" +
    b"".join(b"%.3f %.3f m %.3f %.3f l\n" % (250 - 250 * __import__('math').cos(k * 0.01),
             250 - 250 * __import__('math').sin(k * 0.01),
             250 + 250 * __import__('math').cos(k * 0.01),
             250 + 250 * __import__('math').sin(k * 0.01)) for k in range(3000)) + b"S")
# Sub-pixel polygons with 25..32 vertices straddling 1x1, 1x2, 2x1 and 2x2 pixel borders (convex and concave)
_m = __import__('math')
_subpx = []
for _n in (25, 28, 32):
    for _cx, _cy in ((10.0, 10.0), (10.24, 10.0), (10.0, 10.24), (10.24, 10.24), (12.5, 12.5)):
        for _star in (0, 1):
            _pts = []
            for _k in range(_n):
                _r = 0.11 if (_star and (_k & 1)) else 0.21
                _a = 2.0 * _m.pi * _k / _n
                _pts.append(b"%.5f %.5f %s " % (_cx + _r * _m.cos(_a), _cy + _r * _m.sin(_a), b"l" if _k else b"m"))
            _subpx.append(b"".join(_pts) + b"h f\n")
CASES["subpx-32-gon"] = pdf(b".2 .5 .8 rg\n" + b"".join(_subpx))
# Adversarial crossing-edge polygon (O(n^2) guard in strip edge sorting)
_cross = [b"0 0 m "]
for _k in range(1500):
    _x0 = 10.0 + (_k % 480)
    _x1 = 490.0 - (_k % 480)
    _cross.append(b"%.1f 10 l %.1f 490 l " % (_x0, _x1))
CASES["crossing-edges-sort"] = pdf(b".3 .6 .2 rg\n" + b"".join(_cross) + b"h f*")
# Large content stream (>200 KB) mixing hex strings and BI..EI inline images with embedded ' f ' bytes
_wave_chunk = (b"0 0 1 rg 10 10 20 20 re f "
               b"BT /F 10 Tf 10 40 Td <41422066204344> Tj ET "
               b"q 8 0 0 8 30 30 cm BI /W 2 /H 2 /BPC 8 /CS /G ID f S \nEI Q\n")
CASES["inline-img-hex-wave"] = pdf(_wave_chunk * 2000,
    b"/Font<</F<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>>>")
# Little that gives a lot: 4 GB of blanks between two squares: both are to be drawn
_z = __import__('zlib').compressobj(9, 8, -15)
_blank = [_z.compress(x) + _z.flush(3) for x in (b"0 0 1 rg 0 0 250 500 re f " + b" " * (1 << 24), b" " * (1 << 24))]
CASES["blanks-of-4-gb"] = pdf(b"").replace(b"<</Length 0>>stream\n\n", b"%b" % stream(b"\x78\x9c" + _blank[0] + _blank[1] * 255 +
    _z.compress(b" 1 0 0 rg 250 0 250 500 re f") + _z.flush() + b"\0" * 4, b"/Filter/FlateDecode").replace(b"endstream", b""))
ENDS = {"blanks-of-4-gb": [(0, 0, 255), (255, 0, 0)]}  # the colours halfway down, at a quarter and three quarters across
# Many rectangles of one colour, and then a clip away from them: it is not theirs
CASES["rectangles-then-clip"] = pdf(b"1 0 0 rg " + b"".join(b"%d 0 1 500 re f " % x for x in range(500)) +
    b"q 0 0 9 9 re W n 0 0 1 rg BT /F 5 Tf (A) Tj ET Q", b"/Font<</F<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>>>")
ENDS["rectangles-then-clip"] = [(255, 0, 0)] * 2
for i in range(pages): CASES["extreme-%d-%d" % (seed, i)] = extreme()

tmp = tempfile.mkdtemp()
env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0:allocator_may_return_null=1")


def run(item):
    name, data = item
    at = os.path.join(tmp, name + ".pdf")
    with open(at, "wb") as f: f.write(data)
    try:
        p = subprocess.run([exe, at, "1040", os.path.join(tmp, name), "1"], capture_output=True, timeout=30, env=env)
        said = [l for l in p.stderr.decode("latin1").split("\n") if "runtime error" in l or "SUMMARY" in l]
        why = said[0] if said else "ended with %d" % p.returncode if p.returncode < 0 else None
        if not why and name in ENDS:
            with open(os.path.join(tmp, name + "_p1.ppm"), "rb") as f: px = f.read()[-3 * 1040 * 1040:]
            got = [tuple(px[3 * (520 * 1040 + x):][:3]) for x in (260, 780)]
            if got != ENDS[name]: why = "drew %s" % got
    except subprocess.TimeoutExpired:
        why = "does not end"
    for f in os.listdir(tmp):
        if f.startswith(name + "_p"): os.remove(os.path.join(tmp, f))
    if why:
        os.makedirs("broken", exist_ok=True)
        shutil.move(at, os.path.join("broken", name + ".pdf"))
    else: os.remove(at)
    return name, why


with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as pool: bad = [(n, w) for n, w in pool.map(run, CASES.items()) if w]
for n, w in bad: print("FAIL", n, w[:200])
print("%d pages, %d failed" % (len(CASES), len(bad)))
sys.exit(1 if bad else 0)
