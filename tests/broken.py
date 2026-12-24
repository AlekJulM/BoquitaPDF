#!/usr/bin/env python3
"""Pages that are extreme or broken: they have to end, and soon, without a crash or a report of the sanitizers.

    broken.py READER [PAGES [SEED]]     READER takes FILE SIDE PREFIX PAGE

Best with a build with -fsanitize=address,undefined,float-cast-overflow. What fails is left in ./broken."""
import os, random, re, struct, subprocess, sys, tempfile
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
    except subprocess.TimeoutExpired:
        why = "does not end"
    for f in os.listdir(tmp):
        if f.startswith(name + "_p"): os.remove(os.path.join(tmp, f))
    if why:
        os.makedirs("broken", exist_ok=True)
        os.replace(at, os.path.join("broken", name + ".pdf"))
    else: os.remove(at)
    return name, why


with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as pool: bad = [(n, w) for n, w in pool.map(run, CASES.items()) if w]
for n, w in bad: print("FAIL", n, w[:200])
print("%d pages, %d failed" % (len(CASES), len(bad)))
sys.exit(1 if bad else 0)
