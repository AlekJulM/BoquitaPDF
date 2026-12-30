#!/usr/bin/env python3
"""Text and font programs whose drawing is known beforehand. The fonts are written by font_programs.py, and each page is
compared with another that says the same without the feature in question: the outlines as plain paths, or the same glyphs
with the simplest program, or each one placed alone with Tm. Against ISO 32000-1 and Adobe Technical Notes 5176 (CFF),
5177 (Type 2) and 5015 (Type 1, multiple master).
Usage: fonts.py CLI [random pages of each kind]"""
import math
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

from font_programs import FLEX_SUBRS, cff, cid_cff, encoding_table, fixed, int16, int32, short_number, type1, type2_bias

SIDE = 400
MOST = 8  # levels of 255 that a glyph may differ from its outline drawn as a path
PENDING = {("text knockout", "true, two strings")}  # known to be wrong: said, but not counted as failed


# --- Documents

class Pdf:
    def __init__(self):
        self.objects = []

    def add(self, body):
        self.objects.append(body if isinstance(body, bytes) else body.encode("latin-1"))
        return "%d 0 R" % len(self.objects)

    def stream(self, body, entries=""):
        body = body if isinstance(body, bytes) else body.encode("latin-1")
        return self.add(b"<<%s/Length %d>>stream\n%s\nendstream" % (entries.encode(), len(body), body))

    def page(self, content, resources=""):
        """The whole file, with this only page"""
        contents, parent = self.stream(content), "%d 0 R" % (len(self.objects) + 3)
        page = self.add("<</Type/Page/Parent %s/MediaBox[0 0 %d %d]/Resources<<%s>>/Contents %s>>" % (parent, SIDE, SIDE, resources, contents))
        root = self.add("<</Type/Catalog/Pages %s>>" % self.add("<</Type/Pages/Kids[%s]/Count 1>>" % page))
        out, at = b"%PDF-1.7\n", []
        for i, body in enumerate(self.objects, 1):
            at.append(len(out))
            out += b"%d 0 obj\n%s\nendobj\n" % (i, body)
        end = len(out)
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(at) + 1) + b"".join(b"%010d 00000 n \n" % a for a in at)
        return out + b"trailer<</Size %d/Root %s>>\nstartxref\n%d\n%%%%EOF" % (len(at) + 1, root.encode(), end)


def content(ops, resources=""):
    return Pdf().page(ops, resources)


def paths(*shapes, color="0 g"):
    """shapes: pairs of an outline in units of the glyph and the matrix that takes it to the page"""
    return content(color + " " + " ".join("q %s cm %s f Q" % (" ".join("%.6f" % v for v in m), outline) for outline, m in shapes))


def descriptor(pdf, program, key):
    subtype = {"FontFile": "", "Type1C": "/Subtype/Type1C", "CIDFontType0C": "/Subtype/CIDFontType0C"}[key]
    return pdf.add("<</Type/FontDescriptor/FontName/T/Flags 4/FontBBox[-2000 -2000 3000 3000]/%s %s>>" % (
        "FontFile" if key == "FontFile" else "FontFile3", pdf.stream(program, subtype)))


def simple(program, names=("A",), ops="BT /F 200 Tf 50 100 Td (A) Tj ET", encoding=True, first=65, resources=""):
    """A page with a font of names, Type 1 or CFF, whose glyphs have the codes from the first on and are 1000 wide"""
    pdf = Pdf()
    d = descriptor(pdf, program, "FontFile" if program[:2] == b"%!" else "Type1C")
    font = pdf.add("<</Type/Font/Subtype/Type1/BaseFont/T/FirstChar %d/LastChar %d/Widths[%s]/FontDescriptor %s%s>>" % (
        first, first + len(names) - 1, "1000 " * len(names), d,
        "/Encoding<</Type/Encoding/Differences[%d %s]>>" % (first, " ".join("/" + n for n in names)) if encoding else ""))
    return pdf.page(ops, "/Font<</F %s>>%s" % (font, resources))


def composite(program, ops, encoding="/Identity-H", cmaps=(), more="/DW 1000"):
    """A page with a CID font. cmaps: streams for its /Encoding, each one the /UseCMap of the next if that has PREVIOUS"""
    pdf = Pdf()
    for cmap in cmaps:
        entries, body = cmap if isinstance(cmap, tuple) else ("", cmap)
        encoding = pdf.stream(body, "/Type/CMap/CMapName/X" + entries.replace("PREVIOUS", encoding))
    font = pdf.add("<</Type/Font/Subtype/CIDFontType0/BaseFont/T/CIDSystemInfo<</Registry(Adobe)/Ordering(Identity)/Supplement 0>>"
                   "/FontDescriptor %s%s>>" % (descriptor(pdf, program, "CIDFontType0C"), more))
    return pdf.page(ops, "/Font<</F %s>>" % pdf.add("<</Type/Font/Subtype/Type0/BaseFont/T/Encoding %s/DescendantFonts[%s]>>" % (encoding, font)))


# --- Outlines

def rect(x0, y0, x1, y1):
    return "%g %g m %g %g l %g %g l %g %g l h" % (x0, y0, x1, y0, x1, y1, x0, y1)


def outline(x, y, *segments):
    """A path from a point, with the steps of each line (2 numbers) or curve (6). Curves go as short lines: how the engine cuts
    those of a path is not what is looked at here"""
    out, t = ["%g %g m" % (x, y)], np.linspace(0, 1, 65)[1:, None]
    for s in segments:
        p = np.cumsum([(x, y)] + [s[i:i + 2] for i in range(0, len(s), 2)], 0)
        if len(s) == 6:
            p = (1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1] + 3 * t * t * (1 - t) * p[2] + t ** 3 * p[3]
        else:
            p = p[1:]
        out += ["%.4f %.4f l" % tuple(q) for q in p]
        x, y = p[-1]
    return " ".join(out) + " h"


def box(x0, y0, x1, y1):
    """The Type 2 program of rect()"""
    return [x0, y0, "rmoveto", x1 - x0, "hlineto", y1 - y0, "vlineto", x0 - x1, "hlineto", "endchar"]


def box1(x, y, side):
    """A square for Type 1, without the ends"""
    return [x, y, "rmoveto", side, "hlineto", side, "vlineto", -side, "hlineto", "closepath"]


EMPTY = ["endchar"]
LOOP = (-100, 500, 500, 0, -400, -500)  # a curve that ends where it starts
SQUARE, SQUARE_PATH = box(100, 100, 400, 400), rect(100, 100, 400, 400)
AT = (0.2, 0, 0, 0.2, 50, 100)  # where simple() draws its glyph


def glyph2(name, program, path, **more):
    return name, simple(cff({".notdef": EMPTY, "A": program}, **more)), paths((path, AT))


# --- Type 2

def type2_arithmetic():
    cases = {  # what leaves 250 in the stack
        "add": [100, 150, "add"], "sub": [400, 150, "sub"], "mul": [25, 10, "mul"], "div": [1000, 4, "div"], "neg": [-250, "neg"],
        "abs": [-250, "abs"], "sqrt": [250, 250, "mul", "sqrt"], "drop": [250, 99, "drop"], "exch": [4, 1000, "exch", "div"],
        "dup": [125, "dup", "add"], "and": [3, 5, "and", 250, "mul"], "and with 0": [3, 0, "and", 99, "mul", 250, "add"],
        "or": [0, 5, "or", 250, "mul"], "not": [0, "not", 250, "mul"], "eq": [7, 7, "eq", 250, "mul"],
        "ifelse less": [250, 99, 1, 2, "ifelse"], "ifelse more": [99, 250, 3, 2, "ifelse"], "ifelse equal": [250, 99, 2, 2, "ifelse"],
        "put and get": [250, 5, "put", 5, "get"], "random": [250, 99, 0, "random", "ifelse"], "random up to 1": [250, 99, "random", 1, "ifelse"],
        "index": [250, 1, 2, 2, "index", 4, 1, "roll", "drop", "drop", "drop"], "index below 0": [250, -3, "index", "add", 2, "div"],
        "roll down": [250, 1, 2, 3, -1, "roll", "exch", "drop", "exch", "drop"], "roll up": [1, 2, 250, 3, 1, "roll", "drop", "drop"],
        "roll more than a turn": [1, 2, 3, 4, 250, 5, 6, "roll", "drop", "drop", "drop", "drop"],
        "16.16": [249.5, 0.5, "add"], "int16": [int16(280), int16(-30), "add"]}
    path = outline(100, 100, (250, 0), (0, 300), (-50, 0))
    for name, ops in cases.items():
        yield glyph2(name, [100, 100, "rmoveto"] + ops + ["hlineto", 300, "vlineto", -50, "hlineto", "endchar"], path)


def type2_flex():
    def case(name, start, ops, *segments):
        return glyph2(name, [*start, "rmoveto", *ops, "rlineto", "endchar"], outline(*start, *segments))
    yield case("flex", (100, 200), [50, 60, 70, 40, 80, 0, 90, 0, 100, -40, 60, -60, 50, "flex", -100, -250],
               (50, 60, 70, 40, 80, 0), (90, 0, 100, -40, 60, -60), (-100, -250))
    yield case("hflex", (100, 200), [50, 60, 70, 80, 90, 100, 60, "hflex", -100, -150],
               (50, 0, 60, 70, 80, 0), (90, 0, 100, -70, 60, 0), (-100, -150))
    yield case("hflex1", (100, 200), [50, 20, 60, 70, 80, 90, 100, -40, 60, "hflex1", -100, -150],
               (50, 20, 60, 70, 80, 0), (90, 0, 100, -40, 60, -50), (-100, -150))
    yield case("flex1, level", (100, 200), [50, 20, 60, 70, 80, 10, 90, -10, 100, -40, 60, "flex1", -100, -150],
               (50, 20, 60, 70, 80, 10), (90, -10, 100, -40, 60, -50), (-100, -150))
    yield case("flex1, upright", (300, 100), [20, 50, 70, 60, 10, 80, -10, 90, -40, 100, 60, "flex1", -150, -100],
               (20, 50, 70, 60, 10, 80), (-10, 90, -40, 100, -50, 60), (-150, -100))


def type2_hints():
    level = [0, 20, 100, 20, "hstemhm"]
    for name, before in {
            "vstem not said": level + [0, 20, 50, 20, "hintmask", b"\xf0"], "9 stems, 2 bytes": level + [10, 20] * 7 + ["hintmask", b"\xff\x80"],
            "8 stems, 1 byte": level + [10, 20] * 6 + ["hintmask", b"\xff"], "no hstem": [10, 20] * 3 + ["hintmask", b"\xe0"],
            "width before the stems": [700] + [10, 20] * 3 + ["hintmask", b"\xe0"], "width before hstem": [700, 0, 20, "hstem", 0, 20, "vstem"],
            "vstemhm": level + [0, 20, "vstemhm", "hintmask", b"\xe0"], "cntrmask": level + [0, 20, "cntrmask", b"\xe0", "hintmask", b"\xe0"],
            "bytes like operators": level + [10, 20] * 7 + ["hintmask", b"\x0e\x0b", "cntrmask", b"\x0e\x80"], "width": [700]}.items():
        yield glyph2(name, before + SQUARE, SQUARE_PATH)
    yield glyph2("mask in the middle", level + [0, 20, "hintmask", b"\xe0"] + SQUARE[:5] + ["hintmask", b"\x60"] + SQUARE[5:], SQUARE_PATH)
    yield glyph2("width before hmoveto", [700, 100, "hmoveto"] + SQUARE[3:], rect(100, 0, 400, 300))
    yield glyph2("width before vmoveto", [700, 100, "vmoveto"] + SQUARE[3:], rect(0, 100, 300, 400))
    yield glyph2("stems in a subroutine, mask out", [-107, "callsubr", 0, 20, "hintmask", b"\xe0"] + SQUARE, SQUARE_PATH, subrs=[level + ["return"]])


def type2_subroutines():
    yield glyph2("local to global", [-107, "callsubr"], SQUARE_PATH, subrs=[[-106, "callsubr"], [-107, "callgsubr"]], gsubrs=[SQUARE])
    for count in (1239, 1240, 33899, 33900):
        many = [["return"]] * count
        many[1000] = SQUARE
        yield glyph2("%d local" % count, [1000 - type2_bias(count), "callsubr"], SQUARE_PATH, subrs=many)
        yield glyph2("%d global" % count, [1000 - type2_bias(count), "callgsubr"], SQUARE_PATH, gsubrs=many)
    yield glyph2("10 levels", [-107, "callsubr"], SQUARE_PATH, subrs=[[i - 106, "callsubr"] for i in range(9)] + [SQUARE])
    yield glyph2("operands before, operator in", [100, 100, -107, "callsubr", -106, "callsubr"] + SQUARE[5:], SQUARE_PATH,
                 subrs=[["rmoveto", "return"], [300, "hlineto", "return"]])


def type2_curves():
    def case(name, ops, *segments):
        return glyph2(name, [100, 100, "rmoveto", *ops, "endchar"], outline(100, 100, *segments))
    yield case("rcurveline", [100, 50, 100, 50, 100, -100, 0, 200, "rcurveline"], (100, 50, 100, 50, 100, -100), (0, 200))
    yield case("rlinecurve", [300, 0, -50, 200, -50, 100, -50, -50, "rlinecurve"], (300, 0), (-50, 200, -50, 100, -50, -50))
    yield case("vvcurveto", [20, 150, 100, 50, 60, "vvcurveto", 300, "hlineto"], (20, 150, 100, 50, 0, 60), (300, 0))
    yield case("hhcurveto", [20, 150, 100, 50, 60, "hhcurveto", 300, "vlineto"], (150, 20, 100, 50, 60, 0), (0, 300))
    yield case("hvcurveto", [150, 60, 100, 90, 80, -30, 50, 60, 20, "hvcurveto"], (150, 0, 60, 100, 0, 90), (0, 80, -30, 50, 60, 20))
    yield case("vhcurveto", [150, 60, 100, 90, 80, 30, -150, -60, 20, "vhcurveto"], (0, 150, 60, 100, 90, 0), (80, 0, 30, -150, 20, -60))
    yield case("vlineto", [200, 300, -100, -50, "vlineto"], (0, 200), (300, 0), (0, -100), (-50, 0))
    yield case("ends where it starts", [*LOOP, "rrcurveto"], LOOP)
    yield case("hlineto", [300, 200, -100, 50, "hlineto"], (300, 0), (0, 200), (-100, 0), (0, 50))


def type2_seac():
    parts = {".notdef": EMPTY, "A": box(100, 0, 500, 400), "grave": box(50, 0, 150, 100)}
    want = paths((rect(100, 0, 500, 400) + " " + rect(200, 500, 300, 600), AT))
    for name, width in (("endchar", []), ("endchar with width", [600])):
        yield name, simple(cff(dict(parts, own=width + [150, 500, 65, 193, "endchar"])), ["own"]), want


# --- CFF: names, codes, matrix

def cff_tables():
    font = {".notdef": SQUARE, "A": EMPTY, "B": EMPTY}
    yield "name that is missing: .notdef", simple(cff(font), ["other"]), paths((SQUARE_PATH, AT))
    yield glyph2("matrix of 2000 units", SQUARE, SQUARE_PATH, matrix=(0.0005, 0, 0, 0.0005, 0, 0))[:2] + (paths((SQUARE_PATH, (0.1, 0, 0, 0.1, 50, 100))),)
    yield glyph2("slanted matrix", SQUARE, SQUARE_PATH, matrix=(0.001, 0, 0.0002, 0.001, 0, 0))[:2] + (paths((SQUARE_PATH, (0.2, 0, 0.04, 0.2, 50, 100))),)

    def font_of(count, *drawn):
        """Only the glyphs with these numbers draw something: a box as wide as its place in the list"""
        return {".notdef" if not i else "own%d" % i: box(0, 0, 200 * drawn.index(i) + 200, 500) if i in drawn else EMPTY for i in range(count)}

    def want(count):
        return paths(*((rect(0, 0, 200 * i + 200, 500), (0.1, 0, 0, 0.1, 50 + 100 * i, 100)) for i in range(count)))
    two = "BT /F 100 Tf 50 100 Td (AB) Tj ET"
    for name, charset, drawn, names in (("ISOAdobe", "ISOAdobe", (34, 13), ["A", "comma"]),
                                        ("Expert", "Expert", (4, 12), ["dollaroldstyle", "comma"]),
                                        ("ExpertSubset", "ExpertSubset", (2, 8), ["dollaroldstyle", "comma"]),
                                        ("form 1", 1, (3, 9), ["own3", "own9"]), ("form 2", 2, (3, 9), ["own3", "own9"])):
        yield "charset " + name, simple(cff(font_of(40, *drawn), charset=charset), names, two), want(2)
    for name, encoding in (("form 0", encoding_table([67, 66, 65])), ("form 1", encoding_table([64, 65, 66], 1))):
        drawn = (3, 2) if name == "form 0" else (2, 3)
        yield "encoding " + name, simple(cff(font_of(4, *drawn), encoding=encoding), "AB", two, encoding=False), want(2)
    named = {".notdef": EMPTY, "A": box(0, 0, 200, 500), "exclamsmall": box(0, 0, 400, 500)}
    yield "encoding with a supplement", simple(cff(named, encoding=encoding_table([90, 66], 0, [(65, "A")])), "AB", two, encoding=False), want(2)
    yield "encoding Standard", simple(cff(named, encoding=0), "A", two, encoding=False), want(1)
    yield "encoding Expert", simple(cff(named, encoding=1), "A", "BT /F 100 Tf 150 100 Td (!) Tj ET", encoding=False, first=33), paths(
        (rect(0, 0, 400, 500), (0.1, 0, 0, 0.1, 150, 100)))


# --- Type 1

def glyph1(name, program, path=SQUARE_PATH, at=AT, **more):
    return name, simple(type1({".notdef": [0, 500, "hsbw", "endchar"], "A": program}, **more)), paths((path, at))


def type1_programs():
    start, square = [0, 1000, "hsbw"], [0, 1000, "hsbw"] + box1(100, 100, 300) + ["endchar"]
    yield glyph1("square", square)
    yield glyph1("side bearing", [60, 1000, "hsbw"] + box1(40, 100, 300) + ["endchar"])
    yield glyph1("sbw", [60, 50, 1000, 0, "sbw"] + box1(40, 50, 300) + ["endchar"])
    yield glyph1("div", start + [200, 2, "div", 100, "rmoveto", 30000, 100, "div", "hlineto"] + square[8:])
    yield glyph1("hints", start + [1, 2, 3, 4, 5, 6, "hstem3", 1, 2, 3, 4, 5, 6, "vstem3", "dotsection"] + square[3:])
    yield glyph1("the point after closepath", start + [100, 100, "rmoveto", 300, "hlineto", 300, "vlineto", "closepath",
                                                      -300, "hlineto", -300, "vlineto", "closepath", "endchar"])
    yield glyph1("curves", start + [100, 100, "rmoveto", 150, 60, 100, 90, "vhcurveto", 150, 60, 100, -90, "hvcurveto",
                                    -100, -50, -50, -60, -100, 20, "rrcurveto", "closepath", "endchar"],
                 outline(100, 100, (0, 150, 60, 100, 90, 0), (150, 0, 60, 100, 0, -90), (-100, -50, -50, -60, -100, 20)))
    yield glyph1("a curve that ends where it starts", start + [100, 100, "rmoveto", *LOOP, "rrcurveto", "closepath", "endchar"], outline(100, 100, LOOP))
    yield glyph1("hint replacement", square[:8] + [4, 1, 3, "callothersubr", "pop", "callsubr"] + square[8:], subrs=FLEX_SUBRS + [[0, 20, "vstem", "return"]])
    yield glyph1("counters", start + [1] * 22 + [22, 12, "callothersubr", 1, 2, 2, 13, "callothersubr"] + square[3:])
    steps = [(150, 40), (-100, 20), (70, -20), (80, 0), (90, 0), (70, -30), (-10, -10)]  # the first goes to the point of reference
    flex = [1, "callsubr"] + [item for s in steps for item in (*s, "rmoveto", 2, "callsubr")] + [50, 450, 200, 0, "callsubr"]
    yield glyph1("flex", start + [100, 200, "rmoveto"] + flex + [-200, -100, "rlineto", "closepath", "endchar"],
                 outline(100, 200, (50, 60, 70, -20, 80, 0), (90, 0, 70, -30, -10, -10), (-200, -100)))
    accented = {".notdef": EMPTY, "A": [80, 1000, "hsbw"] + box1(20, 0, 400) + ["endchar"], "grave": [30, 300, "hsbw"] + box1(0, 0, 100) + ["endchar"],
                "own": [80, 1000, "hsbw", 30, 200, 500, 65, 193, "seac"]}
    # the origin of the accent is at adx + sbx - asb, and its own side bearing is 30
    yield "seac", simple(type1(accented), ["own"]), paths((rect(100, 0, 500, 400) + " " + rect(280, 500, 380, 600), AT))


def type1_files():
    square = [0, 1000, "hsbw"] + box1(100, 100, 300) + ["endchar"]
    for n in (-1, 0, 1, 8):
        yield glyph1("lenIV %d" % n, square, len_iv=n)
    yield glyph1("eexec in hexadecimal", square, hexadecimal=True)
    yield glyph1("matrix", square, matrix="0.0005 0 0 0.0005 0 0", at=(0.1, 0, 0, 0.1, 50, 100))
    empty = [0, 500, "hsbw", "endchar"]
    for name, code in (("65", "65"), ("8#101", "8#101")):
        own = "256 array\n0 1 255 {1 index exch /.notdef put} for\ndup %s /own put\nreadonly def" % code
        yield "encoding, " + name, simple(type1({".notdef": empty, "own": square}, encoding=own), encoding=False), paths((SQUARE_PATH, AT))
    yield "StandardEncoding", simple(type1({".notdef": empty, "A": square}), encoding=False), paths((SQUARE_PATH, AT))
    loud, two = {".notdef": square, "B": [0, 1000, "hsbw"] + box1(0, 0, 500) + ["endchar"]}, "BT /F 100 Tf 50 100 Td (AB) Tj ET"
    last = (rect(0, 0, 500, 500), (0.1, 0, 0, 0.1, 150, 100))
    yield "name that is missing: .notdef", simple(type1(loud), ["other", "B"], two), paths((SQUARE_PATH, (0.1, 0, 0, 0.1, 50, 100)), last)
    yield "but space draws nothing", simple(type1(loud), ["space", "B"], two), paths(last)


def multiple_master():
    """Othersubrs 14 to 18: the values of the first master, and then for each value how much the others differ from it"""
    vector = "/WeightVector [%s] def\n/$Blend {0.1 mul exch 0.45 mul add add } bind def\n"
    start, end = [0, 1000, "hsbw"], ["closepath", "endchar"]

    def blend(othersubr, *operands):
        return [*operands, len(operands), othersubr, "callothersubr"] + ["pop"] * {14: 1, 15: 2, 16: 3, 17: 4, 18: 6}[othersubr]
    two = {"more": vector % "0.25 0.75 "}
    yield glyph1("1 value", start + [100, 100, "rmoveto"] + blend(14, 150, 200) + ["hlineto", 300, "vlineto", -300, "hlineto"] + end, **two)
    yield glyph1("2 values", start + blend(15, 40, 100, 80, 0) + ["rmoveto", 300, "hlineto", 300, "vlineto", -300, "hlineto"] + end, **two)
    path = outline(100, 100, (0, 150, 60, 100, 90, 0), (100, -200))
    yield glyph1("3 values", start + [100, 100, "rmoveto", 150] + blend(16, 30, 25, 90, 40, 100, 0) + ["vhcurveto", 100, -200, "rlineto"] + end, path, **two)
    yield glyph1("4 values", start + [100, 100, "rmoveto"] + blend(17, 0, 30, 25, 90, 200, 40, 100, 0) + ["vhcurveto", 100, -200, "rlineto"] + end, path, **two)
    yield glyph1("6 values", start + [100, 100, "rmoveto"] + blend(18, 0, 0, 30, 25, 90, 60, 0, 200, 40, 100, 0, -80) + [
        "rrcurveto", 100, -200, "rlineto"] + end, path, **two)
    yield glyph1("4 masters", start + [100, 100, "rmoveto"] + blend(14, 100, 400, 300, 100) + ["hlineto", 300, "vlineto", -300, "hlineto"] + end,
                 more=vector % "0.25 0.25 0.25 0.25")


# --- CID-keyed fonts. Four glyphs, with the CIDs 10, 20, 30, 40, and a .notdef that is seen

SHAPES = [(400, 400, 600, 600), (100, 100, 400, 400), (100, 100, 900, 300), (300, 0, 500, 800), (0, 0, 500, 500)]
CIDS = [10, 20, 30, 40]
BOXES = [box(*s) for s in SHAPES]
FOUR = cid_cff(BOXES, CIDS, [0] * 5)
THOUSANDTH = (0.001, 0, 0, 0.001, 0, 0)


def shape(glyph, x, y, sx=0.1, sy=0.1):
    return rect(*SHAPES[glyph]), (sx, 0, 0, sy, x, y)


def row(*glyphs):
    """At the places of show(), for glyphs that are 1000 wide"""
    return paths(*(shape(g, 50 + 100 * i, 100) for i, g in enumerate(glyphs)))


def show(codes):
    return "BT /F 100 Tf 50 100 Td <%s> Tj ET" % codes


def cid_fonts():
    codes, half = "000A0014001E0028", (0.0005, 0, 0, 0.0005, 0, 0)
    select = [0, 0, 1, 0, 1]
    for form in (0, 3):
        fonts = [{"subrs": [["return"], BOXES[1]]}, {"subrs": [["return"]] * 1240 + [BOXES[2]]}]
        programs = [BOXES[0], [-106, "callsubr"], [1240 - 1131, "callsubr"], BOXES[3], BOXES[4]]
        yield "FDSelect %d, subroutines of each font" % form, composite(cid_cff(programs, CIDS, select, fonts, select_form=form), show(codes)), row(1, 2, 3, 4)
    halves = paths(shape(1, 50, 100), shape(2, 150, 100, 0.05, 0.05), shape(3, 250, 100), shape(4, 350, 100, 0.05, 0.05))
    for name, fonts, matrix, want in (
            ("matrix of each font", [{"matrix": THOUSANDTH}, {"matrix": half}], None, halves),
            ("matrix of each font by that of the top", [{"matrix": (1, 0, 0, 1, 0, 0)}, {"matrix": (0.5, 0, 0, 0.5, 0, 0)}], THOUSANDTH, halves),
            ("matrix only at the top", [{}, {}], half, paths(*(shape(g, 100 * g - 50, 100, 0.05, 0.05) for g in range(1, 5)))),
            ("0.001 given twice", [{"matrix": THOUSANDTH}] * 2, THOUSANDTH, row(1, 2, 3, 4))):
        yield name, composite(cid_cff(BOXES, CIDS, select, fonts, matrix), show(codes)), want
    for charset in (0, 1, 2):  # not valid here, they are lists of names: each glyph has its own number as CID
        yield "charset %d is the identity" % charset, composite(cid_cff(BOXES, charset, [0] * 5), show("0001000200030004")), row(1, 2, 3, 4)
    yield "CID that is missing: .notdef", composite(FOUR, show("000A0063")), row(1, 0)


def cmap(body="", before="", spaces="", vertical=False):
    if spaces:
        body = "%d begincodespacerange %s endcodespacerange\n%s" % (spaces.count("<") // 2, spaces, body)
    return "/CIDInit /ProcSet findresource begin 12 dict begin begincmap %s /CMapName /X def%s\n%s\nendcmap end end" % (
        before, " /WMode 1 def" if vertical else "", body)


def cmaps():
    mixed, two = "<00><7F> <8000><BFFF> <C00000><FFFFFF>", "<0000><FFFF>"
    yield "codes of 1, 2 and 3 bytes", composite(FOUR, show("418101C1020341"), cmaps=[
        cmap("3 begincidchar <41> 10 <8101> 20 <C10203> 30 endcidchar", spaces=mixed)]), row(1, 2, 3, 1)
    yield "usecmap of Identity-H", composite(FOUR, show("000A0001"), cmaps=[
        cmap("1 begincidchar <0001> 20 endcidchar", "/Identity-H usecmap")]), row(1, 2)
    yield "usecmap of Identity-V", composite(FOUR, "BT /F 100 Tf 100 188 Td <000A> Tj 100 0 Td <0001> Tj ET", cmaps=[
        cmap("1 begincidchar <0001> 20 endcidchar", "/Identity-V usecmap", vertical=True)]), row(1, 2)
    first = cmap("2 begincidchar <0001> 10 <0002> 20 endcidchar", spaces=two)
    chain = [("/UseCMap PREVIOUS", cmap("1 begincidchar <%04d> %d endcidchar" % c)) for c in ((2, 30), (3, 40))]
    yield "chain of UseCMap", composite(FOUR, show("000100020003"), cmaps=[first] + chain), row(1, 3, 4)
    yield "notdef range", composite(FOUR, show("000100050009"), cmaps=[
        cmap("1 begincidchar <0001> 10 endcidchar 1 beginnotdefrange <0000><0007> 20 endnotdefrange", spaces=two)]), row(1, 2, 0)
    yield "notdef char", composite(FOUR, show("000100050006"), cmaps=[
        cmap("1 begincidchar <0001> 10 endcidchar 1 beginnotdefchar <0005> 30 endnotdefchar", spaces=two)]), row(1, 3, 0)
    # 9.7.6.3: a code out of every range takes the bytes of the range that it matches the most, or of the shortest one
    spaces = "<00><7F> <8140><9FFC> <A04040><A0FEFE> <B040><B07E> <B08080><B0FEFE>"
    for name, codes in (("no byte matches", "FF"), ("1 of 2 bytes", "8120"), ("1 of 3 bytes", "A02041"), ("2 of 3 bytes", "A04120"),
                        ("the longest match", "B08041"), ("as long in two, the shortest", "B010")):
        yield "invalid code, " + name, composite(FOUR, show("41" + codes + "42"), cmaps=[
            cmap("2 begincidchar <41> 10 <42> 20 endcidchar", spaces=spaces)]), row(1, 0, 2)
    yield "Tw only for the byte 32 alone", composite(FOUR, "BT /F 50 Tf 100 Tw 0 100 Td <418020C1020320418020> Tj ET", cmaps=[
        cmap("4 begincidchar <41> 10 <8020> 20 <C10203> 30 <20> 40 endcidchar", spaces=mixed)]), paths(
        *(shape(g, x, 100, 0.05, 0.05) for g, x in ((1, 0), (2, 50), (3, 100), (4, 150), (1, 300), (2, 350))))


def random_cmaps(count):
    """Any codes, in any blocks and in a chain of CMaps, against the CIDs that they are"""
    cids = list(range(1, 41))
    font = cid_cff([box(400, 400, 600, 600)] + [box(0, 0, 100 + 20 * c, 900 - 20 * c) for c in cids], cids, [0] * 41)
    spaces = [("00", "7F"), ("8140", "9FFC"), ("A04040", "BFFEFE"), ("E0808080", "EFFFFFFF")]
    for seed in range(count):
        rng = random.Random(seed)

        def code():
            low, high = map(bytes.fromhex, rng.choice(spaces))
            return bytes(rng.randint(a, b) for a, b in zip(low, high)), high[-1]
        mapped, absent, levels = {}, {}, []
        for level in range(rng.randint(1, 3)):
            blocks, here = [], set()
            for _ in range(rng.randint(3, 8)):
                start, last = code()
                more = rng.choice([0, rng.randint(0, min(12, last - start[-1]))])
                codes = [start[:-1] + bytes([start[-1] + i]) for i in range(more + 1)]
                if here & set(codes):
                    continue
                here |= set(codes)
                cid = rng.randint(1, 40 - more)
                kind = rng.choice(["cid", "cid", "notdef"])
                for i, c in enumerate(codes):  # the codes of a notdef range all have the same CID
                    (mapped if kind == "cid" else absent)[c] = cid + (i if kind == "cid" else 0)
                blocks.append("1 begin%schar <%s> %d end%schar" % (kind, start.hex(), cid, kind) if not more else
                              "1 begin%srange <%s><%s> %d end%srange" % (kind, start.hex(), codes[-1].hex(), cid, kind))
            body = cmap("\n".join(blocks), spaces=" ".join("<%s><%s>" % s for s in spaces) if level == 0 else "")
            levels.append(("/UseCMap PREVIOUS" if level else "", body))
        text = [rng.choice(list(mapped) + list(absent)) if rng.random() < 0.85 and (mapped or absent) else code()[0] for _ in range(16)]
        want = [mapped.get(c, absent.get(c, 0)) for c in text]
        yield "%d" % seed, composite(font, "BT /F 24 Tf 5 100 Td <%s> Tj ET" % b"".join(text).hex(), cmaps=levels), composite(
            font, "BT /F 24 Tf 5 100 Td <%s> Tj ET" % "".join("%04X" % c for c in want)), 0


# --- Text state

def vertical():
    def case(name, ops, *glyphs, more="", **encoding):
        page = composite(FOUR, "BT /F 100 Tf %s ET" % ops, **(encoding or {"encoding": "/Identity-V"}), more="/DW 1000" + more)
        return name, page, paths(*(shape(*g) for g in glyphs))
    yield case("DW2 not given", "200 350 Td <000A0014> Tj", (1, 150, 262), (2, 150, 162))
    yield case("DW2", "200 350 Td <000A0014> Tj", (1, 150, 280), (2, 150, 230), more="/DW2[700 -500]")
    yield case("W2, list", "200 350 Td <000A0014001E> Tj", (1, 170, 290), (2, 190, 180), (3, 150, 122),
               more="/W2[10[-800 300 600 -700 0 0]20[-600 100 900]]")
    yield case("W2, range", "200 350 Td <000A0014001E> Tj", (1, 170, 290), (2, 170, 210), (3, 150, 102), more="/W2[10 20 -800 300 600]")
    yield case("half of W", "200 350 Td <000A0014> Tj", (1, 170, 262), (2, 150, 162), more="/W[10[600]]")
    yield case("Tc, Tz and TJ", "50 Tz -5 Tc 200 350 Td [<000A> 200 <0014>] TJ", (1, 175, 262, 0.05), (2, 175, 137, 0.05))
    yield case("first number of TJ", "200 350 Td [500 <000A> 200 <0014>] TJ [300] TJ <000A> Tj", (1, 150, 212), (2, 150, 92), (1, 150, -38))
    yield case("WMode of a CMap", "200 350 Td [500 <000A>] TJ", (1, 150, 212),
               cmaps=[cmap("1 begincidrange <0000><FFFF> 0 endcidrange", spaces="<0000><FFFF>", vertical=True)])


def widths_array(rng, values, size):
    """Any mix of the two forms of /W (size 1) or /W2 (size 3), with no CID twice"""
    out = []
    for cid, v in values.items():
        numbers = " ".join("%g" % n for n in v)
        out.append(rng.choice(["%d[%s]" % (cid, numbers), "%d %d %s" % (cid, cid + rng.randint(0, 9), numbers)]))
        if rng.random() < 0.3 and size == 3:
            out[-1] = "%d[%s %s]" % (cid, numbers, "-1 2 3")  # the next CID too, that has no glyph
    return "[%s]" % " ".join(out)


MARKS = {0: (0, 0, 200, 60), 10: (0, 0, 150, 150), 20: (0, 0, 60, 150), 30: (0, 0, 150, 90), 40: (30, 30, 130, 130)}


def moved(m, x, y):
    return np.array([[1, 0, 0], [0, 1, 0], [x, y, 1]]) @ m


def six(m):
    return " ".join("%.9f" % v for v in m[:, :2].ravel())


class TextModel:
    """The text state, and where each glyph goes by the formulas of 9.4.4 and 9.7.4.3"""

    def __init__(self, rng, upright):
        some = lambda make: {c: make() for c in CIDS if rng.random() < 0.6}
        n = rng.randint
        self.upright, self.size, self.state = upright, n(25, 50), {"Tc": 0, "Tw": 0, "Tz": 100, "Ts": 0, "TL": 0}
        self.wide, self.wide_all = some(lambda: [n(300, 1400)]), rng.choice([None, n(300, 1400)])
        self.tall = some(lambda: [-n(300, 1400), n(-200, 900), n(-200, 1100)])
        self.tall_all = rng.choice([None, (n(300, 1000), -n(300, 1400))])
        self.entries = "" if self.wide_all is None else "/DW %d" % self.wide_all
        self.entries += "/W" + widths_array(rng, self.wide, 1) if self.wide else ""
        self.entries += "/DW2[%d %d]" % self.tall_all if self.tall_all else ""
        self.entries += "/W2" + widths_array(rng, self.tall, 3) if self.tall else ""
        turn, grow = rng.choice([0, 0, rng.uniform(-0.3, 0.3)]), rng.choice([1, rng.uniform(0.7, 1.3)])
        self.line = self.here = np.array([[grow * math.cos(turn), math.sin(turn), 0], [-math.sin(turn), grow * math.cos(turn), 0],
                                          [60, 360 if upright else 300, 1]])

    def next_line(self, x, y):
        self.line = self.here = moved(self.line, x, y)

    def show(self, items):
        """items: (cid, whether it is the byte 32), or a number of TJ. Gives the matrix of each glyph"""
        across, out = self.state["Tz"] / 100, []
        for item in items:
            if isinstance(item, int):
                step = -item / 1000 * self.size
            else:
                cid, space = item
                w0 = self.wide[cid][0] if cid in self.wide else 1000 if self.wide_all is None else self.wide_all
                vy, w1 = self.tall_all or (880, -1000)
                w1, vx, vy = self.tall.get(cid, (w1, w0 / 2, vy))
                if not self.upright:
                    vx = vy = 0
                start = [-vx / 1000 * self.size * across, self.state["Ts"] - vy / 1000 * self.size, 1]
                out.append((cid, np.array([[self.size * across, 0, 0], [0, self.size, 0], start]) @ self.here))
                step = (w1 if self.upright else w0) / 1000 * self.size + self.state["Tc"] + (self.state["Tw"] if space else 0)
            self.here = moved(self.here, *((0, step) if self.upright else (step * across, 0)))
        return out


def random_text(count, upright):
    """Any widths, state and operators, against each glyph alone, placed with Tm. No glyph touches another, or its border
    would not be the same when they are painted one by one"""
    codes = {"20": (10, True), "41": (20, False), "8101": (30, False), "8020": (40, False), "8102": (0, False)}
    encoding = [cmap("4 begincidchar <20> 10 <41> 20 <8101> 30 <8020> 40 endcidchar", spaces="<00><7F> <8000><FFFF>", vertical=upright)]
    font = cid_cff([box(*m) for m in MARKS.values()], CIDS, [0] * 5)

    def place(cid, m):
        x0, y0, x1, y1 = (v / 1000 for v in MARKS[cid])
        corners = (np.array([[x0, y0, 1], [x0, y1, 1], [x1, y0, 1], [x1, y1, 1]]) @ m)[:, :2]
        return corners.min(0) - 1.5, corners.max(0) + 1.5
    for seed in range(count):
        rng = random.Random(seed)
        text = TextModel(rng, upright)
        ops, alone, places = ["/F %d Tf %s Tm" % (text.size, six(text.line))], [], []
        for _ in range(200):
            if len(alone) >= 16:
                break
            before, new, state = (text.here, text.line, dict(text.state)), [], text.state
            for name in rng.sample(sorted(state), rng.randint(0, 2)):
                state[name] = rng.randint(50, 150) if name == "Tz" else rng.randint(-10, 15)
                new.append("%d %s" % (state[name], name))
            items = [rng.choice(list(codes)) for _ in range(rng.randint(1, 4))]
            string, kind = "<%s>" % "".join(items), rng.choice(["Tj", "TJ", "TJ", "'", '"', "Td", "TD", "T*"])
            if kind == "TJ":
                items = [v for item in items for v in rng.choice([[item], [rng.randint(-600, 600), item], [item, rng.randint(-600, 600)]])]
                new.append("[%s] TJ" % " ".join("%d" % v if isinstance(v, int) else "<%s>" % v for v in items))
            elif kind in ("Td", "TD"):
                x, y = rng.randint(-90, 90), rng.randint(-90, 90)
                new.append("%d %d %s %s Tj" % (x, y, kind, string))
                state["TL"] = -y if kind == "TD" else state["TL"]
                text.next_line(x, y)
            else:
                if kind == '"':
                    state["Tw"], state["Tc"] = rng.randint(-10, 15), rng.randint(-10, 15)
                    new.append("%d %d" % (state["Tw"], state["Tc"]))
                if kind != "Tj":
                    text.next_line(0, -state["TL"])
                new.append("T* %s Tj" % string if kind == "T*" else string + " " + kind)
            glyphs = text.show([v if isinstance(v, int) else codes[v] for v in items])
            boxes = places + [place(*g) for g in glyphs]
            if any((p[0] < 0).any() or (p[1] > SIDE).any() or any((p[0] < q[1]).all() and (q[0] < p[1]).all() for q in boxes[:i])
                   for i, p in enumerate(boxes)):
                text.here, text.line, text.state = before
                continue
            places = boxes
            ops += new
            alone += ["%s Tm <%04X> Tj" % (six(m), cid) for cid, m in glyphs]
        yield "%d" % seed, composite(font, "BT %s ET" % " ".join(ops), cmaps=encoding, more=text.entries), composite(
            font, "BT /F 1 Tf %s ET" % " ".join(alone)), 2


LETTERS = cff({".notdef": EMPTY, "A": box(0, 0, 500, 500), "B": box(0, 0, 1000, 1000)})


def letters(ops, resources=""):
    return simple(LETTERS, "AB", ops, resources=resources)


def small(x, y, sx=0.1, sy=0.1):
    return rect(0, 0, 500, 500), (sx, 0, 0, sy, x, y)


def text_state():
    for name, ops, *want in (("Tz, Tc and Ts", "50 Tz 10 Tc 20 Ts 50 100 Td (AA) Tj", (50, 120, 0.05), (105, 120, 0.05)),
                             ("Tz and TJ", "50 Tz 50 100 Td [-1000 (A) 500 (A)] TJ", (100, 100, 0.05), (125, 100, 0.05)),
                             ("' and \"", "30 TL 50 200 Td (A) Tj (A) ' 0 10 (AA) \"", (50, 200), (50, 170), (50, 140), (160, 140)),
                             ("TD and T*", "50 200 Td 0 -40 TD (A) Tj T* (A) Tj", (50, 160), (50, 120)),
                             ("Tr 3", "3 Tr 50 100 Td (A) Tj 0 Tr (A) Tj", (150, 100))):
        yield name, letters("BT /F 100 Tf %s ET" % ops), paths(*(small(*w) for w in want))
    for mode, paint in ((0, "f"), (1, "S"), (2, "B"), (4, "f"), (5, "S"), (6, "B")):
        yield "Tr %d" % mode, letters("1 0 0 RG 6 w BT /F 100 Tf %d Tr 50 100 Td (AB) Tj ET" % mode), content(
            "1 0 0 RG 6 w 0 g 50 100 50 50 re %s 150 100 100 100 re %s" % (paint, paint))
    loop = cff({".notdef": EMPTY, "A": [100, 100, "rmoveto", *LOOP, "rrcurveto", "endchar"]})
    for mode, paint in ((1, "S"), (2, "B")):
        yield "Tr %d, a curve that ends where it starts" % mode, simple(loop, ops="1 0 0 RG 6 w BT /F 200 Tf %d Tr 50 100 Td (A) Tj ET" % mode), content(
            "1 0 0 RG 6 w 0 g %s %s" % (outline(70, 120, [v / 5 for v in LOOP]), paint)), 48  # its corner, with the lines of the path
    for mode, first in ((4, "0 g 50 100 50 50 re 150 100 100 100 re f "), (7, "")):
        yield "Tr %d clips" % mode, letters("0 g BT /F 100 Tf %d Tr 50 100 Td (AB) Tj ET 1 0 0 rg 0 0 400 130 re f" % mode), content(
            first + "1 0 0 rg 50 100 50 30 re 150 100 100 30 re f")
    # 9.3.6: if the glyphs have no outline, no clipping shall occur
    yield "Tr 7 without outlines", letters("BT /F 100 Tf 7 Tr 50 100 Td ( ) Tj ET 1 0 0 rg 0 0 400 130 re f"), content("1 0 0 rg 0 0 400 130 re f")
    yield "ActualText", letters("/Span <</ActualText(BBBB)>> BDC BT /F 100 Tf 50 100 Td (A) Tj ET EMC"), paths(small(50, 100))


def overlaps():
    """Glyphs that fall one over another, whichever way their contours turn: each one is painted, and none makes holes"""
    def turned(x0, y0, x1, y1, left):
        sides = [x1 - x0, "hlineto", y1 - y0, "vlineto", x0 - x1, "hlineto", y0 - y1, "vlineto"]
        if not left:
            sides = [y1 - y0, "vlineto", x1 - x0, "hlineto", y0 - y1, "vlineto", x0 - x1, "hlineto"]
        return [x0, y0, "rmoveto"] + sides
    big, tail, other = (0, 0, 900, 900), (900, 300, 1500, 600), (200, 0, 900, 900)
    ways = {True: "left", False: "right"}
    for a in ways:
        for b in ways:
            yield "%s, %s" % (ways[a], ways[b]), simple(cff({".notdef": EMPTY, "A": turned(*big, a) + EMPTY, "B": turned(*other, b) + EMPTY}), "AB",
                                                        "BT /F 100 Tf 50 100 Td [(A) 500 (B)] TJ ET"), paths(
                (rect(*big), (0.1, 0, 0, 0.1, 50, 100)), (rect(*other), (0.1, 0, 0, 0.1, 100, 100)))
        for b in ways:  # a glyph with two parts, and the second one falls over the next glyph
            font = cff({".notdef": EMPTY, "A": turned(*big, a) + turned(*tail, b) + EMPTY, "B": turned(*other, a) + EMPTY})
            want = paths((rect(*big) + " " + rect(*tail), (0.1, 0, 0, 0.1, 50, 100)), (rect(*other), (0.1, 0, 0, 0.1, 150, 100)))
            for way, ops in (("", "(AB) Tj"), (", two strings", "(A) Tj (B) Tj")):
                yield "%s and %s, %s%s" % (ways[a], ways[b], ways[a], way), simple(font, "AB", "BT /F 100 Tf 50 100 Td %s ET" % ops), want


def long_strings():
    for n in (4094, 4095, 4096, 9000, 32766):
        yield "%d bytes" % (n + 1), letters("BT /F 20 Tf %d 100 Td (%sB) Tj ET" % (100 - 20 * n, "A" * n)), paths(
            (rect(0, 0, 1000, 1000), (0.02, 0, 0, 0.02, 100, 100)), *(small(x, 100, 0.02, 0.02) for x in range(0, 100, 20)))
    for n in (2047, 2048, 4500):
        text = "000A" * n + "0014"
        yield "%d bytes in hexadecimal" % (2 * n + 2), composite(FOUR, "BT /F 100 Tf %d 100 Td <%s> Tj ET" % (50 - 100 * n, text)), paths(
            shape(1, -50, 100), shape(2, 50, 100))
        yield "%d bytes in an array" % (2 * n + 2), composite(FOUR, "BT /F 100 Tf %d 100 Td [<%s> -1000 <000A>] TJ ET" % (-50 - 100 * n, text)), paths(
            shape(2, -50, 100), shape(1, 150, 100))


def knockout():
    """/TK, that is true if it is not given. Then all the glyphs of a text object are one shape (9.3.8). If false, each one is painted over the others"""
    state, start = "/ExtGState<</G<</ca .5/CA .5%s>>>>", "/G gs 8 w BT /F 100 Tf 50 100 Td "
    one, each = ".5 g 50 100 150 100 re f", ".5 g 50 100 150 100 re f .25 g 100 100 50 100 re f"
    over = "[(B) 500 (B)] TJ ET"
    yield "true if it is not given", letters(start + over, state % ""), content(one)
    yield "true", letters(start + over, state % "/TK true"), content(one)
    yield "false", letters(start + over, state % "/TK false"), content(each)
    yield "false, stroked", letters(start + "1 Tr " + over, state % "/TK false"), content(
        "/G gs 8 w 50 100 100 100 re S 100 100 100 100 re S", state % "")
    yield "true, two strings", letters(start + "(B) Tj [500] TJ (B) Tj ET", state % ""), content(one)
    yield "false, two strings", letters(start + "(B) Tj [500] TJ (B) Tj ET", state % "/TK false"), content(each)
    yield "true, two text objects", letters(start + "(B) Tj ET BT /F 100 Tf 100 100 Td (B) Tj ET", state % ""), content(each)


def symbol():
    """The two standard fonts that have an encoding of their own (D.5 and D.6), without /Encoding and with their names"""
    for base, codes in (("Symbol", {"a": "alpha", "b": "beta", "D": "Delta", "W": "Omega", "\\345": "summation", "\\245": "infinity", '"': "universal"}),
                        ("ZapfDingbats", {"!": "a1", "l": "a71", "n": "a73", "H": "a35", "\\254": "a120"})):
        def page(encoding):
            pdf = Pdf()
            font = pdf.add("<</Type/Font/Subtype/Type1/BaseFont/%s%s>>" % (base, encoding))
            return pdf.page("BT /F 50 Tf 20 100 Td (%s) Tj ET" % "".join(codes), "/Font<</F %s>>" % font)
        differences = " ".join("%d/%s" % (int(c[1:], 8) if len(c) > 1 else ord(c), n) for c, n in codes.items())
        yield base, page(""), page("/Encoding<</Differences[%s]>>" % differences), 0


def type3():
    def page(procs, ops="BT /F 100 Tf 50 100 Td (AB) Tj ET", matrix=".001 0 0 .001 0 0", box="0 0 1000 1000", width=1000, own="", resources=""):
        pdf = Pdf()
        entries = " ".join("/%s %s" % (n, pdf.stream(p)) for n, p in zip("ab", procs))
        font = pdf.add("<</Type/Font/Subtype/Type3/FontMatrix[%s]/FontBBox[%s]/FirstChar 65/LastChar 66/Widths[%g %g]/CharProcs<<%s>>"
                       "/Encoding<</Differences[65/a/b]>>%s>>" % (matrix, box, width, width, entries, own))
        return pdf.page(ops, "/Font<</F %s>>%s" % (font, resources))
    square, usual, both = "0 0 500 500 re f", "BT /F 100 Tf 50 100 Td (AB) Tj ET", (small(50, 100), small(150, 100))
    state = "/ExtGState<</G<</ca .5>>>>"
    yield "d1 has the color of the text", page(["1000 0 0 0 1000 1000 d1 1 0 0 rg " + square] * 2, "0 0 1 rg " + usual), paths(*both, color="0 0 1 rg")
    yield "d0 may have its own", page(["1000 0 d0 1 0 0 rg " + square, "1000 0 d0 " + square], "0 0 1 rg " + usual), content(
        "1 0 0 rg 50 100 50 50 re f 0 0 1 rg 150 100 50 50 re f")
    yield "matrix", page(["1 0 d0 0 0 .5 .5 re f"] * 2, matrix="1 0 .2 1 0 0", box="0 0 1 1", width=1), paths(
        *((rect(0, 0, 0.5, 0.5), (100, 0, 20, 100, x, 100)) for x in (50, 150)))
    yield "resources of its own", page(["1000 0 d0 /G gs " + square] * 2, own="/Resources<<%s>>" % state), paths(*both, color=".5 g")
    yield "resources of the page", page(["1000 0 d0 /G gs " + square] * 2, resources=state), paths(*both, color=".5 g")
    yield "a curve that ends where it starts", page(["1000 0 d0 100 100 m 0 600 500 600 100 100 c f"] * 2), paths(
        *((outline(100, 100, LOOP), (0.1, 0, 0, 0.1, x, 100)) for x in (50, 150)))
    yield "Tr 1 does nothing", page(["1000 0 d0 " + square] * 2, "BT 1 Tr " + usual[3:]), paths(*both)
    yield "Tz, Tc, Ts and TJ", page(["1000 0 d0 " + square] * 2, "BT /F 100 Tf 50 Tz 10 Tc 20 Ts 50 100 Td [-1000 (A) 500 (B)] TJ ET"), paths(
        small(100, 120, 0.05), small(130, 120, 0.05))


# --- The same outlines, written in many ways

def random_outline(rng):
    """Contours, each with the step to its start and its segments. Many steps are level or upright: they have operators"""
    x = y = 0
    contours = []

    def step(at, zero=0.0):
        if rng.random() < zero:
            return 0
        away = rng.choice([rng.randint(20, 300), rng.randint(80, 1200) / 4])
        return -away if rng.random() < (0.9 if at > 500 else 0.1) else away
    for _ in range(rng.randint(1, 3)):
        move = (step(x, 0.2), step(y, 0.2))
        x, y = x + move[0], y + move[1]
        segments = []
        for _ in range(rng.randint(2, 7)):
            kind = rng.choice(["line", "line", "curve", "curve", "curve", "hflex", "hflex1", "flex1"])
            if kind == "line":
                new = [(0, step(y)) if rng.random() < 0.3 else (step(x), step(y, 0.4))]
            elif kind == "curve":
                a, b, c = (step(x, 0.4), step(y, 0.4)), (step(x), step(y)), (step(x, 0.4), step(y, 0.4))
                new = [a + b + c]
            else:
                a, b, c, d, e, f = [rng.randint(20, 90) for _ in range(6)]
                up, side = rng.randint(40, 120), rng.choice([-1, 1])
                if kind == "hflex":
                    new = [(a, 0, b, up, c, 0), (d, 0, e, -up, f, 0)]
                elif kind == "hflex1":
                    new = [(a, 10, b, up, c, 0), (d, 0, e, 15 - up, f, -25)]
                else:
                    new = [(a, 10, b, up, c, 5), (d, -5, e, 15 - up, f, -25)]
                new = [tuple(v * side for v in s) for s in new]
                if kind == "flex1" and rng.random() < 0.5:
                    new = [tuple(s[i ^ 1] for i in range(6)) for s in new]
            segments += new
            x, y = x + sum(sum(s[::2]) for s in new), y + sum(sum(s[1::2]) for s in new)
        contours.append((move, segments))
    return contours


def absolute(contours):
    """The points of each contour"""
    x = y = 0
    for (dx, dy), segments in contours:
        steps = [(dx, dy)] + [s[i:i + 2] for s in segments for i in range(0, len(s), 2)]
        points = np.cumsum([(x, y)] + steps, 0)[1:].tolist()
        x, y = points[-1]
        yield points


def plain2(contours):
    """Each step with the general operator"""
    out = []
    for move, segments in contours:
        out += [*move, "rmoveto"]
        for s in segments:
            out += [*s, "rlineto" if len(s) == 2 else "rrcurveto"]
    return out + ["endchar"]


def alternating(segments, upright):
    """The operands of hlineto and hvcurveto (or vlineto and vhcurveto) for as many segments as they can take"""
    out = []
    for s in segments:
        along, across = (1, 0) if upright else (0, 1)
        if s[across]:
            break
        if len(s) == 2:
            out.append([s[along]])
        else:  # it ends across, and only the last one may end otherwise
            out.append([s[along], s[2], s[3], s[4 + across], s[4 + along]])
            if s[4 + along]:
                break
        upright = not upright
    return out


def ways(rng, segments):
    """What can draw the first of the segments and maybe some of those that follow: (operator, operands, how many)"""
    count = 0
    while count < len(segments) and len(segments[count]) == len(segments[0]):
        count += 1
    line, more, flat = len(segments[0]) == 2, segments[count:count + 1], lambda part: [v for s in part for v in s]
    some = rng.randint(1, min(count, 8 if line else 4))
    yield "rlineto" if line else "rrcurveto", flat(segments[:some]), some
    if more and count <= (8 if line else 4):
        yield "rlinecurve" if line else "rcurveline", flat(segments[:count] + more), count + 1
    for upright in (False, True):
        run = alternating(segments[:count], upright)[:8 if line else 5]
        if run:
            run = run[:rng.randint(1, len(run))]
            operands = flat(run) if line else flat(r[:4] for r in run) + ([run[-1][4]] if run[-1][4] or rng.random() < 0.1 else [])
            yield {(0, 1): "hlineto", (1, 1): "vlineto", (0, 0): "hvcurveto", (1, 0): "vhcurveto"}[upright, line], operands, len(run)
    if line:
        return
    for name, along, other in (("hhcurveto", 0, 1), ("vvcurveto", 1, 0)):
        operands = [segments[0][other]] if segments[0][other] else []
        for i, s in enumerate(segments[:rng.randint(1, min(count, 5))]):
            if s[4 + other] or (i and s[other]):
                break
            operands += [s[along], s[2], s[3], s[4 + along]]
        if len(operands) >= 4:
            yield name, operands, len(operands) // 4
    if count < 2:
        return
    a, b = segments[:2]
    x, y = [sum((a + b)[i:10:2]) for i in (0, 1)]
    if not a[1] and not a[5] and not b[1] and not b[5] and a[3] == -b[3]:
        yield "hflex", [a[0], a[2], a[3], a[4], b[0], b[2], b[4]], 2
    if not a[5] and not b[1] and y + b[5] == 0:
        yield "hflex1", [*a[:5], b[0], *b[2:5]], 2
    if (abs(x) > abs(y) and y + b[5] == 0) or (abs(x) <= abs(y) and x + b[4] == 0):
        yield "flex1", [*a, *b[:4], b[4] if abs(x) > abs(y) else b[5]], 2
    if (abs(x) > abs(y) and abs(a[1] + a[3] + a[5]) >= 40) or (abs(x) <= abs(y) and abs(a[0] + a[2] + a[4]) >= 40):
        yield "flex", [*a, *b, rng.randint(0, 50)], 2  # deep enough not to be a line at this size


def number2(rng, v, deep=2):
    """A number in any of its forms, or operations that give it"""
    whole = v == int(v)
    if not deep or rng.random() < 0.6:
        forms = [fixed(v)]
        if whole:
            forms += [int16(int(v))] + ([short_number(int(v))] * 3 if abs(v) <= 1131 else [])
        return [rng.choice(forms)]
    other, few, place = rng.randint(-500, 500), rng.randint(2, 9), short_number(rng.randint(0, 31))
    options = [
        [v - other, other, "add"], [v + other, other, "sub"], [v * few, few, "div"], [v / 2, 2, "mul"], [-v, "neg"], [v / 2, "dup", "add"],
        [v, other, "drop"], [other, v, "exch", "drop"], [v, place, "put", place, "get"], [v, "random", "drop"],
        [v, other, few, few + rng.randint(0, 3), "ifelse"], [other, v, few, few - 1, "ifelse"],
        [v, other, 1, "index", "exch", "drop", "add", 2, "div"]]
    options += [[-v, "abs"]] if v >= 0 else []
    options += [[v * v, "sqrt"]] if whole and 0 <= v <= 180 else []
    count = rng.randint(2, 5)  # roll takes the number to the bottom of some others, that are dropped
    at, stack = rng.randrange(count), [rng.randint(-99, 99) for _ in range(count)]
    stack[at] = v
    options.append(stack + [count, -at + count * rng.randint(-1, 1), "roll"] + ["drop"] * (count - 1))
    chosen = rng.choice([o for o in options if all(isinstance(t, (str, bytes)) or abs(t) < 32000 for t in o)])
    return [t for item in chosen for t in ([item] if isinstance(item, (str, bytes)) else number2(rng, item, deep - 1))]


def random_type2(rng, contours):
    """The outline of plain2(), in a list of pieces that may go in different subroutines"""
    level, upright = rng.randint(0, 4), rng.randint(0, 9)
    stems = level + upright
    out, extra = [], rng.choice([[], [rng.randint(0, 1000)]])  # the width goes before the operands of the first operator

    def add(operands, *operator):
        nonlocal extra
        out.extend(t for v in extra + operands for t in number2(rng, v, 2 if len(operands) < 20 else 1))
        extra = []
        out.extend(operator)

    def mask():
        name = rng.choice(["hintmask", "hintmask", "cntrmask"])
        return bytes([19 if name == "hintmask" else 20]) + bytes(rng.randrange(256) for _ in range((stems + 7) // 8))
    masked = stems and rng.random() < 0.7
    if level:
        add([rng.randint(1, 50) for _ in range(2 * level)], "hstemhm" if masked else "hstem")
    if upright:
        add([rng.randint(1, 50) for _ in range(2 * upright)], *([mask()] if masked and rng.random() < 0.5 else ["vstemhm" if masked else "vstem"]))
    for (x, y), segments in contours:
        if masked and rng.random() < 0.3 and not extra:
            out.append(mask())
        choice = [([x, y], "rmoveto")] + ([([x], "hmoveto")] if not y else []) + ([([y], "vmoveto")] if not x else [])
        add(*rng.choice(choice))
        while segments:
            if masked and rng.random() < 0.15:
                out.append(mask())
            operator, operands, count = rng.choice(list(ways(rng, segments)))
            add(operands, operator)
            segments = segments[count:]
    return out + ["endchar"]


class Subroutines:
    """Takes pieces of the programs out to subroutines, some within others, up to a number of levels"""

    def __init__(self, rng, programs, kinds, most_levels):
        self.rng, self.programs, self.kinds, self.most_levels, self.bodies = rng, programs, kinds, most_levels, []
        for _ in range(rng.randint(0, 25)):
            self.take_out(rng.choice(programs + [body for _, body in self.bodies]))

    def take_out(self, body):
        first = self.rng.randrange(len(body))
        last = min(len(body), first + self.rng.choice([1, 3, 10, 40, 1000]))
        piece = body[first:last]
        self.bodies.append((self.rng.choice(self.kinds), piece + ([] if piece[-1] == "endchar" else ["return"])))
        body[first:last] = [("call", len(self.bodies) - 1)]
        if max(map(self.levels, self.programs)) > self.most_levels:
            body[first:first + 1] = piece
            self.bodies.pop()

    def levels(self, body):
        return max([1 + self.levels(self.bodies[t[1]][1]) for t in body if isinstance(t, tuple)] or [0])

    def finish(self, call, sizes):
        """The programs with their calls, and the subroutines of each kind, in any order among others that nobody calls"""
        places, lists = {}, {k: [["return"]] * max(sizes[k], len(self.bodies)) for k in self.kinds}
        for i, (kind, _) in enumerate(self.bodies):
            free = [n for n in (self.rng.randrange(len(lists[kind])) for _ in range(200)) if (kind, n) not in places.values()]
            places[i] = kind, free[0]

        def resolve(body):
            return [t for item in body for t in (call(*places[item[1]], len(lists[places[item[1]][0]])) if isinstance(item, tuple) else [item])]
        for i, (_, body) in enumerate(self.bodies):
            lists[places[i][0]][places[i][1]] = resolve(body)
        return [resolve(p) for p in self.programs], lists


def four_glyphs(seed):
    """Each within its quarter of the page: what happens when they overlap has its own checks"""
    rng, outlines = random.Random(seed), []
    while len(outlines) < 4:
        new = random_outline(rng)
        points = [p for path in absolute(new) for p in path]
        if min(map(min, points)) > -350 and max(map(max, points)) < 1350:
            outlines.append(new)
    return rng, outlines


FOUR_NAMES = ["own1", "own2", "own3", "own4"]
FOUR_OPS = "BT /F 110 Tf 45 245 Td (A) Tj 200 0 Td (B) Tj -200 -200 Td (C) Tj 200 0 Td (D) Tj ET"


def reference(outlines):
    return simple(cff({".notdef": EMPTY, **dict(zip(FOUR_NAMES, map(plain2, outlines)))}), FOUR_NAMES, FOUR_OPS)


def equal_type2(count):
    """Any operators, forms of the numbers, hints and subroutines, against rlineto and rrcurveto: not one byte may change"""
    for seed in range(count):
        rng, outlines = four_glyphs(seed)
        split = Subroutines(rng, [random_type2(rng, o) for o in outlines], ["callsubr", "callgsubr"], 10)
        sizes = {k: rng.choice([1, 107, 300, 1239, 1240] + ([33900] if seed % 20 == 0 else [])) for k in split.kinds}

        def call(kind, n, size):
            """The number may be a result, but without put: the call may be between the put and the get of another number"""
            part = rng.choice([0, rng.randint(1, 900)]) if size < 33900 else 0
            number = [n - type2_bias(size) - part] + ([part, "add"] if part else [])
            return [t for v in number for t in ([v] if isinstance(v, str) else number2(rng, v, 0))] + [kind]
        programs, lists = split.finish(call, sizes)
        font = {".notdef": EMPTY, **dict(zip(FOUR_NAMES, programs))}
        yield "%d" % seed, simple(cff(font, lists["callsubr"], lists["callgsubr"], charset=rng.randrange(3)), FOUR_NAMES, FOUR_OPS), reference(outlines), 0


def paths_type2(count):
    """The reference of the others, against the outlines as paths"""
    for seed in range(count):
        _, outlines = four_glyphs(seed)
        shapes = []
        for i, contours in enumerate(outlines):
            path = " ".join(outline(*points[0], *segments) for points, (_, segments) in zip(absolute(contours), contours))
            shapes.append((path, (0.11, 0, 0, 0.11, 45 + 200 * (i % 2), 245 - 200 * (i // 2))))
        yield "%d" % seed, reference(outlines), paths(*shapes)


def number1(rng, v):
    if v != int(v) or rng.random() < 0.2:
        by = rng.choice([4, 8, 100])
        return [int32(int(v * by)), by, "div"]
    return [rng.choice([int(v), int(v), int32(int(v))])]


def random_type1(rng, contours):
    bearing = (rng.randint(-50, 50), rng.choice([0, rng.randint(-50, 50)]))
    hint = [1, 20, "hstem", 10, 20, "vstem"]
    out = [*bearing, 1000, 0, "sbw"] if bearing[1] else [bearing[0], 1000, "hsbw"]
    x, y = bearing

    def add(operands, operator):
        out.extend(t for v in operands for t in number1(rng, v))
        out.append(operator)
    for i, (move, segments) in enumerate(contours):
        dx, dy = (move[0] - x, move[1] - y) if not i else move
        add(*rng.choice([([dx, dy], "rmoveto")] + ([([dx], "hmoveto")] if not dy else []) + ([([dy], "vmoveto")] if not dx else [])))
        x, y = x + dx, y + dy
        while segments:
            s, count = segments[0], 1
            if rng.random() < 0.15:
                out.extend(rng.choice([hint, ["dotsection"], [4, 1, 3, "callothersubr", "pop", "callsubr"]]))
            options = [(s, "rlineto" if len(s) == 2 else "rrcurveto")]
            if len(s) == 2:
                options += ([([s[0]], "hlineto")] if not s[1] else []) + ([([s[1]], "vlineto")] if not s[0] else [])
            else:
                options += [([s[0], s[2], s[3], s[5]], "hvcurveto")] if not s[1] and not s[4] else []
                options += [([s[1], s[2], s[3], s[4]], "vhcurveto")] if not s[0] and not s[5] else []
            both = [v for t in segments[:2] for v in t]
            if len(s) == 6 and len(both) == 12 and not sum(both[1::2]) and not s[5] and abs(s[1] + s[3]) >= 40 and rng.random() < 0.7:
                count = 2  # flex, with its point of reference where the curves meet, at the level of the ends
                out.extend([1, "callsubr"])
                for step in ((s[0] + s[2] + s[4], 0), (-s[2] - s[4], s[1]), s[2:4], s[4:], both[6:8], both[8:10], both[10:]):
                    add(step, "rmoveto")
                    out.extend([2, "callsubr"])
                add([50, x + sum(both[::2]), y, 0], "callsubr")
            else:
                add(*rng.choice(options))
            for t in segments[:count]:
                x, y = x + sum(t[::2]), y + sum(t[1::2])
            segments = segments[count:]
        out.append("closepath")
    return out + ["endchar"]


def equal_type1(count):
    """The same outlines in Type 1, in any way, against the CFF of rlineto and rrcurveto"""
    for seed in range(count):
        rng, outlines = four_glyphs(seed)
        split = Subroutines(rng, [random_type1(rng, o) for o in outlines], ["callsubr"], 9)  # one more level for those of flex
        fixed_ones = FLEX_SUBRS + [[1, 20, "hstem", "return"]]
        programs, lists = split.finish(lambda kind, n, size: [n + len(fixed_ones), kind], {"callsubr": rng.choice([1, 50, 2000])})
        font = {".notdef": [0, 0, "hsbw", "endchar"], **dict(zip(FOUR_NAMES, programs))}
        program = type1(font, fixed_ones + lists["callsubr"], len_iv=rng.choice([-1, 0, 4, 4, 7]), hexadecimal=rng.random() < 0.3)
        yield "%d" % seed, simple(program, FOUR_NAMES, FOUR_OPS), reference(outlines), 0


FAMILIES = {
    "Type 2: arithmetic": type2_arithmetic, "Type 2: flex": type2_flex, "Type 2: hints and widths": type2_hints,
    "Type 2: subroutines": type2_subroutines, "Type 2: curves and lines": type2_curves, "Type 2: seac": type2_seac,
    "CFF: names, codes, matrix": cff_tables, "Type 1: charstrings": type1_programs, "Type 1: files": type1_files,
    "Type 1: multiple master": multiple_master, "CID fonts": cid_fonts, "CMaps": cmaps, "vertical writing": vertical,
    "text state": text_state, "glyphs that overlap": overlaps,
    "long strings": long_strings, "text knockout": knockout, "Symbol and ZapfDingbats": symbol, "Type 3": type3}
RANDOM_FAMILIES = {
    "random outlines as paths": paths_type2, "random Type 2, all equal": equal_type2, "random Type 1, all equal": equal_type1,
    "random CMaps": random_cmaps, "random horizontal text": lambda n: random_text(n, False), "random vertical text": lambda n: random_text(n, True)}


def main():
    cli, pages = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 80
    checks = failed = pending = 0
    with tempfile.TemporaryDirectory() as tmp:
        name, base = os.path.join(tmp, "a.pdf"), os.path.join(tmp, "a")

        def draw(pdf):
            with open(name, "wb") as f:
                f.write(pdf)
            if os.path.exists(base + "_p1.ppm"):
                os.remove(base + "_p1.ppm")
            try:
                subprocess.run([cli, name, str(SIDE), base, "1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=30,
                               env=dict(os.environ, PGB_THREADS="1"))
                with open(base + "_p1.ppm", "rb") as f:
                    return np.frombuffer(f.read()[-SIDE * SIDE * 3:], np.uint8).reshape(SIDE, SIDE, 3).astype(int)
            except (OSError, ValueError, subprocess.SubprocessError):
                return None

        def wrong(pdf, right, most=MOST):
            """What is wrong with the page, if anything"""
            got, want = draw(pdf), draw(right)
            if got is None or want is None:
                return "not drawn"
            if (want.min(2) < 140).sum() < 20:
                return "nothing to compare with"
            off = np.abs(got - want).max(2)
            return "off by %d, %d pixels" % (off.max(), (off > most).sum()) if off.max() > most else ""

        for family, cases in [(k, f()) for k, f in FAMILIES.items()] + [(k, f(pages)) for k, f in RANDOM_FAMILIES.items()]:
            count, bad, known = 0, [], 0
            for case, *pair in cases:
                count += 1
                why = wrong(*pair)
                if (family, case) in PENDING:
                    print("pending: %s, %s: %s" % (family, case, why or "right now, take it off the list"))
                    known += 1
                elif why:
                    bad.append("%s (%s)" % (case, why))
            said = ", %d failed: %s" % (len(bad), "; ".join(bad[:5] + ["..."] * (len(bad) > 5))) if bad else ""
            print("%-26s %3d checks%s" % (family, count, said), flush=True)
            checks += count - known
            failed += len(bad)
            pending += known
    print("%d font checks, %d failed, %d pending" % (checks, failed, pending))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
