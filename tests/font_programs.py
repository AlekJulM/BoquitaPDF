"""Writers of small font programs, for the checks in fonts.py: CFF with names, CID-keyed CFF and Type 1.
From Adobe Technical Notes 5176 (CFF) and 5177 (Type 2 charstrings) and the Adobe Type 1 Font Format.
A charstring is given as a list: numbers, operators by name, and bytes that go as they are."""
import struct

STANDARD_SIDS = {  # the standard strings that are needed, 5176 Appendix A; any other name goes in the String INDEX
    ".notdef": 0, "space": 1, "exclam": 2, "comma": 13, "A": 34, "B": 35, "grave": 124, "exclamsmall": 229, "dollaroldstyle": 231}
FIRST_OWN_SID = 391

SHARED_OPERATORS = {
    "hstem": 1, "vstem": 3, "vmoveto": 4, "rlineto": 5, "hlineto": 6, "vlineto": 7, "rrcurveto": 8, "callsubr": 10, "return": 11,
    "endchar": 14, "rmoveto": 21, "hmoveto": 22, "vhcurveto": 30, "hvcurveto": 31}
TYPE2_OPERATORS = dict(SHARED_OPERATORS, **{
    "hstemhm": 18, "hintmask": 19, "cntrmask": 20, "vstemhm": 23, "rcurveline": 24, "rlinecurve": 25, "vvcurveto": 26,
    "hhcurveto": 27, "callgsubr": 29})
TYPE2_ESCAPED = {
    "and": 3, "or": 4, "not": 5, "abs": 9, "add": 10, "sub": 11, "div": 12, "neg": 14, "eq": 15, "drop": 18, "put": 20, "get": 21,
    "ifelse": 22, "random": 23, "mul": 24, "sqrt": 26, "dup": 27, "exch": 28, "index": 29, "roll": 30, "hflex": 34, "flex": 35,
    "hflex1": 36, "flex1": 37}
TYPE1_OPERATORS = dict(SHARED_OPERATORS, closepath=9, hsbw=13)
TYPE1_ESCAPED = {
    "dotsection": 0, "vstem3": 1, "hstem3": 2, "seac": 6, "sbw": 7, "div": 12, "callothersubr": 16, "pop": 17, "setcurrentpoint": 33}


# --- Charstrings

def short_number(v):
    """An integer from -1131 to 1131, in one byte or two: the same in Type 1, in Type 2 and in the dictionaries of CFF"""
    if -107 <= v <= 107:
        return bytes([v + 139])
    high, low = divmod(abs(v) - 108, 256)
    return bytes([(247 if v > 0 else 251) + high, low])


def int16(v):
    return b"\x1c" + struct.pack(">h", v)


def fixed(v):
    """16.16, only for Type 2"""
    return b"\xff" + struct.pack(">i", round(v * 65536))


def int32(v):
    """Only for Type 1"""
    return b"\xff" + struct.pack(">i", v)


def type2_number(v):
    if v != int(v):
        return fixed(v)
    return short_number(int(v)) if abs(v) <= 1131 else int16(int(v))


def type1_number(v):
    return short_number(v) if abs(v) <= 1131 else int32(v)


def assemble(program, number, operators, escaped):
    out = []
    for item in program:
        if isinstance(item, bytes):
            out.append(item)
        elif not isinstance(item, str):
            out.append(number(item))
        else:
            out.append(bytes([operators[item]] if item in operators else [12, escaped[item]]))
    return b"".join(out)


def type2(program):
    return assemble(program, type2_number, TYPE2_OPERATORS, TYPE2_ESCAPED)


def type2_bias(count):
    """What is taken from the number of a subroutine before calling it"""
    return 107 if count < 1240 else 1131 if count < 33900 else 32768


# --- CFF

def index(items, offset_size=4):
    if not items:
        return b"\0\0"
    offsets = [1]
    for item in items:
        offsets.append(offsets[-1] + len(item))
    return struct.pack(">HB", len(items), offset_size) + b"".join(o.to_bytes(offset_size, "big") for o in offsets) + b"".join(items)


def dict_int(v):
    """Always five bytes, so that an offset does not change the size of its dictionary"""
    return b"\x1d" + struct.pack(">i", v)


def dict_real(v):
    nibbles = ["0123456789.".find(c) if c != "-" else 14 for c in ("%.9f" % v).rstrip("0")] + [15]
    nibbles += [15] * (len(nibbles) % 2)
    return b"\x1e" + bytes(a * 16 + b for a, b in zip(nibbles[::2], nibbles[1::2]))


CHARSET, ENCODING, CHARSTRINGS, PRIVATE, SUBRS, DEFAULT_WIDTH, NOMINAL_WIDTH = 15, 16, 17, 18, 19, 20, 21
FONT_MATRIX, ROS, CID_COUNT, FD_ARRAY, FD_SELECT = (12, 7), (12, 30), (12, 34), (12, 36), (12, 37)


def entry(operator, *operands):
    return b"".join(operands) + (bytes(operator) if isinstance(operator, tuple) else bytes([operator]))


def matrix_entry(matrix):
    return entry(FONT_MATRIX, *map(dict_real, matrix)) if matrix else b""


def private(subrs=(), default_width=0, nominal_width=0):
    """The Private DICT, and the subroutines that go after it"""
    out = entry(DEFAULT_WIDTH, dict_int(default_width)) + entry(NOMINAL_WIDTH, dict_int(nominal_width))
    if not subrs:
        return out, b""
    return out + entry(SUBRS, dict_int(len(out) + 6)), index([type2(s) for s in subrs])


def runs(values):
    """[first, how many more] for each run of consecutive numbers"""
    out = []
    for v in values:
        if out and v == sum(out[-1]) + 1:
            out[-1][1] += 1
        else:
            out.append([v, 0])
    return out


def charset_table(sids, form=0):
    if form == 0:
        return b"\0" + b"".join(struct.pack(">H", s) for s in sids)
    return bytes([form]) + b"".join(struct.pack(">HB" if form == 1 else ">HH", *r) for r in runs(sids))


def encoding_table(codes, form=0, supplement=()):
    """The codes of the glyphs 1, 2...; the supplement has pairs (code, name)"""
    body = bytes([len(codes)]) + bytes(codes) if form == 0 else bytes([len(runs(codes))]) + b"".join(bytes(r) for r in runs(codes))
    if supplement:
        body += bytes([len(supplement)]) + b"".join(struct.pack(">BH", code, STANDARD_SIDS[name]) for code, name in supplement)
    return bytes([form | (128 if supplement else 0)]) + body


def place(build, tables):
    """The tables one after another, after a header that has their offsets"""
    offsets, at = [], len(build([0] * len(tables)))
    for t in tables:
        offsets.append(at)
        at += len(t)
    return build(offsets) + b"".join(tables)


def cff(glyphs, subrs=(), gsubrs=(), matrix=None, charset=0, encoding=None, offset_size=4, **widths):
    """glyphs: {name: program}, .notdef first. charset: the form of the table, or "ISOAdobe", "Expert" or "ExpertSubset" to
    use one that is predefined, and then the names are not written. encoding: a table, or 0 or 1 for one that is predefined"""
    own = [n for n in glyphs if n not in STANDARD_SIDS]
    sids = [STANDARD_SIDS[n] if n in STANDARD_SIDS else FIRST_OWN_SID + own.index(n) for n in glyphs]
    predefined = {"ISOAdobe": 0, "Expert": 1, "ExpertSubset": 2}.get(charset)
    values, local = private(subrs, **widths)
    tables = [index([type2(p) for p in glyphs.values()], offset_size), values, local,
              b"" if predefined is not None else charset_table(sids[1:], charset), encoding if isinstance(encoding, bytes) else b""]

    def build(at):
        top = matrix_entry(matrix) + entry(CHARSTRINGS, dict_int(at[0])) + entry(PRIVATE, dict_int(len(values)), dict_int(at[1]))
        top += entry(CHARSET, dict_int(at[3] if predefined is None else predefined))
        if encoding is not None:
            top += entry(ENCODING, dict_int(at[4] if isinstance(encoding, bytes) else encoding))
        return b"\1\0\4\4" + index([b"T"]) + index([top]) + index([n.encode() for n in own]) + index([type2(s) for s in gsubrs])

    return place(build, tables)


def cid_cff(programs, cids, select, fonts=({},), matrix=None, gsubrs=(), select_form=3):
    """programs: .notdef first. cids: those of the other glyphs, or 0, 1 or 2 to name a predefined charset. select: the font
    dictionary of each glyph. fonts: for each one, its matrix and what private() takes"""
    if select_form == 0:
        chosen = b"\0" + bytes(select)
    else:
        first = [i for i, f in enumerate(select) if i == 0 or select[i - 1] != f]
        chosen = struct.pack(">BH", 3, len(first)) + b"".join(struct.pack(">HB", i, select[i]) for i in first)
        chosen += struct.pack(">H", len(select))
    privates = [private(**{k: v for k, v in f.items() if k != "matrix"}) for f in fonts]
    tables = [b"" if isinstance(cids, int) else charset_table(cids), index([type2(p) for p in programs]), chosen]
    tables += [part for p in privates for part in p]

    def build(at):
        top = entry(ROS, dict_int(FIRST_OWN_SID), dict_int(FIRST_OWN_SID + 1), dict_int(0)) + matrix_entry(matrix)
        top += entry(CID_COUNT, dict_int(65535)) + entry(CHARSET, dict_int(cids if isinstance(cids, int) else at[0]))
        top += entry(CHARSTRINGS, dict_int(at[1])) + entry(FD_SELECT, dict_int(at[2]))
        array = index([matrix_entry(f.get("matrix")) + entry(PRIVATE, dict_int(len(p[0])), dict_int(at[3 + 2 * i]))
                       for i, (f, p) in enumerate(zip(fonts, privates))])
        rest = index([b"Adobe", b"Identity"]) + index([type2(s) for s in gsubrs])
        head = b"\1\0\4\4" + index([b"T"])
        size = len(head) + len(index([top + entry(FD_ARRAY, dict_int(0))])) + len(rest)
        return head + index([top + entry(FD_ARRAY, dict_int(size))]) + rest + array

    return place(build, tables)


# --- Type 1

FLEX_SUBRS = [[3, 0, "callothersubr", "pop", "pop", "setcurrentpoint", "return"], [0, 1, "callothersubr", "return"],
              [0, 2, "callothersubr", "return"], ["return"]]  # the first four of every font, chapter 8

TYPE1_CLEAR = """%%!PS-AdobeFont-1.0: T 001
11 dict begin
/FontInfo 1 dict dup begin end readonly def
/FontName /T def
/PaintType 0 def
/FontType 1 def
/FontMatrix [%s] readonly def
/Encoding %s
/FontBBox {-2000 -2000 3000 3000} readonly def
%scurrentdict end
currentfile eexec
"""
TYPE1_PRIVATE = b"""dup /Private 8 dict dup begin
/RD {string currentfile exch readstring pop} executeonly def
/ND {def} def /NP {put} def
/BlueValues [] def
"""
TYPE1_END = b"""end
end
readonly put
noaccess put
dup/FontName get exch definefont pop
mark currentfile closefile
"""


def encrypt(data, key):
    out = bytearray()
    for byte in data:
        out.append(byte ^ key >> 8)
        key = ((out[-1] + key) * 52845 + 22719) & 0xFFFF
    return bytes(out)


def type1(glyphs, subrs=FLEX_SUBRS, matrix="0.001 0 0 0.001 0 0", len_iv=4, encoding="StandardEncoding def", hexadecimal=False, more=""):
    """glyphs: {name: program}. more: what is added to the part that is not encrypted"""
    def charstring(program):
        data = assemble(program, type1_number, TYPE1_OPERATORS, TYPE1_ESCAPED)
        data = data if len_iv < 0 else encrypt(bytes(len_iv) + data, 4330)
        return b"%d RD " % len(data) + data

    hidden = TYPE1_PRIVATE + (b"/lenIV %d def\n" % len_iv if len_iv != 4 else b"") + b"/Subrs %d array\n" % len(subrs)
    hidden += b"".join(b"dup %d " % i + charstring(s) + b" NP\n" for i, s in enumerate(subrs))
    hidden += b"ND\n2 index /CharStrings %d dict dup begin\n" % len(glyphs)
    hidden += b"".join(b"/" + n.encode() + b" " + charstring(p) + b" ND\n" for n, p in glyphs.items()) + TYPE1_END
    hidden = encrypt(b"\1\2\3\4" + hidden, 55665)
    clear = (TYPE1_CLEAR % (matrix, encoding, more)).encode()
    return clear + (hidden.hex().encode() if hexadecimal else hidden) + b"\n" + (b"0" * 64 + b"\n") * 8 + b"cleartomark\n"
