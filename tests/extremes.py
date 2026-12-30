#!/usr/bin/env python3
"""Numbers that no double holds, or that are almost nothing, in every operator and in the objects of a page. What follows them has
to be drawn all the same.

    python3 tests/extremes.py EXE
"""
import glob, os, re, subprocess, sys, tempfile

EXE = os.path.abspath(sys.argv[1])
SQUARE = b' 0 g 20 20 40 40 re f '
RES = (b'/Font<</F 9 0 R>>/ExtGState<</G<</LW 1e400/ca 1e400/CA -1e400/ML 1e999/FL 1e400/SMask/None>>>>'
       b'/Shading<</S 5 0 R/T 6 0 R/M 8 0 R/H<</ShadingType 1/ColorSpace/DeviceRGB/Matrix[200 0 0 10 0 0]/Function 15 0 R>>>>'
       b'/Pattern<</P 7 0 R>>/XObject<</X 10 0 R/Y 11 0 R>>/ColorSpace<</C[/Separation/x/DeviceRGB 14 0 R]>>')
stream = lambda data, entries=b'': b'<<%s/Length %d>>\nstream\n%s\nendstream' % (entries, len(data), data)
FORM = b'/Type/XObject/Subtype/Form/BBox[-1e400 -1e400 1e400 1e400]'
COMMON = {
    1: b'<</Type/Catalog/Pages 2 0 R>>', 2: b'<</Type/Pages/Kids[3 0 R]/Count 1>>',
    5: b'<</ShadingType 2/ColorSpace/DeviceRGB/Coords[0 0 1e400 1e400]/Domain[0 1e400]/Function<</FunctionType 2/Domain[0 1e999]'
       b'/N 1e400/C0[0 0 1e400]/C1[-1e400 1 0]>>/Extend[true true]>>',
    6: b'<</ShadingType 3/ColorSpace/DeviceRGB/Coords[0 0 1e400 100 100 1e400]/Function<</FunctionType 2/Domain[0 1]/N 1/C0[0 0 1]'
       b'/C1[1 1 0]>>/Extend[true true]>>',
    7: stream(b'0 0 5 5 re f', b'/PatternType 1/PaintType 1/TilingType 1/BBox[0 0 10 10]/XStep 1e400/YStep 1e-400'
              b'/Matrix[1 0 0 1 1e400 0]/Resources<<>>'),
    8: stream(bytes(40), b'/ShadingType 4/ColorSpace/DeviceRGB/BitsPerCoordinate 8/BitsPerComponent 8/BitsPerFlag 8'
              b'/Decode[0 1e400 -1e400 1e400 0 1e400 0 1 0 1]'),
    9: b'<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>',
    10: stream(b'0 0 100 100 re f', FORM + b'/Matrix[1e400 0 0 1e400 0 0]'),
    11: stream(b'0 0 100 100 re f', FORM + b'/Group<</S/Transparency>>'),
    14: stream(b'{dup dup}', b'/FunctionType 4/Domain[0 1]/Range[0 1 0 1 0 1]'),
    15: stream(b'{pop dup dup}', b'/FunctionType 4/Domain[0 1 0 1]/Range[0 1 0 1 0 1]'),
}


def pdf(content, more={}, box=b'0 0 200 200', page=b''):
    o = {**COMMON, 4: stream(content + SQUARE), **more}
    o[3] = b'<</Type/Page/Parent 2 0 R/MediaBox[%s]/Contents 4 0 R/Resources<<%s>>%s>>' % (box, RES, page)
    out, at, n = b'%PDF-1.7\n', {}, max(o) + 1
    for k, v in o.items():
        at[k] = len(out)
        out += b'%d 0 obj\n%s\nendobj\n' % (k, v)
    rows = b''.join(b'%010d 00000 %s \n' % (at.get(i, 0), b'n' if i in at else b'f') for i in range(1, n))
    return out + b'xref\n0 %d\n0000000000 65535 f \n%strailer\n<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n' % (n, rows, n, len(out))


TEXT = b'q BT /F 9 Tf %s (a bc) Tj ET Q'
LINE = b'q %s 10 10 m 50 50 l 0 9 l S Q'
OPERATORS = {
    'cm': (6, b'q %s cm 0 0 50 50 re f Q'), 're f': (4, b'q %s re f Q'), 're W': (4, b'q %s re W n Q'), 're S': (4, b'q %s re S Q'),
    'm': (2, b'q %s m 10 10 l 50 60 l f Q'), 'l': (2, b'q 5 5 m %s l 50 60 l S Q'), 'c': (6, b'q 5 5 m %s c 50 60 l S Q'),
    'w': (1, LINE % b'%s w'), 'd': (3, LINE % b'[%s] 0 d'), 'd phase': (1, LINE % b'[3] %s d'), 'M': (1, LINE % b'%s M'),
    'i': (1, LINE % b'%s i'), 'rg': (3, b'q %s rg 100 100 5 5 re f Q'), 'k': (4, b'q %s k 100 100 5 5 re f Q'),
    'Tf': (1, b'q BT /F %s Tf 10 100 Td (abc) Tj ET Q'), 'TJ': (1, b'q BT /F 9 Tf [(a) %s (b)] TJ ET Q'), 'Td': (2, TEXT % b'%s Td'),
    'Tm': (6, TEXT % b'%s Tm'), 'Tc': (1, TEXT % b'%s Tc'), 'Tw': (1, TEXT % b'%s Tw'), 'Tz': (1, TEXT % b'%s Tz'),
    'TL': (1, TEXT % b'%s TL T*'), 'Ts': (1, TEXT % b'%s Ts'), 'Tr': (1, TEXT % b'%s Tr'),
}
NUMBERS = [b'1e400', b'-1e400', b'9' * 400, b'1e-400', b'0e999', b'1e308']
FUNCTIONS = [b'1e400 mul dup dup', b'1e400 1e400 sub exch pop dup dup', b'cvi 1e400 cvi add dup dup', b'1e400 sin exch pop dup dup',
             b'1e400 mul 1e400 idiv dup dup', b'0 1e400 mul add dup dup', b'1e-400 div dup dup', b'1e400 2 exp add dup dup',
             b'1e400 round truncate floor ceiling add dup dup', b'99999999999999999999 cvi 3 bitshift add dup dup',
             b'360 mul 1e400 atan dup dup', b'1e400 ln add sqrt dup dup', b'1 2 1e400 copy dup dup', b'1 2 1e400 index dup dup',
             b'1 2 3 4 -1e400 roll pop dup dup', b'1 2 1e400 3 roll dup dup', b'1e400 cvi mod dup dup',
             b'cvi 1e400 cvi and 1 xor 1e400 cvi or dup dup', b'1e400 mul cvi 255 and 255 div dup dup']
NOTES = [b'/Subtype/Square/Rect[0 0 1e400 1e400]/C[1e400 0 0]/BS<</W 1e400>>',
         b'/Subtype/Circle/Rect[-1e400 0 1e400 90]/C[1 0 0]/Border[0 0 1e400 [1e400 1e400]]',
         b'/Subtype/Square/Rect[100 100 150 150]/C[1 0 0]/BS<</W 1e400/S/D/D[1e400 1e400]>>',
         b'/Subtype/Line/Rect[0 0 200 200]/L[0 0 1e400 1e400]/C[1 0 0]',
         b'/Subtype/Ink/Rect[0 0 200 200]/InkList[[0 0 1e400 5 -1e400 9 1e-400 0]]/C[1 0 0]',
         b'/Subtype/Squiggly/Rect[0 0 200 200]/QuadPoints[0 100 1e400 100 0 90 1e400 90]/C[1 0 0]',
         b'/Subtype/Underline/Rect[0 0 200 200]/QuadPoints[0 100 100 100 0 90 100 90]/C[1e400 0 0]',
         b'/Subtype/Widget/FT/Tx/V(some text)/DA(/F 1e400 Tf 1e400 g)/Rect[100 100 190 120]/MK<</BG[1 1 0]>>',
         b'/Subtype/Widget/FT/Tx/Ff 4096/V(some text)/DA(/F 1e-400 Tf 1 1e400 -1e400 rg)/Rect[100 100 1e400 120]',
         b'/Subtype/Widget/FT/Tx/Ff 16777216/MaxLen 1e400/V(text)/DA(/F 9 Tf 0 g)/Rect[100 100 190 120]']


def pages():
    """Name, document, size of the page in pixels and a point of the square"""
    usual = ((200, 200), (40, 160))
    for op, (n, text) in OPERATORS.items():
        for v in NUMBERS:
            for only in range(-1, n if n > 1 else 0):   # all of them, and then each one
                rest = [b'1', b'0', b'0', b'1', b'0', b'0'] if op in ('cm', 'Tm') else [b'20'] * n
                nums = [v if only in (-1, i) else rest[i] for i in range(n)]
                yield '%s %.8s %d' % (op, v.decode(), only), pdf(text % b' '.join(nums)), *usual
    for text in (b'/G gs 100 100 5 5 re f', b'0 0 200 10 re W n /S sh', b'0 0 200 10 re W n /T sh', b'0 0 200 10 re W n /M sh',
                 b'/Pattern cs /P scn 0 0 200 10 re f', b'/X Do', b'0.5 g /Y Do'):
        yield text.decode(), pdf(b'q ' + text + b' Q'), *usual
    yield 'clip', pdf(b'-1e308 -1e308 2e308 2e308 re W n'), *usual
    for f in FUNCTIONS:
        yield f.decode(), pdf(b'q /C cs 0.5 scn 100 100 9 9 re f 0 0 200 10 re W n /H sh Q', {
            14: stream(b'{%s}' % f, b'/FunctionType 4/Domain[0 1]/Range[0 1 0 1 0 1]'),
            15: stream(b'{pop %s}' % f, b'/FunctionType 4/Domain[0 1 0 1]/Range[0 1 0 1 0 1]')}), *usual
    for note in NOTES:
        yield note.decode(), pdf(b'', {12: b'<</Type/Annot%s/F 4>>' % note}, page=b'/Annots[12 0 R]'), *usual
    for matrix, widths, start in ((b'1e400 0 0 1e400 0 0', b'9 9 9', b'1000 0 d0'), (b'.001 0 0 .001 0 0', b'1e400 9 -1e400', b'1000 0 d0'),
                                  (b'.001 0 0 .001 0 0', b'9 9 9', b'1e400 0 -1e400 -1e400 1e400 1e400 d1'),
                                  (b'1e-400 0 0 1e-400 0 0', b'9 9 9', b'1000 0 d0')):
        yield 'type 3 ' + matrix.decode(), pdf(b'q BT /F 20 Tf 10 100 Td (abc) Tj ET Q', {
            9: b'<</Type/Font/Subtype/Type3/FontBBox[0 0 1000 1e400]/FontMatrix[%s]/FirstChar 97/LastChar 99/Widths[%s]/Encoding'
               b'<</Differences[97/a/b/c]>>/CharProcs<</a 13 0 R/b 13 0 R/c 13 0 R>>/Resources<<>>>>' % (matrix, widths),
            13: stream(start + b' 0 0 700 700 re f')}), *usual
    for entries in (b'/Decode[0 1e400 -1e400 1 0 1]', b'/Decode[1e400 1e400 1e400 1e400 1e400 1e400]', b'/Width 1e400'):
        yield 'image ' + entries.decode(), pdf(b'q 50 0 0 50 100 100 cm /X Do Q', {
            10: stream(b'\x10\x80\xf0' * 4, b'/Type/XObject/Subtype/Image/Width 2/Height 2/BitsPerComponent 8/ColorSpace/DeviceRGB' + entries)
        }), *usual
    # Only the side that is no size gives way to the usual one, 612 or 792
    for box, size, at in ((b'0 0 1e400 200', (200, 65), (13, 52)), (b'0 0 200 1e400', (51, 200), (10, 190)),
                          (b'0 0 1e300 200', (200, 65), (13, 52)), (b'-1e400 -1e400 1e400 1e400', (155, 200), (10, 190))):
        yield 'box ' + box.decode(), pdf(b'', box=box), size, at
    for entry in (b'/UserUnit 1e400', b'/Rotate 1e400', b'/CropBox[0 0 1e400 1e400]'):
        yield entry.decode(), pdf(b'', page=entry), *usual


bad = count = 0
with tempfile.TemporaryDirectory() as d:
    for name, doc, size, (x, y) in pages():
        count += 1
        with open(d + '/a.pdf', 'wb') as f:
            f.write(doc)
        for old in glob.glob(d + '/out*'):
            os.remove(old)
        said = 'nothing'
        try:
            subprocess.run([EXE, d + '/a.pdf', '200', d + '/out', '1'], stdout=subprocess.DEVNULL, timeout=60)
        except subprocess.TimeoutExpired:
            said = 'more than a minute'
        got = glob.glob(d + '/out*')
        if got:
            b = open(got[0], 'rb').read()
            m = re.match(rb'P6\s+(\d+)\s+(\d+)\s+255\s', b)
            w, h = int(m[1]), int(m[2])
            at = m.end() + 3 * (y * w + x)
            said = '%d x %d' % (w, h) if (w, h) != size else None if b[at:at + 3] == bytes(3) else 'no square'
        if said:
            bad += 1
            print('%s: %s' % (name, said))
print('%d pages, %d wrong' % (count, bad))
sys.exit(bad != 0)
