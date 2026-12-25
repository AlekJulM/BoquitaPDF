#!/usr/bin/env python3
"""Embedded text smaller than two pixels has to look like the same text drawn sixteen times larger and brought down.

    python3 tests/tiny_text.py EXE
"""
import math, os, random, struct, subprocess, sys, tempfile
import numpy as np

EXE = os.path.abspath(sys.argv[1])
TMP = tempfile.TemporaryDirectory()
MOST = 12   # levels of 255 in any pixel: where letters overlap it is not exact


def glyph(contours):
    pts = [p for c in contours for p in c]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    ends, n = [], 0
    for c in contours:
        n += len(c)
        ends.append(n - 1)
    out = struct.pack('>5h', len(contours), min(xs), min(ys), max(xs), max(ys)) + struct.pack('>%dHH' % len(ends), *ends, 0)
    out += b'\1' * len(pts)
    for v in xs, ys:
        out += struct.pack('>%dh' % len(v), *[b - a for a, b in zip([0] + v, v)])
    return out + b'\0' * (-len(out) % 4)


def font():
    """a: a frame, b: an L, c: a triangle that goes past its width"""
    shapes = [glyph([[(50, 0), (50, 700), (550, 700), (550, 0)], [(150, 100), (450, 100), (450, 600), (150, 600)]]),
              glyph([[(60, 0), (60, 800), (180, 800), (180, 120), (500, 120), (500, 0)]]),
              glyph([[(-60, -200), (300, 900), (680, -100)]])]
    glyf = b'\0\0\0\0' + b''.join(shapes)
    loca, at = [0, 4], 4
    for s in shapes:
        at += len(s)
        loca.append(at)
    left = [0, 50, 60, -60]
    cmap = struct.pack('>HHHHI', 0, 1, 1, 0, 12) + struct.pack('>HHH', 0, 262, 0) + bytes(c - 96 if 97 <= c <= 99 else 0 for c in range(256))
    tables = {
        b'cmap': cmap, b'glyf': glyf, b'loca': struct.pack('>%dI' % len(loca), *loca),
        b'head': struct.pack('>IIIIHHQQhhhhHHhhh', 0x10000, 0, 0, 0x5F0F3CF5, 0, 1000, 0, 0, -60, -200, 680, 900, 0, 8, 2, 1, 0),
        b'hhea': struct.pack('>IhhhHhhhhhhhhhhhH', 0x10000, 900, -200, 0, 600, -60, 0, 680, 1, 0, 0, 0, 0, 0, 0, 0, 4),
        b'hmtx': b''.join(struct.pack('>Hh', 600, x) for x in left), b'maxp': struct.pack('>IH', 0x10000, 4) + struct.pack('>13H', *[64] * 13),
    }
    head, body, at = struct.pack('>IHHHH', 0x10000, len(tables), 64, 2, 48), b'', 12 + 16 * len(tables)
    for name in sorted(tables):
        d = tables[name]
        head += struct.pack('>4sIII', name, 0, at + len(body), len(d))
        body += d + b'\0' * (-len(d) % 4)
    return head + body


FONT = font()


def write(path, content):
    objs = [b'<</Type/Catalog/Pages 2 0 R>>', b'<</Type/Pages/Kids[3 0 R]/Count 1>>',
            b'<</Type/Page/Parent 2 0 R/MediaBox[0 0 100 100]/Contents 4 0 R/Resources<</Font<</F 5 0 R>>/ExtGState<</G<</ca .5>>>>>>>>',
            b'<</Length %d>>stream\n%s\nendstream' % (len(content), content),
            b'<</Type/Font/Subtype/TrueType/BaseFont/AAAAAA+T/FirstChar 97/LastChar 99/Widths[600 600 600]/FontDescriptor 6 0 R>>',
            b'<</Type/FontDescriptor/FontName/AAAAAA+T/Flags 4/FontBBox[-60 -200 680 900]/ItalicAngle 0/Ascent 900/Descent -200'
            b'/CapHeight 700/StemV 80/FontFile2 7 0 R>>', b'<</Length %d/Length1 %d>>stream\n%s\nendstream' % (len(FONT), len(FONT), FONT)]
    out, places = b'%PDF-1.7\n', []
    for i, o in enumerate(objs):
        places.append(len(out))
        out += b'%d 0 obj\n%s\nendobj\n' % (i + 1, o)
    at = len(out)
    out += b'xref\n0 8\n0000000000 65535 f \n' + b''.join(b'%010d 00000 n \n' % p for p in places)
    open(path, 'wb').write(out + b'trailer\n<</Size 8/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n' % at)


def text(kind, em):
    rnd = random.Random(5)
    out = ['/G gs' if kind == 'alpha' else '', 'BT /F 1 Tf', {'tight': '-.25 Tc', 'narrow': '60 Tz'}.get(kind, '')]
    for q in range(450):
        x, y = 6 + q % 15 * 6.1 + rnd.random(), 4 + q // 15 * 3.1 + rnd.random() * 0.5
        a, side = rnd.uniform(-0.25, 0.25) if kind == 'turned' else 0.0, -1 if kind == 'mirrored' else 1
        out.append('%.5f %.5f %.5f %.5f %.4f %.4f Tm (%s) Tj' % (em * side * math.cos(a), em * side * math.sin(a), -em * math.sin(a), em * math.cos(a),
                                                                x, y, ''.join(rnd.choice('abc') for _ in range(8))))
    return '\n'.join(out + ['ET']).encode()


def draw(path, px, threads):
    out = os.path.join(TMP.name, 'o')
    subprocess.run([EXE, path, str(px), out, '1'], env=dict(os.environ, PGB_THREADS=str(threads)), stdout=subprocess.DEVNULL, timeout=120)
    data = open(out + '_p1.ppm', 'rb').read()
    os.unlink(out + '_p1.ppm')
    return np.frombuffer(data[-3 * px * px:], np.uint8).reshape(px, px, 3).astype(float)


count = bad = 0
for kind in 'plain', 'turned', 'mirrored', 'tight', 'narrow', 'alpha':
    for em in 0.3, 0.6, 0.9:   # half as many pixels as it takes up
        path = os.path.join(TMP.name, 'p.pdf')
        write(path, text(kind, em))
        want = draw(path, 3200, 4).reshape(200, 16, 200, 16, 3).mean((1, 3))
        assert want.min() < 235, 'no text'
        one = draw(path, 200, 1)
        off = abs(one - want).max()
        same = (one == draw(path, 200, 4)).all()
        count += 1
        if off > MOST or not same:
            bad += 1
            print('%s, %g px: off by %.1f%s' % (kind, em * 2, off, '' if same else ', and not the same with 4 threads'))
print(count, 'tiny texts,', bad, 'failed')
sys.exit(bad != 0)
