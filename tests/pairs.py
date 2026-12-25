#!/usr/bin/env python3
"""The same picture written in two ways has to come out the same.

    pairs.py READER     READER takes FILE SIDE PREFIX PAGE

What fails is left in ./pairs."""
import math, os, subprocess, sys
import numpy as np

exe, SIDE = os.path.abspath(sys.argv[1]), 600
os.makedirs('pairs', exist_ok=True)
FONT = b'<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>'


def stream(extra, data):
    return b'<<' + extra.encode() + b'/Length %d>>\nstream\n' % len(data) + data.encode() + b'\nendstream'


def draw(name, content, res='', extra=(), page_extra=''):
    objects = [b'<</Type/Catalog/Pages 2 0 R>>', b'<</Type/Pages/Kids[3 0 R]/Count 1>>',
               b'<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 300]/Contents 4 0 R' + page_extra.encode() + b'/Resources<<' + res.encode() + b'>>>>',
               stream('', content), *extra]
    out, at = b'%PDF-1.7\n', []
    for n, o in enumerate(objects):
        at.append(len(out))
        out += b'%d 0 obj\n' % (n + 1) + o + b'\nendobj\n'
    xref = len(out)
    out += b'xref\n0 %d\n0000000000 65535 f \n' % (len(at) + 1) + b''.join(b'%010d 00000 n \n' % a for a in at)
    out += b'trailer\n<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n' % (len(at) + 1, xref)
    path = os.path.join('pairs', name)
    with open(path + '.pdf', 'wb') as f:
        f.write(out)
    subprocess.run([exe, path + '.pdf', str(SIDE), path, '1'], capture_output=True, timeout=60)
    with open(path + '_p1.ppm', 'rb') as f:
        data = f.read()
    os.remove(path + '_p1.ppm')
    return np.frombuffer(data[-SIDE * SIDE * 3:], np.uint8).reshape(SIDE, SIDE, 3).astype(int)


def tiles(cell, bbox, step):
    """A page filled with a pattern, and the same copies one by one."""
    one = draw_args('/Pattern cs /P scn 0 0 300 300 re f', '/Pattern<</P 5 0 R>>',
                    [stream('/Type/Pattern/PatternType 1/PaintType 1/TilingType 1/BBox[%g %g %g %g]/XStep %g/YStep %g/Resources<<>>'
                            % (*bbox, step, step), cell)])
    w, n = max(abs(v) for v in bbox) + step, range(-6, int(300 / step) + 7)
    two = draw_args('\n'.join('q 1 0 0 1 %g %g cm %g %g %g %g re W n %s Q' % (
        i * step, j * step, bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1], cell)
        for j in n for i in n if i * step < 300 + w and j * step < 300 + w))
    return one, two


def draw_args(*a): return a


def wave(n):
    p = [(20 + 260 * i / n, 150 + 90 * math.sin(i / n * 9)) for i in range(n + 1)]
    return '%.6f %.6f m ' % p[0] + '\n'.join('%.6f %.6f l' % q for q in p[1:]) + ' S'


def dots(lines, gap, w):
    return '1 J %g w ' % w + ' '.join('%g %g m %g %g l S' % (x, y, x, y) for x0, x1, y in lines
                                    for x in np.arange(x0, x1 - 1e-6, gap))


ROWS = [(20 + 30 * (k % 8), 20 + 30 * (k % 8) + 3 + 3 * k, 20 + 11 * k) for k in range(24)]
GRID = ' '.join('%g %g 1.5 1.5 re' % (1 + 3 * (k % 10), 1 + 3 * (k // 10)) for k in range(100))
STAR = '176 -191 m -31 258 l -127 -227 l 236 109 l -255 51 l h'
CASES = {
    'tile-hole': (*tiles('.2 .4 .8 rg 2 2 26 26 re 9 9 12 12 re f*', (0, 0, 30, 30), 30), 2),
    'tile-hole-winding': (*tiles('.2 .4 .8 rg 2 2 26 26 re 9 9 m 9 21 l 21 21 l 21 9 l h f', (0, 0, 30, 30), 30), 2),
    'tile-many-parts': (*tiles('.7 .1 .3 rg ' + GRID + ' f', (0, 0, 32, 32), 32), 2),
    'tile-far-motif': (*tiles('.1 .5 .3 rg 34 36 12 9 re f', (0, 0, 60, 60), 30), 2),
    'tile-overlap': (*tiles('.1 .5 .3 rg 5 5 40 6 re f .9 .4 0 rg 20 3 6 44 re f', (0, 0, 50, 50), 30), 2),
    'ramp-domain': (('/S sh', '/Shading<</S<</ShadingType 2/ColorSpace/DeviceRGB/Coords[0 0 300 0]/Function'
                             '<</FunctionType 2/Domain[0 4]/N 1/C0[1 0 0]/C1[0 0 1]>>>>>>'),
                    ('/S sh', '/Shading<</S<</ShadingType 2/ColorSpace/DeviceRGB/Coords[0 0 300 0]/Function'
                              '<</FunctionType 2/Domain[0 1]/N 1/C0[1 0 0]/C1[0 0 1]>>>>>>'), 1),
    'ramp-part': (('/S sh', '/Shading<</S<</ShadingType 2/ColorSpace/DeviceRGB/Coords[0 0 300 0]/Domain[0 .5]/Function'
                           '<</FunctionType 2/Domain[0 1]/N 1/C0[1 0 0]/C1[0 0 1]>>>>>>'),
                  ('/S sh', '/Shading<</S<</ShadingType 2/ColorSpace/DeviceRGB/Coords[0 0 300 0]/Function'
                            '<</FunctionType 2/Domain[0 1]/N 1/C0[1 0 0]/C1[.5 0 .5]>>>>>>'), 1),
    'dots': (('1 J 5 w [0 40] 0 d ' + ' '.join('%g %g m %g %g l S' % (a, y, b, y) for a, b, y in ROWS),), (dots(ROWS, 40, 5),), 3),
    'squares': (('2 J 6 w [0 25] 0 d 20 100 m 280 100 l S',),
                (' '.join('%g 97 6 6 re f' % (17 + 25 * k) for k in range(11)),), 3),
    'dots-huge-matrix': (('q 1e10 0 0 1e10 0 0 cm 1 J 5e-10 w [0 1.2e-9] 0 d 2e-9 5e-9 m 2.8e-8 5e-9 l S Q',),
                         (dots([(20, 280, 50)], 12, 5),), 3),
    'dashes-huge-matrix': (('q 1e10 0 0 1e10 0 0 cm 5e-10 w [6e-10] 0 d 2e-9 5e-9 m 2.6e-8 5e-9 l S Q',),
                           ('5 w [6] 0 d 20 50 m 260 50 l S',), 2),
    'dash-stroke-idempotent': (
        ('0 0 1 RG 60 w [.08 .08] 0 d ' + '20 150 m 280 150 l ' * 40 + 'S',),
        ('0 0 1 RG 60 w [.08 .08] 0 d 20 150 m 280 150 l S',), 0),
    'dash-stroke-parallel-union': (
        ('0 .5 .8 RG 20 w [4 4] 0 d ' + ' '.join('20 %g m 280 %g l' % (120 + 2 * k, 120 + 2 * k) for k in range(21)) + ' S',),
        ('0 .5 .8 RG 60 w [4 4] 0 d 20 140 m 280 140 l S',), 1),
    'clipped-abutting-microdash': (
        ('q 0 0 300 300 re W n 0 J 0.866025 0.5 -0.5 0.866025 150 150 cm .1 .4 .8 RG 15 w ' +
         ' '.join('[.0004 .0002] 0 d -240 %g m 240 %g l S' % (-225 + 15 * k, -225 + 15 * k) for k in range(32)) + ' Q',),
        ('q 0 J 0.866025 0.5 -0.5 0.866025 150 150 cm .1 .4 .8 RG 15 w ' +
         ' '.join('[.0004 .0002] 0 d -240 %g m 240 %g l S' % (-225 + 15 * k, -225 + 15 * k) for k in range(32)) + ' Q',), 0),
    'wave-dense': (('.1 .2 .6 RG 9 w 1 j ' + wave(90000),), ('.1 .2 .6 RG 9 w 1 j ' + wave(3000),), 6),
    'wave-dense-faint': (('/A gs .1 .2 .6 RG 9 w 1 j ' + wave(90000), '/ExtGState<</A<</CA .5>>>>'),
                         ('/A gs .1 .2 .6 RG 9 w 1 j ' + wave(3000), '/ExtGState<</A<</CA .5>>>>'), 4),
    'star-hole-clip': (('q 1 0 0 1 150 150 cm -52 -52 104 104 re W n .7 .1 .3 rg ' + STAR + ' f* Q',), ('',), 0),
    'star-clip-winding': (('q 1 0 0 1 150 150 cm -52 -52 104 104 re W n .7 .1 .3 rg ' + STAR + ' f Q',),
                          ('.7 .1 .3 rg 98 98 104 104 re f',), 1),
    # Sub-pixel 30-gons spanning 1x2, 2x1 and 2x2 pixel edges must match the general rasterizer (36-gon)
    'subpx-32-gon-equiv': (
        ('.2 .6 .3 rg ' + ' '.join(' '.join('%.5f %.5f %s' % (cx + 0.21 * math.cos(2 * math.pi * k / 30),
            cy + 0.21 * math.sin(2 * math.pi * k / 30), 'l' if k else 'm') for k in range(30)) + ' h f'
            for cx, cy in ((100.0, 100.0), (100.25, 100.0), (100.0, 100.25), (100.25, 100.25))),),
        ('.2 .6 .3 rg ' + ' '.join(' '.join('%.5f %.5f %s' % (cx + 0.21 * math.cos(2 * math.pi * k / 36),
            cy + 0.21 * math.sin(2 * math.pi * k / 36), 'l' if k else 'm') for k in range(36)) + ' h f'
            for cx, cy in ((100.0, 100.0), (100.25, 100.0), (100.0, 100.25), (100.25, 100.25))),), 2),
    'spaces': (('BT /F .4 Tf 20 100 Td 0.4 TL ' + '(%s) Tj T* ' % (' ' * 600) * 40 + 'ET', '/Font<</F 5 0 R>>', [FONT]), ('',), 0),
    # 12 nested isolated transparency groups with non-8-bit alpha (0.90^12 = 0.2824295) must match 1 flat rect
    'nested-group-alpha-12': (
        ('/A gs /G12 Do', '/ExtGState<</A<</ca .9>>>>/XObject<</G12 16 0 R>>',
         [stream('/Type/XObject/Subtype/Form/BBox[0 0 300 300]/Group<</S/Transparency/I true/CS/DeviceRGB>>',
                 '.2 .7 .4 rg 20 20 260 260 re f')] +
         [stream('/Type/XObject/Subtype/Form/BBox[0 0 300 300]/Group<</S/Transparency/I true/CS/DeviceRGB>>'
                 '/Resources<</ExtGState<</A<</ca .9>>>>/XObject<</G%d %d 0 R>>>>' % (k - 1, 4 + k - 1),
                 '/A gs /G%d Do' % (k - 1)) for k in range(2, 13)]),
        ('/A gs .2 .7 .4 rg 20 20 260 260 re f', '/ExtGState<</A<</ca 0.282429536>>>>'), 1),
    'page-group-equiv': (
        ('q .9 .5 .7 rg 0 0 150 300 re f /D gs .3 .8 .2 rg 0 0 300 100 re f /S gs .2 .6 .3 rg 0 100 300 100 re f '
         '/A gs .2 .2 .2 rg 0 200 300 100 re f /K gs .55 .55 .55 rg 0 200 150 100 re f /H gs .8 .2 .4 rg 150 200 150 100 re f Q /X Do',
         '/ExtGState<</D<</BM/Difference>>/S<</BM/Screen>>/A<</ca .5>>/K<</ca 1/BM/Darken>>/H<</BM/Hue>>>>/XObject<</X 5 0 R>>',
         [stream('/Type/XObject/Subtype/Form/BBox[0 0 300 300]/Resources<</ExtGState<</D<</BM/Difference>>>>>>',
                 '/D gs .7 .2 .5 rg 80 40 160 60 re f')]),
        ('q .9 .5 .7 rg 0 0 150 300 re f /D gs .3 .8 .2 rg 0 0 300 100 re f /S gs .2 .6 .3 rg 0 100 300 100 re f '
         '/A gs .2 .2 .2 rg 0 200 300 100 re f /K gs .55 .55 .55 rg 0 200 150 100 re f /H gs .8 .2 .4 rg 150 200 150 100 re f Q /X Do',
         '/ExtGState<</D<</BM/Difference>>/S<</BM/Screen>>/A<</ca .5>>/K<</ca 1/BM/Darken>>/H<</BM/Hue>>>>/XObject<</X 5 0 R>>',
         [stream('/Type/XObject/Subtype/Form/BBox[0 0 300 300]/Resources<</ExtGState<</D<</BM/Difference>>>>>>',
                 '/D gs .7 .2 .5 rg 80 40 160 60 re f')],
         '/Group<</S/Transparency/I true/CS/DeviceRGB>>'),
        0),
}

bad = 0
for name, (a, b, most) in CASES.items():
    far = int(np.abs(draw(name + '-a', *a) - draw(name + '-b', *b)).max())
    if far > most:
        bad += 1
        print('FAIL', name, 'off by', far)
    else:
        for k in 'ab': os.remove(os.path.join('pairs', name + '-%s.pdf' % k))
print('%d pairs, %d failed' % (len(CASES), bad))
sys.exit(1 if bad else 0)
