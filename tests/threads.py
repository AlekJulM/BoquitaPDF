#!/usr/bin/env python3
"""A page has to come out the same whatever the number of threads.

    threads.py READER [PAGES [SEED]]     READER takes FILE SIDE PREFIX PAGE and looks at PGB_THREADS

Random pages of strokes, fills, clips, dashes and blending over each other, and pages of many forms, each one with its
own font under the same name. What fails is left in ./threads."""
import os, random, subprocess, sys

exe, pages, seed = os.path.abspath(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 24, int(sys.argv[3]) if len(sys.argv) > 3 else 1
os.makedirs('threads', exist_ok=True)


def write(path, objects):
    out, at = b'%PDF-1.7\n', []
    for n, o in enumerate(objects):
        at.append(len(out))
        out += b'%d 0 obj\n' % (n + 1) + o + b'\nendobj\n'
    xref = len(out)
    out += b'xref\n0 %d\n0000000000 65535 f \n' % (len(at) + 1) + b''.join(b'%010d 00000 n \n' % a for a in at)
    out += b'trailer\n<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n' % (len(at) + 1, xref)
    with open(path, 'wb') as f:
        f.write(out)


def stream(extra, data):
    return b'<<' + extra + b'/Length %d>>\nstream\n' % len(data) + data + b'\nendstream'


def shapes(r):
    out, depth = [], 0
    for _ in range(r.choice([300, 1500, 4000])):
        k, x, y = r.random(), r.uniform(-20, 620), r.uniform(-20, 620)
        s = r.choice([3, 8, 20, 80, 300])
        ink = ' '.join('%.2f' % r.random() for _ in range(3))
        near = lambda: '%.1f %.1f' % (x + r.uniform(-s, s), y + r.uniform(-s, s))
        if k < .06:
            out.append('q %.3f %.3f %.3f %.3f %.1f %.1f cm' % (r.uniform(.5, 1.4), r.uniform(-.3, .3), r.uniform(-.3, .3),
                                                             r.uniform(.5, 1.4), r.uniform(-60, 60), r.uniform(-60, 60)))
            depth += 1
        elif k < .13 and depth:
            out.append('Q')
            depth -= 1
        elif k < .16 and depth:
            out.append('%.1f %.1f 400 400 re W n' % (x - 200, y - 200) if k < .15 else
                       '%.1f %.1f m %.1f %.1f l %.1f %.1f l h W* n' % (x - 250, y - 200, x + 250, y - 150, x, y + 300))
        elif k < .19:
            out.append('/G%d gs' % r.randrange(4))
        elif k < .22:
            out.append('%s d %d J %d j %.2f M' % (r.choice(['[] 0', '[4 3] 1', '[1 2 5 2] 0', '[7] 2', '[1 1 2 2 3 3] 0']),
                                                r.randrange(3), r.randrange(3), r.uniform(1, 12)))
        elif k < .27:
            out.append('%.2f w' % r.choice([0, .3, 1, 2.5, 6, 15]))
        elif k < .60:
            out.append(ink + ' RG %.1f %.1f m ' % (x, y) + ' '.join(near() + ' l' for _ in range(r.choice([1, 2, 6, 30]))) +
                       r.choice([' h S', ' S', ' S']))
        elif k < .9:
            path = r.choice(['%.1f %.1f %.1f %.1f re' % (x, y, r.uniform(.2, s), r.uniform(.2, s)),
                             '%.1f %.1f m %s %s %s c' % (x, y, near(), near(), near()),
                             '%.1f %.1f m ' % (x, y) + ' '.join(near() + ' l' for _ in range(r.choice([2, 5, 12])))])
            out.append(ink + ' rg ' + ink + ' RG ' + path + ' ' + r.choice(['f', 'f', 'f', 'f*', 'B', 'b*', 's']))
        else:
            out.append(ink + ' rg %.2f %.2f %.2f %.2f re f' % (x, y, r.uniform(.05, 1), r.uniform(.05, 1)))
    # Multi-subpath stroke (triggers parallel outline builder)
    ms = ['0.2 0.4 0.7 RG 2.2 w 1 J 1 j']
    for k in range(120):
        bx, by = 20.0 + (k % 12) * 45.0, 20.0 + (k // 12) * 52.0
        ms.append('%.1f %.1f m %.1f %.1f l %.1f %.1f l %.1f %.1f l' % (
            bx, by, bx + 25.0, by + 10.0, bx + 15.0, by + 35.0, bx - 5.0, by + 20.0))
    ms.append('S')
    out.extend(ms)
    return '\n'.join(out + ['Q'] * depth).encode()


def shapes_page(path, r):
    write(path, [b'<</Type/Catalog/Pages 2 0 R>>', b'<</Type/Pages/Kids[3 0 R]/Count 1>>',
                 b'<</Type/Page/Parent 2 0 R/MediaBox[0 0 600 600]/Contents 4 0 R/Resources<</ExtGState<</G0<</ca 1/CA 1/BM/Normal>>'
                 b'/G1<</ca .5/CA .4>>/G2<</BM/Multiply>>/G3<</ca .8/CA 1/BM/Normal>>>>>>>>', stream(b'', shapes(r))])


def forms_page(path, r):
    """The resources are written in the forms, and come and go with them"""
    n, fonts = r.choice([1, 3, 40]), [b'Helvetica', b'Times-Roman', b'Courier', b'Helvetica-Bold', b'Symbol']
    image = 5 + len(fonts)
    objects = [b'<</Type/Catalog/Pages 2 0 R>>', b'<</Type/Pages/Kids[3 0 R]/Count 1>>',
               b'<</Type/Page/Parent 2 0 R/MediaBox[0 0 600 600]/Contents 4 0 R/Resources<</ExtGState<</G<</ca 1>>>>/XObject<<' +
               b''.join(b'/X%d %d 0 R' % (i, image + 1 + i) for i in range(n)) + b'>>>>>>',
               stream(b'', b'\n'.join(b'q 0 0 600 600 re W* n %.2f 0 0 1 %d %d cm /X%d Do Q%s' %
                                      (r.uniform(.6, 1.3), 20 + i % 5 * 115, 20 + i // 5 % 16 * 36, r.randrange(n), r.choice([b'', b' /G gs']))
                                      for i in range(80)))]
    objects += [b'<</Type/Font/Subtype/Type1/BaseFont/' + f + b'>>' for f in fonts]
    objects.append(stream(b'/Type/XObject/Subtype/Image/Width 2/Height 2/BitsPerComponent 8/ColorSpace/DeviceGray', b'\0\200\300\100'))
    for i in range(n):
        a, b = r.randrange(len(fonts)), r.randrange(len(fonts))
        objects.append(stream(b'/Type/XObject/Subtype/Form/BBox[0 0 200 40]/Resources<</ExtGState<</G<</ca %.1f>>>>'
                              b'/Font<</F1 %d 0 R/F2 %d 0 R>>/XObject<</I %d 0 R>>>>' % (r.choice([.4, 1]), 5 + a, 5 + b, image),
                              b'/G gs 0 G 1 j 60 2 m 80 2 l S BT /F1 14 Tf 2 8 Td 0 g [(Fo)6(rm)-90(%d)] TJ ET BT /F2 12 Tf 60 8 Td (abc) Tj ET '
                              b'q 20 0 0 4 2 24 cm /I Do Q' % i))
    write(path, objects)


def calrgb_wave_page(path, r):
    """Large (> 300 KB) content stream using CalRGB, CalGray, and DeviceRGB across parallel IR slices."""
    ops = ['/C1 cs /C1 CS 1.5 w']
    for k in range(6000):
        x = (k * 17) % 580 + 5
        y = (k * 31) % 580 + 5
        if k % 300 == 0:
            ops.append('/C1 cs' if (k // 300) % 2 == 0 else '/C2 cs')
        if (k // 300) % 2 == 0:
            ops.append('%.3f %.3f %.3f scn %.1f %.1f 12 10 re f' % (r.random(), r.random(), r.random(), x, y))
        else:
            ops.append('%.3f scn %.1f %.1f 10 8 re f' % (r.random(), x, y))
        if k % 15 == 0:
            ops.append('%.3f %.3f %.3f SCN %.1f %.1f m %.1f %.1f l S' % (r.random(), r.random(), r.random(), x, y, x + 15, y + 12))
    data = '\n'.join(ops).encode()
    res = (b'/ColorSpace<</C1[/CalRGB<</WhitePoint[0.9505 1 1.089]/Gamma[2.2 2.2 2.2]'
           b'/Matrix[0.1805 0.0722 0.9505 0.3576 0.7152 0.1192 0.4124 0.2126 0.0193]>>]'
           b'/C2[/CalGray<</WhitePoint[0.9505 1 1.089]/Gamma 1.8>>]>>')
    write(path, [b'<</Type/Catalog/Pages 2 0 R>>', b'<</Type/Pages/Kids[3 0 R]/Count 1>>',
                 b'<</Type/Page/Parent 2 0 R/MediaBox[0 0 600 600]/Contents 4 0 R/Resources<<' + res + b'>>>>',
                 stream(b'', data)])


def drawn(path, side, threads):
    out = path[:-4] + '_%d' % threads
    subprocess.run([exe, path, str(side), out, '1'], env={**os.environ, 'PGB_THREADS': str(threads)}, stdout=subprocess.DEVNULL)
    if not os.path.exists(out + '_p1.ppm'):
        return None
    with open(out + '_p1.ppm', 'rb') as f:
        data = f.read()
    os.remove(out + '_p1.ppm')
    return data


bad = 0
for i in range(pages):
    r, path = random.Random('%d %d' % (seed, i)), os.path.join('threads', 'p%03d.pdf' % i)
    (calrgb_wave_page if i == 0 else forms_page if i % 4 == 3 else shapes_page)(path, r)
    side = r.choice([500, 700, 1000])
    one = drawn(path, side, 1)
    other = [n for n in (2, 3, 4, 8) if drawn(path, side, n) != one]
    if one is None or other:
        bad += 1
        print('FAILED', path, side, 'not drawn' if one is None else 'with %s threads' % other)
    else:
        os.remove(path)
print('%d pages, %d failed' % (pages, bad))
sys.exit(bad > 0)
