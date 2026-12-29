#!/usr/bin/env python3
"""Rectangles, text, lines, shapes and clips one over another: the page must not change with the threads. With one, everything
is painted as it comes. With more, what can wait is drawn by strips.

    python3 tests/mixed.py ./build/boquitapdf [pages]
"""
import concurrent.futures
import hashlib
import os
import random
import subprocess
import sys
import tempfile


def page(seed):
    r = random.Random(seed)
    scale, whole = r.choice([1, 1, .5, .1, .003]), r.random() < .4

    def n(a, b):
        return round(r.uniform(a, b)) if whole else r.uniform(a, b)

    out = []
    for _ in range(r.choice([30, 100, 400])):
        kind = r.random()
        if kind < .72:
            for _ in range(r.choice([1, 1, 2, 5, 40, 300 if kind < .02 else 1])):
                state = '/A%d gs ' % r.randrange(4) if r.random() < .3 else ''
                w, h = (n(1, 600), n(1, 800)) if r.random() < .2 else (n(0, 40) * scale + .01, n(0, 40) * scale + .01)
                out.append('%s%.3f %.3f %.3f rg %.4f %.4f %.4f %.4f re f' % (state, r.random(), r.random(), r.random(), n(-20, 600), n(-20, 800), w, h))
        elif kind < .84:
            out.append('BT /F1 %.2f Tf %.2f %.2f Td (%s) Tj ET' % (r.uniform(4, 40), r.uniform(0, 500), r.uniform(0, 780), ''.join(r.choices('abcdefgh XYZ', k=12))))
        elif kind < .94:
            out.append('%.2f w %.2f %.2f m %.2f %.2f l S' % (r.uniform(0, 6), *(r.uniform(0, 600) for _ in range(4))))
        elif kind < .97:
            out.append('%.2f %.2f m %.2f %.2f l %.2f %.2f l f' % tuple(r.uniform(0, 600) for _ in range(6)))
        else:
            out.append('q %.1f %.1f %.1f %.1f re W n %.2f %.2f %.2f %.2f re f Q' % tuple(r.uniform(0, 400) for _ in range(8)))
    text = '\n'.join(out).encode()
    objs = [b'<</Type/Catalog/Pages 2 0 R>>', b'<</Type/Pages/Kids[3 0 R]/Count 1>>',
            b'<</Type/Page/Parent 2 0 R/MediaBox[0 0 600 800]/Contents 4 0 R/Resources<</Font<</F1<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>>>'
            b'/ExtGState<</A0<</ca 1>>/A1<</ca .5>>/A2<</ca .07>>/A3<</ca 1/BM/Multiply>>>>>>>>',
            b'<</Length %d>>stream\n%s\nendstream' % (len(text), text)]
    pdf, at = b'%PDF-1.7\n', []
    for i, o in enumerate(objs):
        at.append(len(pdf))
        pdf += b'%d 0 obj\n%s\nendobj\n' % (i + 1, o)
    return (pdf + b'xref\n0 5\n0000000000 65535 f \n' + b''.join(b'%010d 00000 n \n' % a for a in at) +
            b'trailer<</Size 5/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF' % len(pdf))


def main():
    exe, count = os.path.abspath(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 60
    with tempfile.TemporaryDirectory() as tmp:
        def one(seed):
            pdf, size, seen = os.path.join(tmp, '%d.pdf' % seed), random.Random(seed).choice([320, 700, 1600]), {}
            with open(pdf, 'wb') as f:
                f.write(page(seed))
            for threads in (1, 2, 3, 8):
                out = os.path.join(tmp, '%d_%d' % (seed, threads))
                subprocess.run([exe, pdf, str(size), out, '1'], check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, PGB_THREADS=str(threads)))
                with open(out + '_p1.ppm', 'rb') as f:
                    seen[threads] = hashlib.sha256(f.read()).hexdigest()
                os.unlink(out + '_p1.ppm')
            return seed, size, [t for t in seen if seen[t] != seen[1]]
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            bad = [r for r in pool.map(one, range(count)) if r[2]]
    for seed, size, threads in bad:
        print('FAIL page %d at %d px changes with %s threads' % (seed, size, threads))
    print('mixed: %d pages, %d failed' % (count, len(bad)))
    return bool(bad)


if __name__ == '__main__':
    sys.exit(main())
