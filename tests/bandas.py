"""Analytic area, painter order and image-lattice regressions for the public CLI.

Run python tests/bandas.py build/boquitapdf. Requires NumPy.
"""
import os
import random
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np


def stream(data, entries=''):
    data = zlib.compress(data)
    return (f'<< {entries} /Filter /FlateDecode /Length {len(data)} >>\nstream\n'.encode()
            + data + b'\nendstream')


def document(path, pages, images=()):
    # All pages have a 64 by 64 point MediaBox and the same resources.
    first = 4 + len(images)
    kids = ' '.join(f'{first + 2*i} 0 R' for i in range(len(pages)))
    states = ' '.join(f'/A{i} << /ca {i/8} >>' for i in range(9))
    refs = ' '.join(f'/I{i} {4+i} 0 R' for i in range(len(images)))
    objs = [b'<< /Type /Catalog /Pages 2 0 R >>',
            f'<< /Type /Pages /Count {len(pages)} /Kids [{kids}] >>'.encode(),
            f'<< /ExtGState << {states} >> /XObject << {refs} >> >>'.encode(), *images]
    for page in pages:
        objs.append((f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 64 64] '
                     f'/Resources 3 0 R /Contents {len(objs)+2} 0 R >>').encode())
        objs.append(stream(page.encode('ascii')))
    data = bytearray(b'%PDF-1.7\n')
    offsets = []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(data))
        data.extend(f'{i} 0 obj\n'.encode() + obj + b'\nendobj\n')
    start = len(data)
    data.extend(f'xref\n0 {len(objs)+1}\n0000000000 65535 f \n'.encode())
    for offset in offsets:
        data.extend(f'{offset:010d} 00000 n \n'.encode())
    data.extend(f'trailer\n<< /Root 1 0 R /Size {len(objs)+1} >>\nstartxref\n{start}\n%%EOF\n'.encode())
    path.write_bytes(data)


def render(reader, tmp, pages, threads, images=(), side=64):
    path = tmp / 'input.pdf'
    document(path, pages, images)
    numbers = list(range(1, len(pages)+1))
    prefix = tmp / 'out'
    files = [tmp / f'out_p{i}.ppm' for i in numbers]
    for p in files:
        p.unlink(missing_ok=True)
    subprocess.run([reader, str(path), str(side), str(prefix), *map(str, numbers)],
                   check=True, env=dict(os.environ, PGB_THREADS=str(threads)),
                   stdout=subprocess.DEVNULL, timeout=90)
    for p in files:
        magic, dim, vmax, data = p.read_bytes().split(b'\n', 3)
        if (magic, dim, vmax) != (b'P6', f'{side} {side}'.encode(), b'255'):
            raise ValueError('unexpected image header')
        yield np.frombuffer(data, np.uint8).reshape(side, side, 3)


def fields():
    # Coverage alone gives identical inputs in both cases. When the blue
    # half covers the red, the other half stays white. Otherwise it is red.
    for x, rgb in [('32', (128, 128, 255)), ('32.5', (128, 0, 128))]:
        expected = np.full((64, 64, 3), 255, dtype=np.uint8)
        expected[32, 32] = rgb
        yield f'1 0 0 rg 32 31 .5 1 re f 0 0 1 rg {x} 31 .5 1 re f', expected

    # Every edge lies on the eighth-pixel lattice, so the integrand is
    # constant on each open subcell. The short translucent stacks are
    # dyadic with <= 3*11 + 3 + 6 + 8 significant bits. Long stacks use
    # only opaque colours. Both oracles are exact in binary64.
    rng = random.Random(714373)
    for n, bands in [(11, 11)]*16 + [(257, 1), (511, 2), (1025, 4), (4096, 8)]:
        grid = np.ones((512, 512, 3), dtype=np.float64)
        intervals = [(rng.randrange(240), rng.randrange(256, 513)) for _ in range(bands)]
        ops = []
        for j in range(n):
            x = rng.randrange(490)
            end = min(512, x + rng.randint(1, 350 if n == 11 else 40))
            y, top = intervals[j % bands]
            colour = [rng.randrange(9)/8 for _ in range(3)]
            a = rng.randrange(1, 9) if n == 11 else 8
            ops.append(f'/A{a} gs {" ".join(map(str, colour))} rg '
                       f'{x/8} {y/8} {(end-x)/8} {(top-y)/8} re f')
            dst = grid[512-top:512-y, x:end]
            dst[:] = (dst*(8-a) + np.array(colour)*a)/8
        mean = grid.reshape(64, 8, 64, 8, 3).mean(axis=(1, 3))
        yield '\n'.join(ops), np.floor(mean*255+.5).astype(np.uint8)

    # Read one bit of a long history by covering its complement in gray.
    for m in (256, 512):
        for bit in (0, 1):
            i = m//3
            ops = [f'{bit if j == i else j%2} g {32+j/m} 0 {1/m} 64 re f' for j in range(m)]
            ops.append(f'.5 g 32 0 {i/m} 64 re f {32+(i+1)/m} 0 {(m-1-i)/m} 64 re f')
            expected = np.full((64, 64, 3), 255, dtype=np.uint8)
            expected[:, 32] = (255*(m-1+2*bit)+m)//(2*m)
            yield '\n'.join(ops), expected


def parallel_sweep(reader, tmp):
    # A shared edge cuts column 512 in half. The bottom and top rows
    # have half coverage, so the corner weights are quarters.
    page = ('1 0 0 rg 0 .03125 32.03125 63.9375 re f '
            '0 0 1 rg 32.03125 .03125 31.96875 63.9375 re f')
    expected = np.empty((1024, 1024, 3), dtype=np.uint8)
    expected[:, :512] = (255, 0, 0)
    expected[:, 512] = (128, 0, 128)
    expected[:, 513:] = (0, 0, 255)
    expected[[0, -1], :512] = (255, 128, 128)
    expected[[0, -1], 512] = (191, 128, 191)
    expected[[0, -1], 513:] = (128, 128, 255)
    for nt in (1, 8):
        image, = render(reader, tmp, [page], nt, side=1024)
        np.testing.assert_array_equal(image, expected)


def forms(reader, tmp):
    # Shape and opacity differ. Through two isolated groups, a knockout
    # must still replace the blue sibling inside the red child's shape.
    form = '/Type /XObject /Subtype /Form /BBox [0 0 64 64] '
    isolated = '/Group << /S /Transparency /I true /CS /DeviceRGB >> '
    objects = [
        stream(b'0 0 1 rg 0 0 64 64 re f /G Do',
               form + '/Group << /S /Transparency /K true /CS /DeviceRGB >> '
                      '/Resources << /XObject << /G 5 0 R >> >>'),
        stream(b'/G Do', form + isolated + '/Resources << /XObject << /G 6 0 R >> >>'),
        stream(b'/A gs 1 0 0 rg 0 0 32 64 re f',
               form + isolated + '/Resources << /ExtGState << /A << /ca .5 >> >> >>'),
        stream(b'0 0 32 64 re f', form + '/Resources << >>'),
    ]
    pages = ['0 1 0 rg 0 0 64 64 re f /I0 Do',
             '1 0 0 rg /I3 Do 0 0 1 rg /I3 Do',
             '/A4 gs 1 0 0 rg /I3 Do 0 0 1 rg /I3 Do']
    for nt in (1, 8):
        group, solid, translucent = render(reader, tmp, pages, nt, objects)
        np.testing.assert_allclose(group[32, 16], [127.5, 127.5, 0], atol=1)
        np.testing.assert_array_equal(group[32, 48], [0, 0, 255])
        np.testing.assert_array_equal(solid[32, 16], [0, 0, 255])
        np.testing.assert_allclose(translucent[32, 16], [127.5, 63.75, 191.25], atol=1)


def images(reader, tmp):
    # Irregular and interpolated wide images must still use the general
    # path. Also exercise repeated samples beyond the general axis bound.
    pages, objects = [], []
    for w, h, smooth in [(110593, 1, False), (1, 110593, True), (1048576, 1, False)]:
        # Sixteen equal-width runs, alternating dark and light.
        if w == 1048576:
            raw = np.repeat(np.arange(16, dtype=np.uint8) % 2 * 255, w//16)
        else:
            raw = np.full(w*h, 64, dtype=np.uint8)
            raw[0] = 63  # the GCD of change positions is one
        extra = ' /Interpolate true' if smooth else ''
        pages.append(f'q 64 0 0 64 0 0 cm /I{len(objects)} Do Q')
        objects.append(stream(raw.tobytes(), f'/Type /XObject /Subtype /Image /Width {w} /Height {h} '
                              f'/BitsPerComponent 8 /ColorSpace /DeviceGray{extra}'))
    a, b, c = render(reader, tmp, pages, 4, objects)
    np.testing.assert_array_equal(a[4:-4, 4:-4], 64)
    np.testing.assert_array_equal(b[4:-4, 4:-4], 64)
    np.testing.assert_array_equal(c[30, 2::4, 0], np.arange(16) % 2 * 255)


def repair(reader, tmp):
    # With no xref, the Page, Pages and Catalog after the last stream
    # must still be indexed. Literal matches in a string are inconclusive.
    objects = [
        b'<< /Contents (stream) >>',
        stream(b'0 0 1 rg 0 0 64 64 re f'),
        b'<< /Type /Page /Parent 4 0 R /MediaBox [0 0 64 64] /Resources << >> /Contents 2 0 R >>',
        b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
        b'<< /Type /Catalog /Pages 4 0 R >>',
    ]
    data = bytearray(b'%PDF-1.7\n')
    for i, obj in enumerate(objects, 1):
        data.extend(f'{i} 0 obj\n'.encode() + obj + b'\nendobj\n')
    data.extend(b'trailer\n<< /Size 6 /Root 5 0 R >>\n%%EOF\n')
    path = tmp / 'repair.pdf'
    path.write_bytes(data)
    subprocess.run([reader, str(path), '64', str(tmp / 'recovered'), '1'],
                   check=True, stdout=subprocess.DEVNULL, timeout=30)
    rgb = (tmp / 'recovered_p1.ppm').read_bytes().split(b'\n', 3)[3]
    if rgb != bytes([0, 0, 255]) * (64 * 64):
        raise AssertionError('lost a stream or a trailing object during repair')


def main(reader):
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        pages, expected = zip(*fields())
        for threads in (1, 8):
            for i, actual in enumerate(render(reader, tmp, pages, threads)):
                np.testing.assert_array_equal(actual, expected[i], err_msg=f'page {i+1}, threads {threads}')
        parallel_sweep(reader, tmp)
        forms(reader, tmp)
        images(reader, tmp)
        repair(reader, tmp)
        print(f'{len(pages)+1} exact pages and 3 Form cases with one and eight threads, 3 image lattice checks, 1 repair')


if __name__ == '__main__':
    main(sys.argv[1])
