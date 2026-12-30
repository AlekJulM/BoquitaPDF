#!/usr/bin/env python3
"""Decimal numbers against whole-number arithmetic: that each one comes out as the nearest double, or the even one of two as near.

    cc -O2 -Isrc -Iinclude tests/decimals.c build/libboquitapdf.a -lm -lpthread -o decimals
    python3 tests/decimals.py ./decimals [SEED [LANGUAGE]]        with the language of the system, as es_ES.UTF-8
    python3 tests/decimals.py --table > src/pgb_five.inc

What is expected is worked out here with integers alone, and never with the reader of a library.
"""
import math, os, random, re, struct, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
MOST = 0x7FEFFFFFFFFFFFFF
NUMBER = re.compile(r'([+-]?)(\d+\.?\d*|\.\d+)(?:[eE]([+-]?\d+))?')


def table():
    """The first 64 bits of 5^e, cut, and that (e * 152170) >> 16 is the place of the first one"""
    rows = []
    for e in range(-342, 309):
        d = 5 ** abs(e)
        n = d.bit_length()
        first = n - 1 if e >= 0 else -n
        rows.append((d << 64 >> n) if e >= 0 else (1 << (n + 63)) // d)
        assert rows[-1] >> 63 == 1 and first == (e * 152170) >> 16, e
    return '/* Written by tests/decimals.py --table */\n' + ''.join(
        '    ' + ', '.join('0x%016Xu' % x for x in rows[i:i + 6]) + ',\n' for i in range(0, len(rows), 6))


def nearest(n, e):
    """The bits of the double nearest to n x 10^e"""
    if n == 0:
        return 0
    size = len(str(n)) + e
    if size > 310 or size < -330:
        return MOST if size > 0 else 0
    a, b = (n * 10 ** e, 1) if e >= 0 else (n, 10 ** -e)
    k = a.bit_length() - b.bit_length()                # 2^k is a / b, or up to twice it
    if a << max(-k, 0) < b << max(k, 0):
        k -= 1
    k = max(k, -1022) - 52                             # the last place of the result
    q, r = divmod(a << max(-k, 0), b << max(k, 0))
    r, b = 2 * r, b << max(k, 0)
    q += r > b or (r == b and q & 1)
    return min(q + ((k + 1074) << 52), MOST)


def expected(text):
    """What a reader takes of a text, and its bits"""
    m = NUMBER.match(text)
    if not m:
        return 0, 0
    whole, _, part = m[2].partition('.')
    e = max(min(int(m[3] or 0), 10 ** 17), -10 ** 17)
    return m.end(), nearest(int(whole + part), e - len(part)) | (1 << 63 if m[1] == '-' else 0)


def halves(bits):
    """The number halfway from a double to the next one, as whole x 10^e"""
    q, k = bits & ((1 << 52) - 1), bits >> 52
    q, k = (2 * (q + (1 << 52)) + 1, k - 1076) if k else (2 * q + 1, -1075)
    return (q << k, 0) if k >= 0 else (q * 5 ** -k, k)


def write(r, n, e):
    """One of the ways to write n x 10^e"""
    d = str(n)
    way = r.randrange(5)
    if way == 0:
        return '%se%d' % (d, e)
    if way == 1:
        return '%s.%sE%+d' % (d[0], d[1:], e + len(d) - 1)
    if way == 2:
        return '0.%se%d' % (d, e + len(d))
    if way == 3:
        z = r.randrange(40)
        return '%s%s%se%d' % ('0' * r.randrange(30), d, '0' * z, e - z)
    if e >= 0:
        return d + '0' * e + r.choice(['', '.', '.000'])
    d = d.rjust(-e + 1, '0')
    return d[:e] + '.' + d[e:]


def around(n, e):
    """A number and those next to it, in its last digit and far beyond it"""
    yield n, e
    yield n - 1, e
    yield n + 1, e
    for far in (1, 30, 900, 3000):
        yield n * 10 ** far + 1, e - far
        yield n * 10 ** far - 1, e - far


def hardest(e):
    """Whole numbers m of up to 19 digits whose m x 10^e is as near as there is to halfway between two doubles: b / m has to be
    a good fraction for 10^e / 2^k, with b odd and of 54 bits, and the good ones are those of its continued fraction"""
    for digits in (17, 18, 19):
        top = math.floor((digits + e) * math.log2(10))
        for k in range(top - 57, top - 51):
            a, b = 10 ** max(e, 0) << max(-k, 0), 10 ** max(-e, 0) << max(k, 0)
            p0, q0, p1, q1 = 0, 1, 1, 0
            while b:
                t = a // b
                for s in {t, max(t - 1, 1), (t + 1) // 2, 1}:
                    p, q = p0 + s * p1, q0 + s * q1
                    if q and q < 10 ** 19 and p >> 53 == 1 and p & 1:
                        yield q
                p0, q0, p1, q1 = p1, q1, p0 + t * p1, q0 + t * q1
                a, b = b, a - t * b
                if q1 > 10 ** 19:
                    break


def cases(r):
    ends = [0, 1, 2, 3, (1 << 52) - 2, (1 << 52) - 1, 1 << 52, (1 << 52) + 1, MOST - 1, MOST]
    ends += [k << 52 for k in range(1, 2047, 23)] + [(k << 52) - 1 for k in range(1, 2047, 29)]
    ends += [r.randrange(MOST) for _ in range(700)] + [r.randrange(1 << 52) for _ in range(100)]
    ends += [((1023 + r.randrange(-60, 60)) << 52) + r.randrange(1 << 52) for _ in range(300)]
    for bits in ends:                                   # halfway, and next to it
        for n, e in around(*halves(bits)):
            yield write(r, n, e)
        n, e = halves(bits)
        d = str(n)
        for keep in (15, 16, 17, 18, 19, 20, 21, 40, 200, 760, 768, 779, 780):
            if keep < len(d):
                yield write(r, int(d[:keep]) + r.randrange(2), e + len(d) - keep)
    for e in range(-345, 312):                          # the hardest with up to 19 digits, and some of any size
        for m in hardest(e):
            yield '%de%d' % (m, e)
            yield '%d%s1e%d' % (m, '0' * r.randrange(800), e - r.randrange(3))
        for _ in range(12):
            yield '%s%de%d' % (r.choice('+- ').strip(), r.randrange(10 ** r.randrange(1, 26)), e)
    for _ in range(6000):                               # those of every day
        d = str(r.randrange(10 ** r.randrange(1, 24)))
        at = r.randrange(len(d) + 1)
        yield r.choice(['', '-', '+']) + d[:at] + r.choice(['.', '']) + d[at:]
    for m in range(1, 1200):                            # whole numbers halfway, and halves of the last place
        yield str((1 << 53) + m)
        yield str((1 << 54) + 2 * m)
        yield '%d.5' % ((1 << 52) + m)
        yield '%d.%s' % ((1 << 52) + m, '5' + '0' * r.randrange(60) + r.choice('01'))
    for n in (1000, 5000, 50000, 200000):               # very long
        d = ''.join(r.choice('0123456789') for _ in range(n))
        yield d
        yield '-0.' + d
        yield '0.' + '0' * n + '123e%d' % n
        yield '1' + '0' * n + 'e-%d' % n
        yield '1' + '0' * n + '1e-%d' % n
        yield '9007199254740993' + '0' * n + 'e-%d' % n
        yield '9007199254740993' + '0' * n + '1e-%d' % n
        yield '9007199254740993.' + '0' * n + '1'
        yield '0' * n + '.' + '0' * n
        yield '1e' + '0' * n + '5'
        yield '1e-' + '9' * n
        yield '-1e' + '9' * n
    for t in ('0e999999999', '-0e-99999', '0.000e400', '1e309', '-1e309', '1e310', '1.7976931348623157e308', '1.7976931348623158e308',
              '1.7976931348623159e308', '5e-324', '2.4703282292062327e-324', '2.4703282292062328e-324', '1e-324', '-1e-400', '2.2250738585072011e-308',
              '2.2250738585072014e-308', '1e23', '8.5e22', '9e22', '1e22', '1e-22', '1e-23', '0.1', '.1', '1.', '-1.', '+.5', '1e5', '1E+5', '1e+', '1e-',
              '1e', '1.e3', '.e3', '.', '-', '+', '-.', '--5', '+-5', '-+5', '1-2', '0.00-16054709', '1.2.3', '..5', '1..5', '1e5.5', '1e5e5', '0x10', 'nan',
              'inf', '-inf', 'infinity', '1,5', '1_000', '16#FF', ''):
        yield t
    for _ in range(40000):                              # anything that numbers are made of
        yield ''.join(r.choice('0123456789012345678901234567890....--+eE,xa/(') for _ in range(r.randrange(1, 44)))


def main():
    if sys.argv[1] == '--table':
        sys.stdout.write(table())
        return
    assert open(os.path.join(HERE, '../src/pgb_five.inc')).read() == table(), 'the table of powers is another'
    if hasattr(sys, 'set_int_max_str_digits'):
        sys.set_int_max_str_digits(0)
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    lines = []
    for t in cases(random.Random(seed)):
        n, bits = expected(t)
        lines.append('%d %x %s\n' % (n, bits, t))
    one = struct.unpack('<Q', struct.pack('<d', 0.1))[0]
    assert expected('0.1') == (3, one)
    p = subprocess.run([sys.argv[1]] + sys.argv[3:], input=''.join(lines).encode())
    print('seed %d' % seed)
    sys.exit(p.returncode)


main()
