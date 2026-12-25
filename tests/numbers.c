/* The quick reader of numbers and vectorized words against the plain one, on texts made of what numbers are made of:
 * cc -O2 -Isrc -Iinclude tests/numbers.c build/libboquitapdf.a -lm -lpthread */
#include "pgb_internal.h"
#include "pgb_words.h"

#if PGB_WORDS
static long test_words(uint64_t *rp, long batches) {
    static const char *ops[] = { "m", "l", "c", "re", "rg", "RG", "w", "f", "S" };
    long bad = 0;
    uint8_t buf[WORDS_SPAN + 256];
    uint64_t r = *rp;

    /* 1. Escaped paren across a 64-byte string block boundary (with no other delimiters in block 1) must flag odd */
    memset(buf, 'a', 256);
    buf[0] = '(';
    buf[127] = '\\';
    buf[128] = ')';
    buf[129] = ' ';
    buf[130] = '1';
    buf[131] = ' ';
    buf[132] = 'm';
    buf[133] = ' ';
    buf[134] = ')';
    buf[135] = ' ';
    pgb_words tw;
    words_init(&tw, buf);
    words_read(&tw, buf, buf + 256);
    if (tw.n != 0) {
        printf("words escape-across-64B bug: n=%d (expected 0)\n", tw.n);
        bad++;
    }

    /* 2. Random content streams with 1..16-char signed/unsigned/decimal/integer numbers */
    for (long b = 0; b < batches; b++) {
        size_t pos = 0;
        while (pos + 40 < sizeof(buf) - 64) {
            r ^= r << 13; r ^= r >> 7; r ^= r << 17;
            int kind = (int)(r & 7u);
            if (kind == 0) {
                const char *op = ops[(r >> 3) % (sizeof(ops) / sizeof(ops[0]))];
                size_t ol = strlen(op);
                memcpy(buf + pos, op, ol);
                pos += ol;
                buf[pos++] = (r & 16u) ? '\n' : ' ';
            } else {
                int neg = (int)((r >> 4) & 3u); /* 0: none, 1: '-', 2: '+' */
                int ndig = 1 + (int)((r >> 6) % 15u);
                int has_dot = (int)((r >> 10) & 1u);
                int dot_at = has_dot ? (int)((r >> 11) % (unsigned)(ndig + 1)) : -1;
                if (neg == 1) buf[pos++] = '-';
                else if (neg == 2) buf[pos++] = '+';
                for (int d = 0; d < ndig; d++) {
                    if (d == dot_at) buf[pos++] = '.';
                    r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                    buf[pos++] = (uint8_t)('0' + (r % 10u));
                }
                if (dot_at == ndig) buf[pos++] = '.';
                buf[pos++] = ' ';
            }
        }
        buf[pos++] = 'm';
        buf[pos++] = ' ';
        memset(buf + pos, ' ', 64);
        size_t len = pos + 64;

        pgb_words w;
        words_init(&w, buf);
        words_read(&w, buf, buf + len);
        int n_check = w.n > 0 ? w.nums[w.n - 1] : 0;
        for (int i = 0; i < n_check; i++) {
            const uint8_t *s = buf + w.num_at[i];
            double y = 0.0;
            const uint8_t *q = pgb_parse_double_slow(s, buf + len, &y);
            if ((q == s || memcmp(&w.v[i], &y, sizeof(double)) != 0) && bad++ < 5) {
                printf("words mismatch at '%.*s': got %.17g want %.17g\n",
                       (int)(q - s > 0 ? q - s : 16), s, w.v[i], y);
            }
        }
    }
    *rp = r;
    return bad;
}
#endif

int main(int argc, char **argv) {
    static const char k[] = "0123456789012345678901234567890123456789....--+ eE/\n(";
    const long turns = argc > 1 ? atol(argv[1]) : 20000000;
    uint64_t r = 88172645463325252ULL;
    long bad = 0;
    for (long n = 0; n < turns; n++) {
        uint8_t b[48];
        for (int i = 0; i < 48; i++) {
            if (i % 8 == 0) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; }
            b[i] = (uint8_t)k[((r >> (8 * (i % 8))) & 255) % (sizeof(k) - 1)];
        }
        const uint8_t *const end = b + 20 + r % 28;
        double x = 7.0, y = 7.0;
        const uint8_t *const p = pgb_fast_parse_double(b, end, &x), *const q = pgb_parse_double_slow(b, end, &y);
        if ((p != q || memcmp(&x, &y, sizeof(x)) != 0) && bad++ < 5)
            printf("%.*s: %ld bytes, %.17g instead of %ld, %.17g\n", (int)(end - b), b, (long)(p - b), x, (long)(q - b), y);
    }
#if PGB_WORDS
    bad += test_words(&r, turns >= 100000 ? 4000 : 200);
#endif
    printf("%ld texts, %ld read otherwise\n", turns, bad);
    return bad != 0;
}
