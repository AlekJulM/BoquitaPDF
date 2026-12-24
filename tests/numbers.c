/* The quick reader of numbers against the plain one, on texts made of what numbers are made of:
 * cc -O2 -Isrc -Iinclude tests/numbers.c build/libboquitapdf.a -lm -lpthread */
#include "pgb_internal.h"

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
    printf("%ld texts, %ld read otherwise\n", turns, bad);
    return bad != 0;
}
