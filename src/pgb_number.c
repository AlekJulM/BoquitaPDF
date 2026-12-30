/* Decimal numbers into the nearest double, and between two as near, into the even one, however many digits they have.
 * docs/numeros.md proves it, and tests/decimals.py checks it with whole numbers */
#include "pgb_internal.h"

#ifdef __FAST_MATH__
#error "-ffast-math lets a division be a multiplication by an inverse, and numbers would come out as the one next to theirs"
#endif

enum {
    FIVE_LEAST = -342, FIVE_MOST = 308,  /* beyond, with up to 19 digits, all is nothing or more than a double holds */
    FIVE_WHOLE = 27,                     /* up to this power of five, 64 bits hold it */
    LEAD = 19,                           /* so many digits always fit in 64 bits */
    DIGITS = 41 * LEAD,                  /* more than 768, those of the longest number halfway between two doubles */
    LIMBS = 44                           /* the numbers that are compared need 41 */
};

/* The first 64 bits of each power of five, cut and not rounded */
static const uint64_t k_five[FIVE_MOST - FIVE_LEAST + 1] = {
#include "pgb_five.inc"
};

/* The place of the first bit of 5^e */
static inline int five_top(int e) { return (e * 152170) >> 16; }

static inline uint64_t mul_wide(uint64_t a, uint64_t b, uint64_t *high) {
#ifdef __SIZEOF_INT128__
    const unsigned __int128 p = (unsigned __int128)a * b;
    *high = (uint64_t)(p >> 64);
    return (uint64_t)p;
#else
    const uint64_t a0 = (uint32_t)a, a1 = a >> 32, b0 = (uint32_t)b, b1 = b >> 32;
    const uint64_t low = a0 * b0, one = a1 * b0 + (low >> 32), two = a0 * b1 + (uint32_t)one;
    *high = a1 * b1 + (one >> 32) + (two >> 32);
    return (two << 32) | (uint32_t)low;
#endif
}

/* A whole number of any size: n words, the last of them not zero */
typedef struct big { int n; uint64_t d[LIMBS]; } big;

static void big_mul_add(big *x, uint64_t by, uint64_t add) {
    for (int i = 0; i < x->n; i++) {
        uint64_t high, low = mul_wide(x->d[i], by, &high);
        low += add;
        add = high + (low < add);
        x->d[i] = low;
    }
    if (add && x->n < LIMBS) x->d[x->n++] = add;
}

static void big_mul_five(big *x, int e) {
    for (; e > 0; e -= FIVE_WHOLE) {
        const int k = PGB_MIN(e, FIVE_WHOLE);
        big_mul_add(x, k_five[k - FIVE_LEAST] >> (63 - five_top(k)), 0);
    }
}

static void big_shift(big *x, int by) {
    const int words = by / 64, bits = by % 64;
    if (x->n == 0 || x->n + words + 1 > LIMBS) return;
    x->d[x->n] = 0;
    for (int i = x->n; i >= 0; i--) x->d[i + words] = (x->d[i] << bits) | (bits && i ? x->d[i - 1] >> (64 - bits) : 0);
    for (int i = 0; i < words; i++) x->d[i] = 0;
    x->n += words + (x->d[x->n + words] != 0);
}

static int big_compare(const big *x, const big *y) {
    if (x->n != y->n) return x->n < y->n ? -1 : 1;
    for (int i = x->n - 1; i >= 0; i--) if (x->d[i] != y->d[i]) return x->d[i] < y->d[i] ? -1 : 1;
    return 0;
}

/* A number as it is written: lead x 10^e, and the rest of its digits if there are more that are not zero */
typedef struct decimal {
    uint64_t lead;
    int64_t e;
    bool more;
    const uint8_t *from, *to; /* all the digits, perhaps with a point */
} decimal;

/* Whether it is less than b x 2^k, the same or more: -1, 0 or 1. They are known to be near each other */
static int decimal_compare(const decimal *v, uint64_t b, int k) {
    big x = { .n = 1, .d = { v->lead } }, y = { .n = 1, .d = { b } };
    int e = (int)v->e, beyond = 0;
    if (v->more) {
        const uint8_t *p = v->from;
        uint64_t part = 0;
        int n = 0;
        while (*p == '0' || *p == '.') p++;
        x.n = 0;
        for (; p < v->to; p++) {
            if (*p == '.') continue;
            if (n == DIGITS) {
                beyond |= *p != '0';
                if (beyond) break;
                continue;
            }
            part = part * 10u + (uint64_t)(*p - '0');
            if (++n % LEAD == 0) {
                big_mul_add(&x, 10000000000000000000u, part);
                part = 0;
            }
        }
        if (n % LEAD) big_mul_add(&x, (uint64_t)k_pow10[n % LEAD], part);
        e -= n - LEAD;
    }
    big_mul_five(e > 0 ? &x : &y, abs(e));
    big_shift(e > k ? &x : &y, abs(e - k));
    const int c = big_compare(&x, &y);
    return c ? c : beyond;
}

/* The bits of the double nearest to a number that is not zero. One larger than all doubles gives the largest: it is the nearest
 * there is, and an infinity would turn into no number at all wherever it is multiplied by zero */
static uint64_t decimal_nearest(const decimal *v) {
    const uint64_t most = 0x7FEFFFFFFFFFFFFFu;
    if (v->e < FIVE_LEAST) return 0;
    if (v->e > FIVE_MOST) return most;
    /* v is lead x 5^e x 2^e, near high:low x 2^two and never below. What it is above, in units of `high`, is less than `off` */
    const int e = (int)v->e, lz = __builtin_clzll(v->lead);
    uint64_t high;
    const uint64_t low = mul_wide(v->lead << lz, k_five[e - FIVE_LEAST], &high);
    const int two = five_top(e) - 63 + e - lz, top = 126 + (int)(high >> 63);
    const unsigned off = (e < 0 || e > FIVE_WHOLE ? 1u : 0u) + (v->more ? 16u : 0u);
    /* Halves of the last place of the result are 2^half of the product */
    const int half = PGB_MAX(top - 53, -1075 - two);
    if (half > 127) return 0;
    const uint64_t unit = 1ULL << (half - 64), past = high & (unit - 1u);
    uint64_t halves = high >> (half - 64);
    bool above = off || past || low; /* above those halves, or just there */
    if (off && past + off >= unit) {
        const int c = decimal_compare(v, halves + 1u, half + two);
        if (c >= 0) halves++;
        above = c != 0;
    }
    uint64_t bits = (halves >> 1) + ((halves & 1u) && (above || (halves & 2u)));
    if (top + two > -1022) bits += (uint64_t)(top + two + 1022) << 52;
    return PGB_MIN(bits, most);
}

/* The digits from..to, all of them as one whole number, x 10^e. Up to LEAD they are in `lead` */
static __attribute__((noinline)) double decimal_far(const uint8_t *from, const uint8_t *to, int64_t e, bool neg, uint64_t lead) {
    decimal v = { lead, e, false, from, to };
    if (to - from > LEAD) {
        v.lead = 0;
        for (const uint8_t *p = from; p < to; p++) {
            const unsigned d = (unsigned)*p - '0';
            if (d > 9u) continue; /* the point */
            if (v.lead < 1000000000000000000u) {
                v.lead = v.lead * 10u + d;
            } else {
                v.more |= d != 0;
                v.e++;
            }
        }
    }
    const uint64_t bits = (v.lead ? decimal_nearest(&v) : 0) | (uint64_t)neg << 63;
    double x;
    memcpy(&x, &bits, sizeof(x));
    return x;
}

const uint8_t *pgb_parse_double_slow(const uint8_t *p, const uint8_t *end, double *out) {
    const uint8_t *const start = p;
    const bool neg = p < end && *p == '-';
    if (p < end && (*p == '-' || *p == '+')) p++;
    const uint8_t *const from = p;
    uint64_t lead = 0;
    int64_t e = 0;
    unsigned d;
    for (; p < end && (d = (unsigned)*p - '0') < 10u; p++) lead = lead * 10u + d;
    ptrdiff_t digits = p - from, part = 0;
    if (p < end && *p == '.') {
        const uint8_t *const point = ++p;
        for (; p < end && (d = (unsigned)*p - '0') < 10u; p++) lead = lead * 10u + d;
        part = p - point;
        digits += part;
    }
    if (PGB_UNLIKELY(digits == 0)) {
        *out = 0.0;
        return start;
    }
    const uint8_t *const to = p;
    if (PGB_UNLIKELY(p < end && (*p | 32) == 'e')) {
        const uint8_t *q = p + 1;
        const bool less = q < end && *q == '-';
        if (q < end && (*q == '-' || *q == '+')) q++;
        if (q < end && (unsigned)*q - '0' < 10u) {
            /* It stops far beyond what the digits of any file make up for */
            for (; q < end && (d = (unsigned)*q - '0') < 10u; q++) if (e < 100000000000000000) e = e * 10 + d;
            if (less) e = -e;
            p = q;
        }
    }
    const int64_t by = e - part;
    if (PGB_UNLIKELY(digits > LEAD || lead > 1ULL << 53 || by < -22 || by > 22)) {
        *out = decimal_far(from, to, by, neg, lead);
        return p;
    }
    /* Both are exact, so this is rounded only once */
    const double x = (double)(int64_t)lead, y = by < 0 ? x / k_pow10[-by] : x * k_pow10[by];
    *out = neg ? -y : y;
    return p;
}
