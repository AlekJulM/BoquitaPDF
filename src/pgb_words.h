/*
 * BoquitaPDF - the words of a content stream (numbers, operators, names, strings), a couple of kilobytes at a time.
 * First a bit for each byte says what kind it is and from those come where the words start and end; then all the numbers are
 * read in a row, with nothing to decide in between. The general idea is that of "Parsing Gigabytes of JSON per Second"
 * (Langdale and Lemire, 2019).
 */
#ifndef PGB_WORDS_H
#define PGB_WORDS_H

#include "pgb_internal.h"

#if PGB_AVX2 || PGB_ARM64
#define PGB_WORDS 1
#else
#define PGB_WORDS 0
#endif

#if PGB_WORDS

enum { WORDS_SPAN = 2048, WORDS_LEAST = 64 + 32, WORDS_SPARE = 64 };

/* What was read from `from`: `n` words that are no numbers, each with where it starts and ends and how many numbers come before
 * it, and those numbers. A string is a word, and so is a whole array. Nothing here is odd: whoever finds a comment, a dictionary,
 * an escape or anything else that is not plain reads on from there by the bytes */
typedef struct pgb_words {
    const uint8_t *from, *again; /* again: from where it is worth asking for more */
    int n, next, used;           /* used: the numbers before the next one that are already counted */
    uint16_t at[WORDS_SPAN + WORDS_SPARE], end[WORDS_SPAN + WORDS_SPARE], nums[WORDS_SPAN + WORDS_SPARE];
    uint16_t num_at[WORDS_SPAN / 2 + WORDS_SPARE];
    uint64_t num_end[WORDS_SPAN / 64 + 2], num_stop[WORDS_SPAN / 64 + 2]; /* a bit where each ends, and where its point is or else its end */
    double v[WORDS_SPAN / 2 + WORDS_SPARE];
} pgb_words;

/* The kinds, a bit each, as what the two halves of a byte have in common */
enum { KIND_DIGIT = 1, KIND_SIGN = 2, KIND_POINT = 4, KIND_NUMBER = 7, KIND_LETTER = 0x38, KIND_OTHER = 0xC0 };
static const uint8_t k_kind_low[16] = { 0x11, 0x19, 0x39, 0x19, 0x19, 0x19, 0x19, 0x39, 0x59, 0x59, 0x38, 0x0A, 0x08, 0x0A, 0x0C, 0x88 };
static const uint8_t k_kind_high[16] = { 0, 0, 0xE6, 1, 8, 0x10, 8, 0x10, 0, 0, 0, 0, 0, 0, 0, 0 };

typedef struct word_bits { uint64_t blank, number, sign, point, letter, open, close, slash, escape; } word_bits;

#if PGB_ARM64
static PGB_ALWAYS_INLINE uint64_t bits_of(uint8x16_t a, uint8x16_t b, uint8x16_t c, uint8x16_t d) {
    static const uint8_t k_weight[16] = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
    const uint8x16_t w = vld1q_u8(k_weight);
    const uint8x16_t x = vpaddq_u8(vandq_u8(a, w), vandq_u8(b, w)), y = vpaddq_u8(vandq_u8(c, w), vandq_u8(d, w));
    const uint8x16_t z = vpaddq_u8(x, y);
    return vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(z, z)), 0);
}
static PGB_ALWAYS_INLINE uint64x2_t bits_of_pair(uint8x16_t a0, uint8x16_t a1, uint8x16_t a2, uint8x16_t a3,
                                                 uint8x16_t b0, uint8x16_t b1, uint8x16_t b2, uint8x16_t b3) {
    static const uint8_t k_weight[16] = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
    const uint8x16_t w = vld1q_u8(k_weight);
    const uint8x16_t ax = vpaddq_u8(vandq_u8(a0, w), vandq_u8(a1, w));
    const uint8x16_t ay = vpaddq_u8(vandq_u8(a2, w), vandq_u8(a3, w));
    const uint8x16_t bx = vpaddq_u8(vandq_u8(b0, w), vandq_u8(b1, w));
    const uint8x16_t by = vpaddq_u8(vandq_u8(b2, w), vandq_u8(b3, w));
    return vreinterpretq_u64_u8(vpaddq_u8(vpaddq_u8(ax, ay), vpaddq_u8(bx, by)));
}
static PGB_ALWAYS_INLINE void word_kinds(const uint8_t *p, word_bits *b) {
    const uint8x16_t low = vld1q_u8(k_kind_low), high = vld1q_u8(k_kind_high), nib = vdupq_n_u8(15), sp = vdupq_n_u8(' ');
    uint8x16_t v[4], k[4];
    for (int i = 0; i < 4; i++) {
        v[i] = vld1q_u8(p + 16 * i);
        k[i] = vandq_u8(vqtbl1q_u8(low, vandq_u8(v[i], nib)), vqtbl1q_u8(high, vshrq_n_u8(v[i], 4)));
    }
    const uint8x16_t or_k = vorrq_u8(vorrq_u8(k[0], k[1]), vorrq_u8(k[2], k[3]));
    const uint64x2_t o64 = vreinterpretq_u64_u8(or_k);
    uint64_t o = vgetq_lane_u64(o64, 0) | vgetq_lane_u64(o64, 1);
    o |= o >> 32; o |= o >> 16; o |= o >> 8;
    const uint8_t any = (uint8_t)o;
#define BITS(what) ({ const uint8x16_t m_ = vdupq_n_u8(what); bits_of(vtstq_u8(k[0], m_), vtstq_u8(k[1], m_), vtstq_u8(k[2], m_), vtstq_u8(k[3], m_)); })
    const uint8x16_t mn = vdupq_n_u8(KIND_NUMBER);
    const uint64x2_t bn = bits_of_pair(vcleq_u8(v[0], sp), vcleq_u8(v[1], sp), vcleq_u8(v[2], sp), vcleq_u8(v[3], sp),
                                       vtstq_u8(k[0], mn), vtstq_u8(k[1], mn), vtstq_u8(k[2], mn), vtstq_u8(k[3], mn));
    b->blank = vgetq_lane_u64(bn, 0);
    b->number = vgetq_lane_u64(bn, 1);
    if ((any & (KIND_LETTER | KIND_POINT)) == (KIND_LETTER | KIND_POINT)) {
        const uint8x16_t ml = vdupq_n_u8(KIND_LETTER), mp = vdupq_n_u8(KIND_POINT);
        const uint64x2_t lp = bits_of_pair(vtstq_u8(k[0], ml), vtstq_u8(k[1], ml), vtstq_u8(k[2], ml), vtstq_u8(k[3], ml),
                                           vtstq_u8(k[0], mp), vtstq_u8(k[1], mp), vtstq_u8(k[2], mp), vtstq_u8(k[3], mp));
        b->letter = vgetq_lane_u64(lp, 0);
        b->point = vgetq_lane_u64(lp, 1);
    } else {
        b->letter = (any & KIND_LETTER) ? BITS(KIND_LETTER) : 0;
        b->point = (any & KIND_POINT) ? BITS(KIND_POINT) : 0;
    }
    b->sign = PGB_UNLIKELY(any & KIND_SIGN) ? BITS(KIND_SIGN) : 0;
    b->open = b->close = b->slash = b->escape = 0;
    if (PGB_UNLIKELY(any & KIND_OTHER)) {
        const uint8x16_t op = vdupq_n_u8('('), cl = vdupq_n_u8(')'), sl = vdupq_n_u8('/'), es = vdupq_n_u8('\\');
        const uint64x2_t oc = bits_of_pair(vceqq_u8(v[0], op), vceqq_u8(v[1], op), vceqq_u8(v[2], op), vceqq_u8(v[3], op),
                                           vceqq_u8(v[0], cl), vceqq_u8(v[1], cl), vceqq_u8(v[2], cl), vceqq_u8(v[3], cl));
        const uint64x2_t se = bits_of_pair(vceqq_u8(v[0], sl), vceqq_u8(v[1], sl), vceqq_u8(v[2], sl), vceqq_u8(v[3], sl),
                                           vceqq_u8(v[0], es), vceqq_u8(v[1], es), vceqq_u8(v[2], es), vceqq_u8(v[3], es));
        b->open = vgetq_lane_u64(oc, 0);
        b->close = vgetq_lane_u64(oc, 1);
        b->slash = vgetq_lane_u64(se, 0);
        b->escape = vgetq_lane_u64(se, 1);
    }
#undef BITS
}
#else
static PGB_ALWAYS_INLINE uint64_t bits_of(__m256i a, __m256i b) {
    return (uint64_t)(uint32_t)_mm256_movemask_epi8(a) | (uint64_t)(uint32_t)_mm256_movemask_epi8(b) << 32;
}
static PGB_ALWAYS_INLINE void word_kinds(const uint8_t *p, word_bits *b) {
    const __m256i low = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)k_kind_low));
    const __m256i high = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)k_kind_high));
    const __m256i nib = _mm256_set1_epi8(15), sp = _mm256_set1_epi8(' '), zero = _mm256_setzero_si256();
    const __m256i v0 = _mm256_loadu_si256((const __m256i *)p), v1 = _mm256_loadu_si256((const __m256i *)(p + 32));
    const __m256i k0 = _mm256_and_si256(_mm256_shuffle_epi8(low, v0), _mm256_shuffle_epi8(high, _mm256_and_si256(_mm256_srli_epi16(v0, 4), nib)));
    const __m256i k1 = _mm256_and_si256(_mm256_shuffle_epi8(low, v1), _mm256_shuffle_epi8(high, _mm256_and_si256(_mm256_srli_epi16(v1, 4), nib)));
#define BITS(what) ({ const __m256i m_ = _mm256_set1_epi8(what); bits_of(_mm256_sub_epi8(zero, _mm256_and_si256(k0, m_)), _mm256_sub_epi8(zero, _mm256_and_si256(k1, m_))); })
    b->blank = bits_of(_mm256_cmpeq_epi8(_mm256_max_epu8(v0, sp), sp), _mm256_cmpeq_epi8(_mm256_max_epu8(v1, sp), sp));
    b->number = BITS(KIND_NUMBER);
    b->sign = bits_of(_mm256_slli_epi16(k0, 6), _mm256_slli_epi16(k1, 6)); /* the bit of each kind to the top of its byte */
    b->point = bits_of(_mm256_slli_epi16(k0, 5), _mm256_slli_epi16(k1, 5));
    b->letter = BITS(KIND_LETTER);
    b->open = b->close = b->slash = b->escape = 0;
    if (!_mm256_testz_si256(_mm256_or_si256(k0, k1), _mm256_set1_epi8((char)KIND_OTHER))) {
        const __m256i e = _mm256_set1_epi8('\\');
        const __m256i o = _mm256_set1_epi8('('), c = _mm256_set1_epi8(')');
        b->open = bits_of(_mm256_cmpeq_epi8(v0, o), _mm256_cmpeq_epi8(v1, o));
        b->close = bits_of(_mm256_cmpeq_epi8(v0, c), _mm256_cmpeq_epi8(v1, c));
        b->slash = bits_of(k0, k1);
        b->escape = bits_of(_mm256_cmpeq_epi8(v0, e), _mm256_cmpeq_epi8(v1, e));
    }
#undef BITS
}
#endif

/* Where there is a certain byte */
static uint64_t word_byte(const uint8_t *p, uint8_t c) {
#if PGB_ARM64
    const uint8x16_t x = vdupq_n_u8(c);
    return bits_of(vceqq_u8(vld1q_u8(p), x), vceqq_u8(vld1q_u8(p + 16), x), vceqq_u8(vld1q_u8(p + 32), x), vceqq_u8(vld1q_u8(p + 48), x));
#else
    const __m256i x = _mm256_set1_epi8((char)c);
    return bits_of(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)p), x), _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(p + 32)), x));
#endif
}

/* What there is between pairs of marks that do not go one inside another, with the marks. `*in`: whether the block starts inside,
 * and then whether it ends so. `before`: where what comes before is inside. What does not match is added to `odd` */
static PGB_ALWAYS_INLINE uint64_t word_pairs(uint64_t open, uint64_t close, uint64_t *in, uint64_t *before, uint64_t *odd) {
    uint64_t m = open | close;
    for (int s = 1; s < 64; s *= 2) m ^= m << s;
    m ^= *in;
    *before = m << 1 | (*in & 1);
    *in = 0 - (m >> 63);
    *odd |= (open & *before) | (close & ~*before);
    return m | (close & *before);
}

/* The places of the bits, `atleast` of them written whether they are there or not: how many there are is hard to foresee */
static PGB_ALWAYS_INLINE void put_places(uint16_t *out, uint64_t m, unsigned base, int count, int atleast) {
    const uint64_t top = 1ULL << 63;
    int i = 0;
    for (; i < atleast; i++, m &= m - 1) out[i] = (uint16_t)(base + (unsigned)__builtin_ctzll(m | top));
    for (; PGB_UNLIKELY(i < count); i++, m &= m - 1) out[i] = (uint16_t)(base + (unsigned)__builtin_ctzll(m));
}

/* What to multiply by for so many bytes from the point to the end, with the point (0..15 positive, 16..31 negative) */
static const double k_tenths[32] = {
     1e-0,  1e-0,  1e-1,  1e-2,  1e-3,  1e-4,  1e-5,  1e-6,  1e-7,  1e-8,  1e-9,  1e-10,  1e-11,  1e-12,  1e-13,  1e-14,
    -1e-0, -1e-0, -1e-1, -1e-2, -1e-3, -1e-4, -1e-5, -1e-6, -1e-7, -1e-8, -1e-9, -1e-10, -1e-11, -1e-12, -1e-13, -1e-14
};

/* Compile-time shuffle tables [bytes from point to end][length] to right-align digits without runtime init */
#if PGB_ARM64 && defined(__ARM_FEATURE_DOTPROD)
#define PGB_O12(e, n, s) ((uint8_t)((e) == 0 ? ((s) + (n) - 12) : ((s) >= 13 - (e) ? ((s) + (n) - 12) : ((s) + (n) - 13))))
#define PGB_O12_ROW(e, n) { \
    0xFFu, PGB_O12(e, n, 0), PGB_O12(e, n, 1), PGB_O12(e, n, 2), \
    0xFFu, PGB_O12(e, n, 3), PGB_O12(e, n, 4), PGB_O12(e, n, 5), \
    0xFFu, PGB_O12(e, n, 6), PGB_O12(e, n, 7), PGB_O12(e, n, 8), \
    0xFFu, PGB_O12(e, n, 9), PGB_O12(e, n, 10), PGB_O12(e, n, 11) }
#define PGB_O12_PLANE(e) { \
    PGB_O12_ROW(e, 0),  PGB_O12_ROW(e, 1),  PGB_O12_ROW(e, 2),  PGB_O12_ROW(e, 3), \
    PGB_O12_ROW(e, 4),  PGB_O12_ROW(e, 5),  PGB_O12_ROW(e, 6),  PGB_O12_ROW(e, 7), \
    PGB_O12_ROW(e, 8),  PGB_O12_ROW(e, 9),  PGB_O12_ROW(e, 10), PGB_O12_ROW(e, 11), \
    PGB_O12_ROW(e, 12), PGB_O12_ROW(e, 13), PGB_O12_ROW(e, 14), PGB_O12_ROW(e, 15) }
static const uint8_t k_words_order12[16][16][16] = {
    PGB_O12_PLANE(0),  PGB_O12_PLANE(1),  PGB_O12_PLANE(2),  PGB_O12_PLANE(3),
    PGB_O12_PLANE(4),  PGB_O12_PLANE(5),  PGB_O12_PLANE(6),  PGB_O12_PLANE(7),
    PGB_O12_PLANE(8),  PGB_O12_PLANE(9),  PGB_O12_PLANE(10), PGB_O12_PLANE(11),
    PGB_O12_PLANE(12), PGB_O12_PLANE(13), PGB_O12_PLANE(14), PGB_O12_PLANE(15)
};
#undef PGB_O12
#undef PGB_O12_ROW
#undef PGB_O12_PLANE
#else
#define PGB_O16(e, n, i) ((uint8_t)((e) == 0 ? ((i) + (n) - 16) : ((i) >= 17 - (e) ? ((i) + (n) - 16) : ((i) + (n) - 17))))
#define PGB_O16_ROW(e, n) { \
    PGB_O16(e, n, 0),  PGB_O16(e, n, 1),  PGB_O16(e, n, 2),  PGB_O16(e, n, 3), \
    PGB_O16(e, n, 4),  PGB_O16(e, n, 5),  PGB_O16(e, n, 6),  PGB_O16(e, n, 7), \
    PGB_O16(e, n, 8),  PGB_O16(e, n, 9),  PGB_O16(e, n, 10), PGB_O16(e, n, 11), \
    PGB_O16(e, n, 12), PGB_O16(e, n, 13), PGB_O16(e, n, 14), PGB_O16(e, n, 15) }
#define PGB_O16_PLANE(e) { \
    PGB_O16_ROW(e, 0),  PGB_O16_ROW(e, 1),  PGB_O16_ROW(e, 2),  PGB_O16_ROW(e, 3), \
    PGB_O16_ROW(e, 4),  PGB_O16_ROW(e, 5),  PGB_O16_ROW(e, 6),  PGB_O16_ROW(e, 7), \
    PGB_O16_ROW(e, 8),  PGB_O16_ROW(e, 9),  PGB_O16_ROW(e, 10), PGB_O16_ROW(e, 11), \
    PGB_O16_ROW(e, 12), PGB_O16_ROW(e, 13), PGB_O16_ROW(e, 14), PGB_O16_ROW(e, 15) }
static const uint8_t k_words_order[16][16][16] = {
    PGB_O16_PLANE(0),  PGB_O16_PLANE(1),  PGB_O16_PLANE(2),  PGB_O16_PLANE(3),
    PGB_O16_PLANE(4),  PGB_O16_PLANE(5),  PGB_O16_PLANE(6),  PGB_O16_PLANE(7),
    PGB_O16_PLANE(8),  PGB_O16_PLANE(9),  PGB_O16_PLANE(10), PGB_O16_PLANE(11),
    PGB_O16_PLANE(12), PGB_O16_PLANE(13), PGB_O16_PLANE(14), PGB_O16_PLANE(15)
};
#undef PGB_O16
#undef PGB_O16_ROW
#undef PGB_O16_PLANE
#endif

static void words_init(pgb_words *t, const uint8_t *p) {
    t->n = t->next = t->used = 0;
    t->again = p;
}

static PGB_ALWAYS_INLINE unsigned next_bit(const uint64_t *m, unsigned at) {
    uint64_t w;
    memcpy(&w, (const uint8_t *)m + (at >> 3), 8); /* little-endian, like the processors this is for */
    return (unsigned)__builtin_ctzll((w >> (at & 7)) | (1ULL << 63));
}

/* Reads the first n numbers, which are digits with a point or without, and perhaps a sign. Gives how many could be read */
static int words_numbers(pgb_words *t, const uint8_t *end, int n) {
    const uint8_t *const from = t->from;
    const uint16_t *const at = t->num_at;
    const uint64_t *const ends = t->num_end, *const stops = t->num_stop;
    double *const v = t->v;
    unsigned most = 0;
    unsigned max_fast = 15u;
#if PGB_ARM64 && defined(__ARM_FEATURE_DOTPROD)
    static const uint8_t k_w100[16] = { 0, 100, 10, 1, 0, 100, 10, 1, 0, 100, 10, 1, 0, 100, 10, 1 };
    const uint8x16_t zero = vdupq_n_u8('0'), w100 = vld1q_u8(k_w100);
    const uint32x4_t z32 = vdupq_n_u32(0);
    max_fast = 12u;
    t->num_at[n] = t->num_at[n > 0 ? n - 1 : 0]; /* they go in pairs */
    for (int i = 0; i < n; i += 2) {
        const unsigned a = at[i], b = at[i + 1];
        const unsigned la = next_bit(ends, a), ea = la - next_bit(stops, a);
        const unsigned lb = next_bit(ends, b), eb = lb - next_bit(stops, b);
        most |= (la + 3u) | (lb + 3u); /* > 15 iff la > 12 or lb > 12 */
        const uint8x16_t da = vqsubq_u8(vld1q_u8(from + a), zero); /* the sign and the point are left at zero */
        const uint8x16_t db = vqsubq_u8(vld1q_u8(from + b), zero);
        const uint8x16_t ta = vqtbl1q_u8(da, vld1q_u8(k_words_order12[ea & 15][la & 15]));
        const uint8x16_t tb = vqtbl1q_u8(db, vld1q_u8(k_words_order12[eb & 15][lb & 15]));
        const uint32x4_t ua = vdotq_u32(z32, ta, w100), ub = vdotq_u32(z32, tb, w100);
        const uint32x4_t m6 = vmlaq_n_u32(vuzp2q_u32(ua, ub), vuzp1q_u32(ua, ub), 1000u);
        const uint32x2_t hi6 = vuzp1_u32(vget_low_u32(m6), vget_high_u32(m6));
        const uint32x2_t lo6 = vuzp2_u32(vget_low_u32(m6), vget_high_u32(m6));
        const float64x2_t val = vfmaq_n_f64(vcvtq_f64_u64(vmovl_u32(lo6)), vcvtq_f64_u64(vmovl_u32(hi6)), 1e6);
        const unsigned sa = (ea & 15u) | ((unsigned)(from[a] == '-') << 4);
        const unsigned sb = (eb & 15u) | ((unsigned)(from[b] == '-') << 4);
        float64x2_t sc = vld1q_dup_f64(&k_tenths[sa]);
        sc = vld1q_lane_f64(&k_tenths[sb], sc, 1);
        vst1q_f64(v + i, vmulq_f64(val, sc));
    }
#elif PGB_ARM64
    const uint8x16_t zero = vdupq_n_u8('0'), tens = vreinterpretq_u8_u16(vdupq_n_u16(0x010A));
    const uint16x8_t hundreds = vreinterpretq_u16_u32(vdupq_n_u32(0x00010064));
    const uint32x4_t tenk = vreinterpretq_u32_u64(vdupq_n_u64(0x0000000100002710ULL));
    t->num_at[n] = t->num_at[n > 0 ? n - 1 : 0]; /* they go in pairs */
    for (int i = 0; i < n; i += 2) {
        const unsigned a = at[i], b = at[i + 1];
        const unsigned la = next_bit(ends, a), ea = la - next_bit(stops, a);
        const unsigned lb = next_bit(ends, b), eb = lb - next_bit(stops, b);
        most |= la | lb;
        const uint8x16_t da = vqsubq_u8(vld1q_u8(from + a), zero);
        const uint8x16_t db = vqsubq_u8(vld1q_u8(from + b), zero);
        const uint8x16_t ta = vqtbl1q_u8(da, vld1q_u8(k_words_order[ea & 15][la & 15]));
        const uint8x16_t tb = vqtbl1q_u8(db, vld1q_u8(k_words_order[eb & 15][lb & 15]));
        const uint32x4_t t4a = vpaddlq_u16(vmulq_u16(vpaddlq_u8(vmulq_u8(ta, tens)), hundreds));
        const uint32x4_t t4b = vpaddlq_u16(vmulq_u16(vpaddlq_u8(vmulq_u8(tb, tens)), hundreds));
        const uint64x2_t fa64 = vpaddlq_u32(vmulq_u32(t4a, tenk));
        const uint64x2_t fb64 = vpaddlq_u32(vmulq_u32(t4b, tenk));
        const float64x2_t val = vfmaq_n_f64(vcvtq_f64_u64(vtrn2q_u64(fa64, fb64)),
                                            vcvtq_f64_u64(vtrn1q_u64(fa64, fb64)), 1e8);
        const unsigned sa = (ea & 15u) | ((unsigned)(from[a] == '-') << 4);
        const unsigned sb = (eb & 15u) | ((unsigned)(from[b] == '-') << 4);
        float64x2_t sc = vld1q_dup_f64(&k_tenths[sa]);
        sc = vld1q_lane_f64(&k_tenths[sb], sc, 1);
        vst1q_f64(v + i, vmulq_f64(val, sc));
    }
#else
    const __m256i zero = _mm256_set1_epi8('0'), minus = _mm256_set1_epi8('-');
    const __m256i tens = _mm256_set1_epi16(0x010A), hundreds = _mm256_set1_epi32(0x00010064), tenk = _mm256_set1_epi32(0x00012710);
    t->num_at[n] = t->num_at[n > 0 ? n - 1 : 0]; /* they go in pairs */
    for (int i = 0; i < n; i += 2) {
        const unsigned a = at[i], b = at[i + 1];
        const unsigned la = next_bit(ends, a), ea = la - next_bit(stops, a), lb = next_bit(ends, b), eb = lb - next_bit(stops, b);
        most |= la | lb;
        const __m256i s = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(from + a))),
                                                  _mm_loadu_si128((const __m128i *)(from + b)), 1);
        const __m256i o = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)k_words_order[ea & 15][la & 15])),
                                                  _mm_loadu_si128((const __m128i *)k_words_order[eb & 15][lb & 15]), 1);
        __m256i x = _mm256_shuffle_epi8(_mm256_subs_epu8(s, zero), o); /* the sign and the point are left at zero */
        x = _mm256_madd_epi16(_mm256_maddubs_epi16(x, tens), hundreds);
        x = _mm256_madd_epi16(_mm256_packus_epi32(x, x), tenk);
        /* Eight digits in each half: exact, and so is their sum */
        const __m128i lo = _mm256_castsi256_si128(x), hi = _mm256_extracti128_si256(x, 1);
        const __m128i halves = _mm_unpacklo_epi32(lo, hi);
        const __m128d f = _mm_add_pd(_mm_mul_pd(_mm_cvtepi32_pd(halves), _mm_set1_pd(1e8)), _mm_cvtepi32_pd(_mm_unpackhi_epi64(halves, halves)));
        const __m256i neg = _mm256_slli_epi64(_mm256_cmpeq_epi8(s, minus), 63);
        const __m128d sign = _mm_castsi128_pd(_mm_unpacklo_epi64(_mm256_castsi256_si128(neg), _mm256_extracti128_si256(neg, 1)));
        _mm_storeu_pd(v + i, _mm_xor_pd(sign, _mm_mul_pd(f, _mm_loadh_pd(_mm_load_sd(&k_tenths[ea & 15]), &k_tenths[eb & 15]))));
    }
#endif
    if (PGB_UNLIKELY(most > 15u)) { /* some are longer */
        for (int i = 0; i < n; i++) {
            if (next_bit(ends, at[i]) <= max_fast) continue;
            const uint8_t *const p = pgb_fast_parse_double(from + at[i], end, &v[i]);
            const size_t to = (size_t)(p - from);
            if (to <= at[i] || to >= WORDS_SPAN || !(ends[to >> 6] >> (to & 63) & 1)) return i;
        }
    }
    return n;
}

/* Reads words from p on. There have to be WORDS_LEAST bytes. Whether there are any is in t->n */
static void words_read(pgb_words *t, const uint8_t *p, const uint8_t *end) {
    const int blocks = (int)(PGB_MIN((size_t)(end - p) - 32u, (size_t)WORDS_SPAN) / 64u);
    uint64_t in_str = 0, in_array = 0, c_set = 0, c_name = 0, c_tok = 0, c_num = 0, c_op = 0, c_stop = 0, c_sign = 0, c_alone = 0, c_digit = 0;
    int n_at = 0, n_end = 0, n_num = 0;
    const uint8_t *again = p;
    t->from = p;
    t->next = t->used = 0;
    for (int i = 0; i < blocks; i++) {
        word_bits b;
        word_kinds(p + 64 * i, &b);
        uint64_t out = 0, set_at = 0, set_end = c_set, odd = 0; /* out: what is inside strings and arrays */
        c_set = 0;
        if (PGB_UNLIKELY((b.open | b.close | in_str) != 0)) {
            uint64_t before;
            out = word_pairs(b.open, b.close, &in_str, &before, &odd);
            const uint64_t esc = (b.open | b.close | b.slash) ? b.escape : word_byte(p + 64 * i, '\\');
            odd |= esc & out;
            set_at = b.open & ~before;
            c_set = b.close & before;
        }
        uint64_t unknown = ~(b.blank | b.number | b.letter | b.open | b.close | b.slash | out);
        if (PGB_UNLIKELY((unknown | in_array) != 0)) {
            const uint64_t open = word_byte(p + 64 * i, '[') & ~out, close = word_byte(p + 64 * i, ']') & ~out;
            uint64_t before;
            out |= word_pairs(open, close, &in_array, &before, &odd);
            set_at = (set_at & ~before) | (open & ~before);
            c_set = (c_set & ~before) | (close & before);
            unknown &= ~(open | close);
        }
        set_end |= c_set << 1;
        c_set >>= 63;
        odd |= unknown;
        uint64_t num = b.number & ~out, op = b.letter & ~out;
        const uint64_t slash = b.slash & ~out;
        uint64_t name_end = 0;
        if (PGB_UNLIKELY((slash | c_name | c_tok) != 0)) {
            const uint64_t reg = num | op, sum = reg + ((slash << 1 | c_name) & reg), name = reg & ~sum;
            c_name = (slash >> 63) | (sum < reg);
            name_end = ((slash | name) << 1 | c_tok) & ~name;
            c_tok = (slash | name) >> 63;
            num &= ~name;
            op &= ~name;
        }
        const uint64_t after_num = num << 1 | c_num, after_op = op << 1 | c_op;
        c_num = num >> 63;
        c_op = op >> 63;
        odd |= (op & after_num) | (num & after_op);
        uint64_t num_at = num & ~after_num;
        const uint64_t num_end = ~num & after_num, sign = b.sign & num, point = b.point & num;
        /* Each number goes on from its start up to its point or, if it has none, up to its end */
        const uint64_t plain = num & ~point, from = num_at | c_stop, stop = (plain + from) & ~plain;
        c_stop = plain + from < plain;
        const uint64_t digit = plain & ~sign, alone = point & ~(digit << 1 | c_digit);
        odd |= (point & ~stop) | (sign & ~num_at);
        if (PGB_UNLIKELY((sign | alone | c_sign | c_alone) != 0)) {
            odd |= ((sign << 1 | c_sign) & ~(digit | point)) | ((alone << 1 | c_alone) & ~digit);
            c_sign = sign >> 63;
            c_alone = alone >> 63;
        }
        c_digit = digit >> 63;
        t->num_end[i] = num_end;
        t->num_stop[i] = stop;
        uint64_t at = (op & ~after_op) | slash | set_at, at_end = (~op & after_op) | name_end | set_end;
        if (PGB_UNLIKELY(odd != 0)) {
            const uint64_t below = (odd & (0 - odd)) - 1;
            num_at &= below; at &= below; at_end &= below;
        }
        const unsigned base = (unsigned)i * 64u;
        const int cn = __builtin_popcountll(num_at), ca = __builtin_popcountll(at), cx = __builtin_popcountll(at_end);
        put_places(t->num_at + n_num, num_at, base, cn, 8);
        put_places(t->at + n_at, at, base, ca, 4);
        put_places(t->end + n_end, at_end, base, cx, 4);
        for (int k = 0; k < 4 || k < ca; k++, at &= at - 1)
            t->nums[n_at + k] = (uint16_t)(n_num + __builtin_popcountll(num_at & ((at & (0 - at)) - 1)));
        n_num += cn; n_at += ca; n_end += cx;
        again = p + base + 64;
        if (PGB_UNLIKELY(odd != 0)) { again = p + base + __builtin_ctzll(odd) + 1; break; }
    }
    t->n = n_end;
    /* What comes next is read by the bytes up to there, and for longer if that was hardly worth it */
    if (n_end < 6) again += 192;
    else if (again == p + 64 * blocks) again = p + t->end[n_end - 1];
    t->again = again;
    const int n_wanted = n_end > 0 ? t->nums[n_end - 1] : 0, n_read = words_numbers(t, end, n_wanted);
    if (PGB_UNLIKELY(n_read < n_wanted)) {
        while (t->n > 0 && t->nums[t->n - 1] > n_read) t->n--;
        t->again = p + t->num_at[n_read] + 1;
    }
}

/* Where the next word starts, or the first of the numbers before it */
static PGB_ALWAYS_INLINE const uint8_t *words_next_at(const pgb_words *t) {
    return t->from + (t->nums[t->next] > t->used ? t->num_at[t->used] : t->at[t->next]);
}
#endif
#endif
