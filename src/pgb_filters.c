#include "pgb_internal.h"

/* ============================================================================
 * ISO 32000-1 Stream Filters:
 *   - ASCII85Decode (§7.4.3)
 *   - LZWDecode (§7.4.4)
 *   - CCITTFaxDecode Group 4 / T.6 + 1D T.4 (§7.4.6)
 *   - DCTDecode Baseline JPEG (§7.4.8)
 * All bounds-checked for adversarial/fuzzed streams (zero UB, capped output).
 * ============================================================================ */


/* ============================================================================
 * 1. ASCII85Decode
 * ============================================================================ */
typedef struct a85_piece {
    size_t from, to;        /* of the text */
    size_t digits, zeros;   /* in it, and then before it */
} a85_piece;

typedef struct a85_job {
    const uint8_t *src;
    size_t len, n_out;
    uint8_t *out;
    a85_piece *p;
    atomic_bool bad;
} a85_job;

static void a85_count(int k, int wid, void *v) {
    (void)wid;
    a85_job *const j = (a85_job *)v;
    a85_piece *const p = &j->p[k];
    for (size_t i = p->from; i < p->to;) {
        const size_t stop = PGB_MIN(p->to, i + 128u);
        uint8_t d = 0, z = 0;
        for (; i < stop; i++) {
            d = (uint8_t)(d + ((uint8_t)(j->src[i] - '!') < 85u));
            z = (uint8_t)(z + (j->src[i] == 'z'));
        }
        p->digits += d;
        p->zeros += z;
    }
}

/* The groups that start in the piece; the last one may end in the next */
static void a85_decode(int k, int wid, void *v) {
    (void)wid;
    a85_job *const j = (a85_job *)v;
    const a85_piece *const p = &j->p[k];
    const uint8_t *const s = j->src;
    uint8_t *o = j->out + 4u * (p->zeros + (p->digits + 4u) / 5u);
    size_t i = p->from;
    for (unsigned skip = (unsigned)((5u - p->digits % 5u) % 5u); skip && i < p->to; i++) {
        if ((uint8_t)(s[i] - '!') < 85u) skip--;
        else if (s[i] == 'z') { atomic_store(&j->bad, true); return; }
    }
    while (i < p->to) {
        if (j->len - i >= 5) {
            const uint32_t a = (uint8_t)(s[i] - '!'), b = (uint8_t)(s[i + 1] - '!'), c = (uint8_t)(s[i + 2] - '!'),
                           d = (uint8_t)(s[i + 3] - '!'), e = (uint8_t)(s[i + 4] - '!');
            if ((a < 85u) & (b < 85u) & (c < 85u) & (d < 85u) & (e < 85u)) {
                const uint64_t t = (uint64_t)a * 52200625u + (b * 614125u + c * 7225u + d * 85u + e);
                if (t >> 32) { atomic_store(&j->bad, true); return; }
                o[0] = (uint8_t)(t >> 24); o[1] = (uint8_t)(t >> 16); o[2] = (uint8_t)(t >> 8); o[3] = (uint8_t)t;
                o += 4;
                i += 5;
                continue;
            }
        }
        if (s[i] == 'z') {
            memset(o, 0, 4);
            o += 4;
            i++;
            continue;
        }
        if ((uint8_t)(s[i] - '!') >= 85u) { i++; continue; }
        /* A group with something in between, or cut short by the end */
        uint64_t t = 0;
        int n = 0;
        for (; n < 5 && i < j->len; i++) {
            const uint8_t d = (uint8_t)(s[i] - '!');
            if (d < 85u) { t = t * 85u + d; n++; }
            else if (s[i] == 'z') { atomic_store(&j->bad, true); return; }
        }
        const int have = n;
        uint64_t least = t; /* what it says with nothing after it has to fit; with what stands for the rest, not so */
        for (; n < 5; n++) { t = t * 85u + 84u; least *= 85u; }
        if (least >> 32) { atomic_store(&j->bad, true); return; }
        if (t >> 32) t = 0xFFFFFFFFu;
        for (int b = 0; b < have - 1; b++) *o++ = (uint8_t)(t >> (24 - 8 * b));
    }
}

int pgb_decode_ascii85(const uint8_t *src, size_t len, int nthreads, uint8_t **out_data, size_t *out_len) {
    enum { PIECE = 1 << 20 };
    const uint8_t *const eod = len ? (const uint8_t *)memchr(src, '~', len) : NULL;
    if (eod) len = (size_t)(eod - src);
    const int n = (int)PGB_MIN(len / PIECE + 1u, (size_t)4096);
    a85_job j = { .src = src, .len = len, .p = (a85_piece *)calloc((size_t)n, sizeof(a85_piece)) };
    if (!j.p) return -1;
    for (int k = 0; k < n; k++) {
        j.p[k].from = len / (size_t)n * (size_t)k;
        j.p[k].to = k + 1 < n ? len / (size_t)n * (size_t)(k + 1) : len;
    }
    pgb_parallel_for(n, nthreads, a85_count, &j);
    size_t digits = 0, zeros = 0;
    for (int k = 0; k < n; k++) {
        const size_t d = j.p[k].digits, z = j.p[k].zeros;
        j.p[k].digits = digits;
        j.p[k].zeros = zeros;
        digits += d;
        zeros += z;
    }
    const size_t tail = digits % 5u;
    j.n_out = 4u * (zeros + digits / 5u) + (tail > 1 ? tail - 1u : 0u);
    /* Longer than its text only with many `z` */
    if (j.n_out <= PGB_MAX(len, (size_t)PGB_FILTER_MAX_OUT)) j.out = (uint8_t *)malloc(j.n_out + 16u);
    if (j.out) pgb_parallel_for(n, nthreads, a85_decode, &j);
    free(j.p);
    if (!j.out || atomic_load(&j.bad)) { free(j.out); return -1; }
    *out_data = j.out;
    *out_len = j.n_out;
    return 0;
}

int pgb_decode_asciihex(const uint8_t *src, size_t len, uint8_t **out_data, size_t *out_len) {
    uint8_t *out = (uint8_t *)malloc(len / 2u + 16u);
    if (!out) return -1;
    size_t o = 0;
    int hi = -1;
    for (size_t i = 0; i < len && src[i] != '>'; i++) {
        const uint8_t c = src[i], l = (uint8_t)(c | 32u);
        const int d = c >= '0' && c <= '9' ? c - '0' : l >= 'a' && l <= 'f' ? l - 'a' + 10 : -1;
        if (d < 0) {
            if (c <= ' ') continue;
            break; /* which digits go together past a wrong one can not be told */
        }
        if (hi < 0) hi = d;
        else { out[o++] = (uint8_t)(hi << 4 | d); hi = -1; }
    }
    if (hi >= 0) out[o++] = (uint8_t)(hi << 4);
    *out_data = out;
    *out_len = o;
    return 0;
}

/* ============================================================================
 * 2. LZWDecode (MSB-first 9..12-bit, EarlyChange=1 default)
 * ============================================================================ */
int pgb_decode_lzw(const uint8_t *src, size_t len, int early_change,
                   uint8_t **out_data, size_t *out_len) {
    if (early_change != 0) early_change = 1;
    size_t cap = len * 4u + 256u;
    if (cap < 4096u) cap = 4096u;
    if (cap > PGB_FILTER_MAX_OUT) cap = PGB_FILTER_MAX_OUT;
    uint8_t *out = (uint8_t *)malloc(cap);
    if (!out) return -1;
    size_t o = 0;

    int16_t prefix[4096];
    uint8_t suffix[4096];
    uint8_t stack[4096];
    for (int i = 0; i < 256; i++) {
        prefix[i] = -1;
        suffix[i] = (uint8_t)i;
    }

    int next_code = 258;
    int code_bits = 9;
    int prev_code = -1;
    uint8_t prev_first = 0;

    uint64_t bitbuf = 0;
    int nbits = 0;
    size_t pos = 0;

    for (;;) {
        while (nbits < code_bits && pos < len) {
            bitbuf = (bitbuf << 8) | src[pos++];
            nbits += 8;
        }
        if (nbits < code_bits) break;
        nbits -= code_bits;
        int code = (int)((bitbuf >> nbits) & ((1u << code_bits) - 1u));

        if (code == 257) break; /* EOD */
        if (code == 256) {      /* CLEAR */
            next_code = 258;
            code_bits = 9;
            prev_code = -1;
            continue;
        }
        if (code > next_code || code >= 4096) {
            break; /* corrupted code */
        }

        int sp = 0;
        int cur = code;
        if (cur == next_code) {
            if (prev_code < 0) break;
            stack[sp++] = prev_first;
            cur = prev_code;
        }
        while (cur >= 256 && sp < 4095) {
            stack[sp++] = suffix[cur];
            cur = prefix[cur];
            if (cur < 0) break;
        }
        if (cur >= 0 && cur < 256) {
            prev_first = (uint8_t)cur;
            stack[sp++] = prev_first;
        } else {
            break;
        }

        if (o + (size_t)sp > cap) {
            if (o + (size_t)sp > PGB_FILTER_MAX_OUT) { free(out); return -1; }
            size_t ncap = cap * 2u;
            while (ncap < o + (size_t)sp + 256u) ncap *= 2u;
            if (ncap > PGB_FILTER_MAX_OUT) ncap = PGB_FILTER_MAX_OUT;
            uint8_t *nb = (uint8_t *)realloc(out, ncap);
            if (!nb) { free(out); return -1; }
            out = nb; cap = ncap;
        }
        for (int k = sp - 1; k >= 0; k--) out[o++] = stack[k];

        if (prev_code >= 0 && next_code < 4096) {
            prefix[next_code] = (int16_t)prev_code;
            suffix[next_code] = prev_first;
            next_code++;
            if (next_code + early_change == (1 << code_bits) && code_bits < 12) {
                code_bits++;
            }
        }
        prev_code = code;
    }

    *out_data = out;
    *out_len = o;
    return 0;
}

/* ============================================================================
 * 4. DCTDecode (Pure-C11 Baseline & Progressive JPEG: fast Huffman, 8x8/4x4/2x2 IDCT, parallel MCU rows)
 * ============================================================================ */
static const uint8_t k_jpeg_zz[64] = {
     0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63
};

/* Where each coefficient goes when only the first 4x4 or 2x2 are of use, or 255 */
#define X 255
static const uint8_t k_jpeg_zz4[64] = {
     0,  1,  4,  8,  5,  2,  3,  6,  9, 12,  X, 13, 10,  7,  X,  X,
     X, 11, 14,  X,  X,  X,  X,  X, 15,  X,  X,  X,  X,  X,  X,  X,
     X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,
     X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X
};
static const uint8_t k_jpeg_zz2[64] = {
     0,  1,  2,  X,  3,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,
     X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,
     X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,
     X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X,  X
};
#undef X

enum { JPEG_FAST_BITS = 10, JPEG_FAST_SZ = 1 << JPEG_FAST_BITS };

typedef struct jpeg_huff {
    int32_t maxcode[18];
    int32_t valoffset[18];
    uint8_t huffval[256];
    uint8_t fast_sym[JPEG_FAST_SZ];
    uint8_t fast_len[JPEG_FAST_SZ];
    /* For AC: bits taken in 0-4, run in 8-11, size in 12-15 and, with JPEG_FAST_VALUE, the value in 16-31, its bits counted */
    uint32_t fast[JPEG_FAST_SZ];
    int total;
    bool valid;
} jpeg_huff;
#define JPEG_FAST_VALUE 32u

typedef struct jpeg_comp {
    int id, hsamp, vsamp, qt_id;
    int dc_id, ac_id;
    int dc_pred;
} jpeg_comp;

typedef struct jpeg_bitr {
    const uint8_t *p;
    const uint8_t *end;
    uint64_t buf;
    int bits;
    bool hit_marker;
} jpeg_bitr;

/* Leaves at least 32 bits, unless a marker or the end is closer */
static inline void jpeg_refill(jpeg_bitr *br) {
    while (br->bits <= 32 && br->end - br->p >= 4 && !br->hit_marker) {
        uint32_t w = ((uint32_t)br->p[0] << 24) | ((uint32_t)br->p[1] << 16) |
                     ((uint32_t)br->p[2] << 8)  | (uint32_t)br->p[3];
        uint32_t inv = ~w;
        if (((inv - 0x01010101u) & ~inv & 0x80808080u) != 0u) break; /* some byte is 0xFF */
        br->buf = (br->buf << 32) | (uint64_t)w;
        br->bits += 32;
        br->p += 4;
    }
    while (br->bits <= 32 && br->p < br->end && !br->hit_marker) {
        uint8_t b = *br->p++;
        if (b == 0xFF) {
            if (br->p >= br->end) { br->hit_marker = true; break; }
            uint8_t b2 = *br->p++;
            if (b2 == 0x00) {
                /* Byte-stuffed 0xFF literal */
            } else {
                /* Real marker -> rewind so caller sees it */
                br->p -= 2;
                br->hit_marker = true;
                break;
            }
        }
        br->buf = (br->buf << 8) | (uint64_t)b;
        br->bits += 8;
    }
}

static inline int jpeg_get_bits(jpeg_bitr *br, int n) {
    if (n <= 0 || n > 16) return 0;
    if (br->bits < n) jpeg_refill(br);
    if (br->bits < n) return 0;
    br->bits -= n;
    return (int)((br->buf >> br->bits) & ((1ULL << n) - 1ULL));
}

static inline void jpeg_skip_bits(jpeg_bitr *br, int n) {
    if (n <= 0 || n > 16) return;
    if (br->bits < n) jpeg_refill(br);
    if (br->bits >= n) br->bits -= n;
    else br->bits = 0;
}

static inline int jpeg_decode_huff(jpeg_bitr *br, const jpeg_huff *h) {
    if (!h->valid) return -1;
    if (br->bits < 16) jpeg_refill(br);
    if (PGB_LIKELY(br->bits >= JPEG_FAST_BITS)) {
        uint32_t peek = (uint32_t)(br->buf >> (br->bits - JPEG_FAST_BITS)) & (JPEG_FAST_SZ - 1u);
        uint8_t l = h->fast_len[peek];
        if (PGB_LIKELY(l != 0)) {
            br->bits -= l;
            return h->fast_sym[peek];
        }
    }
    int code = 0;
    for (int l = 1; l <= 16; l++) {
        if (br->bits < 1) {
            jpeg_refill(br);
            if (br->bits < 1) return -1;
        }
        br->bits--;
        code = (code << 1) | (int)((br->buf >> br->bits) & 1ULL);
        if (code <= h->maxcode[l]) {
            int idx = code - h->valoffset[l];
            if (idx >= 0 && idx < h->total) return h->huffval[idx];
            return -1;
        }
    }
    return -1;
}

static inline int jpeg_extend(int v, int bits) {
    if (bits <= 0 || bits > 15) return 0;
    int vt = 1 << (bits - 1);
    if (v < vt) v += -(1 << bits) + 1;
    return v;
}

static inline uint8_t jpeg_f2u8(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 255.0f) return 255u;
    return (uint8_t)(int)v;
}

/* Exact cosine constants cos(k * pi / 16) for fast separable 8x8, 4x4, and 2x2 IDCTs. */
#define JPEG_C1 0.9807852804f
#define JPEG_C2 0.9238795325f
#define JPEG_C3 0.8314696123f
#define JPEG_C4 0.7071067812f
#define JPEG_C5 0.5555702330f
#define JPEG_C6 0.3826834324f
#define JPEG_C7 0.1950903220f
#define JPEG_W2_1 0.6407288619f /* 0.25 * (C1 + C3 + C5 + C7) */

#if PGB_ARM64 || defined(__SSE2__)
#if PGB_ARM64
typedef float32x4_t jf4;
typedef int16x8_t js8;
#define JF_SET(x) vdupq_n_f32(x)
#define JF_ADD vaddq_f32
#define JF_SUB vsubq_f32
#define JF_MUL vmulq_f32
#define JF_LOAD vld1q_f32
#define JS_LOAD vld1q_s16
#define JS_OR vorrq_s16
#define JF_OF_LO(s) vcvtq_f32_s32(vmovl_s16(vget_low_s16(s)))
#define JF_OF_HI(s) vcvtq_f32_s32(vmovl_high_s16(s))
#define JF_BYTES(dst, a, b) vst1_u8(dst, vqmovun_s16(vcombine_s16(vqmovn_s32(vcvtq_s32_f32(a)), vqmovn_s32(vcvtq_s32_f32(b)))))
#define JF_TURN(a, b, c, d) do { \
        const float32x4x2_t p_ = vtrnq_f32(a, b), q_ = vtrnq_f32(c, d); \
        a = vcombine_f32(vget_low_f32(p_.val[0]), vget_low_f32(q_.val[0])); b = vcombine_f32(vget_low_f32(p_.val[1]), vget_low_f32(q_.val[1])); \
        c = vcombine_f32(vget_high_f32(p_.val[0]), vget_high_f32(q_.val[0])); d = vcombine_f32(vget_high_f32(p_.val[1]), vget_high_f32(q_.val[1])); } while (0)
static inline bool js_zero(js8 v) { return vmaxvq_u16(vreinterpretq_u16_s16(v)) == 0; }
static inline void js_turn(js8 r[8]) {
    js8 a[8], b[8];
    for (int i = 0; i < 4; i++) { a[i * 2] = vzip1q_s16(r[i], r[i + 4]); a[i * 2 + 1] = vzip2q_s16(r[i], r[i + 4]); }
    for (int i = 0; i < 4; i++) { b[i * 2] = vzip1q_s16(a[i], a[i + 4]); b[i * 2 + 1] = vzip2q_s16(a[i], a[i + 4]); }
    for (int i = 0; i < 4; i++) { r[i * 2] = vzip1q_s16(b[i], b[i + 4]); r[i * 2 + 1] = vzip2q_s16(b[i], b[i + 4]); }
}
#else
typedef __m128 jf4;
typedef __m128i js8;
#define JF_SET _mm_set1_ps
#define JF_ADD _mm_add_ps
#define JF_SUB _mm_sub_ps
#define JF_MUL _mm_mul_ps
#define JF_LOAD _mm_loadu_ps
#define JS_LOAD(p) _mm_loadu_si128((const __m128i *)(p))
#define JS_OR _mm_or_si128
#define JF_OF_LO(s) _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(s, s), 16))
#define JF_OF_HI(s) _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(s, s), 16))
#define JF_BYTES(dst, a, b) do { const __m128i w_ = _mm_packs_epi32(_mm_cvttps_epi32(a), _mm_cvttps_epi32(b)); \
        _mm_storel_epi64((__m128i *)(dst), _mm_packus_epi16(w_, w_)); } while (0)
#define JF_TURN(a, b, c, d) _MM_TRANSPOSE4_PS(a, b, c, d)
static inline bool js_zero(js8 v) { return _mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_setzero_si128())) == 0xffff; }
static inline void js_turn(js8 r[8]) {
    js8 a[8], b[8];
    for (int i = 0; i < 4; i++) { a[i * 2] = _mm_unpacklo_epi16(r[i], r[i + 4]); a[i * 2 + 1] = _mm_unpackhi_epi16(r[i], r[i + 4]); }
    for (int i = 0; i < 4; i++) { b[i * 2] = _mm_unpacklo_epi16(a[i], a[i + 4]); b[i * 2 + 1] = _mm_unpackhi_epi16(a[i], a[i + 4]); }
    for (int i = 0; i < 4; i++) { r[i * 2] = _mm_unpacklo_epi16(b[i], b[i + 4]); r[i * 2 + 1] = _mm_unpackhi_epi16(b[i], b[i + 4]); }
}
#endif
#define JF_K(x, k) JF_MUL(x, JF_SET(k))

/* One pass over four lines at once. `half`: the last four coefficients are zero */
static PGB_ALWAYS_INLINE void jpeg_pass8(const jf4 f[8], jf4 t[8], bool half) {
    jf4 a0, a1, b0, b1, o0, o1, o2, o3;
    if (half) {
        a0 = a1 = JF_K(f[0], JPEG_C4);
        b0 = JF_K(f[2], JPEG_C2);
        b1 = JF_K(f[2], JPEG_C6);
        o0 = JF_ADD(JF_K(f[1], JPEG_C1), JF_K(f[3], JPEG_C3));
        o1 = JF_SUB(JF_K(f[1], JPEG_C3), JF_K(f[3], JPEG_C7));
        o2 = JF_SUB(JF_K(f[1], JPEG_C5), JF_K(f[3], JPEG_C1));
        o3 = JF_SUB(JF_K(f[1], JPEG_C7), JF_K(f[3], JPEG_C5));
    } else {
        a0 = JF_K(JF_ADD(f[0], f[4]), JPEG_C4);
        a1 = JF_K(JF_SUB(f[0], f[4]), JPEG_C4);
        b0 = JF_ADD(JF_K(f[2], JPEG_C2), JF_K(f[6], JPEG_C6));
        b1 = JF_SUB(JF_K(f[2], JPEG_C6), JF_K(f[6], JPEG_C2));
        o0 = JF_ADD(JF_ADD(JF_ADD(JF_K(f[1], JPEG_C1), JF_K(f[3], JPEG_C3)), JF_K(f[5], JPEG_C5)), JF_K(f[7], JPEG_C7));
        o1 = JF_SUB(JF_SUB(JF_SUB(JF_K(f[1], JPEG_C3), JF_K(f[3], JPEG_C7)), JF_K(f[5], JPEG_C1)), JF_K(f[7], JPEG_C5));
        o2 = JF_ADD(JF_ADD(JF_SUB(JF_K(f[1], JPEG_C5), JF_K(f[3], JPEG_C1)), JF_K(f[5], JPEG_C7)), JF_K(f[7], JPEG_C3));
        o3 = JF_SUB(JF_ADD(JF_SUB(JF_K(f[1], JPEG_C7), JF_K(f[3], JPEG_C5)), JF_K(f[5], JPEG_C3)), JF_K(f[7], JPEG_C1));
    }
    const jf4 e0 = JF_ADD(a0, b0), e1 = JF_ADD(a1, b1), e2 = JF_SUB(a1, b1), e3 = JF_SUB(a0, b0);
    t[0] = JF_ADD(e0, o0); t[7] = JF_SUB(e0, o0);
    t[1] = JF_ADD(e1, o1); t[6] = JF_SUB(e1, o1);
    t[2] = JF_ADD(e2, o2); t[5] = JF_SUB(e2, o2);
    t[3] = JF_ADD(e3, o3); t[4] = JF_SUB(e3, o3);
}

/* qf: the quantization table, turned */
static void jpeg_idct8x8(const int16_t raw[64], const float qf[64], uint8_t *out, size_t stride) {
    js8 r[8];
    for (int i = 0; i < 8; i++) r[i] = JS_LOAD(raw + i * 8);
    const js8 low = JS_OR(JS_OR(r[4], r[5]), JS_OR(r[6], r[7]));
    const bool top_only = js_zero(low);
    js_turn(r);
    const bool left_only = js_zero(JS_OR(JS_OR(r[4], r[5]), JS_OR(r[6], r[7])));
    if (top_only && left_only && (raw[1] | raw[2] | raw[3]) == 0 && js_zero(JS_OR(JS_OR(r[1], r[2]), r[3])) && (raw[8] | raw[16] | raw[24]) == 0) {
        const uint8_t v = jpeg_f2u8(0.125f * ((float)raw[0] * qf[0]) + 128.5f);
        for (int y = 0; y < 8; y++) memset(out + (size_t)y * stride, v, 8);
        return;
    }
    jf4 f[8], t[2][8], u[2][8];
    for (int h = 0; h < 2; h++) {
        if (h && top_only) {
            for (int i = 0; i < 8; i++) t[1][i] = JF_SET(0.0f);
            break;
        }
        for (int i = 0; i < (left_only ? 4 : 8); i++) f[i] = JF_MUL(h ? JF_OF_HI(r[i]) : JF_OF_LO(r[i]), JF_LOAD(qf + i * 8 + h * 4));
        if (left_only) jpeg_pass8(f, t[h], true);
        else jpeg_pass8(f, t[h], false);
        JF_TURN(t[h][0], t[h][1], t[h][2], t[h][3]);
        JF_TURN(t[h][4], t[h][5], t[h][6], t[h][7]);
    }
    for (int x = 0; x < 2; x++) {
        for (int i = 0; i < 4; i++) {
            f[i] = t[0][x * 4 + i];
            f[i + 4] = t[1][x * 4 + i];
        }
        if (top_only) jpeg_pass8(f, u[x], true);
        else jpeg_pass8(f, u[x], false);
    }
    const jf4 k = JF_SET(0.25f), mid = JF_SET(128.5f);
    for (int y = 0; y < 8; y++) JF_BYTES(out + (size_t)y * stride, JF_ADD(JF_MUL(u[0][y], k), mid), JF_ADD(JF_MUL(u[1][y], k), mid));
}

static PGB_ALWAYS_INLINE void jpeg_pass4(jf4 f[4]) {
    const jf4 a = JF_K(f[2], JPEG_C4), e0 = JF_ADD(f[0], a), e1 = JF_SUB(f[0], a);
    const jf4 o0 = JF_ADD(JF_K(f[1], JPEG_C2), JF_K(f[3], JPEG_C6)), o1 = JF_SUB(JF_K(f[1], JPEG_C6), JF_K(f[3], JPEG_C2));
    f[0] = JF_ADD(e0, o0); f[1] = JF_ADD(e1, o1); f[2] = JF_SUB(e1, o1); f[3] = JF_SUB(e0, o0);
}

/* Exact 2x2 box-averaged 4x4 IDCT using top-left 4x4 DCT coefficients and pre-scaled q4. */
static void jpeg_idct4x4(const int16_t raw[16], const float q4[16], uint8_t *out, size_t stride) {
    const js8 r0 = JS_LOAD(raw), r1 = JS_LOAD(raw + 8);
    jf4 f[4] = { JF_MUL(JF_OF_LO(r0), JF_LOAD(q4)), JF_MUL(JF_OF_HI(r0), JF_LOAD(q4 + 4)),
                 JF_MUL(JF_OF_LO(r1), JF_LOAD(q4 + 8)), JF_MUL(JF_OF_HI(r1), JF_LOAD(q4 + 12)) };
    JF_TURN(f[0], f[1], f[2], f[3]);
    jpeg_pass4(f);
    JF_TURN(f[0], f[1], f[2], f[3]);
    jpeg_pass4(f);
    const jf4 mid = JF_SET(128.5f);
    for (int y = 0; y < 4; y += 2) {
        uint8_t two[8];
        JF_BYTES(two, JF_ADD(f[y], mid), JF_ADD(f[y + 1], mid));
        memcpy(out + (size_t)y * stride, two, 4);
        memcpy(out + (size_t)(y + 1) * stride, two + 4, 4);
    }
}
#else
static void jpeg_idct8x8(const int16_t raw[64], const float qf[64], uint8_t *out, size_t stride) {
    float t[64];
    for (int v = 0; v < 8; v++) {
        float f[8];
        for (int u = 0; u < 8; u++) f[u] = (float)raw[v * 8 + u] * qf[u * 8 + v];
        const float a0 = JPEG_C4 * (f[0] + f[4]), a1 = JPEG_C4 * (f[0] - f[4]);
        const float b0 = JPEG_C2 * f[2] + JPEG_C6 * f[6], b1 = JPEG_C6 * f[2] - JPEG_C2 * f[6];
        const float e[4] = { a0 + b0, a1 + b1, a1 - b1, a0 - b0 };
        const float o[4] = { JPEG_C1 * f[1] + JPEG_C3 * f[3] + JPEG_C5 * f[5] + JPEG_C7 * f[7],
                             JPEG_C3 * f[1] - JPEG_C7 * f[3] - JPEG_C1 * f[5] - JPEG_C5 * f[7],
                             JPEG_C5 * f[1] - JPEG_C1 * f[3] + JPEG_C7 * f[5] + JPEG_C3 * f[7],
                             JPEG_C7 * f[1] - JPEG_C5 * f[3] + JPEG_C3 * f[5] - JPEG_C1 * f[7] };
        for (int k = 0; k < 4; k++) { t[v * 8 + k] = e[k] + o[k]; t[v * 8 + 7 - k] = e[k] - o[k]; }
    }
    for (int x = 0; x < 8; x++) {
        const float *f = t + x;
        const float a0 = JPEG_C4 * (f[0] + f[32]), a1 = JPEG_C4 * (f[0] - f[32]);
        const float b0 = JPEG_C2 * f[16] + JPEG_C6 * f[48], b1 = JPEG_C6 * f[16] - JPEG_C2 * f[48];
        const float e[4] = { a0 + b0, a1 + b1, a1 - b1, a0 - b0 };
        const float o[4] = { JPEG_C1 * f[8] + JPEG_C3 * f[24] + JPEG_C5 * f[40] + JPEG_C7 * f[56],
                             JPEG_C3 * f[8] - JPEG_C7 * f[24] - JPEG_C1 * f[40] - JPEG_C5 * f[56],
                             JPEG_C5 * f[8] - JPEG_C1 * f[24] + JPEG_C7 * f[40] + JPEG_C3 * f[56],
                             JPEG_C7 * f[8] - JPEG_C5 * f[24] + JPEG_C3 * f[40] - JPEG_C1 * f[56] };
        for (int k = 0; k < 4; k++) {
            out[(size_t)k * stride + (size_t)x] = jpeg_f2u8(0.25f * (e[k] + o[k]) + 128.5f);
            out[(size_t)(7 - k) * stride + (size_t)x] = jpeg_f2u8(0.25f * (e[k] - o[k]) + 128.5f);
        }
    }
}

/* Exact 2x2 box-averaged 4x4 IDCT using top-left 4x4 DCT coefficients and pre-scaled q4. */
static void jpeg_idct4x4(const int16_t raw[16], const float q4[16], uint8_t *out, size_t stride) {
    float t[16];
    for (int v = 0; v < 4; v++) {
        float f[4];
        for (int u = 0; u < 4; u++) f[u] = (float)raw[v * 4 + u] * q4[v * 4 + u];
        const float e0 = f[0] + JPEG_C4 * f[2], e1 = f[0] - JPEG_C4 * f[2];
        const float o0 = JPEG_C2 * f[1] + JPEG_C6 * f[3], o1 = JPEG_C6 * f[1] - JPEG_C2 * f[3];
        t[v * 4 + 0] = e0 + o0; t[v * 4 + 1] = e1 + o1; t[v * 4 + 2] = e1 - o1; t[v * 4 + 3] = e0 - o0;
    }
    for (int x = 0; x < 4; x++) {
        const float *f = t + x;
        const float e0 = f[0] + JPEG_C4 * f[8], e1 = f[0] - JPEG_C4 * f[8];
        const float o0 = JPEG_C2 * f[4] + JPEG_C6 * f[12], o1 = JPEG_C6 * f[4] - JPEG_C2 * f[12];
        const float r[4] = { e0 + o0, e1 + o1, e1 - o1, e0 - o0 };
        for (int y = 0; y < 4; y++) out[(size_t)y * stride + (size_t)x] = jpeg_f2u8(r[y] + 128.5f);
    }
}
#endif

/* Exact 4x4 box-averaged 2x2 IDCT using top-left 2x2 DCT coefficients and pre-scaled q2. */
static void jpeg_idct2x2(const int16_t raw[4], const float q2[4], uint8_t *out, size_t stride) {
    float f00 = (float)raw[0] * q2[0];
    float f01 = (float)raw[1] * q2[1];
    float f10 = (float)raw[2] * q2[2];
    float f11 = (float)raw[3] * q2[3];
    float r00 = f00 + f01, r01 = f00 - f01;
    float r10 = f10 + f11, r11 = f10 - f11;
    out[0] = jpeg_f2u8((r00 + r10) + 128.5f);
    out[1] = jpeg_f2u8((r01 + r11) + 128.5f);
    out[stride] = jpeg_f2u8((r00 - r10) + 128.5f);
    out[stride + 1] = jpeg_f2u8((r01 - r11) + 128.5f);
}

static void jpeg_handle_restart(jpeg_bitr *br, jpeg_comp *comps, int ncomp, int *eobrun) {
    if (!br->hit_marker) {
        while (br->p < br->end) {
            if (br->p[0] == 0xFF) {
                if (br->p + 1 < br->end && br->p[1] == 0x00) { br->p += 2; continue; }
                break;
            }
            br->p++;
        }
    }
    br->bits = 0;
    br->buf = 0;
    br->hit_marker = false;
    while (br->p + 1 < br->end && br->p[0] == 0xFF && br->p[1] == 0xFF) br->p++;
    if (br->p + 2 <= br->end && br->p[0] == 0xFF && br->p[1] >= 0xD0 && br->p[1] <= 0xD7) {
        br->p += 2;
    }
    for (int c = 0; c < ncomp; c++) comps[c].dc_pred = 0;
    *eobrun = 0;
}

static inline int16_t jpeg_clamp_i16(int32_t v) {
    if (v < -32768) return -32768;
    if (v > 32767) return 32767;
    return (int16_t)v;
}

static bool jpeg_prog_dc_first(jpeg_bitr *br, const jpeg_huff *dch,
                               int *dc_pred, int Al, int16_t *blk) {
    int dc_cat = jpeg_decode_huff(br, dch);
    if (dc_cat < 0 || dc_cat > 15) return false;
    int dc_diff = dc_cat ? jpeg_extend(jpeg_get_bits(br, dc_cat), dc_cat) : 0;
    *dc_pred += dc_diff;
    blk[0] = jpeg_clamp_i16((int32_t)(*dc_pred) * (1 << Al));
    return true;
}

static bool jpeg_prog_dc_refine(jpeg_bitr *br, int Al, int16_t *blk) {
    jpeg_refill(br);
    if (br->bits < 1) return false;
    br->bits--;
    uint32_t bit = (br->buf >> br->bits) & 1u;
    if (bit) {
        blk[0] = (int16_t)((uint16_t)blk[0] | (uint16_t)(1u << Al));
    }
    return true;
}

static bool jpeg_prog_ac_first(jpeg_bitr *br, const jpeg_huff *ach,
                               int Ss, int Se, int Al, int *eobrun, int16_t *blk) {
    if (*eobrun > 0) {
        (*eobrun)--;
        return true;
    }
    int32_t p1 = 1 << Al;
    for (int k = Ss; k <= Se; ) {
        int rs = jpeg_decode_huff(br, ach);
        if (rs < 0) return false;
        int r = rs >> 4;
        int s = rs & 15;
        if (s == 0) {
            if (r == 15) {
                k += 16; /* ZRL */
            } else {
                int run = (1 << r) + (r ? jpeg_get_bits(br, r) : 0);
                *eobrun = run - 1;
                break;
            }
        } else {
            k += r;
            if (k > Se) break;
            int v = jpeg_extend(jpeg_get_bits(br, s), s);
            blk[k_jpeg_zz[k]] = jpeg_clamp_i16((int32_t)v * p1);
            k++;
        }
    }
    return true;
}

static bool jpeg_prog_ac_refine(jpeg_bitr *br, const jpeg_huff *ach,
                                int Ss, int Se, int Al, int *eobrun, int16_t *blk) {
    int32_t p1 = 1 << Al;
    int32_t m1 = -p1;
    int k = Ss;
    if (*eobrun == 0) {
        while (k <= Se) {
            int rs = jpeg_decode_huff(br, ach);
            if (rs < 0) return false;
            int r = rs >> 4;
            int s = rs & 15;
            int32_t new_val = 0;
            if (s != 0) {
                int sign_bit = jpeg_get_bits(br, 1);
                new_val = sign_bit ? p1 : m1;
            } else if (r != 15) {
                *eobrun = (1 << r) + (r ? jpeg_get_bits(br, r) : 0);
                break;
            }
            while (k <= Se) {
                int16_t *cp = &blk[k_jpeg_zz[k]];
                if (*cp != 0) {
                    if (jpeg_get_bits(br, 1)) {
                        int32_t mag = (*cp > 0) ? (int32_t)(*cp) : -(int32_t)(*cp);
                        if ((mag & p1) == 0) {
                            *cp = jpeg_clamp_i16((int32_t)(*cp) + ((*cp > 0) ? p1 : m1));
                        }
                    }
                } else {
                    if (r == 0) {
                        if (new_val != 0) *cp = (int16_t)new_val;
                        k++;
                        break;
                    }
                    r--;
                }
                k++;
            }
        }
    }
    if (*eobrun > 0) {
        while (k <= Se) {
            int16_t *cp = &blk[k_jpeg_zz[k]];
            if (*cp != 0) {
                if (jpeg_get_bits(br, 1)) {
                    int32_t mag = (*cp > 0) ? (int32_t)(*cp) : -(int32_t)(*cp);
                    if ((mag & p1) == 0) {
                        *cp = jpeg_clamp_i16((int32_t)(*cp) + ((*cp > 0) ? p1 : m1));
                    }
                }
            }
            k++;
        }
        (*eobrun)--;
    }
    return true;
}

static bool jpeg_seq_block(jpeg_bitr *br, const jpeg_huff *dch, const jpeg_huff *ach,
                           int *dc_pred, int16_t *blk) {
    memset(blk, 0, 64u * sizeof(int16_t));
    int dc_cat = jpeg_decode_huff(br, dch);
    if (dc_cat < 0 || dc_cat > 15) return false;
    int dc_diff = dc_cat ? jpeg_extend(jpeg_get_bits(br, dc_cat), dc_cat) : 0;
    *dc_pred += dc_diff;
    blk[0] = jpeg_clamp_i16((int32_t)(*dc_pred));
    int k = 1;
    while (k < 64) {
        int rs = jpeg_decode_huff(br, ach);
        if (rs < 0) return false;
        if (rs == 0x00) break;
        int run = rs >> 4;
        int sz = rs & 15;
        k += run;
        if (k >= 64) break;
        if (sz > 0) {
            int ac_v = jpeg_extend(jpeg_get_bits(br, sz), sz);
            blk[k_jpeg_zz[k]] = jpeg_clamp_i16((int32_t)ac_v);
        }
        k++;
    }
    return true;
}

static bool jpeg_alloc_coeffs(int w, int h, int ncomp, int max_h, int max_v,
                              int mcus_x, int mcus_y, const jpeg_comp comps[4],
                              int16_t *coeffs[4], int alloc_bx[4], int alloc_by[4],
                              int nonint_bx[4], int nonint_by[4]) {
    uint64_t total_bytes = 0;
    for (int c = 0; c < ncomp; c++) {
        uint64_t comp_w = ((uint64_t)w * (uint64_t)comps[c].hsamp + (uint64_t)max_h - 1u) / (uint64_t)max_h;
        uint64_t comp_h = ((uint64_t)h * (uint64_t)comps[c].vsamp + (uint64_t)max_v - 1u) / (uint64_t)max_v;
        nonint_bx[c] = (int)((comp_w + 7u) / 8u);
        nonint_by[c] = (int)((comp_h + 7u) / 8u);
        alloc_bx[c] = mcus_x * comps[c].hsamp;
        alloc_by[c] = mcus_y * comps[c].vsamp;
        if (nonint_bx[c] > alloc_bx[c]) nonint_bx[c] = alloc_bx[c];
        if (nonint_by[c] > alloc_by[c]) nonint_by[c] = alloc_by[c];
        uint64_t nblocks = (uint64_t)alloc_bx[c] * (uint64_t)alloc_by[c];
        if (nblocks == 0 || nblocks > (PGB_FILTER_MAX_OUT / (64u * sizeof(int16_t)))) return false;
        total_bytes += nblocks * 64u * sizeof(int16_t);
        if (total_bytes > PGB_FILTER_MAX_OUT) return false;
    }
    for (int c = 0; c < ncomp; c++) {
        size_t ncoeffs = (size_t)alloc_bx[c] * (size_t)alloc_by[c] * 64u;
        coeffs[c] = (int16_t *)calloc(ncoeffs, sizeof(int16_t));
        if (!coeffs[c]) return false;
    }
    return true;
}

static inline uint8_t jpeg_u8(int v) { return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); }

static inline int jpeg_scale_idx(int i, int samp, int max_s) {
    if (samp == max_s) return i;
    if (samp == 1) {
        if (max_s == 2) return i >> 1;
        if (max_s == 4) return i >> 2;
    } else if (samp == 2 && max_s == 4) {
        return i >> 1;
    }
    return i * samp / max_s;
}

enum { JPEG_AS_IS, JPEG_YCC, JPEG_YCCK };

/* n pixels of YCbCr as RGB, RGBA (px 4) or, with `inv`, as the CMY of a CMYK whose K goes in k:
 * R = Y + 1.402 Cr, G = Y - 0.344136 Cb - 0.714136 Cr, B = Y + 1.772 Cb, each term of R and B rounded on its own */
static void jpeg_ycc_row(uint8_t *dst, const uint8_t *y, const uint8_t *cb, const uint8_t *cr, const uint8_t *k, int n, int px) {
    int i = 0;
#if PGB_ARM64
    for (; i + 8 <= n; i += 8) {
        const int16x8_t b = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(cb + i), vdup_n_u8(128)));
        const int16x8_t r = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(cr + i), vdup_n_u8(128)));
        const uint8x8_t l = vld1_u8(y + i);
        const int16x8_t yy = vreinterpretq_s16_u16(vmovl_u8(l));
        const int16x8_t dr = vaddq_s16(r, vrshrq_n_s16(vqdmulhq_n_s16(vshlq_n_s16(r, 6), 26345), 7));
        const int16x8_t db = vsubq_s16(vshlq_n_s16(b, 1), vrshrq_n_s16(vqdmulhq_n_s16(vshlq_n_s16(b, 6), 14942), 7));
        const int32x4_t half = vdupq_n_s32(32768);
        const int32x4_t g0 = vmlal_n_s16(vmlsl_n_s16(half, vget_low_s16(b), 22553), vget_low_s16(r), 18734);
        const int32x4_t g1 = vmlal_n_s16(vmlsl_n_s16(half, vget_high_s16(b), 22553), vget_high_s16(r), 18734);
        const int16x8_t dg = vsubq_s16(vcombine_s16(vshrn_n_s32(g0, 16), vshrn_n_s32(g1, 16)), r);
        uint8x8_t c0 = vqmovun_s16(vaddq_s16(yy, dr)), c1 = vqmovun_s16(vaddq_s16(yy, dg)), c2 = vqmovun_s16(vaddq_s16(yy, db));
        if (k) vst4_u8(dst + (size_t)i * 4u, ((uint8x8x4_t){{ vmvn_u8(c0), vmvn_u8(c1), vmvn_u8(c2), vld1_u8(k + i) }}));
        else if (px == 4) vst4_u8(dst + (size_t)i * 4u, ((uint8x8x4_t){{ c0, c1, c2, vdup_n_u8(255) }}));
        else vst3_u8(dst + (size_t)i * 3u, ((uint8x8x3_t){{ c0, c1, c2 }}));
    }
#elif defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128(), c128 = _mm_set1_epi16(128), c64 = _mm_set1_epi16(64), all = _mm_set1_epi8(-1);
    const __m128i kr = _mm_set1_epi16(26345), kb = _mm_set1_epi16(14942), half = _mm_set1_epi32(32768);
    const __m128i kg = _mm_set1_epi32((int)((uint32_t)18734 << 16 | (uint16_t)-22553));
    for (; i + 8 <= n; i += 8) {
        const __m128i b = _mm_sub_epi16(_mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)(cb + i)), zero), c128);
        const __m128i r = _mm_sub_epi16(_mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)(cr + i)), zero), c128);
        const __m128i yy = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)(y + i)), zero);
        const __m128i dr = _mm_add_epi16(r, _mm_srai_epi16(_mm_add_epi16(_mm_mulhi_epi16(_mm_slli_epi16(r, 7), kr), c64), 7));
        const __m128i db = _mm_sub_epi16(_mm_slli_epi16(b, 1), _mm_srai_epi16(_mm_add_epi16(_mm_mulhi_epi16(_mm_slli_epi16(b, 7), kb), c64), 7));
        const __m128i g0 = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(b, r), kg), half), 16);
        const __m128i g1 = _mm_srai_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(b, r), kg), half), 16);
        const __m128i dg = _mm_sub_epi16(_mm_packs_epi32(g0, g1), r);
        __m128i rb = _mm_packus_epi16(_mm_add_epi16(yy, dr), _mm_add_epi16(yy, db)), g = _mm_packus_epi16(_mm_add_epi16(yy, dg), zero), a = all;
        if (k) {
            rb = _mm_xor_si128(rb, all);
            g = _mm_xor_si128(g, all);
            a = _mm_loadl_epi64((const __m128i *)(k + i));
        }
        const __m128i rg = _mm_unpacklo_epi8(rb, g), ba = _mm_unpacklo_epi8(_mm_srli_si128(rb, 8), a);
        const __m128i p[2] = { _mm_unpacklo_epi16(rg, ba), _mm_unpackhi_epi16(rg, ba) };
        if (px == 4) {
            _mm_storeu_si128((__m128i *)(dst + (size_t)i * 4u), p[0]);
            _mm_storeu_si128((__m128i *)(dst + (size_t)i * 4u + 16), p[1]);
        } else {
            uint8_t four[32], *d = dst + (size_t)i * 3u;
            _mm_storeu_si128((__m128i *)four, p[0]);
            _mm_storeu_si128((__m128i *)(four + 16), p[1]);
            for (int j = 0; j < 8; j++) memcpy(d + j * 3, four + j * 4, 3);
        }
    }
#endif
    for (; i < n; i++) {
        const int b = cb[i] - 128, r = cr[i] - 128, l = y[i];
        const uint8_t c[3] = { jpeg_u8(l + r + ((((r * 128 * 26345) >> 16) + 64) >> 7)), jpeg_u8(l - r + ((r * 18734 - b * 22553 + 32768) >> 16)),
                               jpeg_u8(l + 2 * b - ((((b * 128 * 14942) >> 16) + 64) >> 7)) };
        uint8_t *d = dst + (size_t)i * (size_t)px;
        for (int j = 0; j < 3; j++) d[j] = k ? (uint8_t)(c[j] ^ 255) : c[j];
        if (px == 4) d[3] = k ? k[i] : 255;
    }
}

/* All that takes a row of MCUs from its coefficients to the image */
typedef struct jpeg_par_ctx {
    uint8_t *out;
    int out_w, out_h, ncomp, px;   /* px: bytes for each pixel, 4 for RGBA */
    int max_h, max_v, blk_dim, out_mcu_w, out_mcu_h;
    int mcus_x, scale, transform_mode;
    int blk_stride, mcu_i16;
    const jpeg_comp *comps;
    const float (*qf)[64];
    const float (*q4)[16];
    const float (*q2)[4];
    /* Baseline stripe mode */
    const int16_t *stripe;
    const int *row_valid;
    int my0;
    /* Progressive / multi-scan mode */
    int16_t *const *coeffs;
    const int *alloc_bx;
} jpeg_par_ctx;

/* Room for one row of MCUs of every component, and for two rows of pixels of each once they are all as wide */
typedef struct jpeg_planes {
    uint8_t *mem, *plane[4], *wide[4];
    size_t stride[4];
} jpeg_planes;

static bool jpeg_planes_init(jpeg_planes *p, const jpeg_par_ctx *c) {
    size_t all = 0, off[4], full = (size_t)c->mcus_x * (size_t)c->out_mcu_w + 32u;
    for (int i = 0; i < c->ncomp; i++) {
        p->stride[i] = (size_t)c->mcus_x * (size_t)(c->comps[i].hsamp * c->blk_dim);
        off[i] = all;
        all += p->stride[i] * (size_t)(c->comps[i].vsamp * c->blk_dim) + full + 16u;
    }
    p->mem = (uint8_t *)malloc(all);
    for (int i = 0; p->mem && i < c->ncomp; i++) {
        p->wide[i] = p->mem + off[i];
        p->plane[i] = p->wide[i] + full;
    }
    return p->mem != NULL;
}

static inline void jpeg_block_out(const jpeg_par_ctx *c, jpeg_planes *p, const int16_t *sc, int ci, int bx, int bv) {
    const size_t stride = p->stride[ci];
    uint8_t *d = p->plane[ci] + (size_t)(bv * c->blk_dim) * stride + (size_t)(bx * c->blk_dim);
    const int q = c->comps[ci].qt_id;
    if (c->scale == 1) jpeg_idct8x8(sc, c->qf[q], d, stride);
    else if (c->scale == 2) jpeg_idct4x4(sc, c->q4[q], d, stride);
    else jpeg_idct2x2(sc, c->q2[q], d, stride);
}

/* The first `mcus` MCUs of row `my`, from the planes to the image */
static void jpeg_row_out(const jpeg_par_ctx *c, jpeg_planes *p, int my, int mcus) {
    const int nx = PGB_MIN(mcus * c->out_mcu_w, c->out_w), ny = PGB_MIN(c->out_mcu_h, c->out_h - my * c->out_mcu_h);
    int have[4] = { -1, -1, -1, -1 };
    for (int py = 0; py < ny && nx > 0; py++) {
        uint8_t *dst = c->out + (size_t)(my * c->out_mcu_h + py) * (size_t)c->out_w * (size_t)c->px;
        const uint8_t *sv[4] = { NULL, NULL, NULL, NULL };
        for (int i = 0; i < c->ncomp; i++) {
            const int at = jpeg_scale_idx(py, c->comps[i].vsamp, c->max_v), hs = c->comps[i].hsamp;
            const uint8_t *row = p->plane[i] + (size_t)at * p->stride[i];
            if (hs == c->max_h) { sv[i] = row; continue; }
            sv[i] = p->wide[i];
            if (have[i] == at) continue;
            have[i] = at;
            int x = 0;
            if (hs * 2 == c->max_h) {
#if PGB_ARM64
                for (; x + 32 <= nx; x += 32) {
                    const uint8x16_t v = vld1q_u8(row + x / 2);
                    vst2q_u8(p->wide[i] + x, ((uint8x16x2_t){{ v, v }}));
                }
#elif defined(__SSE2__)
                for (; x + 32 <= nx; x += 32) {
                    const __m128i v = _mm_loadu_si128((const __m128i *)(row + x / 2));
                    _mm_storeu_si128((__m128i *)(p->wide[i] + x), _mm_unpacklo_epi8(v, v));
                    _mm_storeu_si128((__m128i *)(p->wide[i] + x + 16), _mm_unpackhi_epi8(v, v));
                }
#endif
                for (; x < nx; x++) p->wide[i][x] = row[x >> 1];
            } else {
                for (; x < nx; x++) p->wide[i][x] = row[jpeg_scale_idx(x, hs, c->max_h)];
            }
        }
        if (c->transform_mode != JPEG_AS_IS) {
            jpeg_ycc_row(dst, sv[0], sv[1], sv[2], c->transform_mode == JPEG_YCCK ? sv[3] : NULL, nx, c->px);
        } else if (c->ncomp == 1 && c->px == 1) {
            memcpy(dst, sv[0], (size_t)nx);
        } else {
            for (int x = 0; x < nx; x++, dst += c->px) {
                for (int i = 0; i < c->px; i++) dst[i] = i < c->ncomp ? sv[i][x] : c->ncomp == 1 && i < 3 ? sv[0][x] : 255;
            }
        }
    }
}

typedef struct jpeg_scan_tabs {
    const jpeg_huff *dc[4], *ac[4];
} jpeg_scan_tabs;

/* The rest of a block after its DC, one symbol at a time */
static bool jpeg_ac_slow(jpeg_bitr *br, const jpeg_huff *ach, const uint8_t *map, int k, int16_t *blk) {
    while (k < 64) {
        int rs = jpeg_decode_huff(br, ach);
        if (rs < 0) return false;
        if (rs == 0x00) break;
        int run = rs >> 4, sz = rs & 15;
        k += run;
        if (k >= 64) break;
        if (sz > 0) {
            if (map[k] < 64) {
                int ac_v = jpeg_extend(jpeg_get_bits(br, sz), sz);
                blk[map[k]] = jpeg_clamp_i16((int32_t)ac_v);
            } else {
                jpeg_skip_bits(br, sz);
            }
        }
        k++;
    }
    return true;
}

static inline bool jpeg_decode_baseline_block(jpeg_bitr *br, const jpeg_huff *dch, const jpeg_huff *ach,
                                              int *dc_pred, const uint8_t *map, int blk_len, int16_t *blk) {
    int dc_cat = jpeg_decode_huff(br, dch);
    if (dc_cat < 0 || dc_cat > 15) return false;
    int dc_diff = dc_cat ? jpeg_extend(jpeg_get_bits(br, dc_cat), dc_cat) : 0;
    *dc_pred += dc_diff;
    memset(blk, 0, (size_t)blk_len * sizeof(int16_t));
    blk[0] = jpeg_clamp_i16((int32_t)(*dc_pred));
    int k = 1;
    if (!ach->valid) return false;
    /* With 32 bits at hand a code and its value are there whole */
    uint64_t buf = br->buf;
    int bits = br->bits;
    while (k < 64) {
        if (bits < 32) {
            br->buf = buf;
            br->bits = bits;
            jpeg_refill(br);
            buf = br->buf;
            bits = br->bits;
            if (bits < 32) return jpeg_ac_slow(br, ach, map, k, blk);
        }
        const uint32_t e = ach->fast[(buf >> (bits - JPEG_FAST_BITS)) & (JPEG_FAST_SZ - 1u)];
        int sz, used;
        if (PGB_LIKELY(e & JPEG_FAST_VALUE)) {
            bits -= (int)(e & 31u);
            k += (int)(e >> 8 & 15u);
            if (k >= 64) break;
            if (map[k] < 64) blk[map[k]] = (int16_t)(e >> 16);
            k++;
            continue;
        }
        if (PGB_LIKELY(e != 0)) {
            used = (int)(e & 31u);
            sz = (int)(e >> 12 & 15u);
            k += (int)(e >> 8 & 15u);
            if ((e & 0xff00u) == 0) { bits -= used; break; }
        } else {
            br->buf = buf;
            br->bits = bits;
            const int rs = jpeg_decode_huff(br, ach);
            if (rs < 0) return false;
            used = bits - br->bits;
            if (rs == 0) { bits -= used; break; }
            sz = rs & 15;
            k += rs >> 4;
        }
        bits -= used;
        if (k >= 64) break;
        if (sz > 0) {
            bits -= sz;
            if (map[k] < 64) blk[map[k]] = (int16_t)jpeg_extend((int)((buf >> bits) & ((1u << sz) - 1u)), sz);
        }
        k++;
    }
    br->buf = buf;
    br->bits = bits;
    return true;
}

/* How many MCUs could be read of a row of a baseline scan. Their coefficients go one after the other to `row`, or
 * straight to the planes if it is NULL */
static int jpeg_read_row(const jpeg_par_ctx *c, jpeg_bitr *br, jpeg_comp *comps, const jpeg_scan_tabs *tabs, int restart_interval,
                         int *mcu_count, const uint8_t *map, int16_t *row, jpeg_planes *p) {
    int16_t one[64];
    for (int mx = 0; mx < c->mcus_x; mx++) {
        if (restart_interval > 0 && *mcu_count > 0 && (*mcu_count % restart_interval) == 0) {
            int dummy_eob = 0;
            jpeg_handle_restart(br, comps, c->ncomp, &dummy_eob);
        }
        for (int i = 0; i < c->ncomp; i++) {
            const int hs = comps[i].hsamp, vs = comps[i].vsamp;
            for (int bv = 0; bv < vs; bv++) {
                for (int bh = 0; bh < hs; bh++) {
                    int16_t *b = row ? row : one;
                    if (!jpeg_decode_baseline_block(br, tabs->dc[i], tabs->ac[i], &comps[i].dc_pred, map, c->blk_stride, b)) return mx;
                    if (row) row += c->blk_stride;
                    else jpeg_block_out(c, p, one, i, mx * hs + bh, bv);
                }
            }
        }
        (*mcu_count)++;
    }
    return c->mcus_x;
}

static void jpeg_prepare_scaled_qt(const uint16_t qt[4][64], const bool qt_valid[4],
                                   float qf[4][64], float q4[4][16], float q2[4][4]) {
    static const float w4[4] = { JPEG_C4, JPEG_C1, JPEG_C2, JPEG_C3 };
    static const float w2[2] = { JPEG_C4, JPEG_W2_1 };
    for (int t = 0; t < 4; t++) {
        if (!qt_valid[t]) continue;
        for (int i = 0; i < 64; i++) qf[t][(i & 7) * 8 + (i >> 3)] = (float)qt[t][i];
        for (int v = 0; v < 4; v++) {
            for (int u = 0; u < 4; u++) {
                q4[t][v * 4 + u] = (float)qt[t][v * 8 + u] * 0.25f * w4[u] * w4[v];
            }
        }
        for (int v = 0; v < 2; v++) {
            for (int u = 0; u < 2; u++) {
                q2[t][v * 2 + u] = (float)qt[t][v * 8 + u] * 0.25f * w2[u] * w2[v];
            }
        }
    }
}

static void jpeg_stripe_row_task(int idx, int wid, void *v) {
    (void)wid;
    const jpeg_par_ctx *c = (const jpeg_par_ctx *)v;
    const int n_valid = c->row_valid[idx];
    jpeg_planes p;
    if (n_valid <= 0 || !jpeg_planes_init(&p, c)) return;
    const int16_t *mp = c->stripe + (size_t)idx * (size_t)c->mcus_x * (size_t)c->mcu_i16;
    for (int mx = 0; mx < n_valid; mx++) {
        for (int ci = 0; ci < c->ncomp; ci++) {
            const int hs = c->comps[ci].hsamp, vs = c->comps[ci].vsamp;
            for (int bv = 0; bv < vs; bv++) {
                for (int bh = 0; bh < hs; bh++, mp += c->blk_stride) jpeg_block_out(c, &p, mp, ci, mx * hs + bh, bv);
            }
        }
    }
    jpeg_row_out(c, &p, c->my0 + idx, n_valid);
    free(p.mem);
}

static void jpeg_prog_row_task(int my, int wid, void *v) {
    (void)wid;
    const jpeg_par_ctx *c = (const jpeg_par_ctx *)v;
    jpeg_planes p;
    if (!jpeg_planes_init(&p, c)) return;
    for (int ci = 0; ci < c->ncomp; ci++) {
        const int vs = c->comps[ci].vsamp, n = c->mcus_x * c->comps[ci].hsamp;
        for (int bv = 0; bv < vs; bv++) {
            const int16_t *sc = c->coeffs[ci] + ((size_t)my * (size_t)vs + (size_t)bv) * (size_t)c->alloc_bx[ci] * 64u;
            for (int bx = 0; bx < n; bx++, sc += 64) {
                if (c->scale == 1) {
                    jpeg_block_out(c, &p, sc, ci, bx, bv);
                } else {
                    int16_t sub[64];
                    const int d = c->blk_dim;
                    for (int rr = 0; rr < d; rr++) memcpy(sub + rr * d, sc + rr * 8, (size_t)d * sizeof(int16_t));
                    jpeg_block_out(c, &p, sub, ci, bx, bv);
                }
            }
        }
    }
    jpeg_row_out(c, &p, my, c->mcus_x);
    free(p.mem);
}

#define JPEG_MOST 400000000u /* bytes of an image as it comes out */

int pgb_decode_dct(const uint8_t *src, size_t len, int color_transform, int nthreads,
                   pgb_image_info *info, uint8_t **out_data, size_t *out_len) {
    if (len < 4 || src[0] != 0xFF || src[1] != 0xD8) return -1;

    uint16_t qt[4][64];
    memset(qt, 0, sizeof(qt));
    bool qt_valid[4] = {false, false, false, false};
    jpeg_huff dc_huff[4], ac_huff[4];
    memset(dc_huff, 0, sizeof(dc_huff));
    memset(ac_huff, 0, sizeof(ac_huff));

    int w = 0, h = 0, ncomp = 0, restart_interval = 0;
    int max_h = 1, max_v = 1, mcu_w = 8, mcu_h = 8, mcus_x = 0, mcus_y = 0;
    jpeg_comp comps[4];
    memset(comps, 0, sizeof(comps));
    int adobe_transform = -1;

    bool got_sof = false;
    bool is_progressive = false;
    bool use_coeff_buf = false;
    bool got_any_scan = false;
    bool baseline_single_scan = false;
    int16_t *coeffs[4] = { NULL, NULL, NULL, NULL };
    int alloc_bx[4] = {0}, alloc_by[4] = {0};
    int nonint_bx[4] = {0}, nonint_by[4] = {0};

    size_t pos = 2;
    while (pos + 2 <= len) {
        while (pos < len && src[pos] != 0xFF) pos++;
        while (pos < len && src[pos] == 0xFF) pos++;
        if (pos >= len) break;
        uint8_t marker = src[pos++];
        if (marker == 0xD9) break; /* EOI */
        if (marker == 0x00 || (marker >= 0xD0 && marker <= 0xD7) || marker == 0x01) continue;
        if (pos + 2 > len) goto fail;
        uint16_t mlen = (uint16_t)((src[pos] << 8) | src[pos + 1]);
        if (mlen < 2 || pos + mlen > len) goto fail;
        const uint8_t *mp = src + pos + 2;
        const uint8_t *mend = src + pos + mlen;
        pos += mlen;

        if (marker == 0xDB) { /* DQT */
            while (mp < mend) {
                uint8_t pq_tq = *mp++;
                int pq = pq_tq >> 4;
                int tq = pq_tq & 15;
                if (tq >= 4) goto fail;
                size_t need = pq ? 128u : 64u;
                if (mp + need > mend) goto fail;
                for (int i = 0; i < 64; i++) {
                    if (pq) { qt[tq][k_jpeg_zz[i]] = (uint16_t)((mp[0] << 8) | mp[1]); mp += 2; }
                    else    { qt[tq][k_jpeg_zz[i]] = *mp++; }
                }
                qt_valid[tq] = true;
            }
        } else if (marker == 0xC0 || marker == 0xC1 || marker == 0xC2) { /* SOF0 / SOF1 / SOF2 */
            if (got_sof) goto fail;
            if (mp + 6 > mend) goto fail;
            int prec = mp[0];
            if (prec != 8) goto fail;
            h = (mp[1] << 8) | mp[2];
            w = (mp[3] << 8) | mp[4];
            ncomp = mp[5];
            mp += 6;
            if (w <= 0 || h <= 0 || ncomp < 1 || ncomp > 4) goto fail;
            if (mp + ncomp * 3 > mend) goto fail;
            max_h = 1; max_v = 1;
            for (int i = 0; i < ncomp; i++) {
                comps[i].id = mp[0];
                comps[i].hsamp = mp[1] >> 4;
                comps[i].vsamp = mp[1] & 15;
                comps[i].qt_id = mp[2];
                if (comps[i].hsamp < 1 || comps[i].hsamp > 4 || comps[i].vsamp < 1 || comps[i].vsamp > 4 ||
                    comps[i].qt_id >= 4) goto fail;
                if (comps[i].hsamp > max_h) max_h = comps[i].hsamp;
                if (comps[i].vsamp > max_v) max_v = comps[i].vsamp;
                mp += 3;
            }
            /* ITU-T T.81 A.2.2: a single-component frame is non-interleaved (1x1 block per MCU). */
            if (ncomp == 1) {
                comps[0].hsamp = 1;
                comps[0].vsamp = 1;
                max_h = 1;
                max_v = 1;
            }
            mcu_w = max_h * 8;
            mcu_h = max_v * 8;
            mcus_x = (w + mcu_w - 1) / mcu_w;
            mcus_y = (h + mcu_h - 1) / mcu_h;
            got_sof = true;
            is_progressive = (marker == 0xC2);
            if (is_progressive) {
                if (!jpeg_alloc_coeffs(w, h, ncomp, max_h, max_v, mcus_x, mcus_y, comps,
                                       coeffs, alloc_bx, alloc_by, nonint_bx, nonint_by)) {
                    goto fail;
                }
                use_coeff_buf = true;
            }
        } else if (marker == 0xC4) { /* DHT */
            while (mp + 17 <= mend) {
                uint8_t tc_th = *mp++;
                int tc = tc_th >> 4;
                int th = tc_th & 15;
                if (tc > 1 || th >= 4) goto fail;
                uint8_t bits[17];
                bits[0] = 0;
                int total = 0;
                for (int i = 1; i <= 16; i++) { bits[i] = *mp++; total += bits[i]; }
                if (total > 256 || mp + total > mend) goto fail;
                jpeg_huff *jh = (tc == 0) ? &dc_huff[th] : &ac_huff[th];
                memcpy(jh->huffval, mp, (size_t)total);
                mp += total;
                jh->total = total;
                memset(jh->fast_len, 0, sizeof(jh->fast_len));
                int code = 0, k = 0;
                for (int l = 1; l <= 16; l++) {
                    if (bits[l] == 0) {
                        jh->maxcode[l] = -1;
                        jh->valoffset[l] = 0;
                    } else {
                        jh->valoffset[l] = code - k;
                        if (l <= JPEG_FAST_BITS) {
                            int shift = JPEG_FAST_BITS - l;
                            int span = 1 << shift;
                            for (int j = 0; j < bits[l]; j++) {
                                int base = (code + j) << shift;
                                if (base >= 0 && base + span <= JPEG_FAST_SZ) {
                                    memset(jh->fast_sym + base, jh->huffval[k + j], (size_t)span);
                                    memset(jh->fast_len + base, (uint8_t)l, (size_t)span);
                                }
                            }
                        }
                        k += bits[l];
                        code += bits[l];
                        jh->maxcode[l] = code - 1;
                    }
                    code <<= 1;
                }
                jh->valid = true;
                for (int i = 0; tc && i < JPEG_FAST_SZ; i++) {
                    const int l = jh->fast_len[i], rs = jh->fast_sym[i], sz = rs & 15;
                    jh->fast[i] = l ? (uint32_t)(l | (rs >> 4) << 8 | sz << 12) : 0u;
                    if (l && sz && l + sz <= JPEG_FAST_BITS) {
                        const int v = jpeg_extend((i >> (JPEG_FAST_BITS - l - sz)) & ((1 << sz) - 1), sz);
                        jh->fast[i] = (uint32_t)(uint16_t)(int16_t)v << 16 | (uint32_t)(rs >> 4) << 8 | JPEG_FAST_VALUE | (uint32_t)(l + sz);
                    }
                }
            }
        } else if (marker == 0xDD) { /* DRI */
            if (mp + 2 <= mend) restart_interval = (mp[0] << 8) | mp[1];
        } else if (marker == 0xEE && mend - mp >= 12 && memcmp(mp, "Adobe", 5) == 0) {
            adobe_transform = mp[11];
        } else if (marker == 0xDA) { /* SOS */
            if (!got_sof || mp + 1 > mend) goto fail;
            int ns = *mp++;
            if (ns < 1 || ns > ncomp || mp + ns * 2 + 3 > mend) goto fail;
            int scan_comp[4] = {-1, -1, -1, -1};
            bool seen_comp[4] = {false, false, false, false};
            for (int i = 0; i < ns; i++) {
                int cid = mp[0];
                int dc = mp[1] >> 4, ac = mp[1] & 15;
                mp += 2;
                if (dc >= 4 || ac >= 4) goto fail;
                int found = -1;
                for (int c = 0; c < ncomp; c++) {
                    if (comps[c].id == cid) { found = c; break; }
                }
                if (found < 0 || seen_comp[found]) goto fail;
                seen_comp[found] = true;
                scan_comp[i] = found;
                comps[found].dc_id = dc;
                comps[found].ac_id = ac;
            }
            int Ss = mp[0];
            int Se = mp[1];
            int Ah = mp[2] >> 4;
            int Al = mp[2] & 15;

            if (!is_progressive && !use_coeff_buf && ns == ncomp) {
                /* Fast single-scan baseline path (zero full-image coefficient buffer allocation) */
                got_any_scan = true;
                baseline_single_scan = true;
                break;
            }

            if (!use_coeff_buf) {
                /* Multi-scan sequential JPEG (SOF0/SOF1 with ns < ncomp) */
                if (!jpeg_alloc_coeffs(w, h, ncomp, max_h, max_v, mcus_x, mcus_y, comps,
                                       coeffs, alloc_bx, alloc_by, nonint_bx, nonint_by)) {
                    goto fail;
                }
                use_coeff_buf = true;
            }

            if (is_progressive) {
                if (Ss > Se || Se > 63 || Al > 13 || Ah > 14) goto fail;
                if (Ss == 0 && Se != 0) goto fail;
                if (Ss > 0 && ns != 1) goto fail;
            }

            for (int i = 0; i < ns; i++) comps[scan_comp[i]].dc_pred = 0;
            int eobrun = 0;
            jpeg_bitr br = { src + pos, src + len, 0, 0, false };
            int mcu_count = 0;
            got_any_scan = true;

            if (ns == 1) {
                int c = scan_comp[0];
                const jpeg_huff *dch = &dc_huff[comps[c].dc_id];
                const jpeg_huff *ach = &ac_huff[comps[c].ac_id];
                int nbx = nonint_bx[c], nby = nonint_by[c];
                int abx = alloc_bx[c];
                bool scan_ok = true;
                for (int by = 0; by < nby && scan_ok; by++) {
                    for (int bx = 0; bx < nbx; bx++) {
                        if (restart_interval > 0 && mcu_count > 0 && (mcu_count % restart_interval) == 0) {
                            jpeg_handle_restart(&br, comps, ncomp, &eobrun);
                        }
                        int16_t *blk = coeffs[c] + ((size_t)by * (size_t)abx + (size_t)bx) * 64u;
                        if (!is_progressive) {
                            scan_ok = jpeg_seq_block(&br, dch, ach, &comps[c].dc_pred, blk);
                        } else if (Ss == 0) {
                            scan_ok = (Ah == 0)
                                ? jpeg_prog_dc_first(&br, dch, &comps[c].dc_pred, Al, blk)
                                : jpeg_prog_dc_refine(&br, Al, blk);
                        } else {
                            scan_ok = (Ah == 0)
                                ? jpeg_prog_ac_first(&br, ach, Ss, Se, Al, &eobrun, blk)
                                : jpeg_prog_ac_refine(&br, ach, Ss, Se, Al, &eobrun, blk);
                        }
                        if (!scan_ok) break;
                        mcu_count++;
                    }
                }
            } else {
                bool scan_ok = true;
                for (int my = 0; my < mcus_y && scan_ok; my++) {
                    for (int mx = 0; mx < mcus_x && scan_ok; mx++) {
                        if (restart_interval > 0 && mcu_count > 0 && (mcu_count % restart_interval) == 0) {
                            jpeg_handle_restart(&br, comps, ncomp, &eobrun);
                        }
                        for (int si = 0; si < ns && scan_ok; si++) {
                            int c = scan_comp[si];
                            int hs = comps[c].hsamp, vs = comps[c].vsamp;
                            int abx = alloc_bx[c];
                            const jpeg_huff *dch = &dc_huff[comps[c].dc_id];
                            const jpeg_huff *ach = &ac_huff[comps[c].ac_id];
                            for (int bv = 0; bv < vs && scan_ok; bv++) {
                                for (int bh = 0; bh < hs; bh++) {
                                    size_t bx = (size_t)mx * (size_t)hs + (size_t)bh;
                                    size_t by = (size_t)my * (size_t)vs + (size_t)bv;
                                    int16_t *blk = coeffs[c] + (by * (size_t)abx + bx) * 64u;
                                    if (!is_progressive) {
                                        scan_ok = jpeg_seq_block(&br, dch, ach, &comps[c].dc_pred, blk);
                                    } else {
                                        scan_ok = (Ah == 0)
                                            ? jpeg_prog_dc_first(&br, dch, &comps[c].dc_pred, Al, blk)
                                            : jpeg_prog_dc_refine(&br, Al, blk);
                                    }
                                    if (!scan_ok) break;
                                }
                            }
                        }
                        mcu_count++;
                    }
                }
            }
            pos = (size_t)(br.p - src);
        }
    }

    if (!got_sof || !got_any_scan || w <= 0 || h <= 0 || ncomp <= 0) goto fail;

    for (int c = 0; c < ncomp; c++) {
        if (!qt_valid[comps[c].qt_id]) goto fail;
    }

    int scale = 1;
    if (info && !info->raw_index && info->want_w > 0 && info->want_h > 0) {
        if (w >= info->want_w * 5 && h >= info->want_h * 5 && w >= 128 && h >= 128) scale = 4;
        else if (w >= info->want_w * 2 && h >= info->want_h * 2 && w >= 64 && h >= 64) scale = 2;
        while (info->whole_blocks && scale > 1 && (w % scale || h % scale)) scale /= 2;
    }
    /* What counts is what comes out: one that is too large as it is may be read smaller */
    while (info && !info->raw_index && scale < 4 && (uint64_t)w * (uint64_t)h / (uint64_t)(scale * scale) * (uint64_t)ncomp > JPEG_MOST) scale *= 2;
    int out_w = (w + scale - 1) / scale;
    int out_h = (h + scale - 1) / scale;
    int blk_dim = 8 / scale;
    int out_mcu_w = max_h * blk_dim;
    int out_mcu_h = max_v * blk_dim;

    if ((uint64_t)out_w * (uint64_t)out_h * (uint64_t)ncomp > JPEG_MOST) goto fail;
    const bool rgba = info && info->want_rgba && (ncomp == 1 || ncomp == 3) && (int64_t)out_w * out_h < 4000000;
    size_t out_sz = (size_t)out_w * (size_t)out_h * (size_t)(rgba ? 4 : ncomp);
    uint8_t *out = (uint8_t *)calloc(out_sz, 1);
    if (!out) goto fail;

    float qf[4][64], q4[4][16], q2[4][4];
    jpeg_prepare_scaled_qt(qt, qt_valid, qf, q4, q2);

    /* ISO 32000-1 §7.4.8 Table 12 ColorTransform:
     *   0 = none (RGB / CMYK passthrough; never invert — /Decode handles inversion in PDF!)
     *   1 = YCbCr->RGB (3-comp)
     *   2 = YCCK->CMYK' (4-comp, Adobe APP14 transform == 2 or ColorTransform == 1) */
    int transform_mode = 0;
    if (ncomp == 3) {
        /* Without an Adobe marker, components called R, G and B are just that (as libjpeg reads them) */
        bool named_rgb = adobe_transform < 0 && comps[0].id == 'R' && comps[1].id == 'G' && comps[2].id == 'B';
        if (color_transform == 1 || (color_transform < 0 && adobe_transform != 0 && !named_rgb)) transform_mode = 1;
    } else if (ncomp == 4) {
        if (color_transform == 1 || (color_transform < 0 && adobe_transform == 2)) transform_mode = 2;
    }

    int blocks_per_mcu = 0;
    for (int c = 0; c < ncomp; c++) blocks_per_mcu += comps[c].hsamp * comps[c].vsamp;
    int blk_stride = blk_dim * blk_dim;
    int mcu_i16 = blocks_per_mcu * blk_stride;

    jpeg_par_ctx pctx = {
        out, out_w, out_h, ncomp, rgba ? 4 : ncomp, max_h, max_v, blk_dim, out_mcu_w, out_mcu_h,
        mcus_x, scale, transform_mode, blk_stride, mcu_i16, comps, qf, q4, q2, NULL, NULL, 0, coeffs, alloc_bx
    };
    bool ended = false;
    if (baseline_single_scan) {
        jpeg_bitr br = { src + pos, src + len, 0, 0, false };
        jpeg_scan_tabs tabs;
        for (int c = 0; c < ncomp; c++) {
            tabs.dc[c] = &dc_huff[comps[c].dc_id];
            tabs.ac[c] = &ac_huff[comps[c].ac_id];
        }
        const uint8_t *map = scale == 1 ? k_jpeg_zz : scale == 2 ? k_jpeg_zz4 : k_jpeg_zz2;
        int mcu_count = 0;
        bool use_par = (mcus_y >= 8 && pgb_parallel_worth((uint64_t)out_w * (uint64_t)out_h * 2u, nthreads));
        int stripe_rows = 0;
        int16_t *stripe = NULL;
        int *row_valid = NULL;
        if (use_par) {
            uint64_t row_bytes = (uint64_t)mcus_x * (uint64_t)mcu_i16 * sizeof(int16_t);
            stripe_rows = (row_bytes > 0) ? (int)((4ULL * 1024ULL * 1024ULL) / row_bytes) : 0;
            if (stripe_rows > 64) stripe_rows = 64;
            if (stripe_rows > mcus_y) stripe_rows = mcus_y;
            if (stripe_rows >= 4) {
                stripe = (int16_t *)malloc((size_t)stripe_rows * (size_t)row_bytes);
                row_valid = (int *)malloc((size_t)stripe_rows * sizeof(int));
            }
            if (!stripe || !row_valid) {
                free(stripe); free(row_valid);
                stripe = NULL; row_valid = NULL;
                use_par = false;
            }
        }

        if (use_par) {
            pctx.stripe = stripe;
            pctx.row_valid = row_valid;
            for (int my0 = 0; my0 < mcus_y && !ended; my0 += stripe_rows) {
                int nrows = PGB_MIN(stripe_rows, mcus_y - my0);
                for (int r = 0; r < nrows; r++) {
                    row_valid[r] = ended ? 0 : jpeg_read_row(&pctx, &br, comps, &tabs, restart_interval, &mcu_count, map,
                                                             stripe + (size_t)r * (size_t)mcus_x * (size_t)mcu_i16, NULL);
                    ended = row_valid[r] < mcus_x;
                }
                pctx.my0 = my0;
                pgb_parallel_for_work(nrows, nthreads, (uint64_t)nrows * (uint64_t)out_mcu_h * (uint64_t)out_w * 2u, jpeg_stripe_row_task, &pctx);
            }
            free(stripe);
            free(row_valid);
        } else {
            jpeg_planes p;
            if (!jpeg_planes_init(&p, &pctx)) { free(out); goto fail; }
            for (int my = 0; my < mcus_y; my++) {
                const int n = jpeg_read_row(&pctx, &br, comps, &tabs, restart_interval, &mcu_count, map, NULL, &p);
                jpeg_row_out(&pctx, &p, my, n);
                if ((ended = n < mcus_x)) break;
            }
            free(p.mem);
        }
    } else {
        /* Dequantize accumulated progressive / multi-scan DCT coefficients and run IDCT */
        pgb_parallel_for_work(mcus_y, nthreads, (uint64_t)out_w * (uint64_t)out_h * 2u, jpeg_prog_row_task, &pctx);
    }

    /* What the data does not reach is black */
    for (size_t i = 3; rgba && ended && i < out_sz; i += 4) out[i] = 255;

    for (int c = 0; c < 4; c++) free(coeffs[c]);
    if (info) { info->w = out_w; info->h = out_h; info->ncomp = ncomp; info->rgba = rgba; }
    *out_data = out;
    *out_len = out_sz;
    return 0;

fail:
    for (int c = 0; c < 4; c++) free(coeffs[c]);
    return -1;
}

/* ============================================================================
 * Where the data end
 * ============================================================================ */
static ptrdiff_t lzw_end(const uint8_t *src, size_t len, int early, pgb_data_end *st) {
    for (;;) {
        const uint32_t next = PGB_MIN(258u + (st->codes ? st->codes - 1u : 0u), 4096u) + (early ? 1u : 0u);
        const uint32_t bits = next >= 2048 ? 12 : next >= 1024 ? 11 : next >= 512 ? 10 : 9;
        const size_t i = (size_t)(st->at >> 3);
        if (st->at + bits > 8u * (uint64_t)len) return 0;
        const uint32_t word = (uint32_t)src[i] << 16 | (i + 1 < len ? (uint32_t)src[i + 1] << 8 : 0u) | (i + 2 < len ? src[i + 2] : 0u);
        const uint32_t code = (word >> (24u - bits - (uint32_t)(st->at & 7u))) & ((1u << bits) - 1u);
        st->at += bits;
        if (code == 257) return (ptrdiff_t)((st->at + 7u) >> 3);
        if (code == 256) st->codes = 0;
        else if (st->codes < 8192) st->codes++;
    }
}
static ptrdiff_t run_length_end(const uint8_t *src, size_t len, pgb_data_end *st) {
    while (st->at < len) {
        const uint8_t n = src[st->at];
        if (n == 128) return (ptrdiff_t)st->at + 1;
        st->at += n < 128 ? n + 2u : 2u;
    }
    return 0;
}
static ptrdiff_t jpeg_end(const uint8_t *src, size_t len, pgb_data_end *st) {
    if (len < 2) return 0;
    if (src[0] != 0xFF || src[1] != 0xD8) return -1;
    if (!st->at) st->at = 2;
    while (st->at + 1 < len) { /* `codes` is 1 among the data of a scan */
        const uint8_t *const p = src + st->at;
        if (p[0] != 0xFF) {
            if (!st->codes) return -1;
            const uint8_t *const m = (const uint8_t *)memchr(p, 0xFF, len - st->at);
            st->at = m ? (uint64_t)(m - src) : len;
        } else if (p[1] == 0xD9) {
            return (ptrdiff_t)st->at + 2;
        } else if (p[1] == 0xFF) {
            st->at++;
        } else if (p[1] == 0 || (p[1] >= 0xD0 && p[1] <= 0xD8) || p[1] == 1) {
            st->at += 2;
        } else {
            if (st->at + 3 >= len) return 0;
            st->codes = p[1] == 0xDA;
            st->at += 2u + ((uint32_t)p[2] << 8 | p[3]);
        }
    }
    return 0;
}
ptrdiff_t pgb_filter_end(const char *filter, int early_change, const uint8_t *src, size_t len, pgb_data_end *st) {
    if (!strcmp(filter, "FlateDecode") || !strcmp(filter, "Fl")) return pgb_inflate_end(src, len, st);
    if (!strcmp(filter, "LZWDecode") || !strcmp(filter, "LZW")) return lzw_end(src, len, early_change, st);
    if (!strcmp(filter, "RunLengthDecode") || !strcmp(filter, "RL")) return run_length_end(src, len, st);
    if (!strcmp(filter, "DCTDecode") || !strcmp(filter, "DCT")) return jpeg_end(src, len, st);
    const bool a85 = !strcmp(filter, "ASCII85Decode") || !strcmp(filter, "A85");
    if (a85 || !strcmp(filter, "ASCIIHexDecode") || !strcmp(filter, "AHx")) {
        const uint8_t *const m = st->at < len ? (const uint8_t *)memchr(src + st->at, a85 ? '~' : '>', len - (size_t)st->at) : NULL;
        if (m) return m - src + 1 + (a85 && m + 1 < src + len && m[1] == '>');
        st->at = len;
        return 0;
    }
    return -2;
}
