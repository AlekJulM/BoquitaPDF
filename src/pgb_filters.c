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
        if (d < 0) continue;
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

static const int8_t k_jpeg_zz4[25] = {
     0,  1,  4,  8,  5,  2,  3,  6,  9, 12, -1, 13, 10,  7, -1, -1,
    -1, 11, 14, -1, -1, -1, -1, -1, 15
};

static const int8_t k_jpeg_zz2[5] = { 0, 1, 2, -1, 3 };

enum { JPEG_FAST_BITS = 10, JPEG_FAST_SZ = 1 << JPEG_FAST_BITS };

typedef struct jpeg_huff {
    int32_t maxcode[18];
    int32_t valoffset[18];
    uint8_t huffval[256];
    uint8_t fast_sym[JPEG_FAST_SZ];
    uint8_t fast_len[JPEG_FAST_SZ];
    int total;
    bool valid;
} jpeg_huff;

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

static inline void jpeg_refill(jpeg_bitr *br) {
    while (br->bits <= 56 && br->p < br->end && !br->hit_marker) {
        if (br->bits <= 24 && br->p + 4 <= br->end) {
            uint32_t w = ((uint32_t)br->p[0] << 24) | ((uint32_t)br->p[1] << 16) |
                         ((uint32_t)br->p[2] << 8)  | (uint32_t)br->p[3];
            uint32_t inv = ~w;
            if (((inv - 0x01010101u) & ~inv & 0x80808080u) == 0u) {
                br->buf = (br->buf << 32) | (uint64_t)w;
                br->bits += 32;
                br->p += 4;
                continue;
            }
        }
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

static void jpeg_idct8x8(const int16_t raw[64], const uint16_t qtab[64], uint8_t out[64]) {
    uint16_t ac_or = 0;
    for (int i = 1; i < 64; i++) ac_or |= (uint16_t)raw[i];
    if (ac_or == 0u) {
        float v = 0.125f * (float)((int32_t)raw[0] * (int32_t)qtab[0]) + 128.5f;
        memset(out, jpeg_f2u8(v), 64);
        return;
    }
    float tmp[64];
    for (int v = 0; v < 8; v++) {
        const int16_t *r = raw + v * 8;
        float *t = tmp + v * 8;
        uint16_t row_ac = (uint16_t)r[1] | (uint16_t)r[2] | (uint16_t)r[3] |
                          (uint16_t)r[4] | (uint16_t)r[5] | (uint16_t)r[6] | (uint16_t)r[7];
        if (row_ac == 0u) {
            float d = (r[0] == 0) ? 0.0f : (JPEG_C4 * (float)((int32_t)r[0] * (int32_t)qtab[v * 8]));
            for (int x = 0; x < 8; x++) t[x] = d;
            continue;
        }
        const uint16_t *q = qtab + v * 8;
        float f0 = (float)((int32_t)r[0] * (int32_t)q[0]);
        float f1 = (float)((int32_t)r[1] * (int32_t)q[1]);
        float f2 = (float)((int32_t)r[2] * (int32_t)q[2]);
        float f3 = (float)((int32_t)r[3] * (int32_t)q[3]);
        float f4 = (float)((int32_t)r[4] * (int32_t)q[4]);
        float f5 = (float)((int32_t)r[5] * (int32_t)q[5]);
        float f6 = (float)((int32_t)r[6] * (int32_t)q[6]);
        float f7 = (float)((int32_t)r[7] * (int32_t)q[7]);
        float a0 = JPEG_C4 * (f0 + f4), a1 = JPEG_C4 * (f0 - f4);
        float b0 = JPEG_C2 * f2 + JPEG_C6 * f6, b1 = JPEG_C6 * f2 - JPEG_C2 * f6;
        float e0 = a0 + b0, e1 = a1 + b1, e2 = a1 - b1, e3 = a0 - b0;
        float o0 = JPEG_C1 * f1 + JPEG_C3 * f3 + JPEG_C5 * f5 + JPEG_C7 * f7;
        float o1 = JPEG_C3 * f1 - JPEG_C7 * f3 - JPEG_C1 * f5 - JPEG_C5 * f7;
        float o2 = JPEG_C5 * f1 - JPEG_C1 * f3 + JPEG_C7 * f5 + JPEG_C3 * f7;
        float o3 = JPEG_C7 * f1 - JPEG_C5 * f3 + JPEG_C3 * f5 - JPEG_C1 * f7;
        t[0] = e0 + o0; t[7] = e0 - o0;
        t[1] = e1 + o1; t[6] = e1 - o1;
        t[2] = e2 + o2; t[5] = e2 - o2;
        t[3] = e3 + o3; t[4] = e3 - o3;
    }
    for (int x = 0; x < 8; x++) {
        float f0 = tmp[0 * 8 + x], f1 = tmp[1 * 8 + x], f2 = tmp[2 * 8 + x], f3 = tmp[3 * 8 + x];
        float f4 = tmp[4 * 8 + x], f5 = tmp[5 * 8 + x], f6 = tmp[6 * 8 + x], f7 = tmp[7 * 8 + x];
        float a0 = JPEG_C4 * (f0 + f4), a1 = JPEG_C4 * (f0 - f4);
        float b0 = JPEG_C2 * f2 + JPEG_C6 * f6, b1 = JPEG_C6 * f2 - JPEG_C2 * f6;
        float e0 = a0 + b0, e1 = a1 + b1, e2 = a1 - b1, e3 = a0 - b0;
        float o0 = JPEG_C1 * f1 + JPEG_C3 * f3 + JPEG_C5 * f5 + JPEG_C7 * f7;
        float o1 = JPEG_C3 * f1 - JPEG_C7 * f3 - JPEG_C1 * f5 - JPEG_C5 * f7;
        float o2 = JPEG_C5 * f1 - JPEG_C1 * f3 + JPEG_C7 * f5 + JPEG_C3 * f7;
        float o3 = JPEG_C7 * f1 - JPEG_C5 * f3 + JPEG_C3 * f5 - JPEG_C1 * f7;
        out[0 * 8 + x] = jpeg_f2u8(0.25f * (e0 + o0) + 128.5f);
        out[7 * 8 + x] = jpeg_f2u8(0.25f * (e0 - o0) + 128.5f);
        out[1 * 8 + x] = jpeg_f2u8(0.25f * (e1 + o1) + 128.5f);
        out[6 * 8 + x] = jpeg_f2u8(0.25f * (e1 - o1) + 128.5f);
        out[2 * 8 + x] = jpeg_f2u8(0.25f * (e2 + o2) + 128.5f);
        out[5 * 8 + x] = jpeg_f2u8(0.25f * (e2 - o2) + 128.5f);
        out[3 * 8 + x] = jpeg_f2u8(0.25f * (e3 + o3) + 128.5f);
        out[4 * 8 + x] = jpeg_f2u8(0.25f * (e3 - o3) + 128.5f);
    }
}

/* Exact 2x2 box-averaged 4x4 IDCT using top-left 4x4 DCT coefficients and pre-scaled q4. */
static void jpeg_idct4x4(const int16_t raw[16], const float q4[16], uint8_t out[16]) {
    uint16_t ac_or = 0;
    for (int i = 1; i < 16; i++) ac_or |= (uint16_t)raw[i];
    if (ac_or == 0u) {
        memset(out, jpeg_f2u8((float)raw[0] * q4[0] + 128.5f), 16);
        return;
    }
    float tmp[16];
    for (int v = 0; v < 4; v++) {
        float f0 = (float)raw[v * 4 + 0] * q4[v * 4 + 0];
        float f1 = (float)raw[v * 4 + 1] * q4[v * 4 + 1];
        float f2 = (float)raw[v * 4 + 2] * q4[v * 4 + 2];
        float f3 = (float)raw[v * 4 + 3] * q4[v * 4 + 3];
        float e0 = f0 + JPEG_C4 * f2, e1 = f0 - JPEG_C4 * f2;
        float o0 = JPEG_C2 * f1 + JPEG_C6 * f3, o1 = JPEG_C6 * f1 - JPEG_C2 * f3;
        tmp[v * 4 + 0] = e0 + o0;
        tmp[v * 4 + 1] = e1 + o1;
        tmp[v * 4 + 2] = e1 - o1;
        tmp[v * 4 + 3] = e0 - o0;
    }
    for (int x = 0; x < 4; x++) {
        float f0 = tmp[0 + x], f1 = tmp[4 + x], f2 = tmp[8 + x], f3 = tmp[12 + x];
        float e0 = f0 + JPEG_C4 * f2, e1 = f0 - JPEG_C4 * f2;
        float o0 = JPEG_C2 * f1 + JPEG_C6 * f3, o1 = JPEG_C6 * f1 - JPEG_C2 * f3;
        out[0  + x] = jpeg_f2u8((e0 + o0) + 128.5f);
        out[4  + x] = jpeg_f2u8((e1 + o1) + 128.5f);
        out[8  + x] = jpeg_f2u8((e1 - o1) + 128.5f);
        out[12 + x] = jpeg_f2u8((e0 - o0) + 128.5f);
    }
}

/* Exact 4x4 box-averaged 2x2 IDCT using top-left 2x2 DCT coefficients and pre-scaled q2. */
static void jpeg_idct2x2(const int16_t raw[4], const float q2[4], uint8_t out[4]) {
    float f00 = (float)raw[0] * q2[0];
    float f01 = (float)raw[1] * q2[1];
    float f10 = (float)raw[2] * q2[2];
    float f11 = (float)raw[3] * q2[3];
    float r00 = f00 + f01, r01 = f00 - f01;
    float r10 = f10 + f11, r11 = f10 - f11;
    out[0] = jpeg_f2u8((r00 + r10) + 128.5f);
    out[1] = jpeg_f2u8((r01 + r11) + 128.5f);
    out[2] = jpeg_f2u8((r00 - r10) + 128.5f);
    out[3] = jpeg_f2u8((r01 - r11) + 128.5f);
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

static int32_t g_jpeg_r[256], g_jpeg_b[256], g_jpeg_gb[256], g_jpeg_gr[256];
static pthread_once_t g_jpeg_ycc_once = PTHREAD_ONCE_INIT;

static void jpeg_init_ycc(void) {
    for (int i = 0; i < 256; i++) {
        g_jpeg_r[i]  = (int32_t)llround(1.402 * (i - 128.0));
        g_jpeg_b[i]  = (int32_t)llround(1.772 * (i - 128.0));
        g_jpeg_gb[i] = (int32_t)llround(0.344136 * (i - 128.0) * 65536.0);
        g_jpeg_gr[i] = (int32_t)llround(0.714136 * (i - 128.0) * 65536.0);
    }
}

static inline uint8_t jpeg_u8(int v) { return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); }

static inline int jpeg_g_off(int cb, int cr) {
    const uint32_t c_g = (512u << 16) - (uint32_t)g_jpeg_gb[cb] - (uint32_t)g_jpeg_gr[cr] + 32768u;
    return (int)(c_g >> 16) - 512;
}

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

static void jpeg_write_mcu(uint8_t *out, int w, int h, int ncomp,
                           int max_h, int max_v, int blk_dim, int mcu_w, int mcu_h,
                           int mx, int my, const jpeg_comp comps[4],
                           const uint8_t comp_mcu[4][32 * 32], int transform_mode) {
    const int nx = PGB_MIN(mcu_w, w - mx * mcu_w), ny = PGB_MIN(mcu_h, h - my * mcu_h);
    if (nx <= 0 || ny <= 0) return;
    const size_t out_row = (size_t)w * (size_t)ncomp;
    uint8_t *base = out + ((size_t)(my * mcu_h) * (size_t)w + (size_t)(mx * mcu_w)) * (size_t)ncomp;

    if (ncomp == 1 && transform_mode == 0) {
        const int y_stride = comps[0].hsamp * blk_dim;
        const uint8_t *src0 = comp_mcu[0];
        for (int py = 0; py < ny; py++, base += out_row, src0 += y_stride) {
            memcpy(base, src0, (size_t)nx);
        }
        return;
    }

    if (transform_mode == 1 && ncomp == 3) {
        if (max_h == 2 && max_v == 2 &&
            comps[0].hsamp == 2 && comps[0].vsamp == 2 &&
            comps[1].hsamp == 1 && comps[1].vsamp == 1 &&
            comps[2].hsamp == 1 && comps[2].vsamp == 1) {
            const int y_stride = 2 * blk_dim, c_stride = blk_dim;
            for (int py = 0; py < ny; py += 2) {
                const uint8_t *y0 = comp_mcu[0] + py * y_stride;
                const uint8_t *y1 = (py + 1 < ny) ? (y0 + y_stride) : NULL;
                const uint8_t *cbr = comp_mcu[1] + (py >> 1) * c_stride;
                const uint8_t *crr = comp_mcu[2] + (py >> 1) * c_stride;
                uint8_t *d0 = base + (size_t)py * out_row;
                uint8_t *d1 = y1 ? (d0 + out_row) : NULL;
                int px = 0;
                for (; px + 1 < nx; px += 2, d0 += 6) {
                    const int cb = cbr[px >> 1], cr = crr[px >> 1];
                    const int dr = g_jpeg_r[cr], dg = jpeg_g_off(cb, cr), db = g_jpeg_b[cb];
                    const int Y00 = y0[px], Y01 = y0[px + 1];
                    d0[0] = jpeg_u8(Y00 + dr); d0[1] = jpeg_u8(Y00 + dg); d0[2] = jpeg_u8(Y00 + db);
                    d0[3] = jpeg_u8(Y01 + dr); d0[4] = jpeg_u8(Y01 + dg); d0[5] = jpeg_u8(Y01 + db);
                    if (d1) {
                        const int Y10 = y1[px], Y11 = y1[px + 1];
                        d1[0] = jpeg_u8(Y10 + dr); d1[1] = jpeg_u8(Y10 + dg); d1[2] = jpeg_u8(Y10 + db);
                        d1[3] = jpeg_u8(Y11 + dr); d1[4] = jpeg_u8(Y11 + dg); d1[5] = jpeg_u8(Y11 + db);
                        d1 += 6;
                    }
                }
                if (px < nx) {
                    const int cb = cbr[px >> 1], cr = crr[px >> 1];
                    const int dr = g_jpeg_r[cr], dg = jpeg_g_off(cb, cr), db = g_jpeg_b[cb];
                    const int Y00 = y0[px];
                    d0[0] = jpeg_u8(Y00 + dr); d0[1] = jpeg_u8(Y00 + dg); d0[2] = jpeg_u8(Y00 + db);
                    if (d1) {
                        const int Y10 = y1[px];
                        d1[0] = jpeg_u8(Y10 + dr); d1[1] = jpeg_u8(Y10 + dg); d1[2] = jpeg_u8(Y10 + db);
                    }
                }
            }
            return;
        }
        if (max_h == 2 && max_v == 1 &&
            comps[0].hsamp == 2 && comps[0].vsamp == 1 &&
            comps[1].hsamp == 1 && comps[1].vsamp == 1 &&
            comps[2].hsamp == 1 && comps[2].vsamp == 1) {
            const int y_stride = 2 * blk_dim, c_stride = blk_dim;
            for (int py = 0; py < ny; py++) {
                const uint8_t *y0 = comp_mcu[0] + py * y_stride;
                const uint8_t *cbr = comp_mcu[1] + py * c_stride;
                const uint8_t *crr = comp_mcu[2] + py * c_stride;
                uint8_t *d0 = base + (size_t)py * out_row;
                int px = 0;
                for (; px + 1 < nx; px += 2, d0 += 6) {
                    const int cb = cbr[px >> 1], cr = crr[px >> 1];
                    const int dr = g_jpeg_r[cr], dg = jpeg_g_off(cb, cr), db = g_jpeg_b[cb];
                    const int Y00 = y0[px], Y01 = y0[px + 1];
                    d0[0] = jpeg_u8(Y00 + dr); d0[1] = jpeg_u8(Y00 + dg); d0[2] = jpeg_u8(Y00 + db);
                    d0[3] = jpeg_u8(Y01 + dr); d0[4] = jpeg_u8(Y01 + dg); d0[5] = jpeg_u8(Y01 + db);
                }
                if (px < nx) {
                    const int cb = cbr[px >> 1], cr = crr[px >> 1];
                    const int Y00 = y0[px];
                    d0[0] = jpeg_u8(Y00 + g_jpeg_r[cr]);
                    d0[1] = jpeg_u8(Y00 + jpeg_g_off(cb, cr));
                    d0[2] = jpeg_u8(Y00 + g_jpeg_b[cb]);
                }
            }
            return;
        }
        if (max_h == 1 && max_v == 1) {
            for (int py = 0; py < ny; py++) {
                const uint8_t *y0 = comp_mcu[0] + py * blk_dim;
                const uint8_t *cbr = comp_mcu[1] + py * blk_dim;
                const uint8_t *crr = comp_mcu[2] + py * blk_dim;
                uint8_t *d0 = base + (size_t)py * out_row;
                for (int px = 0; px < nx; px++, d0 += 3) {
                    const int Y = y0[px], cb = cbr[px], cr = crr[px];
                    d0[0] = jpeg_u8(Y + g_jpeg_r[cr]);
                    d0[1] = jpeg_u8(Y + jpeg_g_off(cb, cr));
                    d0[2] = jpeg_u8(Y + g_jpeg_b[cb]);
                }
            }
            return;
        }
    } else if (transform_mode == 2 && ncomp == 4) {
        if (max_h == 2 && max_v == 2 &&
            comps[0].hsamp == 2 && comps[0].vsamp == 2 &&
            comps[1].hsamp == 1 && comps[1].vsamp == 1 &&
            comps[2].hsamp == 1 && comps[2].vsamp == 1 &&
            comps[3].hsamp == 2 && comps[3].vsamp == 2) {
            const int y_stride = 2 * blk_dim, c_stride = blk_dim;
            for (int py = 0; py < ny; py += 2) {
                const uint8_t *y0 = comp_mcu[0] + py * y_stride;
                const uint8_t *y1 = (py + 1 < ny) ? (y0 + y_stride) : NULL;
                const uint8_t *cbr = comp_mcu[1] + (py >> 1) * c_stride;
                const uint8_t *crr = comp_mcu[2] + (py >> 1) * c_stride;
                const uint8_t *k0 = comp_mcu[3] + py * y_stride;
                const uint8_t *k1 = y1 ? (k0 + y_stride) : NULL;
                uint8_t *d0 = base + (size_t)py * out_row;
                uint8_t *d1 = y1 ? (d0 + out_row) : NULL;
                int px = 0;
                for (; px + 1 < nx; px += 2, d0 += 8) {
                    const int cb = cbr[px >> 1], cr = crr[px >> 1];
                    const int dr = g_jpeg_r[cr], dg = jpeg_g_off(cb, cr), db = g_jpeg_b[cb];
                    const int Y00 = y0[px], Y01 = y0[px + 1];
                    d0[0] = (uint8_t)(jpeg_u8(Y00 + dr) ^ 255);
                    d0[1] = (uint8_t)(jpeg_u8(Y00 + dg) ^ 255);
                    d0[2] = (uint8_t)(jpeg_u8(Y00 + db) ^ 255);
                    d0[3] = k0[px];
                    d0[4] = (uint8_t)(jpeg_u8(Y01 + dr) ^ 255);
                    d0[5] = (uint8_t)(jpeg_u8(Y01 + dg) ^ 255);
                    d0[6] = (uint8_t)(jpeg_u8(Y01 + db) ^ 255);
                    d0[7] = k0[px + 1];
                    if (d1) {
                        const int Y10 = y1[px], Y11 = y1[px + 1];
                        d1[0] = (uint8_t)(jpeg_u8(Y10 + dr) ^ 255);
                        d1[1] = (uint8_t)(jpeg_u8(Y10 + dg) ^ 255);
                        d1[2] = (uint8_t)(jpeg_u8(Y10 + db) ^ 255);
                        d1[3] = k1[px];
                        d1[4] = (uint8_t)(jpeg_u8(Y11 + dr) ^ 255);
                        d1[5] = (uint8_t)(jpeg_u8(Y11 + dg) ^ 255);
                        d1[6] = (uint8_t)(jpeg_u8(Y11 + db) ^ 255);
                        d1[7] = k1[px + 1];
                        d1 += 8;
                    }
                }
                if (px < nx) {
                    const int cb = cbr[px >> 1], cr = crr[px >> 1];
                    const int dr = g_jpeg_r[cr], dg = jpeg_g_off(cb, cr), db = g_jpeg_b[cb];
                    const int Y00 = y0[px];
                    d0[0] = (uint8_t)(jpeg_u8(Y00 + dr) ^ 255);
                    d0[1] = (uint8_t)(jpeg_u8(Y00 + dg) ^ 255);
                    d0[2] = (uint8_t)(jpeg_u8(Y00 + db) ^ 255);
                    d0[3] = k0[px];
                    if (d1) {
                        const int Y10 = y1[px];
                        d1[0] = (uint8_t)(jpeg_u8(Y10 + dr) ^ 255);
                        d1[1] = (uint8_t)(jpeg_u8(Y10 + dg) ^ 255);
                        d1[2] = (uint8_t)(jpeg_u8(Y10 + db) ^ 255);
                        d1[3] = k1[px];
                    }
                }
            }
            return;
        }
        if (max_h == 1 && max_v == 1) {
            for (int py = 0; py < ny; py++) {
                const uint8_t *y0 = comp_mcu[0] + py * blk_dim;
                const uint8_t *cbr = comp_mcu[1] + py * blk_dim;
                const uint8_t *crr = comp_mcu[2] + py * blk_dim;
                const uint8_t *k0 = comp_mcu[3] + py * blk_dim;
                uint8_t *d0 = base + (size_t)py * out_row;
                for (int px = 0; px < nx; px++, d0 += 4) {
                    const int Y = y0[px], cb = cbr[px], cr = crr[px];
                    d0[0] = (uint8_t)(jpeg_u8(Y + g_jpeg_r[cr]) ^ 255);
                    d0[1] = (uint8_t)(jpeg_u8(Y + jpeg_g_off(cb, cr)) ^ 255);
                    d0[2] = (uint8_t)(jpeg_u8(Y + g_jpeg_b[cb]) ^ 255);
                    d0[3] = k0[px];
                }
            }
            return;
        }
    }

    for (int py = 0; py < ny; py++) {
        uint8_t wide[4][32];
        const uint8_t *sv[4];
        for (int c = 0; c < ncomp; c++) {
            const uint8_t *row = comp_mcu[c] + jpeg_scale_idx(py, comps[c].vsamp, max_v) * (comps[c].hsamp * blk_dim);
            if (comps[c].hsamp == max_h) { sv[c] = row; continue; }
            for (int px = 0; px < nx; px++) wide[c][px] = row[jpeg_scale_idx(px, comps[c].hsamp, max_h)];
            sv[c] = wide[c];
        }
        uint8_t *dst = base + (size_t)py * out_row;
        if (transform_mode == 1 || transform_mode == 2) {
            const int inv = transform_mode == 2 ? 255 : 0;
            for (int px = 0; px < nx; px++, dst += ncomp) {
                const int Y = sv[0][px], cb = sv[1][px], cr = sv[2][px];
                dst[0] = (uint8_t)(jpeg_u8(Y + g_jpeg_r[cr]) ^ inv);
                dst[1] = (uint8_t)(jpeg_u8(Y + jpeg_g_off(cb, cr)) ^ inv);
                dst[2] = (uint8_t)(jpeg_u8(Y + g_jpeg_b[cb]) ^ inv);
                if (inv) dst[3] = sv[3][px];
            }
        } else if (ncomp == 1) {
            memcpy(dst, sv[0], (size_t)nx);
        } else {
            for (int px = 0; px < nx; px++, dst += ncomp)
                for (int c = 0; c < ncomp; c++) dst[c] = sv[c][px];
        }
    }
}

static inline bool jpeg_decode_baseline_block(jpeg_bitr *br, const jpeg_huff *dch, const jpeg_huff *ach,
                                              int *dc_pred, int scale, int16_t *blk) {
    int dc_cat = jpeg_decode_huff(br, dch);
    if (dc_cat < 0 || dc_cat > 15) return false;
    int dc_diff = dc_cat ? jpeg_extend(jpeg_get_bits(br, dc_cat), dc_cat) : 0;
    *dc_pred += dc_diff;
    if (scale == 1) {
        memset(blk, 0, 64u * sizeof(int16_t));
        blk[0] = jpeg_clamp_i16((int32_t)(*dc_pred));
        int k = 1;
        while (k < 64) {
            int rs = jpeg_decode_huff(br, ach);
            if (rs < 0) return false;
            if (rs == 0x00) break;
            int run = rs >> 4, sz = rs & 15;
            k += run;
            if (k >= 64) break;
            if (sz > 0) {
                int ac_v = jpeg_extend(jpeg_get_bits(br, sz), sz);
                blk[k_jpeg_zz[k]] = jpeg_clamp_i16((int32_t)ac_v);
            }
            k++;
        }
    } else if (scale == 2) {
        memset(blk, 0, 16u * sizeof(int16_t));
        blk[0] = jpeg_clamp_i16((int32_t)(*dc_pred));
        int k = 1;
        while (k < 64) {
            int rs = jpeg_decode_huff(br, ach);
            if (rs < 0) return false;
            if (rs == 0x00) break;
            int run = rs >> 4, sz = rs & 15;
            k += run;
            if (k >= 64) break;
            if (sz > 0) {
                if (k <= 24 && k_jpeg_zz4[k] >= 0) {
                    int ac_v = jpeg_extend(jpeg_get_bits(br, sz), sz);
                    blk[k_jpeg_zz4[k]] = jpeg_clamp_i16((int32_t)ac_v);
                } else {
                    jpeg_skip_bits(br, sz);
                }
            }
            k++;
        }
    } else {
        blk[0] = jpeg_clamp_i16((int32_t)(*dc_pred));
        blk[1] = blk[2] = blk[3] = 0;
        int k = 1;
        while (k < 64) {
            int rs = jpeg_decode_huff(br, ach);
            if (rs < 0) return false;
            if (rs == 0x00) break;
            int run = rs >> 4, sz = rs & 15;
            k += run;
            if (k >= 64) break;
            if (sz > 0) {
                if (k <= 4 && k_jpeg_zz2[k] >= 0) {
                    int ac_v = jpeg_extend(jpeg_get_bits(br, sz), sz);
                    blk[k_jpeg_zz2[k]] = jpeg_clamp_i16((int32_t)ac_v);
                } else {
                    jpeg_skip_bits(br, sz);
                }
            }
            k++;
        }
    }
    return true;
}

static void jpeg_prepare_scaled_qt(const uint16_t qt[4][64], const bool qt_valid[4],
                                   float q4[4][16], float q2[4][4]) {
    static const float w4[4] = { JPEG_C4, JPEG_C1, JPEG_C2, JPEG_C3 };
    static const float w2[2] = { JPEG_C4, JPEG_W2_1 };
    for (int t = 0; t < 4; t++) {
        if (!qt_valid[t]) continue;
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

static inline void jpeg_run_block_idct(const int16_t *sc, int scale, int qt_id,
                                       const uint16_t qt[4][64], const float q4[4][16], const float q2[4][4],
                                       uint8_t *dst_comp, int bh, int bv, int hs, int blk_dim) {
    uint8_t blk[64];
    if (scale == 1) jpeg_idct8x8(sc, qt[qt_id], blk);
    else if (scale == 2) jpeg_idct4x4(sc, q4[qt_id], blk);
    else jpeg_idct2x2(sc, q2[qt_id], blk);
    int stride = hs * blk_dim;
    for (int ry = 0; ry < blk_dim; ry++) {
        memcpy(dst_comp + (bv * blk_dim + ry) * stride + bh * blk_dim, blk + ry * blk_dim, (size_t)blk_dim);
    }
}

typedef struct jpeg_par_ctx {
    uint8_t *out;
    int out_w, out_h, ncomp;
    int max_h, max_v, blk_dim, out_mcu_w, out_mcu_h;
    int mcus_x, scale, transform_mode;
    int blk_stride, mcu_i16;
    const jpeg_comp *comps;
    const uint16_t (*qt)[64];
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

static void jpeg_stripe_row_task(int idx, int wid, void *v) {
    (void)wid;
    const jpeg_par_ctx *c = (const jpeg_par_ctx *)v;
    int n_valid = c->row_valid[idx];
    if (n_valid <= 0) return;
    int my = c->my0 + idx;
    const int16_t *row_ptr = c->stripe + (size_t)idx * (size_t)c->mcus_x * (size_t)c->mcu_i16;
    uint8_t comp_mcu[4][32 * 32];
    for (int mx = 0; mx < n_valid; mx++) {
        const int16_t *mp = row_ptr + (size_t)mx * (size_t)c->mcu_i16;
        for (int ci = 0; ci < c->ncomp; ci++) {
            int hs = c->comps[ci].hsamp, vs = c->comps[ci].vsamp;
            int qid = c->comps[ci].qt_id;
            for (int bv = 0; bv < vs; bv++) {
                for (int bh = 0; bh < hs; bh++) {
                    jpeg_run_block_idct(mp, c->scale, qid, c->qt, c->q4, c->q2,
                                        comp_mcu[ci], bh, bv, hs, c->blk_dim);
                    mp += c->blk_stride;
                }
            }
        }
        jpeg_write_mcu(c->out, c->out_w, c->out_h, c->ncomp, c->max_h, c->max_v,
                       c->blk_dim, c->out_mcu_w, c->out_mcu_h, mx, my, c->comps, comp_mcu, c->transform_mode);
    }
}

static void jpeg_prog_row_task(int my, int wid, void *v) {
    (void)wid;
    const jpeg_par_ctx *c = (const jpeg_par_ctx *)v;
    uint8_t comp_mcu[4][32 * 32];
    for (int mx = 0; mx < c->mcus_x; mx++) {
        for (int ci = 0; ci < c->ncomp; ci++) {
            int hs = c->comps[ci].hsamp, vs = c->comps[ci].vsamp;
            int abx = c->alloc_bx[ci];
            int qid = c->comps[ci].qt_id;
            for (int bv = 0; bv < vs; bv++) {
                for (int bh = 0; bh < hs; bh++) {
                    size_t bx = (size_t)mx * (size_t)hs + (size_t)bh;
                    size_t by = (size_t)my * (size_t)vs + (size_t)bv;
                    const int16_t *sc = c->coeffs[ci] + (by * (size_t)abx + bx) * 64u;
                    if (c->scale == 1) {
                        jpeg_run_block_idct(sc, 1, qid, c->qt, c->q4, c->q2,
                                            comp_mcu[ci], bh, bv, hs, 8);
                    } else if (c->scale == 2) {
                        int16_t sub16[16];
                        for (int rr = 0; rr < 4; rr++) memcpy(sub16 + rr * 4, sc + rr * 8, 4u * sizeof(int16_t));
                        jpeg_run_block_idct(sub16, 2, qid, c->qt, c->q4, c->q2,
                                            comp_mcu[ci], bh, bv, hs, 4);
                    } else {
                        int16_t sub4[4] = { sc[0], sc[1], sc[8], sc[9] };
                        jpeg_run_block_idct(sub4, 4, qid, c->qt, c->q4, c->q2,
                                            comp_mcu[ci], bh, bv, hs, 2);
                    }
                }
            }
        }
        jpeg_write_mcu(c->out, c->out_w, c->out_h, c->ncomp, c->max_h, c->max_v,
                       c->blk_dim, c->out_mcu_w, c->out_mcu_h, mx, my, c->comps, comp_mcu, c->transform_mode);
    }
}

int pgb_decode_dct(const uint8_t *src, size_t len, int color_transform, int nthreads,
                   pgb_image_info *info, uint8_t **out_data, size_t *out_len) {
    if (len < 4 || src[0] != 0xFF || src[1] != 0xD8) return -1;
    pthread_once(&g_jpeg_ycc_once, jpeg_init_ycc);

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
            if (w <= 0 || h <= 0 || (uint64_t)w * (uint64_t)h > 100000000ULL || ncomp < 1 || ncomp > 4) goto fail;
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
    }
    int out_w = (w + scale - 1) / scale;
    int out_h = (h + scale - 1) / scale;
    int blk_dim = 8 / scale;
    int out_mcu_w = max_h * blk_dim;
    int out_mcu_h = max_v * blk_dim;

    size_t out_sz = (size_t)out_w * (size_t)out_h * (size_t)ncomp;
    uint8_t *out = (uint8_t *)calloc(out_sz, 1);
    if (!out) goto fail;

    float q4[4][16], q2[4][4];
    if (scale > 1) jpeg_prepare_scaled_qt(qt, qt_valid, q4, q2);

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

    if (baseline_single_scan) {
        jpeg_bitr br = { src + pos, src + len, 0, 0, false };
        int mcu_count = 0;
        int dummy_eob = 0;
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
            bool eof_err = false;
            for (int my0 = 0; my0 < mcus_y && !eof_err; my0 += stripe_rows) {
                int nrows = PGB_MIN(stripe_rows, mcus_y - my0);
                for (int r = 0; r < nrows; r++) {
                    if (eof_err) { row_valid[r] = 0; continue; }
                    int16_t *row_ptr = stripe + (size_t)r * (size_t)mcus_x * (size_t)mcu_i16;
                    int ok_mx = 0;
                    for (int mx = 0; mx < mcus_x; mx++) {
                        if (restart_interval > 0 && mcu_count > 0 && (mcu_count % restart_interval) == 0) {
                            jpeg_handle_restart(&br, comps, ncomp, &dummy_eob);
                        }
                        int16_t *mp = row_ptr + (size_t)mx * (size_t)mcu_i16;
                        bool mcu_ok = true;
                        for (int c = 0; c < ncomp && mcu_ok; c++) {
                            int hs = comps[c].hsamp, vs = comps[c].vsamp;
                            const jpeg_huff *dch = &dc_huff[comps[c].dc_id];
                            const jpeg_huff *ach = &ac_huff[comps[c].ac_id];
                            for (int bv = 0; bv < vs && mcu_ok; bv++) {
                                for (int bh = 0; bh < hs; bh++) {
                                    if (!jpeg_decode_baseline_block(&br, dch, ach, &comps[c].dc_pred, scale, mp)) {
                                        mcu_ok = false;
                                        break;
                                    }
                                    mp += blk_stride;
                                }
                            }
                        }
                        if (!mcu_ok) { eof_err = true; break; }
                        ok_mx++;
                        mcu_count++;
                    }
                    row_valid[r] = ok_mx;
                }
                jpeg_par_ctx pctx = {
                    out, out_w, out_h, ncomp, max_h, max_v, blk_dim, out_mcu_w, out_mcu_h,
                    mcus_x, scale, transform_mode, blk_stride, mcu_i16,
                    comps, qt, q4, q2, stripe, row_valid, my0, NULL, NULL
                };
                pgb_parallel_for_work(nrows, nthreads, (uint64_t)nrows * (uint64_t)out_mcu_h * (uint64_t)out_w * 2u, jpeg_stripe_row_task, &pctx);
            }
            free(stripe);
            free(row_valid);
        } else {
            uint8_t comp_mcu[4][32 * 32];
            for (int my = 0; my < mcus_y; my++) {
                for (int mx = 0; mx < mcus_x; mx++) {
                    if (restart_interval > 0 && mcu_count > 0 && (mcu_count % restart_interval) == 0) {
                        jpeg_handle_restart(&br, comps, ncomp, &dummy_eob);
                    }
                    for (int c = 0; c < ncomp; c++) {
                        int hs = comps[c].hsamp, vs = comps[c].vsamp;
                        const jpeg_huff *dch = &dc_huff[comps[c].dc_id];
                        const jpeg_huff *ach = &ac_huff[comps[c].ac_id];
                        int qid = comps[c].qt_id;
                        for (int bv = 0; bv < vs; bv++) {
                            for (int bh = 0; bh < hs; bh++) {
                                int16_t raw[64];
                                if (!jpeg_decode_baseline_block(&br, dch, ach, &comps[c].dc_pred, scale, raw)) {
                                    goto done_decode;
                                }
                                jpeg_run_block_idct(raw, scale, qid, qt, q4, q2,
                                                    comp_mcu[c], bh, bv, hs, blk_dim);
                            }
                        }
                    }
                    jpeg_write_mcu(out, out_w, out_h, ncomp, max_h, max_v, blk_dim, out_mcu_w, out_mcu_h,
                                   mx, my, comps, comp_mcu, transform_mode);
                    mcu_count++;
                }
            }
        }
    } else {
        /* Dequantize accumulated progressive / multi-scan DCT coefficients and run IDCT */
        jpeg_par_ctx pctx = {
            out, out_w, out_h, ncomp, max_h, max_v, blk_dim, out_mcu_w, out_mcu_h,
            mcus_x, scale, transform_mode, blk_stride, mcu_i16,
            comps, qt, q4, q2, NULL, NULL, 0, coeffs, alloc_bx
        };
        pgb_parallel_for_work(mcus_y, nthreads, (uint64_t)out_w * (uint64_t)out_h * 2u, jpeg_prog_row_task, &pctx);
    }

done_decode:
    for (int c = 0; c < 4; c++) free(coeffs[c]);
    if (info) { info->w = out_w; info->h = out_h; info->ncomp = ncomp; }
    *out_data = out;
    *out_len = out_sz;
    return 0;

fail:
    for (int c = 0; c < 4; c++) free(coeffs[c]);
    return -1;
}
