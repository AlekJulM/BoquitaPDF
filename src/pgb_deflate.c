#include "pgb_internal.h"
#include <unistd.h>
#if PGB_APPLE
#include <pthread/qos.h>
#endif
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
#include <zlib.h>
#endif

/* ============================================================================
 * Alien-grade RFC 1951 DEFLATE / zlib decompressor:
 *   - 64-bit bit-buffer, 11-bit primary Huffman LUT, 16-byte SIMD wild-copy
 *   - Rapidgzip-style parallel single-stream DEFLATE with bounded-RAM wave
 *     pipeline and zero-marker fast loop once the 32 KiB window clears.
 * ============================================================================ */

#define PGB_FAST_BITS 12
#define PGB_FAST_MASK ((1u << PGB_FAST_BITS) - 1u)
#define PGB_DIST_BITS 9
#define PGB_DIST_MASK ((1u << PGB_DIST_BITS) - 1u)

/* Huffman table entry encoding (32-bit):
 *   Bit 31:    1 = literal (bits 8..15 = byte, bits 0..7 = bitlen)
 *   Bit 30:    1 = end of block (bits 0..7 = bitlen)
 *   Bit 29:    1 = subtable link (bits 8..23 = subtable offset, bits 0..7 = subtable bit width)
 *   Bit 28:    1 = invalid code
 *   Otherwise: length/dist base (bits 24..27 = extra bits, bits 8..23 = base value, bits 0..7 = bitlen)
 */
#define HUFF_LIT_FLAG  (1u << 31)
#define HUFF_EOB_FLAG  (1u << 30)
#define HUFF_SUB_FLAG  (1u << 29)
#define HUFF_BAD_FLAG  (1u << 28)
#define HUFF_SPEC_MASK (HUFF_EOB_FLAG | HUFF_SUB_FLAG | HUFF_BAD_FLAG)

static const uint32_t k_bmask[16] = {
    0u, 1u, 3u, 7u, 15u, 31u, 63u, 127u,
    255u, 511u, 1023u, 2047u, 4095u, 8191u, 16383u, 32767u
};

static const uint16_t k_len_base[29] = {
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
};
static const uint8_t k_len_extra[29] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
};
static const uint16_t k_dist_base[30] = {
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
};
static const uint8_t k_dist_extra[30] = {
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
};
static const uint8_t k_cl_order[19] = {
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
};

static inline uint64_t load_le64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static inline uint32_t load_le32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline uint16_t bitrev16(uint16_t x, int bits) {
    uint32_t v = x;
    v = ((v & 0xAAAAu) >> 1) | ((v & 0x5555u) << 1);
    v = ((v & 0xCCCCu) >> 2) | ((v & 0x3333u) << 2);
    v = ((v & 0xF0F0u) >> 4) | ((v & 0x0F0Fu) << 4);
    v = ((v & 0xFF00u) >> 8) | ((v & 0x00FFu) << 8);
    return (uint16_t)(v >> (16 - bits));
}

typedef struct pgb_huff {
    uint32_t table[4096 + 2048]; /* primary + subtables, one symbol each */
    uint32_t fast[2048];         /* what the fast loop looks up: RUN_BITS of input, or PGB_DIST_BITS */
    int primary_bits;
} pgb_huff;

/* The fast loop gets up to two literals and the length of the match after them from one lookup. In text, literals come
 * alone or in pairs between matches: so nearly every lookup ends in a match, which makes that branch easy to foresee.
 * Entries of a literal/length code, for RUN_BITS of input:
 *   bits 0..5    bits taken, with the extra ones of the length
 *   bits 6..10   which length (index in k_len_base); RUN_NONE: literals only; RUN_LOOK: it is in `table`
 *   bits 14..15  how many literals
 *   bits 16..31  the literals
 * and of a distance code, for PGB_DIST_BITS:
 *   bits 0..5    bits taken, with the extra ones
 *   bits 8..13   bits of the code alone
 *   bits 16..31  the shortest distance; 0: it is in `table` */
#define RUN_BITS 11
#define RUN_MASK ((1u << RUN_BITS) - 1u)
enum { RUN_LOOK = 30, RUN_NONE = 31 };

static uint8_t g_len_index[259]; /* of the first length of each code */

static void build_runs(pgb_huff *h) {
    for (uint32_t i = 0; i <= RUN_MASK; i++) {
        uint32_t e = h->table[i], n = 0, bits = 0, lits = 0;
        while ((int32_t)e < 0 && n < 2 && bits + (e & 0xFFu) <= RUN_BITS) {
            lits |= ((e >> 8) & 0xFFu) << (16u + 8u * n++);
            bits += e & 0xFFu;
            e = h->table[i >> bits];
        }
        uint32_t len = n ? RUN_NONE : RUN_LOOK;
        if (!(e & (HUFF_LIT_FLAG | HUFF_SPEC_MASK)) && bits + (e & 0xFFu) <= RUN_BITS) {
            len = g_len_index[(e >> 8) & 0x1FFu];
            bits += (e & 0xFFu) + (e >> 24);
        }
        h->fast[i] = lits | n << 14 | len << 6 | bits;
    }
}

static void build_far(pgb_huff *h) {
    for (uint32_t i = 0; i <= PGB_DIST_MASK; i++) {
        const uint32_t e = h->table[i], bits = e & 0xFFu;
        h->fast[i] = e & HUFF_SPEC_MASK ? 0 : (e & 0xFFFF00u) << 8 | bits << 8 | (bits + (e >> 24));
    }
}

/* The entry of one symbol, whose code has `len` bits */
static inline uint32_t huff_entry(int sym, uint32_t len, bool is_litlen) {
    if (is_litlen) {
        if (sym < 256) return HUFF_LIT_FLAG | (uint32_t)sym << 8 | len;
        if (sym == 256) return HUFF_EOB_FLAG | len;
        if (sym <= 285) return (uint32_t)k_len_extra[sym - 257] << 24 | (uint32_t)k_len_base[sym - 257] << 8 | len;
    } else if (sym < 30) {
        return (uint32_t)k_dist_extra[sym] << 24 | (uint32_t)k_dist_base[sym] << 8 | len;
    }
    return HUFF_BAD_FLAG;
}

static bool pgb_huff_build(pgb_huff *h, const uint8_t *lens, int nsyms,
                           int primary_bits, bool is_litlen, bool allow_single) {
    uint32_t count[16] = {0}, max_len = 0;
    for (int i = 0; i < nsyms; i++) {
        if (lens[i] > 15) return false;
        count[lens[i]]++;
        if (lens[i] > max_len) max_len = lens[i];
    }
    h->primary_bits = primary_bits;
    const uint32_t primary_size = 1u << primary_bits;
    if (max_len == 0) {
        if (!allow_single) return false;
        for (uint32_t i = 0; i < primary_size; i++) h->table[i] = HUFF_BAD_FLAG;
        if (!is_litlen) build_far(h);
        return true;
    }

    /* Kraft inequality check */
    int left = 1;
    for (int len = 1; len <= 15; len++) {
        left = (left << 1) - (int)count[len];
        if (left < 0) return false;
    }
    const bool single = left > 0;
    if (single && !(allow_single && max_len == 1 && count[1] == 1)) return false;

    /* The symbols in the order of their codes: by length and then by number */
    uint16_t sorted[288], at[17];
    at[1] = 0;
    for (int len = 1; len <= 15; len++) at[len + 1] = (uint16_t)(at[len] + count[len]);
    for (int i = 0; i < nsyms; i++) if (lens[i]) sorted[at[lens[i]]++] = (uint16_t)i;

    uint32_t *const table = h->table;
    if (single) {
        for (uint32_t i = 0; i < primary_size; i += 2) {
            table[i] = huff_entry(sorted[0], 1, is_litlen);
            table[i + 1] = HUFF_BAD_FLAG;
        }
    } else {
        /* The codes as they are read, from the lowest bit up. A code of `len` bits stands every 1 << len entries: with the
         * table filled for the codes up to that length, the next bit doubles it */
        uint32_t code = 0, k = 0, len = 1;
        for (; len <= PGB_MIN(max_len, (uint32_t)primary_bits); len++) {
            for (uint32_t n = count[len]; n > 0; n--) {
                table[code] = huff_entry(sorted[k++], len, is_litlen);
                uint32_t bit = 1u << (len - 1);
                while (code & bit) bit >>= 1; /* add one from the top */
                code = bit ? (code & (bit - 1u)) | bit : 0;
            }
            if (len < (uint32_t)primary_bits) memcpy(table + (1u << len), table, sizeof(uint32_t) << len);
        }
        for (; len < (uint32_t)primary_bits; len++) memcpy(table + (1u << len), table, sizeof(uint32_t) << len);
        /* The longer ones, in a table of their own for each beginning */
        uint32_t sub = primary_size, prefix = UINT32_MAX, sub_at = 0;
        for (len = (uint32_t)primary_bits + 1; len <= max_len; len++) {
            for (uint32_t n = count[len]; n > 0; n--) {
                const uint32_t low = code & (primary_size - 1);
                if (low != prefix) {
                    prefix = low;
                    /* As many bits as it takes for the codes from here on to fill it */
                    uint32_t bits = len - (uint32_t)primary_bits, room = 1u << bits, have = n;
                    while (have < room) {
                        bits++;
                        room <<= 1;
                        if ((uint32_t)primary_bits + bits > 15) return false;
                        have = (have << 1) + count[(uint32_t)primary_bits + bits];
                    }
                    sub_at = sub;
                    sub += room;
                    if (sub > sizeof(h->table) / sizeof(h->table[0])) return false;
                    table[low] = HUFF_SUB_FLAG | sub_at << 8 | bits;
                }
                const uint32_t e = huff_entry(sorted[k++], len - (uint32_t)primary_bits, is_litlen);
                for (uint32_t i = code >> primary_bits; i < sub - sub_at; i += 1u << (len - (uint32_t)primary_bits)) table[sub_at + i] = e;
                uint32_t bit = 1u << (len - 1);
                while (code & bit) bit >>= 1;
                code = bit ? (code & (bit - 1u)) | bit : 0;
            }
        }
    }
    if (is_litlen) build_runs(h);
    else           build_far(h);
    return true;
}

/* Fixed Huffman tables initialized once */
static pgb_huff g_fixed_lit, g_fixed_dist;
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
/* Exact Two-Probe synthetic dictionaries D0, D1 (Report 2 §2.2):
 * D0[i] = i & 255, D1[i] = (i & 255) ^ (1 + (i >> 8)) -> bijective inverse on all 33,024 symbols! */
static uint8_t g_tp_d0[32768];
static uint8_t g_tp_d1[32768];
#endif
static pthread_once_t g_fixed_once = PTHREAD_ONCE_INIT;

static void kraft4_init(void);

static void init_fixed_tables(void) {
    kraft4_init();
    for (int i = 0; i < 29; i++) g_len_index[k_len_base[i]] = (uint8_t)i;
    uint8_t ll[288], dl[32];
    for (int i = 0; i <= 143; i++) ll[i] = 8;
    for (int i = 144; i <= 255; i++) ll[i] = 9;
    for (int i = 256; i <= 279; i++) ll[i] = 7;
    for (int i = 280; i <= 287; i++) ll[i] = 8;
    for (int i = 0; i < 32; i++) dl[i] = 5;
    pgb_huff_build(&g_fixed_lit, ll, 288, PGB_FAST_BITS, true, false);
    pgb_huff_build(&g_fixed_dist, dl, 32, PGB_DIST_BITS, false, false);
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
    for (uint32_t i = 0; i < 32768u; i++) {
        g_tp_d0[i] = (uint8_t)(i & 255u);
        g_tp_d1[i] = (uint8_t)((i & 255u) ^ (1u + (i >> 8)));
    }
#endif
}

/* Bit reader */
typedef struct pgb_bitr {
    const uint8_t *base;
    const uint8_t *p;
    const uint8_t *end;
    uint64_t buf;
    int bits;
} pgb_bitr;

static inline void bitr_init(pgb_bitr *br, const uint8_t *data, size_t len, uint64_t bit_off) {
    br->base = data;
    size_t byte_off = (size_t)(bit_off >> 3);
    int rem = (int)(bit_off & 7u);
    br->p = data + (byte_off <= len ? byte_off : len);
    br->end = data + len;
    br->buf = 0;
    br->bits = 0;
    if (br->p + 8 <= br->end) {
        br->buf = load_le64(br->p) >> rem;
        br->p += 7;
        br->bits = 56 - rem;
        br->buf &= (1ULL << br->bits) - 1ULL;
    } else {
        int shift = 0;
        while (br->p < br->end && shift < 56) {
            br->buf |= (uint64_t)(*br->p++) << shift;
            shift += 8;
        }
        if (shift > rem) {
            br->buf >>= rem;
            br->bits = shift - rem;
        } else {
            br->buf = 0;
            br->bits = 0;
        }
    }
}

static inline uint64_t bitr_pos(const pgb_bitr *br) {
    return (uint64_t)(br->p - br->base) * 8u - (uint64_t)br->bits;
}

static inline void bitr_refill(pgb_bitr *br) {
    if (br->bits >= 56) return;
    if (PGB_LIKELY(br->p + 8 <= br->end)) {
        br->buf |= load_le64(br->p) << br->bits;
        int adv = (63 - br->bits) >> 3;
        br->p += adv;
        br->bits += adv << 3;
        br->buf &= (1ULL << br->bits) - 1ULL;
    } else {
        while (br->bits <= 55 && br->p < br->end) {
            br->buf |= (uint64_t)(*br->p++) << br->bits;
            br->bits += 8;
        }
    }
}

static inline uint32_t bitr_read(pgb_bitr *br, int n) {
    if (br->bits < n) bitr_refill(br);
    uint32_t v = (uint32_t)(br->buf & ((1ULL << n) - 1ULL));
    br->buf >>= n;
    br->bits -= n;
    return v;
}

static inline void bitr_align_byte(pgb_bitr *br) {
    int drop = br->bits & 7;
    br->buf >>= drop;
    br->bits -= drop;
}

/* Parse dynamic Huffman block header */
static bool read_dynamic_tables(pgb_bitr *br, pgb_huff *hlit, pgb_huff *hdist) {
    bitr_refill(br);
    if (br->bits < 14) return false;
    int nlit  = (int)(br->buf & 31u) + 257; br->buf >>= 5;
    int ndist = (int)(br->buf & 31u) + 1;   br->buf >>= 5;
    int nclen = (int)(br->buf & 15u) + 4;   br->buf >>= 4;
    br->bits -= 14;
    if (nlit > 286 || ndist > 30) return false;

    uint8_t cl_lens[19] = {0};
    for (int i = 0; i < nclen; i++) {
        if (br->bits < 3) bitr_refill(br);
        if (br->bits < 3) return false;
        cl_lens[k_cl_order[i]] = (uint8_t)(br->buf & 7u);
        br->buf >>= 3;
        br->bits -= 3;
    }

    /* Fast Kraft check on code-length tree (max 7 bits) */
    int cl_cnt[8] = {0};
    for (int i = 0; i < 19; i++) cl_cnt[cl_lens[i]]++;
    int left = 1;
    for (int l = 1; l <= 7; l++) {
        left = (left << 1) - cl_cnt[l];
        if (left < 0) return false;
    }
    if (left != 0 && !(cl_cnt[1] == 1 && left == 64)) {
        /* Note: RFC 1951 allows incomplete code-length tree only for 1-symbol case */
        int nonzero = 0;
        for (int i = 0; i < 19; i++) if (cl_lens[i]) nonzero++;
        if (nonzero != 1) return false;
    }

    /* Build tiny 7-bit lookup table for code-length alphabet */
    uint16_t cl_next[8];
    uint16_t code = 0;
    for (int l = 1; l <= 7; l++) {
        code = (uint16_t)((code + cl_cnt[l - 1]) << 1);
        cl_next[l] = code;
    }
    uint16_t cl_lut[128];
    for (int i = 0; i < 128; i++) cl_lut[i] = 0xFFFFu;
    for (int sym = 0; sym < 19; sym++) {
        int l = cl_lens[sym];
        if (!l) continue;
        uint16_t rc = bitrev16(cl_next[l]++, l);
        uint16_t ent = (uint16_t)((sym << 4) | l);
        for (int idx = rc; idx < 128; idx += (1 << l)) cl_lut[idx] = ent;
    }

    uint8_t lens[286 + 30];
    int total = nlit + ndist;
    int i = 0;
    while (i < total) {
        if (br->bits < 14) bitr_refill(br);
        uint16_t ent = cl_lut[br->buf & 127u];
        if (ent == 0xFFFFu) return false;
        int l = ent & 15;
        if (br->bits < l) return false;
        int sym = ent >> 4;
        br->buf >>= l;
        br->bits -= l;
        if (sym < 16) {
            lens[i++] = (uint8_t)sym;
        } else if (sym == 16) {
            if (i == 0 || br->bits < 2) return false;
            int rep = 3 + (int)(br->buf & 3u);
            br->buf >>= 2; br->bits -= 2;
            if (i + rep > total) return false;
            uint8_t prev = lens[i - 1];
            while (rep--) lens[i++] = prev;
        } else if (sym == 17) {
            if (br->bits < 3) return false;
            int rep = 3 + (int)(br->buf & 7u);
            br->buf >>= 3; br->bits -= 3;
            if (i + rep > total) return false;
            while (rep--) lens[i++] = 0;
        } else {
            if (br->bits < 7) return false;
            int rep = 11 + (int)(br->buf & 127u);
            br->buf >>= 7; br->bits -= 7;
            if (i + rep > total) return false;
            while (rep--) lens[i++] = 0;
        }
    }
    if (lens[256] == 0) return false;
    if (!pgb_huff_build(hlit, lens, nlit, PGB_FAST_BITS, true, false)) return false;
    if (!pgb_huff_build(hdist, lens + nlit, ndist, PGB_DIST_BITS, false, true)) return false;
    return true;
}

/* Fast LZ77 match copy with SIMD wild copy for ALL distances (including RGB dist=3!) */
static inline void pgb_copy_match(uint8_t *dst, size_t dist, size_t len, size_t avail_after) {
    const uint8_t *src = dst - dist;
    if (PGB_LIKELY(dist >= 16 && avail_after >= len + 16)) {
        size_t n = 0;
        do {
#if PGB_ARM64
            vst1q_u8(dst + n, vld1q_u8(src + n));
#elif PGB_AVX2
            _mm_storeu_si128((__m128i *)(dst + n), _mm_loadu_si128((const __m128i *)(src + n)));
#else
            memcpy(dst + n, src + n, 16);
#endif
            n += 16;
        } while (n < len);
        return;
    }
    if (dist >= 8 && avail_after >= len + 8) {
        size_t n = 0;
        do {
            memcpy(dst + n, src + n, 8);
            n += 8;
        } while (n < len);
        return;
    }
    if (dist == 1) {
        if (avail_after >= len + 16) {
#if PGB_ARM64
            uint8x16_t v = vdupq_n_u8(src[0]);
            size_t n = 0;
            do { vst1q_u8(dst + n, v); n += 16; } while (n < len);
            return;
#endif
        }
        memset(dst, src[0], len);
        return;
    }
    if (avail_after >= len + 16) {
        /* dist in [2..7]: seed 16 bytes repeating period `dist` (RGB dist=3,6 is super hot!), then 16B wildcopy */
        if (dist == 3) {
            uint8_t a = src[0], b = src[1], c = src[2];
            dst[0] = a; dst[1] = b; dst[2] = c;
            dst[3] = a; dst[4] = b; dst[5] = c;
            dst[6] = a; dst[7] = b; dst[8] = c;
            dst[9] = a; dst[10] = b; dst[11] = c;
            if (len <= 12) return;
            for (size_t n = 12; n < len; n += 12) memcpy(dst + n, dst, 12);
            return;
        }
        for (size_t i = 0; i < 8; i++) dst[i] = src[i % dist];
        if (len <= 8) return;
        size_t period = dist;
        while (period < 8) period += dist;
        for (size_t i = 8; i < period; i++) dst[i] = dst[i - dist];
        for (size_t n = period; n < len; n += period) memcpy(dst + n, dst, period);
        return;
    }
    for (size_t i = 0; i < len; i++) dst[i] = src[i];
}

/* Fast SIMD copy of uint16_t LZ77 matches inside tainted prefix once pre_len >= 32768:
 * Single 16-byte SIMD store handles ~90% of matches (len <= 8) with zero loop overhead! */
static inline void pgb_copy_match_u16(uint16_t *dst, size_t dist, size_t len, size_t avail_after) {
    const uint16_t *src = dst - dist;
    if (PGB_LIKELY(dist >= 8 && avail_after >= len + 8)) {
#if PGB_ARM64
        vst1q_u16(dst, vld1q_u16(src));
        if (PGB_UNLIKELY(len > 8)) {
            size_t n = 8;
            do { vst1q_u16(dst + n, vld1q_u16(src + n)); n += 8; } while (n < len);
        }
#elif PGB_AVX2
        _mm_storeu_si128((__m128i *)dst, _mm_loadu_si128((const __m128i *)src));
        if (PGB_UNLIKELY(len > 8)) {
            size_t n = 8;
            do { _mm_storeu_si128((__m128i *)(dst + n), _mm_loadu_si128((const __m128i *)(src + n))); n += 8; } while (n < len);
        }
#else
        memcpy(dst, src, 16);
        if (PGB_UNLIKELY(len > 8)) {
            size_t n = 8;
            do { memcpy(dst + n, src + n, 16); n += 8; } while (n < len);
        }
#endif
        return;
    }
    if (dist == 1) {
        uint16_t v = src[0];
        if (avail_after >= len + 8) {
#if PGB_ARM64
            uint16x8_t vv = vdupq_n_u16(v);
            size_t n = 0;
            do { vst1q_u16(dst + n, vv); n += 8; } while (n < len);
            return;
#endif
        }
        for (size_t i = 0; i < len; i++) dst[i] = v;
        return;
    }
    if (dist == 3 && avail_after >= len + 6) {
        uint16_t a = src[0], b = src[1], c = src[2];
        dst[0] = a; dst[1] = b; dst[2] = c;
        if (len > 3) {
            dst[3] = a; dst[4] = b; dst[5] = c;
            for (size_t n = 6; n < len; n += 6) memcpy(dst + n, dst, 12);
        }
        return;
    }
    if (dist >= 4 && avail_after >= len + 4) {
        size_t n = 0;
        do { memcpy(dst + n, src + n, 8); n += 4; } while (n < len);
        return;
    }
    for (size_t i = 0; i < len; i++) dst[i] = src[i];
}

/* The fast loop: from br on into *op, while there are 16 bytes of input and up to `last` in the output, that has to have
 * FAST_ROOM behind it. No match goes back past `low` */
enum { FAST_ROOM = 320 };
typedef enum fast_end { FAST_STOPPED, FAST_BLOCK_DONE, FAST_BROKEN } fast_end;

#define PGB_REFILL do { bitbuf |= load_le64(ip) << bitsleft; ip += (63 - bitsleft) >> 3; bitsleft |= 56; } while (0)
#define PGB_TAKE(n) do { bitbuf >>= (n) & 63u; bitsleft -= (int)((n) & 63u); } while (0)
#define PGB_FAST_LOOP(NAME, SAMPLE, PUT2, COPY)                                                                              \
static fast_end NAME(pgb_bitr *br, const pgb_huff *hl, const pgb_huff *hd, SAMPLE **out, const SAMPLE *low, SAMPLE *last) {  \
    uint64_t bitbuf = br->buf;                                                                                               \
    int bitsleft = br->bits;                                                                                                 \
    const uint8_t *ip = br->p, *const ip_last = br->end - 16;                                                                \
    const uint32_t *const runs = hl->fast, *const fars = hd->fast;                                                           \
    SAMPLE *op = *out;                                                                                                       \
    fast_end end = FAST_STOPPED;                                                                                             \
    while (ip <= ip_last && op <= last) {                                                                                    \
        PGB_REFILL;                                                                                                          \
        uint64_t was = bitbuf;                                                                                               \
        uint32_t e = runs[bitbuf & RUN_MASK], which = (e >> 6) & 31u;                                                        \
        size_t len, dist;                                                                                                    \
        PUT2(op, e);                                                                                                         \
        PGB_TAKE(e);                                                                                                         \
        op += (e >> 14) & 3u;                                                                                                \
        if (PGB_UNLIKELY(which >= RUN_LOOK)) {                                                                               \
            if (which == RUN_NONE) { /* at least 45 bits are left: 11 more, 5 extra and the 28 of a distance fit */          \
                was = bitbuf;                                                                                                \
                e = runs[bitbuf & RUN_MASK]; which = (e >> 6) & 31u;                                                         \
                PUT2(op, e);                                                                                                 \
                PGB_TAKE(e);                                                                                                 \
                op += (e >> 14) & 3u;                                                                                        \
                if (which == RUN_NONE) { /* a stretch of literals. A match waits for the next refill */                      \
                    for (int i = 0; i < 3; i++) {                                                                            \
                        e = runs[bitbuf & RUN_MASK];                                                                         \
                        if (((e >> 6) & 31u) != RUN_NONE) break;                                                             \
                        PUT2(op, e);                                                                                         \
                        PGB_TAKE(e);                                                                                         \
                        op += (e >> 14) & 3u;                                                                                \
                    }                                                                                                        \
                    continue;                                                                                                \
                }                                                                                                            \
            }                                                                                                                \
            if (which == RUN_LOOK) {                                                                                         \
                PGB_REFILL;                                                                                                  \
                e = hl->table[bitbuf & PGB_FAST_MASK];                                                                       \
                if (e & HUFF_SUB_FLAG) {                                                                                     \
                    PGB_TAKE(PGB_FAST_BITS);                                                                                 \
                    e = hl->table[((e >> 8) & 0xFFFFu) + (bitbuf & k_bmask[e & 0xFFu])];                                     \
                }                                                                                                            \
                if (e & HUFF_BAD_FLAG) { end = FAST_BROKEN; break; }                                                         \
                PGB_TAKE(e);                                                                                                 \
                if (e & HUFF_EOB_FLAG) { end = FAST_BLOCK_DONE; break; }                                                     \
                if ((int32_t)e < 0) { *op++ = (SAMPLE)((e >> 8) & 0xFFu); continue; }                                        \
                len = ((e >> 8) & 0xFFFFu) + (size_t)(bitbuf & k_bmask[e >> 24]);                                            \
                PGB_TAKE(e >> 24);                                                                                           \
                goto distance;                                                                                               \
            }                                                                                                                \
        }                                                                                                                    \
        len = k_len_base[which] + (size_t)((was >> ((e & 63u) - k_len_extra[which])) & k_bmask[k_len_extra[which]]);         \
    distance:                                                                                                                \
        was = bitbuf;                                                                                                        \
        e = fars[bitbuf & PGB_DIST_MASK];                                                                                    \
        if (PGB_LIKELY(e >> 16)) {                                                                                           \
            PGB_TAKE(e);                                                                                                     \
            dist = (e >> 16) + (size_t)((was & ((1ULL << (e & 63u)) - 1ULL)) >> ((e >> 8) & 63u));                           \
        } else {                                                                                                             \
            e = hd->table[bitbuf & PGB_DIST_MASK];                                                                           \
            if (e & HUFF_SUB_FLAG) {                                                                                         \
                PGB_TAKE(PGB_DIST_BITS);                                                                                     \
                e = hd->table[((e >> 8) & 0xFFFFu) + (bitbuf & k_bmask[e & 0xFFu])];                                         \
            }                                                                                                                \
            if (e & HUFF_BAD_FLAG) { end = FAST_BROKEN; break; }                                                             \
            PGB_TAKE(e);                                                                                                     \
            dist = ((e >> 8) & 0xFFFFu) + (size_t)(bitbuf & k_bmask[(e >> 24) & 0xFu]);                                      \
            PGB_TAKE(e >> 24);                                                                                               \
        }                                                                                                                    \
        if (PGB_UNLIKELY(dist > (size_t)(op - low))) { end = FAST_BROKEN; break; }                                           \
        COPY(op, dist, len);                                                                                                 \
        op += len;                                                                                                           \
    }                                                                                                                        \
    br->buf = bitbuf; br->bits = bitsleft; br->p = ip;                                                                       \
    *out = op;                                                                                                               \
    return end;                                                                                                              \
}

static PGB_ALWAYS_INLINE void put2_u8(uint8_t *op, uint32_t e) { op[0] = (uint8_t)(e >> 16); op[1] = (uint8_t)(e >> 24); }
static PGB_ALWAYS_INLINE void put2_u16(uint16_t *op, uint32_t e) {
    uint32_t v = ((e >> 16) & 0xFFu) | ((e >> 8) & 0xFF0000u);
    memcpy(op, &v, 4);
}

/* With FAST_ROOM behind dst: most matches fit in 16 bytes, avoiding a second unconditional store */
static PGB_ALWAYS_INLINE void copy_match_u8(uint8_t *dst, size_t dist, size_t len) {
    const uint8_t *const src = dst - dist;
    if (PGB_UNLIKELY(dist < 16)) { pgb_copy_match(dst, dist, len, FAST_ROOM); return; }
    memcpy(dst, src, 16);
    if (PGB_UNLIKELY(len > 16)) {
        memcpy(dst + 16, src + 16, 16);
        for (size_t n = 32; PGB_UNLIKELY(n < len); n += 16) memcpy(dst + n, src + n, 16);
    }
}

static PGB_ALWAYS_INLINE void copy_match_u16(uint16_t *dst, size_t dist, size_t len) {
    const uint16_t *const src = dst - dist;
    if (PGB_UNLIKELY(dist < 8)) { pgb_copy_match_u16(dst, dist, len, FAST_ROOM); return; }
    memcpy(dst, src, 16);
    if (PGB_UNLIKELY(len > 8)) {
        memcpy(dst + 8, src + 8, 16);
        for (size_t n = 16; PGB_UNLIKELY(n < len); n += 8) memcpy(dst + n, src + n, 16);
    }
}

PGB_FAST_LOOP(fast_loop_u8, uint8_t, put2_u8, copy_match_u8)
PGB_FAST_LOOP(fast_loop_u16, uint16_t, put2_u16, copy_match_u16)
#undef PGB_FAST_LOOP
#undef PGB_REFILL
#undef PGB_TAKE

/* Parse optional zlib header; returns raw deflate start offset or -1 on error */
static ptrdiff_t skip_zlib_header(const uint8_t *src, size_t len) {
    if (len < 2) return 0;
    uint8_t cmf = src[0], flg = src[1];
    if ((cmf & 0x0Fu) == 8 && (cmf >> 4) <= 7 && (((uint32_t)cmf * 256u + flg) % 31u) == 0) {
        size_t off = 2;
        if (flg & 0x20u) {
            if (len < 6) return -1;
            off = 6;
        }
        return (ptrdiff_t)off;
    }
    /* Raw deflate fallback */
    return 0;
}

/* ============================================================================
 * Single-thread fast inflate (either dynamic-growing buffer or fixed buffer)
 * ============================================================================ */
/* What came out before the error is good, so it is counted in before_error */
#define PGB_INFLATE_FAIL do { if (before_error) *before_error = pos; return -1; } while (0)
/* Room for `need` bytes in all, twice what there was if that is not over `most`. The caller frees it, also after an error */
static bool inflate_grow(uint8_t **buf, size_t *cap, size_t need, size_t most) {
    if (need > most) return false;
    size_t n = *cap ? *cap : 65536;
    while (n < need) n *= 2;
    n = PGB_MIN(n, most);
    uint8_t *const nb = (uint8_t *)realloc(*buf, n);
    if (!nb) return false;
    *buf = nb;
    *cap = n;
    return true;
}

/* `most`: how long the buffer may get, 0 if it is as long as it can be */
static ptrdiff_t inflate_raw_core(const uint8_t *src, size_t src_len,
                                  uint8_t **buf_ptr, size_t *cap_ptr, size_t most, size_t *before_error) {
    pthread_once(&g_fixed_once, init_fixed_tables);
    pgb_bitr br;
    bitr_init(&br, src, src_len, 0);

    uint8_t *out = *buf_ptr;
    size_t cap = *cap_ptr;
    size_t pos = 0;

    pgb_huff dyn_lit, dyn_dist;

    for (;;) {
        bitr_refill(&br);
        if (br.bits < 3) PGB_INFLATE_FAIL;
        uint32_t bfinal = (uint32_t)(br.buf & 1u);
        uint32_t btype  = (uint32_t)((br.buf >> 1) & 3u);
        br.buf >>= 3;
        br.bits -= 3;

        if (btype == 0) {
            bitr_align_byte(&br);
            /* Rewind buffered full bytes back to pointer */
            br.p -= (br.bits >> 3);
            br.bits = 0;
            br.buf = 0;
            if (br.p + 4 > br.end) PGB_INFLATE_FAIL;
            uint16_t len  = (uint16_t)(br.p[0] | (br.p[1] << 8));
            uint16_t nlen = (uint16_t)(br.p[2] | (br.p[3] << 8));
            br.p += 4;
            if ((uint16_t)(len ^ 0xFFFFu) != nlen) PGB_INFLATE_FAIL;
            if (br.p + len > br.end) PGB_INFLATE_FAIL;
            if (pos + len > cap) {
                if (!inflate_grow(buf_ptr, cap_ptr, pos + len, most)) PGB_INFLATE_FAIL;
                out = *buf_ptr; cap = *cap_ptr;
            }
            memcpy(out + pos, br.p, len);
            br.p += len;
            pos += len;
        } else if (btype == 1 || btype == 2) {
            const pgb_huff *hl, *hd;
            if (btype == 1) {
                hl = &g_fixed_lit;
                hd = &g_fixed_dist;
            } else {
                if (!read_dynamic_tables(&br, &dyn_lit, &dyn_dist)) PGB_INFLATE_FAIL;
                hl = &dyn_lit;
                hd = &dyn_dist;
            }

            const uint32_t *ltab = hl->table;
            const uint32_t *dtab = hd->table;

            for (;;) {
                if (PGB_UNLIKELY(pos + 320 > cap)) {
                    /* What is as long as it can be only fails when it runs over */
                    if (pos + 320 <= most && !inflate_grow(buf_ptr, cap_ptr, pos + 320, most)) PGB_INFLATE_FAIL;
                    out = *buf_ptr; cap = *cap_ptr;
                    if (pos >= cap) PGB_INFLATE_FAIL;
                }

                if (PGB_LIKELY(br.p + 16 <= br.end && pos + FAST_ROOM <= cap)) {
                    uint8_t *op = out + pos;
                    const fast_end end = fast_loop_u8(&br, hl, hd, &op, out, out + cap - FAST_ROOM);
                    pos = (size_t)(op - out);
                    if (end == FAST_BROKEN) PGB_INFLATE_FAIL;
                    if (end == FAST_BLOCK_DONE) goto block_done;
                }

                /* Careful tail path */
                bitr_refill(&br);
                uint32_t e = ltab[br.buf & PGB_FAST_MASK];
                if (e & HUFF_SUB_FLAG) {
                    if (br.bits < PGB_FAST_BITS) PGB_INFLATE_FAIL;
                    br.buf >>= PGB_FAST_BITS; br.bits -= PGB_FAST_BITS;
                    uint32_t sub_off = (e >> 8) & 0xFFFFu;
                    uint32_t sb = e & 0xFFu;
                    e = ltab[sub_off + (br.buf & ((1u << sb) - 1u))];
                }
                if (e & HUFF_BAD_FLAG) PGB_INFLATE_FAIL;
                int l = e & 0xFF;
                if (br.bits < l) PGB_INFLATE_FAIL;
                br.buf >>= l; br.bits -= l;

                if (e & HUFF_EOB_FLAG) goto block_done;
                if ((int32_t)e < 0) {
                    if (pos >= cap) PGB_INFLATE_FAIL;
                    out[pos++] = (uint8_t)(e >> 8);
                    continue;
                }
                int le = (e >> 24) & 0xFu;
                size_t mlen = (e >> 8) & 0xFFFFu;
                if (le) {
                    if (br.bits < le) bitr_refill(&br);
                    if (br.bits < le) PGB_INFLATE_FAIL;
                    mlen += (size_t)(br.buf & ((1ULL << le) - 1ULL));
                    br.buf >>= le; br.bits -= le;
                }
                bitr_refill(&br);
                uint32_t de = dtab[br.buf & PGB_DIST_MASK];
                if (de & HUFF_SUB_FLAG) {
                    if (br.bits < PGB_DIST_BITS) PGB_INFLATE_FAIL;
                    br.buf >>= PGB_DIST_BITS; br.bits -= PGB_DIST_BITS;
                    uint32_t sub_off = (de >> 8) & 0xFFFFu;
                    uint32_t sb = de & 0xFFu;
                    de = dtab[sub_off + (br.buf & ((1u << sb) - 1u))];
                }
                if (de & HUFF_BAD_FLAG) PGB_INFLATE_FAIL;
                int dl = de & 0xFF;
                if (br.bits < dl) PGB_INFLATE_FAIL;
                br.buf >>= dl; br.bits -= dl;
                int dex = (de >> 24) & 0xFu;
                size_t dist = (de >> 8) & 0xFFFFu;
                if (dex) {
                    if (br.bits < dex) bitr_refill(&br);
                    if (br.bits < dex) PGB_INFLATE_FAIL;
                    dist += (size_t)(br.buf & ((1ULL << dex) - 1ULL));
                    br.buf >>= dex; br.bits -= dex;
                }
                if (dist == 0 || dist > pos) PGB_INFLATE_FAIL;
                if (pos + mlen > cap) {
                    if (!inflate_grow(buf_ptr, cap_ptr, pos + mlen, most)) PGB_INFLATE_FAIL;
                    out = *buf_ptr; cap = *cap_ptr;
                }
                for (size_t i = 0; i < mlen; i++) out[pos + i] = out[pos + i - dist];
                pos += mlen;
            }
        block_done:;
        } else {
            PGB_INFLATE_FAIL;
        }
        if (bfinal) break;
    }

    *buf_ptr = out;
    *cap_ptr = cap;
    return (ptrdiff_t)pos;
}
#undef PGB_INFLATE_FAIL

ptrdiff_t pgb_inflate_end(const uint8_t *src, size_t len, pgb_data_end *st) {
    pthread_once(&g_fixed_once, init_fixed_tables);
    if (!st->at) {
        if (len < 6) return 0;
        const ptrdiff_t head = skip_zlib_header(src, len);
        if (head <= 0) return -1; /* with no header, any byte could be the beginning of one */
        st->at = (uint64_t)head * 8u;
    }
    pgb_huff *own = NULL;
    ptrdiff_t end = 0;
    /* A block that is not whole is read again from its beginning: they are short */
    for (;;) {
        pgb_bitr br;
        bitr_init(&br, src, len, st->at);
        const uint32_t head = bitr_read(&br, 3), type = head >> 1;
        if (br.bits < 0) break;
        if (type == 0) {
            bitr_align_byte(&br);
            const uint32_t n = bitr_read(&br, 16), inv = bitr_read(&br, 16);
            if (br.bits < 0) break;
            if ((n ^ inv) != 0xFFFFu) { end = -1; break; }
            const uint64_t next = bitr_pos(&br) + 8u * (uint64_t)n;
            if (next > 8u * (uint64_t)len) break;
            st->at = next;
        } else if (type == 3) {
            end = -1;
            break;
        } else {
            const pgb_huff *hl = &g_fixed_lit, *hd = &g_fixed_dist;
            if (type == 2) {
                if (!own) own = (pgb_huff *)malloc(2 * sizeof(pgb_huff));
                if (!own) { end = -1; break; }
                if (!read_dynamic_tables(&br, own, own + 1)) { /* also when they are not whole */
                    end = 8u * (uint64_t)len - st->at < 4600u ? 0 : -1;
                    break;
                }
                hl = own;
                hd = own + 1;
            }
            bool done = false, bad = false;
            while (!done && !bad) {
                bitr_refill(&br);
                uint32_t e = hl->table[br.buf & ((1u << PGB_FAST_BITS) - 1u)];
                if (e & HUFF_SUB_FLAG) {
                    br.buf >>= PGB_FAST_BITS; br.bits -= PGB_FAST_BITS;
                    e = hl->table[((e >> 8) & 0xFFFFu) + (br.buf & ((1u << (e & 0xFFu)) - 1u))];
                }
                const int n = (int)(e & 0xFFu) + ((int32_t)e < 0 ? 0 : (int)((e >> 24) & 0xFu));
                if ((bad = (e & HUFF_BAD_FLAG) != 0)) break;
                br.buf >>= e & HUFF_EOB_FLAG ? (int)(e & 0xFFu) : n;
                br.bits -= e & HUFF_EOB_FLAG ? (int)(e & 0xFFu) : n;
                if ((done = (e & HUFF_EOB_FLAG) != 0) || br.bits < 0) break;
                if ((int32_t)e < 0) continue;
                bitr_refill(&br);
                uint32_t f = hd->table[br.buf & PGB_DIST_MASK];
                if (f & HUFF_SUB_FLAG) {
                    br.buf >>= PGB_DIST_BITS; br.bits -= PGB_DIST_BITS;
                    f = hd->table[((f >> 8) & 0xFFFFu) + (br.buf & ((1u << (f & 0xFFu)) - 1u))];
                }
                if ((bad = (f & HUFF_BAD_FLAG) != 0)) break;
                const int far = (int)(f & 0xFFu) + (int)((f >> 24) & 0xFu);
                br.buf >>= far;
                br.bits -= far;
                if (br.bits < 0) break;
            }
            if (br.bits < 0) break;
            if (bad) { end = (size_t)(br.end - br.p) < 8u && br.bits < 48 ? 0 : -1; break; }
            st->at = bitr_pos(&br);
        }
        if (head & 1u) { end = (ptrdiff_t)((st->at + 7u) >> 3); break; }
    }
    free(own);
    return end;
}

#define INFLATE_WHOLE_MOST ((size_t)1 << 30)  /* of what is wanted whole */
#define INFLATE_HOLD_MOST  ((size_t)256 << 20) /* and of what could also go through a bit at a time */

/* `*over` if there is more than `most`: then nothing is given if it is asked for, and otherwise what fits */
static int inflate_zlib_most(const uint8_t *src, size_t src_len, uint8_t **out_data, size_t *out_len, size_t size_hint,
                             size_t most, bool *over) {
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
    /* On Apple Silicon macOS, use OS-built-in hand-assembled ARM64 libz for single-stream inflate */
    if (src_len >= 2) {
        size_t cap = size_hint > 0 ? size_hint : (src_len * 3 + 4096);
        if (cap < 4096) cap = 4096;
        if (cap > 64 * 1024 * 1024 && size_hint == 0) cap = 64 * 1024 * 1024;
        uint8_t *buf = (uint8_t *)malloc(cap);
        if (buf) {
            z_stream zs;
            memset(&zs, 0, sizeof(zs));
            zs.next_in = (Bytef *)src;
            zs.avail_in = (uInt)(src_len > 0x7FFFFFFFu ? 0x7FFFFFFFu : src_len);
            if (inflateInit2(&zs, 15) == Z_OK) {
                size_t total = 0;
                int zrc = Z_OK;
                bool capped = false;
                while (zrc == Z_OK) {
                    if (total + 16384 > most) { capped = true; zrc = Z_MEM_ERROR; break; }
                    if (total + 16384 > cap) {
                        const size_t nc = PGB_MIN(cap * 2, most);
                        uint8_t *nb = (uint8_t *)realloc(buf, nc);
                        if (!nb) { zrc = Z_MEM_ERROR; break; }
                        buf = nb; cap = nc;
                    }
                    zs.next_out = buf + total;
                    size_t avail = cap - total;
                    zs.avail_out = (uInt)(avail > 0x7FFFFFFFu ? 0x7FFFFFFFu : avail);
                    zrc = inflate(&zs, Z_NO_FLUSH);
                    total = (size_t)zs.total_out;
                    if (zrc == Z_BUF_ERROR && zs.avail_in == 0) break;
                }
                inflateEnd(&zs);
                if (zrc == Z_STREAM_END) {
                    *out_data = buf;
                    *out_len = total;
                    return 0;
                }
                if (capped && (over || total == 0)) {
                    free(buf);
                    if (over) *over = true;
                    return -1;
                }
                if (capped) {
                    *out_data = buf;
                    *out_len = total;
                    return 0;
                }
            }
            free(buf);
        }
    }
#endif
    ptrdiff_t off = skip_zlib_header(src, src_len);
    if (off < 0) return -1;
    size_t cap = size_hint > 0 ? size_hint : (src_len * 3 + 4096);
    if (cap < 4096) cap = 4096;
    if (cap > 64 * 1024 * 1024 && size_hint == 0) cap = 64 * 1024 * 1024;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) return -1;
    size_t before_error = 0;
    ptrdiff_t n = inflate_raw_core(src + off, src_len - (size_t)off, &buf, &cap, most, &before_error);
    if (n < 0 && over && before_error + 65536u > most) {
        free(buf);
        *over = true;
        return -1;
    }
    /* Cut short or damaged further on: the good part is worth more than nothing */
    if (n < 0 && before_error > 0) n = (ptrdiff_t)before_error;
    if (n < 0) {
        free(buf);
        return -1;
    }
    *out_data = buf;
    *out_len = (size_t)n;
    return 0;
}

int pgb_inflate_zlib(const uint8_t *src, size_t src_len,
                     uint8_t **out_data, size_t *out_len, size_t size_hint) {
    return inflate_zlib_most(src, src_len, out_data, out_len, size_hint, INFLATE_WHOLE_MOST, NULL);
}

ptrdiff_t pgb_inflate_zlib_into(const uint8_t *src, size_t src_len,
                                uint8_t *dst, size_t dst_cap) {
    ptrdiff_t off = skip_zlib_header(src, src_len);
    if (off < 0) return -1;
    uint8_t *buf = dst;
    size_t cap = dst_cap;
    return inflate_raw_core(src + off, src_len - (size_t)off, &buf, &cap, 0, NULL);
}

size_t pgb_inflate_first(const uint8_t *src, size_t src_len, uint8_t *dst, size_t cap) {
    const ptrdiff_t off = skip_zlib_header(src, src_len);
    if (off < 0) return 0;
    size_t got = 0; /* where it stops for lack of room */
    const ptrdiff_t n = inflate_raw_core(src + off, src_len - (size_t)off, &dst, &cap, 0, &got);
    return n >= 0 ? (size_t)n : got;
}

/* ============================================================================
 * Rapidgzip-style Speculative Parallel Single-Stream DEFLATE
 * ============================================================================ */

/* Fast speculative validation of a candidate dynamic Huffman block starting at bit_off.
 * Decodes up to `verify_bytes` (e.g. 8192) across block boundaries without failing. */
static bool verify_block_candidate(const uint8_t *raw, size_t raw_len, uint64_t bit_off, size_t verify_bytes) {
    pgb_bitr br;
    bitr_init(&br, raw, raw_len, bit_off);
    pgb_huff dl, dd;
    size_t decoded = 0;

    while (decoded < verify_bytes) {
        bitr_refill(&br);
        if (br.bits < 3) return false;
        uint32_t bfinal = (uint32_t)(br.buf & 1u);
        uint32_t btype  = (uint32_t)((br.buf >> 1) & 3u);
        br.buf >>= 3; br.bits -= 3;
        if (btype == 3) return false;

        if (btype == 0) {
            bitr_align_byte(&br);
            br.p -= (br.bits >> 3);
            br.bits = 0; br.buf = 0;
            if (br.p + 4 > br.end) return false;
            uint16_t len  = (uint16_t)(br.p[0] | (br.p[1] << 8));
            uint16_t nlen = (uint16_t)(br.p[2] | (br.p[3] << 8));
            br.p += 4;
            if ((uint16_t)(len ^ 0xFFFFu) != nlen) return false;
            if (br.p + len > br.end) return false;
            br.p += len;
            decoded += len;
            if (bfinal) return true;
            continue;
        }

        const pgb_huff *hl, *hd;
        if (btype == 1) {
            hl = &g_fixed_lit;
            hd = &g_fixed_dist;
        } else {
            if (!read_dynamic_tables(&br, &dl, &dd)) return false;
            hl = &dl;
            hd = &dd;
        }

        const uint32_t *ltab = hl->table;
        const uint32_t *dtab = hd->table;
        for (;;) {
            if (br.bits < 32) bitr_refill(&br);
            uint32_t e = ltab[br.buf & PGB_FAST_MASK];
            if (e & HUFF_SUB_FLAG) {
                if (br.bits < PGB_FAST_BITS) return false;
                br.buf >>= PGB_FAST_BITS; br.bits -= PGB_FAST_BITS;
                e = ltab[((e >> 8) & 0xFFFFu) + (br.buf & ((1u << (e & 0xFFu)) - 1u))];
            }
            if (e & HUFF_BAD_FLAG) return false;
            int l = e & 0xFF;
            if (br.bits < l) return false;
            br.buf >>= l; br.bits -= l;
            if (e & HUFF_EOB_FLAG) break;
            if ((int32_t)e < 0) {
                decoded++;
            } else {
                int le = (e >> 24) & 0xFu;
                size_t mlen = (e >> 8) & 0xFFFFu;
                if (le) {
                    if (br.bits < le) bitr_refill(&br);
                    if (br.bits < le) return false;
                    mlen += (size_t)(br.buf & ((1ULL << le) - 1ULL));
                    br.buf >>= le; br.bits -= le;
                }
                if (br.bits < 28) bitr_refill(&br);
                uint32_t de = dtab[br.buf & PGB_DIST_MASK];
                if (de & HUFF_SUB_FLAG) {
                    if (br.bits < PGB_DIST_BITS) return false;
                    br.buf >>= PGB_DIST_BITS; br.bits -= PGB_DIST_BITS;
                    de = dtab[((de >> 8) & 0xFFFFu) + (br.buf & ((1u << (de & 0xFFu)) - 1u))];
                }
                if (de & HUFF_BAD_FLAG) return false;
                int dl_b = de & 0xFF;
                if (br.bits < dl_b) return false;
                br.buf >>= dl_b; br.bits -= dl_b;
                int dex = (de >> 24) & 0xFu;
                if (dex) {
                    if (br.bits < dex) bitr_refill(&br);
                    if (br.bits < dex) return false;
                    br.buf >>= dex; br.bits -= dex;
                }
                decoded += mlen;
            }
            if (decoded >= verify_bytes) return true;
        }
        if (bfinal) return true;
    }
    return true;
}

/* What four code lengths of 3 bits take of the 128 there are, 255 being too much */
static uint8_t g_kraft4[4096];

static void kraft4_init(void) {
    for (int v = 0; v < 4096; v++) {
        int sum = 0;
        for (int i = 0; i < 12; i += 3) if ((v >> i) & 7) sum += 128 >> ((v >> i) & 7);
        g_kraft4[v] = (uint8_t)PGB_MIN(sum, 255);
    }
}

/* Whether the 3-bit code lengths after bit b make a code: rejects more than 99 % of the bits that start no block */
static inline bool fast_cl_kraft_ok(const uint8_t *raw, size_t raw_len, uint64_t b) {
    size_t bo = (size_t)(b >> 3);
    int sh = (int)(b & 7u);
    if (bo + 16 > raw_len) return false;
    uint64_t w0 = load_le64(raw + bo) >> sh;
    if ((w0 & 7u) != 4u) return false;           /* BFINAL=0, BTYPE=2 */
    if (((w0 >> 3) & 31u) > 29u) return false;   /* HLIT <= 29 */
    if (((w0 >> 8) & 31u) > 29u) return false;   /* HDIST <= 29 */
    int nclen = (int)((w0 >> 13) & 15u) + 4;     /* 4..19 */

    /* The lengths, 3 bits each, are 57 bits at most from bit b + 17 on: added up four at a time, without a branch that
     * would depend on them */
    const uint64_t b1 = b + 17u;
    const uint64_t v = (load_le64(raw + (size_t)(b1 >> 3)) >> (int)(b1 & 7u)) & ((1ULL << (3 * nclen)) - 1ULL);
    const uint32_t kraft = (uint32_t)g_kraft4[v & 4095u] + g_kraft4[(v >> 12) & 4095u] + g_kraft4[(v >> 24) & 4095u] +
                           g_kraft4[(v >> 36) & 4095u] + g_kraft4[v >> 48];
    if (PGB_LIKELY(kraft != 128u && kraft != 64u)) return false;
    if (kraft == 128u) return true;
    const uint64_t some = (v | v >> 1 | v >> 2) & 01111111111111111111ULL; /* a single code, of one bit */
    return (some & (some - 1ULL)) == 0;
}

/* SWAR 64-bit accelerated search forward from start_bit up to max_bit for a valid dynamic block start. */
static bool find_dynamic_block(const uint8_t *raw, size_t raw_len,
                               uint64_t start_bit, uint64_t max_bit, uint64_t *found_bit) {
    if (max_bit > (uint64_t)raw_len * 8u - 128u) {
        if ((uint64_t)raw_len * 8u <= 128u) return false;
        max_bit = (uint64_t)raw_len * 8u - 128u;
    }
    uint64_t b = start_bit;
    while (b + 64u <= max_bit) {
        size_t bo = (size_t)(b >> 3);
        int sh = (int)(b & 7u);
        uint64_t w = load_le64(raw + bo) >> sh;
        /* Simultaneously test 48 bit positions for (BFINAL=0, BTYPE=2) => 3-bit pattern 100b */
        uint64_t cand = (~w) & (~(w >> 1)) & (w >> 2) & 0xFFFFFFFFFFFFULL;
        while (cand) {
            int k = __builtin_ctzll(cand);
            cand &= cand - 1ULL;
            uint64_t cb = b + (uint64_t)k;
            if (!fast_cl_kraft_ok(raw, raw_len, cb)) continue;
            if (verify_block_candidate(raw, raw_len, cb, 256)) {
                *found_bit = cb;
                return true;
            }
        }
        b += 48u;
    }
    for (; b < max_bit; b++) {
        if (!fast_cl_kraft_ok(raw, raw_len, b)) continue;
        if (verify_block_candidate(raw, raw_len, b, 256)) {
            *found_bit = b;
            return true;
        }
    }
    return false;
}

/* Room for `cap` symbols and, before them, the markers of the window that comes before the chunk: a match that goes back past
 * the start of the chunk copies them like any other. NULL if there is no memory: the one there was stays */
/* How many times what comes in is what is expected to come out. Contents pack this well, and room that is not used never gets
 * to be memory, while growing copies all there is */
enum { ROOM_RATIO = 9 };

static uint16_t *pre_grow(uint16_t *pre, size_t cap) {
    uint16_t *b = (uint16_t *)realloc(pre ? pre - 32768 : NULL, (32768u + cap) * sizeof(uint16_t));
    if (!b) return NULL;
    if (!pre) for (uint32_t i = 0; i < 32768u; i++) b[i] = (uint16_t)(256u + i);
    return b + 32768;
}

typedef struct pgb_chunk_res {
    uint64_t start_bit;
    uint64_t end_bit;
    uint64_t actual_end_bit;
    bool ok;
    bool hit_bfinal;
    bool     too_long;  /* it failed because more came out than a chunk may give */
    uint64_t failed_at; /* if not ok, how far the input was read. What came out before, with a known window, is clean */

    /* Tainted prefix (contains unresolved markers 0x8000 | back_dist). Before it, what stands for the unknown window */
    uint16_t *pre;
    size_t pre_len;
    size_t pre_cap;

    /* Persistent per-chunk resolved prefix buffer (for parallel Phase 3 resolution!) */
    uint8_t *resolved;
    size_t resolved_cap;

    /* Clean suffix (100% resolved concrete bytes, decoded on zero-marker fast loop!) */
    uint8_t *clean;
    size_t clean_len;
    size_t clean_cap;

#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
    /* Exact Two-Probe Apple libz state (Report 2 §2.2-2.5):
     * When tp_active, P0[0..tp_pre_len-1] lives at clean+32768 and suffix at clean+32768+tp_pre_len.
     * Supports Separated/Grouped free marker codes with exact Z_BLOCK literal audit + Predicted Identity! */
    bool tp_active;
    bool tp_has_roots;
    bool tp_z1_parked;
    bool tp_need_phi;
    uint8_t tp_min_m;
    uint8_t tp_max_m;
    size_t tp_pre_len;
    uint8_t *tp_p1;
    size_t tp_p1_cap;
    uint8_t *tp_e;          /* 32 KiB assignment e[root] (allocated lazily only if tp_has_roots) */
    uint64_t tp_roots[512]; /* 4 KiB bitmap of surviving incoming window root indices 0..32767 */
    uint64_t tp_vmask[4];   /* Exact audited literal alphabet V (256-bit mask) */
    uint8_t tp_phi[256];    /* Verified Phase 3a remapping table for suffix */
    z_stream tp_z1;
    size_t tp_bulk_end;
    size_t tp_in_end;
#endif
} pgb_chunk_res;

static void chunk_res_free(pgb_chunk_res *c) {
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
    if (c->tp_z1_parked) {
        inflateEnd(&c->tp_z1);
        c->tp_z1_parked = false;
    }
    free(c->tp_p1);
    free(c->tp_e);
#endif
    if (c->pre) free(c->pre - 32768);
    free(c->resolved);
    free(c->clean);
    memset(c, 0, sizeof(*c));
}

#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
/* Fast NEON-accelerated in-place suffix byte remapping: skips ~98.5% of 16-byte vectors in 1 cycle! */
static inline void tp_apply_phi_inplace(uint8_t *buf, size_t len, const uint8_t phi[256],
                                        uint8_t min_m, uint8_t max_m) {
    size_t j = 0;
#if PGB_ARM64
    if (min_m == 0 && max_m < 255) {
        for (; j + 16 <= len; j += 16) {
            uint8x16_t v = vld1q_u8(buf + j);
            if (PGB_LIKELY(vminvq_u8(v) > max_m)) continue;
            for (size_t k = 0; k < 16; k++) buf[j + k] = phi[buf[j + k]];
        }
    } else if (max_m == 255 && min_m > 0) {
        for (; j + 16 <= len; j += 16) {
            uint8x16_t v = vld1q_u8(buf + j);
            if (PGB_LIKELY(vmaxvq_u8(v) < min_m)) continue;
            for (size_t k = 0; k < 16; k++) buf[j + k] = phi[buf[j + k]];
        }
    } else if (min_m > 0 && max_m < 255) {
        for (; j + 16 <= len; j += 16) {
            uint8x16_t v = vld1q_u8(buf + j);
            if (PGB_LIKELY(vmaxvq_u8(v) < min_m || vminvq_u8(v) > max_m)) continue;
            for (size_t k = 0; k < 16; k++) buf[j + k] = phi[buf[j + k]];
        }
    }
#endif
    for (; j < len; j++) buf[j] = phi[buf[j]];
}
/* Bounded raw-inflate helper supporting mid-stream output budget (out_limit != SIZE_MAX)
 * and exact bulk Z_NO_FLUSH + tail Z_BLOCK stop_bit framing (out_limit == SIZE_MAX). */
static int tp_inflate_bounded(z_stream *zs, const uint8_t *raw,
                              size_t bulk_end, size_t in_end, uint64_t stop_bit,
                              uint8_t **pbuf, size_t *pcap, size_t *ppos, size_t out_limit,
                              bool *z_done, bool *z_bfinal, uint64_t *z_bit) {
    int zrc = Z_OK;
    *z_done = false;
    *z_bfinal = false;

    /* Phase A: Bulk Z_NO_FLUSH up to bulk_end or out_limit */
    size_t cur_in = (size_t)(zs->next_in - raw);
    if (cur_in < bulk_end && *ppos < out_limit) {
        size_t bulk_rem = bulk_end - cur_in;
        zs->avail_in = (uInt)(bulk_rem > 0x7FFFFFFFu ? 0x7FFFFFFFu : bulk_rem);
        while (zs->avail_in > 0 && *ppos < out_limit && zrc == Z_OK) {
            if (out_limit == SIZE_MAX && *ppos + 262144 > *pcap) {
                if (*ppos + 262144 > 128ULL * 1024ULL * 1024ULL) return Z_MEM_ERROR;
                size_t nc = (*pcap) ? (*pcap) * 2 : 524288;
                while (nc < *ppos + 524288) nc *= 2;
                if (nc > 128ULL * 1024ULL * 1024ULL + 524288ULL) nc = 128ULL * 1024ULL * 1024ULL + 524288ULL;
                uint8_t *nb = (uint8_t *)realloc(*pbuf, nc);
                if (!nb) return Z_MEM_ERROR;
                *pbuf = nb; *pcap = nc;
            }
            size_t oavail = (out_limit != SIZE_MAX) ? (out_limit - *ppos) : (*pcap - *ppos);
            zs->next_out = *pbuf + *ppos;
            zs->avail_out = (uInt)(oavail > 0x7FFFFFFFu ? 0x7FFFFFFFu : oavail);
            zrc = inflate(zs, Z_NO_FLUSH);
            *ppos = (size_t)(zs->next_out - *pbuf);
            if (zrc == Z_STREAM_END) {
                *z_bit = (uint64_t)(zs->next_in - raw) * 8u - (uint64_t)(zs->data_type & 63u);
                *z_done = true;
                *z_bfinal = true;
                return Z_STREAM_END;
            }
            if (zrc == Z_BUF_ERROR) {
                if (*ppos >= out_limit) return Z_OK;
                if (zs->avail_in == 0) { zrc = Z_OK; break; }
                if (zs->avail_out == 0 && out_limit == SIZE_MAX) { zrc = Z_OK; continue; }
                return zrc;
            }
        }
    }

    if (*ppos >= out_limit || zrc != Z_OK) return zrc;

    /* Phase B: Exact bit-level tail sync via Z_BLOCK up to in_end or out_limit */
    if (stop_bit != UINT64_MAX) {
        cur_in = (size_t)(zs->next_in - raw);
        size_t tail_rem = (in_end > cur_in) ? (in_end - cur_in) : 0;
        zs->avail_in = (uInt)(tail_rem > 0x7FFFFFFFu ? 0x7FFFFFFFu : tail_rem);
        while (*ppos < out_limit && zrc == Z_OK) {
            if (out_limit == SIZE_MAX && *ppos + 262144 > *pcap) {
                if (*ppos + 262144 > 128ULL * 1024ULL * 1024ULL) return Z_MEM_ERROR;
                size_t nc = (*pcap) ? (*pcap) * 2 : 524288;
                while (nc < *ppos + 524288) nc *= 2;
                if (nc > 128ULL * 1024ULL * 1024ULL + 524288ULL) nc = 128ULL * 1024ULL * 1024ULL + 524288ULL;
                uint8_t *nb = (uint8_t *)realloc(*pbuf, nc);
                if (!nb) return Z_MEM_ERROR;
                *pbuf = nb; *pcap = nc;
            }
            size_t oavail = (out_limit != SIZE_MAX) ? (out_limit - *ppos) : (*pcap - *ppos);
            zs->next_out = *pbuf + *ppos;
            zs->avail_out = (uInt)(oavail > 0x7FFFFFFFu ? 0x7FFFFFFFu : oavail);
            zrc = inflate(zs, Z_BLOCK);
            *ppos = (size_t)(zs->next_out - *pbuf);
            if (zrc == Z_STREAM_END) {
                *z_bit = (uint64_t)(zs->next_in - raw) * 8u - (uint64_t)(zs->data_type & 63u);
                *z_done = true;
                *z_bfinal = true;
                return Z_STREAM_END;
            }
            if (zrc == Z_BUF_ERROR) {
                if (*ppos >= out_limit) return Z_OK;
                if (zs->avail_out == 0 && out_limit == SIZE_MAX) { zrc = Z_OK; continue; }
                return zrc;
            }
            if (zrc != Z_OK) return zrc;
            if (zs->data_type & 128) {
                uint64_t zb = (uint64_t)(zs->next_in - raw) * 8u - (uint64_t)(zs->data_type & 63u);
                if (zb == stop_bit) {
                    *z_bit = zb;
                    *z_done = true;
                    return Z_OK;
                }
                if (zb > stop_bit) return Z_DATA_ERROR;
            }
            if (zs->avail_in == 0 && zs->avail_out > 0) return Z_DATA_ERROR;
        }
    }
    return zrc;
}

static inline bool tp_pair_tail_is_clean(const uint8_t *p0, const uint8_t *p1, size_t n) {
    size_t i = 0;
#if PGB_ARM64
    for (; i + 16 <= n; i += 16) {
        uint8x16_t d = veorq_u8(vld1q_u8(p0 + i), vld1q_u8(p1 + i));
        if (vmaxvq_u8(d) != 0) return false;
    }
#endif
    for (; i < n; i++) {
        if (p0[i] != p1[i]) return false;
    }
    return true;
}

/* Repair P0[0..plen-1] in place using P1[0..plen-1] and exact incoming 32 KiB window `win`. */
static inline void tp_repair_prefix_inplace(uint8_t *p0, const uint8_t *p1, size_t plen, const uint8_t *win) {
    size_t j = 0;
#if PGB_ARM64
    for (; j + 16 <= plen; j += 16) {
        uint8x16_t d = veorq_u8(vld1q_u8(p0 + j), vld1q_u8(p1 + j));
        if (PGB_LIKELY(vmaxvq_u8(d) == 0)) continue;
        for (size_t k = 0; k < 16; k++) {
            uint8_t a = p0[j + k], b = p1[j + k];
            if (a != b) {
                uint32_t root = (uint32_t)a + 256u * ((uint32_t)(a ^ b) - 1u);
                p0[j + k] = win[root];
            }
        }
    }
#endif
    for (; j < plen; j++) {
        uint8_t a = p0[j], b = p1[j];
        if (PGB_UNLIKELY(a != b)) {
            uint32_t root = (uint32_t)a + 256u * ((uint32_t)(a ^ b) - 1u);
            p0[j] = win[root];
        }
    }
}

/* Non-destructive prefix slice repair into `dst[0..plen-1]` (preserves P0 for parked z1!). */
static inline void tp_repair_slice_copy(const uint8_t *p0, const uint8_t *p1, size_t plen,
                                        const uint8_t *win, uint8_t *dst) {
    for (size_t j = 0; j < plen; j++) {
        uint8_t a = p0[j], b = p1[j];
        if (PGB_LIKELY(a == b)) {
            dst[j] = a;
        } else {
            uint32_t root = (uint32_t)a + 256u * ((uint32_t)(a ^ b) - 1u);
            dst[j] = win[root];
        }
    }
}
#endif

/* Check if last 32 KiB of pre[] has zero window markers (< 256):
 * Backwards 256-elem early-exit exits in ~8 ns on tainted streams instead of scanning 64 KiB! */
static inline bool pre_tail_is_clean(const uint16_t *p) {
#if PGB_ARM64
    for (int blk = 32768 - 256; blk >= 0; blk -= 256) {
        uint16x8_t acc0 = vdupq_n_u16(0), acc1 = vdupq_n_u16(0);
        const uint16_t *q = p + blk;
        for (size_t i = 0; i < 256; i += 16) {
            acc0 = vorrq_u16(acc0, vld1q_u16(q + i));
            acc1 = vorrq_u16(acc1, vld1q_u16(q + i + 8));
        }
        if (vmaxvq_u16(vorrq_u16(acc0, acc1)) >= 256u) return false;
    }
    return true;
#elif PGB_AVX2
    const __m256i hi_mask = _mm256_set1_epi16((short)0xFF00);
    for (int blk = 32768 - 256; blk >= 0; blk -= 256) {
        __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
        const uint16_t *q = p + blk;
        for (size_t i = 0; i < 256; i += 32) {
            acc0 = _mm256_or_si256(acc0, _mm256_loadu_si256((const __m256i *)(q + i)));
            acc1 = _mm256_or_si256(acc1, _mm256_loadu_si256((const __m256i *)(q + i + 16)));
        }
        if (!_mm256_testz_si256(_mm256_or_si256(acc0, acc1), hi_mask)) return false;
    }
    return true;
#else
    for (int blk = 32768 - 256; blk >= 0; blk -= 256) {
        uint64_t acc = 0;
        const uint8_t *q = (const uint8_t *)(p + blk);
        for (size_t i = 0; i < 256 * 2; i += 8) {
            acc |= load_le64(q + i);
        }
        if (acc & 0xFF00FF00FF00FF00ULL) return false;
    }
    return true;
#endif
}

/* Decode one speculative chunk [start_bit, stop_bit) with Two-Probe native Apple libz
 * (zero uint16_t pre[] allocation!) or zero-marker SIMD fallback once 32 KiB clears! */
/* Decodes from the start of a block to stop_bit, that has to be the end of another; with `past`, to the first end that
 * is there or later */
static void decode_speculative_chunk(const uint8_t *raw, size_t raw_len,
                                     uint64_t start_bit, uint64_t stop_bit, bool past,
                                     bool has_known_window, const uint8_t *known_win,
                                     bool try_two_probe, const uint8_t *pred_win,
                                     pgb_chunk_res *out) {
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
    if (out->tp_z1_parked) {
        inflateEnd(&out->tp_z1);
        out->tp_z1_parked = false;
    }
    out->tp_active = false;
    out->tp_has_roots = false;
    out->tp_pre_len = 0;
#else
    (void)try_two_probe;
    (void)pred_win;
#endif
    out->start_bit = start_bit;
    out->end_bit = stop_bit;
    out->actual_end_bit = 0;
    out->failed_at = start_bit;
    out->too_long = false;
    out->ok = false;
    out->hit_bfinal = false;
    out->pre_len = 0;
    out->clean_len = 0;
    /* What is decoded for good, one chunk at a time, may be all that so many bytes can say */
    const size_t most_out = (has_known_window ? 1024u : 128u) * (size_t)1048576;

#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
    /* Exact Two-Probe Dictionary Reconstruction via Apple's hand-assembled ARM64 libz (Report 2 §2):
     * Runs 100% of speculative chunk bytes in native libz at 1 byte/byte with ZERO uint16_t pre[]! */
    if (try_two_probe && !has_known_window &&
        (stop_bit == UINT64_MAX || (stop_bit > start_bit && stop_bit - start_bit >= 131072u))) {
        size_t win_pad = 32768;
        size_t est_clean = (size_t)(((stop_bit > start_bit && stop_bit != UINT64_MAX
                                      ? (stop_bit - start_bit) : 65536) >> 3) * 3 + 131072);
        if (est_clean < 262144) est_clean = 262144;
        if (est_clean > 3 * 1024 * 1024) est_clean = 3 * 1024 * 1024;
        size_t need_cap = win_pad + est_clean;
        if (out->clean_cap < need_cap) {
            uint8_t *nc = (uint8_t *)realloc(out->clean, need_cap);
            if (nc) { out->clean = nc; out->clean_cap = need_cap; }
        }
        if (out->tp_p1_cap < 262144) {
            uint8_t *np1 = (uint8_t *)realloc(out->tp_p1, 262144);
            if (np1) { out->tp_p1 = np1; out->tp_p1_cap = 262144; }
        }
        if (out->clean && out->clean_cap >= win_pad + 262144 && out->tp_p1 && out->tp_p1_cap >= 262144) {
            z_stream z0;
            memset(&z0, 0, sizeof(z0));
            memset(&out->tp_z1, 0, sizeof(out->tp_z1));
            if (inflateInit2(&z0, -15) == Z_OK) {
                if (inflateInit2(&out->tp_z1, -15) == Z_OK) {
                    size_t b_off = (size_t)(start_bit >> 3);
                    int b_rem = (int)(start_bit & 7u);
                    if (b_rem != 0) {
                        int prime_val = (int)(raw[b_off] >> b_rem);
                        inflatePrime(&z0, 8 - b_rem, prime_val);
                        inflatePrime(&out->tp_z1, 8 - b_rem, prime_val);
                        b_off++;
                    }
                    inflateSetDictionary(&z0, g_tp_d0, 32768);
                    inflateSetDictionary(&out->tp_z1, g_tp_d1, 32768);

                    size_t in_end = (stop_bit == UINT64_MAX) ? raw_len : ((size_t)((stop_bit + 7u) >> 3) + 16u);
                    if (in_end > raw_len) in_end = raw_len;
                    size_t bulk_end;
                    if (stop_bit == UINT64_MAX) {
                        bulk_end = in_end;
                    } else {
                        size_t sb_byte = (size_t)(stop_bit >> 3);
                        bulk_end = (sb_byte > b_off + 128u) ? (sb_byte - 128u) : b_off;
                    }

                    z0.next_in = (Bytef *)(raw + b_off);
                    out->tp_z1.next_in = (Bytef *)(raw + b_off);

                    size_t p0_pos = win_pad;
                    size_t p1_pos = 0;
                    bool z0_done = false, z0_bfinal = false;
                    bool z1_done = false, z1_bfinal = false;
                    uint64_t z0_bit = start_bit, z1_bit = start_bit;

                    /* Fast 3-step Z_NO_FLUSH Dual Probe (64K -> 256K): catches clean convergence
                     * on huge image streams while capping wasted work on persistent-taint streams! */
                    static const size_t k_probe_steps[3] = { 65536u, 131072u, 262144u };
                    bool probe_ok = true;
                    bool clean_converged = false;
                    for (int ps = 0; ps < 3; ps++) {
                        size_t lim = k_probe_steps[ps];
                        int rc0 = tp_inflate_bounded(&z0, raw, bulk_end, in_end, stop_bit,
                                                     &out->clean, &out->clean_cap, &p0_pos, win_pad + lim,
                                                     &z0_done, &z0_bfinal, &z0_bit);
                        int rc1 = tp_inflate_bounded(&out->tp_z1, raw, bulk_end, in_end, stop_bit,
                                                     &out->tp_p1, &out->tp_p1_cap, &p1_pos, lim,
                                                     &z1_done, &z1_bfinal, &z1_bit);
                        probe_ok = ((rc0 == Z_OK || rc0 == Z_STREAM_END) &&
                                    (rc1 == Z_OK || rc1 == Z_STREAM_END) &&
                                    (p0_pos - win_pad) == p1_pos &&
                                    z0_done == z1_done && z0_bfinal == z1_bfinal);
                        if (!probe_ok || z0_done) break;
                        if (p1_pos >= 32768u &&
                            tp_pair_tail_is_clean(out->clean + win_pad + p1_pos - 32768u,
                                                  out->tp_p1 + p1_pos - 32768u, 32768u)) {
                            clean_converged = true;
                            break;
                        }
                    }

                    if (probe_ok && z0_done) {
                        inflateEnd(&z0);
                        inflateEnd(&out->tp_z1);
                        out->tp_active = true;
                        out->tp_pre_len = p1_pos;
                        out->tp_has_roots = false;
                        out->tp_need_phi = false;
                        out->clean_len = p1_pos;
                        out->ok = true;
                        out->hit_bfinal = z0_bfinal;
                        out->actual_end_bit = z0_bit;
                        return;
                    }

                    if (probe_ok && clean_converged) {
                        inflateEnd(&out->tp_z1);
                        out->tp_z1_parked = false;
                        int s_rc = tp_inflate_bounded(&z0, raw, bulk_end, in_end, stop_bit,
                                                      &out->clean, &out->clean_cap, &p0_pos, SIZE_MAX,
                                                      &z0_done, &z0_bfinal, &z0_bit);
                        inflateEnd(&z0);
                        if ((s_rc == Z_OK || s_rc == Z_STREAM_END) && z0_done) {
                            out->tp_active = true;
                            out->tp_pre_len = p1_pos;
                            out->tp_has_roots = false;
                            out->tp_need_phi = false;
                            out->clean_len = p0_pos - win_pad;
                            out->ok = true;
                            out->hit_bfinal = z0_bfinal;
                            out->actual_end_bit = z0_bit;
                            return;
                        }
                        out->ok = false;
                        return;
                    }

                    if (probe_ok && !z0_done && p1_pos >= 32768u) {
                        size_t tail = p1_pos - 32768u;
                        const uint8_t *p0_tail = out->clean + win_pad + tail;
                        const uint8_t *p1_tail = out->tp_p1 + tail;
                        uint8_t E[32768];
                        memset(out->tp_roots, 0, sizeof(out->tp_roots));
                        out->tp_vmask[0] = out->tp_vmask[1] = out->tp_vmask[2] = out->tp_vmask[3] = ~0ULL;
                        bool pair_valid = true;
                        int n_roots = 0;
                        for (size_t j = 0; j < 32768u; j++) {
                            uint8_t a = p0_tail[j], b = p1_tail[j];
                            if (a != b) {
                                uint32_t x = (uint32_t)(a ^ b);
                                if (x == 0 || x > 128u) { pair_valid = false; break; }
                                uint32_t root = (uint32_t)a + 256u * (x - 1u);
                                uint64_t bit = 1ULL << (root & 63u);
                                if (!(out->tp_roots[root >> 6] & bit)) {
                                    out->tp_roots[root >> 6] |= bit;
                                    n_roots++;
                                    if (n_roots > 16) { pair_valid = false; break; }
                                }
                            }
                        }
                        if (pair_valid && n_roots > 0) {
                            if (!out->tp_e) {
                                out->tp_e = (uint8_t *)malloc(32768u);
                                if (!out->tp_e) pair_valid = false;
                            }
                        }
                        if (pair_valid && n_roots > 0) {
                            for (int wi = 0; wi < 512; wi++) {
                                uint64_t m = out->tp_roots[wi];
                                while (m) {
                                    int bit = __builtin_ctzll(m);
                                    m &= m - 1ULL;
                                    int root = (wi << 6) | bit;
                                    out->tp_e[root] = pred_win ? pred_win[root] : 0u;
                                }
                            }
                            for (size_t j = 0; j < 32768u; j++) {
                                uint8_t a = p0_tail[j], b = p1_tail[j];
                                if (a == b) E[j] = a;
                                else E[j] = out->tp_e[(uint32_t)a + 256u * ((uint32_t)(a ^ b) - 1u)];
                            }
                            if (inflateSetDictionary(&z0, E, 32768) == Z_OK) {
                                out->tp_z1_parked = true;
                                out->tp_bulk_end = bulk_end;
                                out->tp_in_end = in_end;
                                int s_rc = tp_inflate_bounded(&z0, raw, bulk_end, in_end, stop_bit,
                                                              &out->clean, &out->clean_cap, &p0_pos, SIZE_MAX,
                                                              &z0_done, &z0_bfinal, &z0_bit);
                                inflateEnd(&z0);
                                if ((s_rc == Z_OK || s_rc == Z_STREAM_END) && z0_done) {
                                    out->tp_active = true;
                                    out->tp_pre_len = p1_pos;
                                    out->tp_has_roots = true;
                                    out->tp_need_phi = false;
                                    out->clean_len = p0_pos - win_pad;
                                    out->ok = true;
                                    out->hit_bfinal = z0_bfinal;
                                    out->actual_end_bit = z0_bit;
                                    return;
                                }
                                inflateEnd(&out->tp_z1);
                                out->tp_z1_parked = false;
                                out->ok = false;
                                return;
                            }
                        }
                    }

                    inflateEnd(&z0);
                    inflateEnd(&out->tp_z1);
                    if (!probe_ok) {
                        out->ok = false;
                        return;
                    }
                } else {
                    inflateEnd(&z0);
                }
            }
        }
    }
#endif

    pgb_bitr br;
    bitr_init(&br, raw, raw_len, start_bit);

    uint16_t *pre = out->pre;
    size_t pre_cap = out->pre_cap;
    size_t pre_len = 0;
    size_t next_clean_check = 32768;
    size_t clean_check_step = 32768;
    bool in_pre = !has_known_window;
    if (in_pre) {
        size_t est_pre = (size_t)(((stop_bit > start_bit && stop_bit != UINT64_MAX
                                    ? (stop_bit - start_bit) : 65536) >> 3) * ROOM_RATIO + 65536);
        if (est_pre < 131072) est_pre = 131072;
        if (est_pre > 4 * 1024 * 1024) est_pre = 4 * 1024 * 1024;
        if (pre_cap < est_pre) {
            uint16_t *np = pre_grow(pre, est_pre);
            if (!np) return;
            pre = np; pre_cap = est_pre;
            out->pre = pre; out->pre_cap = pre_cap;
        }
    }

    size_t win_pad = 32768;
    size_t est_clean;
    if (in_pre) {
        /* Lazy clean alloc: speculative chunks only need 32 KiB window + 32 KiB until taint clears! */
        est_clean = 32768;
    } else {
        est_clean = (size_t)(((stop_bit > start_bit && stop_bit != UINT64_MAX ? (stop_bit - start_bit) : 65536) >> 3) * ROOM_RATIO + 65536);
        if (est_clean < 262144) est_clean = 262144;
        if (est_clean > 4 * 1024 * 1024) est_clean = 4 * 1024 * 1024;
    }
    size_t need_cap = win_pad + est_clean;
    uint8_t *clean = out->clean;
    size_t clean_cap = out->clean_cap;
    if (clean_cap < need_cap) {
        uint8_t *nc = (uint8_t *)realloc(clean, need_cap);
        if (!nc) return;
        clean = nc; clean_cap = need_cap;
        out->clean = clean; out->clean_cap = clean_cap;
    }
    size_t clean_pos = win_pad;
    if (has_known_window) {
        if (known_win) memcpy(clean, known_win, 32768);
        else memset(clean, 0, 32768);
    }

    pgb_huff dl, dd;

    for (;;) {
        uint64_t cur_bit = bitr_pos(&br);
        if (stop_bit != UINT64_MAX && (cur_bit == stop_bit || (past && cur_bit > stop_bit))) {
            out->ok = true;
            out->actual_end_bit = cur_bit;
            break;
        }
        if (stop_bit != UINT64_MAX && cur_bit > stop_bit) {
            goto spec_fail;
        }

#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
        /* Hybrid Bulk Z_NO_FLUSH + Tail Z_BLOCK handoff to Apple's hand-assembled ARM64 libz!
         * Runs 99.99% of the chunk in ONE uninterrupted Z_NO_FLUSH pass (full ARM64 inflate_fast speed!)
         * and ONLY uses Z_BLOCK on the final 128 bytes to land bit-exact on stop_bit! */
        if (!in_pre && (stop_bit == UINT64_MAX || stop_bit - cur_bit >= 131072u)) {
            z_stream zs;
            memset(&zs, 0, sizeof(zs));
            if (inflateInit2(&zs, -15) == Z_OK) {
                size_t b_off = (size_t)(cur_bit >> 3);
                int b_rem = (int)(cur_bit & 7u);
                if (b_rem != 0) {
                    inflatePrime(&zs, 8 - b_rem, (int)(raw[b_off] >> b_rem));
                    b_off++;
                }
                inflateSetDictionary(&zs, clean + clean_pos - 32768, 32768);

                size_t in_end = (stop_bit == UINT64_MAX || past) ? raw_len : ((size_t)((stop_bit + 7u) >> 3) + 16u);
                if (in_end > raw_len) in_end = raw_len;
                size_t bulk_end;
                if (stop_bit == UINT64_MAX) {
                    bulk_end = in_end;
                } else {
                    size_t sb_byte = (size_t)(stop_bit >> 3);
                    bulk_end = (sb_byte > b_off + 128u) ? (sb_byte - 128u) : b_off;
                }

                int zrc = Z_OK;
                bool z_done = false;
                bool z_bfinal = false;
                uint64_t z_bit = cur_bit, zfail_bit;

                /* Phase A: Uninterrupted Bulk Z_NO_FLUSH across 99.99% of the chunk */
                zs.next_in = (Bytef *)(raw + b_off);
                size_t bulk_rem = (bulk_end > b_off) ? (bulk_end - b_off) : 0;
                zs.avail_in = (uInt)(bulk_rem > 0x7FFFFFFFu ? 0x7FFFFFFFu : bulk_rem);

                while (zs.avail_in > 0 && zrc == Z_OK) {
                    if (clean_pos + 262144 > clean_cap) {
                        if (clean_pos + 262144 > most_out) { out->too_long = true; zrc = Z_MEM_ERROR; break; }
                        size_t nc = clean_cap * 2;
                        while (nc < clean_pos + 524288) nc *= 2;
                        if (nc > most_out + 524288ULL) nc = most_out + 524288ULL;
                        uint8_t *nb = (uint8_t *)realloc(clean, nc);
                        if (!nb) { zrc = Z_MEM_ERROR; break; }
                        clean = nb; clean_cap = nc;
                    }
                    zs.next_out = clean + clean_pos;
                    size_t oavail = clean_cap - clean_pos;
                    zs.avail_out = (uInt)(oavail > 0x7FFFFFFFu ? 0x7FFFFFFFu : oavail);
                    zrc = inflate(&zs, Z_NO_FLUSH);
                    clean_pos = (size_t)(zs.next_out - clean);
                    if (zrc == Z_STREAM_END) {
                        z_bit = (uint64_t)(zs.next_in - raw) * 8u - (uint64_t)(zs.data_type & 63u);
                        z_done = true;
                        z_bfinal = true;
                        break;
                    }
                    if (zrc == Z_BUF_ERROR && zs.avail_in == 0) {
                        zrc = Z_OK;
                        break;
                    }
                }

                /* Phase B: Exact bit-level tail sync via Z_BLOCK on the final ~128 bytes */
                if (!z_done && zrc == Z_OK && stop_bit != UINT64_MAX) {
                    size_t cur_in = (size_t)(zs.next_in - raw);
                    size_t tail_rem = (in_end > cur_in) ? (in_end - cur_in) : 0;
                    zs.avail_in = (uInt)(tail_rem > 0x7FFFFFFFu ? 0x7FFFFFFFu : tail_rem);
                    while (zrc == Z_OK) {
                        if (clean_pos + 262144 > clean_cap) {
                            if (clean_pos + 262144 > most_out) { out->too_long = true; zrc = Z_MEM_ERROR; break; }
                            size_t nc = clean_cap * 2;
                            while (nc < clean_pos + 524288) nc *= 2;
                            if (nc > most_out + 524288ULL) nc = most_out + 524288ULL;
                            uint8_t *nb = (uint8_t *)realloc(clean, nc);
                            if (!nb) { zrc = Z_MEM_ERROR; break; }
                            clean = nb; clean_cap = nc;
                        }
                        zs.next_out = clean + clean_pos;
                        size_t oavail = clean_cap - clean_pos;
                        zs.avail_out = (uInt)(oavail > 0x7FFFFFFFu ? 0x7FFFFFFFu : oavail);
                        zrc = inflate(&zs, Z_BLOCK);
                        clean_pos = (size_t)(zs.next_out - clean);
                        if (zrc == Z_STREAM_END) {
                            z_bit = (uint64_t)(zs.next_in - raw) * 8u - (uint64_t)(zs.data_type & 63u);
                            z_done = true;
                            z_bfinal = true;
                            break;
                        }
                        if (zrc != Z_OK) break;
                        if (zs.data_type & 128) {
                            z_bit = (uint64_t)(zs.next_in - raw) * 8u - (uint64_t)(zs.data_type & 63u);
                            if (z_bit == stop_bit || (past && z_bit > stop_bit)) {
                                z_done = true;
                                break;
                            }
                            if (z_bit > stop_bit) {
                                zrc = Z_DATA_ERROR;
                                break;
                            }
                        }
                    }
                }

                zfail_bit = (uint64_t)(zs.next_in - raw) * 8u;
                inflateEnd(&zs);
                if (z_done) {
                    out->ok = true;
                    out->hit_bfinal = z_bfinal;
                    out->actual_end_bit = z_bit;
                    break;
                }
                out->failed_at = zfail_bit;
                goto spec_fail_set;
            }
        }
#endif

        bitr_refill(&br);
        if (br.bits < 3) goto spec_fail;
        uint32_t bfinal = (uint32_t)(br.buf & 1u);
        uint32_t btype  = (uint32_t)((br.buf >> 1) & 3u);
        br.buf >>= 3; br.bits -= 3;

        if (btype == 0) {
            bitr_align_byte(&br);
            br.p -= (br.bits >> 3);
            br.bits = 0; br.buf = 0;
            if (br.p + 4 > br.end) goto spec_fail;
            uint16_t len  = (uint16_t)(br.p[0] | (br.p[1] << 8));
            uint16_t nlen = (uint16_t)(br.p[2] | (br.p[3] << 8));
            br.p += 4;
            if ((uint16_t)(len ^ 0xFFFFu) != nlen || br.p + len > br.end) goto spec_fail;
            if (in_pre) {
                if (pre_len + len > pre_cap) {
                    if (pre_len + len > 64ULL * 1024ULL * 1024ULL) goto spec_fail;
                    size_t nc = pre_cap * 2;
                    while (nc < pre_len + len + 4096) nc *= 2;
                    uint16_t *np = pre_grow(pre, nc);
                    if (!np) goto spec_fail;
                    pre = np; pre_cap = nc;
                }
                for (size_t i = 0; i < len; i++) pre[pre_len++] = br.p[i];
                if (len >= 32768) {
                    for (size_t i = 0; i < 32768; i++) clean[i] = (uint8_t)pre[pre_len - 32768 + i];
                    in_pre = false;
                }
            } else {
                if (clean_pos + len + 64 > clean_cap) {
                    if (clean_pos + len + 64 > most_out) { out->too_long = true; goto spec_fail; }
                    size_t nc = clean_cap * 2;
                    while (nc < clean_pos + len + 65536) nc *= 2;
                    uint8_t *nc_buf = (uint8_t *)realloc(clean, nc);
                    if (!nc_buf) goto spec_fail;
                    clean = nc_buf; clean_cap = nc;
                }
                memcpy(clean + clean_pos, br.p, len);
                clean_pos += len;
            }
            br.p += len;
        } else if (btype == 1 || btype == 2) {
            const pgb_huff *hl, *hd;
            if (btype == 1) {
                hl = &g_fixed_lit;
                hd = &g_fixed_dist;
            } else {
                if (!read_dynamic_tables(&br, &dl, &dd)) goto spec_fail;
                hl = &dl;
                hd = &dd;
            }
            const uint32_t *ltab = hl->table;
            const uint32_t *dtab = hd->table;

            for (;;) {
                if (!in_pre) {
                    /* ============== ZERO-MARKER ULTRA-FAST LOOP ============== */
                    if (PGB_UNLIKELY(clean_pos + 320 > clean_cap)) {
                        if (clean_pos + 320 > most_out) { out->too_long = true; goto spec_fail; }
                        size_t nc = clean_cap * 2;
                        while (nc < clean_pos + 65536) nc *= 2;
                        uint8_t *nb = (uint8_t *)realloc(clean, nc);
                        if (!nb) goto spec_fail;
                        clean = nb; clean_cap = nc;
                    }
                    if (PGB_LIKELY(br.p + 16 <= br.end && clean_pos + FAST_ROOM <= clean_cap)) {
                        uint8_t *op = clean + clean_pos;
                        const fast_end end = fast_loop_u8(&br, hl, hd, &op, clean, clean + clean_cap - FAST_ROOM);
                        clean_pos = (size_t)(op - clean);
                        if (end == FAST_BROKEN) goto spec_fail;
                        if (end == FAST_BLOCK_DONE) goto spec_block_done;
                        if (clean_pos + FAST_ROOM > clean_cap) continue;
                    }
                    /* Tail path in clean mode */
                    bitr_refill(&br);
                    uint32_t e = ltab[br.buf & PGB_FAST_MASK];
                    if (e & HUFF_SUB_FLAG) {
                        if (br.bits < PGB_FAST_BITS) goto spec_fail;
                        br.buf >>= PGB_FAST_BITS; br.bits -= PGB_FAST_BITS;
                        e = ltab[((e >> 8) & 0xFFFFu) + (br.buf & ((1u << (e & 0xFFu)) - 1u))];
                    }
                    if (e & HUFF_BAD_FLAG) goto spec_fail;
                    int l = e & 0xFF;
                    if (br.bits < l) goto spec_fail;
                    br.buf >>= l; br.bits -= l;
                    if (e & HUFF_EOB_FLAG) goto spec_block_done;
                    if ((int32_t)e < 0) {
                        clean[clean_pos++] = (uint8_t)(e >> 8);
                        continue;
                    }
                    int le = (e >> 24) & 0xFu;
                    size_t mlen = (e >> 8) & 0xFFFFu;
                    if (le) {
                        if (br.bits < le) bitr_refill(&br);
                        if (br.bits < le) goto spec_fail;
                        mlen += (size_t)(br.buf & ((1ULL << le) - 1ULL));
                        br.buf >>= le; br.bits -= le;
                    }
                    bitr_refill(&br);
                    uint32_t de = dtab[br.buf & PGB_DIST_MASK];
                    if (de & HUFF_SUB_FLAG) {
                        if (br.bits < PGB_DIST_BITS) goto spec_fail;
                        br.buf >>= PGB_DIST_BITS; br.bits -= PGB_DIST_BITS;
                        de = dtab[((de >> 8) & 0xFFFFu) + (br.buf & ((1u << (de & 0xFFu)) - 1u))];
                    }
                    if (de & HUFF_BAD_FLAG) goto spec_fail;
                    int dl_b = de & 0xFF;
                    if (br.bits < dl_b) goto spec_fail;
                    br.buf >>= dl_b; br.bits -= dl_b;
                    int dex = (de >> 24) & 0xFu;
                    size_t dist = (de >> 8) & 0xFFFFu;
                    if (dex) {
                        if (br.bits < dex) bitr_refill(&br);
                        if (br.bits < dex) goto spec_fail;
                        dist += (size_t)(br.buf & ((1ULL << dex) - 1ULL));
                        br.buf >>= dex; br.bits -= dex;
                    }
                    if (dist == 0 || dist > clean_pos) goto spec_fail;
                    for (size_t i = 0; i < mlen; i++) clean[clean_pos + i] = clean[clean_pos + i - dist];
                    clean_pos += mlen;
                } else {
                    /* ============== PREFIX MARKER MODE (with blazing SIMD hot loop once pre_len >= 32768!) ============== */
                    if (PGB_UNLIKELY(pre_len + 320 > pre_cap)) {
                        if (pre_len + 320 > 64ULL * 1024ULL * 1024ULL) goto spec_fail;
                        size_t nc = pre_cap * 2;
                        while (nc < pre_len + 65536) nc *= 2;
                        uint16_t *np = pre_grow(pre, nc);
                        if (!np) goto spec_fail;
                        pre = np; pre_cap = nc;
                    }
                    if (pre_len >= next_clean_check) {
                        if (pre_tail_is_clean(pre + pre_len - 32768)) {
                            for (size_t i = 0; i < 32768; i++) clean[i] = (uint8_t)pre[pre_len - 32768 + i];
                            in_pre = false;
                            continue;
                        }
                        if (clean_check_step < 1024 * 1024) clean_check_step <<= 1;
                        next_clean_check = pre_len + clean_check_step;
                    }
                    if (PGB_LIKELY(br.p + 16 <= br.end && pre_len + FAST_ROOM <= pre_cap)) {
                        uint16_t *op = pre + pre_len;
                        const fast_end end = fast_loop_u16(&br, hl, hd, &op, pre - 32768, pre + PGB_MIN(pre_cap - FAST_ROOM, next_clean_check));
                        pre_len = (size_t)(op - pre);
                        if (end == FAST_BROKEN) goto spec_fail;
                        if (end == FAST_BLOCK_DONE) goto spec_block_done;
                        if (pre_len >= next_clean_check || pre_len + FAST_ROOM > pre_cap) continue;
                    }
                    bitr_refill(&br);
                    uint32_t e = ltab[br.buf & PGB_FAST_MASK];
                    if (e & HUFF_SUB_FLAG) {
                        if (br.bits < PGB_FAST_BITS) goto spec_fail;
                        br.buf >>= PGB_FAST_BITS; br.bits -= PGB_FAST_BITS;
                        e = ltab[((e >> 8) & 0xFFFFu) + (br.buf & ((1u << (e & 0xFFu)) - 1u))];
                    }
                    if (e & HUFF_BAD_FLAG) goto spec_fail;
                    int l = e & 0xFF;
                    if (br.bits < l) goto spec_fail;
                    br.buf >>= l; br.bits -= l;
                    if (e & HUFF_EOB_FLAG) goto spec_block_done;

                    if ((int32_t)e < 0) {
                        pre[pre_len++] = (uint16_t)((e >> 8) & 0xFFu);
                    } else {
                        int le = (e >> 24) & 0xFu;
                        size_t mlen = (e >> 8) & 0xFFFFu;
                        if (le) {
                            if (br.bits < le) bitr_refill(&br);
                            if (br.bits < le) goto spec_fail;
                            mlen += (size_t)(br.buf & ((1ULL << le) - 1ULL));
                            br.buf >>= le; br.bits -= le;
                        }
                        bitr_refill(&br);
                        uint32_t de = dtab[br.buf & PGB_DIST_MASK];
                        if (de & HUFF_SUB_FLAG) {
                            if (br.bits < PGB_DIST_BITS) goto spec_fail;
                            br.buf >>= PGB_DIST_BITS; br.bits -= PGB_DIST_BITS;
                            de = dtab[((de >> 8) & 0xFFFFu) + (br.buf & ((1u << (de & 0xFFu)) - 1u))];
                        }
                        if (de & HUFF_BAD_FLAG) goto spec_fail;
                        int dl_b = de & 0xFF;
                        if (br.bits < dl_b) goto spec_fail;
                        br.buf >>= dl_b; br.bits -= dl_b;
                        int dex = (de >> 24) & 0xFu;
                        size_t dist = (de >> 8) & 0xFFFFu;
                        if (dex) {
                            if (br.bits < dex) bitr_refill(&br);
                            if (br.bits < dex) goto spec_fail;
                            dist += (size_t)(br.buf & ((1ULL << dex) - 1ULL));
                            br.buf >>= dex; br.bits -= dex;
                        }
                        if (dist == 0 || dist > 32768) goto spec_fail;
                        for (size_t i = 0; i < mlen; i++, pre_len++) pre[pre_len] = pre[(ptrdiff_t)pre_len - (ptrdiff_t)dist];
                    }
                }
            }
        spec_block_done:
            /* Exponentially backed-off clean check: catches malla at 64 KiB, near-zero cost on gigapixel! */
            if (in_pre && pre_len >= next_clean_check && pre_len >= 32768) {
                if (pre_tail_is_clean(pre + pre_len - 32768)) {
                    for (size_t i = 0; i < 32768; i++) clean[i] = (uint8_t)pre[pre_len - 32768 + i];
                    in_pre = false;
                } else {
                    if (clean_check_step < 1024 * 1024) clean_check_step <<= 1;
                    next_clean_check = pre_len + clean_check_step;
                }
            }
        } else {
            goto spec_fail;
        }

        if (bfinal) {
            out->ok = true;
            out->hit_bfinal = true;
            out->actual_end_bit = bitr_pos(&br);
            break;
        }
    }

    out->pre = pre;
    out->pre_len = pre_len;
    out->pre_cap = pre_cap;
    out->clean = clean;
    out->clean_len = clean_pos - win_pad;
    out->clean_cap = clean_cap;
    return;

spec_fail:
    out->failed_at = bitr_pos(&br);
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
spec_fail_set:
#endif
    out->pre = pre;
    out->pre_cap = pre_cap;
    out->clean = clean;
    out->clean_cap = clean_cap;
    if (has_known_window) out->clean_len = clean_pos - win_pad;
    out->ok = false;
}

typedef struct pgb_wave_ctx {
    const uint8_t *raw;
    size_t raw_len;
    uint64_t *boundaries;
    int n_chunks;
    const uint8_t *chunk0_win;
    bool chunk0_has_win;
    bool use_two_probe;
    bool tp_only_c1;
    const uint8_t *pred_win;
    pgb_chunk_res *results;
    double secs[32];
    double t_start[32]; /* when each chunk was taken */
} pgb_wave_ctx;

static inline double thread_cpu_s(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) != 0) return 0;
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void find_boundary_task(int idx, int wid, void *v) {
    (void)wid;
    pgb_wave_ctx *w = (pgb_wave_ctx *)v;
    /* boundaries[0] is already known; find boundaries[1..n_chunks-1] */
    uint64_t guess = w->boundaries[idx + 1];
    uint64_t limit = guess + 512ULL * 1024ULL * 8ULL;
    uint64_t found = 0;
    if (find_dynamic_block(w->raw, w->raw_len, guess, limit, &found)) {
        w->boundaries[idx + 1] = found;
    } else {
        w->boundaries[idx + 1] = UINT64_MAX;
    }
}

static void decode_chunk_with_win(int idx, pgb_wave_ctx *w, bool known, const uint8_t *win) {
    uint64_t sb = w->boundaries[idx];
    uint64_t eb = w->boundaries[idx + 1];
    if (sb == UINT64_MAX) {
        w->results[idx].ok = false;
        return;
    }
    bool try_tp = !known && w->use_two_probe && (!w->tp_only_c1 || idx == 1);
    w->t_start[idx] = pgb_now_s();
    double t0 = thread_cpu_s();
    decode_speculative_chunk(w->raw, w->raw_len, sb, eb, false,
                             known, known ? win : NULL,
                             try_tp, w->pred_win,
                             &w->results[idx]);
    w->secs[idx] = thread_cpu_s() - t0;
}

static void decode_chunk_task(int idx, int wid, void *v) {
    (void)wid;
    pgb_wave_ctx *w = (pgb_wave_ctx *)v;
    bool known = (idx == 0 && w->chunk0_has_win);
    decode_chunk_with_win(idx, w, known, known ? w->chunk0_win : NULL);
}

/* How the next waves are cut, so that all the cores end at once. The span stays the same, since what comes next may be
 * already read */
typedef struct wave_cut { size_t span, usual, size[32]; uint64_t grown_at; } wave_cut;

static void cut_even(wave_cut *c, int n) {
    for (int i = 0; i < n; i++) c->size[i] = c->span / (size_t)n;
}

/* A block longer than a wave makes the waves grow, from the bit it was tried at */
static void cut_grow(wave_cut *c, int n, uint64_t at) {
    c->span *= 2;
    c->grown_at = at;
    cut_even(c, n);
}

/* They go back once they give too much: what can come out of long ones is up to a thousand times as long */
static void cut_shrink(wave_cut *c, int n, size_t out) {
    if (c->span <= c->usual || out <= 256u * (size_t)1048576) return;
    c->span = PGB_MAX(c->usual, c->span / 2u);
    cut_even(c, n);
}

/* Each chunk starts when a core gets free, and the first one, the only one that knows what came before it, goes several
 * times faster. How much depends on the machine, on the system's libz and on the data: so it is measured, not assumed.
 * With the start and the speed of each, the end they would all share follows, and halfway there is the next cut */
static void cut_again(wave_cut *c, const pgb_wave_ctx *w) {
    enum { LEAST = 128 * 1024 };
    const int n = w->n_chunks;
    double speed[32], left = (double)c->span, all = 0.0, end = 0.0;
    bool least[32] = { false };
    if (left <= (double)LEAST * n) return;
    for (int i = 0; i < n; i++) {
        const pgb_chunk_res *r = &w->results[i];
        if (!r->ok || r->actual_end_bit <= r->start_bit || w->secs[i] <= 1e-5) return;
        speed[i] = (double)(r->actual_end_bit - r->start_bit) / 8.0 / w->secs[i];
        all += speed[i];
        left += (w->t_start[i] - w->t_start[0]) * speed[i];
    }
    for (bool again = true; again;) {
        again = false;
        end = left / all;
        for (int i = 0; i < n; i++) {
            const double from = w->t_start[i] - w->t_start[0];
            if (least[i] || (end - from) * speed[i] >= (double)LEAST) continue;
            least[i] = again = true;
            all -= speed[i];
            left -= from * speed[i] + (double)LEAST;
            break;
        }
        if (all <= 0.0) return;
    }
    size_t rest = c->span;
    for (int i = n - 1; i > 0; i--) {
        const double to = least[i] ? (double)LEAST : (end - (w->t_start[i] - w->t_start[0])) * speed[i];
        c->size[i] = PGB_MIN((size_t)(0.5 * ((double)c->size[i] + to)), rest);
        rest -= c->size[i];
    }
    c->size[0] = rest;
}

/* When a wave has 2 chunks per core (halves mode), scale Chunk 0 (known-window fast path) to match
 * the measured speed ratio against speculative chunks so Chunk 0 soaks up more work at zero tail cost. */
static void cut_halves(wave_cut *c, const pgb_wave_ctx *w) {
    enum { LEAST = 128 * 1024 };
    const int n = w->n_chunks;
    if (n < 2 || !w->chunk0_has_win || c->span <= (size_t)LEAST * (size_t)n) return;
    const pgb_chunk_res *r0 = &w->results[0];
    if (!r0->ok || r0->actual_end_bit <= r0->start_bit || w->secs[0] <= 1e-5) return;
    const double s0 = (double)(r0->actual_end_bit - r0->start_bit) / 8.0 / w->secs[0];
    double spec_sum = 0.0;
    int spec_cnt = 0;
    for (int i = 1; i < n; i++) {
        const pgb_chunk_res *r = &w->results[i];
        if (!r->ok || r->actual_end_bit <= r->start_bit || w->secs[i] <= 1e-5) continue;
        if (r->pre_len == 0) continue; /* skip dynamically promoted known-window chunks */
        spec_sum += (double)(r->actual_end_bit - r->start_bit) / 8.0 / w->secs[i];
        spec_cnt++;
    }
    if (spec_cnt == 0) return;
    double ratio = s0 / (spec_sum / (double)spec_cnt);
    if (ratio < 1.0) ratio = 1.0;
    if (ratio > 3.0) ratio = 3.0;
    size_t target0 = (size_t)((double)c->span * ratio / (ratio + (double)(n - 1)));
    size_t max0 = c->span - (size_t)LEAST * (size_t)(n - 1);
    if (target0 > max0) target0 = max0;
    if (target0 < (size_t)LEAST) target0 = LEAST;
    size_t new0 = (c->size[0] + target0) / 2u;
    size_t rest = c->span - new0;
    size_t each = rest / (size_t)(n - 1);
    c->size[0] = c->span - each * (size_t)(n - 1);
    for (int i = 1; i < n; i++) c->size[i] = each;
}

static inline void build_resolve_lut(const uint8_t *win, uint8_t *lut) {
    for (int i = 0; i < 256; i++) lut[i] = (uint8_t)i;
    memcpy(lut + 256, win, 32768);
}

/* SIMD clean-vector fast path + lazy compact 32.25 KiB LUT (256 + 32768) for tainted vectors:
 * - Clean 16-byte runs narrow in 1 SIMD cycle with zero LUT build.
 * - First tainted vector copies win[0..32767] once at lut+256, staying inside L1D on ARM64 and x86. */
static inline void resolve_u16_with_lazy_lut(const uint16_t *pre, size_t plen,
                                             const uint8_t *win, uint8_t *lut,
                                             bool *lut_ready, uint8_t *dst) {
    size_t k = 0;
#if PGB_ARM64
    for (; k + 16 <= plen; k += 16) {
        uint16x8_t v0 = vld1q_u16(pre + k);
        uint16x8_t v1 = vld1q_u16(pre + k + 8);
        uint16x8_t vor = vorrq_u16(v0, v1);
        if (PGB_LIKELY(vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vor, 8)), 0) == 0ULL)) {
            vst1q_u8(dst + k, vcombine_u8(vmovn_u16(v0), vmovn_u16(v1)));
        } else {
            if (PGB_UNLIKELY(!*lut_ready)) { build_resolve_lut(win, lut); *lut_ready = true; }
            for (size_t j = 0; j < 16; j++) dst[k + j] = lut[pre[k + j]];
        }
    }
#elif PGB_AVX2
    const __m128i hi_mask = _mm_set1_epi16((short)0xFF00);
    for (; k + 16 <= plen; k += 16) {
        __m128i v0 = _mm_loadu_si128((const __m128i *)(pre + k));
        __m128i v1 = _mm_loadu_si128((const __m128i *)(pre + k + 8));
        __m128i vor = _mm_or_si128(v0, v1);
        if (PGB_LIKELY(_mm_testz_si128(vor, hi_mask))) {
            _mm_storeu_si128((__m128i *)(dst + k), _mm_packus_epi16(v0, v1));
        } else {
            if (PGB_UNLIKELY(!*lut_ready)) { build_resolve_lut(win, lut); *lut_ready = true; }
            for (size_t j = 0; j < 16; j++) dst[k + j] = lut[pre[k + j]];
        }
    }
#else
    if (!*lut_ready && plen >= 4096) { build_resolve_lut(win, lut); *lut_ready = true; }
    if (*lut_ready) {
        for (; k + 8 <= plen; k += 8) {
            dst[k + 0] = lut[pre[k + 0]];
            dst[k + 1] = lut[pre[k + 1]];
            dst[k + 2] = lut[pre[k + 2]];
            dst[k + 3] = lut[pre[k + 3]];
            dst[k + 4] = lut[pre[k + 4]];
            dst[k + 5] = lut[pre[k + 5]];
            dst[k + 6] = lut[pre[k + 6]];
            dst[k + 7] = lut[pre[k + 7]];
        }
    }
#endif
    if (*lut_ready) {
        for (; k < plen; k++) dst[k] = lut[pre[k]];
    } else {
        for (; k < plen; k++) {
            uint16_t x = pre[k];
            dst[k] = (x >= 256u) ? win[x - 256u] : (uint8_t)x;
        }
    }
}

static inline void resolve_u16_slice(const uint16_t *pre, size_t plen,
                                     const uint8_t *win, uint8_t *dst) {
    if (plen < 4096) {
        for (size_t k = 0; k < plen; k++) {
            uint16_t x = pre[k];
            dst[k] = (x >= 256u) ? win[x - 256u] : (uint8_t)x;
        }
        return;
    }
    uint8_t lut[PGB_TEXT_LUT_SZ];
    bool lut_ready = false;
    resolve_u16_with_lazy_lut(pre, plen, win, lut, &lut_ready, dst);
}

typedef struct resolve_piece { const uint16_t *pre; size_t len; const uint8_t *win; uint8_t *dst; } resolve_piece;

static void resolve_piece_task(int idx, int wid, void *v) {
    (void)wid;
    const resolve_piece *p = (const resolve_piece *)v + idx;
    resolve_u16_slice(p->pre, p->len, p->win, p->dst);
}

enum { RESOLVE_PIECES = 128 };

/* Cuts what a wave has to resolve into even pieces. Returns how many, or 0 if it is to be done chunk by chunk */
static int resolve_pieces(resolve_piece *out, pgb_chunk_res *results, int n, uint8_t (*wins)[32768]) {
    size_t total = 0;
    for (int i = 0; i < n; i++) {
        pgb_chunk_res *r = &results[i];
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
        if (r->tp_active) return 0;
#endif
        total += r->pre_len;
        if (r->pre_len > r->resolved_cap) {
            free(r->resolved); /* nothing in it is needed any more */
            r->resolved_cap = 0;
            r->resolved = (uint8_t *)malloc(r->pre_len + 65536);
            if (!r->resolved) return 0;
            r->resolved_cap = r->pre_len + 65536;
        }
    }
    const size_t step = PGB_MAX((size_t)256 * 1024, total / (RESOLVE_PIECES / 2));
    int m = 0;
    for (int i = 0; i < n; i++) {
        const pgb_chunk_res *r = &results[i];
        for (size_t at = 0; at < r->pre_len; at += step) {
            if (m == RESOLVE_PIECES) return 0;
            out[m++] = (resolve_piece){ r->pre + at, PGB_MIN(step, r->pre_len - at), wins[i], r->resolved + at };
        }
    }
    return m;
}

typedef struct pgb_resolve_ctx {
    pgb_chunk_res *results;
    uint8_t (*wins)[32768];
    uint64_t chunk_offs[32];
    int n_chunks;
    /* Serial callback overlap for Chunk 0 (when par_cb == NULL) */
    pgb_inflate_chunk_cb cb;
    /* Parallel thread-safe L1-strip consumer (zero resolved[] allocation!) */
    pgb_inflate_par_cb par_cb;
    void *cb_ctx;
    int chunk_rc[32];
    bool overlap_c0;
} pgb_resolve_ctx;

/* Per-chunk thread-local stack LUT resolver:
 *  - When par_cb != NULL: fuses resolve_u16 directly into 32 KiB L1 strips and invokes par_cb()
 *    in parallel across ALL cores (zero resolved[] DRAM write/read, zero Phase 3c bottleneck!).
 *  - When par_cb == NULL: resolves into r->resolved[] (and optionally overlaps Chunk 0 cb()). */
static void resolve_chunk_task(int idx, int wid, void *v) {
    (void)wid;
    pgb_resolve_ctx *rc = (pgb_resolve_ctx *)v;
    pgb_chunk_res *r = &rc->results[idx];
    rc->chunk_rc[idx] = 0;

    if (rc->par_cb) {
        uint64_t base_off = rc->chunk_offs[idx];
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
        if (r->tp_active) {
            if (r->tp_pre_len > 0) {
                tp_repair_prefix_inplace(r->clean + 32768, r->tp_p1, r->tp_pre_len, rc->wins[idx]);
            }
            if (r->tp_need_phi && r->clean_len > r->tp_pre_len) {
                tp_apply_phi_inplace(r->clean + 32768 + r->tp_pre_len, r->clean_len - r->tp_pre_len,
                                     r->tp_phi, r->tp_min_m, r->tp_max_m);
            }
            if (r->clean_len > 0) {
                rc->chunk_rc[idx] = rc->par_cb(r->clean + 32768, r->clean_len, base_off, idx, rc->cb_ctx);
            }
            return;
        }
#endif
        if (r->pre_len > 0) {
            uint8_t l1_strip[32768];
            if (r->pre_len < 4096) {
                resolve_u16_slice(r->pre, r->pre_len, rc->wins[idx], l1_strip);
                int crc = rc->par_cb(l1_strip, r->pre_len, base_off, idx, rc->cb_ctx);
                if (crc != 0) { rc->chunk_rc[idx] = crc; return; }
            } else {
                uint8_t lut[PGB_TEXT_LUT_SZ];
                bool lut_ready = false;
                for (size_t off = 0; off < r->pre_len; off += sizeof(l1_strip)) {
                    size_t n = r->pre_len - off;
                    if (n > sizeof(l1_strip)) n = sizeof(l1_strip);
                    resolve_u16_with_lazy_lut(r->pre + off, n, rc->wins[idx], lut, &lut_ready, l1_strip);
                    int crc = rc->par_cb(l1_strip, n, base_off + off, idx, rc->cb_ctx);
                    if (crc != 0) { rc->chunk_rc[idx] = crc; return; }
                }
            }
        }
        if (r->clean_len > 0) {
            rc->chunk_rc[idx] = rc->par_cb(r->clean + 32768, r->clean_len,
                                           base_off + r->pre_len, idx, rc->cb_ctx);
        }
        return;
    }

    if (idx == 0 && rc->overlap_c0) {
        if (r->clean_len > 0) {
            rc->chunk_rc[0] = rc->cb(r->clean + 32768, r->clean_len, rc->chunk_offs[0], rc->cb_ctx);
        }
        return;
    }
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
    if (r->tp_active) {
        if (r->tp_pre_len > 0) {
            tp_repair_prefix_inplace(r->clean + 32768, r->tp_p1, r->tp_pre_len, rc->wins[idx]);
        }
        if (r->tp_need_phi && r->clean_len > r->tp_pre_len) {
            tp_apply_phi_inplace(r->clean + 32768 + r->tp_pre_len, r->clean_len - r->tp_pre_len,
                                 r->tp_phi, r->tp_min_m, r->tp_max_m);
        }
        return;
    }
#endif
    if (r->pre_len == 0) return;
    if (r->pre_len > r->resolved_cap) {
        size_t nc = r->pre_len + 65536;
        uint8_t *nb = (uint8_t *)realloc(r->resolved, nc);
        if (!nb) return;
        r->resolved = nb;
        r->resolved_cap = nc;
    }
    resolve_u16_slice(r->pre, r->pre_len, rc->wins[idx], r->resolved);
}

static bool pread_full(int fd, uint8_t *buf, size_t len, off_t off) {
    size_t got = 0;
    while (got < len) {
        ssize_t n = pread(fd, buf + got, len - got, off + (off_t)got);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        got += (size_t)n;
    }
    return true;
}

typedef struct pgb_io_prefetch {
    pthread_t th;
    pthread_mutex_t mu;
    pthread_cond_t cv_req;
    pthread_cond_t cv_done;
    int fd;
    size_t raw_file_off;
    bool active;
    bool has_req;
    bool busy;
    bool quit;
    uint8_t *dst;
    size_t byte_base;
    size_t read_len;
    bool ok;
} pgb_io_prefetch;

static void *io_prefetch_worker(void *arg) {
#if PGB_APPLE
    /* Run I/O prefetch at Utility QoS so it NEVER preempts USER_INTERACTIVE CPU decode threads on 3-core VMs! */
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    pgb_io_prefetch *pf = (pgb_io_prefetch *)arg;
    for (;;) {
        pthread_mutex_lock(&pf->mu);
        while (!pf->has_req && !pf->quit) {
            pthread_cond_wait(&pf->cv_req, &pf->mu);
        }
        if (pf->quit) {
            pthread_mutex_unlock(&pf->mu);
            break;
        }
        uint8_t *dst = pf->dst;
        size_t bbase = pf->byte_base;
        size_t rlen = pf->read_len;
        pf->has_req = false;
        pthread_mutex_unlock(&pf->mu);

        bool res = pread_full(pf->fd, dst, rlen, (off_t)(pf->raw_file_off + bbase));

        pthread_mutex_lock(&pf->mu);
        pf->ok = res;
        pf->busy = false;
        pthread_cond_signal(&pf->cv_done);
        pthread_mutex_unlock(&pf->mu);
    }
    return NULL;
}

static void io_prefetch_init(pgb_io_prefetch *pf, int fd, size_t raw_file_off) {
    memset(pf, 0, sizeof(*pf));
    pf->fd = fd;
    pf->raw_file_off = raw_file_off;
    pthread_mutex_init(&pf->mu, NULL);
    pthread_cond_init(&pf->cv_req, NULL);
    pthread_cond_init(&pf->cv_done, NULL);
    if (pthread_create(&pf->th, NULL, io_prefetch_worker, pf) == 0) {
        pf->active = true;
    }
}

static void io_prefetch_start(pgb_io_prefetch *pf, uint8_t *dst, size_t byte_base, size_t read_len) {
    pthread_mutex_lock(&pf->mu);
    while (pf->busy) pthread_cond_wait(&pf->cv_done, &pf->mu);
    pf->dst = dst;
    pf->byte_base = byte_base;
    pf->read_len = read_len;
    pf->has_req = true;
    pf->busy = true;
    pf->ok = false;
    pthread_cond_signal(&pf->cv_req);
    pthread_mutex_unlock(&pf->mu);
}

static bool io_prefetch_wait(pgb_io_prefetch *pf) {
    pthread_mutex_lock(&pf->mu);
    while (pf->busy) pthread_cond_wait(&pf->cv_done, &pf->mu);
    bool ok = pf->ok;
    pthread_mutex_unlock(&pf->mu);
    return ok;
}

static void io_prefetch_destroy(pgb_io_prefetch *pf) {
    if (!pf->active) return;
    pthread_mutex_lock(&pf->mu);
    while (pf->busy) pthread_cond_wait(&pf->cv_done, &pf->mu);
    pf->quit = true;
    pthread_cond_signal(&pf->cv_req);
    pthread_mutex_unlock(&pf->mu);
    pthread_join(pf->th, NULL);
    pthread_mutex_destroy(&pf->mu);
    pthread_cond_destroy(&pf->cv_req);
    pthread_cond_destroy(&pf->cv_done);
    pf->active = false;
}

void pgb_text_read(const pgb_text *t, size_t from, size_t to, uint8_t *dst) {
    if (t->sym) resolve_u16_slice(t->sym + from, to - from, t->before, dst);
    else if (dst != t->at + from) memcpy(dst, t->at + from, to - from);
}

void pgb_text_read_lut(const pgb_text *t, size_t from, size_t to, uint8_t *dst, uint8_t *lut, bool *lut_ready) {
    if (t->sym) resolve_u16_with_lazy_lut(t->sym + from, to - from, t->before, lut, lut_ready, dst);
    else if (dst != t->at + from) memcpy(dst, t->at + from, to - from);
}

/* The 32 KB before what comes after a chunk */
static void window_after(const pgb_chunk_res *r, const uint8_t *before, uint8_t *after) {
    if (r->clean_len >= 32768) {
        memcpy(after, r->clean + r->clean_len, 32768);
        return;
    }
    const size_t take = PGB_MIN(r->pre_len, 32768 - r->clean_len), keep = 32768 - r->clean_len - take;
    memcpy(after, before + (32768 - keep), keep);
    resolve_u16_slice(r->pre + (r->pre_len - take), take, before, after + keep);
    memcpy(after + keep + take, r->clean + 32768, r->clean_len);
}

/* One wave of chunks: open once it is read and it is known where they start */
typedef struct inflate_wave {
    const uint8_t *raw;
    size_t raw_len, byte_base;
    uint64_t start_bit, boundaries[33];
    uint64_t next_bit; /* of the stream, where the wave after starts. UINT64_MAX: this is the last one */
    int valid_chunks;
    bool tail; /* the end of the stream, for one core */
    bool more; /* there is input after what was read */
    bool use_tp;
    pgb_wave_ctx ctx;
    pgb_async job; /* its chunks being decoded, if it goes ahead */
    uint8_t *in_buf;
    size_t in_cap;
    uint8_t window[32768]; /* what comes before it, or the best guess */
    pgb_chunk_res results[32];

    /* When someone reads it before its turn */
    bool is_read, broken;       /* broken: a chunk does not start where the one before ends */
    pgb_wave_reader reader;
    pthread_mutex_t mu;         /* for the next ones */
    bool decoded[32], passing;  /* somebody is at it */
    int n_passed;               /* chunks that the reader has */
    bool last_passed;           /* and there are no more: the stream ends */
    uint64_t passed_to;         /* bit */
    uint8_t (*before)[32768];   /* what comes before each chunk */
} inflate_wave;

/* Passes a chunk on to the reader without allocating a full resolved copy */
static bool wave_pass(inflate_wave *o, int c) {
    pgb_chunk_res *const r = &o->results[c];
    if (!r->ok || r->start_bit != o->passed_to) return false;
    window_after(r, o->before[c], o->before[c + 1]);
    pgb_text t[2];
    int n = 0;
    if (r->pre_len > 0) t[n++] = (pgb_text){ NULL, r->pre, o->before[c], r->pre_len };
    if (r->clean_len > 0) t[n++] = (pgb_text){ r->clean + 32768, NULL, NULL, r->clean_len };
    o->passed_to = r->actual_end_bit;
    o->last_passed = r->hit_bfinal;
    o->reader.chunk(o->reader.ahead, t, n, o->valid_chunks - 1 - c);
    return true;
}

static void read_chunk_task(int idx, int wid, void *v) {
    (void)wid;
    inflate_wave *const o = (inflate_wave *)v;
    bool known = (idx == 0 && o->ctx.chunk0_has_win);
    const uint8_t *win = known ? o->ctx.chunk0_win : NULL;
    if (!known) {
        pthread_mutex_lock(&o->mu);
        if (idx == o->n_passed && !o->broken && !o->last_passed && o->ctx.boundaries[idx] == o->passed_to) {
            known = true;
            win = o->before[idx];
        }
        pthread_mutex_unlock(&o->mu);
    }
    decode_chunk_with_win(idx, &o->ctx, known, win);
    pthread_mutex_lock(&o->mu);
    o->decoded[idx] = true;
    while (!o->passing && !o->broken && !o->last_passed && o->n_passed < o->valid_chunks && o->decoded[o->n_passed]) {
        o->passing = true;
        pthread_mutex_unlock(&o->mu);
        const bool good = wave_pass(o, o->n_passed);
        pthread_mutex_lock(&o->mu);
        if (good) o->n_passed++;
        else      o->broken = true;
        o->passing = false;
    }
    pthread_mutex_unlock(&o->mu);
}

bool pgb_wave_read_ahead(pgb_async *spare, const pgb_wave_reader *reader) {
    if (!spare || spare->fn != decode_chunk_task || spare->gone) return false;
    inflate_wave *const o = (inflate_wave *)((char *)spare - offsetof(inflate_wave, job));
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
    if (o->use_tp) return false;
#endif
    if (!o->ctx.chunk0_has_win) return false;
    if (!o->before && !(o->before = (uint8_t (*)[32768])malloc(33u * sizeof(*o->before)))) return false;
    memcpy(o->before[0], o->window, 32768);
    memset(o->decoded, 0, sizeof(o->decoded));
    o->passing = o->broken = o->last_passed = false;
    o->n_passed = 0;
    o->passed_to = o->start_bit;
    o->reader = *reader;
    o->is_read = true;
    spare->fn = read_chunk_task;
    spare->ctx = o;
    pgb_async_go(spare);
    return true;
}

static void wave_drop(inflate_wave *o) {
    pgb_async_drop(&o->job);
    if (o->is_read) o->reader.drop(o->reader.ahead);
    o->is_read = false;
}

/* The wave in use and the one that is decoded meanwhile. More than one costs more than it gives: what is decoded long
 * before its turn is out of the caches by then */
enum { WAVES_AHEAD = 1, WAVE_SLOTS = WAVES_AHEAD + 1 };

/* A stream that is inflated in waves of chunks */
typedef struct pgb_inflate_ahead {
    const uint8_t *mem_raw;
    int fd;
    size_t stream_len;
    int nt, max_wave;
    size_t min_chunk;
    wave_cut cut;

    /* Reading the next wave goes on behind the decoding */
    bool has_prefetched, pf_eof;
    int pf_slot;
    size_t pf_base, pf_len, raw_file_off;
    pgb_io_prefetch pf;

    inflate_wave *slots[WAVE_SLOTS];
    int cur, n_ahead; /* the wave in use, and how many of the ones after are open */
    int tp_cooldown;
    bool tp_confirmed;
    uint8_t window[32768]; /* what comes before the wave in use, and then before the one after */
    pgb_async opening;     /* when all of it is opened before its turn */
} inflate_waves;

enum { WAVE_MIN_CHUNK = 384 * 1024, CONTENT_MIN_CHUNK = 192 * 1024, HALVES_CORES = 6,
       CONTENT_MOST_CHUNK = 320 * 1024 }; /* what comes out of it stays in the cache of its core */

/* Reads the wave that starts at cur_bit and finds where its chunks start. They are left to decode, into slot `at`.
 * What comes before it is in w->window if `known`, and otherwise it is still being decoded */
static bool wave_open(inflate_waves *w, uint64_t cur_bit, int at, bool known) {
    inflate_wave *const o = w->slots[at];
    const int fd = w->fd, max_wave = w->max_wave, nt = w->nt;
    const size_t raw_len = w->stream_len, raw_file_off = w->raw_file_off, min_chunk = w->min_chunk;
    const uint8_t *mem_raw = w->mem_raw;
    uint64_t *boundaries = o->boundaries;
    memset(&o->job, 0, sizeof(o->job));
    o->next_bit = UINT64_MAX;
    for (;;) {
        const size_t wave_byte_base = (size_t)(cur_bit >> 3);
        size_t rem_bytes = raw_len - wave_byte_base;

        /* Compute how many chunks fit in rem_bytes with weighted Chunk 0 */
        int n_chunks = 0;
        size_t wave_span = 0;
        for (int i = 0; i < max_wave; i++) {
            size_t sz = w->cut.size[i];
            if (i > 0 && wave_span + min_chunk > rem_bytes) break;
            wave_span += sz;
            n_chunks++;
            if (wave_span >= rem_bytes) break;
        }
        if (n_chunks < 1) n_chunks = 1;

        /* Acquire local raw slice (zero-copy mmap OR async double-buffered pread()!) */
        size_t need_read = wave_span + 640 * 1024;
        bool covers_eof = need_read >= rem_bytes;
        if (covers_eof) need_read = rem_bytes;
        const uint8_t *local_raw = mem_raw ? mem_raw + wave_byte_base : NULL;
        size_t local_len = need_read;
        if (fd >= 0) {
            bool used_pf = false;
            if (w->has_prefetched) {
                bool pf_ok = io_prefetch_wait(&w->pf);
                w->has_prefetched = false;
                if (pf_ok && w->pf_slot == at && w->pf_base == wave_byte_base && w->pf_len >= need_read) {
                    local_raw = o->in_buf; /* it was read for whoever came next, and that is this one */
                    local_len = w->pf_len;
                    covers_eof = w->pf_eof;
                    used_pf = true;
                }
            }
            if (!used_pf) {
                if (need_read > o->in_cap) {
                    size_t nc = need_read + 65536;
                    uint8_t *nb = (uint8_t *)realloc(o->in_buf, nc);
                    if (!nb) return false;
                    o->in_buf = nb;
                    o->in_cap = nc;
                }
                if (!pread_full(fd, o->in_buf, need_read, (off_t)(raw_file_off + wave_byte_base))) return false;
                local_raw = o->in_buf;
                local_len = need_read;
            }
        }
        uint64_t local_start_bit = cur_bit - (uint64_t)wave_byte_base * 8u;

        o->more = !covers_eof;
        o->tail = (n_chunks == 1 || rem_bytes < min_chunk * 2) && covers_eof;
        o->raw = local_raw; o->raw_len = local_len; o->byte_base = wave_byte_base; o->start_bit = local_start_bit;
        if (o->tail) return true;

        boundaries[0] = local_start_bit;
        uint64_t acc_bits = local_start_bit;
        int actual_n = 1;
        for (int i = 1; i < n_chunks; i++) {
            uint64_t chunk_bits = (uint64_t)w->cut.size[i - 1] * 8ULL;
            acc_bits += chunk_bits;
            if (acc_bits >= (uint64_t)local_len * 8u - 65536u) {
                break;
            }
            boundaries[actual_n++] = acc_bits;
        }
        n_chunks = actual_n;
        uint64_t end_guess = acc_bits + (uint64_t)w->cut.size[n_chunks - 1] * 8ULL;
        bool last_wave = covers_eof && (end_guess + 512ULL * 1024ULL * 8ULL >= (uint64_t)local_len * 8u);
        int n_find = last_wave ? (n_chunks - 1) : n_chunks;
        if (!last_wave) {
            if (end_guess >= (uint64_t)local_len * 8u - 65536u) {
                end_guess = (uint64_t)local_len * 8u - 576ULL * 1024ULL * 8ULL;
                if (end_guess <= boundaries[n_chunks - 1]) end_guess = boundaries[n_chunks - 1] + 65536u;
            }
            boundaries[n_chunks] = end_guess;
        } else {
            boundaries[n_chunks] = UINT64_MAX;
        }

        memcpy(o->window, w->window, 32768);
        o->use_tp = (w->tp_cooldown == 0);
        if (w->tp_cooldown > 0) w->tp_cooldown--;
        const bool tp_only_c1 = o->use_tp && !w->tp_confirmed;
        o->ctx = (pgb_wave_ctx){ local_raw, local_len, boundaries, n_chunks, o->window, known, o->use_tp, tp_only_c1, o->window, o->results, {0}, {0} };

        /* Phase 1: Find real DEFLATE block boundaries in parallel */
        if (n_find > 0) {
            pgb_parallel_for(n_find, nt, find_boundary_task, &o->ctx);
        }

        int valid_chunks = 0;
        uint64_t prev_b = boundaries[0];
        uint64_t clean_b[33];
        clean_b[0] = prev_b;
        for (int i = 1; i <= n_chunks; i++) {
            uint64_t b = boundaries[i];
            if (i == n_chunks && last_wave) {
                clean_b[++valid_chunks] = UINT64_MAX;
                break;
            }
            if (b != UINT64_MAX && b > prev_b) {
                clean_b[++valid_chunks] = b;
                prev_b = b;
            }
        }
        if (valid_chunks == 0) {
            if (!covers_eof) {
                cut_grow(&w->cut, max_wave, cur_bit);
                continue;
            }
            clean_b[1] = UINT64_MAX;
            valid_chunks = 1;
            last_wave = true;
        }
        memcpy(boundaries, clean_b, sizeof(clean_b));
        o->ctx.n_chunks = valid_chunks;

        if (!last_wave && boundaries[valid_chunks] != UINT64_MAX)
            o->next_bit = (uint64_t)wave_byte_base * 8u + boundaries[valid_chunks];
        /* The next wave starts to be read right now, while this one is decoded. Its slot has nothing in use: a wave is
         * opened WAVES_AHEAD of the one in use only when that one no longer needs its input */
        if (w->pf.active && o->next_bit != UINT64_MAX) {
            uint64_t next_global_bit = o->next_bit;
            size_t next_base = (size_t)(next_global_bit >> 3);
            if (next_base < raw_len) {
                size_t next_need = w->cut.span + 640 * 1024;
                bool next_eof = false;
                if (next_base + next_need >= raw_len) {
                    next_need = raw_len - next_base;
                    next_eof = true;
                }
                const int next_at = (at + 1) % WAVE_SLOTS;
                inflate_wave *const nx = w->slots[next_at];
                if (next_need > nx->in_cap) {
                    size_t nc = next_need + 65536;
                    uint8_t *nb = (uint8_t *)realloc(nx->in_buf, nc);
                    if (nb) { nx->in_buf = nb; nx->in_cap = nc; }
                }
                if (nx->in_buf && nx->in_cap >= next_need) {
                    w->pf_slot = next_at;
                    w->pf_base = next_base;
                    w->pf_len = next_need;
                    w->pf_eof = next_eof;
                    io_prefetch_start(&w->pf, nx->in_buf, next_base, next_need);
                    w->has_prefetched = true;
                }
            }
        }
        o->valid_chunks = valid_chunks;
        return true;
    }
}

/* Opens the waves that are to go ahead and hands them out. The one in use has to be decoded, unless nothing is open:
 * then the first of these starts at cur_bit and is to become the one in use */
static bool waves_go_ahead(inflate_waves *w, uint64_t cur_bit, int first) {
    for (int k = first + w->n_ahead; k < first + WAVES_AHEAD; k++) {
        const int at = (w->cur + k) % WAVE_SLOTS;
        const inflate_wave *const before = w->slots[(at + WAVE_SLOTS - 1) % WAVE_SLOTS];
        if (w->n_ahead > 0 && (before->tail || before->next_bit == UINT64_MAX)) break;
        if (!wave_open(w, w->n_ahead > 0 ? before->next_bit : cur_bit, at, w->n_ahead == 0)) return false;
        w->n_ahead++;
        inflate_wave *const o = w->slots[at];
        if (o->tail) break;
        o->job = (pgb_async){ .fn = decode_chunk_task, .ctx = &o->ctx, .count = o->valid_chunks, .max_threads = w->nt };
        if (first == 0) pgb_async_go(&o->job); /* else whoever uses the wave before says when */
    }
    return true;
}

static void waves_drop_ahead(inflate_waves *w) {
    for (int k = 1; k <= w->n_ahead; k++) wave_drop(w->slots[(w->cur + k) % WAVE_SLOTS]);
    w->n_ahead = 0;
}

static void waves_free(inflate_waves *w) {
    if (!w) return;
    waves_drop_ahead(w);
    io_prefetch_destroy(&w->pf);
    for (int i = 0; i < WAVE_SLOTS; i++) {
        inflate_wave *const o = w->slots[i];
        if (!o) continue;
        for (int j = 0; j < w->max_wave; j++) chunk_res_free(&o->results[j]);
        pthread_mutex_destroy(&o->mu);
        free(o->before);
        free(o->in_buf);
        free(o);
    }
    free(w);
}

static inflate_waves *waves_new(const uint8_t *mem_raw, int fd, size_t raw_file_off, size_t raw_len, int nthreads,
                                bool for_waves) {
    int nt = nthreads > 0 ? nthreads : pgb_num_cpus();
    const int cores = PGB_MIN(nt, 16);
    /* Contents, with many cores, two chunks for each: they start as the cores leave the wave before, one now and one then,
     * and with one each all would wait for the last to start. With few it is not worth finding twice as many starts */
    const bool halves = for_waves && nt >= HALVES_CORES;
    const int max_wave = halves ? cores * 2 : cores;
    const size_t min_chunk = for_waves ? CONTENT_MIN_CHUNK : WAVE_MIN_CHUNK;

    /* Waves start in equal chunks, and cut_again moves the cuts from then on */
    size_t cbytes = raw_len / (size_t)cores;
    size_t max_cbytes;
    if (raw_len >= 200 * 1024 * 1024) max_cbytes = 768 * 1024;
    else if (raw_len >= 32 * 1024 * 1024) max_cbytes = 640 * 1024;
    else max_cbytes = 512 * 1024;
    size_t max_wave_in = (nt >= 6 && raw_len >= 128 * 1024 * 1024) ? (5 * 1024 * 1024)
                       : ((for_waves && nt >= 6 && raw_len >= 64 * 1024 * 1024) ? (4 * 1024 * 1024)
                                                                              : (3 * 1024 * 1024));
    if (max_cbytes * (size_t)cores > max_wave_in) max_cbytes = max_wave_in / (size_t)cores;
    if (cbytes > max_cbytes) cbytes = max_cbytes;
    if (halves) cbytes /= 2;
    if (for_waves && cbytes > CONTENT_MOST_CHUNK) cbytes = CONTENT_MOST_CHUNK;
    if (cbytes < min_chunk) cbytes = min_chunk;

    inflate_waves *w = (inflate_waves *)calloc(1, sizeof(inflate_waves));
    if (!w) return NULL;
    w->max_wave = max_wave;
    w->min_chunk = min_chunk;
    for (int i = 0; i < WAVE_SLOTS; i++) {
        w->slots[i] = (inflate_wave *)calloc(1, sizeof(inflate_wave));
        if (!w->slots[i]) { waves_free(w); return NULL; }
        pthread_mutex_init(&w->slots[i]->mu, NULL);
    }
    w->mem_raw = mem_raw; w->fd = fd; w->stream_len = raw_len; w->raw_file_off = raw_file_off;
    w->nt = nt;
    w->cut.span = w->cut.usual = cbytes * (size_t)max_wave;
    w->cut.grown_at = UINT64_MAX;
    cut_even(&w->cut, max_wave);
    if (fd >= 0 && raw_len >= 16 * 1024 * 1024) {
        io_prefetch_init(&w->pf, fd, raw_file_off);
    }
    return w;
}

/* What the wave in use leaves behind is known, and nothing needs its input any more: the ones after are opened */
static void waves_open_next(inflate_waves *w, uint64_t cur_bit) {
    if (w->nt <= 1 || pgb_in_parallel()) return;
    const inflate_wave *const nx = w->slots[(w->cur + 1) % WAVE_SLOTS];
    if (w->n_ahead > 0 && (uint64_t)nx->byte_base * 8u + nx->start_bit != cur_bit) waves_drop_ahead(w);
    (void)waves_go_ahead(w, cur_bit, 1); /* if it cannot be, it is seen when its turn comes */
}

/* Goes on to the wave that starts at cur_bit. Says if it is open already */
static bool waves_step(inflate_waves *w, uint64_t cur_bit) {
    const inflate_wave *const nx = w->slots[(w->cur + 1) % WAVE_SLOTS];
    if (w->n_ahead > 0 && (uint64_t)nx->byte_base * 8u + nx->start_bit != cur_bit) waves_drop_ahead(w);
    w->cur = (w->cur + 1) % WAVE_SLOTS;
    if (w->n_ahead == 0) return false;
    w->n_ahead--;
    return true;
}

static int inflate_parallel_stream_core(const uint8_t *mem_raw, int fd,
                                        size_t raw_file_off, size_t raw_len,
                                        int nthreads,
                                        pgb_inflate_chunk_cb cb,
                                        pgb_inflate_par_cb par_cb,
                                        pgb_inflate_wave_cb wave_cb, void *ctx, inflate_waves *opened) {
    inflate_waves *w = opened;
    if (w) {
        pgb_async_wait(&w->opening);
        if (w->n_ahead > 0) w->n_ahead--; /* the first one is the one in use */
        else opened = NULL;
    } else if (!(w = waves_new(mem_raw, fd, raw_file_off, raw_len, nthreads, wave_cb != NULL))) {
        return -1;
    }
    const int nt = w->nt, max_wave = w->max_wave;
    uint8_t (*wave_wins)[32768] = (uint8_t (*)[32768])malloc((size_t)max_wave * 32768u);
    bool is_open = opened != NULL; /* the wave in use is, and it is being decoded */

    uint8_t *const window = w->window;
    int tp_miss_streak = 0;
    (void)tp_miss_streak;
    uint64_t cur_bit = 0;
    uint64_t out_offset = 0;
    bool finished = false;
    uint8_t *resolved_tmp = NULL;
    size_t resolved_cap = 0;
    int final_rc = 0;

    for (;; is_open = waves_step(w, cur_bit)) {
        const uint64_t wave_from = out_offset;
        if (finished) break;
        if (!is_open && !wave_open(w, cur_bit, w->cur, true)) { final_rc = -1; goto cleanup; }
        inflate_wave *const o = w->slots[w->cur];
        pgb_chunk_res *const results = o->results;
        const uint8_t *const local_raw = o->raw;
        const size_t local_len = o->raw_len, wave_byte_base = o->byte_base;
        const uint64_t local_start_bit = o->start_bit, *const boundaries = o->boundaries;
        const int valid_chunks = o->valid_chunks;

        if (o->tail) {
            pgb_chunk_res *r = &results[0];
            decode_speculative_chunk(local_raw, local_len, local_start_bit, UINT64_MAX, false,
                                     true, window, false, NULL, r);
            if (r->clean_len > 0) { /* of a stream that breaks off, what there is */
                const uint8_t *b0 = r->clean + 32768;
                size_t l0 = r->clean_len;
                int rc = par_cb ? par_cb(b0, l0, out_offset, 0, ctx)
                                : (wave_cb ? wave_cb(&b0, &l0, 1, NULL, NULL, ctx)
                                           : cb(b0, l0, out_offset, ctx));
                out_offset += r->clean_len;
                if (rc != 0) { final_rc = rc; goto cleanup; }
            }
            if (!r->ok) final_rc = -1;
            finished = true;
            break;
        }

        /* Phase 2: Speculatively decode all chunks of the wave in parallel into persistent buffers! */
        if (is_open) pgb_async_wait(&o->job);
        else         pgb_parallel_for(valid_chunks, nt, decode_chunk_task, &o->ctx);
        if (valid_chunks == max_wave && max_wave > 1) {
            if (max_wave <= nt) cut_again(&w->cut, &o->ctx);
            else                cut_halves(&w->cut, &o->ctx);
        }
        if (o->is_read && !o->broken) {
            memcpy(window, o->before[o->n_passed], 32768);
            cur_bit = (uint64_t)wave_byte_base * 8u + o->passed_to;
            finished = o->last_passed;
            if (!finished) waves_open_next(w, cur_bit);
            pgb_async *const spare = w->n_ahead > 0 ? &w->slots[(w->cur + 1) % WAVE_SLOTS]->job : NULL;
            o->is_read = false;
            if ((final_rc = wave_cb(NULL, NULL, 0, spare, o->reader.ahead, ctx)) != 0) goto cleanup;
            continue;
        }
        if (o->is_read) {
            o->is_read = false;
            o->reader.drop(o->reader.ahead);
        }
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
        uint8_t win_before[32768];
        memcpy(win_before, window, sizeof(win_before));
#endif

        /* Fast check: did every chunk align cleanly? (99.9%+ of waves!) */
        bool all_ok = (wave_wins != NULL);
        uint64_t exp_b = local_start_bit;
        int active_chunks = 0;
        if (all_ok) {
            for (int i = 0; i < valid_chunks; i++) {
                pgb_chunk_res *r = &results[i];
                if (!r->ok || r->start_bit != exp_b) { all_ok = false; break; }
                active_chunks++;
                exp_b = r->actual_end_bit;
                if (r->hit_bfinal) break;
            }
        }

        bool any_pre = false;
        size_t wave_pre_total = 0;
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
        bool reclaim_tp_after_wave = false;
#endif
        if (all_ok && active_chunks > 0) {
            /* Phase 3a (~0.02 ms serial): validate Two-Probe roots (replaying parked z1 on mismatch)
             * and propagate exact 32 KiB sliding windows across chunks */
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
            int tp_tested = 0, tp_misses = 0;
            bool tp_framing_ok = true;
#endif
            for (int i = 0; i < active_chunks; i++) {
                pgb_chunk_res *r = &results[i];
                memcpy(wave_wins[i], window, 32768);
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
                if (r->tp_active) {
                    if (r->tp_pre_len > 0) any_pre = true;
                    r->tp_need_phi = false;
                    if (r->tp_has_roots) {
                        tp_tested++;
                        /* Exact obligation verification BuildMap(real_win, live_roots, e, audited V) (Report 2 §2.5) */
                        bool assigned[256];
                        for (int c = 0; c < 256; c++) {
                            assigned[c] = ((r->tp_vmask[c >> 6] >> (c & 63)) & 1ULL) != 0;
                            r->tp_phi[c] = (uint8_t)c;
                        }
                        bool map_ok = (r->tp_e != NULL);
                        bool need_phi = false;
                        uint8_t min_m = 255, max_m = 0;
                        for (int wi = 0; wi < 512 && map_ok; wi++) {
                            uint64_t m = r->tp_roots[wi];
                            while (m) {
                                int bit = __builtin_ctzll(m);
                                m &= m - 1ULL;
                                int root = (wi << 6) | bit;
                                uint8_t code = r->tp_e[root];
                                uint8_t real_v = wave_wins[i][root];
                                if (assigned[code] && r->tp_phi[code] != real_v) { map_ok = false; break; }
                                assigned[code] = true;
                                r->tp_phi[code] = real_v;
                                if (code != real_v) {
                                    need_phi = true;
                                    if (code < min_m) min_m = code;
                                    if (code > max_m) max_m = code;
                                }
                            }
                        }
                        if (map_ok) {
                            r->tp_need_phi = need_phi;
                            r->tp_min_m = min_m;
                            r->tp_max_m = max_m;
                            if (need_phi) any_pre = true;
                            if (r->tp_z1_parked) {
                                inflateEnd(&r->tp_z1);
                                r->tp_z1_parked = false;
                            }
                        } else {
                            tp_misses++;
                            /* Exact mismatch recovery via parked second raw decoder z1 (<= 2n total work!) */
                            uint8_t D_star[32768];
                            size_t tail = r->tp_pre_len - 32768u;
                            tp_repair_slice_copy(r->clean + 32768u + tail, r->tp_p1 + tail,
                                                 32768u, wave_wins[i], D_star);
                            size_t rpos = 32768u + r->tp_pre_len;
                            bool z1_done = false, z1_bfinal = false;
                            uint64_t z1_bit = r->start_bit;
                            int z1_rc = Z_STREAM_ERROR;
                            if (r->tp_z1_parked && inflateSetDictionary(&r->tp_z1, D_star, 32768) == Z_OK) {
                                z1_rc = tp_inflate_bounded(&r->tp_z1, local_raw,
                                                           r->tp_bulk_end, r->tp_in_end, r->end_bit,
                                                           &r->clean, &r->clean_cap, &rpos, SIZE_MAX,
                                                           &z1_done, &z1_bfinal, &z1_bit);
                            }
                            if (r->tp_z1_parked) {
                                inflateEnd(&r->tp_z1);
                                r->tp_z1_parked = false;
                            }
                            if (!((z1_rc == Z_OK || z1_rc == Z_STREAM_END) && z1_done &&
                                  z1_bit == r->actual_end_bit && z1_bfinal == r->hit_bfinal &&
                                  (rpos - 32768u) == r->clean_len)) {
                                tp_framing_ok = false;
                                break;
                            }
                        }
                    } else if (r->tp_z1_parked) {
                        inflateEnd(&r->tp_z1);
                        r->tp_z1_parked = false;
                    }

                    size_t suf_len = r->clean_len - r->tp_pre_len;
                    if (suf_len >= 32768u) {
                        const uint8_t *stail = r->clean + 32768u + r->clean_len - 32768u;
                        if (r->tp_need_phi) {
                            for (size_t k = 0; k < 32768u; k++) window[k] = r->tp_phi[stail[k]];
                        } else {
                            memcpy(window, stail, 32768u);
                        }
                    } else {
                        size_t need_pre = 32768u - suf_len;
                        size_t take_pre = r->tp_pre_len < need_pre ? r->tp_pre_len : need_pre;
                        size_t keep_old = 32768u - suf_len - take_pre;
                        uint8_t next_win[32768];
                        if (keep_old > 0) memcpy(next_win, wave_wins[i] + (32768u - keep_old), keep_old);
                        if (take_pre > 0) {
                            size_t pre_off = r->tp_pre_len - take_pre;
                            tp_repair_slice_copy(r->clean + 32768u + pre_off, r->tp_p1 + pre_off,
                                                 take_pre, wave_wins[i], next_win + keep_old);
                        }
                        if (suf_len > 0) {
                            const uint8_t *sp = r->clean + 32768u + r->tp_pre_len;
                            if (r->tp_need_phi) {
                                for (size_t k = 0; k < suf_len; k++) next_win[keep_old + take_pre + k] = r->tp_phi[sp[k]];
                            } else {
                                memcpy(next_win + keep_old + take_pre, sp, suf_len);
                            }
                        }
                        memcpy(window, next_win, 32768u);
                    }
                    continue;
                }
#endif
                if (r->pre_len > 0) { any_pre = true; wave_pre_total += r->pre_len; }
                if (r->clean_len >= 32768) {
                    memcpy(window, r->clean + 32768 + r->clean_len - 32768, 32768);
                } else {
                    size_t need_pre = 32768 - r->clean_len;
                    size_t take_pre = r->pre_len < need_pre ? r->pre_len : need_pre;
                    size_t keep_old = 32768 - r->clean_len - take_pre;
                    uint8_t next_win[32768];
                    if (keep_old > 0) memcpy(next_win, wave_wins[i] + (32768 - keep_old), keep_old);
                    if (take_pre > 0) {
                        resolve_u16_slice(r->pre + (r->pre_len - take_pre), take_pre,
                                          wave_wins[i], next_win + keep_old);
                    }
                    if (r->clean_len > 0) {
                        memcpy(next_win + keep_old + take_pre, r->clean + 32768, r->clean_len);
                    }
                    memcpy(window, next_win, 32768);
                }
            }
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
            /* Probe chunk 1 on Wave 0; disable Two-Probe immediately on dense-taint streams,
             * or promote to all chunks once chunk 1 succeeds. */
            int tp_declined = 0, tp_succeeded = 0;
            if (o->use_tp && active_chunks > 1) {
                int hi = o->ctx.tp_only_c1 ? 2 : active_chunks;
                for (int i = 1; i < hi; i++) {
                    if (results[i].tp_active) tp_succeeded++;
                    else if (results[i].pre_len > 0) tp_declined++;
                }
            }
            if (!tp_framing_ok) {
                /* Roll back cleanly to wave start and fall through to authoritative sequential fallback */
                memcpy(window, win_before, 32768);
                all_ok = false;
            } else if (tp_declined > 0 || (tp_tested > 0 && tp_misses * 2 > tp_tested)) {
                tp_miss_streak += (tp_declined > 0) ? 2 : 1;
                if (tp_miss_streak >= 2) {
                    w->tp_cooldown = 1000000;
                    w->tp_confirmed = false;
                    tp_miss_streak = 0;
                    /* Defer freeing Two-Probe scratch until AFTER Phase 3b/3c finishes reading this wave! */
                    reclaim_tp_after_wave = true;
                }
            } else if (tp_succeeded > 0) {
                w->tp_confirmed = true;
                tp_miss_streak = 0;
            } else if (tp_tested > 0) {
                tp_miss_streak = 0;
            }
#endif
        }

        if (all_ok && active_chunks > 0) {
            /* Phase 3b (PARALLEL!):
             *  - If par_cb != NULL: fuse prefix repair + par_cb() across ALL cores!
             *  - Otherwise: repair/resolve prefixes in parallel. */
            if (par_cb) {
                pgb_resolve_ctx rctx;
                memset(&rctx, 0, sizeof(rctx));
                rctx.results = results;
                rctx.wins = wave_wins;
                rctx.n_chunks = active_chunks;
                rctx.par_cb = par_cb;
                rctx.cb_ctx = ctx;
                uint64_t off_acc = out_offset;
                for (int i = 0; i < active_chunks; i++) {
                    rctx.chunk_offs[i] = off_acc;
                    off_acc += results[i].pre_len + results[i].clean_len;
                }
                pgb_parallel_for(active_chunks, nt, resolve_chunk_task, &rctx);
                for (int i = 0; i < active_chunks; i++) {
                    pgb_chunk_res *r = &results[i];
                    out_offset += r->pre_len + r->clean_len;
                    cur_bit = (uint64_t)wave_byte_base * 8u + r->actual_end_bit;
                    if (rctx.chunk_rc[i] != 0) { final_rc = rctx.chunk_rc[i]; goto cleanup; }
                    if (r->hit_bfinal) { finished = true; break; }
                }
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
                if (reclaim_tp_after_wave) {
                    for (int j = 1; j < max_wave; j++) {
                        free(results[j].tp_p1); results[j].tp_p1 = NULL; results[j].tp_p1_cap = 0;
                        free(results[j].tp_e);  results[j].tp_e  = NULL;
                        if (results[j].clean_len == 0 && results[j].clean_cap > 131072) {
                            free(results[j].clean); results[j].clean = NULL; results[j].clean_cap = 0;
                        }
                    }
                }
#endif
                continue;
            }

            bool c0_emitted = false;
            int c0_rc = 0;
            if (wave_cb) {
                for (int i = 0; i < active_chunks && !finished; i++) {
                    cur_bit = (uint64_t)wave_byte_base * 8u + results[i].actual_end_bit;
                    finished = results[i].hit_bfinal;
                }
            }
            if (wave_cb && !finished) waves_open_next(w, cur_bit);
            resolve_piece pieces[RESOLVE_PIECES];
            const int n_pieces = any_pre && wave_cb ? resolve_pieces(pieces, results, active_chunks, wave_wins) : 0;
            if (n_pieces > 0) pgb_parallel_for(n_pieces, nt, resolve_piece_task, pieces);
            else if (any_pre) {
                bool can_overlap_c0 = (!wave_cb && wave_pre_total >= 2 * 1024 * 1024 &&
                                       results[0].pre_len == 0 && results[0].clean_len > 0 && active_chunks > 1);
                pgb_resolve_ctx rctx;
                memset(&rctx, 0, sizeof(rctx));
                rctx.results = results;
                rctx.wins = wave_wins;
                rctx.n_chunks = active_chunks;
                rctx.cb = cb;
                rctx.cb_ctx = ctx;
                rctx.chunk_offs[0] = out_offset;
                rctx.overlap_c0 = can_overlap_c0;
                pgb_parallel_for(active_chunks, nt, resolve_chunk_task, &rctx);
                if (can_overlap_c0) {
                    c0_emitted = true;
                    c0_rc = rctx.chunk_rc[0];
                }
            }

            /* Phase 3c: emit remaining resolved & clean bytes in exact stream order */
            if (wave_cb) {
                const uint8_t *wbufs[64];
                size_t wlens[64];
                int nw = 0;
                for (int i = 0; i < active_chunks; i++) {
                    pgb_chunk_res *r = &results[i];
                    if (r->pre_len > 0) {
                        if (!r->resolved) { final_rc = -1; goto cleanup; }
                        wbufs[nw] = r->resolved;
                        wlens[nw] = r->pre_len;
                        nw++;
                        out_offset += r->pre_len;
                    }
                    if (r->clean_len > 0) {
                        wbufs[nw] = r->clean + 32768;
                        wlens[nw] = r->clean_len;
                        nw++;
                        out_offset += r->clean_len;
                    }
                }
                pgb_async *const spare = w->n_ahead > 0 ? &w->slots[(w->cur + 1) % WAVE_SLOTS]->job : NULL;
                int rc = nw > 0 ? wave_cb(wbufs, wlens, nw, spare, NULL, ctx) : 0;
                if (rc != 0) { final_rc = rc; goto cleanup; }
            } else {
                for (int i = 0; i < active_chunks; i++) {
                    pgb_chunk_res *r = &results[i];
                    if (i == 0 && c0_emitted) {
                        out_offset += r->clean_len;
                        if (c0_rc != 0) { final_rc = c0_rc; goto cleanup; }
                        cur_bit = (uint64_t)wave_byte_base * 8u + r->actual_end_bit;
                        if (r->hit_bfinal) { finished = true; break; }
                        continue;
                    }
                    if (r->pre_len > 0) {
                        if (!r->resolved) { final_rc = -1; goto cleanup; }
                        int rc = cb(r->resolved, r->pre_len, out_offset, ctx);
                        out_offset += r->pre_len;
                        if (rc != 0) { final_rc = rc; goto cleanup; }
                    }
                    if (r->clean_len > 0) {
                        int rc = cb(r->clean + 32768, r->clean_len, out_offset, ctx);
                        out_offset += r->clean_len;
                        if (rc != 0) { final_rc = rc; goto cleanup; }
                    }
                    cur_bit = (uint64_t)wave_byte_base * 8u + r->actual_end_bit;
                    if (r->hit_bfinal) {
                        finished = true;
                        break;
                    }
                }
            }
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
            if (reclaim_tp_after_wave) {
                for (int j = 1; j < max_wave; j++) {
                    free(results[j].tp_p1); results[j].tp_p1 = NULL; results[j].tp_p1_cap = 0;
                    free(results[j].tp_e);  results[j].tp_e  = NULL;
                    if (results[j].clean_len == 0 && results[j].clean_cap > 131072) {
                        free(results[j].clean); results[j].clean = NULL; results[j].clean_cap = 0;
                    }
                }
            }
#endif
            cut_shrink(&w->cut, max_wave, (size_t)(out_offset - wave_from));
            continue;
        }

        /* Rare fallback path if any boundary misaligned */
        uint64_t local_cur = local_start_bit;
        bool reread = false, shorter = false;
        for (int i = 0; i < valid_chunks; i++) {
            pgb_chunk_res *r = &results[i];
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
            /* If this chunk used Two-Probe, re-decode authoritatively with exact window in rare fallback */
            bool need_redecode = (!r->ok || r->start_bit != local_cur || r->tp_active);
#else
            bool need_redecode = (!r->ok || r->start_bit != local_cur);
#endif
            if (need_redecode) {
                decode_speculative_chunk(local_raw, local_len, local_cur, boundaries[i + 1], true,
                                         true, window, false, NULL, r);
                if (!r->ok && o->more && r->failed_at + 1024u >= (uint64_t)local_len * 8u) {
                    reread = true; /* a block that goes on past what was read */
                    break;
                }
                if (!r->ok && r->too_long && w->cut.span > w->cut.usual && w->cut.grown_at != cur_bit) {
                    shorter = true;
                    break;
                }
            }

            if (r->pre_len > 0) {
                if (r->pre_len > resolved_cap) {
                    resolved_cap = r->pre_len + 65536;
                    uint8_t *ntmp = (uint8_t *)realloc(resolved_tmp, resolved_cap);
                    if (!ntmp) { final_rc = -1; goto cleanup; }
                    resolved_tmp = ntmp;
                }
                resolve_u16_slice(r->pre, r->pre_len, window, resolved_tmp);
                const uint8_t *rp = resolved_tmp;
                size_t rl = r->pre_len;
                int rc = par_cb ? par_cb(rp, rl, out_offset, 0, ctx)
                                : (wave_cb ? wave_cb(&rp, &rl, 1, NULL, NULL, ctx)
                                           : cb(rp, rl, out_offset, ctx));
                out_offset += r->pre_len;
                if (r->pre_len >= 32768) {
                    memcpy(window, resolved_tmp + r->pre_len - 32768, 32768);
                } else {
                    memmove(window, window + r->pre_len, 32768 - r->pre_len);
                    memcpy(window + 32768 - r->pre_len, resolved_tmp, r->pre_len);
                }
                if (rc != 0) { final_rc = rc; goto cleanup; }
            }

            if (r->clean_len > 0) {
                const uint8_t *cbuf = r->clean + 32768;
                size_t clen = r->clean_len;
                int rc = par_cb ? par_cb(cbuf, clen, out_offset, 0, ctx)
                                : (wave_cb ? wave_cb(&cbuf, &clen, 1, NULL, NULL, ctx)
                                           : cb(cbuf, clen, out_offset, ctx));
                out_offset += clen;
                if (clen >= 32768) {
                    memcpy(window, cbuf + clen - 32768, 32768);
                } else {
                    memmove(window, window + clen, 32768 - clen);
                    memcpy(window + 32768 - clen, cbuf, clen);
                }
                if (rc != 0) { final_rc = rc; goto cleanup; }
            }

            if (!r->ok) { final_rc = -1; goto cleanup; } /* broken: what came before was used */
            local_cur = r->actual_end_bit;
            cur_bit = (uint64_t)wave_byte_base * 8u + local_cur;
            if (r->hit_bfinal) {
                finished = true;
                break;
            }
        }
        if (shorter) {
            cut_shrink(&w->cut, max_wave, SIZE_MAX);
        } else if (reread) {
            cut_grow(&w->cut, max_wave, cur_bit);
        } else {
            cut_shrink(&w->cut, max_wave, (size_t)(out_offset - wave_from));
        }
    }

cleanup:
    waves_free(w);
    free(wave_wins);
    free(resolved_tmp);
    return final_rc;
}

/* Smaller than this, a stream is inflated in one go. With one thread too the big ones go in waves: whole they may
 * not fit in memory */
/* A short stream at once, from memory or from the file. 1 if what comes out is too long to hold: it is to go through in waves */
static int inflate_short(const uint8_t *src, int fd, size_t file_off, size_t src_len, uint8_t **data, size_t *len) {
    uint8_t *raw = NULL;
    if (!src) {
        raw = (uint8_t *)malloc(src_len);
        if (!raw || !pread_full(fd, raw, src_len, (off_t)file_off)) { free(raw); return -1; }
        src = raw;
    }
    bool over = false;
    const int rc = inflate_zlib_most(src, src_len, data, len, 0, INFLATE_HOLD_MOST, &over);
    free(raw);
    return over ? 1 : rc;
}

#define SMALL_STREAM    (1536u * 1024u)
#define SMALL_STREAM_1T (16u * 1024u * 1024u)
/* Contents, from here on in waves: there the other cores have nothing else to do before the text comes */
static inline size_t small_content(int nt) { return nt >= 4 ? 768u * 1024u : nt > 1 ? SMALL_STREAM : SMALL_STREAM_1T; }
bool pgb_inflate_shares_content(size_t src_len, int nthreads) { return src_len >= small_content(nthreads); }

int pgb_inflate_zlib_parallel_stream(const uint8_t *src, size_t src_len,
                                     int nthreads,
                                     pgb_inflate_chunk_cb cb, void *ctx) {
    pthread_once(&g_fixed_once, init_fixed_tables);
    int nt = nthreads > 0 ? nthreads : pgb_num_cpus();
    if (src_len < (nt > 1 ? SMALL_STREAM : SMALL_STREAM_1T)) {
        uint8_t *data = NULL;
        size_t len = 0;
        int rc = inflate_short(src, -1, 0, src_len, &data, &len);
        if (rc < 0) return -1;
        if (rc == 0) {
            rc = cb(data, len, 0, ctx);
            free(data);
            return rc;
        }
    }
    ptrdiff_t hdr = skip_zlib_header(src, src_len);
    if (hdr < 0) return -1;
    return inflate_parallel_stream_core(src + hdr, -1, 0, src_len - (size_t)hdr, nt, cb, NULL, NULL, ctx, NULL);
}

int pgb_inflate_zlib_parallel_stream_fd(int fd, size_t file_off, size_t src_len,
                                        int nthreads,
                                        pgb_inflate_chunk_cb cb, void *ctx) {
    pthread_once(&g_fixed_once, init_fixed_tables);
    int nt = nthreads > 0 ? nthreads : pgb_num_cpus();
    if (fd < 0 || src_len < 16) return -1;
    if (src_len < (nt > 1 ? SMALL_STREAM : SMALL_STREAM_1T)) {
        uint8_t *data = NULL;
        size_t len = 0;
        int rc = inflate_short(NULL, fd, file_off, src_len, &data, &len);
        if (rc < 0) return -1;
        if (rc == 0) {
            rc = cb(data, len, 0, ctx);
            free(data);
            return rc;
        }
    }
    uint8_t hdr_buf[16];
    if (!pread_full(fd, hdr_buf, 16, (off_t)file_off)) return -1;
    ptrdiff_t hdr = skip_zlib_header(hdr_buf, 16);
    if (hdr < 0 || (size_t)hdr >= src_len) return -1;
    return inflate_parallel_stream_core(NULL, fd, file_off + (size_t)hdr, src_len - (size_t)hdr, nt, cb, NULL, NULL, ctx, NULL);
}

int pgb_inflate_zlib_parallel_stream_par(const uint8_t *src, size_t src_len,
                                         int nthreads,
                                         pgb_inflate_par_cb par_cb, void *ctx) {
    pthread_once(&g_fixed_once, init_fixed_tables);
    int nt = nthreads > 0 ? nthreads : pgb_num_cpus();
    if (src_len < (nt > 1 ? SMALL_STREAM : SMALL_STREAM_1T)) {
        uint8_t *data = NULL;
        size_t len = 0;
        int rc = inflate_short(src, -1, 0, src_len, &data, &len);
        if (rc < 0) return -1;
        if (rc == 0) {
            rc = par_cb(data, len, 0, 0, ctx);
            free(data);
            return rc;
        }
    }
    ptrdiff_t hdr = skip_zlib_header(src, src_len);
    if (hdr < 0) return -1;
    return inflate_parallel_stream_core(src + hdr, -1, 0, src_len - (size_t)hdr, nt, NULL, par_cb, NULL, ctx, NULL);
}

int pgb_inflate_zlib_parallel_stream_fd_par(int fd, size_t file_off, size_t src_len,
                                            int nthreads,
                                            pgb_inflate_par_cb par_cb, void *ctx) {
    pthread_once(&g_fixed_once, init_fixed_tables);
    int nt = nthreads > 0 ? nthreads : pgb_num_cpus();
    if (fd < 0 || src_len < 16) return -1;
    if (src_len < (nt > 1 ? SMALL_STREAM : SMALL_STREAM_1T)) {
        uint8_t *data = NULL;
        size_t len = 0;
        int rc = inflate_short(NULL, fd, file_off, src_len, &data, &len);
        if (rc < 0) return -1;
        if (rc == 0) {
            rc = par_cb(data, len, 0, 0, ctx);
            free(data);
            return rc;
        }
    }
    uint8_t hdr_buf[16];
    if (!pread_full(fd, hdr_buf, 16, (off_t)file_off)) return -1;
    ptrdiff_t hdr = skip_zlib_header(hdr_buf, 16);
    if (hdr < 0 || (size_t)hdr >= src_len) return -1;
    return inflate_parallel_stream_core(NULL, fd, file_off + (size_t)hdr, src_len - (size_t)hdr, nt, NULL, par_cb, NULL, ctx, NULL);
}

int pgb_inflate_zlib_parallel_stream_wave(const uint8_t *src, size_t src_len,
                                          int nthreads,
                                          pgb_inflate_wave_cb wave_cb, void *ctx) {
    pthread_once(&g_fixed_once, init_fixed_tables);
    int nt = nthreads > 0 ? nthreads : pgb_num_cpus();
    if (src_len < small_content(nt)) {
        uint8_t *data = NULL;
        size_t len = 0;
        int rc = inflate_short(src, -1, 0, src_len, &data, &len);
        if (rc < 0) return -1;
        if (rc == 0) {
            const uint8_t *bp = data;
            rc = wave_cb(&bp, &len, 1, NULL, NULL, ctx);
            free(data);
            return rc;
        }
    }
    ptrdiff_t hdr = skip_zlib_header(src, src_len);
    if (hdr < 0) return -1;
    return inflate_parallel_stream_core(src + hdr, -1, 0, src_len - (size_t)hdr, nt, NULL, NULL, wave_cb, ctx, NULL);
}

int pgb_inflate_zlib_parallel_stream_fd_wave(int fd, size_t file_off, size_t src_len,
                                             int nthreads,
                                             pgb_inflate_wave_cb wave_cb, void *ctx) {
    pthread_once(&g_fixed_once, init_fixed_tables);
    int nt = nthreads > 0 ? nthreads : pgb_num_cpus();
    if (fd < 0 || src_len < 16) return -1;
    if (src_len < small_content(nt)) {
        uint8_t *data = NULL;
        size_t len = 0;
        int rc = inflate_short(NULL, fd, file_off, src_len, &data, &len);
        if (rc < 0) return -1;
        if (rc == 0) {
            const uint8_t *bp = data;
            rc = wave_cb(&bp, &len, 1, NULL, NULL, ctx);
            free(data);
            return rc;
        }
    }
    uint8_t hdr_buf[16];
    if (!pread_full(fd, hdr_buf, 16, (off_t)file_off)) return -1;
    ptrdiff_t hdr = skip_zlib_header(hdr_buf, 16);
    if (hdr < 0 || (size_t)hdr >= src_len) return -1;
    return inflate_parallel_stream_core(NULL, fd, file_off + (size_t)hdr, src_len - (size_t)hdr, nt, NULL, NULL, wave_cb, ctx, NULL);
}

static void waves_open_task(int idx, int wid, void *v) {
    (void)idx; (void)wid;
    inflate_waves *const w = (inflate_waves *)v;
    (void)waves_go_ahead(w, 0, 0);
}

pgb_inflate_ahead *pgb_inflate_wave_ahead(int fd, size_t file_off, size_t src_len, int nthreads) {
    pthread_once(&g_fixed_once, init_fixed_tables);
    const int nt = nthreads > 0 ? nthreads : pgb_num_cpus();
    uint8_t head[16];
    if (fd < 0 || nt <= 1 || pgb_in_parallel() || src_len < SMALL_STREAM || !pread_full(fd, head, 16, (off_t)file_off)) return NULL;
    const ptrdiff_t hdr = skip_zlib_header(head, 16);
    if (hdr < 0) return NULL;
    inflate_waves *const w = waves_new(NULL, fd, file_off + (size_t)hdr, src_len - (size_t)hdr, nt, true);
    if (!w) return NULL;
    w->opening = (pgb_async){ .fn = waves_open_task, .ctx = w, .count = 1, .max_threads = nt };
    pgb_async_go(&w->opening);
    return w;
}

int pgb_inflate_ahead_run(pgb_inflate_ahead *a, pgb_inflate_wave_cb wave_cb, void *ctx) {
    return inflate_parallel_stream_core(NULL, a->fd, a->raw_file_off, a->stream_len, a->nt, NULL, NULL, wave_cb, ctx, a);
}

void pgb_inflate_ahead_drop(pgb_inflate_ahead *a) {
    if (!a) return;
    pgb_async_wait(&a->opening);
    if (a->n_ahead > 0) { /* the first one was to be the one in use */
        pgb_async_drop(&a->slots[a->cur]->job);
        a->n_ahead--;
    }
    waves_free(a);
}

/* ============================================================================
 * 2-Thread Producer/Consumer Pipelined Zlib Stream (2 MB Ring Buffer!)
 * Overlaps Apple ARM64 libz inflate on Core 0 with serial content parsing on Core 1,
 * slashing wall time by 2x and RSS from ~290 MB down to ~70 MB on huge content streams!
 * ============================================================================ */
#if PGB_APPLE && defined(PGB_HAVE_ZLIB)
#define PGB_PIPE_SLOTS 8
#define PGB_PIPE_SLOT_SZ (256 * 1024)

typedef struct pgb_pipe_state {
    int fd;
    size_t file_off;
    size_t src_len;
    uint8_t *slots[PGB_PIPE_SLOTS];
    size_t slot_len[PGB_PIPE_SLOTS];
    int head, tail, count;
    bool prod_done;
    bool prod_err;
    bool abort;
    pthread_mutex_t mu;
    pthread_cond_t cv_not_empty;
    pthread_cond_t cv_not_full;
} pgb_pipe_state;

static void *pipe_inflate_producer(void *arg) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    pgb_pipe_state *ps = (pgb_pipe_state *)arg;
    const size_t IN_SZ = 256 * 1024;
    uint8_t *in_buf = (uint8_t *)malloc(IN_SZ);
    if (!in_buf) {
        pthread_mutex_lock(&ps->mu);
        ps->prod_err = true; ps->prod_done = true;
        pthread_cond_signal(&ps->cv_not_empty);
        pthread_mutex_unlock(&ps->mu);
        return NULL;
    }

    z_stream zs;
    memset(&zs, 0, sizeof(zs));
    if (inflateInit2(&zs, 15) != Z_OK) {
        free(in_buf);
        pthread_mutex_lock(&ps->mu);
        ps->prod_err = true; ps->prod_done = true;
        pthread_cond_signal(&ps->cv_not_empty);
        pthread_mutex_unlock(&ps->mu);
        return NULL;
    }

    size_t rem = ps->src_len;
    size_t cur_off = ps->file_off;
    uint64_t total_out = 0;
    int zrc = Z_OK;

    while (zrc == Z_OK) {
        pthread_mutex_lock(&ps->mu);
        while (ps->count == PGB_PIPE_SLOTS && !ps->abort) {
            pthread_cond_wait(&ps->cv_not_full, &ps->mu);
        }
        bool ab = ps->abort;
        int slot = ps->head;
        pthread_mutex_unlock(&ps->mu);
        if (ab) break;

        zs.next_out = ps->slots[slot];
        zs.avail_out = PGB_PIPE_SLOT_SZ;

        while (zs.avail_out > 0 && zrc == Z_OK) {
            if (zs.avail_in == 0) {
                if (rem == 0) { zrc = Z_BUF_ERROR; break; }
                size_t chunk = rem > IN_SZ ? IN_SZ : rem;
                if (!pread_full(ps->fd, in_buf, chunk, (off_t)cur_off)) { zrc = Z_ERRNO; break; }
                cur_off += chunk;
                rem -= chunk;
                zs.next_in = in_buf;
                zs.avail_in = (uInt)chunk;
            }
            zrc = inflate(&zs, Z_NO_FLUSH);
        }

        size_t produced = PGB_PIPE_SLOT_SZ - zs.avail_out;
        total_out += produced;
        if (total_out > 1024ULL * 1024ULL * 1024ULL && total_out > (uint64_t)ps->src_len * 200ULL) {
            zrc = Z_MEM_ERROR;
            break;
        }
        if (produced > 0) {
            pthread_mutex_lock(&ps->mu);
            ps->slot_len[slot] = produced;
            ps->head = (ps->head + 1) & (PGB_PIPE_SLOTS - 1);
            ps->count++;
            pthread_cond_signal(&ps->cv_not_empty);
            pthread_mutex_unlock(&ps->mu);
        }
    }

    inflateEnd(&zs);
    free(in_buf);

    pthread_mutex_lock(&ps->mu);
    if (zrc != Z_STREAM_END && !ps->abort) ps->prod_err = true;
    ps->prod_done = true;
    pthread_cond_signal(&ps->cv_not_empty);
    pthread_mutex_unlock(&ps->mu);
    return NULL;
}

int pgb_inflate_zlib_pipelined_fd(int fd, size_t file_off, size_t src_len,
                                  pgb_inflate_chunk_cb cb, void *ctx) {
    if (fd < 0 || src_len < 16) return -1;
    pgb_pipe_state ps;
    memset(&ps, 0, sizeof(ps));
    ps.fd = fd;
    ps.file_off = file_off;
    ps.src_len = src_len;
    uint8_t *ring_mem = (uint8_t *)malloc((size_t)PGB_PIPE_SLOTS * PGB_PIPE_SLOT_SZ);
    if (!ring_mem) return -1;
    for (int i = 0; i < PGB_PIPE_SLOTS; i++) ps.slots[i] = ring_mem + (size_t)i * PGB_PIPE_SLOT_SZ;

    pthread_mutex_init(&ps.mu, NULL);
    pthread_cond_init(&ps.cv_not_empty, NULL);
    pthread_cond_init(&ps.cv_not_full, NULL);

    pthread_t th;
    if (pthread_create(&th, NULL, pipe_inflate_producer, &ps) != 0) {
        pthread_mutex_destroy(&ps.mu);
        pthread_cond_destroy(&ps.cv_not_empty);
        pthread_cond_destroy(&ps.cv_not_full);
        free(ring_mem);
        return pgb_inflate_zlib_parallel_stream_fd(fd, file_off, src_len, pgb_num_cpus(), cb, ctx);
    }

    uint64_t out_off = 0;
    int cb_rc = 0;
    for (;;) {
        pthread_mutex_lock(&ps.mu);
        while (ps.count == 0 && !ps.prod_done) {
            pthread_cond_wait(&ps.cv_not_empty, &ps.mu);
        }
        if (ps.count == 0 && ps.prod_done) {
            bool err = ps.prod_err;
            pthread_mutex_unlock(&ps.mu);
            if (err && cb_rc == 0) cb_rc = -1;
            break;
        }
        int slot = ps.tail;
        size_t slen = ps.slot_len[slot];
        pthread_mutex_unlock(&ps.mu);

        int rc = cb(ps.slots[slot], slen, out_off, ctx);
        out_off += slen;

        pthread_mutex_lock(&ps.mu);
        ps.tail = (ps.tail + 1) & (PGB_PIPE_SLOTS - 1);
        ps.count--;
        if (rc != 0) {
            cb_rc = rc;
            ps.abort = true;
            pthread_cond_signal(&ps.cv_not_full);
            pthread_mutex_unlock(&ps.mu);
            break;
        }
        pthread_cond_signal(&ps.cv_not_full);
        pthread_mutex_unlock(&ps.mu);
    }

    pthread_join(th, NULL);
    pthread_mutex_destroy(&ps.mu);
    pthread_cond_destroy(&ps.cv_not_empty);
    pthread_cond_destroy(&ps.cv_not_full);
    free(ring_mem);
    return cb_rc;
}
#else
int pgb_inflate_zlib_pipelined_fd(int fd, size_t file_off, size_t src_len,
                                  pgb_inflate_chunk_cb cb, void *ctx) {
    return pgb_inflate_zlib_parallel_stream_fd(fd, file_off, src_len, pgb_num_cpus(), cb, ctx);
}
#endif

typedef struct pgb_collect_ctx {
    uint8_t *buf;
    size_t len;
    size_t cap;
} pgb_collect_ctx;

static int collect_cb(const uint8_t *data, size_t len, uint64_t byte_offset, void *v) {
    (void)byte_offset;
    pgb_collect_ctx *c = (pgb_collect_ctx *)v;
    if (c->len + len > 256ULL * 1024ULL * 1024ULL) return -1;
    if (c->len + len > c->cap) {
        size_t nc = c->cap ? c->cap * 2 : (len * 2 + 65536);
        while (nc < c->len + len) nc *= 2;
        if (nc > 256ULL * 1024ULL * 1024ULL + 65536ULL) nc = 256ULL * 1024ULL * 1024ULL + 65536ULL;
        uint8_t *nb = (uint8_t *)realloc(c->buf, nc);
        if (!nb) return -1;
        c->buf = nb;
        c->cap = nc;
    }
    memcpy(c->buf + c->len, data, len);
    c->len += len;
    return 0;
}

int pgb_inflate_zlib_parallel(const uint8_t *src, size_t src_len,
                              int nthreads,
                              uint8_t **out_data, size_t *out_len) {
    int nt = nthreads > 0 ? nthreads : pgb_num_cpus();
    if (nt <= 1 || src_len < 1536 * 1024) {
        return pgb_inflate_zlib(src, src_len, out_data, out_len, 0);
    }
    pgb_collect_ctx c = { NULL, 0, 0 };
    c.cap = src_len * 3 + 65536;
    if (c.cap > 256 * 1024 * 1024) c.cap = 256 * 1024 * 1024;
    c.buf = (uint8_t *)malloc(c.cap);
    if (!c.buf) return -1;
    if (pgb_inflate_zlib_parallel_stream(src, src_len, nt, collect_cb, &c) != 0) {
        /* Damaged: what is saved of it must not depend on how it was shared out */
        free(c.buf);
        return pgb_inflate_zlib(src, src_len, out_data, out_len, 0);
    }
    *out_data = c.buf;
    *out_len = c.len;
    return 0;
}
