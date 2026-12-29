#ifndef PGB_RANK_H
#define PGB_RANK_H
#include <stdint.h>
#include <string.h>
#if defined(__BMI2__) && defined(__x86_64__)
#include <immintrin.h>
#endif

/* F is a map of one byte into one byte, monotone with steps 0 and 1.
 * Bit i of step says that F(i+1) differs from F(i). hi is redundant,
 * used to update the range in constant time. These are four independent
 * channels, *not* a single premultiplied colour. */
typedef struct pgb_rank_map {
    uint64_t step[4][4];
    uint8_t lo[4], hi[4];
} pgb_rank_map;

static inline void pgb_rank_init(pgb_rank_map *t) {
    memset(t->lo, 0, 4);
    memset(t->hi, 255, 4);
    for (int c = 0; c < 4; ++c) {
        t->step[c][0] = t->step[c][1] = t->step[c][2] = UINT64_MAX;
        t->step[c][3] = UINT64_MAX >> 1;
    }
}

/* Remove live step k (zero based). The integer range proof in
 * pgb_rank_append guarantees k < popcount(bits). */
static inline void pgb_rank_erase(uint64_t bits[4], unsigned k) {
    for (int w = 0; w < 4; ++w) {
        uint64_t m = bits[w];
        unsigned n = (unsigned)__builtin_popcountll(m);
        if (k >= n) { k -= n; continue; }
#if defined(__BMI2__) && defined(__x86_64__)
        uint64_t bit = _pdep_u64(UINT64_C(1) << k, m);
#else
        /* No BMI2 required. At most 63 low-bit clears. */
        while (k) { m &= m - 1u; --k; }
        uint64_t bit = m & (UINT64_C(0) - m);
#endif
        bits[w] ^= bit;
        return;
    }
}

/* T(x) = s + x - floor((a*x+127)/255). At x=floor((255*j+127)/a)
 * a step vanishes. In [lo,hi) the j's are exactly [d0,d1).
 * F takes each step between lo and hi ONCE. Delete by descending rank
 * so the lower ranks do not move. No original step can be erased twice:
 * there are at most 1020 deletions over an arbitrarily long RGBA run. */
static inline void pgb_rank_append(pgb_rank_map *t, const uint8_t src[4]) {
    const unsigned a = src[3];
    if (!a) return;
    if (a == 255) {
        memset(t->step, 0, sizeof(t->step));
        memcpy(t->hi, src, 4); memcpy(t->lo, src, 4);
        return;
    }
    for (int c = 0; c < 4; ++c) {
        unsigned lo = t->lo[c], hi = t->hi[c];
        unsigned d0 = (a * lo + 127u) / 255u, d1 = (a * hi + 127u) / 255u;
        for (unsigned j = d1; j > d0; ) {
            --j;
            pgb_rank_erase(t->step[c], (255u * j + 127u) / a - lo);
        }
        t->lo[c] = (uint8_t)(src[c] + lo - d0);
        t->hi[c] = (uint8_t)(src[c] + hi - d1);
    }
}

static inline void pgb_rank_expand(const pgb_rank_map *t, uint8_t ramp[256][4]) {
    memcpy(ramp[0], t->lo, 4);
    for (int x = 0; x < 255; ++x)
        for (int c = 0; c < 4; ++c)
            ramp[x+1][c] = (uint8_t)(ramp[x][c] + ((t->step[c][x >> 6] >> (x & 63)) & 1u));
}
#endif
