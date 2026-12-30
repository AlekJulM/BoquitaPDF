#ifndef PGB_V4_H
#define PGB_V4_H

#include "pgb_internal.h"

/* Four lanes of floats or integers: SSE2, NEON, or plain C. Masks are lanes all ones or all zeros */
#if defined(__SSE2__)
typedef __m128 pgb_f4;
typedef __m128i pgb_i4;
static PGB_ALWAYS_INLINE pgb_f4 f4_load(const float *p) { return _mm_loadu_ps(p); }
static PGB_ALWAYS_INLINE void f4_store(float *p, pgb_f4 a) { _mm_storeu_ps(p, a); }
static PGB_ALWAYS_INLINE pgb_f4 f4_all(float v) { return _mm_set1_ps(v); }
static PGB_ALWAYS_INLINE pgb_f4 f4_add(pgb_f4 a, pgb_f4 b) { return _mm_add_ps(a, b); }
static PGB_ALWAYS_INLINE pgb_f4 f4_sub(pgb_f4 a, pgb_f4 b) { return _mm_sub_ps(a, b); }
static PGB_ALWAYS_INLINE pgb_f4 f4_mul(pgb_f4 a, pgb_f4 b) { return _mm_mul_ps(a, b); }
static PGB_ALWAYS_INLINE pgb_f4 f4_div(pgb_f4 a, pgb_f4 b) { return _mm_div_ps(a, b); }
static PGB_ALWAYS_INLINE pgb_f4 f4_min(pgb_f4 a, pgb_f4 b) { return _mm_min_ps(a, b); }
static PGB_ALWAYS_INLINE pgb_f4 f4_max(pgb_f4 a, pgb_f4 b) { return _mm_max_ps(a, b); }
static PGB_ALWAYS_INLINE pgb_i4 f4_le(pgb_f4 a, pgb_f4 b) { return _mm_castps_si128(_mm_cmple_ps(a, b)); }
static PGB_ALWAYS_INLINE pgb_i4 f4_lt(pgb_f4 a, pgb_f4 b) { return _mm_castps_si128(_mm_cmplt_ps(a, b)); }
static PGB_ALWAYS_INLINE pgb_f4 f4_pick(pgb_i4 m, pgb_f4 a, pgb_f4 b) { /* m ? a : b */
    return _mm_or_ps(_mm_and_ps(_mm_castsi128_ps(m), a), _mm_andnot_ps(_mm_castsi128_ps(m), b));
}
static PGB_ALWAYS_INLINE pgb_i4 f4_trunc(pgb_f4 a) { return _mm_cvttps_epi32(a); }
static PGB_ALWAYS_INLINE pgb_i4 f4_round(pgb_f4 a) { return _mm_cvtps_epi32(a); }
static PGB_ALWAYS_INLINE void f4_turn(pgb_f4 *a, pgb_f4 *b, pgb_f4 *c, pgb_f4 *d) { _MM_TRANSPOSE4_PS(*a, *b, *c, *d); }
/* Pairs a0 b0 a1 b1, a2 b2 a3 b3 to all the first ones and all the second ones */
static PGB_ALWAYS_INLINE void f4_part(pgb_f4 *a, pgb_f4 *b) {
    const __m128 t = _mm_shuffle_ps(*a, *b, 0x88);
    *b = _mm_shuffle_ps(*a, *b, 0xdd);
    *a = t;
}
static PGB_ALWAYS_INLINE pgb_f4 i4_float(pgb_i4 a) { return _mm_cvtepi32_ps(a); }
static PGB_ALWAYS_INLINE pgb_f4 f4_bytes(const uint8_t *p) {
    int32_t v;
    memcpy(&v, p, 4);
    const __m128i zero = _mm_setzero_si128();
    return _mm_cvtepi32_ps(_mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128(v), zero), zero));
}
static PGB_ALWAYS_INLINE pgb_f4 f4_words(const uint16_t *p) {
    return _mm_cvtepi32_ps(_mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i *)p), _mm_setzero_si128()));
}
static PGB_ALWAYS_INLINE pgb_f4 f4_last(pgb_f4 a) { return _mm_shuffle_ps(a, a, 0xff); }
static PGB_ALWAYS_INLINE pgb_f4 f4_sqrt(pgb_f4 a) { return _mm_sqrt_ps(a); }
static PGB_ALWAYS_INLINE pgb_f4 f4_of(float a, float b, float c, float d) { return _mm_setr_ps(a, b, c, d); }
/* Of the first three lanes, in all */
static PGB_ALWAYS_INLINE pgb_f4 f4_sum3(pgb_f4 a) {
    const __m128 t = _mm_add_ss(_mm_add_ss(a, _mm_shuffle_ps(a, a, 0x55)), _mm_shuffle_ps(a, a, 0xaa));
    return _mm_shuffle_ps(t, t, 0);
}
static PGB_ALWAYS_INLINE pgb_f4 f4_min3(pgb_f4 a) {
    const __m128 t = _mm_min_ss(_mm_min_ss(a, _mm_shuffle_ps(a, a, 0x55)), _mm_shuffle_ps(a, a, 0xaa));
    return _mm_shuffle_ps(t, t, 0);
}
static PGB_ALWAYS_INLINE pgb_f4 f4_max3(pgb_f4 a) {
    const __m128 t = _mm_max_ss(_mm_max_ss(a, _mm_shuffle_ps(a, a, 0x55)), _mm_shuffle_ps(a, a, 0xaa));
    return _mm_shuffle_ps(t, t, 0);
}
/* Of lanes that fit */
static PGB_ALWAYS_INLINE void i4_to_bytes(uint8_t *p, pgb_i4 a) {
    a = _mm_packs_epi32(a, a);
    const int32_t v = _mm_cvtsi128_si32(_mm_packus_epi16(a, a));
    memcpy(p, &v, 4);
}
static PGB_ALWAYS_INLINE void i4_to_words(uint16_t *p, pgb_i4 a) {
    a = _mm_srai_epi32(_mm_slli_epi32(a, 16), 16);
    _mm_storel_epi64((__m128i *)p, _mm_packs_epi32(a, a));
}
static PGB_ALWAYS_INLINE pgb_i4 i4_load(const int32_t *p) { return _mm_loadu_si128((const __m128i *)p); }
static PGB_ALWAYS_INLINE void i4_store(int32_t *p, pgb_i4 a) { _mm_storeu_si128((__m128i *)p, a); }
static PGB_ALWAYS_INLINE pgb_i4 i4_all(int32_t v) { return _mm_set1_epi32(v); }
static PGB_ALWAYS_INLINE pgb_i4 i4_of(int32_t a, int32_t b, int32_t c, int32_t d) { return _mm_setr_epi32(a, b, c, d); }
static PGB_ALWAYS_INLINE pgb_i4 i4_add(pgb_i4 a, pgb_i4 b) { return _mm_add_epi32(a, b); }
static PGB_ALWAYS_INLINE pgb_i4 i4_sub(pgb_i4 a, pgb_i4 b) { return _mm_sub_epi32(a, b); }
static PGB_ALWAYS_INLINE pgb_i4 i4_and(pgb_i4 a, pgb_i4 b) { return _mm_and_si128(a, b); }
static PGB_ALWAYS_INLINE pgb_i4 i4_or(pgb_i4 a, pgb_i4 b) { return _mm_or_si128(a, b); }
static PGB_ALWAYS_INLINE pgb_i4 i4_xor(pgb_i4 a, pgb_i4 b) { return _mm_xor_si128(a, b); }
static PGB_ALWAYS_INLINE pgb_i4 i4_gt(pgb_i4 a, pgb_i4 b) { return _mm_cmpgt_epi32(a, b); }
static PGB_ALWAYS_INLINE pgb_i4 i4_pick(pgb_i4 m, pgb_i4 a, pgb_i4 b) { return _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b)); }
#define i4_shl(a, n) _mm_slli_epi32(a, n)
#define i4_shr(a, n) _mm_srli_epi32(a, n)
static PGB_ALWAYS_INLINE pgb_i4 i4_sign(pgb_i4 a) { return _mm_srai_epi32(a, 31); }
static PGB_ALWAYS_INLINE unsigned i4_bits(pgb_i4 m) { return (unsigned)_mm_movemask_ps(_mm_castsi128_ps(m)); }
static PGB_ALWAYS_INLINE int32_t i4_last(pgb_i4 a) { return _mm_cvtsi128_si32(_mm_shuffle_epi32(a, 0xff)); }
static PGB_ALWAYS_INLINE pgb_i4 i4_sums(pgb_i4 a) { /* each lane, all up to it */
    a = _mm_add_epi32(a, _mm_slli_si128(a, 4));
    return _mm_add_epi32(a, _mm_slli_si128(a, 8));
}
static PGB_ALWAYS_INLINE void i4_turn(pgb_i4 *a, pgb_i4 *b, pgb_i4 *c, pgb_i4 *d) {
    const __m128i p = _mm_unpacklo_epi32(*a, *b), q = _mm_unpacklo_epi32(*c, *d);
    const __m128i r = _mm_unpackhi_epi32(*a, *b), s = _mm_unpackhi_epi32(*c, *d);
    *a = _mm_unpacklo_epi64(p, q); *b = _mm_unpackhi_epi64(p, q);
    *c = _mm_unpacklo_epi64(r, s); *d = _mm_unpackhi_epi64(r, s);
}
/* Four pixels: src + dst * (255 - a) / 255, rounded; a: one for each */
static PGB_ALWAYS_INLINE void i4_over(uint8_t *dst, pgb_i4 src, pgb_i4 a) {
    const __m128i zero = _mm_setzero_si128(), half = _mm_set1_epi16(128), d = _mm_loadu_si128((const __m128i *)dst);
    __m128i k = _mm_sub_epi32(_mm_set1_epi32(255), a);
    k = _mm_or_si128(k, _mm_slli_epi32(k, 16));
    __m128i lo = _mm_add_epi16(_mm_mullo_epi16(_mm_unpacklo_epi8(d, zero), _mm_unpacklo_epi32(k, k)), half);
    __m128i hi = _mm_add_epi16(_mm_mullo_epi16(_mm_unpackhi_epi8(d, zero), _mm_unpackhi_epi32(k, k)), half);
    lo = _mm_srli_epi16(_mm_add_epi16(lo, _mm_srli_epi16(lo, 8)), 8);
    hi = _mm_srli_epi16(_mm_add_epi16(hi, _mm_srli_epi16(hi, 8)), 8);
    _mm_storeu_si128((__m128i *)dst, _mm_add_epi8(_mm_packus_epi16(lo, hi), src));
}
#elif PGB_ARM64
typedef float32x4_t pgb_f4;
typedef int32x4_t pgb_i4;
static PGB_ALWAYS_INLINE pgb_f4 f4_load(const float *p) { return vld1q_f32(p); }
static PGB_ALWAYS_INLINE void f4_store(float *p, pgb_f4 a) { vst1q_f32(p, a); }
static PGB_ALWAYS_INLINE pgb_f4 f4_all(float v) { return vdupq_n_f32(v); }
static PGB_ALWAYS_INLINE pgb_f4 f4_add(pgb_f4 a, pgb_f4 b) { return vaddq_f32(a, b); }
static PGB_ALWAYS_INLINE pgb_f4 f4_sub(pgb_f4 a, pgb_f4 b) { return vsubq_f32(a, b); }
static PGB_ALWAYS_INLINE pgb_f4 f4_mul(pgb_f4 a, pgb_f4 b) { return vmulq_f32(a, b); }
static PGB_ALWAYS_INLINE pgb_f4 f4_div(pgb_f4 a, pgb_f4 b) { return vdivq_f32(a, b); }
static PGB_ALWAYS_INLINE pgb_f4 f4_min(pgb_f4 a, pgb_f4 b) { return vminq_f32(a, b); }
static PGB_ALWAYS_INLINE pgb_f4 f4_max(pgb_f4 a, pgb_f4 b) { return vmaxq_f32(a, b); }
static PGB_ALWAYS_INLINE pgb_i4 f4_le(pgb_f4 a, pgb_f4 b) { return vreinterpretq_s32_u32(vcleq_f32(a, b)); }
static PGB_ALWAYS_INLINE pgb_i4 f4_lt(pgb_f4 a, pgb_f4 b) { return vreinterpretq_s32_u32(vcltq_f32(a, b)); }
static PGB_ALWAYS_INLINE pgb_f4 f4_pick(pgb_i4 m, pgb_f4 a, pgb_f4 b) { return vbslq_f32(vreinterpretq_u32_s32(m), a, b); }
static PGB_ALWAYS_INLINE pgb_i4 f4_trunc(pgb_f4 a) { return vcvtq_s32_f32(a); }
static PGB_ALWAYS_INLINE pgb_i4 f4_round(pgb_f4 a) { return vcvtnq_s32_f32(a); }
static PGB_ALWAYS_INLINE void f4_turn(pgb_f4 *a, pgb_f4 *b, pgb_f4 *c, pgb_f4 *d) {
    const float32x4_t p = vzip1q_f32(*a, *c), q = vzip2q_f32(*a, *c), r = vzip1q_f32(*b, *d), s = vzip2q_f32(*b, *d);
    *a = vzip1q_f32(p, r); *b = vzip2q_f32(p, r); *c = vzip1q_f32(q, s); *d = vzip2q_f32(q, s);
}
static PGB_ALWAYS_INLINE void f4_part(pgb_f4 *a, pgb_f4 *b) {
    const float32x4_t t = vuzp1q_f32(*a, *b);
    *b = vuzp2q_f32(*a, *b);
    *a = t;
}
static PGB_ALWAYS_INLINE pgb_f4 i4_float(pgb_i4 a) { return vcvtq_f32_s32(a); }
static PGB_ALWAYS_INLINE pgb_f4 f4_bytes(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8(v)))));
}
static PGB_ALWAYS_INLINE pgb_f4 f4_words(const uint16_t *p) { return vcvtq_f32_u32(vmovl_u16(vld1_u16(p))); }
static PGB_ALWAYS_INLINE pgb_f4 f4_last(pgb_f4 a) { return vdupq_laneq_f32(a, 3); }
static PGB_ALWAYS_INLINE pgb_f4 f4_sqrt(pgb_f4 a) { return vsqrtq_f32(a); }
static PGB_ALWAYS_INLINE pgb_f4 f4_of(float a, float b, float c, float d) {
    return vsetq_lane_f32(d, vsetq_lane_f32(c, vsetq_lane_f32(b, vdupq_n_f32(a), 1), 2), 3);
}
static PGB_ALWAYS_INLINE pgb_f4 f4_sum3(pgb_f4 a) { return vdupq_n_f32(vgetq_lane_f32(a, 0) + vgetq_lane_f32(a, 1) + vgetq_lane_f32(a, 2)); }
static PGB_ALWAYS_INLINE pgb_f4 f4_min3(pgb_f4 a) { return vdupq_n_f32(vminvq_f32(vcopyq_laneq_f32(a, 3, a, 0))); }
static PGB_ALWAYS_INLINE pgb_f4 f4_max3(pgb_f4 a) { return vdupq_n_f32(vmaxvq_f32(vcopyq_laneq_f32(a, 3, a, 0))); }
static PGB_ALWAYS_INLINE void i4_to_bytes(uint8_t *p, pgb_i4 a) {
    const uint16x4_t w = vmovn_u32(vreinterpretq_u32_s32(a));
    const uint32_t v = vget_lane_u32(vreinterpret_u32_u8(vmovn_u16(vcombine_u16(w, w))), 0);
    memcpy(p, &v, 4);
}
static PGB_ALWAYS_INLINE void i4_to_words(uint16_t *p, pgb_i4 a) { vst1_u16(p, vmovn_u32(vreinterpretq_u32_s32(a))); }
static PGB_ALWAYS_INLINE pgb_i4 i4_load(const int32_t *p) { return vld1q_s32(p); }
static PGB_ALWAYS_INLINE void i4_store(int32_t *p, pgb_i4 a) { vst1q_s32(p, a); }
static PGB_ALWAYS_INLINE pgb_i4 i4_all(int32_t v) { return vdupq_n_s32(v); }
static PGB_ALWAYS_INLINE pgb_i4 i4_of(int32_t a, int32_t b, int32_t c, int32_t d) { const int32_t v[4] = { a, b, c, d }; return vld1q_s32(v); }
/* They wrap around, as in SSE: vaddq_s32 may not */
static PGB_ALWAYS_INLINE pgb_i4 i4_add(pgb_i4 a, pgb_i4 b) { return vreinterpretq_s32_u32(vaddq_u32(vreinterpretq_u32_s32(a), vreinterpretq_u32_s32(b))); }
static PGB_ALWAYS_INLINE pgb_i4 i4_sub(pgb_i4 a, pgb_i4 b) { return vreinterpretq_s32_u32(vsubq_u32(vreinterpretq_u32_s32(a), vreinterpretq_u32_s32(b))); }
static PGB_ALWAYS_INLINE pgb_i4 i4_and(pgb_i4 a, pgb_i4 b) { return vandq_s32(a, b); }
static PGB_ALWAYS_INLINE pgb_i4 i4_or(pgb_i4 a, pgb_i4 b) { return vorrq_s32(a, b); }
static PGB_ALWAYS_INLINE pgb_i4 i4_xor(pgb_i4 a, pgb_i4 b) { return veorq_s32(a, b); }
static PGB_ALWAYS_INLINE pgb_i4 i4_gt(pgb_i4 a, pgb_i4 b) { return vreinterpretq_s32_u32(vcgtq_s32(a, b)); }
static PGB_ALWAYS_INLINE pgb_i4 i4_pick(pgb_i4 m, pgb_i4 a, pgb_i4 b) { return vbslq_s32(vreinterpretq_u32_s32(m), a, b); }
#define i4_shl(a, n) vshlq_n_s32(a, n)
#define i4_shr(a, n) vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(a), n))
static PGB_ALWAYS_INLINE pgb_i4 i4_sign(pgb_i4 a) { return vshrq_n_s32(a, 31); }
static PGB_ALWAYS_INLINE unsigned i4_bits(pgb_i4 m) {
    static const uint32_t bit[4] = { 1, 2, 4, 8 };
    return vaddvq_u32(vandq_u32(vreinterpretq_u32_s32(m), vld1q_u32(bit)));
}
static PGB_ALWAYS_INLINE int32_t i4_last(pgb_i4 a) { return vgetq_lane_s32(a, 3); }
static PGB_ALWAYS_INLINE pgb_i4 i4_sums(pgb_i4 a) {
    const int32x4_t zero = vdupq_n_s32(0);
    a = i4_add(a, vextq_s32(zero, a, 3));
    return i4_add(a, vextq_s32(zero, a, 2));
}
static PGB_ALWAYS_INLINE void i4_turn(pgb_i4 *a, pgb_i4 *b, pgb_i4 *c, pgb_i4 *d) {
    const int32x4_t p = vzip1q_s32(*a, *c), q = vzip2q_s32(*a, *c), r = vzip1q_s32(*b, *d), s = vzip2q_s32(*b, *d);
    *a = vzip1q_s32(p, r); *b = vzip2q_s32(p, r); *c = vzip1q_s32(q, s); *d = vzip2q_s32(q, s);
}
static PGB_ALWAYS_INLINE void i4_over(uint8_t *dst, pgb_i4 src, pgb_i4 a) {
    const uint8x16_t k = vreinterpretq_u8_u32(vmulq_n_u32(vreinterpretq_u32_s32(i4_sub(vdupq_n_s32(255), a)), 0x01010101u)), d = vld1q_u8(dst);
    const uint16x8_t lo = vmlal_u8(vdupq_n_u16(128), vget_low_u8(d), vget_low_u8(k)), hi = vmlal_u8(vdupq_n_u16(128), vget_high_u8(d), vget_high_u8(k));
    const uint8x16_t q = vcombine_u8(vshrn_n_u16(vsraq_n_u16(lo, lo, 8), 8), vshrn_n_u16(vsraq_n_u16(hi, hi, 8), 8));
    vst1q_u8(dst, vaddq_u8(q, vreinterpretq_u8_s32(src)));
}
#else
typedef struct { float v[4]; } pgb_f4;
typedef struct { int32_t v[4]; } pgb_i4;
#define V4_EACH(type, expr) type r; for (int i = 0; i < 4; i++) r.v[i] = (expr); return r
static PGB_ALWAYS_INLINE pgb_f4 f4_load(const float *p) { V4_EACH(pgb_f4, p[i]); }
static PGB_ALWAYS_INLINE void f4_store(float *p, pgb_f4 a) { for (int i = 0; i < 4; i++) p[i] = a.v[i]; }
static PGB_ALWAYS_INLINE pgb_f4 f4_all(float v) { V4_EACH(pgb_f4, v); }
static PGB_ALWAYS_INLINE pgb_f4 f4_add(pgb_f4 a, pgb_f4 b) { V4_EACH(pgb_f4, a.v[i] + b.v[i]); }
static PGB_ALWAYS_INLINE pgb_f4 f4_sub(pgb_f4 a, pgb_f4 b) { V4_EACH(pgb_f4, a.v[i] - b.v[i]); }
static PGB_ALWAYS_INLINE pgb_f4 f4_mul(pgb_f4 a, pgb_f4 b) { V4_EACH(pgb_f4, a.v[i] * b.v[i]); }
static PGB_ALWAYS_INLINE pgb_f4 f4_div(pgb_f4 a, pgb_f4 b) { V4_EACH(pgb_f4, a.v[i] / b.v[i]); }
static PGB_ALWAYS_INLINE pgb_f4 f4_min(pgb_f4 a, pgb_f4 b) { V4_EACH(pgb_f4, a.v[i] < b.v[i] ? a.v[i] : b.v[i]); }
static PGB_ALWAYS_INLINE pgb_f4 f4_max(pgb_f4 a, pgb_f4 b) { V4_EACH(pgb_f4, a.v[i] > b.v[i] ? a.v[i] : b.v[i]); }
static PGB_ALWAYS_INLINE pgb_i4 f4_le(pgb_f4 a, pgb_f4 b) { V4_EACH(pgb_i4, -(a.v[i] <= b.v[i])); }
static PGB_ALWAYS_INLINE pgb_i4 f4_lt(pgb_f4 a, pgb_f4 b) { V4_EACH(pgb_i4, -(a.v[i] < b.v[i])); }
static PGB_ALWAYS_INLINE pgb_f4 f4_pick(pgb_i4 m, pgb_f4 a, pgb_f4 b) { V4_EACH(pgb_f4, m.v[i] ? a.v[i] : b.v[i]); }
static PGB_ALWAYS_INLINE pgb_i4 f4_trunc(pgb_f4 a) { V4_EACH(pgb_i4, a.v[i] > -2e9f && a.v[i] < 2e9f ? (int32_t)a.v[i] : INT32_MIN); }
static PGB_ALWAYS_INLINE pgb_i4 f4_round(pgb_f4 a) { V4_EACH(pgb_i4, a.v[i] > -2e9f && a.v[i] < 2e9f ? (int32_t)lrintf(a.v[i]) : INT32_MIN); }
static PGB_ALWAYS_INLINE void f4_turn(pgb_f4 *a, pgb_f4 *b, pgb_f4 *c, pgb_f4 *d) {
    pgb_f4 *const m[4] = { a, b, c, d };
    for (int i = 0; i < 4; i++) for (int k = 0; k < i; k++) { const float t = m[i]->v[k]; m[i]->v[k] = m[k]->v[i]; m[k]->v[i] = t; }
}
static PGB_ALWAYS_INLINE void f4_part(pgb_f4 *a, pgb_f4 *b) {
    const pgb_f4 p = *a, q = *b;
    *a = (pgb_f4){ { p.v[0], p.v[2], q.v[0], q.v[2] } };
    *b = (pgb_f4){ { p.v[1], p.v[3], q.v[1], q.v[3] } };
}
static PGB_ALWAYS_INLINE pgb_f4 i4_float(pgb_i4 a) { V4_EACH(pgb_f4, (float)a.v[i]); }
static PGB_ALWAYS_INLINE pgb_f4 f4_bytes(const uint8_t *p) { V4_EACH(pgb_f4, (float)p[i]); }
static PGB_ALWAYS_INLINE pgb_f4 f4_words(const uint16_t *p) { V4_EACH(pgb_f4, (float)p[i]); }
static PGB_ALWAYS_INLINE pgb_f4 f4_last(pgb_f4 a) { return f4_all(a.v[3]); }
static PGB_ALWAYS_INLINE pgb_f4 f4_sqrt(pgb_f4 a) { V4_EACH(pgb_f4, sqrtf(a.v[i])); }
static PGB_ALWAYS_INLINE pgb_f4 f4_of(float a, float b, float c, float d) { return (pgb_f4){ { a, b, c, d } }; }
static PGB_ALWAYS_INLINE pgb_f4 f4_sum3(pgb_f4 a) { return f4_all(a.v[0] + a.v[1] + a.v[2]); }
static PGB_ALWAYS_INLINE pgb_f4 f4_min3(pgb_f4 a) { return f4_all(fminf(a.v[0], fminf(a.v[1], a.v[2]))); }
static PGB_ALWAYS_INLINE pgb_f4 f4_max3(pgb_f4 a) { return f4_all(fmaxf(a.v[0], fmaxf(a.v[1], a.v[2]))); }
static PGB_ALWAYS_INLINE void i4_to_bytes(uint8_t *p, pgb_i4 a) { for (int i = 0; i < 4; i++) p[i] = (uint8_t)a.v[i]; }
static PGB_ALWAYS_INLINE void i4_to_words(uint16_t *p, pgb_i4 a) { for (int i = 0; i < 4; i++) p[i] = (uint16_t)a.v[i]; }
static PGB_ALWAYS_INLINE pgb_i4 i4_load(const int32_t *p) { V4_EACH(pgb_i4, p[i]); }
static PGB_ALWAYS_INLINE void i4_store(int32_t *p, pgb_i4 a) { for (int i = 0; i < 4; i++) p[i] = a.v[i]; }
static PGB_ALWAYS_INLINE pgb_i4 i4_all(int32_t v) { V4_EACH(pgb_i4, v); }
static PGB_ALWAYS_INLINE pgb_i4 i4_of(int32_t a, int32_t b, int32_t c, int32_t d) { return (pgb_i4){ { a, b, c, d } }; }
static PGB_ALWAYS_INLINE pgb_i4 i4_add(pgb_i4 a, pgb_i4 b) { V4_EACH(pgb_i4, (int32_t)((uint32_t)a.v[i] + (uint32_t)b.v[i])); }
static PGB_ALWAYS_INLINE pgb_i4 i4_sub(pgb_i4 a, pgb_i4 b) { V4_EACH(pgb_i4, (int32_t)((uint32_t)a.v[i] - (uint32_t)b.v[i])); }
static PGB_ALWAYS_INLINE pgb_i4 i4_and(pgb_i4 a, pgb_i4 b) { V4_EACH(pgb_i4, a.v[i] & b.v[i]); }
static PGB_ALWAYS_INLINE pgb_i4 i4_or(pgb_i4 a, pgb_i4 b) { V4_EACH(pgb_i4, a.v[i] | b.v[i]); }
static PGB_ALWAYS_INLINE pgb_i4 i4_xor(pgb_i4 a, pgb_i4 b) { V4_EACH(pgb_i4, a.v[i] ^ b.v[i]); }
static PGB_ALWAYS_INLINE pgb_i4 i4_gt(pgb_i4 a, pgb_i4 b) { V4_EACH(pgb_i4, -(a.v[i] > b.v[i])); }
static PGB_ALWAYS_INLINE pgb_i4 i4_pick(pgb_i4 m, pgb_i4 a, pgb_i4 b) { V4_EACH(pgb_i4, m.v[i] ? a.v[i] : b.v[i]); }
static PGB_ALWAYS_INLINE pgb_i4 i4_shl(pgb_i4 a, int n) { V4_EACH(pgb_i4, (int32_t)((uint32_t)a.v[i] << n)); }
static PGB_ALWAYS_INLINE pgb_i4 i4_shr(pgb_i4 a, int n) { V4_EACH(pgb_i4, (int32_t)((uint32_t)a.v[i] >> n)); }
static PGB_ALWAYS_INLINE pgb_i4 i4_sign(pgb_i4 a) { V4_EACH(pgb_i4, -(a.v[i] < 0)); }
static PGB_ALWAYS_INLINE unsigned i4_bits(pgb_i4 m) { unsigned b = 0; for (int i = 0; i < 4; i++) b |= (unsigned)(m.v[i] != 0) << i; return b; }
static PGB_ALWAYS_INLINE int32_t i4_last(pgb_i4 a) { return a.v[3]; }
static PGB_ALWAYS_INLINE pgb_i4 i4_sums(pgb_i4 a) { for (int i = 1; i < 4; i++) a.v[i] = (int32_t)((uint32_t)a.v[i] + (uint32_t)a.v[i - 1]); return a; }
static PGB_ALWAYS_INLINE void i4_turn(pgb_i4 *a, pgb_i4 *b, pgb_i4 *c, pgb_i4 *d) {
    pgb_i4 *const m[4] = { a, b, c, d };
    for (int i = 0; i < 4; i++) for (int k = 0; k < i; k++) { const int32_t t = m[i]->v[k]; m[i]->v[k] = m[k]->v[i]; m[k]->v[i] = t; }
}
static PGB_ALWAYS_INLINE void i4_over(uint8_t *dst, pgb_i4 src, pgb_i4 a) {
    for (int i = 0; i < 16; i++) {
        const uint32_t t = dst[i] * (255u - (uint32_t)a.v[i >> 2]) + 128u;
        uint8_t s[4];
        memcpy(s, &src.v[i >> 2], 4);
        dst[i] = (uint8_t)(s[i & 3] + ((t + (t >> 8)) >> 8));
    }
}
#undef V4_EACH
#endif

#if PGB_AVX2
/* Four points, each between four texels: `a` has for each the two above, and `b` the two below. fx and fy go from 0 to 256, the
 * part of the second one. Sums with weights that add up to 65536, less PGB_QUAD_LESS, of the points 0 and 2 (s02), and 1 and 3 */
#define PGB_QUAD_LESS (32768 * 256)
static PGB_ALWAYS_INLINE void pgb_quad_mix(__m256i a, __m256i b, __m128i fx, __m128i fy, __m256i *s02, __m256i *s13) {
    const __m256i first = _mm256_setr_epi8(0, -1, 4, -1, 1, -1, 5, -1, 2, -1, 6, -1, 3, -1, 7, -1, 0, -1, 4, -1, 1, -1, 5, -1, 2, -1, 6, -1, 3, -1, 7, -1);
    const __m256i second = _mm256_setr_epi8(8, -1, 12, -1, 9, -1, 13, -1, 10, -1, 14, -1, 11, -1, 15, -1, 8, -1, 12, -1, 9, -1, 13, -1, 10, -1, 14, -1, 11, -1, 15, -1);
    const __m128i one = _mm_set1_epi32(256);
    const __m256i wx = _mm256_permute4x64_epi64(_mm256_castsi128_si256(_mm_or_si128(_mm_slli_epi32(fx, 16), _mm_sub_epi32(one, fx))), 0x50);
    const __m256i wy = _mm256_permute4x64_epi64(_mm256_castsi128_si256(_mm_or_si128(_mm_slli_epi32(fy, 16), _mm_sub_epi32(one, fy))), 0x50);
    const __m256i wx0 = _mm256_shuffle_epi32(wx, 0x00), wx1 = _mm256_shuffle_epi32(wx, 0x55);
    const __m256i a0 = _mm256_madd_epi16(_mm256_shuffle_epi8(a, first), wx0), a1 = _mm256_madd_epi16(_mm256_shuffle_epi8(a, second), wx1);
    const __m256i b0 = _mm256_madd_epi16(_mm256_shuffle_epi8(b, first), wx0), b1 = _mm256_madd_epi16(_mm256_shuffle_epi8(b, second), wx1);
    /* These go up to 65280, and the product of pairs takes numbers with sign: 32768 less */
    const __m256i sign = _mm256_set1_epi16((short)0x8000);
    *s02 = _mm256_madd_epi16(_mm256_xor_si256(_mm256_or_si256(a0, _mm256_slli_epi32(b0, 16)), sign), _mm256_shuffle_epi32(wy, 0x00));
    *s13 = _mm256_madd_epi16(_mm256_xor_si256(_mm256_or_si256(a1, _mm256_slli_epi32(b1, 16)), sign), _mm256_shuffle_epi32(wy, 0x55));
}
#endif

#endif
