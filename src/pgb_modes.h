#ifndef PGB_MODES_H
#define PGB_MODES_H

#include "pgb_v4.h"

/* Premultiplied to what a blend mode takes */
static PGB_ALWAYS_INLINE pgb_f4 f4_unit(pgb_f4 v) { return f4_min(f4_max(v, f4_all(0.0f)), f4_all(1.0f)); }

/* What pgb_f2u8 gives of each lane, from 0 to 1. A product that is rounded up to a half does not count as one */
static PGB_ALWAYS_INLINE pgb_i4 f4_level(pgb_f4 v) {
    const pgb_f4 half = f4_all(0.5f);
    const pgb_i4 n = f4_trunc(f4_add(f4_mul(v, f4_all(255.0f)), half));
    return i4_add(n, f4_lt(f4_add(f4_sub(f4_mul(v, f4_all(256.0f)), i4_float(n)), half), v));
}

static PGB_ALWAYS_INLINE pgb_f4 lum_px(pgb_f4 c) { return f4_sum3(f4_mul(c, f4_of(0.3f, 0.59f, 0.11f, 0.0f))); }

/* The colour c with the luminosity of another (§11.3.5.3) */
static PGB_ALWAYS_INLINE pgb_f4 with_lum_px(pgb_f4 c, pgb_f4 of) {
    const pgb_f4 zero = f4_all(0.0f), one = f4_all(1.0f), l = lum_px(of);
    c = f4_add(c, f4_sub(l, lum_px(c)));
    const pgb_f4 m = lum_px(c), least = f4_min3(c), most = f4_max3(c);
    if (i4_bits(f4_lt(least, zero)) && i4_bits(f4_lt(least, m))) c = f4_add(m, f4_mul(f4_sub(c, m), f4_div(m, f4_sub(m, least))));
    if (i4_bits(f4_lt(one, most)) && i4_bits(f4_lt(m, most))) c = f4_add(m, f4_mul(f4_sub(c, m), f4_div(f4_sub(one, m), f4_sub(most, m))));
    return c;
}

/* The colour c with its three parts spread so that they go from zero to the saturation of another */
static PGB_ALWAYS_INLINE pgb_f4 with_sat_px(pgb_f4 c, pgb_f4 of) {
    const pgb_f4 least = f4_min3(c), wide = f4_sub(f4_max3(c), least), s = f4_sub(f4_max3(of), f4_min3(of));
    return f4_pick(f4_lt(f4_all(0.0f), wide), f4_div(f4_mul(f4_sub(c, least), s), wide), f4_all(0.0f));
}

/* The blend modes of ISO 32000-1, 11.3.5, of a backdrop b and a source s from 0 to 1, in the first three lanes */
static PGB_ALWAYS_INLINE pgb_f4 blend_px(pgb_blend_mode bm, pgb_f4 b, pgb_f4 s) {
    const pgb_f4 one = f4_all(1.0f), two = f4_all(2.0f), half = f4_all(0.5f);
#define TWICE(x, y) f4_mul(f4_mul(two, x), y)
#define TWICE_LEFT(x, y) f4_sub(one, TWICE(f4_sub(one, x), f4_sub(one, y)))
    switch (bm) {
    case PGB_BM_NORMAL:     return s;
    case PGB_BM_MULTIPLY:   return f4_mul(b, s);
    case PGB_BM_SCREEN:     return f4_sub(f4_add(b, s), f4_mul(b, s));
    case PGB_BM_OVERLAY:    return f4_pick(f4_le(b, half), TWICE(b, s), TWICE_LEFT(b, s));
    case PGB_BM_HARD_LIGHT: return f4_pick(f4_le(s, half), TWICE(b, s), TWICE_LEFT(b, s));
    case PGB_BM_DARKEN:     return f4_min(b, s);
    case PGB_BM_LIGHTEN:    return f4_max(b, s);
    case PGB_BM_DIFFERENCE: return f4_max(f4_sub(b, s), f4_sub(s, b));
    case PGB_BM_EXCLUSION:  return f4_sub(f4_add(b, s), TWICE(b, s));
    case PGB_BM_COLOR:      return with_lum_px(s, b);
    case PGB_BM_LUMINOSITY: return with_lum_px(b, s);
    case PGB_BM_HUE:        return with_lum_px(with_sat_px(s, b), b);
    case PGB_BM_SATURATION: return with_lum_px(with_sat_px(b, s), b);
    case PGB_BM_COLOR_DODGE: {
        const pgb_f4 q = f4_pick(f4_lt(s, one), f4_min(f4_div(b, f4_sub(one, s)), one), one);
        return f4_pick(f4_lt(f4_all(0.0f), b), q, f4_all(0.0f));
    }
    case PGB_BM_COLOR_BURN: {
        const pgb_f4 q = f4_pick(f4_lt(f4_all(0.0f), s), f4_sub(one, f4_min(f4_div(f4_sub(one, b), s), one)), f4_all(0.0f));
        return f4_pick(f4_lt(b, one), q, one);
    }
    case PGB_BM_SOFT_LIGHT: {
        const pgb_f4 d = f4_pick(f4_le(b, f4_all(0.25f)), f4_mul(f4_add(f4_mul(f4_sub(f4_mul(f4_all(16.0f), b), f4_all(12.0f)), b), f4_all(4.0f)), b), f4_sqrt(b));
        const pgb_f4 k = f4_sub(f4_mul(two, s), one);
        return f4_add(b, f4_mul(k, f4_pick(f4_le(s, half), f4_mul(b, f4_sub(one, b)), f4_sub(d, b))));
    }
    }
    return s;
#undef TWICE
#undef TWICE_LEFT
}

#endif
