#include "pgb_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Bounded TrueType bytecode VM (OpenType / Apple TrueType Instruction Set).
 * Runs fpgm / prep / composite glyf programs so stroke-assembled TrueType fonts
 * produce exact outlines without external font engines. */

enum {
    TT_MAX_STACK  = 8192,
    TT_MAX_STOR   = 4096,
    TT_MAX_CVT    = 4096,
    TT_MAX_FDEFS  = 4096,
    TT_MAX_TW     = 4096,
    TT_MAX_CALLS  = 32,
    TT_MAX_STEPS  = 250000,
    TT_TOUCH_X    = 1,
    TT_TOUCH_Y    = 2
};

typedef enum tt_round_mode {
    TT_RTG = 0,
    TT_RTHG,
    TT_RTDG,
    TT_RDTG,
    TT_RUTG,
    TT_ROFF,
    TT_SROUND,
    TT_S45ROUND
} tt_round_mode;

typedef struct tt_gs {
    int32_t pvx, pvy;   /* projection vector (2.14) */
    int32_t dvx, dvy;   /* dual projection vector (2.14) */
    int32_t fvx, fvy;   /* freedom vector (2.14) */
    int zp0, zp1, zp2;  /* zone pointers (0 = twilight, 1 = glyph) */
    int rp0, rp1, rp2;  /* reference points */
    int loop;
    int32_t min_dist;   /* 26.6 */
    int32_t cvt_cut_in; /* 26.6 */
    int32_t sw_cut_in;  /* 26.6 */
    int32_t sw_val;     /* 26.6 */
    int delta_base;
    int delta_shift;
    bool auto_flip;
    tt_round_mode rmode;
    uint8_t sround_byte;
    int32_t scan_ctrl;
    int32_t scan_type;
    bool instr_off;
} tt_gs;

typedef struct tt_fdef {
    uint32_t off;
    uint32_t len;
    bool defined;
} tt_fdef;

typedef struct tt_zone {
    int32_t *org_x, *org_y;
    int32_t *cur_x, *cur_y;
    uint8_t *touch;
    uint8_t *on_curve;
    int npts;
} tt_zone;

struct pgb_ttvm {
    const uint8_t *fpgm;
    uint32_t fpgm_len;
    const uint8_t *prep;
    uint32_t prep_len;
    int16_t *cvt_fu;
    int n_cvt;
    uint16_t upem;
    int max_stor;
    int max_tw;
    int max_stack;

    tt_fdef *fdefs;
    int n_fdefs;

    /* Snapshot after running prep at cur_ppem */
    int cur_ppem;
    double scale; /* FUnits -> F26Dot6 */
    int32_t *prep_cvt;
    int32_t *prep_stor;
    tt_gs prep_gs;
    bool prep_ok;

    /* Scratch buffers reused across glyphs */
    int32_t *cvt;
    int32_t *stor;
    int32_t *stack;
    int32_t *tw_org_x, *tw_org_y, *tw_cur_x, *tw_cur_y;
    uint8_t *tw_touch, *tw_on;
    pthread_mutex_t mu;
};

static inline uint16_t tt_u16(const uint8_t *p) { return (uint16_t)(((uint16_t)p[0] << 8) | p[1]); }
static inline int16_t  tt_i16(const uint8_t *p) { return (int16_t)tt_u16(p); }

static inline int32_t tt_clamp32(int64_t v) {
    if (v > INT32_MAX) return INT32_MAX;
    if (v < INT32_MIN) return INT32_MIN;
    return (int32_t)v;
}

static inline int32_t tt_muldiv64(int64_t a, int64_t b, int64_t c) {
    if (c == 0) return 0;
    int neg = 0;
    if (a < 0) { a = -a; neg ^= 1; }
    if (b < 0) { b = -b; neg ^= 1; }
    if (c < 0) { c = -c; neg ^= 1; }
    int64_t prod = a * b;
    int64_t q = (prod + (c >> 1)) / c;
    return tt_clamp32(neg ? -q : q);
}

static void tt_gs_default(tt_gs *g) {
    memset(g, 0, sizeof(*g));
    g->pvx = 0x4000; g->pvy = 0;
    g->dvx = 0x4000; g->dvy = 0;
    g->fvx = 0x4000; g->fvy = 0;
    g->zp0 = g->zp1 = g->zp2 = 1;
    g->loop = 1;
    g->min_dist = 64;
    g->cvt_cut_in = 68; /* 17/16 px */
    g->delta_base = 9;
    g->delta_shift = 3;
    g->auto_flip = true;
    g->rmode = TT_RTG;
}

static int32_t tt_round_val(const tt_gs *g, int32_t v) {
    int64_t av = v < 0 ? -(int64_t)v : (int64_t)v;
    int64_t r = av;
    switch (g->rmode) {
    case TT_ROFF: return v;
    case TT_RTG:  r = (av + 32) & ~63LL; break;
    case TT_RTHG: r = (av & ~63LL) + 32; break;
    case TT_RTDG: r = (av + 16) & ~31LL; break;
    case TT_RDTG: r = av & ~63LL; break;
    case TT_RUTG: r = (av + 63) & ~63LL; break;
    case TT_SROUND:
    case TT_S45ROUND: {
        int pb = (g->sround_byte >> 6) & 3;
        int phb = (g->sround_byte >> 4) & 3;
        int thb = g->sround_byte & 15;
        int64_t period = (pb == 0) ? 32 : (pb == 1) ? 64 : 128;
        if (g->rmode == TT_S45ROUND) period = (pb == 0) ? 23 : (pb == 1) ? 45 : 91;
        int64_t phase = (phb * period) / 4;
        int64_t thresh = (thb == 0) ? (period - 1) : ((thb - 4) * period) / 8;
        int64_t q = av - phase + thresh;
        if (q < 0) r = 0;
        else r = (q / period) * period + phase;
        if (r < 0) r = 0;
        break;
    }
    }
    if (v == 0 && g->rmode == TT_RTHG) return 0;
    return tt_clamp32(v < 0 ? -r : r);
}

static inline int32_t tt_proj(int32_t dx, int32_t dy, int32_t vx, int32_t vy) {
    if (vx == 0x4000 && vy == 0) return dx;
    if (vx == 0 && vy == 0x4000) return dy;
    if (vx == -0x4000 && vy == 0) return -dx;
    if (vx == 0 && vy == -0x4000) return -dy;
    int64_t dot = (int64_t)dx * (int64_t)vx + (int64_t)dy * (int64_t)vy;
    return tt_clamp32((dot + (dot >= 0 ? 8192 : -8192)) / 16384);
}

static void tt_norm_vec(int64_t dx, int64_t dy, bool perp, int32_t *ox, int32_t *oy) {
    if (perp) { int64_t t = dx; dx = -dy; dy = t; }
    double len = hypot((double)dx, (double)dy);
    if (len < 1e-12) { *ox = 0x4000; *oy = 0; return; }
    *ox = (int32_t)llround((double)dx * 16384.0 / len);
    *oy = (int32_t)llround((double)dy * 16384.0 / len);
}

/* Advance IP past an instruction and its immediate push bytes. */
static size_t tt_next_ip(const uint8_t *code, size_t len, size_t ip) {
    if (ip >= len) return len;
    uint8_t op = code[ip++];
    if (op == 0x40) { /* NPUSHB */
        if (ip >= len) return len;
        size_t n = code[ip++];
        return (ip + n <= len) ? (ip + n) : len;
    }
    if (op == 0x41) { /* NPUSHW */
        if (ip >= len) return len;
        size_t n = (size_t)code[ip++] * 2u;
        return (ip + n <= len) ? (ip + n) : len;
    }
    if (op >= 0xB0 && op <= 0xB7) {
        size_t n = (size_t)(op - 0xB0) + 1u;
        return (ip + n <= len) ? (ip + n) : len;
    }
    if (op >= 0xB8 && op <= 0xBF) {
        size_t n = ((size_t)(op - 0xB8) + 1u) * 2u;
        return (ip + n <= len) ? (ip + n) : len;
    }
    return ip;
}

typedef struct tt_exec {
    pgb_ttvm *vm;
    tt_gs gs;
    tt_zone z[2];
    const uint16_t *end_pts;
    int ncontours;
    int sp;
    int steps;
    int call_depth;
    bool defining; /* true when running fpgm */
    bool error;
} tt_exec;

static inline bool tt_push(tt_exec *e, int32_t v) {
    if (e->sp >= e->vm->max_stack) { e->error = true; return false; }
    e->vm->stack[e->sp++] = v;
    return true;
}

static inline int32_t tt_pop(tt_exec *e) {
    if (e->sp <= 0) { e->error = true; return 0; }
    return e->vm->stack[--e->sp];
}

static inline tt_zone *tt_zone_of(tt_exec *e, int zi) {
    return &e->z[zi == 0 ? 0 : 1];
}

static void tt_move_pt(tt_exec *e, int zi, int p, int32_t dist) {
    tt_zone *zn = tt_zone_of(e, zi);
    if (p < 0 || p >= zn->npts) return;
    const tt_gs *g = &e->gs;
    if (g->fvx != 0) zn->touch[p] |= TT_TOUCH_X;
    if (g->fvy != 0) zn->touch[p] |= TT_TOUCH_Y;
    if (dist == 0) return;
    if (g->fvx == 0x4000 && g->fvy == 0 && g->pvx == 0x4000 && g->pvy == 0) {
        zn->cur_x[p] = tt_clamp32((int64_t)zn->cur_x[p] + dist);
        return;
    }
    if (g->fvx == 0 && g->fvy == 0x4000 && g->pvx == 0 && g->pvy == 0x4000) {
        zn->cur_y[p] = tt_clamp32((int64_t)zn->cur_y[p] + dist);
        return;
    }
    int64_t fdp = (int64_t)g->fvx * (int64_t)g->pvx + (int64_t)g->fvy * (int64_t)g->pvy;
    /* Spec: if |F dot P| < 1/16, treat F dot P as 1.0 */
    double denom = (llabs(fdp) < (1LL << 24)) ? (double)(1LL << 28) : (double)fdp;
    if (g->fvx != 0) {
        int32_t dx = (int32_t)llround((double)dist * (double)g->fvx * 16384.0 / denom);
        zn->cur_x[p] = tt_clamp32((int64_t)zn->cur_x[p] + dx);
    }
    if (g->fvy != 0) {
        int32_t dy = (int32_t)llround((double)dist * (double)g->fvy * 16384.0 / denom);
        zn->cur_y[p] = tt_clamp32((int64_t)zn->cur_y[p] + dy);
    }
}

static void tt_iup(tt_exec *e, bool is_x) {
    tt_zone *zn = &e->z[1];
    int32_t *cur = is_x ? zn->cur_x : zn->cur_y;
    const int32_t *org = is_x ? zn->org_x : zn->org_y;
    uint8_t mask = is_x ? TT_TOUCH_X : TT_TOUCH_Y;
    int start = 0;
    for (int c = 0; c < e->ncontours; c++) {
        int end = e->end_pts[c];
        if (end < start || end >= zn->npts) break;
        int cnt = end - start + 1;
        int first_t = -1;
        for (int i = start; i <= end; i++) {
            if (zn->touch[i] & mask) { first_t = i; break; }
        }
        if (first_t < 0) { start = end + 1; continue; }
        int t1 = first_t;
        int last_t = first_t;
        for (int i = first_t + 1; i <= end; i++) {
            if (zn->touch[i] & mask) {
                /* Interpolate (t1, i) */
                int32_t o1 = org[t1], c1 = cur[t1], o2 = org[i], c2 = cur[i];
                if (o1 > o2) { int32_t to = o1, tc = c1; o1 = o2; c1 = c2; o2 = to; c2 = tc; }
                for (int p = t1 + 1; p < i; p++) {
                    int32_t op = org[p];
                    if (op <= o1) cur[p] = tt_clamp32((int64_t)op + (c1 - o1));
                    else if (op >= o2) cur[p] = tt_clamp32((int64_t)op + (c2 - o2));
                    else cur[p] = tt_clamp32((int64_t)c1 + tt_muldiv64(op - o1, c2 - c1, o2 - o1));
                }
                t1 = i;
                last_t = i;
            }
        }
        /* Wrap segment from last_t to first_t */
        if (last_t == first_t) {
            int32_t delta = cur[first_t] - org[first_t];
            for (int p = start; p <= end; p++) {
                if (p != first_t) cur[p] = tt_clamp32((int64_t)org[p] + delta);
            }
        } else {
            int32_t o1 = org[last_t], c1 = cur[last_t], o2 = org[first_t], c2 = cur[first_t];
            if (o1 > o2) { int32_t to = o1, tc = c1; o1 = o2; c1 = c2; o2 = to; c2 = tc; }
            for (int k = 1; k < cnt; k++) {
                int p = start + ((last_t - start + k) % cnt);
                if (p == first_t) break;
                int32_t op = org[p];
                if (op <= o1) cur[p] = tt_clamp32((int64_t)op + (c1 - o1));
                else if (op >= o2) cur[p] = tt_clamp32((int64_t)op + (c2 - o2));
                else cur[p] = tt_clamp32((int64_t)c1 + tt_muldiv64(op - o1, c2 - c1, o2 - o1));
            }
        }
        start = end + 1;
    }
}

static bool tt_run_code(tt_exec *e, const uint8_t *code, size_t len) {
    if (e->call_depth > TT_MAX_CALLS) { e->error = true; return false; }
    size_t ip = 0;
    while (ip < len && !e->error) {
        if (++e->steps > TT_MAX_STEPS) { e->error = true; return false; }
        size_t op_ip = ip;
        uint8_t op = code[ip++];
        tt_gs *g = &e->gs;

        switch (op) {
        /* --- Vectors --- */
        case 0x00: g->pvx = g->dvx = g->fvx = 0;      g->pvy = g->dvy = g->fvy = 0x4000; break; /* SVTCA[y] */
        case 0x01: g->pvx = g->dvx = g->fvx = 0x4000; g->pvy = g->dvy = g->fvy = 0;      break; /* SVTCA[x] */
        case 0x02: g->pvx = g->dvx = 0;               g->pvy = g->dvy = 0x4000;          break; /* SPVTCA[y] */
        case 0x03: g->pvx = g->dvx = 0x4000;          g->pvy = g->dvy = 0;               break; /* SPVTCA[x] */
        case 0x04: g->fvx = 0;                        g->fvy = 0x4000;                   break; /* SFVTCA[y] */
        case 0x05: g->fvx = 0x4000;                   g->fvy = 0;                        break; /* SFVTCA[x] */
        case 0x06: case 0x07: /* SPVTL[0/1] */
        case 0x0A: case 0x0B: /* SFVTL[0/1] */
        case 0x86: case 0x87: /* SDPVTL[0/1] */ {
            int p1 = tt_pop(e), p2 = tt_pop(e);
            tt_zone *z1 = tt_zone_of(e, g->zp1), *z2 = tt_zone_of(e, g->zp2);
            if (p2 >= 0 && p2 < z1->npts && p1 >= 0 && p1 < z2->npts) {
                int64_t dx = (int64_t)z1->cur_x[p2] - (int64_t)z2->cur_x[p1];
                int64_t dy = (int64_t)z1->cur_y[p2] - (int64_t)z2->cur_y[p1];
                int32_t vx, vy;
                tt_norm_vec(dx, dy, (op & 1) != 0, &vx, &vy);
                if (op == 0x0A || op == 0x0B) {
                    g->fvx = vx; g->fvy = vy;
                } else if (op == 0x86 || op == 0x87) {
                    g->pvx = vx; g->pvy = vy;
                    int64_t odx = (int64_t)z1->org_x[p2] - (int64_t)z2->org_x[p1];
                    int64_t ody = (int64_t)z1->org_y[p2] - (int64_t)z2->org_y[p1];
                    tt_norm_vec(odx, ody, (op & 1) != 0, &g->dvx, &g->dvy);
                } else {
                    g->pvx = g->dvx = vx; g->pvy = g->dvy = vy;
                }
            }
            break;
        }
        case 0x08: g->fvx = g->pvx; g->fvy = g->pvy; break; /* SFVTPV */
        case 0x0C: { /* SPVFS */
            int32_t y = tt_pop(e), x = tt_pop(e);
            tt_norm_vec(x, y, false, &g->pvx, &g->pvy);
            g->dvx = g->pvx; g->dvy = g->pvy;
            break;
        }
        case 0x0D: tt_push(e, g->pvx); tt_push(e, g->pvy); break; /* GPV */
        case 0x0E: { /* SFVFS */
            int32_t y = tt_pop(e), x = tt_pop(e);
            tt_norm_vec(x, y, false, &g->fvx, &g->fvy);
            break;
        }
        case 0x0F: tt_push(e, g->fvx); tt_push(e, g->fvy); break; /* GFV */

        /* --- State & Reference Points --- */
        case 0x10: g->rp0 = tt_pop(e); break;
        case 0x11: g->rp1 = tt_pop(e); break;
        case 0x12: g->rp2 = tt_pop(e); break;
        case 0x13: g->zp0 = tt_pop(e) ? 1 : 0; break;
        case 0x14: g->zp1 = tt_pop(e) ? 1 : 0; break;
        case 0x15: g->zp2 = tt_pop(e) ? 1 : 0; break;
        case 0x16: g->zp0 = g->zp1 = g->zp2 = tt_pop(e) ? 1 : 0; break;
        case 0x17: g->loop = tt_pop(e); if (g->loop < 0) g->loop = 0; break;
        case 0x18: g->rmode = TT_RTG; break;
        case 0x19: g->rmode = TT_RTHG; break;
        case 0x1A: g->min_dist = tt_pop(e); break;
        case 0x1B: { /* ELSE (skip to matching EIF) */
            int nest = 1;
            while (ip < len && nest > 0) {
                uint8_t sop = code[ip];
                ip = tt_next_ip(code, len, ip);
                if (sop == 0x58) nest++;
                else if (sop == 0x59) nest--;
            }
            break;
        }
        case 0x1C: { /* JMPR */
            int32_t off = tt_pop(e);
            int64_t nip = (int64_t)op_ip + off;
            if (nip < 0 || (size_t)nip > len) { e->error = true; break; }
            ip = (size_t)nip;
            break;
        }
        case 0x1D: g->cvt_cut_in = tt_pop(e); break;
        case 0x1E: g->sw_cut_in = tt_pop(e); break;
        case 0x1F: g->sw_val = tt_pop(e); break;

        /* --- Stack --- */
        case 0x20: { /* DUP */
            int32_t v = tt_pop(e);
            tt_push(e, v); tt_push(e, v);
            break;
        }
        case 0x21: (void)tt_pop(e); break; /* POP */
        case 0x22: e->sp = 0; break; /* CLEAR */
        case 0x23: { /* SWAP */
            int32_t b = tt_pop(e), a = tt_pop(e);
            tt_push(e, b); tt_push(e, a);
            break;
        }
        case 0x24: tt_push(e, e->sp); break; /* DEPTH */
        case 0x25: { /* CINDEX */
            int32_t k = tt_pop(e);
            if (k < 1 || k > e->sp) { e->error = true; break; }
            tt_push(e, e->vm->stack[e->sp - k]);
            break;
        }
        case 0x26: { /* MINDEX */
            int32_t k = tt_pop(e);
            if (k < 1 || k > e->sp) { e->error = true; break; }
            int idx = e->sp - k;
            int32_t v = e->vm->stack[idx];
            memmove(&e->vm->stack[idx], &e->vm->stack[idx + 1], (size_t)(k - 1) * sizeof(int32_t));
            e->vm->stack[e->sp - 1] = v;
            break;
        }
        case 0x27: { /* ALIGNPTS */
            int p1 = tt_pop(e), p2 = tt_pop(e);
            tt_zone *z0 = tt_zone_of(e, g->zp0), *z1 = tt_zone_of(e, g->zp1);
            if (p1 >= 0 && p1 < z1->npts && p2 >= 0 && p2 < z0->npts) {
                int32_t d = tt_proj(z0->cur_x[p2] - z1->cur_x[p1], z0->cur_y[p2] - z1->cur_y[p1], g->pvx, g->pvy) / 2;
                tt_move_pt(e, g->zp1, p1, d);
                tt_move_pt(e, g->zp0, p2, -d);
            }
            break;
        }
        case 0x29: { /* UTP */
            int p = tt_pop(e);
            tt_zone *z0 = tt_zone_of(e, g->zp0);
            if (p >= 0 && p < z0->npts) {
                if (g->fvx != 0) z0->touch[p] &= (uint8_t)~TT_TOUCH_X;
                if (g->fvy != 0) z0->touch[p] &= (uint8_t)~TT_TOUCH_Y;
            }
            break;
        }
        case 0x2A: { /* LOOPCALL */
            int32_t fn = tt_pop(e), cnt = tt_pop(e);
            if (fn >= 0 && fn < e->vm->n_fdefs && e->vm->fdefs[fn].defined) {
                const tt_fdef *fd = &e->vm->fdefs[fn];
                e->call_depth++;
                for (int32_t i = 0; i < cnt && !e->error; i++) {
                    tt_run_code(e, e->vm->fpgm + fd->off, fd->len);
                }
                e->call_depth--;
            }
            break;
        }
        case 0x2B: { /* CALL */
            int32_t fn = tt_pop(e);
            if (fn >= 0 && fn < e->vm->n_fdefs && e->vm->fdefs[fn].defined) {
                const tt_fdef *fd = &e->vm->fdefs[fn];
                e->call_depth++;
                tt_run_code(e, e->vm->fpgm + fd->off, fd->len);
                e->call_depth--;
            }
            break;
        }
        case 0x2C: { /* FDEF */
            int32_t fn = tt_pop(e);
            size_t body_start = ip;
            while (ip < len && code[ip] != 0x2D) ip = tt_next_ip(code, len, ip);
            size_t body_end = ip;
            if (ip < len && code[ip] == 0x2D) ip++;
            if (e->defining && fn >= 0 && fn < TT_MAX_FDEFS) {
                if (fn >= e->vm->n_fdefs) {
                    int ncap = fn + 16;
                    if (ncap > TT_MAX_FDEFS) ncap = TT_MAX_FDEFS;
                    tt_fdef *nf = (tt_fdef *)realloc(e->vm->fdefs, (size_t)ncap * sizeof(tt_fdef));
                    if (nf) {
                        memset(nf + e->vm->n_fdefs, 0, (size_t)(ncap - e->vm->n_fdefs) * sizeof(tt_fdef));
                        e->vm->fdefs = nf;
                        e->vm->n_fdefs = ncap;
                    }
                }
                if (fn < e->vm->n_fdefs) {
                    e->vm->fdefs[fn].off = (uint32_t)body_start;
                    e->vm->fdefs[fn].len = (uint32_t)(body_end - body_start);
                    e->vm->fdefs[fn].defined = true;
                }
            }
            break;
        }
        case 0x2D: return true; /* ENDF */

        /* --- Point Movement --- */
        case 0x2E: case 0x2F: { /* MDAP[0/1] */
            int p = tt_pop(e);
            tt_zone *z0 = tt_zone_of(e, g->zp0);
            if (p >= 0 && p < z0->npts) {
                int32_t d = 0;
                if (op & 1) {
                    int32_t c = tt_proj(z0->cur_x[p], z0->cur_y[p], g->pvx, g->pvy);
                    d = tt_round_val(g, c) - c;
                }
                tt_move_pt(e, g->zp0, p, d);
            }
            g->rp0 = g->rp1 = p;
            break;
        }
        case 0x30: tt_iup(e, false); break; /* IUP[y] */
        case 0x31: tt_iup(e, true);  break; /* IUP[x] */
        case 0x32: case 0x33: { /* SHP[0/1] */
            int rzi = (op & 1) ? g->zp0 : g->zp1;
            int rp  = (op & 1) ? g->rp1 : g->rp2;
            tt_zone *rz = tt_zone_of(e, rzi);
            int32_t dx = 0, dy = 0;
            if (rp >= 0 && rp < rz->npts) {
                dx = rz->cur_x[rp] - rz->org_x[rp];
                dy = rz->cur_y[rp] - rz->org_y[rp];
            }
            int32_t d = tt_proj(dx, dy, g->pvx, g->pvy);
            int cnt = g->loop; g->loop = 1;
            for (int i = 0; i < cnt && !e->error; i++) {
                int p = tt_pop(e);
                tt_move_pt(e, g->zp2, p, d);
            }
            break;
        }
        case 0x34: case 0x35: { /* SHC[0/1] */
            int cidx = tt_pop(e);
            int rzi = (op & 1) ? g->zp0 : g->zp1;
            int rp  = (op & 1) ? g->rp1 : g->rp2;
            tt_zone *rz = tt_zone_of(e, rzi);
            int32_t d = (rp >= 0 && rp < rz->npts)
                ? tt_proj(rz->cur_x[rp] - rz->org_x[rp], rz->cur_y[rp] - rz->org_y[rp], g->pvx, g->pvy) : 0;
            if (g->zp2 == 1 && cidx >= 0 && cidx < e->ncontours) {
                int s = cidx > 0 ? (int)e->end_pts[cidx - 1] + 1 : 0;
                int en = e->end_pts[cidx];
                for (int p = s; p <= en && p < e->z[1].npts; p++) {
                    if (g->zp2 != rzi || p != rp) tt_move_pt(e, 1, p, d);
                }
            }
            break;
        }
        case 0x36: case 0x37: { /* SHZ[0/1] */
            int tzi = tt_pop(e) ? 1 : 0;
            int rzi = (op & 1) ? g->zp0 : g->zp1;
            int rp  = (op & 1) ? g->rp1 : g->rp2;
            tt_zone *rz = tt_zone_of(e, rzi);
            int32_t d = (rp >= 0 && rp < rz->npts)
                ? tt_proj(rz->cur_x[rp] - rz->org_x[rp], rz->cur_y[rp] - rz->org_y[rp], g->pvx, g->pvy) : 0;
            tt_zone *tz = tt_zone_of(e, tzi);
            int lim = (tzi == 1 && tz->npts >= 4) ? tz->npts - 4 : tz->npts;
            for (int p = 0; p < lim; p++) {
                if (tzi != rzi || p != rp) tt_move_pt(e, tzi, p, d);
            }
            break;
        }
        case 0x38: { /* SHPIX */
            int32_t d = tt_pop(e);
            int cnt = g->loop; g->loop = 1;
            tt_zone *z2 = tt_zone_of(e, g->zp2);
            int32_t dx = tt_muldiv64(d, g->fvx, 0x4000);
            int32_t dy = tt_muldiv64(d, g->fvy, 0x4000);
            for (int i = 0; i < cnt && !e->error; i++) {
                int p = tt_pop(e);
                if (p >= 0 && p < z2->npts) {
                    if (g->fvx != 0) { z2->cur_x[p] = tt_clamp32((int64_t)z2->cur_x[p] + dx); z2->touch[p] |= TT_TOUCH_X; }
                    if (g->fvy != 0) { z2->cur_y[p] = tt_clamp32((int64_t)z2->cur_y[p] + dy); z2->touch[p] |= TT_TOUCH_Y; }
                }
            }
            break;
        }
        case 0x39: { /* IP */
            tt_zone *z0 = tt_zone_of(e, g->zp0), *z1 = tt_zone_of(e, g->zp1), *z2 = tt_zone_of(e, g->zp2);
            bool ok = (g->rp1 >= 0 && g->rp1 < z0->npts && g->rp2 >= 0 && g->rp2 < z1->npts);
            int32_t org_base = 0, cur_base = 0, org_rng = 0, cur_rng = 0;
            if (ok) {
                org_base = tt_proj(z0->org_x[g->rp1], z0->org_y[g->rp1], g->dvx, g->dvy);
                cur_base = tt_proj(z0->cur_x[g->rp1], z0->cur_y[g->rp1], g->pvx, g->pvy);
                org_rng  = tt_proj(z1->org_x[g->rp2] - z0->org_x[g->rp1], z1->org_y[g->rp2] - z0->org_y[g->rp1], g->dvx, g->dvy);
                cur_rng  = tt_proj(z1->cur_x[g->rp2] - z0->cur_x[g->rp1], z1->cur_y[g->rp2] - z0->cur_y[g->rp1], g->pvx, g->pvy);
            }
            int cnt = g->loop; g->loop = 1;
            for (int i = 0; i < cnt && !e->error; i++) {
                int p = tt_pop(e);
                if (ok && p >= 0 && p < z2->npts) {
                    int32_t org_d = tt_proj(z2->org_x[p], z2->org_y[p], g->dvx, g->dvy) - org_base;
                    int32_t cur_d = tt_proj(z2->cur_x[p], z2->cur_y[p], g->pvx, g->pvy) - cur_base;
                    int32_t want_d = (org_rng != 0) ? tt_muldiv64(org_d, cur_rng, org_rng) : org_d;
                    tt_move_pt(e, g->zp2, p, want_d - cur_d);
                }
            }
            break;
        }
        case 0x3A: case 0x3B: { /* MSIRP[0/1] */
            int32_t d = tt_pop(e);
            int p = tt_pop(e);
            tt_zone *z0 = tt_zone_of(e, g->zp0), *z1 = tt_zone_of(e, g->zp1);
            if (g->rp0 >= 0 && g->rp0 < z0->npts && p >= 0 && p < z1->npts) {
                if (g->zp1 == 0) {
                    z1->org_x[p] = z0->org_x[g->rp0]; z1->org_y[p] = z0->org_y[g->rp0];
                    z1->cur_x[p] = z0->cur_x[g->rp0]; z1->cur_y[p] = z0->cur_y[g->rp0];
                }
                int32_t cur_d = tt_proj(z1->cur_x[p] - z0->cur_x[g->rp0], z1->cur_y[p] - z0->cur_y[g->rp0], g->pvx, g->pvy);
                tt_move_pt(e, g->zp1, p, d - cur_d);
            }
            g->rp1 = g->rp0; g->rp2 = p;
            if (op & 1) g->rp0 = p;
            break;
        }
        case 0x3C: { /* ALIGNRP */
            tt_zone *z0 = tt_zone_of(e, g->zp0), *z1 = tt_zone_of(e, g->zp1);
            int cnt = g->loop; g->loop = 1;
            for (int i = 0; i < cnt && !e->error; i++) {
                int p = tt_pop(e);
                if (g->rp0 >= 0 && g->rp0 < z0->npts && p >= 0 && p < z1->npts) {
                    int32_t d = tt_proj(z0->cur_x[g->rp0] - z1->cur_x[p], z0->cur_y[g->rp0] - z1->cur_y[p], g->pvx, g->pvy);
                    tt_move_pt(e, g->zp1, p, d);
                }
            }
            break;
        }
        case 0x3D: g->rmode = TT_RTDG; break;
        case 0x3E: case 0x3F: { /* MIAP[0/1] */
            int32_t ci = tt_pop(e);
            int p = tt_pop(e);
            int32_t cv = (ci >= 0 && ci < e->vm->n_cvt) ? e->vm->cvt[ci] : 0;
            tt_zone *z0 = tt_zone_of(e, g->zp0);
            if (p >= 0 && p < z0->npts) {
                if (g->zp0 == 0) {
                    z0->org_x[p] = tt_muldiv64(cv, g->fvx, 0x4000);
                    z0->org_y[p] = tt_muldiv64(cv, g->fvy, 0x4000);
                    z0->cur_x[p] = z0->org_x[p];
                    z0->cur_y[p] = z0->org_y[p];
                }
                int32_t org_c = tt_proj(z0->cur_x[p], z0->cur_y[p], g->pvx, g->pvy);
                if (op & 1) {
                    if (llabs((int64_t)cv - org_c) > g->cvt_cut_in) cv = org_c;
                    cv = tt_round_val(g, cv);
                }
                tt_move_pt(e, g->zp0, p, cv - org_c);
            }
            g->rp0 = g->rp1 = p;
            break;
        }

        /* --- Push Immediate --- */
        case 0x40: { /* NPUSHB */
            if (ip >= len) { e->error = true; break; }
            int n = code[ip++];
            if (ip + (size_t)n > len) { e->error = true; break; }
            for (int i = 0; i < n; i++) tt_push(e, code[ip++]);
            break;
        }
        case 0x41: { /* NPUSHW */
            if (ip >= len) { e->error = true; break; }
            int n = code[ip++];
            if (ip + (size_t)n * 2u > len) { e->error = true; break; }
            for (int i = 0; i < n; i++) { tt_push(e, tt_i16(code + ip)); ip += 2; }
            break;
        }

        /* --- Storage & CVT & Measurement --- */
        case 0x42: { /* WS */
            int32_t v = tt_pop(e), loc = tt_pop(e);
            if (loc >= 0 && loc < e->vm->max_stor) e->vm->stor[loc] = v;
            break;
        }
        case 0x43: { /* RS */
            int32_t loc = tt_pop(e);
            tt_push(e, (loc >= 0 && loc < e->vm->max_stor) ? e->vm->stor[loc] : 0);
            break;
        }
        case 0x44: { /* WCVTP */
            int32_t v = tt_pop(e), loc = tt_pop(e);
            if (loc >= 0 && loc < e->vm->n_cvt) e->vm->cvt[loc] = v;
            break;
        }
        case 0x45: { /* RCVT */
            int32_t loc = tt_pop(e);
            tt_push(e, (loc >= 0 && loc < e->vm->n_cvt) ? e->vm->cvt[loc] : 0);
            break;
        }
        case 0x46: case 0x47: { /* GC[0=cur, 1=org] */
            int p = tt_pop(e);
            tt_zone *z2 = tt_zone_of(e, g->zp2);
            int32_t v = 0;
            if (p >= 0 && p < z2->npts) {
                v = (op == 0x46) ? tt_proj(z2->cur_x[p], z2->cur_y[p], g->pvx, g->pvy)
                                 : tt_proj(z2->org_x[p], z2->org_y[p], g->dvx, g->dvy);
            }
            tt_push(e, v);
            break;
        }
        case 0x48: { /* SCFS */
            int32_t c = tt_pop(e);
            int p = tt_pop(e);
            tt_zone *z2 = tt_zone_of(e, g->zp2);
            if (p >= 0 && p < z2->npts) {
                int32_t cur = tt_proj(z2->cur_x[p], z2->cur_y[p], g->pvx, g->pvy);
                tt_move_pt(e, g->zp2, p, c - cur);
                if (g->zp2 == 0) { z2->org_x[p] = z2->cur_x[p]; z2->org_y[p] = z2->cur_y[p]; }
            }
            break;
        }
        case 0x49: case 0x4A: { /* MD[0=0x49: original outline (MS/Apple impl), 1=0x4A: grid-fitted] */
            int p1 = tt_pop(e), p2 = tt_pop(e);
            tt_zone *z0 = tt_zone_of(e, g->zp0), *z1 = tt_zone_of(e, g->zp1);
            int32_t d = 0;
            if (p2 >= 0 && p2 < z0->npts && p1 >= 0 && p1 < z1->npts) {
                if (op == 0x49) {
                    d = tt_proj(z0->org_x[p2] - z1->org_x[p1], z0->org_y[p2] - z1->org_y[p1], g->dvx, g->dvy);
                } else {
                    d = tt_proj(z0->cur_x[p2] - z1->cur_x[p1], z0->cur_y[p2] - z1->cur_y[p1], g->pvx, g->pvy);
                }
            }
            tt_push(e, d);
            break;
        }
        case 0x4B: tt_push(e, e->vm->cur_ppem); break; /* MPPEM */
        case 0x4C: tt_push(e, e->vm->cur_ppem); break; /* MPS */
        case 0x4D: g->auto_flip = true; break;  /* FLIPON */
        case 0x4E: g->auto_flip = false; break; /* FLIPOFF */
        case 0x4F: (void)tt_pop(e); break; /* DEBUG */

        /* --- Logic & Flow --- */
        case 0x50: { int32_t b = tt_pop(e), a = tt_pop(e); tt_push(e, a < b ? 1 : 0); break; }
        case 0x51: { int32_t b = tt_pop(e), a = tt_pop(e); tt_push(e, a <= b ? 1 : 0); break; }
        case 0x52: { int32_t b = tt_pop(e), a = tt_pop(e); tt_push(e, a > b ? 1 : 0); break; }
        case 0x53: { int32_t b = tt_pop(e), a = tt_pop(e); tt_push(e, a >= b ? 1 : 0); break; }
        case 0x54: { int32_t b = tt_pop(e), a = tt_pop(e); tt_push(e, a == b ? 1 : 0); break; }
        case 0x55: { int32_t b = tt_pop(e), a = tt_pop(e); tt_push(e, a != b ? 1 : 0); break; }
        case 0x56: { int32_t a = tt_pop(e); tt_push(e, (tt_round_val(g, a) & 64) ? 1 : 0); break; } /* ODD */
        case 0x57: { int32_t a = tt_pop(e); tt_push(e, (tt_round_val(g, a) & 64) ? 0 : 1); break; } /* EVEN */
        case 0x58: { /* IF */
            int32_t cond = tt_pop(e);
            if (cond == 0) {
                int nest = 1;
                while (ip < len && nest > 0) {
                    uint8_t sop = code[ip];
                    ip = tt_next_ip(code, len, ip);
                    if (sop == 0x58) nest++;
                    else if (sop == 0x59) nest--;
                    else if (sop == 0x1B && nest == 1) break;
                }
            }
            break;
        }
        case 0x59: break; /* EIF */
        case 0x5A: { int32_t b = tt_pop(e), a = tt_pop(e); tt_push(e, (a && b) ? 1 : 0); break; }
        case 0x5B: { int32_t b = tt_pop(e), a = tt_pop(e); tt_push(e, (a || b) ? 1 : 0); break; }
        case 0x5C: { int32_t a = tt_pop(e); tt_push(e, a == 0 ? 1 : 0); break; } /* NOT */
        case 0x5D: case 0x5E: case 0x5F: /* DELTAP1 / SDB / SDS */
            if (op == 0x5E) g->delta_base = tt_pop(e);
            else if (op == 0x5F) g->delta_shift = tt_pop(e);
            else {
                int32_t n = tt_pop(e);
                for (int32_t i = 0; i < n && !e->error; i++) { (void)tt_pop(e); (void)tt_pop(e); }
            }
            break;

        /* --- Arithmetic --- */
        case 0x60: { int32_t b = tt_pop(e), a = tt_pop(e); tt_push(e, tt_clamp32((int64_t)a + b)); break; }
        case 0x61: { int32_t b = tt_pop(e), a = tt_pop(e); tt_push(e, tt_clamp32((int64_t)a - b)); break; }
        case 0x62: { int32_t b = tt_pop(e), a = tt_pop(e); tt_push(e, b ? tt_muldiv64(a, 64, b) : 0); break; }
        case 0x63: { int32_t b = tt_pop(e), a = tt_pop(e); tt_push(e, tt_muldiv64(a, b, 64)); break; }
        case 0x64: { int32_t a = tt_pop(e); tt_push(e, a < 0 ? tt_clamp32(-(int64_t)a) : a); break; }
        case 0x65: { int32_t a = tt_pop(e); tt_push(e, tt_clamp32(-(int64_t)a)); break; }
        case 0x66: { int32_t a = tt_pop(e); tt_push(e, a & ~63); break; } /* FLOOR */
        case 0x67: { int32_t a = tt_pop(e); tt_push(e, tt_clamp32(((int64_t)a + 63) & ~63LL)); break; } /* CEILING */
        case 0x68: case 0x69: case 0x6A: case 0x6B: /* ROUND[ab] */
            tt_push(e, tt_round_val(g, tt_pop(e)));
            break;
        case 0x6C: case 0x6D: case 0x6E: case 0x6F: /* NROUND[ab] */
            break;
        case 0x70: { /* WCVTF */
            int32_t fu = tt_pop(e), loc = tt_pop(e);
            if (loc >= 0 && loc < e->vm->n_cvt) e->vm->cvt[loc] = (int32_t)llround((double)fu * e->vm->scale);
            break;
        }
        case 0x71: case 0x72: case 0x73: case 0x74: case 0x75: { /* DELTAP2/3, DELTAC1/2/3 */
            int32_t n = tt_pop(e);
            for (int32_t i = 0; i < n && !e->error; i++) { (void)tt_pop(e); (void)tt_pop(e); }
            break;
        }
        case 0x76: g->rmode = TT_SROUND;   g->sround_byte = (uint8_t)tt_pop(e); break;
        case 0x77: g->rmode = TT_S45ROUND; g->sround_byte = (uint8_t)tt_pop(e); break;
        case 0x78: { /* JROT */
            int32_t cond = tt_pop(e), off = tt_pop(e);
            if (cond != 0) {
                int64_t nip = (int64_t)op_ip + off;
                if (nip < 0 || (size_t)nip > len) { e->error = true; break; }
                ip = (size_t)nip;
            }
            break;
        }
        case 0x79: { /* JROF */
            int32_t cond = tt_pop(e), off = tt_pop(e);
            if (cond == 0) {
                int64_t nip = (int64_t)op_ip + off;
                if (nip < 0 || (size_t)nip > len) { e->error = true; break; }
                ip = (size_t)nip;
            }
            break;
        }
        case 0x7A: g->rmode = TT_ROFF; break;
        case 0x7C: g->rmode = TT_RUTG; break;
        case 0x7D: g->rmode = TT_RDTG; break;
        case 0x7E: (void)tt_pop(e); break; /* SANGW */
        case 0x7F: (void)tt_pop(e); break; /* AA */
        case 0x80: { /* FLIPPT */
            int cnt = g->loop; g->loop = 1;
            tt_zone *z0 = tt_zone_of(e, g->zp0);
            for (int i = 0; i < cnt && !e->error; i++) {
                int p = tt_pop(e);
                if (p >= 0 && p < z0->npts) z0->on_curve[p] ^= 1u;
            }
            break;
        }
        case 0x81: case 0x82: { /* FLIPRGON / FLIPRGOFF */
            int hi = tt_pop(e), lo = tt_pop(e);
            tt_zone *z0 = tt_zone_of(e, g->zp0);
            if (lo < 0) lo = 0;
            if (hi >= z0->npts) hi = z0->npts - 1;
            for (int p = lo; p <= hi; p++) {
                if (op == 0x81) z0->on_curve[p] |= 1u;
                else            z0->on_curve[p] &= (uint8_t)~1u;
            }
            break;
        }
        case 0x85: g->scan_ctrl = tt_pop(e); break;
        case 0x88: { /* GETINFO */
            int32_t sel = tt_pop(e), res = 0;
            if (sel & 1) res |= 35; /* TrueType engine version */
            tt_push(e, res);
            break;
        }
        case 0x8A: { /* ROLL: a b c -> b c a */
            int32_t c = tt_pop(e), b = tt_pop(e), a = tt_pop(e);
            tt_push(e, b); tt_push(e, c); tt_push(e, a);
            break;
        }
        case 0x8B: { int32_t b = tt_pop(e), a = tt_pop(e); tt_push(e, a > b ? a : b); break; }
        case 0x8C: { int32_t b = tt_pop(e), a = tt_pop(e); tt_push(e, a < b ? a : b); break; }
        case 0x8D: g->scan_type = tt_pop(e); break;
        case 0x8E: { /* INSTCTRL */
            int32_t sel = tt_pop(e), val = tt_pop(e);
            if (sel == 1) g->instr_off = (val != 0);
            break;
        }
        default:
            if (op >= 0xB0 && op <= 0xB7) { /* PUSHB[n] */
                int n = (op - 0xB0) + 1;
                if (ip + (size_t)n > len) { e->error = true; break; }
                for (int i = 0; i < n; i++) tt_push(e, code[ip++]);
            } else if (op >= 0xB8 && op <= 0xBF) { /* PUSHW[n] */
                int n = (op - 0xB8) + 1;
                if (ip + (size_t)n * 2u > len) { e->error = true; break; }
                for (int i = 0; i < n; i++) { tt_push(e, tt_i16(code + ip)); ip += 2; }
            } else if (op >= 0xC0 && op <= 0xDF) { /* MDRP[abcde] */
                int p = tt_pop(e);
                tt_zone *z0 = tt_zone_of(e, g->zp0), *z1 = tt_zone_of(e, g->zp1);
                if (g->rp0 >= 0 && g->rp0 < z0->npts && p >= 0 && p < z1->npts) {
                    int32_t org_d = tt_proj(z1->org_x[p] - z0->org_x[g->rp0], z1->org_y[p] - z0->org_y[g->rp0], g->dvx, g->dvy);
                    if (g->sw_cut_in > 0 && llabs(llabs((int64_t)org_d) - g->sw_val) < g->sw_cut_in) {
                        org_d = org_d >= 0 ? g->sw_val : -g->sw_val;
                    }
                    int32_t d = (op & 0x04) ? tt_round_val(g, org_d) : org_d;
                    if (op & 0x08) {
                        if (org_d >= 0 && d < g->min_dist) d = g->min_dist;
                        else if (org_d < 0 && d > -g->min_dist) d = -g->min_dist;
                    }
                    int32_t cur_d = tt_proj(z1->cur_x[p] - z0->cur_x[g->rp0], z1->cur_y[p] - z0->cur_y[g->rp0], g->pvx, g->pvy);
                    tt_move_pt(e, g->zp1, p, d - cur_d);
                }
                g->rp1 = g->rp0; g->rp2 = p;
                if (op & 0x10) g->rp0 = p;
            } else if (op >= 0xE0) { /* MIRP[abcde] */
                int32_t ci = tt_pop(e);
                int p = tt_pop(e);
                int32_t cv = (ci >= 0 && ci < e->vm->n_cvt) ? e->vm->cvt[ci] : 0;
                tt_zone *z0 = tt_zone_of(e, g->zp0), *z1 = tt_zone_of(e, g->zp1);
                if (g->rp0 >= 0 && g->rp0 < z0->npts && p >= 0 && p < z1->npts) {
                    if (g->zp1 == 0) {
                        z1->org_x[p] = z0->org_x[g->rp0] + tt_muldiv64(cv, g->fvx, 0x4000);
                        z1->org_y[p] = z0->org_y[g->rp0] + tt_muldiv64(cv, g->fvy, 0x4000);
                        z1->cur_x[p] = z1->org_x[p]; z1->cur_y[p] = z1->org_y[p];
                    }
                    int32_t org_d = tt_proj(z1->org_x[p] - z0->org_x[g->rp0], z1->org_y[p] - z0->org_y[g->rp0], g->dvx, g->dvy);
                    if (g->auto_flip && ((org_d ^ cv) < 0)) cv = -cv;
                    int32_t d = cv;
                    if (op & 0x04) {
                        if (g->zp0 == g->zp1 && llabs((int64_t)d - org_d) > g->cvt_cut_in) d = org_d;
                        d = tt_round_val(g, d);
                    }
                    if (op & 0x08) {
                        if (org_d >= 0 && d < g->min_dist) d = g->min_dist;
                        else if (org_d < 0 && d > -g->min_dist) d = -g->min_dist;
                    }
                    int32_t cur_d = tt_proj(z1->cur_x[p] - z0->cur_x[g->rp0], z1->cur_y[p] - z0->cur_y[g->rp0], g->pvx, g->pvy);
                    tt_move_pt(e, g->zp1, p, d - cur_d);
                }
                g->rp1 = g->rp0; g->rp2 = p;
                if (op & 0x10) g->rp0 = p;
            }
            break;
        }
    }
    return !e->error;
}

pgb_ttvm *pgb_ttvm_create(const uint8_t *ttf, size_t ttf_len, uint16_t upem,
                          uint32_t fpgm_off, uint32_t fpgm_len,
                          uint32_t prep_off, uint32_t prep_len,
                          uint32_t cvt_off,  uint32_t cvt_len,
                          uint32_t maxp_off, uint32_t maxp_len) {
    if (!ttf || upem == 0 || (fpgm_len == 0 && prep_len == 0)) return NULL;
    if ((uint64_t)fpgm_off + fpgm_len > ttf_len) return NULL;
    if ((uint64_t)prep_off + prep_len > ttf_len) return NULL;
    if ((uint64_t)cvt_off + cvt_len > ttf_len) cvt_len = 0;

    int max_tw = 0, max_stor = 64, max_fdefs = 64, max_stack = 256;
    if (maxp_len >= 32 && (uint64_t)maxp_off + 32 <= ttf_len) {
        max_tw    = tt_u16(ttf + maxp_off + 16);
        max_stor  = tt_u16(ttf + maxp_off + 18);
        max_fdefs = tt_u16(ttf + maxp_off + 20);
        max_stack = tt_u16(ttf + maxp_off + 24);
    }
    if (max_tw > TT_MAX_TW) max_tw = TT_MAX_TW;
    if (max_stor < 64) max_stor = 64;
    if (max_stor > TT_MAX_STOR) max_stor = TT_MAX_STOR;
    if (max_fdefs < 64) max_fdefs = 64;
    if (max_fdefs > TT_MAX_FDEFS) max_fdefs = TT_MAX_FDEFS;
    if (max_stack < 256) max_stack = 256;
    if (max_stack > TT_MAX_STACK) max_stack = TT_MAX_STACK;

    int n_cvt = (int)(cvt_len / 2u);
    if (n_cvt > TT_MAX_CVT) n_cvt = TT_MAX_CVT;

    pgb_ttvm *vm = (pgb_ttvm *)calloc(1, sizeof(*vm));
    if (!vm) return NULL;
    pthread_mutex_init(&vm->mu, NULL);
    vm->fpgm = fpgm_len ? ttf + fpgm_off : NULL;
    vm->fpgm_len = fpgm_len;
    vm->prep = prep_len ? ttf + prep_off : NULL;
    vm->prep_len = prep_len;
    vm->upem = upem;
    vm->n_cvt = n_cvt;
    vm->max_stor = max_stor;
    vm->max_tw = max_tw;
    vm->max_stack = max_stack;
    vm->n_fdefs = max_fdefs;
    vm->cur_ppem = -1;

    vm->fdefs = (tt_fdef *)calloc((size_t)max_fdefs, sizeof(tt_fdef));
    vm->stack = (int32_t *)calloc((size_t)max_stack, sizeof(int32_t));
    vm->stor  = (int32_t *)calloc((size_t)max_stor, sizeof(int32_t));
    vm->prep_stor = (int32_t *)calloc((size_t)max_stor, sizeof(int32_t));
    if (n_cvt > 0) {
        vm->cvt_fu   = (int16_t *)malloc((size_t)n_cvt * sizeof(int16_t));
        vm->cvt      = (int32_t *)calloc((size_t)n_cvt, sizeof(int32_t));
        vm->prep_cvt = (int32_t *)calloc((size_t)n_cvt, sizeof(int32_t));
        if (!vm->cvt_fu || !vm->cvt || !vm->prep_cvt) { pgb_ttvm_free(vm); return NULL; }
        for (int i = 0; i < n_cvt; i++) vm->cvt_fu[i] = tt_i16(ttf + cvt_off + (size_t)i * 2u);
    }
    if (max_tw > 0) {
        vm->tw_org_x = (int32_t *)calloc((size_t)max_tw, sizeof(int32_t));
        vm->tw_org_y = (int32_t *)calloc((size_t)max_tw, sizeof(int32_t));
        vm->tw_cur_x = (int32_t *)calloc((size_t)max_tw, sizeof(int32_t));
        vm->tw_cur_y = (int32_t *)calloc((size_t)max_tw, sizeof(int32_t));
        vm->tw_touch = (uint8_t *)calloc((size_t)max_tw, 1);
        vm->tw_on    = (uint8_t *)calloc((size_t)max_tw, 1);
        if (!vm->tw_org_x || !vm->tw_org_y || !vm->tw_cur_x || !vm->tw_cur_y || !vm->tw_touch || !vm->tw_on) {
            pgb_ttvm_free(vm);
            return NULL;
        }
    }
    if (!vm->fdefs || !vm->stack || !vm->stor || !vm->prep_stor) {
        pgb_ttvm_free(vm);
        return NULL;
    }

    /* Execute fpgm once to register FDEFs */
    if (vm->fpgm && vm->fpgm_len > 0) {
        tt_exec e;
        memset(&e, 0, sizeof(e));
        e.vm = vm;
        tt_gs_default(&e.gs);
        e.defining = true;
        tt_run_code(&e, vm->fpgm, vm->fpgm_len);
    }
    return vm;
}

void pgb_ttvm_free(pgb_ttvm *vm) {
    if (!vm) return;
    pthread_mutex_destroy(&vm->mu);
    free(vm->cvt_fu);
    free(vm->fdefs);
    free(vm->prep_cvt);
    free(vm->prep_stor);
    free(vm->cvt);
    free(vm->stor);
    free(vm->stack);
    free(vm->tw_org_x);
    free(vm->tw_org_y);
    free(vm->tw_cur_x);
    free(vm->tw_cur_y);
    free(vm->tw_touch);
    free(vm->tw_on);
    free(vm);
}

static void tt_run_prep(pgb_ttvm *vm, int ppem) {
    vm->cur_ppem = ppem;
    vm->scale = (double)ppem * 64.0 / (double)vm->upem;
    for (int i = 0; i < vm->n_cvt; i++) {
        vm->cvt[i] = (int32_t)llround((double)vm->cvt_fu[i] * vm->scale);
    }
    memset(vm->stor, 0, (size_t)vm->max_stor * sizeof(int32_t));
    if (vm->max_tw > 0) {
        memset(vm->tw_org_x, 0, (size_t)vm->max_tw * sizeof(int32_t));
        memset(vm->tw_org_y, 0, (size_t)vm->max_tw * sizeof(int32_t));
        memset(vm->tw_cur_x, 0, (size_t)vm->max_tw * sizeof(int32_t));
        memset(vm->tw_cur_y, 0, (size_t)vm->max_tw * sizeof(int32_t));
        memset(vm->tw_touch, 0, (size_t)vm->max_tw);
        memset(vm->tw_on, 0, (size_t)vm->max_tw);
    }

    tt_exec e;
    memset(&e, 0, sizeof(e));
    e.vm = vm;
    tt_gs_default(&e.gs);
    e.z[0] = (tt_zone){ vm->tw_org_x, vm->tw_org_y, vm->tw_cur_x, vm->tw_cur_y, vm->tw_touch, vm->tw_on, vm->max_tw };
    if (vm->prep && vm->prep_len > 0) {
        vm->prep_ok = tt_run_code(&e, vm->prep, vm->prep_len);
    } else {
        vm->prep_ok = true;
    }
    if (vm->n_cvt > 0) memcpy(vm->prep_cvt, vm->cvt, (size_t)vm->n_cvt * sizeof(int32_t));
    memcpy(vm->prep_stor, vm->stor, (size_t)vm->max_stor * sizeof(int32_t));
    vm->prep_gs = e.gs;
}

bool pgb_ttvm_run_glyph(pgb_ttvm *vm, int ppem,
                        double *xs, double *ys, uint8_t *flags, int npts,
                        const uint16_t *end_pts, int ncontours,
                        double lsb_x, double adv_w,
                        const uint8_t *instr, size_t instr_len) {
    if (!vm || !xs || !ys || !flags || npts <= 0 || npts > 16384 || !instr || instr_len == 0) return false;
    if (ppem < 8) ppem = 8;
    if (ppem > 4096) ppem = 4096;
    pthread_mutex_lock(&vm->mu);
    if (vm->cur_ppem != ppem) tt_run_prep(vm, ppem);
    if (vm->prep_gs.instr_off) { pthread_mutex_unlock(&vm->mu); return false; }

    int tot = npts + 4;
    int32_t *buf = (int32_t *)malloc((size_t)tot * 4u * sizeof(int32_t));
    uint8_t *touch = (uint8_t *)calloc((size_t)tot, 1);
    uint8_t *on_c = (uint8_t *)calloc((size_t)tot, 1);
    if (!buf || !touch || !on_c) { free(buf); free(touch); free(on_c); pthread_mutex_unlock(&vm->mu); return false; }

    int32_t *ox = buf, *oy = ox + tot, *cx = oy + tot, *cy = cx + tot;
    double sc = vm->scale;
    for (int i = 0; i < npts; i++) {
        ox[i] = cx[i] = (int32_t)llround(xs[i] * sc);
        oy[i] = cy[i] = (int32_t)llround(ys[i] * sc);
        on_c[i] = flags[i] & 1u;
    }
    /* 4 phantom points: pp0 = (lsb_x, 0), pp1 = (lsb_x + adv_w, 0), pp2/pp3 = vertical */
    ox[npts + 0] = cx[npts + 0] = (int32_t)llround(lsb_x * sc);
    oy[npts + 0] = cy[npts + 0] = 0;
    ox[npts + 1] = cx[npts + 1] = (int32_t)llround((lsb_x + adv_w) * sc);
    oy[npts + 1] = cy[npts + 1] = 0;
    ox[npts + 2] = cx[npts + 2] = 0; oy[npts + 2] = cy[npts + 2] = 0;
    ox[npts + 3] = cx[npts + 3] = 0; oy[npts + 3] = cy[npts + 3] = 0;

    if (vm->n_cvt > 0) memcpy(vm->cvt, vm->prep_cvt, (size_t)vm->n_cvt * sizeof(int32_t));
    memcpy(vm->stor, vm->prep_stor, (size_t)vm->max_stor * sizeof(int32_t));

    tt_exec e;
    memset(&e, 0, sizeof(e));
    e.vm = vm;
    e.gs = vm->prep_gs;
    /* Per TrueType spec, glyph execution resets vectors, zp, rp, loop (keeps CVT/storage/cut-in/round from prep). */
    e.gs.pvx = e.gs.dvx = e.gs.fvx = 0x4000;
    e.gs.pvy = e.gs.dvy = e.gs.fvy = 0;
    e.gs.zp0 = e.gs.zp1 = e.gs.zp2 = 1;
    e.gs.rp0 = e.gs.rp1 = e.gs.rp2 = 0;
    e.gs.loop = 1;
    e.z[0] = (tt_zone){ vm->tw_org_x, vm->tw_org_y, vm->tw_cur_x, vm->tw_cur_y, vm->tw_touch, vm->tw_on, vm->max_tw };
    e.z[1] = (tt_zone){ ox, oy, cx, cy, touch, on_c, tot };
    e.end_pts = end_pts;
    e.ncontours = ncontours;

    bool ok = tt_run_code(&e, instr, instr_len);
    if (ok) {
        double inv = 1.0 / sc;
        int32_t pp0_dx = cx[npts] - ox[npts];
        for (int i = 0; i < npts; i++) {
            xs[i] = (double)(cx[i] - pp0_dx) * inv;
            ys[i] = (double)cy[i] * inv;
            flags[i] = (uint8_t)((flags[i] & ~1u) | (on_c[i] & 1u));
        }
    }
    free(buf);
    free(touch);
    free(on_c);
    pthread_mutex_unlock(&vm->mu);
    return ok;
}
