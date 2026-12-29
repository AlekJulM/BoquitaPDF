#include "pgb_internal.h"
#include "pgb_mq.h"

/* JPXDecode: JPEG 2000 Part 1 (ITU-T T.800) codestreams, bare or wrapped in JP2 boxes (ISO 32000-1 §7.4.9). */

#define JPX_MAX_SAMPLES ((uint64_t)1 << 28)
#define JPX_MAX_COMPS 32
#define JPX_MAX_RES 33

typedef struct jx_quant { uint8_t style, guard; uint16_t step[97]; } jx_quant;
typedef struct jx_coding {
    int levels, xcb, ycb, style;
    bool reversible;
    uint8_t prec[JPX_MAX_RES]; /* ppy << 4 | ppx */
} jx_coding;

/* Parameters by component; tile headers work on a copy of the main header's */
typedef struct jx_params {
    int csty, order, layers, mct;
    jx_coding cod[JPX_MAX_COMPS];
    jx_quant q[JPX_MAX_COMPS];
    uint8_t roi[JPX_MAX_COMPS];
    bool coc[JPX_MAX_COMPS], qcc[JPX_MAX_COMPS];
    struct { int r0, c0, l1, r1, c1, order; } poc[64];
    int npoc;
} jx_params;

typedef struct jx_buf { uint8_t *d; size_t len, cap; } jx_buf;

typedef struct jx_tile {
    jx_params *p;       /* NULL until its first tile-part arrives */
    jx_buf data, hdr;   /* packet data; packed packet headers (PPT) */
    bool packed;
} jx_tile;

typedef struct jx_node { int parent; int32_t value, low; bool known; } jx_node;
typedef struct jx_tree { int n; jx_node *v; } jx_tree;

typedef struct jx_seg { int passes, max_passes; size_t len; } jx_seg;
typedef struct jx_block {
    int x0, y0, w, h;   /* placement inside the tile-component buffer */
    int zero_bp, lblock, npasses, nseg, seg_cap;
    bool included;
    jx_seg *seg;
    jx_buf data;
    int add_from, add_n;                    /* segments touched by the packet being read */
    size_t *add_len;
} jx_block;

typedef struct jx_band_prec { int nw, nh; jx_block *b; jx_tree incl, msb; } jx_band_prec;
typedef struct jx_prec { jx_band_prec band[3]; int next_layer; } jx_prec;

typedef struct jx_res {
    int x0, y0, x1, y1, ppx, ppy, pw, ph;
    jx_prec *p;
} jx_res;

typedef struct jx_tcomp {
    int x0, y0, x1, y1;
    int ox0, oy0, ox1, oy1; /* the same at the resolution that is reconstructed */
    int32_t *i;         /* reversible path */
    float *f;           /* irreversible path */
    jx_res res[JPX_MAX_RES];
    jx_coding *cod;
    int maxbp[JPX_MAX_RES][3];
    float step[JPX_MAX_RES][3];
} jx_tcomp;

typedef struct jx_dec {
    int x0, y0, x1, y1, tx0, ty0, tw, th, ntx, nty, nc, nthreads;
    int reduce;             /* finest resolution levels left out, for pictures larger than they are seen */
    int want_w, want_h;     /* pixels it is seen in, or 0 */
    struct { int prec, dx, dy; bool sgn; int x0, y0, w, h; int32_t *px; } c[JPX_MAX_COMPS];
    jx_params main;
    jx_tile *tiles;
    size_t blocks;
} jx_dec;

static int ceil_div(int64_t a, int64_t b) { return (int)(a >= 0 ? (a + b - 1) / b : -((-a) / b)); }
static int ceil_sh(int64_t a, int s) { return (int)((a + ((int64_t)1 << s) - 1) >> s); }
static uint32_t be(const uint8_t *p, int n) { uint32_t v = 0; while (n--) v = (v << 8) | *p++; return v; }

static bool buf_add(jx_buf *b, const uint8_t *d, size_t n) {
    if (b->len + n > b->cap) {
        size_t cap = b->cap ? b->cap * 2 : 64;
        if (cap < b->len + n) cap = b->len + n;
        uint8_t *q = (uint8_t *)realloc(b->d, cap);
        if (!q) return false;
        b->d = q;
        b->cap = cap;
    }
    if (n) memcpy(b->d + b->len, d, n);
    b->len += n;
    return true;
}

/* ---- Marker segments (Annex A) ----------------------------------------------------------------- */
static bool read_coding(const uint8_t *p, size_t n, bool precincts, jx_coding *c) {
    if (n < 5) return false;
    c->levels = p[0];
    c->xcb = (p[1] & 15) + 2;
    c->ycb = (p[2] & 15) + 2;
    c->style = p[3];
    c->reversible = p[4] == 1;
    if (c->levels > 32 || c->xcb > 10 || c->ycb > 10 || c->xcb + c->ycb > 12) return false;
    for (int r = 0; r <= c->levels; r++) {
        c->prec[r] = 0xFF;
        if (precincts) {
            if (5u + (size_t)r >= n) return false;
            c->prec[r] = p[5 + r];
            if (r > 0 && ((c->prec[r] & 15) == 0 || (c->prec[r] >> 4) == 0)) return false;
        }
    }
    return true;
}
static void read_quant(const uint8_t *p, size_t n, jx_quant *q) {
    memset(q, 0, sizeof(*q));
    if (n < 1) return;
    q->style = p[0] & 31;
    q->guard = p[0] >> 5;
    p++;
    n--;
    if (q->style == 0) {
        for (size_t i = 0; i < 97 && i < n; i++) q->step[i] = (uint16_t)((p[i] >> 3) << 11);
    } else {
        for (size_t i = 0; i < 97 && 2 * i + 1 < n; i++) q->step[i] = (uint16_t)be(p + 2 * i, 2);
        if (q->style == 1) {
            /* Derived: one step for the LL band, the exponent drops with each level (E-5) */
            int e = q->step[0] >> 11, mant = q->step[0] & 0x7FF;
            for (int i = 1; i < 97; i++) {
                int ei = e - (i - 1) / 3;
                q->step[i] = (uint16_t)(((ei < 0 ? 0 : ei) << 11) | mant);
            }
        }
    }
}

static bool read_param_marker(jx_params *p, int nc, int marker, const uint8_t *d, size_t n) {
    size_t cs = nc < 257 ? 1 : 2;
    switch (marker) {
        case 0xFF52: { /* COD */
            if (n < 10) return false;
            jx_coding c;
            memset(&c, 0, sizeof(c));
            p->csty = d[0];
            p->order = d[1];
            p->layers = (int)be(d + 2, 2);
            p->mct = d[4];
            if (!read_coding(d + 5, n - 5, d[0] & 1, &c)) return false;
            for (int i = 0; i < nc; i++) if (!p->coc[i]) p->cod[i] = c;
            return true;
        }
        case 0xFF53: { /* COC */
            if (n < cs + 6) return false;
            uint32_t i = be(d, (int)cs);
            if (i >= (uint32_t)nc) return true;
            p->coc[i] = true;
            return read_coding(d + cs + 1, n - cs - 1, d[cs] & 1, &p->cod[i]);
        }
        case 0xFF5C: { /* QCD */
            jx_quant q;
            read_quant(d, n, &q);
            for (int i = 0; i < nc; i++) if (!p->qcc[i]) p->q[i] = q;
            return true;
        }
        case 0xFF5D: { /* QCC */
            if (n < cs + 1) return true;
            uint32_t i = be(d, (int)cs);
            if (i >= (uint32_t)nc) return true;
            p->qcc[i] = true;
            read_quant(d + cs, n - cs, &p->q[i]);
            return true;
        }
        case 0xFF5E: { /* RGN */
            if (n < cs + 2) return true;
            uint32_t i = be(d, (int)cs);
            if (i < (uint32_t)nc) p->roi[i] = d[cs + 1];
            return true;
        }
        case 0xFF5F: { /* POC */
            size_t e = 5 + 2 * cs;
            for (; n >= e && p->npoc < 64; d += e, n -= e) {
                p->poc[p->npoc].r0 = d[0];
                p->poc[p->npoc].c0 = (int)be(d + 1, (int)cs);
                p->poc[p->npoc].l1 = (int)be(d + 1 + cs, 2);
                p->poc[p->npoc].r1 = d[3 + cs];
                int c1 = (int)be(d + 4 + cs, (int)cs);
                p->poc[p->npoc].c1 = c1 == 0 ? 256 : c1;
                p->poc[p->npoc].order = d[4 + 2 * cs];
                p->npoc++;
            }
            return true;
        }
        default: return true;
    }
}

/* ---- Tag trees (B.10.2) ------------------------------------------------------------------------ */
static bool tree_init(jx_tree *t, int w, int h) {
    int lw[32], lh[32], nl = 0, n = 0;
    for (int a = w, b = h;; a = (a + 1) / 2, b = (b + 1) / 2) {
        lw[nl] = a; lh[nl++] = b;
        n += a * b;
        if (a * b <= 1) break;
    }
    t->n = n;
    t->v = (jx_node *)calloc((size_t)n + 1u, sizeof(jx_node));
    if (!t->v) return false;
    int base = 0;
    for (int l = 0; l < nl; l++) {
        int up = base + lw[l] * lh[l];
        for (int y = 0; y < lh[l]; y++) {
            for (int x = 0; x < lw[l]; x++) {
                t->v[base + y * lw[l] + x].parent = l + 1 < nl ? up + (y / 2) * lw[l + 1] + x / 2 : -1;
            }
        }
        base = up;
    }
    return true;
}

typedef struct jx_bio { const uint8_t *p, *end; uint32_t cur; int left; bool ff, over; } jx_bio;
static int bio_bit(jx_bio *b) {
    if (b->left == 0) {
        if (b->p >= b->end) { b->over = true; return 0; }
        b->cur = *b->p++;
        b->left = b->ff ? 7 : 8;
        b->ff = b->cur == 0xFF;
    }
    return (int)(b->cur >> --b->left) & 1;
}
static int bio_bits(jx_bio *b, int n) { int v = 0; while (n-- > 0) v = (v << 1) | bio_bit(b); return v; }

/* True when the leaf's value is known to be below `limit` */
static bool tree_below(jx_tree *t, jx_bio *b, int leaf, int limit) {
    int path[32], n = 0;
    for (int i = leaf; i >= 0 && n < 32; i = t->v[i].parent) path[n++] = i;
    int32_t low = 0;
    while (n-- > 0) {
        jx_node *v = &t->v[path[n]];
        if (v->low < low) v->low = low;
        while (!v->known && v->low < limit && !b->over) {
            if (bio_bit(b)) v->known = true;
            else v->low++;
        }
        low = v->low;
    }
    return t->v[leaf].known && t->v[leaf].low < limit;
}

/* ---- Tier-1: code-block bit planes (Annex D) --------------------------------------------------- */
enum { F_W = 1, F_E = 2, F_N = 4, F_S = 8, F_NW = 16, F_NE = 32, F_SW = 64, F_SE = 128,
       F_NEGW = 256, F_NEGE = 512, F_NEGN = 1024, F_NEGS = 2048, F_SIG = 4096, F_VISIT = 8192, F_REF = 16384, F_NEG = 32768 };
static uint8_t g_zc[3][256];     /* orientation class: LL/LH, HL, HH */
static uint8_t g_sc[256];        /* (W E N S significance | their signs << 4): context | flip << 7 */
static pthread_once_t g_t1_once = PTHREAD_ONCE_INIT;

static void t1_build(void) {
    for (int f = 0; f < 256; f++) {
        int h = !!(f & F_W) + !!(f & F_E), v = !!(f & F_N) + !!(f & F_S);
        int d = !!(f & F_NW) + !!(f & F_NE) + !!(f & F_SW) + !!(f & F_SE);
        for (int o = 0; o < 2; o++) {
            int a = o ? v : h, b = o ? h : v;
            g_zc[o][f] = (uint8_t)(a == 2 ? 8 : a == 1 ? (b ? 7 : d ? 6 : 5) : b == 2 ? 4 : b == 1 ? 3 : d >= 2 ? 2 : d);
        }
        int hv = h + v;
        g_zc[2][f] = (uint8_t)(d >= 3 ? 8 : d == 2 ? (hv ? 7 : 6) : d == 1 ? (hv >= 2 ? 5 : 3 + hv) : hv >= 2 ? 2 : hv);
        int c[4];
        for (int i = 0; i < 4; i++) c[i] = (f >> i) & 1 ? ((f >> (4 + i)) & 1 ? -1 : 1) : 0;
        int H = c[0] + c[1], V = c[2] + c[3];
        H = H > 0 ? 1 : H < 0 ? -1 : 0;
        V = V > 0 ? 1 : V < 0 ? -1 : 0;
        int flip = H < 0 || (H == 0 && V < 0);
        if (flip) { H = -H; V = -V; }
        g_sc[f] = (uint8_t)((H == 0 ? (V ? 10 : 9) : 12 + V) | (flip << 7));
    }
}

typedef struct jx_t1 {
    int w, h, fs;       /* fs: stride of the flags, which keep a one-sample border */
    /* xcb+ycb <= 12, xcb,ycb <= 10. The largest *padded*
     * block has dimensions (1024+2) by (4+2), or the transpose. */
    uint16_t f[6 * 1026];
    uint32_t v[4096];   /* magnitude in half units, at the centre of the interval known so far */
    pgb_mq mq;
    pgb_mq_cx cx[19];
    const uint8_t *rp, *rend;
    uint32_t rcur;
    int rleft;
    bool rff, raw;
} jx_t1;

static void t1_reset(jx_t1 *t) {
    memset(t->cx, 0, sizeof(t->cx));
    t->cx[0] = 4 << 1;
    t->cx[17] = 3 << 1;
    t->cx[18] = 46 << 1;
}
static int t1_raw(jx_t1 *t) {
    if (t->rleft == 0) {
        t->rcur = t->rp < t->rend ? *t->rp++ : 0xFF;
        t->rleft = t->rff ? 7 : 8;
        t->rff = t->rcur == 0xFF;
    }
    return (int)(t->rcur >> --t->rleft) & 1;
}
static inline void t1_set_sig(jx_t1 *t, uint16_t *f, int neg) {
    int s = t->fs;
    f[-1] |= (uint16_t)(F_E | (neg ? F_NEGE : 0));
    f[1] |= (uint16_t)(F_W | (neg ? F_NEGW : 0));
    f[-s] |= (uint16_t)(F_S | (neg ? F_NEGS : 0));
    f[s] |= (uint16_t)(F_N | (neg ? F_NEGN : 0));
    f[-s - 1] |= F_SE;
    f[-s + 1] |= F_SW;
    f[s - 1] |= F_NE;
    f[s + 1] |= F_NW;
    *f |= (uint16_t)(F_SIG | (neg ? F_NEG : 0));
}
static inline int t1_sign(jx_t1 *t, uint32_t f) {
    uint8_t k = g_sc[(f & 15u) | ((f >> 4) & 0xF0u)];
    return pgb_mq_decode(&t->mq, &t->cx[k & 31]) ^ (k >> 7);
}
#define VCAUSAL(f, y) ((vc && ((y) & 3) == 3) ? (f) & ~(uint32_t)(F_S | F_SW | F_SE | F_NEGS) : (f))

static void t1_sigprop(jx_t1 *t, int bp, const uint8_t *zc, bool vc) {
    for (int y0 = 0; y0 < t->h; y0 += 4) {
        for (int x = 0; x < t->w; x++) {
            for (int y = y0; y < y0 + 4 && y < t->h; y++) {
                uint16_t *p = &t->f[(y + 1) * t->fs + x + 1];
                uint32_t f = VCAUSAL(*p, y);
                if ((f & F_SIG) || !(f & 0xFF)) continue;
                int bit = t->raw ? t1_raw(t) : pgb_mq_decode(&t->mq, &t->cx[zc[f & 0xFF]]);
                if (bit) {
                    t1_set_sig(t, p, t->raw ? t1_raw(t) : t1_sign(t, f));
                    t->v[y * t->w + x] = 3u << bp;
                }
                *p |= F_VISIT;
            }
        }
    }
}
static void t1_magref(jx_t1 *t, int bp, bool vc) {
    for (int y0 = 0; y0 < t->h; y0 += 4) {
        for (int x = 0; x < t->w; x++) {
            for (int y = y0; y < y0 + 4 && y < t->h; y++) {
                uint16_t *p = &t->f[(y + 1) * t->fs + x + 1];
                if ((*p & (F_SIG | F_VISIT)) != F_SIG) continue;
                uint32_t f = VCAUSAL(*p, y);
                int bit = t->raw ? t1_raw(t) : pgb_mq_decode(&t->mq, &t->cx[(f & F_REF) ? 16 : (f & 0xFF) ? 15 : 14]);
                if (bit) t->v[y * t->w + x] += 1u << bp;
                else t->v[y * t->w + x] -= 1u << bp;
                *p |= F_REF;
            }
        }
    }
}
static void t1_cleanup(jx_t1 *t, int bp, const uint8_t *zc, bool vc) {
    for (int y0 = 0; y0 < t->h; y0 += 4) {
        for (int x = 0; x < t->w; x++) {
            uint16_t *c = &t->f[(y0 + 1) * t->fs + x + 1];
            int y = y0;
            bool forced = false;
            if (y0 + 4 <= t->h) {
                uint32_t any = c[0] | c[t->fs] | c[2 * t->fs] | VCAUSAL(c[3 * t->fs], 3u);
                if (!(any & (0xFF | F_SIG | F_VISIT))) {
                    if (!pgb_mq_decode(&t->mq, &t->cx[17])) continue;
                    int r = pgb_mq_decode(&t->mq, &t->cx[18]) << 1;
                    r |= pgb_mq_decode(&t->mq, &t->cx[18]);
                    y += r;
                    forced = true;
                }
            }
            for (; y < y0 + 4 && y < t->h; y++) {
                uint16_t *p = &t->f[(y + 1) * t->fs + x + 1];
                if (!(*p & (F_SIG | F_VISIT))) {
                    uint32_t f = VCAUSAL(*p, y);
                    if (forced || pgb_mq_decode(&t->mq, &t->cx[zc[f & 0xFF]])) {
                        t1_set_sig(t, p, t1_sign(t, f));
                        t->v[y * t->w + x] = 3u << bp;
                    }
                }
                forced = false;
            }
        }
    }
    for (int y = 1; y <= t->h; y++) {
        for (int x = 1; x <= t->w; x++) t->f[y * t->fs + x] &= (uint16_t)~F_VISIT;
    }
}

static void t1_block(jx_t1 *t, const jx_block *b, int style, int maxbp, int orient) {
    t->w = b->w;
    t->h = b->h;
    t->fs = b->w + 2;
    memset(t->f, 0, sizeof(uint16_t) * (size_t)t->fs * (size_t)(b->h + 2));
    memset(t->v, 0, sizeof(uint32_t) * (size_t)b->w * (size_t)b->h);
    int bp = maxbp - b->zero_bp - 1;
    if (bp < 0 || bp > 29) return;
    const uint8_t *zc = g_zc[orient == 3 ? 2 : orient == 1 ? 1 : 0], *d = b->data.d;
    bool vc = style & 8;
    int type = 2, pass = 0;
    t1_reset(t);
    for (int s = 0; s < b->nseg && bp >= 0; s++) {
        const jx_seg *sg = &b->seg[s];
        t->raw = (style & 1) && pass >= 10 && type != 2;
        if (t->raw) {
            t->rp = d;
            t->rend = d + sg->len;
            t->rleft = 0;
            t->rff = false;
        } else {
            pgb_mq_init(&t->mq, d, sg->len);
        }
        for (int k = 0; k < sg->passes && bp >= 0; k++, pass++) {
            if (type == 0) t1_sigprop(t, bp, zc, vc);
            else if (type == 1) t1_magref(t, bp, vc);
            else {
                t1_cleanup(t, bp, zc, vc);
                if (style & 32) for (int i = 0; i < 4; i++) pgb_mq_decode(&t->mq, &t->cx[18]);
            }
            if (style & 2) t1_reset(t);
            if (++type == 3) { type = 0; bp--; }
        }
        d += sg->len;
    }
}

/* ---- Inverse wavelet (Annex F) ----------------------------------------------------------------- */
#define WPAD 4
static void extend_i(int32_t *a, int i0, int i1) {
    for (int k = 1; k <= WPAD; k++) {
        int p = 2 * (i1 - i0 - 1), l = k % p, r = (i1 - i0 - 1 + k) % p;
        a[i0 - k] = a[i0 + (l > p / 2 ? p - l : l)];
        a[i1 - 1 + k] = a[i0 + (r > p / 2 ? p - r : r)];
    }
}
static void inv53(int32_t *a, int i0, int i1) {
    if (i1 - i0 == 1) { if (i0 & 1) a[i0] /= 2; return; }
    extend_i(a, i0, i1);
    for (int i = (i0 & ~1); i < i1 + 1; i += 2) a[i] -= (a[i - 1] + a[i + 1] + 2) >> 2;
    for (int i = (i0 - 1) | 1; i < i1; i += 2) a[i] += (a[i - 1] + a[i + 1]) >> 1;
}

/* Columns are lifted eight at a time so the inner loops vectorise */
#define VL 8
typedef float jx_row[VL];
static void lift(jx_row *a, int from, int to, float k) {
    for (int i = from; i < to; i += 2) {
        for (int c = 0; c < VL; c++) a[i][c] -= k * (a[i - 1][c] + a[i + 1][c]);
    }
}
static void inv97(jx_row *a, int i0, int i1) {
    int n = i1 - i0;
    if (n == 1) { if (i0 & 1) for (int c = 0; c < VL; c++) a[i0][c] *= 0.5f; return; }
    for (int i = i0; i < i1; i++) {
        float k = (i & 1) ? 1.0f / 1.230174104914001f : 1.230174104914001f;
        for (int c = 0; c < VL; c++) a[i][c] *= k;
    }
    for (int k = 1; k <= WPAD; k++) {
        int p = 2 * (n - 1), l = k % p, r = (n - 1 + k) % p;
        memcpy(a[i0 - k], a[i0 + (l > p / 2 ? p - l : l)], sizeof(jx_row));
        memcpy(a[i1 - 1 + k], a[i0 + (r > p / 2 ? p - r : r)], sizeof(jx_row));
    }
    int e = (i0 - 3) + ((i0 - 3) & 1), o = (i0 - 2) | 1;
    lift(a, e, i1 + 3, 0.443506852043971f);
    lift(a, o, i1 + 2, 0.882911075530934f);
    lift(a, i0 & ~1, i1 + 1, -0.052980118572961f);
    lift(a, (i0 - 1) | 1, i1, -1.586134342059924f);
}

typedef struct jx_dwt { jx_tcomp *tc; int stride, r; bool vert; } jx_dwt;

static void dwt_task(int idx, int wid, void *v) {
    (void)wid;
    jx_dwt *j = (jx_dwt *)v;
    const jx_res *R = &j->tc->res[j->r], *L = &j->tc->res[j->r - 1];
    int w = R->x1 - R->x0, h = R->y1 - R->y0;
    int n = j->vert ? h : w, cross = j->vert ? w : h;
    int i0 = (j->vert ? R->y0 : R->x0) & 1, nl = j->vert ? L->y1 - L->y0 : L->x1 - L->x0;
    ptrdiff_t along = j->vert ? j->stride : 1, side = j->vert ? 1 : j->stride;
    int from = idx * 64, to = from + 64 < cross ? from + 64 : cross;
    if (j->tc->i) {
        int32_t *buf = (int32_t *)malloc(sizeof(int32_t) * (size_t)(n + 4 * WPAD));
        if (!buf) return;
        int32_t *a = buf + 2 * WPAD - i0;
        for (int c = from; c < to; c++) {
            int32_t *p = j->tc->i + c * side;
            /* Low samples sit on even positions, high ones on odd positions */
            for (int k = 0, i = i0 + (i0 & 1); k < nl; k++, i += 2) a[i] = p[k * along];
            for (int k = 0, i = i0 + !(i0 & 1); k < n - nl; k++, i += 2) a[i] = p[(nl + k) * along];
            inv53(a, i0, i0 + n);
            for (int k = 0; k < n; k++) p[k * along] = a[i0 + k];
        }
        free(buf);
        return;
    }
    jx_row *buf = (jx_row *)malloc(sizeof(jx_row) * (size_t)(n + 4 * WPAD));
    if (!buf) return;
    jx_row *a = buf + 2 * WPAD - i0;
    for (int c = from; c < to; c += VL) {
        int m = to - c < VL ? to - c : VL;
        float *p = j->tc->f + c * side;
        for (int k = 0; k < n; k++) {
            int i = k < nl ? i0 + (i0 & 1) + 2 * k : i0 + !(i0 & 1) + 2 * (k - nl);
            for (int q = 0; q < VL; q++) a[i][q] = q < m ? p[k * along + q * side] : 0.0f;
        }
        inv97(a, i0, i0 + n);
        for (int k = 0; k < n; k++) for (int q = 0; q < m; q++) p[k * along + q * side] = a[i0 + k][q];
    }
    free(buf);
}

/* The same step of every component of a tile */
typedef struct jx_dwt_set { jx_dwt j[JPX_MAX_COMPS]; int first[JPX_MAX_COMPS], n, tasks; } jx_dwt_set;

static void dwt_set_task(int idx, int wid, void *v) {
    jx_dwt_set *s = (jx_dwt_set *)v;
    int k = s->n - 1;
    while (s->first[k] > idx) k--;
    dwt_task(idx - s->first[k], wid, &s->j[k]);
}

/* ---- Tiles ------------------------------------------------------------------------------------- */
typedef struct jx_job { jx_tcomp *tc; const jx_block *b; int res, band, orient, roi; } jx_job;
typedef struct jx_t1_ctx { jx_job *jobs; int n; atomic_int cursor; } jx_t1_ctx;

static void t1_task(int idx, int wid, void *v) {
    (void)idx; (void)wid;
    jx_t1_ctx *c = (jx_t1_ctx *)v;
    jx_t1 scratch, *t = &scratch;
    for (;;) {
        int k = atomic_fetch_add_explicit(&c->cursor, 1, memory_order_relaxed);
        if (k >= c->n) break;
        const jx_job *j = &c->jobs[k];
        const jx_block *b = j->b;
        jx_tcomp *tc = j->tc;
        t1_block(t, b, tc->cod->style, tc->maxbp[j->res][j->band], j->orient);
        size_t stride = (size_t)(tc->ox1 - tc->ox0);
        float step = tc->step[j->res][j->band] * 0.5f;
        for (int y = 0; y < b->h; y++) {
            size_t o = (size_t)(b->y0 + y) * stride + (size_t)b->x0;
            for (int x = 0; x < b->w; x++) {
                uint32_t m = t->v[y * b->w + x];
                if (j->roi && j->roi < 31 && (m >> 1) >= (1u << j->roi)) m >>= j->roi;
                bool neg = t->f[(y + 1) * t->fs + x + 1] & F_NEG;
                if (tc->i) tc->i[o + (size_t)x] = neg ? -(int32_t)(m >> 1) : (int32_t)(m >> 1);
                else tc->f[o + (size_t)x] = neg ? -(float)m * step : (float)m * step;
            }
        }
    }
}

static void tcomp_free(jx_tcomp *tc) {
    free(tc->i);
    free(tc->f);
    for (int r = 0; tc->cod && r <= tc->cod->levels; r++) {
        jx_res *R = &tc->res[r];
        for (int64_t k = 0; R->p && k < (int64_t)R->pw * R->ph; k++) {
            for (int b = 0; b < 3; b++) {
                jx_band_prec *bp = &R->p[k].band[b];
                for (int i = 0; bp->b && i < bp->nw * bp->nh; i++) {
                    free(bp->b[i].seg);
                    free(bp->b[i].data.d);
                    free(bp->b[i].add_len);
                }
                free(bp->b);
                free(bp->incl.v);
                free(bp->msb.v);
            }
        }
        free(R->p);
    }
}

static bool tcomp_init(jx_dec *d, jx_params *p, int c, jx_tcomp *tc, int tx0, int ty0, int tx1, int ty1) {
    jx_coding *cod = tc->cod = &p->cod[c];
    const jx_quant *q = &p->q[c];
    int dx = d->c[c].dx, dy = d->c[c].dy, L = cod->levels;
    tc->x0 = ceil_div(tx0, dx); tc->x1 = ceil_div(tx1, dx);
    tc->y0 = ceil_div(ty0, dy); tc->y1 = ceil_div(ty1, dy);
    if (L < d->reduce) return false;
    /* Output extent: the highest resolution that is reconstructed */
    tc->ox0 = ceil_sh(tc->x0, d->reduce); tc->ox1 = ceil_sh(tc->x1, d->reduce);
    tc->oy0 = ceil_sh(tc->y0, d->reduce); tc->oy1 = ceil_sh(tc->y1, d->reduce);
    size_t area = (size_t)(tc->ox1 - tc->ox0) * (size_t)(tc->oy1 - tc->oy0);
    if (cod->reversible) tc->i = (int32_t *)calloc(area + 1u, 4);
    else tc->f = (float *)calloc(area + 1u, 4);
    if (!tc->i && !tc->f) return false;
    for (int r = 0; r <= L; r++) {
        jx_res *R = &tc->res[r];
        R->x0 = ceil_sh(tc->x0, L - r); R->x1 = ceil_sh(tc->x1, L - r);
        R->y0 = ceil_sh(tc->y0, L - r); R->y1 = ceil_sh(tc->y1, L - r);
        R->ppx = cod->prec[r] & 15;
        R->ppy = cod->prec[r] >> 4;
        R->pw = R->x1 > R->x0 ? ceil_sh(R->x1, R->ppx) - (R->x0 >> R->ppx) : 0;
        R->ph = R->y1 > R->y0 ? ceil_sh(R->y1, R->ppy) - (R->y0 >> R->ppy) : 0;
        if (R->pw == 0 || R->ph == 0) R->pw = R->ph = 0;
        d->blocks += (size_t)R->pw * (size_t)R->ph;
        if (d->blocks > (1u << 23)) return false;
        R->p = (jx_prec *)calloc((size_t)R->pw * (size_t)R->ph + 1u, sizeof(jx_prec));
        if (!R->p) return false;
        int nb = r ? L - r + 1 : L;
        for (int b = 0; b < (r ? 3 : 1); b++) {
            int orient = r ? b + 1 : 0, xo = orient & 1, yo = orient >> 1;
            int64_t half = nb > 0 ? (int64_t)1 << (nb - 1) : 0;
            int bx0 = ceil_sh(tc->x0 - half * xo, nb), bx1 = ceil_sh(tc->x1 - half * xo, nb);
            int by0 = ceil_sh(tc->y0 - half * yo, nb), by1 = ceil_sh(tc->y1 - half * yo, nb);
            int ox = xo ? tc->res[r - 1].x1 - tc->res[r - 1].x0 : 0, oy = yo ? tc->res[r - 1].y1 - tc->res[r - 1].y0 : 0;
            uint16_t st = q->step[r ? 3 * (r - 1) + b + 1 : 0];
            int e = st >> 11, gain = orient == 0 ? 0 : orient == 3 ? 2 : 1;
            tc->maxbp[r][b] = q->guard + e - 1 + p->roi[c];
            tc->step[r][b] = ldexpf(1.0f + (float)(st & 0x7FF) / 2048.0f, d->c[c].prec + gain - e);
            int sx = r ? R->ppx - 1 : R->ppx, sy = r ? R->ppy - 1 : R->ppy;
            int cw = cod->xcb < sx ? cod->xcb : sx, ch = cod->ycb < sy ? cod->ycb : sy;
            for (int py = 0; py < R->ph; py++) {
                for (int px = 0; px < R->pw; px++) {
                    int64_t gx = ((int64_t)(R->x0 >> R->ppx) + px) << sx, gy = ((int64_t)(R->y0 >> R->ppy) + py) << sy;
                    int x0 = gx > bx0 ? (int)gx : bx0, x1 = gx + ((int64_t)1 << sx) < bx1 ? (int)(gx + ((int64_t)1 << sx)) : bx1;
                    int y0 = gy > by0 ? (int)gy : by0, y1 = gy + ((int64_t)1 << sy) < by1 ? (int)(gy + ((int64_t)1 << sy)) : by1;
                    if (x0 >= x1 || y0 >= y1) continue;
                    jx_band_prec *bp = &R->p[py * R->pw + px].band[b];
                    int cx0 = x0 >> cw, cy0 = y0 >> ch;
                    int nw = ceil_sh(x1, cw) - cx0, nh = ceil_sh(y1, ch) - cy0;
                    d->blocks += (size_t)nw * (size_t)nh;
                    if (d->blocks > (1u << 23)) return false;
                    bp->b = (jx_block *)calloc((size_t)nw * (size_t)nh, sizeof(jx_block));
                    if (!bp->b) return false;
                    bp->nw = nw;
                    bp->nh = nh;
                    if (!tree_init(&bp->incl, nw, nh) || !tree_init(&bp->msb, nw, nh)) return false;
                    for (int j = 0; j < nh; j++) {
                        for (int i = 0; i < nw; i++) {
                            jx_block *k = &bp->b[j * nw + i];
                            int kx0 = (cx0 + i) << cw, ky0 = (cy0 + j) << ch, kx1 = kx0 + (1 << cw), ky1 = ky0 + (1 << ch);
                            if (kx0 < x0) kx0 = x0;
                            if (ky0 < y0) ky0 = y0;
                            if (kx1 > x1) kx1 = x1;
                            if (ky1 > y1) ky1 = y1;
                            k->x0 = kx0 - bx0 + ox;
                            k->y0 = ky0 - by0 + oy;
                            k->w = kx1 - kx0;
                            k->h = ky1 - ky0;
                            k->lblock = 3;
                        }
                    }
                }
            }
        }
    }
    return true;
}

static int log2_floor(int n) { int l = 0; while (n > 1) { n >>= 1; l++; } return l; }

/* Reads one packet (B.9, B.10). Returns false when the data ends or stops making sense. */
static bool read_packet(jx_tcomp *tc, jx_prec *pr, int nbands, int layer, int csty, const uint8_t **pp, const uint8_t *end,
                        const uint8_t **hp, const uint8_t *hend) {
    const uint8_t *p = *pp;
    if (end - p >= 6 && p[0] == 0xFF && p[1] == 0x91) p += 6; /* SOP */
    const uint8_t *h = *hp ? *hp : p, *he = *hp ? hend : end;
    if (h >= he) return false;
    int style = tc->cod->style;
    jx_bio b = { h, he, 0, 0, false, false };
    bool nonempty = bio_bit(&b);
    for (int bi = 0; nonempty && bi < nbands; bi++) {
        jx_band_prec *bp = &pr->band[bi];
        for (int i = 0; i < bp->nw * bp->nh; i++) {
            jx_block *k = &bp->b[i];
            k->add_n = 0;
            if (b.over) return false;
            if (!(k->included ? bio_bit(&b) != 0 : tree_below(&bp->incl, &b, i, layer + 1))) continue;
            if (!k->included) {
                int z = 1;
                while (!tree_below(&bp->msb, &b, i, z)) if (b.over || ++z > 80) return false;
                k->zero_bp = z - 1;
                k->included = true;
            }
            int np = 1;
            if (bio_bit(&b)) {
                np = 2;
                if (bio_bit(&b)) {
                    np = 3 + bio_bits(&b, 2);
                    if (np == 6) {
                        np = 6 + bio_bits(&b, 5);
                        if (np == 37) np = 37 + bio_bits(&b, 7);
                    }
                }
            }
            while (bio_bit(&b)) if (b.over || ++k->lblock > 40) return false;
            k->add_from = -1;
            while (np > 0) {
                jx_seg *s = k->nseg ? &k->seg[k->nseg - 1] : NULL;
                if (!s || s->passes >= s->max_passes) {
                    if (k->nseg == k->seg_cap) {
                        int cap = k->seg_cap ? k->seg_cap * 2 : 1;
                        jx_seg *ns = (jx_seg *)realloc(k->seg, (size_t)cap * sizeof(jx_seg));
                        if (!ns) return false;
                        k->seg = ns;
                        size_t *na = (size_t *)realloc(k->add_len, (size_t)cap * sizeof(size_t));
                        if (!na) return false;
                        k->add_len = na;
                        k->seg_cap = cap;
                    }
                    s = &k->seg[k->nseg++];
                    s->passes = 0;
                    s->len = 0;
                    /* Codeword segments: one per pass, or the raw/arithmetic alternation, or a single one */
                    if (style & 4) s->max_passes = 1;
                    else if (style & 1) s->max_passes = k->npasses < 10 ? 10 : ((k->npasses - 10) % 3 == 0 ? 2 : 1);
                    else s->max_passes = 1 << 20;
                }
                int take = s->max_passes - s->passes < np ? s->max_passes - s->passes : np;
                int nbits = k->lblock + log2_floor(take);
                if (nbits > 31) return false;
                if (k->add_from < 0) k->add_from = k->nseg - 1;
                k->add_len[k->add_n++] = (size_t)(uint32_t)bio_bits(&b, nbits);
                s->passes += take;
                k->npasses += take;
                np -= take;
            }
        }
    }
    if (b.over) return false;
    h = b.p;
    if (b.ff && b.left == 0 && h < he) h++; /* a stuffed byte always follows 0xFF */
    if ((csty & 4) || (he - h >= 2 && h[0] == 0xFF && h[1] == 0x92)) {
        if (he - h >= 2 && h[0] == 0xFF && h[1] == 0x92) h += 2; /* EPH */
    }
    if (*hp) *hp = h;
    else p = h;
    bool ok = true;
    for (int bi = 0; nonempty && ok && bi < nbands; bi++) {
        jx_band_prec *bp = &pr->band[bi];
        for (int i = 0; ok && i < bp->nw * bp->nh; i++) {
            jx_block *k = &bp->b[i];
            for (int s = 0; ok && s < k->add_n; s++) {
                size_t n = k->add_len[s];
                if (n > (size_t)(end - p)) { n = (size_t)(end - p); ok = false; }
                if (!buf_add(&k->data, p, n)) return false;
                k->seg[k->add_from + s].len += n;
                p += n;
            }
            k->add_n = 0;
        }
    }
    *pp = p;
    return ok;
}

typedef struct jx_iter {
    jx_dec *d;
    jx_params *p;
    jx_tcomp *tc;
    int tx0, ty0, tx1, ty1;
    const uint8_t *data, *end, *hdr, *hend;
} jx_iter;

static bool packet_at(jx_iter *it, int c, int r, int k, int l) {
    jx_tcomp *tc = &it->tc[c];
    jx_res *R = &tc->res[r];
    if (k >= R->pw * R->ph || R->p[k].next_layer != l) return true;
    R->p[k].next_layer++;
    return read_packet(tc, &R->p[k], r ? 3 : 1, l, it->p->csty, &it->data, it->end, &it->hdr, it->hend);
}

/* Precinct of component c, resolution r whose corner is at (x, y) of the reference grid, or -1 (B.12.1.3) */
static int precinct_at(jx_iter *it, int c, int r, int64_t x, int64_t y) {
    jx_tcomp *tc = &it->tc[c];
    jx_res *R = &tc->res[r];
    if (R->pw == 0) return -1;
    int s = tc->cod->levels - r;
    int64_t dx = it->d->c[c].dx, dy = it->d->c[c].dy;
    int64_t sx = dx << (R->ppx + s), sy = dy << (R->ppy + s);
    if (!(y % sy == 0 || (y == it->ty0 && (((int64_t)R->y0 << s) & (((int64_t)1 << (R->ppy + s)) - 1))))) return -1;
    if (!(x % sx == 0 || (x == it->tx0 && (((int64_t)R->x0 << s) & (((int64_t)1 << (R->ppx + s)) - 1))))) return -1;
    int px = (ceil_div(x, dx << s) >> R->ppx) - (R->x0 >> R->ppx);
    int py = (ceil_div(y, dy << s) >> R->ppy) - (R->y0 >> R->ppy);
    if (px < 0 || py < 0 || px >= R->pw || py >= R->ph) return -1;
    return py * R->pw + px;
}

static bool run_progression(jx_iter *it, int order, int r0, int r1, int c0, int c1, int l1) {
    int maxr = 0;
    if (c1 > it->d->nc) c1 = it->d->nc;
    for (int c = c0; c < c1; c++) if (it->tc[c].cod->levels + 1 > maxr) maxr = it->tc[c].cod->levels + 1;
    if (r1 > maxr) r1 = maxr;
    if (l1 > it->p->layers) l1 = it->p->layers;
    if (order == 0) {
        for (int l = 0; l < l1; l++) for (int r = r0; r < r1; r++) for (int c = c0; c < c1; c++) {
            if (r > it->tc[c].cod->levels) continue;
            int n = it->tc[c].res[r].pw * it->tc[c].res[r].ph;
            for (int k = 0; k < n; k++) if (!packet_at(it, c, r, k, l)) return false;
        }
        return true;
    }
    if (order == 1) {
        for (int r = r0; r < r1; r++) for (int l = 0; l < l1; l++) for (int c = c0; c < c1; c++) {
            if (r > it->tc[c].cod->levels) continue;
            int n = it->tc[c].res[r].pw * it->tc[c].res[r].ph;
            for (int k = 0; k < n; k++) if (!packet_at(it, c, r, k, l)) return false;
        }
        return true;
    }
    /* Position-based orders walk the reference grid at the finest precinct spacing in play */
    int ro0 = order == 2 ? r0 : 0, ro1 = order == 2 ? r1 : 1;   /* outer loop over resolutions (RPCL) */
    int co0 = order == 4 ? c0 : 0, co1 = order == 4 ? c1 : 1;   /* outer loop over components (CPRL) */
    for (int ro = ro0; ro < ro1; ro++) for (int co = co0; co < co1; co++) {
        int64_t sx = INT64_MAX, sy = INT64_MAX;
        int ca = order == 4 ? co : c0, cb = order == 4 ? co + 1 : c1;
        for (int c = ca; c < cb; c++) {
            int L = it->tc[c].cod->levels;
            int ra = order == 2 ? ro : r0, rb = order == 2 ? ro + 1 : r1;
            for (int r = ra; r < rb && r <= L; r++) {
                int64_t a = (int64_t)it->d->c[c].dx << (it->tc[c].res[r].ppx + L - r);
                int64_t b = (int64_t)it->d->c[c].dy << (it->tc[c].res[r].ppy + L - r);
                if (a < sx) sx = a;
                if (b < sy) sy = b;
            }
        }
        if (sx == INT64_MAX) continue;
        for (int64_t y = it->ty0; y < it->ty1; y += sy - y % sy) for (int64_t x = it->tx0; x < it->tx1; x += sx - x % sx) {
            for (int c = ca; c < cb; c++) {
                int L = it->tc[c].cod->levels;
                int ra = order == 2 ? ro : r0, rb = order == 2 ? ro + 1 : r1;
                for (int r = ra; r < rb && r <= L; r++) {
                    int k = precinct_at(it, c, r, x, y);
                    for (int l = 0; k >= 0 && l < l1; l++) if (!packet_at(it, c, r, k, l)) return false;
                }
            }
        }
    }
    return true;
}

/* The last steps of a tile, 32 rows at a time: the component transform, then to whole numbers within their range */
typedef struct jx_end { jx_dec *d; jx_tcomp *tc; bool mct; int rows; } jx_end;

static void tile_end_task(int idx, int wid, void *v) {
    (void)wid;
    const jx_end *e = (const jx_end *)v;
    const jx_dec *d = e->d;
    jx_tcomp *tc = e->tc;
    const int from = idx * 32, to = PGB_MIN(from + 32, e->rows);
    if (e->mct && from < tc[0].oy1 - tc[0].oy0) {
        const size_t w = (size_t)(tc[0].ox1 - tc[0].ox0), n = w * (size_t)(PGB_MIN(to, tc[0].oy1 - tc[0].oy0) - from), o = w * (size_t)from;
        if (tc[0].i) {
            int32_t *restrict p0 = tc[0].i + o, *restrict p1 = tc[1].i + o, *restrict p2 = tc[2].i + o;
            for (size_t i = 0; i < n; i++) {
                const int32_t y = p0[i], u = p1[i], w3 = p2[i], g = y - ((u + w3) >> 2);
                p0[i] = w3 + g;
                p1[i] = g;
                p2[i] = u + g;
            }
        } else {
            float *restrict p0 = tc[0].f + o, *restrict p1 = tc[1].f + o, *restrict p2 = tc[2].f + o;
            for (size_t i = 0; i < n; i++) {
                const float y = p0[i], u = p1[i], w3 = p2[i];
                p0[i] = y + 1.402f * w3;
                p1[i] = y - 0.344136f * u - 0.714136f * w3;
                p2[i] = y + 1.772f * u;
            }
        }
    }
    for (int c = 0; c < d->nc; c++) {
        const int w = tc[c].ox1 - tc[c].ox0, prec = d->c[c].prec, last = PGB_MIN(to, tc[c].oy1 - tc[c].oy0);
        const int32_t shift = d->c[c].sgn ? 0 : (int32_t)1 << (prec - 1);
        const int32_t lo = d->c[c].sgn ? -((int32_t)1 << (prec - 1)) : 0, hi = lo + (int32_t)(((int64_t)1 << prec) - 1);
        for (int y = from; y < last; y++) {
            const size_t at = (size_t)(tc[c].oy0 + y - d->c[c].y0) * (size_t)d->c[c].w + (tc[c].ox0 - d->c[c].x0);
            const size_t s = (size_t)y * (size_t)w;
            /* After the last lift, only the clamped integer is observable. */
            if (prec == 8 && !d->c[c].sgn) {
                uint8_t *restrict row = (uint8_t *)d->c[c].px + at;
                if (tc[c].f) {
                    const float *restrict f = tc[c].f + s;
                    for (int x = 0; x < w; ++x) row[x] = (uint8_t)(lrintf(pgb_clampf(f[x], -128.f, 127.f)) + 128);
                } else {
                    const int32_t *restrict a = tc[c].i + s;
                    for (int x = 0; x < w; ++x) row[x] = (uint8_t)(PGB_MAX(-128, PGB_MIN(127, a[x])) + 128);
                }
                continue;
            }
            int32_t *restrict o = d->c[c].px + at;
            if (tc[c].f && prec <= 16) {
                const float *restrict f = tc[c].f + s;
                const float flo = (float)(lo - shift), fhi = (float)(hi - shift);
                for (int x = 0; x < w; x++) o[x] = (int32_t)lrintf(pgb_clampf(f[x], flo, fhi)) + shift;
                continue;
            }
            for (int x = 0; x < w; x++) {
                int64_t q = tc[c].i ? tc[c].i[s + (size_t)x] : (int64_t)lrintf(pgb_clampf(tc[c].f[s + (size_t)x], -1e9f, 1e9f));
                q += shift;
                o[x] = (int32_t)(q < lo ? lo : q > hi ? hi : q);
            }
        }
    }
}

static void decode_tile(jx_dec *d, int ti) {
    jx_tile *t = &d->tiles[ti];
    jx_params *p = t->p;
    int tcol = ti % d->ntx, trow = ti / d->ntx;
    int64_t X0 = d->tx0 + (int64_t)tcol * d->tw, Y0 = d->ty0 + (int64_t)trow * d->th;
    jx_iter it;
    memset(&it, 0, sizeof(it));
    it.d = d;
    it.p = p;
    it.tx0 = X0 > d->x0 ? (int)X0 : d->x0;
    it.ty0 = Y0 > d->y0 ? (int)Y0 : d->y0;
    it.tx1 = X0 + d->tw < d->x1 ? (int)(X0 + d->tw) : d->x1;
    it.ty1 = Y0 + d->th < d->y1 ? (int)(Y0 + d->th) : d->y1;
    if (it.tx0 >= it.tx1 || it.ty0 >= it.ty1) return;
    jx_tcomp *tc = (jx_tcomp *)calloc((size_t)d->nc, sizeof(jx_tcomp));
    if (!tc) return;
    bool ok = true;
    d->blocks = 0;
    for (int c = 0; ok && c < d->nc; c++) ok = tcomp_init(d, p, c, &tc[c], it.tx0, it.ty0, it.tx1, it.ty1);
    if (!ok) goto done;
    it.tc = tc;
    it.data = t->data.d;
    it.end = t->data.d + t->data.len;
    if (t->packed) { it.hdr = t->hdr.d; it.hend = t->hdr.d + t->hdr.len; }
    if (t->data.len) {
        if (p->npoc == 0) {
            run_progression(&it, p->order, 0, JPX_MAX_RES, 0, d->nc, p->layers);
        } else {
            for (int i = 0; i < p->npoc; i++) {
                if (!run_progression(&it, p->poc[i].order, p->poc[i].r0, p->poc[i].r1, p->poc[i].c0, p->poc[i].c1, p->poc[i].l1)) break;
            }
        }
    }
    /* Tier-1 over every block that received data */
    jx_t1_ctx cx = {0};
    atomic_init(&cx.cursor, 0);
    for (int round = 0; round < 2; round++) {
        int n = 0;
        for (int c = 0; c < d->nc; c++) for (int r = 0; r <= tc[c].cod->levels - d->reduce; r++) {
            jx_res *R = &tc[c].res[r];
            for (int k = 0; k < R->pw * R->ph; k++) for (int b = 0; b < (r ? 3 : 1); b++) {
                jx_band_prec *bp = &R->p[k].band[b];
                for (int i = 0; i < bp->nw * bp->nh; i++) {
                    if (!bp->b[i].npasses || !bp->b[i].data.len) continue;
                    if (round) cx.jobs[n] = (jx_job){ &tc[c], &bp->b[i], r, b, r ? b + 1 : 0, p->roi[c] };
                    n++;
                }
            }
        }
        if (round == 0 && !(cx.jobs = (jx_job *)malloc(((size_t)n + 1u) * sizeof(jx_job)))) goto done;
        cx.n = n;
    }
    if (cx.n) pgb_parallel_for(PGB_MIN(cx.n, PGB_MAX(1, d->nthreads)), d->nthreads, t1_task, &cx);
    free(cx.jobs);
    for (int r = 1; r < JPX_MAX_RES; r++) {
        jx_dwt_set s = { .n = 0 };
        for (int vert = 0; vert < 2; vert++) {
            uint64_t work = 0;
            s.n = s.tasks = 0;
            for (int c = 0; c < d->nc; c++) {
                if (r > tc[c].cod->levels - d->reduce) continue;
                const jx_res *R = &tc[c].res[r];
                const int w = R->x1 - R->x0, h = R->y1 - R->y0;
                if (w <= 0 || h <= 0) continue;
                s.first[s.n] = s.tasks;
                s.j[s.n++] = (jx_dwt){ &tc[c], tc[c].ox1 - tc[c].ox0, r, vert != 0 };
                s.tasks += ((vert ? w : h) + 63) / 64;
                work += (uint64_t)w * (uint64_t)h * 4u;
            }
            if (s.tasks) pgb_parallel_for_work(s.tasks, d->nthreads, work, dwt_set_task, &s);
        }
    }
    /* Multiple component transform (Annex G) */
    size_t n0 = (size_t)(tc[0].ox1 - tc[0].ox0) * (size_t)(tc[0].oy1 - tc[0].oy0);
    bool same = p->mct && d->nc >= 3;
    for (int c = 1; same && c < 3; c++) {
        same = tc[c].ox1 - tc[c].ox0 == tc[0].ox1 - tc[0].ox0 && tc[c].oy1 - tc[c].oy0 == tc[0].oy1 - tc[0].oy0 && !tc[c].i == !tc[0].i;
    }
    jx_end end = { d, tc, same, 0 };
    for (int c = 0; c < d->nc; c++) end.rows = PGB_MAX(end.rows, tc[c].oy1 - tc[c].oy0);
    pgb_parallel_for_work((end.rows + 31) / 32, d->nthreads, (uint64_t)n0 * (uint64_t)d->nc * 2u, tile_end_task, &end);
done:
    for (int c = 0; c < d->nc; c++) tcomp_free(&tc[c]);
    free(tc);
}

/* A tile by itself, when there are enough of them for every thread to have its own */
static void tile_task(int idx, int wid, void *v) {
    (void)wid;
    jx_dec one = *(const jx_dec *)v; /* the picture is shared; what is counted while decoding is not */
    one.nthreads = 1;
    if (one.tiles[idx].p) decode_tile(&one, idx);
}

/* Sizes the output, once the main header has told how many resolutions there are */
static bool alloc_components(jx_dec *d) {
    int most = 32;
    for (int c = 0; c < d->nc; c++) if (d->main.cod[c].levels < most) most = d->main.cod[c].levels;
    for (;; d->reduce++) {
        uint64_t total = 0;
        for (int c = 0; c < d->nc; c++) {
            total += (uint64_t)ceil_sh(d->c[c].w, d->reduce) * (uint64_t)ceil_sh(d->c[c].h, d->reduce);
        }
        if (total <= JPX_MAX_SAMPLES / 4) {
            /* A level less while what is left has twice the pixels it is seen in, both ways: the coarse picture of a wavelet
             * is not the mean of the fine one, and it is not told apart only once that is averaged again */
            const int next = d->reduce + 1;
            if (d->want_w > 0 && d->want_h > 0 && next <= most &&
                ((d->x1 - d->x0) >> next) >= 2 * (int64_t)d->want_w && ((d->y1 - d->y0) >> next) >= 2 * (int64_t)d->want_h &&
                ((d->x1 - d->x0) >> next) >= 32 && ((d->y1 - d->y0) >> next) >= 32) continue;
            break;
        }
        if (d->reduce >= most) {
            if (total > JPX_MAX_SAMPLES) return false;
            break;
        }
    }
    for (int c = 0; c < d->nc; c++) {
        int x1 = ceil_sh((int64_t)d->c[c].x0 + d->c[c].w, d->reduce), y1 = ceil_sh((int64_t)d->c[c].y0 + d->c[c].h, d->reduce);
        d->c[c].x0 = ceil_sh(d->c[c].x0, d->reduce);
        d->c[c].y0 = ceil_sh(d->c[c].y0, d->reduce);
        d->c[c].w = x1 - d->c[c].x0;
        d->c[c].h = y1 - d->c[c].y0;
        if (d->c[c].w < 1 || d->c[c].h < 1) return false;
        size_t cell = (d->c[c].prec == 8 && !d->c[c].sgn) ? 1u : sizeof(int32_t);
        d->c[c].px = (int32_t *)calloc((size_t)d->c[c].w * (size_t)d->c[c].h, cell);
        if (!d->c[c].px) return false;
    }
    return true;
}

static bool read_codestream(jx_dec *d, const uint8_t *p, size_t len) {
    const uint8_t *end = p + len;
    if (len < 4 || be(p, 2) != 0xFF4F) return false;
    p += 2;
    bool have_cod = false, have_qcd = false;
    while (end - p >= 4) {
        int m = (int)be(p, 2);
        if (m == 0xFFD9) break;
        size_t n = be(p + 2, 2);
        if (m < 0xFF00 || n < 2 || n > (size_t)(end - p) - 2u) break;
        const uint8_t *b = p + 4;
        n -= 2;
        if (m == 0xFF51) { /* SIZ */
            if (n < 36 || d->nc) return false;
            uint32_t v[8];
            for (int i = 0; i < 8; i++) { v[i] = be(b + 2 + 4 * i, 4); if (v[i] > 0x7FFFFFFFu) { if (i == 4 || i == 5) v[i] = 0x7FFFFFFFu; else return false; } }
            d->x1 = (int)v[0]; d->y1 = (int)v[1]; d->x0 = (int)v[2]; d->y0 = (int)v[3];
            d->tw = (int)v[4]; d->th = (int)v[5]; d->tx0 = (int)v[6]; d->ty0 = (int)v[7];
            int nc = (int)be(b + 34, 2);
            if (nc < 1 || nc > JPX_MAX_COMPS || n < 36u + 3u * (size_t)nc || d->x0 >= d->x1 || d->y0 >= d->y1 ||
                d->tw <= 0 || d->th <= 0 || d->tx0 > d->x0 || d->ty0 > d->y0) return false;
            for (int c = 0; c < nc; c++) {
                const uint8_t *q = b + 36 + 3 * c;
                d->c[c].prec = (q[0] & 127) + 1;
                d->c[c].sgn = q[0] >> 7;
                d->c[c].dx = q[1];
                d->c[c].dy = q[2];
                if (d->c[c].prec > 24 || !q[1] || !q[2]) return false;
                d->c[c].x0 = ceil_div(d->x0, q[1]);
                d->c[c].y0 = ceil_div(d->y0, q[2]);
                d->c[c].w = ceil_div(d->x1, q[1]) - d->c[c].x0;
                d->c[c].h = ceil_div(d->y1, q[2]) - d->c[c].y0;
                if (d->c[c].w < 1 || d->c[c].h < 1) return false;
            }
            int64_t nx = ((int64_t)d->x1 - d->tx0 + d->tw - 1) / d->tw, ny = ((int64_t)d->y1 - d->ty0 + d->th - 1) / d->th;
            if (nx * ny > 65535) return false;
            d->ntx = (int)nx;
            d->nty = (int)ny;
            d->nc = nc;
            d->tiles = (jx_tile *)calloc((size_t)(nx * ny), sizeof(jx_tile));
            if (!d->tiles) return false;
        } else if (!d->nc) {
            return false;
        } else if (m == 0xFF90) { /* SOT */
            if (n < 8 || !have_cod || !have_qcd) return have_cod && have_qcd && d->c[0].px;
            if (!d->c[0].px && !alloc_components(d)) return false;
            uint32_t idx = be(b, 2), psot = be(b + 2, 4);
            const uint8_t *stop = psot >= 14 && psot <= (size_t)(end - p) ? p + psot : end;
            const uint8_t *next = stop;
            if (idx >= (uint32_t)d->ntx * (uint32_t)d->nty) { p = next; continue; }
            jx_tile *t = &d->tiles[idx];
            if (!t->p) {
                t->p = (jx_params *)malloc(sizeof(jx_params));
                if (!t->p) return false;
                *t->p = d->main;
                memset(t->p->coc, 0, sizeof(t->p->coc));
                memset(t->p->qcc, 0, sizeof(t->p->qcc));
            }
            p = b + n;
            bool own_poc = false;
            while (stop - p >= 2 && be(p, 2) != 0xFF93) {
                if (stop - p < 4) return true;
                size_t k = be(p + 2, 2);
                if (k < 2 || k > (size_t)(stop - p) - 2u) return true;
                int tm = (int)be(p, 2);
                if (tm == 0xFF61 && k > 3) { /* PPT */
                    t->packed = true;
                    buf_add(&t->hdr, p + 5, k - 3);
                } else {
                    if (tm == 0xFF5F && !own_poc) { own_poc = true; if (b[6] == 0) t->p->npoc = 0; }
                    if (!read_param_marker(t->p, d->nc, tm, p + 4, k - 2)) return true;
                }
                p += 2 + k;
            }
            if (stop - p >= 2) {
                p += 2;
                size_t dl = (size_t)(stop - p);
                if (stop == end && dl >= 2 && be(end - 2, 2) == 0xFFD9) dl -= 2;
                buf_add(&t->data, p, dl);
            }
            p = next;
            continue;
        } else {
            if (!read_param_marker(&d->main, d->nc, m, b, n)) return false;
            if (m == 0xFF52) have_cod = true;
            if (m == 0xFF5C) have_qcd = true;
        }
        p = b + n;
    }
    return d->nc > 0 && have_cod && d->c[0].px;
}

static int32_t comp_at(const jx_dec *d, int c, int x, int y) {
    int cx = (d->x0 + x) / d->c[c].dx - d->c[c].x0, cy = (d->y0 + y) / d->c[c].dy - d->c[c].y0;
    if (cx < 0) cx = 0;
    if (cy < 0) cy = 0;
    if (cx >= d->c[c].w) cx = d->c[c].w - 1;
    if (cy >= d->c[c].h) cy = d->c[c].h - 1;
    size_t at = (size_t)cy * (size_t)d->c[c].w + (size_t)cx;
    if (d->c[c].prec == 8 && !d->c[c].sgn) return ((const uint8_t *)d->c[c].px)[at];
    return d->c[c].px[at];
}

typedef struct jx_bytes { const uint8_t *px; uint8_t *dst; size_t inc, w; int h; } jx_bytes;

static void bytes_task(int idx, int wid, void *v) {
    (void)wid;
    const jx_bytes *b = (const jx_bytes *)v;
    const size_t from = (size_t)idx * 32u * b->w, to = PGB_MIN((size_t)idx * 32u + 32u, (size_t)b->h) * b->w;
    uint8_t *dst = b->dst + from * b->inc;
    for (size_t i = from; i < to; i++, dst += b->inc) *dst = (uint8_t)b->px[i];
}

int pgb_decode_jpx(const uint8_t *src, size_t len, bool raw_index, int nthreads, pgb_image_info *info,
                   uint8_t **out_data, size_t *out_len) {
    pthread_once(&g_t1_once, t1_build);
    const uint8_t *cs = src, *pal = NULL, *cmap = NULL, *cdef = NULL;
    size_t cs_len = len, pal_len = 0, cmap_len = 0, cdef_len = 0;
    int enum_cs = 0;
    if (len >= 12 && be(src + 4, 4) == 0x6A502020u) {
        /* JP2: the header box holds the colour description, jp2c the codestream */
        cs = NULL;
        const uint8_t *p = src, *end = src + len;
        while (end - p >= 8 && !cs) {
            uint64_t n = be(p, 4);
            uint32_t type = be(p + 4, 4);
            size_t h = 8;
            if (n == 1 && end - p >= 16) { n = ((uint64_t)be(p + 8, 4) << 32) | be(p + 12, 4); h = 16; }
            if (n == 0 || n > (uint64_t)(end - p)) n = (uint64_t)(end - p);
            if (n < h) break;
            const uint8_t *b = p + h;
            size_t bn = (size_t)n - h;
            if (type == 0x6A703268u) { p = b; continue; } /* jp2h: walk its children */
            if (type == 0x6A703263u) { cs = b; cs_len = bn; }
            else if (type == 0x70636C72u) { pal = b; pal_len = bn; }
            else if (type == 0x636D6170u) { cmap = b; cmap_len = bn; }
            else if (type == 0x63646566u) { cdef = b; cdef_len = bn; }
            else if (type == 0x636F6C72u && bn >= 7 && b[0] == 1 && !enum_cs) enum_cs = (int)be(b + 3, 4);
            p += n;
        }
    }
    if (!cs) {
        /* Damaged wrapper: look for SOC followed by SIZ */
        for (size_t i = 0; i + 4 <= len && !cs; i++) if (be(src + i, 4) == 0xFF4FFF51u) { cs = src + i; cs_len = len - i; }
        if (!cs) return -1;
    }
    jx_dec *d = (jx_dec *)calloc(1, sizeof(jx_dec));
    if (!d) return -1;
    d->nthreads = nthreads;
    if (info && !raw_index) { d->want_w = info->want_w; d->want_h = info->want_h; }
    int rc = -1;
    uint8_t *out = NULL, *alpha = NULL;
    if (!read_codestream(d, cs, cs_len)) goto done;
    const int n_tiles = d->ntx * d->nty;
    if (n_tiles >= nthreads && nthreads > 1) pgb_parallel_for(n_tiles, nthreads, tile_task, d);
    else for (int i = 0; i < n_tiles; i++) if (d->tiles[i].p) decode_tile(d, i);
    d->x0 = ceil_sh(d->x0, d->reduce); d->x1 = ceil_sh(d->x1, d->reduce);
    d->y0 = ceil_sh(d->y0, d->reduce); d->y1 = ceil_sh(d->y1, d->reduce);

    int w = d->x1 - d->x0, h = d->y1 - d->y0, nch = d->nc;
    if ((uint64_t)w * (uint64_t)h > JPX_MAX_SAMPLES / 4) goto done;
    /* Channels: a component, or a palette column looked up through one */
    struct { int comp, col, prec; bool sgn; } ch[JPX_MAX_COMPS];
    for (int c = 0; c < nch; c++) { ch[c].comp = c; ch[c].col = -1; ch[c].prec = d->c[c].prec; ch[c].sgn = d->c[c].sgn; }
    int pn = 0, pc = 0;
    if (pal && pal_len >= 3 && !raw_index) {
        pn = (int)be(pal, 2);
        pc = pal[2];
        size_t need = 3u + (size_t)pc;
        for (int c = 0; c < pc; c++) if (pal_len > 3u + (size_t)c) need += (size_t)pn * (size_t)(((pal[3 + c] & 127) + 8) / 8);
        for (int c = 0; c < pc; c++) if (pal_len > 3u + (size_t)c && (pal[3 + c] & 127) >= 38) need = SIZE_MAX; /* 38 bits at most */
        if (pn < 1 || pc < 1 || pc > JPX_MAX_COMPS || need > pal_len) pc = 0;
    }
    if (pc) {
        nch = cmap ? (int)(cmap_len / 4) : pc;
        if (nch > JPX_MAX_COMPS) nch = JPX_MAX_COMPS;
        for (int c = 0; c < nch; c++) {
            int comp = cmap ? (int)be(cmap + 4 * c, 2) : 0, col = cmap ? (cmap[4 * c + 2] ? cmap[4 * c + 3] : -1) : c;
            if (comp >= d->nc) comp = 0;
            if (col >= pc) col = pc - 1;
            ch[c].comp = comp;
            ch[c].col = col;
            ch[c].prec = col >= 0 ? (pal[3 + col] & 127) + 1 : d->c[comp].prec;
            ch[c].sgn = col >= 0 ? pal[3 + col] >> 7 : d->c[comp].sgn;
        }
    }
    int color[JPX_MAX_COMPS], ncol = 0, ach = -1;
    for (int c = 0; c < nch; c++) color[c] = -1;
    if (cdef && cdef_len >= 2) {
        int n = (int)be(cdef, 2);
        for (int i = 0; i < n && 2u + 6u * (size_t)(i + 1) <= cdef_len; i++) {
            int cn = (int)be(cdef + 2 + 6 * i, 2), typ = (int)be(cdef + 4 + 6 * i, 2), asoc = (int)be(cdef + 6 + 6 * i, 2);
            if (cn >= nch) continue;
            if (typ == 0 && asoc >= 1 && asoc <= nch) { color[asoc - 1] = cn; if (asoc > ncol) ncol = asoc; }
            else if ((typ == 1 || typ == 2) && ach < 0) ach = cn;
        }
    }
    if (ncol == 0) {
        for (int c = 0; c < nch; c++) if (c != ach) color[ncol++] = c;
    }
    for (int c = 0; c < ncol; c++) if (color[c] < 0) color[c] = c < nch ? c : 0;
    size_t npx = (size_t)w * (size_t)h;
    if ((uint64_t)npx * (uint64_t)ncol > JPX_MAX_SAMPLES) goto done;
    out = (uint8_t *)malloc(npx * (size_t)ncol + 1u);
    if (ach >= 0) alpha = (uint8_t *)malloc(npx);
    if (!out || (ach >= 0 && !alpha)) goto done;
    for (int c = 0; c < ncol + (ach >= 0); c++) {
        int k = c < ncol ? color[c] : ach;
        uint8_t *dst = c < ncol ? out + c : alpha;
        size_t inc = c < ncol ? (size_t)ncol : 1u;
        int prec = ch[k].prec;
        double scale = 255.0 / (double)(((int64_t)1 << prec) - 1);
        const uint8_t *tab = NULL;
        int tb = 0, trow = 0;
        if (ch[k].col >= 0) {
            size_t off = 3u + (size_t)pc;
            for (int i = 0; i < pc; i++) {
                int bytes = ((pal[3 + i] & 127) + 8) / 8;
                if (i == ch[k].col) { tab = pal + off + (size_t)trow; tb = bytes; }
                trow += bytes;
            }
        }
        const int kc = ch[k].comp;
        if (!tab && !ch[k].sgn && prec == 8 && d->c[kc].dx == 1 && d->c[kc].dy == 1 && d->c[kc].w == w && d->c[kc].h == h &&
            d->c[kc].x0 == d->x0 && d->c[kc].y0 == d->y0) {
            jx_bytes by = { (const uint8_t *)d->c[kc].px, dst, inc, (size_t)w, h };
            pgb_parallel_for_work((h + 31) / 32, nthreads, (uint64_t)npx, bytes_task, &by);
            continue;
        }
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++, dst += inc) {
                int64_t v = comp_at(d, ch[k].comp, x, y);
                if (tab) {
                    if (v < 0) v = 0;
                    if (v >= pn) v = pn - 1;
                    v = be(tab + v * trow, tb > 4 ? 4 : tb);
                } else if (ch[k].sgn) {
                    v += (int64_t)1 << (prec - 1);
                }
                *dst = (uint8_t)(raw_index ? (v > 255 ? 255 : v) : (prec == 8 ? v : (int64_t)((double)v * scale + 0.5)));
            }
        }
    }
    if (enum_cs == 18 && ncol >= 3) {
        for (size_t i = 0; i < npx; i++) {
            uint8_t *q = out + i * (size_t)ncol;
            float y = q[0], u = (float)q[1] - 128.0f, v = (float)q[2] - 128.0f;
            q[0] = pgb_f2u8((y + 1.402f * v) / 255.0f);
            q[1] = pgb_f2u8((y - 0.344136f * u - 0.714136f * v) / 255.0f);
            q[2] = pgb_f2u8((y + 1.772f * u) / 255.0f);
        }
    }
    *out_data = out;
    *out_len = npx * (size_t)ncol;
    out = NULL;
    if (info) {
        info->w = w;
        info->h = h;
        info->ncomp = ncol;
        info->alpha = alpha;
        alpha = NULL;
    }
    rc = 0;
done:
    free(out);
    free(alpha);
    for (int i = 0; d->tiles && i < d->ntx * d->nty; i++) {
        free(d->tiles[i].p);
        free(d->tiles[i].data.d);
        free(d->tiles[i].hdr.d);
    }
    free(d->tiles);
    for (int c = 0; c < JPX_MAX_COMPS; c++) free(d->c[c].px);
    free(d);
    return rc;
}
