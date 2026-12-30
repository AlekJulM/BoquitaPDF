#include "pgb_internal.h"
#include "pgb_mq.h"

/* JBIG2Decode: ITU-T T.88 embedded streams (ISO 32000-1 §7.4.7). Bitmaps hold one byte per pixel. */

typedef struct jb_bm { int w, h; uint8_t *d; } jb_bm;

#define JB_MAX_AREA (1u << 27)

typedef struct jb_line { uint8_t pre, rng; int32_t low; uint8_t kind; uint32_t code; } jb_line; /* kind: 0 range, 1 lower, 2 OOB */
typedef struct jb_table { int n; jb_line *l; } jb_table;

typedef struct jb_syms { int n; jb_bm *s; } jb_syms;

typedef struct jb_seg {
    uint32_t num;
    int type;
    uint32_t *refs;
    uint32_t nrefs;
    jb_syms syms;       /* symbol and pattern dictionaries */
    jb_bm bm;           /* intermediate regions */
    jb_table tab;       /* code tables */
    pgb_mq_cx *gb, *gr; /* retained coder statistics */
    struct jb_seg *next;
} jb_seg;

typedef struct jb_dec {
    jb_seg *segs;
    jb_bm page;
    int pdf_w, pdf_h;
    uint64_t budget;    /* pixels that may still be decoded: bounds malicious streams */
} jb_dec;

typedef struct jb_bits { const uint8_t *d; size_t len; uint64_t pos; bool over; } jb_bits;

static uint32_t jb_get(jb_bits *b, int n) {
    uint32_t v = 0;
    while (n-- > 0) {
        size_t i = (size_t)(b->pos >> 3);
        uint32_t bit = 0;
        if (i < b->len) bit = (uint32_t)(b->d[i] >> (7 - (b->pos & 7u))) & 1u;
        else b->over = true;
        v = (v << 1) | bit;
        b->pos++;
    }
    return v;
}
static void jb_align(jb_bits *b) { b->pos = (b->pos + 7u) & ~(uint64_t)7u; }
static size_t jb_at(const jb_bits *b) { size_t p = (size_t)(b->pos >> 3); return p > b->len ? b->len : p; }

static bool bm_new(jb_dec *j, jb_bm *b, int64_t w, int64_t h, int fill) {
    b->w = b->h = 0;
    b->d = NULL;
    if (w < 0 || h < 0 || (w > 0 && h > (int64_t)JB_MAX_AREA / w)) return false;
    uint64_t area = (uint64_t)w * (uint64_t)h;
    if (area > j->budget) return false;
    j->budget -= area;
    b->d = (uint8_t *)malloc((size_t)area + 1u);
    if (!b->d) return false;
    memset(b->d, fill, (size_t)area + 1u);
    b->w = (int)w;
    b->h = (int)h;
    return true;
}
static void bm_free(jb_bm *b) { free(b->d); b->d = NULL; b->w = b->h = 0; }
static inline int bm_px(const jb_bm *b, int x, int y) {
    return (unsigned)x < (unsigned)b->w && (unsigned)y < (unsigned)b->h ? b->d[(size_t)y * (size_t)b->w + (size_t)x] : 0;
}

static void bm_draw(jb_bm *dst, const jb_bm *src, int64_t x, int64_t y, int op) {
    int64_t x0 = x < 0 ? -x : 0, x1 = src->w, y0 = y < 0 ? -y : 0, y1 = src->h;
    if (x + x1 > dst->w) x1 = dst->w - x;
    if (y + y1 > dst->h) y1 = dst->h - y;
    if (x0 >= x1) return;
    for (int64_t r = y0; r < y1; r++) {
        const uint8_t *s = src->d + r * src->w;
        uint8_t *d = dst->d + (y + r) * dst->w + x;
        switch (op) {
            case 0: for (int64_t i = x0; i < x1; i++) d[i] |= s[i]; break;
            case 1: for (int64_t i = x0; i < x1; i++) d[i] &= s[i]; break;
            case 2: for (int64_t i = x0; i < x1; i++) d[i] ^= s[i]; break;
            case 3: for (int64_t i = x0; i < x1; i++) d[i] = (uint8_t)(d[i] ^ s[i] ^ 1); break;
            default: memcpy(d + x0, s + x0, (size_t)(x1 - x0)); break;
        }
    }
}

/* ---- Huffman tables (Annex B) ------------------------------------------------------------------ */
#define L(p, r, v) { p, r, v, 0, 0 }
#define LO(p, v)   { p, 32, v, 1, 0 }
#define HI(p, v)   { p, 32, v, 0, 0 }
#define OOB(p)     { p, 0, 0, 2, 0 }
static const jb_line k_b1[] = { L(1,4,0),L(2,8,16),L(3,16,272),HI(3,65808) };
static const jb_line k_b2[] = { L(1,0,0),L(2,0,1),L(3,0,2),L(4,3,3),L(5,6,11),HI(6,75),OOB(6) };
static const jb_line k_b3[] = { L(8,8,-256),L(1,0,0),L(2,0,1),L(3,0,2),L(4,3,3),L(5,6,11),LO(8,-257),HI(7,75),OOB(6) };
static const jb_line k_b4[] = { L(1,0,1),L(2,0,2),L(3,0,3),L(4,3,4),L(5,6,12),HI(5,76) };
static const jb_line k_b5[] = { L(7,8,-255),L(1,0,1),L(2,0,2),L(3,0,3),L(4,3,4),L(5,6,12),LO(7,-256),HI(6,76) };
static const jb_line k_b6[] = { L(5,10,-2048),L(4,9,-1024),L(4,8,-512),L(4,7,-256),L(5,6,-128),L(5,5,-64),L(4,5,-32),
    L(2,7,0),L(3,7,128),L(3,8,256),L(4,9,512),L(4,10,1024),LO(6,-2049),HI(6,2048) };
static const jb_line k_b7[] = { L(4,9,-1024),L(3,8,-512),L(4,7,-256),L(5,6,-128),L(5,5,-64),L(4,5,-32),L(4,5,0),
    L(5,5,32),L(5,6,64),L(4,7,128),L(3,8,256),L(3,9,512),L(3,10,1024),LO(5,-1025),HI(5,2048) };
static const jb_line k_b8[] = { L(8,3,-15),L(9,1,-7),L(8,1,-5),L(9,0,-3),L(7,0,-2),L(4,0,-1),L(2,1,0),L(5,0,2),L(6,0,3),
    L(3,4,4),L(6,1,20),L(4,4,22),L(4,5,38),L(5,6,70),L(5,7,134),L(6,7,262),L(7,8,390),L(6,10,646),LO(9,-16),HI(9,1670),OOB(2) };
static const jb_line k_b9[] = { L(8,4,-31),L(9,2,-15),L(8,2,-11),L(9,1,-7),L(7,1,-5),L(4,1,-3),L(3,1,-1),L(3,1,1),L(5,1,3),
    L(6,1,5),L(3,5,7),L(6,2,39),L(4,5,43),L(4,6,75),L(5,7,139),L(5,8,267),L(6,8,523),L(7,9,779),L(6,11,1291),
    LO(9,-32),HI(9,3339),OOB(2) };
static const jb_line k_b10[] = { L(7,4,-21),L(8,0,-5),L(7,0,-4),L(5,0,-3),L(2,2,-2),L(5,0,2),L(6,0,3),L(7,0,4),L(8,0,5),
    L(2,6,6),L(5,5,70),L(6,5,102),L(6,6,134),L(6,7,198),L(6,8,326),L(6,9,582),L(6,10,1094),L(7,11,2118),
    LO(8,-22),HI(8,4166),OOB(2) };
static const jb_line k_b11[] = { L(1,0,1),L(2,1,2),L(4,0,4),L(4,1,5),L(5,1,7),L(5,2,9),L(6,2,13),L(7,2,17),L(7,3,21),
    L(7,4,29),L(7,5,45),L(7,6,77),HI(7,141) };
static const jb_line k_b12[] = { L(1,0,1),L(2,0,2),L(3,1,3),L(5,0,5),L(5,1,6),L(6,1,8),L(7,0,10),L(7,1,11),L(7,2,13),
    L(7,3,17),L(7,4,25),L(8,5,41),HI(8,73) };
static const jb_line k_b13[] = { L(1,0,1),L(3,0,2),L(4,0,3),L(5,0,4),L(4,1,5),L(3,3,7),L(6,1,15),L(6,2,17),L(6,3,21),
    L(6,4,29),L(6,5,45),L(7,6,77),HI(7,141) };
static const jb_line k_b14[] = { L(3,0,-2),L(3,0,-1),L(1,0,0),L(3,0,1),L(3,0,2) };
static const jb_line k_b15[] = { L(7,4,-24),L(6,2,-8),L(5,1,-4),L(4,0,-2),L(3,0,-1),L(1,0,0),L(3,0,1),L(4,0,2),L(5,1,3),
    L(6,2,5),L(7,4,9),LO(7,-25),HI(7,25) };
#undef L
#undef LO
#undef HI
#undef OOB
static const struct { const jb_line *l; int n; } k_std[15] = {
#define T(x) { x, (int)(sizeof(x) / sizeof(x[0])) }
    T(k_b1),T(k_b2),T(k_b3),T(k_b4),T(k_b5),T(k_b6),T(k_b7),T(k_b8),T(k_b9),T(k_b10),T(k_b11),T(k_b12),T(k_b13),T(k_b14),T(k_b15)
#undef T
};
static jb_line g_std_lines[15][24];
static jb_table g_std[15];
static pthread_once_t g_std_once = PTHREAD_ONCE_INIT;

/* B.3: canonical codes in line order */
static void huff_assign(jb_table *t) {
    uint32_t count[33] = {0}, next = 0;
    for (int i = 0; i < t->n; i++) if (t->l[i].pre <= 32) count[t->l[i].pre]++;
    count[0] = 0;
    for (int len = 1; len <= 32; len++) {
        next = (next + count[len - 1]) << 1;
        uint32_t c = next;
        for (int i = 0; i < t->n; i++) if (t->l[i].pre == len) t->l[i].code = c++;
    }
}
static void std_build(void) {
    for (int i = 0; i < 15; i++) {
        memcpy(g_std_lines[i], k_std[i].l, (size_t)k_std[i].n * sizeof(jb_line));
        g_std[i] = (jb_table){ k_std[i].n, g_std_lines[i] };
        huff_assign(&g_std[i]);
    }
}

typedef enum { JB_OK, JB_OOB, JB_BAD } jb_res;

static int huff_line(jb_bits *b, const jb_table *t) {
    uint32_t code = 0;
    for (int len = 1; len <= 32; len++) {
        code = (code << 1) | jb_get(b, 1);
        if (b->over) return -1;
        for (int i = 0; i < t->n; i++) if (t->l[i].pre == len && t->l[i].code == code) return i;
    }
    return -1;
}
static jb_res huff_int(jb_bits *b, const jb_table *t, int32_t *v) {
    int i = t ? huff_line(b, t) : -1;
    if (i < 0) return JB_BAD;
    const jb_line *l = &t->l[i];
    if (l->kind == 2) return JB_OOB;
    uint32_t off = jb_get(b, l->rng);
    *v = l->kind == 1 ? (int32_t)((uint32_t)l->low - off) : (int32_t)((uint32_t)l->low + off);
    return JB_OK;
}

/* ---- Arithmetic integers (Annex A) ------------------------------------------------------------- */
enum { IADH, IADW, IAEX, IAAI, IADT, IAFS, IADS, IAIT, IARI, IARDW, IARDH, IARDX, IARDY, IA_N };
typedef struct jb_ints { pgb_mq_cx c[IA_N][512]; pgb_mq_cx *id; int id_len; } jb_ints;

static jb_ints *ints_new(int id_len) {
    if (id_len > 24) return NULL;
    jb_ints *a = (jb_ints *)calloc(1, sizeof(*a));
    if (!a) return NULL;
    a->id_len = id_len;
    a->id = (pgb_mq_cx *)calloc((size_t)2 << id_len, 1);
    if (!a->id) { free(a); return NULL; }
    return a;
}
static void ints_free(jb_ints *a) { if (a) { free(a->id); free(a); } }

static jb_res mq_int(pgb_mq *m, pgb_mq_cx *cx, int32_t *out) {
    static const struct { uint8_t bits; int32_t base; } k[6] = { {2,0},{4,4},{6,20},{8,84},{12,340},{32,4436} };
    uint32_t prev = 1, v = 0;
#define BIT(d) int d = pgb_mq_decode(m, &cx[prev]); \
    prev = prev < 256 ? (prev << 1) | (uint32_t)d : ((((prev << 1) | (uint32_t)d) & 511u) | 256u)
    BIT(s);
    int r = 0;
    while (r < 5) { BIT(p); if (!p) break; r++; }
    for (int i = 0; i < k[r].bits; i++) { BIT(d); v = (v << 1) | (uint32_t)d; }
#undef BIT
    v += (uint32_t)k[r].base;
    if (s && v == 0) return JB_OOB;
    if (v > 0x7FFFFFFFu) return JB_BAD;
    *out = s ? -(int32_t)v : (int32_t)v;
    return JB_OK;
}
static uint32_t mq_iaid(pgb_mq *m, jb_ints *a) {
    uint32_t prev = 1;
    for (int i = 0; i < a->id_len; i++) prev = (prev << 1) | (uint32_t)pgb_mq_decode(m, &a->id[prev]);
    return prev - (1u << a->id_len);
}

/* ---- Generic region (6.2) ---------------------------------------------------------------------- */
#define PAD 132
static const int8_t k_nominal_at[4][8] = { {3,-1,-3,-1,2,-2,-2,-2}, {3,-1}, {2,-1}, {2,-1} };

static bool generic_region(jb_dec *j, pgb_mq *m, pgb_mq_cx *cx, int64_t w, int64_t h, int tpl, bool tpgd,
                           const int8_t *at, const jb_bm *skip, jb_bm *out) {
    /* Per template: bits of the current row, then position and width of the two rows above */
    static const struct { uint8_t n0, n1, r1, n2, r2; uint16_t sltp; uint8_t nat, atbit[4]; } T[4] = {
        { 4, 7, 3, 5, 2, 0x9B25, 4, { 4, 10, 11, 15 } },
        { 3, 6, 3, 4, 2, 0x0795, 1, { 3, 0, 0, 0 } },
        { 2, 5, 2, 3, 1, 0x00E5, 1, { 2, 0, 0, 0 } },
        { 4, 6, 2, 0, 0, 0x0195, 1, { 4, 0, 0, 0 } },
    };
    if (!bm_new(j, out, w, h, 0)) return false;
    if (w == 0 || h == 0) return true;
    size_t stride = (size_t)w + 2 * PAD;
    if (stride > ((size_t)1 << 32) / ((size_t)h + PAD)) { bm_free(out); return false; } /* long and thin: nearly all margin */
    uint8_t *buf = (uint8_t *)calloc(stride, (size_t)h + PAD);
    if (!buf) { bm_free(out); return false; }
    int s1 = T[tpl].n0, s2 = s1 + T[tpl].n1, total = s2 + T[tpl].n2, r1 = T[tpl].r1, r2 = T[tpl].r2;
    uint32_t mask = ((1u << total) - 1u) & ~1u & ~(1u << s1);
    if (T[tpl].n2) mask &= ~(1u << s2);
    int nat = 0;
    ptrdiff_t aoff[4];
    int abit[4];
    uint32_t amask = 0;
    for (int i = 0; i < T[tpl].nat; i++) {
        if (at[2 * i + 1] > 0) { free(buf); bm_free(out); return false; } /* below: not decoded yet (6.2.5.4) */
        if (at[2 * i] == k_nominal_at[tpl][2 * i] && at[2 * i + 1] == k_nominal_at[tpl][2 * i + 1]) continue;
        aoff[nat] = (ptrdiff_t)at[2 * i + 1] * (ptrdiff_t)stride + at[2 * i];
        abit[nat] = T[tpl].atbit[i];
        amask |= 1u << abit[nat++];
    }
    int ltp = 0;
    for (int64_t y = 0; y < h; y++) {
        uint8_t *row = buf + (size_t)(y + PAD) * stride + PAD;
        const uint8_t *p1 = row - stride, *p2 = p1 - stride;
        if (tpgd) {
            ltp ^= pgb_mq_decode(m, &cx[T[tpl].sltp]);
            if (ltp) { memcpy(row, p1, (size_t)w); continue; }
        }
        uint32_t c = 0;
        for (int i = 0; i < T[tpl].n1; i++) c |= (uint32_t)p1[r1 - i] << (s1 + i);
        for (int i = 0; i < T[tpl].n2; i++) c |= (uint32_t)p2[r2 - i] << (s2 + i);
        for (int64_t x = 0; x < w; x++) {
            int d = 0;
            if (!skip || !skip->d[y * skip->w + x]) {
                uint32_t k = c;
                if (nat) {
                    k &= ~amask;
                    for (int i = 0; i < nat; i++) k |= (uint32_t)row[x + aoff[i]] << abit[i];
                }
                d = pgb_mq_decode(m, &cx[k]);
            }
            row[x] = (uint8_t)d;
            c = ((c << 1) & mask) | (uint32_t)d | ((uint32_t)p1[x + r1 + 1] << s1);
            if (T[tpl].n2) c |= (uint32_t)p2[x + r2 + 1] << s2;
        }
    }
    for (int64_t y = 0; y < h; y++) memcpy(out->d + y * w, buf + (size_t)(y + PAD) * stride + PAD, (size_t)w);
    free(buf);
    return true;
}

static bool mmr_region(jb_dec *j, const uint8_t *d, size_t len, int64_t w, int64_t h, jb_bm *out, size_t *used) {
    if (!bm_new(j, out, w, h, 0)) return false;
    *used = 0;
    if (w == 0 || h == 0) return true;
    size_t stride = ((size_t)w + 7u) / 8u;
    uint8_t *rows = (uint8_t *)calloc(stride, (size_t)h);
    if (!rows) { bm_free(out); return false; }
    pgb_ccitt_params p = { -1, (int)w, false, true, false };
    pgb_ccitt_lines(d, len, &p, rows, stride, (int)h, used);
    for (int64_t y = 0; y < h; y++) {
        for (int64_t x = 0; x < w; x++) out->d[y * w + x] = (rows[(size_t)y * stride + (size_t)(x >> 3)] >> (7 - (x & 7))) & 1;
    }
    free(rows);
    return true;
}

/* ---- Generic refinement region (6.3) ----------------------------------------------------------- */
static bool refine_region(jb_dec *j, pgb_mq *m, pgb_mq_cx *cx, int64_t w, int64_t h, int tpl, bool tpgr,
                          const int8_t at[4], const jb_bm *ref, int64_t dx, int64_t dy, jb_bm *out) {
    if (!bm_new(j, out, w, h, 0)) return false;
    if (dx < -100000000 || dx > 100000000 || dy < -100000000 || dy > 100000000) { bm_free(out); return false; }
    int ltp = 0;
    for (int y = 0; y < out->h; y++) {
        int ry = y - (int)dy;
        if (tpgr) ltp ^= pgb_mq_decode(m, &cx[tpl ? 0x080 : 0x100]);
        for (int x = 0; x < out->w; x++) {
            int rx = x - (int)dx;
#define R(a, b) (uint32_t)bm_px(ref, rx + (a), ry + (b))
#define O(a, b) (uint32_t)bm_px(out, x + (a), y + (b))
            if (ltp) {
                uint32_t sum = R(-1,-1) + R(0,-1) + R(1,-1) + R(-1,0) + R(0,0) + R(1,0) + R(-1,1) + R(0,1) + R(1,1);
                if (sum == 0 || sum == 9) { out->d[(size_t)y * (size_t)out->w + (size_t)x] = sum == 9; continue; }
            }
            uint32_t c = O(-1,0) | O(1,-1) << 1 | O(0,-1) << 2;
            if (tpl) {
                c |= O(-1,-1) << 3 | R(1,1) << 4 | R(0,1) << 5 | R(1,0) << 6 | R(0,0) << 7 | R(-1,0) << 8 | R(0,-1) << 9;
            } else {
                c |= O(at[0],at[1]) << 3 | R(1,1) << 4 | R(0,1) << 5 | R(-1,1) << 6 | R(1,0) << 7 | R(0,0) << 8 |
                     R(-1,0) << 9 | R(1,-1) << 10 | R(0,-1) << 11 | R(at[2],at[3]) << 12;
            }
#undef R
#undef O
            out->d[(size_t)y * (size_t)out->w + (size_t)x] = (uint8_t)pgb_mq_decode(m, &cx[c]);
        }
    }
    return true;
}

/* ---- Text region (6.4) ------------------------------------------------------------------------- */
/* A canonical alphabet is a sequence of consecutive intervals. Stable
 * counting by prefix length gives the inverse permutation. Large symbol
 * dictionaries cost O(n+32) to build and O(code length) per instance.
 * The lengths occupy the tail of the same allocation as the order. */
typedef struct jb_ids {
    uint32_t first[33], count[33], base[33];
    uint32_t *order;
} jb_ids;

static void jb_ids_build(jb_ids *t, const uint8_t *lengths, uint32_t n) {
    uint32_t cursor[33] = {0};
    for (uint32_t i = 0; i < n; ++i)
        if (lengths[i] && lengths[i] <= 32) ++t->count[lengths[i]];
    for (int k = 1; k <= 32; ++k) {
        t->first[k] = (t->first[k-1] + t->count[k-1]) << 1;
        cursor[k] = t->base[k] = t->base[k-1] + t->count[k-1];
    }
    for (uint32_t i = 0; i < n; ++i)
        if (lengths[i] && lengths[i] <= 32) t->order[cursor[lengths[i]]++] = i;
}

static uint32_t jb_ids_read(jb_bits *b, const jb_ids *t) {
    uint32_t code = 0;
    for (int k = 1; k <= 32; ++k) {
        code = (code << 1) | jb_get(b, 1);
        if (b->over) return UINT32_MAX;
        const uint32_t rank = code - t->first[k];
        if (rank < t->count[k]) return t->order[t->base[k] + rank];
    }
    return UINT32_MAX;
}

typedef struct jb_text {
    bool huff, refine, transposed;
    int log_strips, corner, op, ds_offset, rtpl;
    int8_t rat[4];
    uint32_t ninst;
    const jb_bm *const *syms;
    uint32_t nsyms;
    const jb_table *fs, *ds, *dt, *rdw, *rdh, *rdx, *rdy, *rsize;
    const jb_ids *ids; /* NULL for fixed-width symbol IDs in aggregates */
    int fixed_id_bits;
} jb_text;

static jb_res txt_int(const jb_text *t, jb_bits *b, const jb_table *tab, pgb_mq *m, jb_ints *a, int which, int32_t *v) {
    return t->huff ? huff_int(b, tab, v) : mq_int(m, a->c[which], v);
}

static bool text_region(jb_dec *j, const jb_text *t, jb_bits *b, pgb_mq *m, jb_ints *a, pgb_mq_cx *gr, jb_bm *dst) {
    int32_t v = 0;
    int strips = 1 << t->log_strips;
    if (txt_int(t, b, t->dt, m, a, IADT, &v) != JB_OK) return false;
    int64_t stript = -(int64_t)v * strips, firsts = 0;
    uint32_t n = 0;
    while (n < t->ninst) {
        if (txt_int(t, b, t->dt, m, a, IADT, &v) != JB_OK) return false;
        stript += (int64_t)v * strips;
        int64_t curs = 0;
        for (bool first = true;; first = false) {
            if (first) {
                if (txt_int(t, b, t->fs, m, a, IAFS, &v) != JB_OK) return false;
                firsts += v;
                curs = firsts;
            } else {
                jb_res r = txt_int(t, b, t->ds, m, a, IADS, &v);
                if (r == JB_OOB) break;
                if (r != JB_OK) return false;
                curs += (int64_t)v + t->ds_offset;
            }
            if (n >= t->ninst || (m ? m->over > 4096 : b->over)) return true; /* or nothing is left to read */
            int32_t curt = 0;
            if (strips > 1) {
                if (t->huff) curt = (int32_t)jb_get(b, t->log_strips);
                else if (mq_int(m, a->c[IAIT], &curt) != JB_OK) return false;
            }
            int64_t ti = stript + curt;
            uint32_t id;
            if (t->huff) {
                id = t->ids ? jb_ids_read(b, t->ids) : jb_get(b, t->fixed_id_bits);
                if (b->over) return false;
            } else {
                id = mq_iaid(m, a);
            }
            if (id >= t->nsyms || !t->syms[id]) return false;
            int32_t ri = 0;
            if (t->refine) {
                if (t->huff) ri = (int32_t)jb_get(b, 1);
                else if (mq_int(m, a->c[IARI], &ri) != JB_OK) return false;
            }
            const jb_bm *ib = t->syms[id];
            jb_bm tmp = { 0, 0, NULL };
            if (ri) {
                int32_t rw, rh, rx, ry, rs = 0;
                if (txt_int(t, b, t->rdw, m, a, IARDW, &rw) != JB_OK || txt_int(t, b, t->rdh, m, a, IARDH, &rh) != JB_OK ||
                    txt_int(t, b, t->rdx, m, a, IARDX, &rx) != JB_OK || txt_int(t, b, t->rdy, m, a, IARDY, &ry) != JB_OK) return false;
                pgb_mq local, *rm = m;
                size_t at = 0;
                if (t->huff) {
                    if (huff_int(b, t->rsize, &rs) != JB_OK || rs < 0) return false;
                    jb_align(b);
                    at = jb_at(b);
                    pgb_mq_init(&local, b->d + at, b->len - at);
                    rm = &local;
                }
                if (!refine_region(j, rm, gr, (int64_t)ib->w + rw, (int64_t)ib->h + rh, t->rtpl, false, t->rat, ib,
                                   (int64_t)(rw >> 1) + rx, (int64_t)(rh >> 1) + ry, &tmp)) return false;
                if (t->huff) b->pos = ((uint64_t)at + (uint64_t)rs) * 8u;
                ib = &tmp;
            }
            /* corner: 0 bottom left, 1 top left, 2 bottom right, 3 top right */
            bool right = t->corner >= 2, bottom = (t->corner & 1) == 0;
            int64_t adv = (t->transposed ? ib->h : ib->w) - 1;
            bool before = t->transposed ? bottom : right;
            if (before) curs += adv;
            int64_t x = t->transposed ? ti : curs, y = t->transposed ? curs : ti;
            if (right) x -= ib->w - 1;
            if (bottom) y -= ib->h - 1;
            uint64_t area = (uint64_t)ib->w * (uint64_t)ib->h;
            bool ok = area <= j->budget;
            if (ok) {
                j->budget -= area;
                bm_draw(dst, ib, x, y, t->op);
            }
            bm_free(&tmp);
            if (!ok) return false;
            if (!before) curs += adv;
            n++;
        }
    }
    return true;
}

/* ---- Segments ---------------------------------------------------------------------------------- */
static jb_seg *seg_find(jb_dec *j, uint32_t num) {
    for (jb_seg *s = j->segs; s; s = s->next) if (s->num == num) return s;
    return NULL;
}
static void seg_free(jb_seg *s) {
    for (int i = 0; i < s->syms.n; i++) bm_free(&s->syms.s[i]);
    free(s->syms.s);
    bm_free(&s->bm);
    free(s->tab.l);
    free(s->gb);
    free(s->gr);
    free(s->refs);
    free(s);
}
static int log2_ceil(uint32_t n) { int l = 0; while (l < 32 && ((uint64_t)1 << l) < n) l++; return l; }

/* Selects a standard table (1..15) or, for `std` 0, the next code table the segment refers to. */
static const jb_table *pick_table(jb_dec *j, const jb_seg *s, int std, int *user) {
    if (std > 0) return &g_std[std - 1];
    int k = 0;
    for (uint32_t i = 0; i < s->nrefs; i++) {
        jb_seg *r = seg_find(j, s->refs[i]);
        if (r && r->type == 53 && k++ == *user) { (*user)++; return &r->tab; }
    }
    return NULL;
}

/* Symbols of every dictionary the segment refers to, with room for `extra` more */
static const jb_bm **collect_syms(jb_dec *j, const jb_seg *s, uint32_t extra, uint32_t *count) {
    uint64_t n = 0;
    for (uint32_t i = 0; i < s->nrefs; i++) {
        jb_seg *r = seg_find(j, s->refs[i]);
        if (r && r->type == 0) n += (uint32_t)r->syms.n;
    }
    if (n + extra > (1u << 22)) return NULL;
    const jb_bm **v = (const jb_bm **)calloc((size_t)n + extra + 1u, sizeof(*v));
    if (!v) return NULL;
    uint32_t k = 0;
    for (uint32_t i = 0; i < s->nrefs; i++) {
        jb_seg *r = seg_find(j, s->refs[i]);
        if (r && r->type == 0) for (int q = 0; q < r->syms.n; q++) v[k++] = &r->syms.s[q];
    }
    *count = k;
    return v;
}

static void read_at(jb_bits *b, int8_t *at, int n) { for (int i = 0; i < n; i++) at[i] = (int8_t)jb_get(b, 8); }

static bool seg_symbols(jb_dec *j, jb_seg *s, const uint8_t *d, size_t len) {
    jb_bits b = { d, len, 0, false };
    uint32_t f = jb_get(&b, 16);
    bool huff = f & 1u, agg = f & 2u;
    int tpl = (f >> 10) & 3, rtpl = (f >> 12) & 1, user = 0;
    int8_t at[8] = {0}, rat[4] = {0};
    if (!huff) read_at(&b, at, tpl == 0 ? 8 : 2);
    if (agg && !rtpl) read_at(&b, rat, 4);
    uint32_t nex = jb_get(&b, 32), nnew = jb_get(&b, 32);
    if (b.over || nnew > (1u << 22) || nex > (1u << 22)) return false;
    static const uint8_t dh_std[4] = { 4, 5, 0, 0 }, dw_std[4] = { 2, 3, 0, 0 };
    const jb_table *tdh = NULL, *tdw = NULL, *tbm = NULL, *tagg = NULL;
    if (huff) {
        tdh = pick_table(j, s, dh_std[(f >> 2) & 3], &user);
        tdw = pick_table(j, s, dw_std[(f >> 4) & 3], &user);
        tbm = pick_table(j, s, (f >> 6) & 1 ? 0 : 1, &user);
        tagg = pick_table(j, s, (f >> 7) & 1 ? 0 : 1, &user);
        if (!tdh || !tdw || !tbm || !tagg) return false;
    }
    uint32_t nin = 0;
    const jb_bm **syms = collect_syms(j, s, nnew, &nin);
    if (!syms) return false;
    int id_len = log2_ceil(nin + nnew);
    if (huff && id_len < 1) id_len = 1;
    jb_ints *a = ints_new(id_len);
    jb_bm *fresh = (jb_bm *)calloc((size_t)nnew + 1u, sizeof(jb_bm));
    int32_t *widths = (int32_t *)calloc((size_t)nnew + 1u, sizeof(int32_t));
    uint8_t *exf = (uint8_t *)calloc((size_t)nin + nnew + 1u, 1);
    s->gb = (pgb_mq_cx *)calloc(65536, 1);
    s->gr = (pgb_mq_cx *)calloc(8192, 1);
    bool ok = a && fresh && widths && exf && s->gb && s->gr;
    if (ok && (f & 0x100u)) {
        for (uint32_t i = s->nrefs; i-- > 0;) {
            jb_seg *r = seg_find(j, s->refs[i]);
            if (r && r->type == 0 && r->gb && r->gr) {
                memcpy(s->gb, r->gb, 65536);
                memcpy(s->gr, r->gr, 8192);
                break;
            }
        }
    }
    pgb_mq m;
    if (!huff) pgb_mq_init(&m, d + jb_at(&b), len - jb_at(&b));
    else memset(&m, 0, sizeof(m));
    jb_text t;
    memset(&t, 0, sizeof(t));
    t.huff = huff; t.refine = true; t.corner = 1; t.rtpl = rtpl;
    memcpy(t.rat, rat, 4);
    t.syms = syms; t.fixed_id_bits = id_len;
    t.fs = &g_std[5]; t.ds = &g_std[7]; t.dt = &g_std[10];
    t.rdw = t.rdh = t.rdx = t.rdy = &g_std[14];
    t.rsize = &g_std[0];

    uint32_t n = 0;
    int64_t hh = 0;
    while (ok && n < nnew) {
        int32_t v = 0;
        if (txt_int(&t, &b, tdh, &m, a, IADH, &v) != JB_OK) { ok = false; break; }
        hh += v;
        if (hh < 0 || hh > 100000) { ok = false; break; }
        int64_t sw = 0, tot = 0;
        uint32_t first = n;
        for (;;) {
            jb_res r = txt_int(&t, &b, tdw, &m, a, IADW, &v);
            if (r == JB_OOB) break;
            if (r != JB_OK || n >= nnew) { ok = false; break; }
            sw += v;
            if (sw < 0 || sw > 1000000) { ok = false; break; }
            tot += sw;
            if (huff && !agg) {
                widths[n++] = (int32_t)sw;
                continue;
            }
            if (!agg) {
                ok = generic_region(j, &m, s->gb, sw, hh, tpl, false, at, NULL, &fresh[n]);
            } else {
                int32_t ninst = 0;
                if (txt_int(&t, &b, tagg, &m, a, IAAI, &ninst) != JB_OK || ninst < 0) { ok = false; break; }
                t.nsyms = nin + n;
                if (ninst == 1) {
                    int32_t rx, ry, rs = 0;
                    uint32_t id = huff ? jb_get(&b, id_len) : mq_iaid(&m, a);
                    if (id >= t.nsyms || txt_int(&t, &b, t.rdx, &m, a, IARDX, &rx) != JB_OK ||
                        txt_int(&t, &b, t.rdy, &m, a, IARDY, &ry) != JB_OK) { ok = false; break; }
                    pgb_mq local, *rm = &m;
                    size_t p = 0;
                    if (huff) {
                        if (huff_int(&b, t.rsize, &rs) != JB_OK || rs < 0) { ok = false; break; }
                        jb_align(&b);
                        p = jb_at(&b);
                        pgb_mq_init(&local, d + p, len - p);
                        rm = &local;
                    }
                    ok = refine_region(j, rm, s->gr, sw, hh, rtpl, false, rat, syms[id], rx, ry, &fresh[n]);
                    if (huff) b.pos = ((uint64_t)p + (uint64_t)rs) * 8u;
                } else {
                    t.ninst = (uint32_t)ninst;
                    ok = bm_new(j, &fresh[n], sw, hh, 0) && text_region(j, &t, &b, &m, a, s->gr, &fresh[n]);
                }
            }
            if (!ok) break;
            syms[nin + n] = &fresh[n];
            n++;
        }
        if (ok && huff && !agg) {
            /* The whole height class comes as one collective bitmap */
            int32_t size = 0;
            if (huff_int(&b, tbm, &size) != JB_OK || size < 0) { ok = false; break; }
            jb_align(&b);
            size_t p = jb_at(&b), used = 0;
            jb_bm all = { 0, 0, NULL };
            if (size == 0) {
                ok = bm_new(j, &all, tot, hh, 0);
                for (int y = 0; ok && y < all.h; y++) {
                    for (int x = 0; x < all.w; x++) all.d[(size_t)y * (size_t)all.w + (size_t)x] = (uint8_t)jb_get(&b, 1);
                    jb_align(&b);
                }
            } else {
                size_t lim = (size_t)size < len - p ? (size_t)size : len - p;
                ok = mmr_region(j, d + p, lim, tot, hh, &all, &used);
                b.pos = ((uint64_t)p + (uint64_t)size) * 8u;
            }
            int64_t x = 0;
            for (uint32_t i = first; ok && i < n; i++) {
                ok = bm_new(j, &fresh[i], widths[i], hh, 0);
                if (ok) bm_draw(&fresh[i], &all, -x, 0, 4);
                x += widths[i];
                syms[nin + i] = &fresh[i];
            }
            bm_free(&all);
        }
    }
    /* Exported symbols, as run lengths of alternating flags (6.5.10) */
    uint32_t i = 0, zero_runs = 0;
    for (int flag = 0; ok && i < nin + nnew; flag ^= 1) {
        int32_t run = 0;
        jb_res r = huff ? huff_int(&b, &g_std[0], &run) : mq_int(&m, a->c[IAEX], &run);
        if (r != JB_OK || run < 0 || (uint32_t)run > nin + nnew - i || (run == 0 && ++zero_runs > 1000)) { ok = false; break; }
        memset(exf + i, flag, (size_t)run);
        i += (uint32_t)run;
    }
    if (ok) {
        s->syms.s = (jb_bm *)calloc((size_t)nex + 1u, sizeof(jb_bm));
        ok = s->syms.s != NULL;
        for (i = 0; ok && i < nin + nnew && (uint32_t)s->syms.n < nex; i++) {
            if (!exf[i]) continue;
            jb_bm *o = &s->syms.s[s->syms.n];
            if (i >= nin) {
                *o = fresh[i - nin];
                fresh[i - nin].d = NULL;
            } else if (bm_new(j, o, syms[i]->w, syms[i]->h, 0)) {
                memcpy(o->d, syms[i]->d, (size_t)o->w * (size_t)o->h);
            } else {
                ok = false;
                break;
            }
            s->syms.n++;
        }
    }
    for (uint32_t k = 0; fresh && k < nnew; k++) free(fresh[k].d);
    free(fresh); free(widths); free(exf); free(syms);
    ints_free(a);
    return ok;
}

typedef struct jb_region { uint32_t w, h; int32_t x, y; int op; } jb_region;
static jb_region read_region(jb_bits *b) {
    jb_region r;
    r.w = jb_get(b, 32);
    r.h = jb_get(b, 32);
    r.x = (int32_t)jb_get(b, 32);
    r.y = (int32_t)jb_get(b, 32);
    r.op = (int)(jb_get(b, 8) & 7u);
    return r;
}

static bool seg_text(jb_dec *j, jb_seg *s, jb_bits *b, const jb_region *rg, jb_bm *out) {
    uint32_t f = jb_get(b, 16), hf = 0;
    jb_text t;
    memset(&t, 0, sizeof(t));
    t.huff = f & 1u; t.refine = f & 2u;
    t.log_strips = (f >> 2) & 3;
    t.corner = (f >> 4) & 3;
    t.transposed = (f >> 6) & 1;
    t.op = (f >> 7) & 3;
    t.ds_offset = (f >> 10) & 31;
    if (t.ds_offset > 15) t.ds_offset -= 32;
    t.rtpl = (f >> 15) & 1;
    if (t.huff) hf = jb_get(b, 16);
    if (t.refine && !t.rtpl) read_at(b, t.rat, 4);
    t.ninst = jb_get(b, 32);
    if (b->over) return false;
    uint32_t nsyms = 0;
    const jb_bm **syms = collect_syms(j, s, 0, &nsyms);
    if (!syms) return false;
    t.syms = syms;
    t.nsyms = nsyms;
    int id_len = log2_ceil(nsyms);
    jb_ints *a = ints_new(id_len);
    pgb_mq_cx *gr = (pgb_mq_cx *)calloc(8192, 1);
    jb_ids ids = {0};
    bool ok = a && gr;
    pgb_mq m;
    memset(&m, 0, sizeof(m));
    if (ok && t.huff) {
        static const uint8_t fs[4] = { 6, 7, 0, 0 }, ds[4] = { 8, 9, 10, 0 }, dt[4] = { 11, 12, 13, 0 }, rd[4] = { 14, 15, 0, 0 };
        int user = 0;
        t.fs = pick_table(j, s, fs[hf & 3u], &user);
        t.ds = pick_table(j, s, ds[(hf >> 2) & 3u], &user);
        t.dt = pick_table(j, s, dt[(hf >> 4) & 3u], &user);
        t.rdw = pick_table(j, s, rd[(hf >> 6) & 3u], &user);
        t.rdh = pick_table(j, s, rd[(hf >> 8) & 3u], &user);
        t.rdx = pick_table(j, s, rd[(hf >> 10) & 3u], &user);
        t.rdy = pick_table(j, s, rd[(hf >> 12) & 3u], &user);
        t.rsize = pick_table(j, s, (hf >> 14) & 1u ? 0 : 1, &user);
        /* Symbol ID codes (7.4.3.1.7): lengths coded with 35 run codes */
        jb_line rl[35];
        memset(rl, 0, sizeof(rl));
        for (int i = 0; i < 35; i++) rl[i].pre = (uint8_t)jb_get(b, 4);
        jb_table rt = { 35, rl };
        huff_assign(&rt);
        ids.order = (uint32_t *)calloc((size_t)nsyms + 1u, sizeof(uint32_t) + sizeof(uint8_t));
        ok = ids.order != NULL;
        uint8_t *lengths = ok ? (uint8_t *)(ids.order + nsyms) : NULL;
        for (uint32_t i = 0; ok && i < nsyms;) {
            int c = huff_line(b, &rt), rep = 1;
            uint8_t val = 0;
            if (c < 0) { ok = false; break; }
            if (c < 32) val = (uint8_t)c;
            else if (c == 32) { rep = (int)jb_get(b, 2) + 3; if (i == 0) { ok = false; break; } val = lengths[i - 1]; }
            else rep = c == 33 ? (int)jb_get(b, 3) + 3 : (int)jb_get(b, 7) + 11;
            while (rep-- > 0 && i < nsyms) lengths[i++] = val;
        }
        jb_align(b);
        if (ok) jb_ids_build(&ids, lengths, nsyms);
        t.ids = &ids;
    } else if (ok) {
        pgb_mq_init(&m, b->d + jb_at(b), b->len - jb_at(b));
    }
    if (ok) ok = bm_new(j, out, rg->w, rg->h, (f >> 9) & 1);
    /* A damaged region still shows the instances decoded before the error */
    if (ok) text_region(j, &t, b, &m, a, gr, out);
    free(ids.order);
    free(gr);
    free(syms);
    ints_free(a);
    return ok;
}

static bool seg_patterns(jb_dec *j, jb_seg *s, const uint8_t *d, size_t len) {
    jb_bits b = { d, len, 0, false };
    uint32_t f = jb_get(&b, 8);
    int pw = (int)jb_get(&b, 8), ph = (int)jb_get(&b, 8), tpl = (f >> 1) & 3;
    uint32_t gmax = jb_get(&b, 32);
    if (b.over || pw == 0 || ph == 0 || gmax > (1u << 20)) return false;
    jb_bm all = { 0, 0, NULL };
    int64_t w = ((int64_t)gmax + 1) * pw;
    bool ok;
    if (f & 1u) {
        size_t used;
        ok = mmr_region(j, d + 7, len - 7, w, ph, &all, &used);
    } else {
        int8_t at[8] = { (int8_t)-pw, 0, -3, -1, 2, -2, -2, -2 };
        pgb_mq_cx *cx = (pgb_mq_cx *)calloc(65536, 1);
        pgb_mq m;
        pgb_mq_init(&m, d + 7, len - 7);
        ok = cx && generic_region(j, &m, cx, w, ph, tpl, false, at, NULL, &all);
        free(cx);
    }
    s->syms.s = (jb_bm *)calloc((size_t)gmax + 1u, sizeof(jb_bm));
    if (!s->syms.s) ok = false;
    for (uint32_t i = 0; ok && i <= gmax; i++) {
        ok = bm_new(j, &s->syms.s[i], pw, ph, 0);
        if (!ok) break;
        s->syms.n++;
        bm_draw(&s->syms.s[i], &all, -(int64_t)i * pw, 0, 4);
    }
    bm_free(&all);
    return ok;
}

static bool seg_halftone(jb_dec *j, jb_seg *s, jb_bits *b, const jb_region *rg, jb_bm *out) {
    uint32_t f = jb_get(b, 8);
    uint32_t gw = jb_get(b, 32), gh = jb_get(b, 32);
    int32_t gx = (int32_t)jb_get(b, 32), gy = (int32_t)jb_get(b, 32);
    int64_t rx = jb_get(b, 16), ry = jb_get(b, 16);
    int tpl = (f >> 1) & 3, op = (f >> 4) & 7;
    jb_seg *pat = NULL;
    for (uint32_t i = 0; i < s->nrefs && !pat; i++) {
        jb_seg *r = seg_find(j, s->refs[i]);
        if (r && r->type == 16 && r->syms.n > 0) pat = r;
    }
    if (b->over || !pat || gw > 100000 || gh > 100000 || (uint64_t)gw * gh > j->budget || !bm_new(j, out, rg->w, rg->h, (f >> 7) & 1)) return false;
    if (gw == 0 || gh == 0) return true;
    int pw = pat->syms.s[0].w, ph = pat->syms.s[0].h, bpp = log2_ceil((uint32_t)pat->syms.n);
    jb_bm skip = { 0, 0, NULL }, plane = { 0, 0, NULL }, prev = { 0, 0, NULL };
    uint32_t *gray = (uint32_t *)calloc((size_t)gw * gh, sizeof(uint32_t));
    pgb_mq_cx *cx = (pgb_mq_cx *)calloc(65536, 1);
    bool ok = gray && cx;
#define GX(m_, n_) ((gx + (int64_t)(m_) * ry + (int64_t)(n_) * rx) >> 8)
#define GY(m_, n_) ((gy + (int64_t)(m_) * rx - (int64_t)(n_) * ry) >> 8)
    if (ok && (f & 8u)) {
        ok = bm_new(j, &skip, gw, gh, 0);
        for (int64_t mg = 0; ok && mg < gh; mg++) {
            for (int64_t ng = 0; ng < gw; ng++) {
                int64_t x = GX(mg, ng), y = GY(mg, ng);
                skip.d[mg * gw + ng] = x + pw <= 0 || x >= out->w || y + ph <= 0 || y >= out->h;
            }
        }
    }
    size_t p = jb_at(b);
    pgb_mq m;
    pgb_mq_init(&m, b->d + p, b->len - p);
    int8_t at[8] = { (int8_t)(tpl <= 1 ? 3 : 2), -1, -3, -1, 2, -2, -2, -2 };
    for (int k = bpp - 1; ok && k >= 0; k--) {
        if (f & 1u) {
            size_t used = 0;
            ok = mmr_region(j, b->d + p, b->len - p, gw, gh, &plane, &used);
            p += used;
        } else {
            ok = generic_region(j, &m, cx, gw, gh, tpl, false, at, skip.d ? &skip : NULL, &plane);
        }
        if (!ok) break;
        for (size_t i = 0; i < (size_t)gw * gh; i++) {
            if (prev.d) plane.d[i] ^= prev.d[i];
            gray[i] |= (uint32_t)plane.d[i] << k;
        }
        bm_free(&prev);
        prev = plane;
        plane.d = NULL;
    }
    for (int64_t mg = 0; ok && mg < gh; mg++) {
        for (int64_t ng = 0; ng < gw; ng++) {
            uint32_t g = gray[mg * gw + ng];
            if (g >= (uint32_t)pat->syms.n) g = (uint32_t)pat->syms.n - 1u;
            bm_draw(out, &pat->syms.s[g], GX(mg, ng), GY(mg, ng), op);
        }
    }
#undef GX
#undef GY
    bm_free(&plane);
    bm_free(&prev);
    bm_free(&skip);
    free(gray);
    free(cx);
    return ok;
}

static bool seg_generic(jb_dec *j, jb_bits *b, const jb_region *rg, jb_bm *out) {
    uint32_t f = jb_get(b, 8);
    int tpl = (f >> 1) & 3;
    if (f & 1u) {
        size_t p = jb_at(b), used;
        return mmr_region(j, b->d + p, b->len - p, rg->w, rg->h, out, &used);
    }
    int8_t at[24] = {0};
    bool ext = tpl == 0 && (f & 0x10u);
    read_at(b, at, ext ? 24 : (tpl == 0 ? 8 : 2));
    if (b->over || ext) return false;
    pgb_mq_cx *cx = (pgb_mq_cx *)calloc(65536, 1);
    if (!cx) return false;
    pgb_mq m;
    pgb_mq_init(&m, b->d + jb_at(b), b->len - jb_at(b));
    bool ok = generic_region(j, &m, cx, rg->w, rg->h, tpl, (f >> 3) & 1, at, NULL, out);
    free(cx);
    return ok;
}

static bool seg_refine(jb_dec *j, jb_seg *s, jb_bits *b, const jb_region *rg, jb_bm *out) {
    uint32_t f = jb_get(b, 8);
    int8_t at[4] = {0};
    if (!(f & 1u)) read_at(b, at, 4);
    if (b->over) return false;
    const jb_bm *ref = &j->page;
    int64_t dx = -(int64_t)rg->x, dy = -(int64_t)rg->y;
    for (uint32_t i = 0; i < s->nrefs; i++) {
        jb_seg *r = seg_find(j, s->refs[i]);
        if (r && r->bm.d) { ref = &r->bm; dx = dy = 0; }
    }
    pgb_mq_cx *cx = (pgb_mq_cx *)calloc(8192, 1);
    if (!cx) return false;
    pgb_mq m;
    pgb_mq_init(&m, b->d + jb_at(b), b->len - jb_at(b));
    bool ok = refine_region(j, &m, cx, rg->w, rg->h, f & 1, (f >> 1) & 1, at, ref, dx, dy, out);
    free(cx);
    return ok;
}

/* Code table segment (B.2) */
static bool seg_table(jb_seg *s, const uint8_t *d, size_t len) {
    jb_bits b = { d, len, 0, false };
    uint32_t f = jb_get(&b, 8);
    int ps = (int)((f >> 1) & 7) + 1, rs = (int)((f >> 4) & 7) + 1;
    int64_t low = (int32_t)jb_get(&b, 32), high = (int32_t)jb_get(&b, 32), cur = low;
    int cap = 0;
    while (!b.over) {
        if (s->tab.n + 4 > cap) {
            if (cap >= (1 << 20)) return false;
            cap = cap ? cap * 2 : 32;
            jb_line *n = (jb_line *)realloc(s->tab.l, (size_t)cap * sizeof(jb_line));
            if (!n) return false;
            s->tab.l = n;
        }
        if (cur >= high) break;
        jb_line *l = &s->tab.l[s->tab.n++];
        *l = (jb_line){ (uint8_t)jb_get(&b, ps), (uint8_t)jb_get(&b, rs), (int32_t)cur, 0, 0 };
        if (l->rng > 32) return false;
        cur += (int64_t)1 << l->rng;
    }
    if (b.over) return false;
    s->tab.l[s->tab.n++] = (jb_line){ (uint8_t)jb_get(&b, ps), 32, (int32_t)((uint32_t)low - 1u), 1, 0 };
    s->tab.l[s->tab.n++] = (jb_line){ (uint8_t)jb_get(&b, ps), 32, (int32_t)cur, 0, 0 };
    if (f & 1u) s->tab.l[s->tab.n++] = (jb_line){ (uint8_t)jb_get(&b, ps), 0, 0, 2, 0 };
    huff_assign(&s->tab);
    return !b.over;
}

static void seg_process(jb_dec *j, jb_seg *s, const uint8_t *d, size_t len) {
    jb_bits b = { d, len, 0, false };
    switch (s->type) {
        case 0: seg_symbols(j, s, d, len); return;
        case 16: seg_patterns(j, s, d, len); return;
        case 53: seg_table(s, d, len); return;
        case 48: {
            uint32_t w = jb_get(&b, 32), h = jb_get(&b, 32);
            jb_get(&b, 32);
            jb_get(&b, 32);
            uint32_t f = jb_get(&b, 8);
            if (b.over) return;
            if (h == 0xFFFFFFFFu) h = (uint32_t)j->pdf_h;
            bm_free(&j->page);
            bm_new(j, &j->page, w, h, (f >> 2) & 1);
            return;
        }
        default: break;
    }
    bool region = s->type == 4 || s->type == 6 || s->type == 7 || s->type == 20 || s->type == 22 || s->type == 23 ||
                  s->type == 36 || s->type == 38 || s->type == 39 || s->type == 40 || s->type == 42 || s->type == 43;
    if (!region) return;
    if (!j->page.d) bm_new(j, &j->page, j->pdf_w, j->pdf_h, 0);
    jb_region rg = read_region(&b);
    jb_bm out = { 0, 0, NULL };
    bool ok = false;
    if (!b.over && j->page.d) {
        if (s->type < 16) ok = seg_text(j, s, &b, &rg, &out);
        else if (s->type < 36) ok = seg_halftone(j, s, &b, &rg, &out);
        else if (s->type < 40) ok = seg_generic(j, &b, &rg, &out);
        else ok = seg_refine(j, s, &b, &rg, &out);
    }
    if (ok && (s->type & 3) != 0) bm_draw(&j->page, &out, rg.x, rg.y, rg.op);
    if (ok && (s->type & 3) == 0) s->bm = out;
    else bm_free(&out);
}

static void jb_segments(jb_dec *j, const uint8_t *d, size_t len) {
    jb_bits b = { d, len, 0, false };
    jb_seg **tail = &j->segs;
    while (*tail) tail = &(*tail)->next;
    while (jb_at(&b) + 11 <= len) {
        jb_seg *s = (jb_seg *)calloc(1, sizeof(*s));
        if (!s) return;
        s->num = jb_get(&b, 32);
        uint32_t f = jb_get(&b, 8);
        s->type = (int)(f & 63u);
        uint32_t n = jb_get(&b, 3);
        if (n < 7) {
            jb_get(&b, 5);
        } else {
            n = jb_get(&b, 29);
            if (n > len) { free(s); return; }
            b.pos += (uint64_t)((n + 8u) / 8u) * 8u;
        }
        int rsz = s->num <= 256 ? 8 : (s->num <= 65536 ? 16 : 32);
        if ((uint64_t)n * (uint64_t)rsz > (uint64_t)(len - jb_at(&b)) * 8u ||
            !(s->refs = (uint32_t *)calloc((size_t)n + 1u, sizeof(uint32_t)))) { free(s); return; }
        s->nrefs = n;
        for (uint32_t i = 0; i < n; i++) s->refs[i] = jb_get(&b, rsz);
        jb_get(&b, (f & 64u) ? 32 : 8);
        uint32_t dl = jb_get(&b, 32);
        if (b.over) { seg_free(s); return; }
        size_t at = jb_at(&b), left = len - at, size = dl < left ? dl : left;
        uint8_t *patched = NULL;
        if (dl == 0xFFFFFFFFu && left > 18) {
            /* Unknown length (7.2.7): runs up to an end marker followed by the row count */
            uint8_t m0 = (d[at + 17] & 1u) ? 0x00 : 0xFF, m1 = (d[at + 17] & 1u) ? 0x00 : 0xAC;
            for (size_t i = 18; i + 6 <= left; i++) {
                if (d[at + i] == m0 && d[at + i + 1] == m1) {
                    size = i + 6;
                    patched = (uint8_t *)malloc(size);
                    if (patched) {
                        memcpy(patched, d + at, size);
                        memcpy(patched + 4, d + at + i + 2, 4);
                    }
                    break;
                }
            }
        }
        *tail = s;
        tail = &s->next;
        seg_process(j, s, patched ? patched : d + at, size);
        free(patched);
        b.pos = (uint64_t)(at + size) * 8u;
        if (s->type == 49 || s->type == 51) return;
    }
}

int pgb_decode_jbig2(const uint8_t *src, size_t len, const uint8_t *globals, size_t globals_len,
                     int width, int height, uint8_t **out_data, size_t *out_len) {
    if (width <= 0 || height <= 0 || (int64_t)width * height > (int64_t)JB_MAX_AREA) return -1;
    pthread_once(&g_std_once, std_build);
    jb_dec j;
    memset(&j, 0, sizeof(j));
    j.pdf_w = width;
    j.pdf_h = height;
    j.budget = (uint64_t)1 << 30;
    /* Some producers leave the standalone file header (D.4) in front of the segments */
    static const uint8_t file_id[8] = { 0x97, 0x4A, 0x42, 0x32, 0x0D, 0x0A, 0x1A, 0x0A };
    if (len > 13 && memcmp(src, file_id, 8) == 0) {
        size_t skip = (src[8] & 2u) ? 9 : 13;
        src += skip;
        len -= skip;
    }
    if (globals) jb_segments(&j, globals, globals_len);
    jb_segments(&j, src, len);
    size_t stride = ((size_t)width + 7u) / 8u;
    uint8_t *out = j.page.d ? (uint8_t *)malloc(stride * (size_t)height) : NULL;
    if (out) {
        /* JBIG2 stores black as 1, PDF samples as 0 */
        memset(out, 0xFF, stride * (size_t)height);
        for (int y = 0; y < height && y < j.page.h; y++) {
            const uint8_t *row = j.page.d + (size_t)y * (size_t)j.page.w;
            for (int x = 0; x < width && x < j.page.w; x++) {
                if (row[x]) out[(size_t)y * stride + (size_t)(x >> 3)] &= (uint8_t)~(0x80u >> (x & 7));
            }
        }
        *out_data = out;
        *out_len = stride * (size_t)height;
    }
    bm_free(&j.page);
    while (j.segs) { jb_seg *n = j.segs->next; seg_free(j.segs); j.segs = n; }
    return out ? 0 : -1;
}
