#include "pgb_internal.h"
#include "pgb_modes.h"
#include "pgb_words.h"
#include <unistd.h>
#include <stdarg.h>

/* ============================================================================
 * Content Stream Interpreter, Form XObject Cache, Type 1/2/3 Shadings,
 * and Streaming Parallel-Inflate SIMD Box-Filter Giant Image Downsampler.
 * ============================================================================ */

/* Tells one outline on the page from another: 128 bits of its points and of its filling rule */
typedef struct outline_key { uint64_t a, b; } outline_key;

/* Refcounted Copy-on-Write 8-bit mask buffer (eliminates eager W*H malloc+memcpy on q/Q!) */
typedef struct pgb_mask_ref {
    outline_key cut[4];     /* outlines already cut out of it, the last ones: cutting them again changes nothing */
    uint32_t n_cut;
    uint32_t refs;
    size_t size;
    int x0, y0, bw, bh;     /* pixel bbox of data[] (bw*bh bytes; bw==0||bh==0 => empty 1-byte mask) */
    bool flat;              /* data[] is three rows: see pgb_clip_flat_row */
    bool has_box;           /* box[] = pixels that are not zero, x0 y0 x1 y1 in surface coords; computed on demand */
    int box[4];
    bool thin;              /* it is a rectangle with a side within a pixel, and edge[] is where it ends, x0 y0 x1 y1 */
    float edge[4];
    uint32_t id, up[PGB_RIM_UP]; /* see pgb_rim */
    pgb_rim *_Atomic rim;   /* made when it is first asked for */
    uint8_t data[];
} pgb_mask_ref;

/* Bytes held by masks. Nested `q` with a different clip on each level could otherwise take all the memory. */
#define PGB_MASK_BYTES_MAX ((size_t)1 << 30)
static atomic_size_t g_mask_bytes;

/* First character of a font name that is an object number: the fonts of /ExtGState have no name */
#define FONT_BY_NUMBER '\x01'

static uint32_t mask_new_id(void) {
    static atomic_uint last;
    const uint32_t id = (atomic_fetch_add_explicit(&last, 1u, memory_order_relaxed) + 1u) * 0x9E3779B1u;
    return id ? id : 1u;
}

static inline pgb_mask_ref *mask_ref_alloc(size_t n) {
    pgb_mask_ref *m = (pgb_mask_ref *)malloc(sizeof(pgb_mask_ref) + n);
    if (m) {
        m->refs = 1;
        m->size = n;
        m->x0 = m->y0 = m->bw = m->bh = 0;
        m->has_box = m->flat = m->thin = false;
        m->n_cut = 0;
        m->id = mask_new_id();
        memset(m->up, 0, sizeof(m->up));
        atomic_init(&m->rim, NULL);
        atomic_fetch_add_explicit(&g_mask_bytes, n, memory_order_relaxed);
    }
    return m;
}

static inline pgb_mask_ref *mask_ref_alloc_box(int x0, int y0, int bw, int bh) {
    if (bw <= 0 || bh <= 0) {
        pgb_mask_ref *m = mask_ref_alloc(1);
        if (m) {
            m->data[0] = 0;
            m->has_box = true;
            m->box[0] = m->box[1] = m->box[2] = m->box[3] = 0;
        }
        return m;
    }
    pgb_mask_ref *m = mask_ref_alloc((size_t)bw * (size_t)bh);
    if (m) {
        m->x0 = x0;
        m->y0 = y0;
        m->bw = bw;
        m->bh = bh;
    }
    return m;
}

static inline pgb_mask_ref *mask_ref_alloc_flat(int x0, int y0, int bw, int bh) {
    pgb_mask_ref *m = mask_ref_alloc_box(x0, y0, bw, 3);
    if (m) {
        m->bh = bh;
        m->flat = true;
    }
    return m;
}

static inline const uint8_t *mask_ref_row(const pgb_mask_ref *m, int y) {
    return m->data + (size_t)(m->flat ? pgb_clip_flat_row(y, m->bh) : y) * (size_t)m->bw;
}

static inline pgb_mask_ref *mask_ref_retain(pgb_mask_ref *m) {
    if (m) m->refs++;
    return m;
}

static void rim_free(pgb_rim *rim);

static void mask_drop_rim(pgb_mask_ref *m) { rim_free(atomic_exchange_explicit(&m->rim, NULL, memory_order_relaxed)); }

static inline void mask_ref_release(pgb_mask_ref *m) {
    if (m && --m->refs == 0) {
        atomic_fetch_sub_explicit(&g_mask_bytes, m->size, memory_order_relaxed);
        mask_drop_rim(m);
        free(m);
    }
}

typedef struct rim_room { pgb_rim_px *px; size_t n, cap; } rim_room;

/* The pixels of a row that are neither 0 nor 255 */
static bool rim_scan(const uint8_t *row, int n, int x0, rim_room *to) {
    for (int x = 0; x < n;) {
        for (; x + 32 <= n; x += 32) {
            uint64_t v[4];
            memcpy(v, row + x, sizeof(v));
            if ((v[0] | v[1] | v[2] | v[3]) != 0u && (v[0] & v[1] & v[2] & v[3]) != UINT64_MAX) break;
        }
        const int end = PGB_MIN(x + 32, n);
        if (to->n + 32u > to->cap) {
            pgb_rim_px *const more = (pgb_rim_px *)realloc(to->px, (to->cap * 2u + 128u) * sizeof(*more));
            if (!more) return false;
            to->px = more;
            to->cap = to->cap * 2u + 128u;
        }
#if (defined(__GNUC__) || defined(__clang__)) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        for (; x + 8 <= end; x += 8) {
            const uint64_t ones = 0x0101010101010101u, low = 0x7F7F7F7F7F7F7F7Fu;
            uint64_t v;
            memcpy(&v, row + x, sizeof(v));
            const uint64_t off = v ^ (v >> 7 & ones) * 255u; /* how far each byte is from the nearer of 0 and 255 */
            for (uint64_t in = (((off & low) + low) | off) & ~low; in; in &= in - 1u) {
                const int k = __builtin_ctzll(in) >> 3;
                to->px[to->n++] = (pgb_rim_px){ .x = (uint32_t)(x0 + x + k), .a = row[x + k] };
            }
        }
#endif
        for (; x < end; x++) {
            to->px[to->n] = (pgb_rim_px){ .x = (uint32_t)(x0 + x), .a = row[x] };
            to->n += (uint8_t)(row[x] + 1u) > 1u;
        }
    }
    return true;
}

const pgb_rim_band *pgb_rim_find(pgb_rim *rim, int band) {
    pgb_rim_band *made = (pgb_rim_band *)calloc(1, sizeof(*made));
    if (!made) return NULL;
    rim_room room = { 0 };
    const int from = band * PGB_RIM_ROWS;
    bool ok = true;
    for (int k = 0; k < PGB_RIM_ROWS; k++) {
        const int y = from + k;
        if (ok && y < rim->h) ok = rim_scan(rim->of + (size_t)(rim->flat ? pgb_clip_flat_row(y, rim->h) : y) * (size_t)rim->w, rim->w, rim->x0, &room);
        made->row[k + 1] = (uint32_t)room.n;
    }
    made->px = room.px;
    pgb_rim_band *was = NULL;
    if (ok && atomic_compare_exchange_strong_explicit(&rim->band[band], &was, made, memory_order_acq_rel, memory_order_acquire)) return made;
    free(made->px);
    free(made);
    return was;
}

static void rim_free(pgb_rim *rim) {
    if (!rim) return;
    for (int i = 0; i <= rim->h / PGB_RIM_ROWS; i++) {
        pgb_rim_band *const b = atomic_load_explicit(&rim->band[i], memory_order_relaxed);
        if (b) free(b->px);
        free(b);
    }
    free(rim);
}

const float *pgb_mask_ref_edges(const pgb_mask_ref *m) { return m->thin ? m->edge : NULL; }

/* The same rectangle is the same clip, however it came to be: what is known of the inside of its pixels goes on */
static uint32_t rect_id(const float e[4]) {
    uint64_t v = 0x9E3779B97F4A7C15ULL;
    for (int k = 0; k < 4; k++) {
        uint32_t bits;
        memcpy(&bits, &e[k], sizeof(bits));
        v = (v ^ bits) * 0x9FB21C651E98DF25ULL;
        v ^= v >> 32;
    }
    return (uint32_t)v ? (uint32_t)v : 1u;
}

/* What the mask is now: a rectangle that ends there, or something else */
static void mask_is_rect(pgb_mask_ref *m, bool rect, float x0, float y0, float x1, float y1) {
    const float e[4] = { x0, y0, x1, y1 };
    m->thin = false;
    memcpy(m->edge, e, sizeof(e));
    for (int k = 0; k < 4; k++) m->thin |= rect && fabsf(e[k] - rintf(e[k])) > 1.0f / 512.0f;
    if (m->thin && !atomic_load_explicit(&m->rim, memory_order_relaxed)) m->id = rect_id(e);
}

pgb_rim *pgb_mask_ref_rim(pgb_mask_ref *m) {
    pgb_rim *rim = atomic_load_explicit(&m->rim, memory_order_acquire);
    if (rim) return rim;
    const int h = m->bw > 0 && m->bh > 0 ? m->bh : 0;
    pgb_rim *const made = (pgb_rim *)calloc(1, sizeof(*made) + (size_t)(h / PGB_RIM_ROWS + 1) * sizeof(made->band[0]));
    if (!made) return NULL;
    made->of = m->data;
    made->id = m->id;
    memcpy(made->up, m->up, sizeof(made->up));
    made->x0 = m->x0; made->y0 = m->y0;
    made->w = m->bw; made->h = h;
    made->flat = m->flat;
    if (atomic_compare_exchange_strong_explicit(&m->rim, &rim, made, memory_order_acq_rel, memory_order_acquire)) return made;
    free(made);
    return rim;
}

/* `m` is what `key`, or something without one, leaves of a clip that was `id`, cut out of `up`. 0: there was none */
static void mask_comes_from(pgb_mask_ref *m, uint32_t id, const uint32_t up[PGB_RIM_UP], const outline_key *key) {
    uint32_t was[PGB_RIM_UP] = { id };
    memcpy(was + 1, up, sizeof(was) - sizeof(was[0]));
    memcpy(m->up, was, sizeof(m->up));
    if (key) {
        uint64_t v = (key->a ^ ((uint64_t)id << 32 | id)) * 0x9FB21C651E98DF25ULL;
        v = (v ^ v >> 32 ^ key->b) * 0xD6E8FEB86659FD93ULL;
        m->id = (uint32_t)(v >> 32) ? (uint32_t)(v >> 32) : 1u;
    } else {
        m->id = mask_new_id();
    }
}

pgb_mask_ref *pgb_mask_ref_retain(pgb_mask_ref *m) { return mask_ref_retain(m); }
void pgb_mask_ref_release(pgb_mask_ref *m) { mask_ref_release(m); }
size_t pgb_mask_ref_bytes(const pgb_mask_ref *m) { return m ? m->size : 0; }

/* Copy surface's active clip (full or bounded) into a dense full W*H destination buffer. */
static inline void surf_copy_clip_to_full(const pgb_surface *s, uint8_t *dst_full) {
    size_t npx = (size_t)s->w * (size_t)s->h;
    if (!s->clip) { memset(dst_full, 255, npx); return; }
    if (!s->clip_bounded) { memcpy(dst_full, s->clip, npx); return; }
    memset(dst_full, 0, npx);
    for (int y = 0; y < s->clip_h; y++) {
        memcpy(dst_full + (size_t)(s->clip_y0 + y) * (size_t)s->w + (size_t)s->clip_x0,
               s->clip + (size_t)(s->clip_flat ? pgb_clip_flat_row(y, s->clip_h) : y) * (size_t)s->clip_w, (size_t)s->clip_w);
    }
}

/* Copy surface's active clip restricted to sub-rectangle [nx0..nx0+nbw) x [ny0..ny0+nbh) into dst (nbw*nbh bytes). */
static inline void surf_copy_clip_subrect(const pgb_surface *s, int nx0, int ny0, int nbw, int nbh, uint8_t *dst) {
    if (nbw <= 0 || nbh <= 0) return;
    if (!s->clip) { memset(dst, 255, (size_t)nbw * (size_t)nbh); return; }
    int ox0, oy0, ox1, oy1;
    pgb_surf_clip_bounds(s, &ox0, &oy0, &ox1, &oy1);
    int ix0 = PGB_MAX(nx0, ox0), iy0 = PGB_MAX(ny0, oy0);
    int ix1 = PGB_MIN(nx0 + nbw, ox1), iy1 = PGB_MIN(ny0 + nbh, oy1);
    if (ix0 >= ix1 || iy0 >= iy1) {
        memset(dst, 0, (size_t)nbw * (size_t)nbh);
        return;
    }
    if (ix0 > nx0 || iy0 > ny0 || ix1 < nx0 + nbw || iy1 < ny0 + nbh) {
        memset(dst, 0, (size_t)nbw * (size_t)nbh);
    }
    int src_stride = s->clip_bounded ? s->clip_w : s->w;
    int src_xoff = s->clip_bounded ? (ix0 - s->clip_x0) : ix0;
    int src_yoff = s->clip_bounded ? (iy0 - s->clip_y0) : iy0;
    int cw = ix1 - ix0;
    for (int y = 0; y < iy1 - iy0; y++) {
        memcpy(dst + (size_t)(iy0 - ny0 + y) * (size_t)nbw + (size_t)(ix0 - nx0),
               s->clip + (size_t)(s->clip_flat ? pgb_clip_flat_row(src_yoff + y, s->clip_h) : src_yoff + y) * (size_t)src_stride + (size_t)src_xoff, (size_t)cw);
    }
}

enum { FLAT_FROM = 4096 }; /* pixels of a mask, for it to be worth keeping as three rows */

/* What the clip of `s` lets through of the box, and of an upright rectangle in it, as a flat mask of three rows; false if
 * it is not one */
static bool surf_cut_flat(const pgb_surface *s, const pgb_path *rect, pgb_mat box_ctm, int x0, int y0, int bw, int bh, uint8_t *rows) {
    if (s->clip && !s->clip_flat) return false;
    for (int i = 0; s->clip && i < 3; i++) surf_copy_clip_subrect(s, x0, i < 2 ? y0 + i : y0 + bh - 1, bw, 1, rows + (size_t)i * (size_t)bw);
    return pgb_raster_clip_mask_flat(rect, box_ctm, bw, bh, rows, s->clip != NULL);
}

/* Clips `s` to a rectangle too, in the box given, with a new mask that is returned; NULL if there is no memory */
static uint8_t *surf_cut_box(pgb_surface *s, const pgb_path *rect, pgb_mat ctm, int x0, int y0, int bw, int bh, int nthreads) {
    const pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)x0, -(double)y0 };
    const pgb_mat box_ctm = x0 == 0 && y0 == 0 ? ctm : pgb_mat_mul(ctm, shift);
    const size_t n = (size_t)bw * (size_t)bh;
    uint8_t *mask;
    if (n >= FLAT_FROM && bh > 3 && (!s->clip || s->clip_flat) && (mask = (uint8_t *)malloc((size_t)bw * 3u))) {
        if (surf_cut_flat(s, rect, box_ctm, x0, y0, bw, bh, mask)) {
            pgb_surf_set_clip_box(s, mask, x0, y0, bw, bh, true);
            return mask;
        }
        free(mask);
    }
    if (!(mask = (uint8_t *)malloc(n))) return NULL;
    const bool had = s->clip != NULL;
    if (had) surf_copy_clip_subrect(s, x0, y0, bw, bh, mask);
    pgb_raster_clip_mask_mt(rect, box_ctm, false, bw, bh, mask, had, nthreads);
    if (x0 == 0 && y0 == 0 && bw == s->w && bh == s->h) pgb_surf_set_clip_full(s, mask);
    else pgb_surf_set_clip_box(s, mask, x0, y0, bw, bh, false);
    return mask;
}

/* ============================================================================
 * ISO 32000-1 §11.3.5 Complete Float Blend Modes & Theorem 6 (F, A, R) Group Plane
 * ============================================================================ */
#include "pgb_planes.inc"

typedef struct gs_state {
    pgb_mat ctm;
    double ctm_scale;     /* cached pgb_mat_scale(ctm), updated only on init/cm */
    float fr, fg, fb;     /* fill RGB */
    float sr, sg, sb;     /* stroke RGB */
    float ca, CA;         /* fill alpha, stroke alpha */
    double lw;
    int line_cap;
    int line_join;
    double miter_limit;   /* ISO 32000-1 §8.4.3.5 default 10.0 */
    double dash[32];
    const double *dash_long; /* the pattern when it has more than 32 numbers; belongs to the document */
    int dash_len;
    double dash_phase;
    pgb_blend_mode bm;
    int text_render_mode; /* ISO 32000-1 §9.3.6 Tr: 0..7, default 0 */
    bool letters_add_up;  /* /TK false (§9.3.8): each glyph is an object, seen through those that lie on it */
    double tc, tw, tz, tl, trise;
    bool fill_is_pat, stroke_is_pat;
    bool fill_none, stroke_none; /* with *_is_pat: a space whose colorants are all /None, which leaves no mark */
    char fill_pat_name[64], stroke_pat_name[64];
    /* Where the pattern was selected: forms that inherit it have other resources and another space */
    const pgb_obj *fill_pat_res, *stroke_pat_res;
    pgb_mat fill_pat_base, stroke_pat_base;
    /* Text font (§9.3.1), kept here only while a deeper `q` level is active */
    char saved_font[64];
    double saved_font_size;
    char fill_cs_name[64];
    char stroke_cs_name[64];
    const uint8_t *smask;         /* active W*H soft mask bytes (points to smask_ref->data or smask_cache) */
    pgb_mask_ref *smask_ref;      /* owned CoW refcounted smask (NULL if borrowed from cache or none) */
    pgb_mask_ref *saved_clip_ref; /* O(1) CoW refcounted clip saved on `q` */
    bool lt_saved_clip;           /* true when `q` deferred lt materialization */
    uint32_t again;               /* how many more times it was saved, as it was */
    bool clip_is_rect;    /* true when surf->clip is an exact axis-aligned rectangle [clip_x0..clip_x1]x[clip_y0..clip_y1] */
    float clip_x0, clip_y0, clip_x1, clip_y1;
} gs_state;

static inline const double *gs_dash(const gs_state *g) { return g->dash_len > 32 ? g->dash_long : g->dash; }
static void gs_set_dash(pgb_doc *doc, gs_state *g, const double *v, int n, double phase) {
    g->dash_long = n > 32 ? pgb_keep_dash(doc, v, n) : NULL;
    if (n > 32 && !g->dash_long) n = 32;
    memcpy(g->dash, v, (size_t)(n < 32 ? n : 32) * sizeof(double));
    g->dash_len = n;
    g->dash_phase = phase;
}

static inline void gs_init_default(gs_state *g, pgb_mat ctm) {
    memset(g, 0, sizeof(*g));
    g->ctm = ctm;
    g->ctm_scale = pgb_mat_scale(ctm);
    g->ca = 1.0f;
    g->CA = 1.0f;
    g->lw = 1.0;
    g->miter_limit = 10.0;
    g->bm = PGB_BM_NORMAL;
    g->tz = 100.0;
}

#include "pgb_field.inc"
#include "pgb_support.inc"
typedef struct layer_tree layer_tree;
typedef struct render_ctx {
    layer_tree *tree; /* or NULL: what is laid is only being found out */
    pgb_field *field;
    bool field_error;
    bool repeat_do, proved_opaque, proved_stamp;
    int proof_num, proof_attempts;
    size_t proof_off;
    double stamp[4];
    /* At most one self-contained coloured pattern period owned by this page.
     * Sampling phase, clipping and alpha are deliberately outside the cache. */
    pgb_surface period;
    int period_num;
    size_t period_off;
    pgb_doc *doc;
    pgb_surface *surf;
    const pgb_obj *resources;
    const pgb_obj *def_for; /* the resources that `def` comes from */
    pgb_cs *def[3];         /* what stands for gray, RGB and CMYK there; NULL: themselves */
    pgb_mat page_to_dev;
    int nthreads;
    int depth;

    gs_state *stk;          /* grows on demand, see gs_push_room */
    int sp, stk_cap;
    int lost_q;             /* `q` that did not fit: their `Q` must not pop anything */
    int sp_floor, oc_floor; /* in a form drawn in place, what Q and EMC cannot take from whoever draws it */
    gs_state stk_small[6];
    bool as_shape;          /* what is painted is wanted, not how opaque it is */
    bool uncolored;         /* PaintType 2 cells and d1 glyphs ignore colour operators (§8.7.3.3) */

    pgb_mask_ref *clip_ref; /* owned CoW clip mask (surf->clip == clip_ref ? clip_ref->data : ext_clip.clip) */
    pgb_mask_ref *seen_mask[4]; /* cached masks for repeated axis-aligned rectangular clips */
    float seen_box[4][4];
    bool seen_valid[4];
    unsigned seen_next;
    pgb_clip_state ext_clip; /* optional read-only inherited clip from caller */

    pgb_path path;
    bool clip_pending;
    pgb_async *spare; /* work for the other cores while this one goes alone; may be NULL */
    bool at_start;    /* of a content stream that comes in waves */
    bool clip_eo;

    /* Streaming lifetime-telescoping clip-paint engine (optional) */
    pgb_clip_lt *lt;
    int lt_base_sp;
    bool letter;            /* what is drawn is a glyph of a Type 3 font */
    bool lt_is_box;         /* rc->lt began over no clip, and has cut nothing but this upright rectangle */
    int lt_box_paints;      /* what has been painted since then */
    float lt_box[4];
    bool lt_has_reach;      /* what all of its clips leave is within this, in pixels of the page */
    double lt_reach[4];
    /* Clips over a mask, one after another, since the last q, Q or session of rc->lt; one is opened on that mask when they
     * reach lt_run_need, which doubles each time it gathers too few to pay */
    int lt_run, lt_run_need, lt_session;
    bool surf_is_uniform;
    pgb_later *later; /* or NULL. What waits to be drawn; anything it does not take draws it first */
    bool later_waits, later_goes_on; /* there may be some; more text may come after this content */

    /* Parametric (F, A, R) transparency group plane when rendering /I false or /K true group */
    pgb_group_plane *grp;

    /* Deferred first-write background clear (eliminates redundant 45 MB memset on 4000px zoom!) */
    bool bg_pending;
    uint32_t bg_rgba;
    pgb_paper *paper; /* or being done meanwhile */

    /* Text state & text clipping path (ISO 32000-1 §9.3.6 Tr 4..7) */
    bool in_text;
    pgb_mat tm;
    pgb_mat tlm;
    double font_size;
    char font_name[64];
    pgb_path text_clip_path;
    bool has_text_clip;
    pgb_surface t3_obj; /* reusable full-page scratch surface for Type 3 pattern fills */

    /* Per-context resolved /Resources /Font cache (avoids 20k-1.4M redundant PDF object parses!) */
    const pgb_obj *cached_fdict_res;
    pgb_obj *cached_fdict_obj;
    bool cached_fdict_owned;
    char cached_font_name[64];
    pgb_obj *cached_font_obj;
    bool cached_font_owned;
    bool cached_font_is_t3;

    /* Cached neutral ExtGState names for O(1) neutral-op invariance */
    char neutral_gs[8][32];
    int n_neutral_gs;
    const pgb_obj *neutral_gs_res;

    /* Cached named thread-safe color spaces for parallel IR slices (CalRGB, CalGray, Lab, ICC, Indexed) */
    const pgb_obj *ir_cs_for;
    char ir_cs_names[16][32];
    pgb_cs *ir_cs_objs[16];
    int ir_n_cs;

    /* Optional Content Group (OCG) nesting state */
    uint8_t oc_stack[64];
    int oc_sp;
    int oc_hidden_depth;

    /* Content token operand stack (persistent across streaming chunks!) */
    double nums[64];
    int n_nums;
    double *arr_nums;       /* grows on demand, see arr_push */
    int n_arr_nums, arr_cap;
    bool in_array;
    pgb_mat arr_tm;         /* tm where the array starts */
    char prev_name[64];
    char last_name[256];
    uint8_t str_buf[4096];
    uint8_t *str_more;      /* the string instead, once one did not fit */
    size_t str_len, str_cap;
    bool has_str;
    pgb_tj_adj tj[512];   /* numeric elements of the current TJ array */
    int n_tj;
    bool by_letter;       /* only the first letter of the string is shown now */

    /* Deferred stroke batch for parallel band rasterization (guiones + abismo!) */
    pgb_stroke_seg *stroke_batch;
    size_t stroke_len, stroke_cap;
    uint16_t *ink_fine; /* what micro-dash batches left on the surface, in 1/256: see pgb_raster_stroke_batch_ex */
    uint8_t *md_flushed; /* lazy per-pixel flush watermark when small figures interrupt a micro-dash batch */
    uint8_t md_seq;

    /* Exact 4x4 subpixel bitmask batch for same-color opaque round-cap zero-length strokes (ISO 32000 §8.4.3.3) */
    pgb_room hair_room;     /* what hairlines add up in, kept from one path to the next */
    uint16_t *dot_mask;
    bool dot_active;
    uint8_t dot_r, dot_g, dot_b;
    int dot_y0, dot_y1;
    int dot_x0, dot_x1;
    bool dot_specks;        /* the pending ones are in `specks`, not in dot_mask */
    struct speck_px *specks;
    uint32_t *specks_in;    /* the pixels that have any, while they are few; past that, the whole box is looked at */
    uint32_t n_specks_in;
    struct speck_tab *speck_tab;

    /* Reusable parallel IR slice pool (eliminates 2,500+ realloc/free cycles on abismo/cebolla) */
    struct ir_slice *ir_pool;
    uint8_t *ir_bridges;
    int wave_depth;    /* waves being replayed inside another */

    /* What the last chunk left halfway: a token, or a whole statement. It goes on in the next one */
    uint8_t *tail;
    size_t tail_cap;
    bool in_comment; /* the last chunk ended inside one */
    /* Inline image whose end has not come yet, from after its BI: the data may span chunks, slices or /Contents */
    uint8_t *bi_buf;
    size_t bi_len, bi_cap;
    pgb_data_end bi_end; /* how far its end has been looked for */
    size_t tail_len;
} render_ctx;

typedef struct bg_clear_ctx {
    uint8_t *rgba;
    int w, h, band_h;
    uint32_t px_u32;
    uint8_t mono_byte;
    bool is_mono;
} bg_clear_ctx;

static void bg_clear_band_task(int bidx, int wid, void *v) {
    (void)wid;
    const bg_clear_ctx *c = (const bg_clear_ctx *)v;
    int y0 = bidx * c->band_h;
    int y1 = y0 + c->band_h;
    if (y1 > c->h) y1 = c->h;
    size_t npx = (size_t)(y1 - y0) * (size_t)c->w;
    uint8_t *dst = c->rgba + (size_t)y0 * (size_t)c->w * 4u;
    if (c->is_mono) {
        memset(dst, c->mono_byte, npx * 4u);
    } else {
        uint32_t *p32 = (uint32_t *)dst;
        uint32_t col = c->px_u32;
        size_t i = 0;
#if PGB_ARM64
        uint32x4_t vc = vdupq_n_u32(col);
        for (; i + 8 <= npx; i += 8) {
            vst1q_u32(p32 + i, vc);
            vst1q_u32(p32 + i + 4, vc);
        }
#endif
        for (; i < npx; i++) p32[i] = col;
    }
}

static void ensure_bg_cleared(render_ctx *rc) {
    if (PGB_LIKELY(!rc->bg_pending)) return;
    rc->bg_pending = false;
    if (rc->paper) { pgb_paper_ready_all(rc->paper); return; }
    int w = rc->surf->w, h = rc->surf->h;
    uint8_t br = (uint8_t)(rc->bg_rgba >> 24);
    uint8_t bg = (uint8_t)(rc->bg_rgba >> 16);
    uint8_t bb = (uint8_t)(rc->bg_rgba >> 8);
    uint8_t ba = (uint8_t)(rc->bg_rgba);
    bool is_mono = (br == bg && bg == bb && bb == ba);
    uint8_t px[4] = { br, bg, bb, ba };
    uint32_t px_u32;
    memcpy(&px_u32, px, 4);
    size_t npx = (size_t)w * (size_t)h;
    const uint64_t clear_work = (uint64_t)npx / 4u;
    if (pgb_parallel_worth(clear_work, rc->nthreads)) {
        int bh = 128;
        int nb = (h + bh - 1) / bh;
        bg_clear_ctx bctx = { rc->surf->rgba, w, h, bh, px_u32, br, is_mono };
        pgb_parallel_for_work(nb, rc->nthreads, clear_work, bg_clear_band_task, &bctx);
    } else if (is_mono) {
        memset(rc->surf->rgba, br, npx * 4u);
    } else {
        uint32_t *p32 = (uint32_t *)rc->surf->rgba;
        for (size_t i = 0; i < npx; i++) p32[i] = px_u32;
    }
}

static inline void ensure_bg_for_later(render_ctx *rc) {
    if (PGB_UNLIKELY(rc->bg_pending)) {
        if (rc->later && !rc->grp && !rc->surf->rgba16) {
            pgb_later_set_clear(rc->later, rc->bg_rgba, rc->paper);
            rc->bg_pending = false;
            rc->later_waits = true;
        } else {
            ensure_bg_cleared(rc);
        }
    }
}

/* What comes covers all of the page */
static inline void bg_not_needed(render_ctx *rc) {
    /* The old overwrite test tolerates a tiny uncovered margin and nearly
     * opaque alpha. Continuous integration must have a defined backdrop. */
    if (rc->field && rc->bg_pending) { ensure_bg_for_later(rc); return; }
    if (rc->bg_pending && rc->paper) pgb_paper_give_up(rc->paper);
    rc->bg_pending = false;
}

static inline bool path_covers_full_surface_opaque_rect(const pgb_path *path, pgb_mat ctm,
                                                        int W, int H) {
    if (path->has_deferred_cubics || path->subs_len != 1 || path->subs[0].count != 4) return false;
    const pgb_pt *p = path->pts + path->subs[0].start;
    double tx[4], ty[4];
    double minx = 1e30, miny = 1e30, maxx = -1e30, maxy = -1e30;
    for (int i = 0; i < 4; i++) {
        pgb_mat_apply(ctm, p[i].x, p[i].y, &tx[i], &ty[i]);
        if (tx[i] < minx) minx = tx[i];
        if (tx[i] > maxx) maxx = tx[i];
        if (ty[i] < miny) miny = ty[i];
        if (ty[i] > maxy) maxy = ty[i];
    }
    bool aa = ((fabs(tx[0] - tx[1]) < 1e-4 && fabs(ty[1] - ty[2]) < 1e-4 &&
                fabs(tx[2] - tx[3]) < 1e-4 && fabs(ty[3] - ty[0]) < 1e-4) ||
               (fabs(ty[0] - ty[1]) < 1e-4 && fabs(tx[1] - tx[2]) < 1e-4 &&
                fabs(ty[2] - ty[3]) < 1e-4 && fabs(tx[3] - tx[0]) < 1e-4));
    return aa && minx <= 0.0001 && miny <= 0.0001 && maxx >= (double)W - 0.0001 && maxy >= (double)H - 0.0001;
}

static inline bool path_is_axis_aligned_rect(const pgb_path *path, pgb_mat ctm,
                                             float *ox0, float *oy0, float *ox1, float *oy1) {
    if (path->has_deferred_cubics || path->subs_len != 1) return false;
    uint32_t n = path->subs[0].count;
    if (n < 4 || n > 256) return false;
    const pgb_pt *p = path->pts + path->subs[0].start;
    double tx[256], ty[256];
    double minx = 1e30, maxx = -1e30, miny = 1e30, maxy = -1e30;
    for (uint32_t i = 0; i < n; i++) {
        pgb_mat_apply(ctm, p[i].x, p[i].y, &tx[i], &ty[i]);
        if (tx[i] < minx) minx = tx[i];
        if (tx[i] > maxx) maxx = tx[i];
        if (ty[i] < miny) miny = ty[i];
        if (ty[i] > maxy) maxy = ty[i];
    }
    double w = maxx - minx, h = maxy - miny;
    if (w <= 1e-3 || h <= 1e-3) return false;
    double area2 = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t j = (i + 1 == n) ? 0 : (i + 1);
        bool on_side = ((fabs(tx[i] - minx) < 1e-2 && fabs(tx[j] - minx) < 1e-2) ||
                        (fabs(tx[i] - maxx) < 1e-2 && fabs(tx[j] - maxx) < 1e-2) ||
                        (fabs(ty[i] - miny) < 1e-2 && fabs(ty[j] - miny) < 1e-2) ||
                        (fabs(ty[i] - maxy) < 1e-2 && fabs(ty[j] - maxy) < 1e-2));
        if (!on_side) return false;
        area2 += tx[i] * ty[j] - tx[j] * ty[i];
    }
    double rect_area = w * h;
    if (fabs(0.5 * fabs(area2) - rect_area) > 1e-3 * rect_area + 1e-2) return false;
    *ox0 = (float)minx; *oy0 = (float)miny;
    *ox1 = (float)maxx; *oy1 = (float)maxy;
    return true;
}

static inline void dot_4x4_clip_bounds(int W, int H, bool has_rect_clip,
                                       float rx0, float ry0, float rx1, float ry1,
                                       int *ogx0, int *ogx1, int *ogy0, int *ogy1) {
    int cgx0 = 0, cgx1 = W * 4 - 1, cgy0 = 0, cgy1 = H * 4 - 1;
    if (has_rect_clip) {
        int rx0i = pgb_iceilf(rx0 * 4.0f - 0.5f);
        int rx1i = pgb_ifloorf(rx1 * 4.0f - 0.5f);
        int ry0i = pgb_iceilf(ry0 * 4.0f - 0.5f);
        int ry1i = pgb_ifloorf(ry1 * 4.0f - 0.5f);
        if (rx0i > cgx0) cgx0 = rx0i;
        if (rx1i < cgx1) cgx1 = rx1i;
        if (ry0i > cgy0) cgy0 = ry0i;
        if (ry1i < cgy1) cgy1 = ry1i;
    }
    *ogx0 = cgx0; *ogx1 = cgx1; *ogy0 = cgy0; *ogy1 = cgy1;
}

static inline bool ctm_is_isotropic(pgb_mat m) {
    double n1 = m.a * m.a + m.b * m.b;
    double n2 = m.c * m.c + m.d * m.d;
    double dot = m.a * m.c + m.b * m.d;
    double tol = 1e-6 * (n1 + n2 + 1e-18);
    return fabs(n1 - n2) <= tol && fabs(dot) <= tol;
}

static inline void stamp_dot_4x4_subpx(uint16_t *mask, int W, float scx, float scy,
                                       float r4, float r2_16,
                                       int cgx0, int cgx1, int cgy0, int cgy1,
                                       int *dy0, int *dy1) {
    /* Single-site fast path: when diameter < 0.25 px (r4 < 0.5 subpixels),
     * at most ONE 4x4 lattice site (nearest integer) can ever lie inside the disk! */
    if (PGB_LIKELY(r4 < 0.5f)) {
        float sx = scx + 0.5f;
        int gx = (int)sx; if ((float)gx > sx) gx--;
        if (gx < cgx0 || gx > cgx1) return;
        float sy = scy + 0.5f;
        int gy = (int)sy; if ((float)gy > sy) gy--;
        if (gy < cgy0 || gy > cgy1) return;
        float dx = (float)gx - scx, dy = (float)gy - scy;
        if (dx * dx + dy * dy <= r2_16) {
            int iy = gy >> 2;
            if (iy < *dy0) *dy0 = iy;
            if (iy + 1 > *dy1) *dy1 = iy + 1;
            mask[(size_t)iy * (size_t)W + (size_t)(gx >> 2)] |=
                (uint16_t)(1u << (((gy & 3) << 2) | (gx & 3)));
        }
        return;
    }
    float fx0 = scx - r4, fx1 = scx + r4;
    if (fx1 < (float)cgx0 || fx0 > (float)cgx1) return;
    float fy0 = scy - r4, fy1 = scy + r4;
    if (fy1 < (float)cgy0 || fy0 > (float)cgy1) return;
    int gx0 = (int)fx0; if ((float)gx0 < fx0) gx0++;
    int gx1 = (int)fx1; if ((float)gx1 > fx1) gx1--;
    if (gx0 < cgx0) gx0 = cgx0;
    if (gx1 > cgx1) gx1 = cgx1;
    if (gx0 > gx1) return;
    int gy0 = (int)fy0; if ((float)gy0 < fy0) gy0++;
    int gy1 = (int)fy1; if ((float)gy1 > fy1) gy1--;
    if (gy0 < cgy0) gy0 = cgy0;
    if (gy1 > cgy1) gy1 = cgy1;
    if (gy0 > gy1) return;
    int py0 = gy0 >> 2, py1 = (gy1 >> 2) + 1;
    if (py0 < *dy0) *dy0 = py0;
    if (py1 > *dy1) *dy1 = py1;
    for (int gy = gy0; gy <= gy1; gy++) {
        float dy = (float)gy - scy;
        float dy2 = dy * dy;
        int iy = gy >> 2;
        int sy = gy & 3;
        uint16_t *mrow = mask + (size_t)iy * (size_t)W;
        for (int gx = gx0; gx <= gx1; gx++) {
            float dx = (float)gx - scx;
            if (dx * dx + dy2 <= r2_16) {
                mrow[gx >> 2] |= (uint16_t)(1u << ((sy << 2) | (gx & 3)));
            }
        }
    }
}

/* Exact adjugate quadratic form ||adj(A)(z - c)||^2 <= r_u^2 * det(A)^2
 * for non-isotropic / sheared / reflected CTMs (zero division by det(A)). */
static inline void stamp_dot_4x4_ellipse(uint16_t *mask, int W, float scx, float scy,
                                         pgb_mat A, double r_u,
                                         int cgx0, int cgx1, int cgy0, int cgy1,
                                         int *dy0, int *dy1) {
    double det = A.a * A.d - A.b * A.c;
    if (fabs(det) <= 1e-18) return;
    double ex4 = 4.0 * r_u * hypot(A.a, A.c);
    double ey4 = 4.0 * r_u * hypot(A.b, A.d);
    double rhs = (4.0 * r_u * det) * (4.0 * r_u * det);
    double fx0 = (double)scx - ex4, fx1 = (double)scx + ex4;
    if (fx1 < (double)cgx0 || fx0 > (double)cgx1) return;
    double fy0 = (double)scy - ey4, fy1 = (double)scy + ey4;
    if (fy1 < (double)cgy0 || fy0 > (double)cgy1) return;
    int gx0 = pgb_iceil(fx0), gx1 = pgb_ifloor(fx1);
    if (gx0 < cgx0) gx0 = cgx0;
    if (gx1 > cgx1) gx1 = cgx1;
    if (gx0 > gx1) return;
    int gy0 = pgb_iceil(fy0), gy1 = pgb_ifloor(fy1);
    if (gy0 < cgy0) gy0 = cgy0;
    if (gy1 > cgy1) gy1 = cgy1;
    if (gy0 > gy1) return;
    int py0 = gy0 >> 2, py1 = (gy1 >> 2) + 1;
    if (py0 < *dy0) *dy0 = py0;
    if (py1 > *dy1) *dy1 = py1;
    for (int gy = gy0; gy <= gy1; gy++) {
        double dy = (double)gy - (double)scy;
        int iy = gy >> 2;
        int sy = gy & 3;
        uint16_t *mrow = mask + (size_t)iy * (size_t)W;
        for (int gx = gx0; gx <= gx1; gx++) {
            double dx = (double)gx - (double)scx;
            double u = A.d * dx - A.c * dy;
            double v = -A.b * dx + A.a * dy;
            if (u * u + v * v <= rhs) {
                mrow[gx >> 2] |= (uint16_t)(1u << ((sy << 2) | (gx & 3)));
            }
        }
    }
}

/* Specks: round dots of up to a pixel and tiny squares, one after the other in the same opaque colour. Together they
 * cover the union of all, not each a part of what the others left. For each pixel, the exact area of each one in it,
 * added, and which of 8 x 8 samples they hold: how much they lie on one another is told by the samples. All in whole
 * numbers, so the order they are added in changes nothing */
typedef struct speck_px { uint64_t held; uint32_t area, hits; } speck_px; /* area in 1/65536 of a pixel */
typedef struct speck { uint64_t held; uint32_t area, hits; uint16_t x, y; } speck;
enum { SPECK_AT = 64 }; /* places told apart in a pixel, each way */
typedef struct speck_shape { uint64_t held[4]; uint32_t area[4]; uint8_t hits[4]; bool made; } speck_shape; /* in 2 x 2 pixels */
typedef struct speck_tab { double r; bool whole; speck_shape at[SPECK_AT * SPECK_AT]; } speck_tab;

static void speck_shape_make(speck_shape *s, double cx, double cy, double r) {
    enum { CUTS = 32 };
    memset(s, 0, sizeof(*s));
    const double h = 2.0 * r / CUTS;
    double area[4] = { 0.0, 0.0, 0.0, 0.0 };
    for (int k = 0; k < CUTS; k++) { /* cut in rows; those that go across y = 1 are cut there */
        const double ya = cy - r + k * h, yb = ya + h, half = sqrt(fmax(r * r - (ya + 0.5 * h - cy) * (ya + 0.5 * h - cy), 0.0));
        const double up = fmin(fmax(1.0 - ya, 0.0), h), left = fmax(fmin(cx + half, 1.0) - (cx - half), 0.0);
        area[0] += up * left;
        area[1] += up * (2.0 * half - left);
        area[2] += (yb - ya - up) * left;
        area[3] += (yb - ya - up) * (2.0 * half - left);
    }
    double sum = 0.0, near_d = 1e30;
    int near_i = 0;
    for (int k = 0; k < 4; k++) sum += area[k];
    for (int i = 0; i < 256; i++) {
        const int gx = i & 15, gy = i >> 4, q = (gy >> 3) * 2 + (gx >> 3);
        const double dx = (gx + 0.5) / 8.0 - cx, dy = (gy + 0.5) / 8.0 - cy, d = dx * dx + dy * dy;
        if (d <= r * r) s->held[q] |= 1ull << ((gy & 7) * 8 + (gx & 7));
        if (d < near_d) { near_d = d; near_i = i; }
    }
    if (!(s->held[0] | s->held[1] | s->held[2] | s->held[3])) { /* between the samples: the nearest one stands for it */
        const int gx = near_i & 15, gy = near_i >> 4;
        s->held[(gy >> 3) * 2 + (gx >> 3)] = 1ull << ((gy & 7) * 8 + (gx & 7));
    }
    for (int k = 0; k < 4; k++) {
        s->hits[k] = (uint8_t)__builtin_popcountll(s->held[k]);
        s->area[k] = (uint32_t)(area[k] * (M_PI * r * r / sum) * 65536.0 + 0.5);
    }
    s->made = true;
}

/* The shape of a dot for each place of its centre. It starts in the pixel before, if that is in the first half of its own */
static inline void speck_tab_make(speck_tab *t, int i) {
    const int ax = i % SPECK_AT, ay = i / SPECK_AT;
    if (!t->at[i].made) speck_shape_make(&t->at[i], (double)ax / SPECK_AT + (ax * 2 < SPECK_AT), (double)ay / SPECK_AT + (ay * 2 < SPECK_AT), t->r);
}
static bool speck_tab_for(speck_tab **t, double r) {
    if (*t && (*t)->r == r) return true;
    if (!*t && !(*t = (speck_tab *)malloc(sizeof(speck_tab)))) return false;
    memset(*t, 0, sizeof(speck_tab));
    (*t)->r = r;
    return true;
}
static void speck_tab_row(int row, int wid, void *v) {
    (void)wid;
    for (int i = 0; i < SPECK_AT; i++) speck_tab_make((speck_tab *)v, row * SPECK_AT + i);
}

/* What a dot leaves in each pixel, or a rectangle no larger than one. How many pixels, up to 4 */
static inline int specks_of_dot(speck_tab *t, double x, double y, int W, int H, speck out[4]) {
    if (!(x > -1.0 && y > -1.0 && x < W + 1.0 && y < H + 1.0)) return 0;
    const int qx = (int)((x + 2.0) * SPECK_AT + 0.5), qy = (int)((y + 2.0) * SPECK_AT + 0.5), ax = qx % SPECK_AT, ay = qy % SPECK_AT;
    const int x0 = qx / SPECK_AT - 2 - (ax * 2 < SPECK_AT), y0 = qy / SPECK_AT - 2 - (ay * 2 < SPECK_AT);
    if (PGB_UNLIKELY(!t->whole)) speck_tab_make(t, ay * SPECK_AT + ax);
    const speck_shape *s = &t->at[ay * SPECK_AT + ax];
    int n = 0;
    for (int k = 0; k < 4; k++) {
        const int px = x0 + (k & 1), py = y0 + (k >> 1);
        if (s->area[k] == 0 || (unsigned)px >= (unsigned)W || (unsigned)py >= (unsigned)H) continue;
        out[n++] = (speck){ s->held[k], s->area[k], s->hits[k], (uint16_t)px, (uint16_t)py };
    }
    return n;
}
/* Which of the 16 samples from `at` on fall in [a, b), or the nearest */
static inline uint32_t speck_side(double a, double b, int at) {
    const int i = 32 - (int)(32.5 - (a - at) * 8.0), j = PGB_MIN(32 - (int)(32.5 - (b - at) * 8.0), 16); /* rounded up */
    if (i < j) return ((1u << (j - i)) - 1u) << i;
    return 1u << PGB_MIN((int)((0.5 * (a + b) - at) * 8.0), 15);
}
static inline int specks_of_rect(double x0, double y0, double x1, double y1, int W, int H, speck out[4]) {
    if (!(x1 > 0.0 && y1 > 0.0 && x0 < W && y0 < H)) return 0;
    const int bx = (int)(x0 + 2.0) - 2, by = (int)(y0 + 2.0) - 2; /* it measures 1 at most */
    const uint32_t cols = speck_side(x0, x1, bx), rows = speck_side(y0, y1, by);
    int n = 0;
    for (int k = 0; k < 4; k++) {
        const int px = bx + (k & 1), py = by + (k >> 1);
        const double w = PGB_MIN(x1, px + 1.0) - PGB_MAX(x0, (double)px), h = PGB_MIN(y1, py + 1.0) - PGB_MAX(y0, (double)py);
        if (!(w > 0.0 && h > 0.0) || (unsigned)px >= (unsigned)W || (unsigned)py >= (unsigned)H) continue;
        const uint64_t c = (cols >> ((k & 1) * 8)) & 255u;
        const uint32_t q = (rows >> ((k >> 1) * 8)) & 255u;
        uint64_t held = 0;
        for (int i = 0; i < 8; i++) if ((q >> i) & 1u) held |= c << (i * 8);
        out[n] = (speck){ held, (uint32_t)(w * h * 65536.0 + 0.5), (uint32_t)__builtin_popcountll(held), (uint16_t)px, (uint16_t)py };
        if (out[n].area) n++;
    }
    return n;
}

/* The largest page for which something is kept beside each pixel. It is touched only where there are marks */
#define PLANE_MOST_PX ((int64_t)64 << 20)

/* A round pen of up to a pixel, opaque: its dots are specks, and so are the tiny squares filled with it at hand */
static bool pen_is_fine(const gs_state *g, double lw, int W, int H) {
    const double wpx = lw * g->ctm_scale;
    return g->line_cap == 1 && wpx > 0.0 && wpx <= 1.0 && g->dash_len == 0 && g->CA >= 0.999f && ctm_is_isotropic(g->ctm) &&
           (int64_t)W * (int64_t)H <= PLANE_MOST_PX && W < 65536 && H < 65536;
}
/* An open line shorter than 1/20 of a pixel is a dot at its middle; one of no length, whether it is closed or not */
static inline bool line_is_speck(const pgb_pt *p, uint32_t n, bool closed, double scale) {
    bool still = true;
    for (uint32_t k = 1; k < n && still; k++) still = p[k].x == p[0].x && p[k].y == p[0].y;
    if (still) return n > 1 || closed;
    const double dx = ((double)p[n - 1].x - p[0].x) * scale, dy = ((double)p[n - 1].y - p[0].y) * scale;
    return n == 2 && !closed && (dx * dx + dy * dy) * 400.0 <= 1.0;
}
static inline int specks_of_line(speck_tab *t, const pgb_pt *p, uint32_t n, pgb_mat m, int W, int H, speck out[4]) {
    const pgb_pt q = n == 2 ? p[1] : p[0];
    const double mx = 0.5 * ((double)p[0].x + q.x), my = 0.5 * ((double)p[0].y + q.y);
    return specks_of_dot(t, m.a * mx + m.c * my + m.e, m.b * mx + m.d * my + m.f, W, H, out);
}
/* An upright rectangle that measures no more than a pixel on the page */
static inline bool box_is_speck(const pgb_pt *p, uint32_t n, pgb_mat m, double box[4]) {
    if (n == 5 && p[4].x == p[0].x && p[4].y == p[0].y) n = 4;
    if (n != 4 || !((m.b == 0.0 && m.c == 0.0) || (m.a == 0.0 && m.d == 0.0))) return false;
    if (!((p[0].x == p[1].x && p[1].y == p[2].y && p[2].x == p[3].x && p[3].y == p[0].y) ||
          (p[0].y == p[1].y && p[1].x == p[2].x && p[2].y == p[3].y && p[3].x == p[0].x))) return false;
    const double ax = m.a * p[0].x + m.c * p[0].y + m.e, ay = m.b * p[0].x + m.d * p[0].y + m.f;
    const double bx = m.a * p[2].x + m.c * p[2].y + m.e, by = m.b * p[2].x + m.d * p[2].y + m.f;
    box[0] = PGB_MIN(ax, bx); box[1] = PGB_MIN(ay, by); box[2] = PGB_MAX(ax, bx); box[3] = PGB_MAX(ay, by);
    return box[2] - box[0] <= 1.0 && box[3] - box[1] <= 1.0;
}

static inline void rc_apply_clip(render_ctx *rc) {
    if (rc->clip_ref) {
        pgb_mask_ref *m = rc->clip_ref;
        if (!m->flat && m->x0 == 0 && m->y0 == 0 && m->bw == rc->surf->w && m->bh == rc->surf->h) {
            pgb_surf_set_clip_full(rc->surf, m->data);
        } else {
            pgb_surf_set_clip_box(rc->surf, m->data, m->x0, m->y0, m->bw, m->bh, m->flat);
        }
        rc->surf->clip_of = m;
    } else {
        pgb_surf_restore_clip(rc->surf, rc->ext_clip);
    }
}

enum { SPECKS_IN = 1 << 16 };
static inline void flush_speck(render_ctx *rc, const uint32_t ink[3], int x, int y, size_t at) {
    speck_px *q = &rc->specks[at];
    if (q->area == 0) return;
    float cov = (float)q->area * (1.0f / 65536.0f);
    if (q->hits) cov *= (float)__builtin_popcountll(q->held) / (float)q->hits;
    if (cov > 1.0f || q->held == UINT64_MAX) cov = 1.0f;
    *q = (speck_px){ 0, 0, 0 };
    uint32_t sa = (uint32_t)(cov * 255.0f + 0.5f);
    if (rc->surf->clip) {
        sa = (sa * pgb_surf_clip_px(rc->surf, x, y) + 127u) / 255u;
        if (sa == 0u) return;
    }
    const uint32_t inv = 255u - sa;
    uint8_t *dp = rc->surf->rgba + at * 4u;
    for (int k = 0; k < 3; k++) dp[k] = (uint8_t)((ink[k] * sa + dp[k] * inv + 127u) / 255u);
    dp[3] = (uint8_t)(sa + (dp[3] * inv + 127u) / 255u);
}
static void flush_specks(render_ctx *rc) {
    const uint32_t W = (uint32_t)rc->surf->w;
    pgb_surface_mark_dirty(rc->surf, rc->dot_x0, rc->dot_y0, rc->dot_x1, rc->dot_y1);
    const uint32_t ink[3] = { rc->dot_r, rc->dot_g, rc->dot_b };
    if (rc->specks_in && rc->n_specks_in < SPECKS_IN) {
        for (uint32_t i = 0; i < rc->n_specks_in; i++) flush_speck(rc, ink, (int)(rc->specks_in[i] % W), (int)(rc->specks_in[i] / W), rc->specks_in[i]);
    } else {
        for (int y = rc->dot_y0; y < rc->dot_y1; y++)
            for (int x = rc->dot_x0; x < rc->dot_x1; x++) flush_speck(rc, ink, x, y, (size_t)y * W + (size_t)x);
    }
    rc->n_specks_in = 0;
}

#include "pgb_run.inc"

/* Draws what waits, before something else is painted or the clip changes */
static void later_settle(render_ctx *rc) {
    if (!rc->later_waits) return;
    run_close(rc);
    rc->later_waits = false;
    pgb_later_settle(rc->later);
    if (rc->field && rc->field->n && !field_render(rc->field,rc->nthreads)) {
        rc->field_error=true;
        rc->field->n=0;
    }
}

/* Something else is painted over the rectangles: they wait with it, as one more job, if there is a list */
static void field_close(render_ctx *rc) {
    pgb_field *const f=rc->field;
    run_close(rc);
    if (!f || !f->n) return;
    if (rc->later && !rc->grp && !rc->surf->rgba16 && f->n<=FIELD_LIMIT && f->surface==rc->surf &&
        pgb_later_field(rc->later,rc->surf,field_rects(f),f->n,NULL)) { f->n=0; return; }
    if (rc->later && !rc->grp && !rc->surf->rgba16 && f->flat && f->n>FIELD_LIMIT && f->surface==rc->surf) {
        const field_ink ink=f->many[0].ink;
        const pgb_clip_state clip=pgb_surf_save_clip(rc->surf); /* set after them, as in field_render */
        pgb_path all;
        pgb_path_init(&all);
        pgb_surf_clear_clip(rc->surf);
        const bool waits=field_union(f,&all) &&
            pgb_later_fill(rc->later,rc->surf,NULL,&all,pgb_mat_ident(),false,(float)ink.c[0],(float)ink.c[1],(float)ink.c[2],1.f,PGB_BM_NORMAL,NULL,NULL,NULL);
        pgb_surf_restore_clip(rc->surf,clip);
        pgb_path_free(&all);
        if (waits) { f->n=0; return; }
    }
    later_settle(rc);
}

static void flush_dot_batch(render_ctx *rc) {
    if (rc->dot_active) later_settle(rc);
    if (rc->dot_active && rc->dot_specks) {
        ensure_bg_cleared(rc);
        pgb_surface_begin_u8_write(rc->surf);
        flush_specks(rc);
        rc->dot_active = rc->dot_specks = false;
        rc->dot_y0 = rc->surf->h;
        rc->dot_x0 = rc->surf->w;
        rc->dot_y1 = rc->dot_x1 = 0;
        rc->surf_is_uniform = false;
        return;
    }
    if (!rc->dot_active || !rc->dot_mask) return;
    ensure_bg_cleared(rc);
    pgb_surface_begin_u8_write(rc->surf);
    int W = rc->surf->w, H = rc->surf->h;
    int y0 = rc->dot_y0 < 0 ? 0 : rc->dot_y0;
    int y1 = rc->dot_y1 > H ? H : rc->dot_y1;
    int x0 = rc->dot_x0 < 0 ? 0 : rc->dot_x0;
    int x1 = rc->dot_x1 > W ? W : rc->dot_x1;
    pgb_surface_mark_dirty(rc->surf, x0, y0, x1, y1);
    uint8_t cr = rc->dot_r, cg = rc->dot_g, cb = rc->dot_b;
    const gs_state *g = &rc->stk[rc->sp];
    const uint8_t *clip = (!g->clip_is_rect) ? rc->surf->clip : NULL;
    for (int y = y0; y < y1; y++) {
        uint16_t *mrow = rc->dot_mask + (size_t)y * (size_t)W;
        uint8_t *drow = rc->surf->rgba + (size_t)y * (size_t)W * 4u;
        int rcx0 = 0, rcx1 = W;
        const uint8_t *crow = clip ? pgb_surf_clip_row(rc->surf, y, &rcx0, &rcx1) : NULL;
        for (int x = x0; x < x1; x++) {
            uint16_t m = mrow[x];
            if (!m) continue;
            mrow[x] = 0;
            uint32_t cv = 255u;
            if (clip) {
                if (!crow || x < rcx0 || x >= rcx1) continue;
                cv = (uint32_t)crow[x - rcx0];
                if (cv == 0u) continue;
            }
            uint8_t *dp = drow + (size_t)x * 4u;
            if (m == 0xFFFFu && cv == 255u) {
                dp[0] = cr; dp[1] = cg; dp[2] = cb; dp[3] = 255;
            } else {
                uint32_t pop = (uint32_t)__builtin_popcount((unsigned)m);
                uint32_t sa = (pop * 255u + 8u) >> 4;
                if (cv < 255u) sa = (sa * cv + 127u) / 255u;
                if (sa == 0) continue;
                if (sa == 255u) {
                    dp[0] = cr; dp[1] = cg; dp[2] = cb; dp[3] = 255;
                } else {
                    uint32_t inv = 255u - sa;
                    uint32_t sr = (cr * sa + 128u); sr = (sr + (sr >> 8)) >> 8;
                    uint32_t sg = (cg * sa + 128u); sg = (sg + (sg >> 8)) >> 8;
                    uint32_t sb = (cb * sa + 128u); sb = (sb + (sb >> 8)) >> 8;
                    uint32_t t0 = dp[0] * inv + 128u; dp[0] = (uint8_t)(sr + ((t0 + (t0 >> 8)) >> 8));
                    uint32_t t1 = dp[1] * inv + 128u; dp[1] = (uint8_t)(sg + ((t1 + (t1 >> 8)) >> 8));
                    uint32_t t2 = dp[2] * inv + 128u; dp[2] = (uint8_t)(sb + ((t2 + (t2 >> 8)) >> 8));
                    uint32_t t3 = dp[3] * inv + 128u; dp[3] = (uint8_t)(sa + ((t3 + (t3 >> 8)) >> 8));
                }
            }
        }
    }
    rc->dot_active = false;
    rc->dot_y0 = H;
    rc->dot_y1 = 0;
    rc->dot_x0 = W;
    rc->dot_x1 = 0;
    rc->surf_is_uniform = false;
}

/* A curve that strays from a line less than 1/25 of a pixel is that line */
static inline double straight_tol_of(const gs_state *g) { return PGB_STRAIGHT_PX / (g->ctm_scale + 1e-9); }

static inline void flush_stroke_batch(render_ctx *rc) {
    if (PGB_UNLIKELY(rc->dot_active)) flush_dot_batch(rc);
    if (rc->stroke_len > 0) {
        later_settle(rc);
        ensure_bg_cleared(rc);
        pgb_surface_begin_u8_write(rc->surf);
        pgb_raster_stroke_batch_ex(rc->surf, rc->stroke_batch, rc->stroke_len,
                                   0, 0, rc->surf->w, rc->surf->h, rc->md_flushed, &rc->ink_fine, rc->nthreads);
        rc->stroke_len = 0;
        rc->md_seq = 0;
        if (rc->md_flushed) { free(rc->md_flushed); rc->md_flushed = NULL; }
    }
}

/* The same, when what comes next may wait too, or paints nothing: they join what waits if they can */
static void flush_stroke_batch_later(render_ctx *rc) {
    if (rc->stroke_len) field_close(rc);
    if (rc->stroke_len > 0 && !rc->dot_active && !rc->md_flushed && !rc->grp && !rc->surf->rgba16 && rc->later) {
        ensure_bg_for_later(rc);
        if (pgb_later_segs(rc->later, rc->surf, rc->clip_ref, rc->stroke_batch, rc->stroke_len)) {
            rc->later_waits = true;
            rc->stroke_len = 0;
            rc->md_seq = 0;
            return;
        }
    }
    flush_stroke_batch(rc);
}

/* Flush pending micro-dash segments only inside [bx0,bx1)x[by0,by1) so disjoint figures never split abutting bands. */
static void flush_stroke_batch_box(render_ctx *rc, int bx0, int by0, int bx1, int by1) {
    if (PGB_UNLIKELY(rc->dot_active)) flush_dot_batch(rc);
    if (rc->stroke_len == 0) return;
    int W = rc->surf->w, H = rc->surf->h;
    if (bx0 < 0) bx0 = 0;
    if (by0 < 0) by0 = 0;
    if (bx1 > W) bx1 = W;
    if (by1 > H) by1 = H;
    if (!rc->stroke_batch[0].is_micro_dash || rc->stroke_batch[0].wpx < 1.0f || rc->md_seq >= 254u ||
        rc->stroke_len >= 65536u) {
        flush_stroke_batch(rc);
        return;
    }
    if (bx0 >= bx1 || by0 >= by1) return;
    if ((uint64_t)(bx1 - bx0) * (uint64_t)(by1 - by0) * 2ULL >= (uint64_t)W * (uint64_t)H) {
        flush_stroke_batch(rc);
        return;
    }
    if (!rc->md_flushed) {
        rc->md_flushed = (uint8_t *)calloc((size_t)W * (size_t)H, 1);
        if (!rc->md_flushed) { flush_stroke_batch(rc); return; }
    }
    later_settle(rc);
    ensure_bg_cleared(rc);
    pgb_surface_begin_u8_write(rc->surf);
    pgb_raster_stroke_batch_ex(rc->surf, rc->stroke_batch, rc->stroke_len,
                               bx0, by0, bx1, by1, rc->md_flushed, &rc->ink_fine, rc->nthreads);
    rc->md_seq++;
    for (int y = by0; y < by1; y++) {
        memset(rc->md_flushed + (size_t)y * (size_t)W + (size_t)bx0, rc->md_seq, (size_t)(bx1 - bx0));
    }
}

bool pgb_path_dev_box(const pgb_path *path, pgb_mat m, double pad, int W, int H, int box[4]) {
    if (!path || path->pts_len == 0) return false;
    double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
    for (size_t i = 0; i < path->pts_len; i++) {
        double x, y;
        pgb_mat_apply(m, path->pts[i].x, path->pts[i].y, &x, &y);
        if (!isfinite(x) || !isfinite(y)) continue;
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
    }
    if (x0 > x1 || y0 > y1) return false;
    box[0] = (int)pgb_clampd(floor(x0 - pad), 0.0, (double)W);
    box[1] = (int)pgb_clampd(floor(y0 - pad), 0.0, (double)H);
    box[2] = (int)pgb_clampd(ceil(x1 + pad), 0.0, (double)W);
    box[3] = (int)pgb_clampd(ceil(y1 + pad), 0.0, (double)H);
    return box[2] > box[0] && box[3] > box[1];
}

/* Saving or restoring the state paints nothing, and pending dashes already carry their place and colour: keeping them
 * together lets neighbouring strips of one colour meet without a seam. Dots do depend on the clip of the moment. */
static inline void flush_before_state_change(render_ctx *rc) {
    if (rc->dot_active || (rc->stroke_len > 0 && !rc->stroke_batch[0].is_micro_dash)) flush_stroke_batch_later(rc);
}

static inline void flush_stroke_batch_for_path(render_ctx *rc, const pgb_path *path, pgb_mat ctm, double pad) {
    if (PGB_UNLIKELY(rc->stroke_len > 0 && rc->stroke_batch[0].is_micro_dash && !rc->clip_pending && !rc->grp)) {
        if (PGB_UNLIKELY(rc->dot_active)) flush_dot_batch(rc);
        int pbox[4];
        if (pgb_path_dev_box(path, ctm, pad, rc->surf->w, rc->surf->h, pbox)) {
            flush_stroke_batch_box(rc, pbox[0], pbox[1], pbox[2], pbox[3]);
        }
        return;
    }
    flush_stroke_batch_later(rc);
}

enum { LT_RUN_NEED = 8, LT_BOX_PAINTS = 64 };

static uint8_t *lt_mask_room(void *to, int x0, int y0, int w, int h) {
    pgb_mask_ref **m = (pgb_mask_ref **)to;
    mask_ref_release(*m);
    *m = mask_ref_alloc_box(x0, y0, w, h);
    return *m ? (*m)->data : NULL;
}

typedef struct cover { const uint8_t *px; size_t row, step; int x0, y0, x1, y1; } cover; /* by pixels; nothing outside of the box */
static uint8_t cover_both(const pgb_surface *old, const cover *own, int x, int y);

/* What the session of rc->lt gathered over a clip mask: its pixels through that mask, and the mask cut by its clips */
static void lt_over_mask(render_ctx *rc, bool need_clip_mask) {
    pgb_surface_mark_dirty_full(rc->surf);
    const int W = rc->surf->w, H = rc->surf->h;
    if (rc->lt_session < 2 * LT_RUN_NEED && rc->lt_run_need < (1 << 20)) rc->lt_run_need *= 2;
    rc->lt_session = 0;
    const bool ink = pgb_clip_lt_has_ink(rc->lt);
    uint8_t color[4];
    const bool known = pgb_clip_lt_color(rc->lt, color);
    pgb_surface own = { .w = W, .h = H };
    if (ink || pgb_clip_lt_is_disk_mode(rc->lt)) own = pgb_surface_create(W, H, 0);
    pgb_mask_ref *cut = NULL;
    const pgb_lt_mask want = { lt_mask_room, &cut };
    pgb_clip_lt_materialize(rc->lt, &own, need_clip_mask ? &want : NULL);
    if (own.rgba && ink) {
        const cover all = { own.rgba + 3, (size_t)W * 4u, 4, 0, 0, W, H };
        for (int y = 0; y < H; y++) {
            int rcx0 = 0, rcx1 = W;
            const uint8_t *crow = pgb_surf_clip_row(rc->surf, y, &rcx0, &rcx1);
            if (rc->surf->clip && !crow) continue;
            const uint8_t *srow = own.rgba + (size_t)y * (size_t)W * 4u;
            uint8_t *drow = rc->surf->rgba + (size_t)y * (size_t)W * 4u;
            for (int x = rcx0; x < rcx1; x++) {
                const uint8_t *q = srow + (size_t)x * 4u;
                uint8_t *const d = drow + (size_t)x * 4u;
                const uint32_t m = crow ? (uint32_t)crow[x - rcx0] : 255u;
                if (q[3] == 0 || m == 0) continue;
                if (m == 255u) {
                    pgb_composite_pixel_premul(d, q[0], q[1], q[2], q[3], PGB_BM_NORMAL);
                    continue;
                }
                /* The clip had a part of the pixel, of one colour, and of that part these pixels take the place of another */
                float in[4] = { d[0], d[1], d[2], d[3] };
                (void)pgb_inside_get(rc->surf, x, y, in);
                const float part = (known && q[3] < 255u ? (float)cover_both(rc->surf, &all, x, y) / (float)q[3] : (float)m * (1.0f / 255.0f));
                for (int k = 3; k >= 0; k--) {
                    const float v = (float)d[k] + part * ((float)q[k] - (float)q[3] * (1.0f / 255.0f) * in[k]) + 0.5f;
                    d[k] = (uint8_t)PGB_MIN(PGB_MAX(v, 0.0f), k < 3 ? (float)d[3] : 255.0f);
                }
            }
        }
    }
    if (cut) {
        /* What both let through, in the box they share */
        int x0, y0, x1, y1;
        pgb_surf_clip_bounds(rc->surf, &x0, &y0, &x1, &y1);
        x0 = PGB_MAX(x0, cut->x0); y0 = PGB_MAX(y0, cut->y0);
        x1 = PGB_MIN(x1, cut->x0 + cut->bw); y1 = PGB_MIN(y1, cut->y0 + cut->bh);
        pgb_mask_ref *both = mask_ref_alloc_box(x0, y0, x1 - x0, y1 - y0);
        if (both) {
            if (rc->clip_ref) {
                memcpy(both->cut, rc->clip_ref->cut, sizeof(both->cut));
                both->n_cut = rc->clip_ref->n_cut;
            }
            const cover all = { cut->data, (size_t)cut->bw, 1, cut->x0, cut->y0, cut->x0 + cut->bw, cut->y0 + cut->bh };
            for (int y = 0; y < both->bh; y++) {
                int cx0 = 0, cx1 = 0;
                const uint8_t *const old = pgb_surf_clip_row(rc->surf, y0 + y, &cx0, &cx1);
                const uint8_t *const own_row = cut->data + (size_t)(y0 + y - cut->y0) * (size_t)cut->bw + (size_t)(x0 - cut->x0);
                uint8_t *const dst = both->data + (size_t)y * (size_t)both->bw;
                for (int x = 0; x < both->bw; x++) {
                    const uint32_t a = old ? old[x0 + x - cx0] : 255u, b = own_row[x];
                    dst[x] = a == 255u ? (uint8_t)b : b == 255u ? (uint8_t)a : a == 0u || b == 0u ? 0u : cover_both(rc->surf, &all, x0 + x, y0 + y);
                }
            }
            if (rc->clip_ref) mask_comes_from(both, rc->clip_ref->id, rc->clip_ref->up, NULL);
            mask_ref_release(rc->clip_ref);
            rc->clip_ref = both;
        }
        mask_ref_release(cut);
        rc_apply_clip(rc);
        rc->stk[rc->sp].clip_is_rect = false;
        if (known && ink) pgb_inside_set(rc->surf, color);
    }
    pgb_surface_free(&own);
}

/* A box around all the points of a path, its control points too, with `pad` around: x0, y0, x1, y1. Without any, one that touches nothing */
static void path_reach(const pgb_path *path, pgb_mat m, double pad, double r[4]) {
    r[0] = r[1] = 1e30; r[2] = r[3] = -1e30;
    const size_t n = path->has_deferred_cubics ? (size_t)path->raw_len : path->pts_len;
    for (size_t i = 0; i < n; i++) {
        double q[8] = { 0 };
        int k = 1;
        if (path->has_deferred_cubics) {
            const pgb_raw_seg *const s = &path->raw[i];
            if (s->kind == 3) continue;
            if (s->kind == 2) k = 4;
            memcpy(q, &s->x0, (size_t)k * 2u * sizeof(double));
        } else {
            q[0] = path->pts[i].x; q[1] = path->pts[i].y;
        }
        for (int j = 0; j < k; j++) {
            double x, y;
            pgb_mat_apply(m, q[2 * j], q[2 * j + 1], &x, &y);
            if (!isfinite(x) || !isfinite(y)) { r[0] = r[1] = -1e30; r[2] = r[3] = 1e30; return; }
            r[0] = fmin(r[0], x - pad); r[1] = fmin(r[1], y - pad);
            r[2] = fmax(r[2], x + pad); r[3] = fmax(r[3], y + pad);
        }
    }
}

/* Whether a path goes where the chain of clips lets nothing through */
static bool lt_leaves_out(const render_ctx *rc, const pgb_path *path, pgb_mat m, double pad) {
    double r[4];
    if (!rc->lt_has_reach || !pgb_clip_lt_is_active(rc->lt)) return false;
    path_reach(path, m, pad + 1.0, r);
    return r[0] >= rc->lt_reach[2] || r[2] <= rc->lt_reach[0] || r[1] >= rc->lt_reach[3] || r[3] <= rc->lt_reach[1];
}

/* The chain has one clip more */
static void lt_reach_cut(render_ctx *rc, bool first, const pgb_path *path, pgb_mat m) {
    double r[4];
    if (!first && !rc->lt_has_reach) return;
    path_reach(path, m, 0.0, r);
    for (int i = 0; i < 4; i++) rc->lt_reach[i] = first ? r[i] : i < 2 ? fmax(rc->lt_reach[i], r[i]) : fmin(rc->lt_reach[i], r[i]);
    rc->lt_has_reach = true;
}

static inline void materialize_lt_if_active(render_ctx *rc, bool need_clip_mask) {
    if (PGB_UNLIKELY(pgb_clip_lt_is_active(rc->lt))) {
        const bool ink = pgb_clip_lt_has_ink(rc->lt) || rc->surf->rgba16;
        if (ink) later_settle(rc); /* its pixels go over what waits; a mask alone does not touch them */
        bool any_deferred_q = false;
        for (int k = rc->lt_base_sp + 1; k <= rc->sp; k++) {
            if (rc->stk[k].lt_saved_clip) { any_deferred_q = true; break; }
        }
        if (any_deferred_q) need_clip_mask = true;
        if (ink) {
            ensure_bg_cleared(rc);
            pgb_surface_begin_u8_write(rc->surf);
        }
        if (rc->lt_session > 0) {
            lt_over_mask(rc, need_clip_mask);
        } else {
            const pgb_lt_mask want = { lt_mask_room, &rc->clip_ref };
            uint8_t color[4];
            const bool known = (need_clip_mask || (ink && rc->lt_is_box)) && pgb_clip_lt_color(rc->lt, color);
            struct pgb_inside_box *const box = known && ink && rc->lt_is_box ? pgb_inside_open_box(rc->surf, rect_id(rc->lt_box), rc->lt_box) : NULL;
            pgb_clip_lt_materialize(rc->lt, rc->surf, need_clip_mask ? &want : NULL);
            if (box) pgb_inside_close_box(box, color); /* it may be set again */
            if (need_clip_mask) rc_apply_clip(rc);
            if (known && !box && need_clip_mask) pgb_inside_set(rc->surf, color);
        }
        if (need_clip_mask && rc->lt_is_box) {
            for (int k = rc->lt_base_sp; k <= rc->sp; k++) {
                rc->stk[k].clip_is_rect = true;
                rc->stk[k].clip_x0 = rc->lt_box[0]; rc->stk[k].clip_y0 = rc->lt_box[1];
                rc->stk[k].clip_x1 = rc->lt_box[2]; rc->stk[k].clip_y1 = rc->lt_box[3];
            }
            if (rc->clip_ref && rc->clip_ref->bw > 0) mask_is_rect(rc->clip_ref, true, rc->lt_box[0], rc->lt_box[1], rc->lt_box[2], rc->lt_box[3]);
        }
        rc->lt_is_box = rc->lt_has_reach = false;
        if (any_deferred_q) {
            for (int k = rc->lt_base_sp + 1; k <= rc->sp; k++) {
                if (rc->stk[k].lt_saved_clip) {
                    mask_ref_release(rc->stk[k].saved_clip_ref);
                    rc->stk[k].saved_clip_ref = mask_ref_retain(rc->clip_ref);
                    rc->stk[k].lt_saved_clip = false;
                }
            }
        }
        rc->path.defer_flatten = false;
        rc->surf_is_uniform = false;
    }
}

static inline void push_stroke_seg(render_ctx *rc, double x0, double y0, double x1, double y1,
                                   double wpx, uint8_t cap,
                                   float fr, float fg, float fb, float alpha_f,
                                   uint8_t r, uint8_t g, uint8_t b, uint8_t a,
                                   uint8_t is_micro_dash) {
    if (PGB_UNLIKELY(rc->stroke_len >= rc->stroke_cap)) {
        size_t nc = rc->stroke_cap ? rc->stroke_cap * 2 : 1024;
        rc->stroke_batch = (pgb_stroke_seg *)realloc(rc->stroke_batch, nc * sizeof(pgb_stroke_seg));
        rc->stroke_cap = nc;
    }
    float pad = (float)((cap == 2 ? M_SQRT1_2 : 0.5) * wpx + 1.5);
    float fy0 = (float)y0, fy1 = (float)y1;
    rc->stroke_batch[rc->stroke_len++] = (pgb_stroke_seg){
        (float)x0, fy0, (float)x1, fy1, (float)wpx,
        (fy0 < fy1 ? fy0 : fy1) - pad, (fy0 > fy1 ? fy0 : fy1) + pad,
        alpha_f, fr * 255.0f, fg * 255.0f, fb * 255.0f,
        cap, r, g, b, a, is_micro_dash, rc->md_seq
    };
}

static inline void gs_copy(gs_state *dst, const gs_state *src) {
    *dst = *src;
    dst->saved_clip_ref = NULL;
    dst->lt_saved_clip = false;
    dst->again = 0;
    dst->smask_ref = mask_ref_retain(src->smask_ref);
    dst->smask = dst->smask_ref ? dst->smask_ref->data : src->smask;
}

static inline void gs_cleanup(gs_state *g) {
    mask_ref_release(g->smask_ref);
    mask_ref_release(g->saved_clip_ref);
    g->smask = NULL;
    g->smask_ref = NULL;
    g->saved_clip_ref = NULL;
    g->lt_saved_clip = false;
}

/* Points the context at its built-in stack; call it right after zeroing the context */
static inline void gs_stack_init(render_ctx *rc) {
    rc->tm = rc->tlm = pgb_mat_ident(); /* text may come with no BT */
    rc->stk = rc->stk_small;
    rc->stk_cap = (int)(sizeof(rc->stk_small) / sizeof(rc->stk_small[0]));
}
/* A context is too large for the stack of what nests */
static render_ctx *ctx_new(void) {
    render_ctx *rc = (render_ctx *)calloc(1, sizeof(render_ctx));
    if (rc) gs_stack_init(rc);
    return rc;
}
/* The standard sets no limit to how many forms are one within another: what this thread can take does */
static bool too_deep(pgb_doc *doc, int depth) {
    const bool deep = depth > 1000 || (depth > 12 && pgb_stack_is_short());
    if (deep) doc->forms_cut++;
    return deep;
}
/* The same for those that need a surface of their own at each level, of w by h */
static bool too_deep_for(pgb_doc *doc, int depth, const pgb_surface *on) {
    const uint64_t PER_PIXEL = 8, MOST = 3ull << 30;
    const bool deep = depth > 32 && (uint64_t)depth * (uint64_t)on->w * (uint64_t)on->h * PER_PIXEL > MOST;
    if (deep) doc->forms_cut++;
    return deep || too_deep(doc, depth);
}
/* Notes that form `num` is being drawn; doc->n_forms_open goes back to what it was when it ends. False if it already was: a form
 * within itself never ends */
static bool form_opens(pgb_doc *doc, int num) {
    bool again = false;
    for (int i = 0; i < doc->n_forms_open; i++) again |= num > 0 && doc->forms_open[i] == num;
    doc->forms_cut += again;
    if (num > 0 && doc->n_forms_open < (int)(sizeof(doc->forms_open) / sizeof(doc->forms_open[0]))) doc->forms_open[doc->n_forms_open++] = num;
    return !again;
}
static void def_drop(render_ctx *rc) {
    for (int i = 0; i < 3; i++) if (rc->def[i]) { pgb_cs_free(rc->doc, rc->def[i]); rc->def[i] = NULL; }
    rc->def_for = NULL;
}
/* The default spaces of the current resources, by gray, RGB and CMYK */
static inline pgb_cs *const *def_spaces(render_ctx *rc) {
    if (PGB_UNLIKELY(rc->def_for != rc->resources)) {
        def_drop(rc);
        for (int i = 0; i < 3; i++) rc->def[i] = pgb_cs_default_of(rc->doc, rc->resources, i == 0 ? 1 : i + 2);
        rc->def_for = rc->resources;
    }
    return rc->def;
}
static pgb_cs *rc_load_cs(render_ctx *rc, const pgb_obj *raw) {
    pgb_cs *const *def = def_spaces(rc);
    return def[0] || def[1] || def[2] ? pgb_cs_load_default(rc->doc, rc->resources, raw) : pgb_cs_load(rc->doc, rc->resources, raw);
}
static void ir_cs_drop(render_ctx *rc) {
    for (int i = 0; i < rc->ir_n_cs; i++) {
        if (rc->ir_cs_objs[i]) { pgb_cs_free(rc->doc, rc->ir_cs_objs[i]); rc->ir_cs_objs[i] = NULL; }
    }
    rc->ir_n_cs = 0;
    rc->ir_cs_for = NULL;
}
static inline void gs_stack_free(render_ctx *rc) {
    def_drop(rc);
    ir_cs_drop(rc);
    for (int i = 0; i < 4; i++) {
        mask_ref_release(rc->seen_mask[i]);
        rc->seen_mask[i] = NULL;
    }
    for (int i = 0; i <= rc->sp; i++) gs_cleanup(&rc->stk[i]);
    if (rc->stk != rc->stk_small) free(rc->stk);
    free(rc->arr_nums);
    rc->arr_nums = NULL;
}
static void arr_push(render_ctx *rc, double v) {
    if (rc->n_arr_nums == rc->arr_cap) {
        int cap = rc->arr_cap ? rc->arr_cap * 2 : 64;
        if (cap > (1 << 24)) return;
        double *p = (double *)realloc(rc->arr_nums, (size_t)cap * sizeof(double));
        if (!p) return;
        rc->arr_nums = p;
        rc->arr_cap = cap;
    }
    rc->arr_nums[rc->n_arr_nums++] = v;
}
/* Makes room for one more level. Moves the stack: gs_state pointers must be taken again. */
static bool gs_push_room(render_ctx *rc) {
    if (rc->sp >= 32 && atomic_load_explicit(&g_mask_bytes, memory_order_relaxed) > PGB_MASK_BYTES_MAX) {
        later_settle(rc); /* the masks of what waits do not count */
        if (atomic_load_explicit(&g_mask_bytes, memory_order_relaxed) > PGB_MASK_BYTES_MAX) return false;
    }
    if (rc->sp + 1 < rc->stk_cap) return true;
    int cap = rc->stk_cap * 2;
    if (cap > 65536) return false;
    gs_state *n = (gs_state *)malloc((size_t)cap * sizeof(gs_state));
    if (!n) return false;
    memcpy(n, rc->stk, (size_t)(rc->sp + 1) * sizeof(gs_state));
    if (rc->stk != rc->stk_small) free(rc->stk);
    rc->stk = n;
    rc->stk_cap = cap;
    return true;
}

/* Whether nothing has changed since the last q, when there are many already */
static bool gs_is_as_saved(const render_ctx *rc) {
    enum { MANY = 256 };
    if (rc->sp < MANY || rc->sp <= rc->sp_floor || pgb_clip_lt_is_active(rc->lt)) return false;
    const gs_state *const g = &rc->stk[rc->sp], *const was = g - 1;
    if (g->lt_saved_clip || g->saved_clip_ref != rc->clip_ref || rc->font_size != was->saved_font_size ||
        strcmp(rc->font_name, was->saved_font) != 0 || g->again == UINT32_MAX) return false;
    gs_state v = *was;
    v.saved_clip_ref = g->saved_clip_ref;
    v.lt_saved_clip = false;
    v.again = g->again;
    return memcmp(&v, g, sizeof(v)) == 0;
}

/* ============================================================================
 * Fused Parallel-Inflate L1-Hot SIMD Box-Filter Giant Image Downsampler (gigapixel!)
 *   - Consumes 32 KiB L1-resident strips directly out of Phase 3b resolve_chunk_task
 *     (zero resolved[] DRAM buffer, zero row_carry copy, zero Phase 3c bottleneck!)
 *   - Per-worker 16 KiB L1 row accumulator + bounded active-row ring (~1 MB total RAM!)
 *   - Exact byte-offset addressing handles arbitrary mid-pixel strip splits bit-identically!
 * ============================================================================ */
#define PGB_GIANT_MAX_WORKERS 32

/* Fixed-point units per source pixel: every source pixel is shared out among the page pixels it falls on in exact
 * integer parts, so the result does not depend on how the strips are split among threads */
#define PGB_GIANT_ONE 1024

typedef struct giant_acc {
    uint64_t *r, *g, *b, *k, *c;
} giant_acc;

typedef struct giant_worker_acc {
    int cur_dy;
    uint64_t bytes;
    giant_acc a;
} giant_worker_acc;

typedef struct giant_dy_slot {
    int dy;
    uint64_t got_bytes;
    uint64_t exp_bytes;
    giant_acc a;
} giant_dy_slot;

typedef struct giant_img_ctx {
    int src_w, src_h;
    int dst_x0, dst_y0;
    int dst_w, dst_h;
    int bin_x_cnt, bin_y_cnt; /* equals (dst_w, dst_h) if !swap_xy, else (dst_h, dst_w) */
    int vis_dy0, vis_dy1;     /* inclusive..exclusive live dy range after viewport/clip-rect cull */
    int ncomp;                /* 1 (Gray), 3 (RGB), or 4 (CMYK) */
    const pgb_icc *icc;       /* profile of the samples, or NULL */
    size_t src_row_bytes;
    bool swap_xy;             /* true for 90/270-degree axis-aligned dihedral orientations */
    bool flip_x;              /* flip along source X -> target axis */
    bool flip_y;              /* flip along source Y -> target axis */
    bool has_decode;
    double dec[8];            /* [d0, d1] per component */
    pgb_surface *dst;
    double alpha;
    pgb_blend_mode bm;
    const uint8_t *smask;

    /* Bin i covers the source span [edge[i], edge[i + 1]), in 1/PGB_GIANT_ONE of a source pixel */
    int64_t *edge_x, *edge_y;
    /* Part of its page pixel that bin i covers: less than 1 only at the sides of the image */
    float *cov_x, *cov_y;

    /* Per-worker L1 accumulators + bounded active-row ring */
    giant_worker_acc workers[PGB_GIANT_MAX_WORKERS];
    int nthreads;
    pthread_mutex_t mu;
    giant_dy_slot *slots;
    int slots_cap;
} giant_img_ctx;

static bool giant_acc_alloc(giant_acc *a, int n, bool has_k) {
    size_t cols = has_k ? 5u : 4u;
    a->r = (uint64_t *)calloc((size_t)n * cols, sizeof(uint64_t));
    if (!a->r) return false;
    a->g = a->r + n;
    a->b = a->g + n;
    a->c = a->b + n;
    a->k = has_k ? a->c + n : NULL;
    return true;
}

static void giant_acc_clear(giant_acc *a, int n) {
    memset(a->r, 0, (size_t)n * (a->k ? 5u : 4u) * sizeof(uint64_t));
}

/* Bins of one axis: the image spans [start, start + size) counted from the first of the `n` page pixels */
static bool giant_axis(int n, int src, double start, double size, int64_t **edge, float **cov) {
    *edge = (int64_t *)malloc(((size_t)n + 1u) * sizeof(int64_t));
    *cov = (float *)malloc((size_t)n * sizeof(float));
    if (!*edge || !*cov) return false;
    double per_px = (double)src / size;
    int64_t top = (int64_t)src * PGB_GIANT_ONE;
    for (int i = 0; i <= n; i++) {
        int64_t v = i == 0 ? 0 : i == n ? top : (int64_t)floor(((double)i - start) * per_px * PGB_GIANT_ONE + 0.5);
        (*edge)[i] = v < 0 ? 0 : v > top ? top : v;
    }
    for (int i = 0; i < n; i++) {
        double lo = fmax((double)i, start), hi = fmin((double)(i + 1), start + size);
        double c = hi - lo;
        (*cov)[i] = c >= 0.999 ? 1.0f : c > 0.0 ? (float)c : 0.0f;
    }
    return true;
}

/* First bin whose span reaches beyond source position `at` */
static int giant_first_bin(const int64_t *edge, int n, int64_t at) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (edge[mid + 1] > at) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

static inline double giant_dec(const giant_img_ctx *g, int comp, double v01) {
    return g->has_decode ? g->dec[comp * 2] + v01 * (g->dec[comp * 2 + 1] - g->dec[comp * 2]) : v01;
}

static void giant_write_dst_row(const giant_img_ctx *g, int dy, const giant_acc *a) {
    if (dy < g->vis_dy0 || dy >= g->vis_dy1) return;
    int sw = g->dst->w, sh = g->dst->h;
    int bx_cnt = g->bin_x_cnt;
    /* Source rows are page rows, or page columns when the image is turned 90 or 270 degrees */
    int across = g->swap_xy ? g->dst_x0 + (g->flip_y ? (g->dst_w - 1 - dy) : dy)
                            : g->dst_y0 + (g->flip_y ? (g->dst_h - 1 - dy) : dy);
    if (across < 0 || across >= (g->swap_xy ? sw : sh)) return;
    bool plain = g->bm == PGB_BM_NORMAL && g->alpha >= 0.999 && !g->dst->clip && !g->smask;
    for (int x = 0; x < bx_cnt; x++) {
        int along = (g->swap_xy ? g->dst_y0 : g->dst_x0) + (g->flip_x ? (bx_cnt - 1 - x) : x);
        if ((unsigned)along >= (unsigned)(g->swap_xy ? sh : sw)) continue;
        uint64_t cnt = a->c[x];
        if (cnt == 0) continue;
        uint8_t r, gr, b;
        if (g->ncomp == 4) {
            double inv = 1.0 / ((double)cnt * 255.0);
            double c = giant_dec(g, 0, (double)a->r[x] * inv), m = giant_dec(g, 1, (double)a->g[x] * inv);
            double y = giant_dec(g, 2, (double)a->b[x] * inv), k = giant_dec(g, 3, (double)a->k[x] * inv);
            const double ink[4] = { c, m, y, k };
            float rgb[3];
            pgb_icc_cmyk(g->icc, ink, rgb);
            r  = pgb_f2u8(rgb[0]);
            gr = pgb_f2u8(rgb[1]);
            b  = pgb_f2u8(rgb[2]);
        } else if (g->icc) {
            double inv = 1.0 / ((double)cnt * 255.0);
            const double v[3] = { giant_dec(g, 0, (double)a->r[x] * inv), giant_dec(g, 1, (double)a->g[x] * inv),
                                  giant_dec(g, 2, (double)a->b[x] * inv) };
            float rgb[3];
            pgb_icc_matrix(g->icc, v, rgb);
            r  = pgb_f2u8(rgb[0]);
            gr = pgb_f2u8(rgb[1]);
            b  = pgb_f2u8(rgb[2]);
        } else if (g->has_decode) {
            double inv = 1.0 / ((double)cnt * 255.0);
            r  = pgb_f2u8(giant_dec(g, 0, (double)a->r[x] * inv));
            gr = g->ncomp == 1 ? r : pgb_f2u8(giant_dec(g, 1, (double)a->g[x] * inv));
            b  = g->ncomp == 1 ? r : pgb_f2u8(giant_dec(g, 2, (double)a->b[x] * inv));
        } else if (cnt <= 16777215u) {
            uint32_t c32 = (uint32_t)cnt, h32 = c32 >> 1;
            r  = (uint8_t)(((uint32_t)a->r[x] + h32) / c32);
            gr = g->ncomp == 1 ? r : (uint8_t)(((uint32_t)a->g[x] + h32) / c32);
            b  = g->ncomp == 1 ? r : (uint8_t)(((uint32_t)a->b[x] + h32) / c32);
        } else {
            uint64_t half = cnt >> 1;
            r  = (uint8_t)((a->r[x] + half) / cnt);
            gr = g->ncomp == 1 ? r : (uint8_t)((a->g[x] + half) / cnt);
            b  = g->ncomp == 1 ? r : (uint8_t)((a->b[x] + half) / cnt);
        }
        int px_x = g->swap_xy ? across : along;
        int px_y = g->swap_xy ? along : across;
        size_t pidx = (size_t)px_y * (size_t)sw + (size_t)px_x;
        uint8_t *dp = g->dst->rgba + pidx * 4u;
        float cov = g->cov_x[x] * g->cov_y[dy];
        if (plain && cov >= 1.0f) {
            dp[0] = r; dp[1] = gr; dp[2] = b; dp[3] = 255;
            continue;
        }
        float eff = (float)g->alpha * cov;
        if (g->dst->clip) eff *= pgb_surf_clip_px(g->dst, px_x, px_y) * (1.0f / 255.0f);
        if (g->smask)     eff *= g->smask[pidx] * (1.0f / 255.0f);
        uint8_t sa = (uint8_t)(eff * 255.0f + 0.5f);
        pgb_composite_pixel_premul(dp,
                                   (uint8_t)((r * sa + 127u) / 255u),
                                   (uint8_t)((gr * sa + 127u) / 255u),
                                   (uint8_t)((b * sa + 127u) / 255u), sa, g->bm);
    }
}

/* Bytes that bin row `dy` receives: every source row that touches it, whole */
static inline uint64_t giant_expected_bytes_dy(const giant_img_ctx *g, int dy) {
    int64_t lo = g->edge_y[dy] / PGB_GIANT_ONE, hi = (g->edge_y[dy + 1] + PGB_GIANT_ONE - 1) / PGB_GIANT_ONE;
    return g->edge_y[dy + 1] > g->edge_y[dy] ? (uint64_t)(hi - lo) * (uint64_t)g->src_row_bytes : 0;
}

static void giant_flush_worker_to_slot(giant_img_ctx *g, giant_worker_acc *w) {
    if (w->cur_dy < 0 || w->bytes == 0 || !w->a.r) return;
    int dy = w->cur_dy;
    int dw = g->bin_x_cnt;

    pthread_mutex_lock(&g->mu);
    int found = -1, free_idx = -1;
    for (int i = 0; i < g->slots_cap; i++) {
        if (g->slots[i].dy == dy) { found = i; break; }
        if (free_idx < 0 && g->slots[i].dy < 0) free_idx = i;
    }
    if (found < 0) {
        if (free_idx < 0) {
            int ncap = g->slots_cap ? g->slots_cap * 2 : 32;
            giant_dy_slot *ns = (giant_dy_slot *)realloc(g->slots, (size_t)ncap * sizeof(giant_dy_slot));
            if (ns) {
                for (int i = g->slots_cap; i < ncap; i++) {
                    memset(&ns[i], 0, sizeof(ns[i]));
                    ns[i].dy = -1;
                }
                free_idx = g->slots_cap;
                g->slots = ns;
                g->slots_cap = ncap;
            }
        }
        if (free_idx >= 0) {
            giant_dy_slot *sl = &g->slots[free_idx];
            bool ready = sl->a.r != NULL;
            if (ready) giant_acc_clear(&sl->a, dw);
            else ready = giant_acc_alloc(&sl->a, dw, g->ncomp == 4);
            if (ready) {
                found = free_idx;
                sl->dy = dy;
                sl->got_bytes = 0;
                sl->exp_bytes = giant_expected_bytes_dy(g, dy);
            }
        }
    }
    if (found >= 0) {
        giant_dy_slot *sl = &g->slots[found];
        size_t n = (size_t)dw * (sl->a.k ? 5u : 4u);
        for (size_t x = 0; x < n; x++) sl->a.r[x] += w->a.r[x];
        sl->got_bytes += w->bytes;
        if (sl->exp_bytes > 0 && sl->got_bytes >= sl->exp_bytes) {
            giant_write_dst_row(g, sl->dy, &sl->a);
            sl->dy = -1;
            sl->got_bytes = 0;
        }
    }
    pthread_mutex_unlock(&g->mu);

    giant_acc_clear(&w->a, dw);
    w->bytes = 0;
    w->cur_dy = -1;
}

/* Sum of `n` whole RGB pixels */
static inline void giant_sum_rgb(const uint8_t *p, int n, uint32_t out[3]) {
    uint32_t sr = 0, sg = 0, sb = 0;
#if PGB_ARM64
    int i = 0;
    if (n >= 8 && n <= 2048) {
        uint16x8_t vr = vdupq_n_u16(0), vg = vdupq_n_u16(0), vb = vdupq_n_u16(0);
        for (; i + 16 <= n; i += 16, p += 48) {
            uint8x16x3_t rgb = vld3q_u8(p);
            vr = vpadalq_u8(vr, rgb.val[0]);
            vg = vpadalq_u8(vg, rgb.val[1]);
            vb = vpadalq_u8(vb, rgb.val[2]);
        }
        if (i + 8 <= n) {
            uint8x8x3_t rgb8 = vld3_u8(p);
            vr = vaddw_u8(vr, rgb8.val[0]);
            vg = vaddw_u8(vg, rgb8.val[1]);
            vb = vaddw_u8(vb, rgb8.val[2]);
            i += 8;
            p += 24;
        }
        sr = vaddlvq_u16(vr);
        sg = vaddlvq_u16(vg);
        sb = vaddlvq_u16(vb);
    } else if (n > 2048) {
        while (i + 16 <= n) {
            int blk = n - i;
            if (blk > 2048) blk = 2048;
            uint16x8_t vr = vdupq_n_u16(0), vg = vdupq_n_u16(0), vb = vdupq_n_u16(0);
            int j = 0;
            for (; j + 16 <= blk; j += 16, p += 48) {
                uint8x16x3_t rgb = vld3q_u8(p);
                vr = vpadalq_u8(vr, rgb.val[0]);
                vg = vpadalq_u8(vg, rgb.val[1]);
                vb = vpadalq_u8(vb, rgb.val[2]);
            }
            sr += vaddlvq_u16(vr);
            sg += vaddlvq_u16(vg);
            sb += vaddlvq_u16(vb);
            i += j;
        }
    }
    if (i + 4 <= n) {
        sr += (uint32_t)p[0] + p[3] + p[6] + p[9];
        sg += (uint32_t)p[1] + p[4] + p[7] + p[10];
        sb += (uint32_t)p[2] + p[5] + p[8] + p[11];
        i += 4;
        p += 12;
    }
    for (; i < n; i++, p += 3) { sr += p[0]; sg += p[1]; sb += p[2]; }
#else
    int i = 0;
    for (; i + 4 <= n; i += 4, p += 12) {
        sr += (uint32_t)p[0] + p[3] + p[6] + p[9];
        sg += (uint32_t)p[1] + p[4] + p[7] + p[10];
        sb += (uint32_t)p[2] + p[5] + p[8] + p[11];
    }
    for (; i < n; i++, p += 3) { sr += p[0]; sg += p[1]; sb += p[2]; }
#endif
    out[0] = sr; out[1] = sg; out[2] = sb;
}

/* Adds the row bytes [off, end), found at `src`, to the accumulators of one bin row with weight `wy` */
static void giant_add_row(const giant_img_ctx *g, const giant_acc *a, const uint8_t *src, size_t off, size_t end,
                          uint64_t wy) {
    const int nc = g->ncomp, dw = g->bin_x_cnt;
    const int64_t *edge = g->edge_x;
    uint64_t *const plane[4] = { a->r, a->g, a->b, a->k };
    const int64_t px_end = (int64_t)((end + (size_t)nc - 1u) / (size_t)nc);
    for (int dx = giant_first_bin(edge, dw, (int64_t)(off / (size_t)nc) * PGB_GIANT_ONE); dx < dw; dx++) {
        int64_t e0 = edge[dx], e1 = edge[dx + 1];
        int64_t first = e0 / PGB_GIANT_ONE;
        if (first >= px_end) break;
        if (e1 <= e0) continue;
        int64_t last = (e1 - 1) / PGB_GIANT_ONE; /* first and last pixel touched; the ones between are whole */
        int64_t whole0 = first * PGB_GIANT_ONE == e0 ? first : first + 1;
        int64_t whole1 = (last + 1) * PGB_GIANT_ONE == e1 ? last + 1 : last;
        /* Pixels cut by a side of the bin; one that is cut by both counts once */
        const bool cut0 = whole0 != first || (last == first && whole1 == last);
        const bool cut1 = whole1 == last && last != first;
        for (int side = 0; side < 2; side++) {
            if (side ? !cut1 : !cut0) continue;
            int64_t px = side ? last : first;
            int64_t lo = px * PGB_GIANT_ONE, hi = lo + PGB_GIANT_ONE;
            uint64_t wx = (uint64_t)((e1 < hi ? e1 : hi) - (e0 > lo ? e0 : lo)) * wy;
            for (int c = 0; c < nc; c++) {
                size_t at = (size_t)px * (size_t)nc + (size_t)c;
                if (at < off || at >= end) continue;
                plane[c][dx] += wx * src[at - off];
                if (c == 0) a->c[dx] += wx;
            }
        }
        if (whole1 <= whole0) continue;
        size_t b0 = (size_t)whole0 * (size_t)nc, b1 = (size_t)whole1 * (size_t)nc;
        if (b0 < off) b0 = off;
        if (b1 > end) b1 = end;
        if (b0 >= b1) continue;
        const uint64_t w = wy * PGB_GIANT_ONE;
        const uint8_t *p = src + (b0 - off);
        size_t at = b0;
        while (at < b1 && at % (size_t)nc != 0) { /* a strip may start in the middle of a pixel */
            plane[at % (size_t)nc][dx] += w * *p++;
            at++;
        }
        int n = (int)((b1 - at) / (size_t)nc);
        if (nc == 3) {
            uint32_t sum[3];
            giant_sum_rgb(p, n, sum);
            a->r[dx] += w * sum[0];
            a->g[dx] += w * sum[1];
            a->b[dx] += w * sum[2];
        } else if (nc == 4) {
            uint32_t sum[4] = { 0, 0, 0, 0 };
            for (int i = 0; i < n; i++) for (int c = 0; c < 4; c++) sum[c] += p[i * 4 + c];
            for (int c = 0; c < 4; c++) plane[c][dx] += w * sum[c];
        } else {
            uint32_t sum = 0;
            for (int i = 0; i < n; i++) sum += p[i];
            a->r[dx] += w * sum;
        }
        a->c[dx] += w * (uint64_t)n;
        p += (size_t)n * (size_t)nc;
        at += (size_t)n * (size_t)nc;
        for (; at < b1; at++, p++) { /* ... and end in the middle of another */
            plane[at % (size_t)nc][dx] += w * *p;
            if (at % (size_t)nc == 0) a->c[dx] += w;
        }
    }
}

static int giant_img_par_cb(const uint8_t *data, size_t len,
                            uint64_t byte_offset, int wid, void *v) {
    giant_img_ctx *g = (giant_img_ctx *)v;
    if (wid < 0 || wid >= PGB_GIANT_MAX_WORKERS) wid = 0;
    giant_worker_acc *w = &g->workers[wid];
    if (!w->a.r) {
        if (!giant_acc_alloc(&w->a, g->bin_x_cnt, g->ncomp == 4)) return -1;
        w->cur_dy = -1;
        w->bytes = 0;
    }
    const size_t rb = g->src_row_bytes;
    uint64_t sy = byte_offset / rb;
    size_t row_off = (size_t)(byte_offset - sy * rb);
    const uint8_t *src = data;
    size_t left = len;
    int dy0 = sy < (uint64_t)g->src_h ? giant_first_bin(g->edge_y, g->bin_y_cnt, (int64_t)sy * PGB_GIANT_ONE) : 0;
    while (left > 0 && sy < (uint64_t)g->src_h) {
        size_t take = rb - row_off;
        if (take > left) take = left;
        /* A source row that crosses a pixel boundary goes, in parts, to both sides of it */
        int64_t lo = (int64_t)sy * PGB_GIANT_ONE, hi = lo + PGB_GIANT_ONE;
        while (dy0 + 1 < g->bin_y_cnt && g->edge_y[dy0 + 1] <= lo) dy0++;
        for (int dy = dy0; dy < g->bin_y_cnt && g->edge_y[dy] < hi; dy++) {
            int64_t e0 = g->edge_y[dy], e1 = g->edge_y[dy + 1];
            if (e1 <= e0 || dy < g->vis_dy0 || dy >= g->vis_dy1) continue; /* unseen rows cost nothing */
            if (dy != w->cur_dy) {
                if (w->cur_dy >= 0) giant_flush_worker_to_slot(g, w);
                w->cur_dy = dy;
            }
            giant_add_row(g, &w->a, src, row_off, row_off + take, (uint64_t)((e1 < hi ? e1 : hi) - (e0 > lo ? e0 : lo)));
            w->bytes += take;
        }
        src += take;
        left -= take;
        row_off += take;
        if (row_off == rb) { row_off = 0; sy++; }
    }
    return 0;
}

typedef struct giant_xbin {
    int sx0, sx1;        /* first and last touched source pixel (inclusive); sx1 < sx0 if empty */
    uint32_t w0, w1;     /* weights for sx0 and sx1 when sx1 > sx0, in 1..PGB_GIANT_ONE */
    uint32_t wx_total;   /* ex1 - ex0 */
    uint64_t recip38;    /* ceil(2^38 / wx_total) for 1 <= wx_total <= 32767, else 0 */
} giant_xbin;

typedef struct giant_mem_ctx {
    const giant_img_ctx *g;
    const uint8_t *dec;
    const giant_xbin *xbins;
    int nrows;
    int n_chunks;
    bool plain;
    bool fast_rgb;
} giant_mem_ctx;

static inline void giant_put_px(const giant_img_ctx *g, int dy, int x, int across, int along,
                                uint8_t r, uint8_t gr, uint8_t b, bool plain) {
    int sw = g->dst->w;
    int px_x = g->swap_xy ? across : along;
    int px_y = g->swap_xy ? along : across;
    size_t pidx = (size_t)px_y * (size_t)sw + (size_t)px_x;
    uint8_t *dp = g->dst->rgba + pidx * 4u;
    float cov = g->cov_x[x] * g->cov_y[dy];
    if (plain && cov >= 1.0f) {
        dp[0] = r; dp[1] = gr; dp[2] = b; dp[3] = 255;
        return;
    }
    float eff = (float)g->alpha * cov;
    if (g->dst->clip) eff *= pgb_surf_clip_px(g->dst, px_x, px_y) * (1.0f / 255.0f);
    if (g->smask)     eff *= g->smask[pidx] * (1.0f / 255.0f);
    uint8_t sa = (uint8_t)(eff * 255.0f + 0.5f);
    pgb_composite_pixel_premul(dp,
                               (uint8_t)((r * sa + 127u) / 255u),
                               (uint8_t)((gr * sa + 127u) / 255u),
                               (uint8_t)((b * sa + 127u) / 255u), sa, g->bm);
}

static void giant_add_row_xbins(const giant_img_ctx *g, const giant_xbin *xbins,
                                const giant_acc *a, const uint8_t *srow, uint64_t wy) {
    const int nc = g->ncomp, dw = g->bin_x_cnt;
    const uint64_t w_full = wy * PGB_GIANT_ONE;
    if (nc == 3) {
        for (int dx = 0; dx < dw; dx++) {
            const giant_xbin *xb = &xbins[dx];
            if (xb->wx_total == 0) continue;
            if (xb->sx0 == xb->sx1) {
                uint64_t w = (uint64_t)xb->wx_total * wy;
                const uint8_t *p = srow + (size_t)xb->sx0 * 3u;
                a->r[dx] += w * p[0];
                a->g[dx] += w * p[1];
                a->b[dx] += w * p[2];
                a->c[dx] += w;
            } else {
                uint64_t w0 = (uint64_t)xb->w0 * wy, w1 = (uint64_t)xb->w1 * wy;
                const uint8_t *p0 = srow + (size_t)xb->sx0 * 3u;
                const uint8_t *p1 = srow + (size_t)xb->sx1 * 3u;
                uint64_t sr = w0 * p0[0] + w1 * p1[0];
                uint64_t sg = w0 * p0[1] + w1 * p1[1];
                uint64_t sb = w0 * p0[2] + w1 * p1[2];
                int mid = xb->sx1 - xb->sx0 - 1;
                if (mid > 0) {
                    uint32_t sum[3];
                    giant_sum_rgb(p0 + 3, mid, sum);
                    sr += w_full * sum[0];
                    sg += w_full * sum[1];
                    sb += w_full * sum[2];
                }
                a->r[dx] += sr;
                a->g[dx] += sg;
                a->b[dx] += sb;
                a->c[dx] += (uint64_t)xb->wx_total * wy;
            }
        }
        return;
    }
    if (nc == 1) {
        for (int dx = 0; dx < dw; dx++) {
            const giant_xbin *xb = &xbins[dx];
            if (xb->wx_total == 0) continue;
            if (xb->sx0 == xb->sx1) {
                uint64_t w = (uint64_t)xb->wx_total * wy;
                a->r[dx] += w * srow[xb->sx0];
                a->c[dx] += w;
            } else {
                uint64_t sr = (uint64_t)xb->w0 * wy * srow[xb->sx0] + (uint64_t)xb->w1 * wy * srow[xb->sx1];
                int mid = xb->sx1 - xb->sx0 - 1;
                if (mid > 0) {
                    uint32_t sum = 0;
                    const uint8_t *p = srow + xb->sx0 + 1;
                    for (int i = 0; i < mid; i++) sum += p[i];
                    sr += w_full * sum;
                }
                a->r[dx] += sr;
                a->c[dx] += (uint64_t)xb->wx_total * wy;
            }
        }
        return;
    }
    for (int dx = 0; dx < dw; dx++) {
        const giant_xbin *xb = &xbins[dx];
        if (xb->wx_total == 0) continue;
        if (xb->sx0 == xb->sx1) {
            uint64_t w = (uint64_t)xb->wx_total * wy;
            const uint8_t *p = srow + (size_t)xb->sx0 * 4u;
            a->r[dx] += w * p[0]; a->g[dx] += w * p[1];
            a->b[dx] += w * p[2]; a->k[dx] += w * p[3];
            a->c[dx] += w;
        } else {
            uint64_t w0 = (uint64_t)xb->w0 * wy, w1 = (uint64_t)xb->w1 * wy;
            const uint8_t *p0 = srow + (size_t)xb->sx0 * 4u;
            const uint8_t *p1 = srow + (size_t)xb->sx1 * 4u;
            uint64_t s0 = w0 * p0[0] + w1 * p1[0], s1 = w0 * p0[1] + w1 * p1[1];
            uint64_t s2 = w0 * p0[2] + w1 * p1[2], s3 = w0 * p0[3] + w1 * p1[3];
            int mid = xb->sx1 - xb->sx0 - 1;
            if (mid > 0) {
                uint32_t sum[4] = { 0, 0, 0, 0 };
                const uint8_t *p = p0 + 4;
                for (int i = 0; i < mid; i++, p += 4) {
                    sum[0] += p[0]; sum[1] += p[1]; sum[2] += p[2]; sum[3] += p[3];
                }
                s0 += w_full * sum[0]; s1 += w_full * sum[1];
                s2 += w_full * sum[2]; s3 += w_full * sum[3];
            }
            a->r[dx] += s0; a->g[dx] += s1; a->b[dx] += s2; a->k[dx] += s3;
            a->c[dx] += (uint64_t)xb->wx_total * wy;
        }
    }
}

static void giant_mem_chunk_task(int cidx, int wid, void *arg) {
    (void)wid;
    const giant_mem_ctx *mc = (const giant_mem_ctx *)arg;
    const giant_img_ctx *g = mc->g;
    const giant_xbin *xbins = mc->xbins;
    const int bx_cnt = g->bin_x_cnt;
    const int sw = g->dst->w, sh = g->dst->h;
    const int along_lim = g->swap_xy ? sh : sw;
    const int across_lim = g->swap_xy ? sw : sh;
    const int along_base = g->swap_xy ? g->dst_y0 : g->dst_x0;
    const bool direct_row = mc->plain && !g->swap_xy && !g->flip_x;
    const int x_lo = direct_row ? PGB_MAX(0, -g->dst_x0) : 0;
    const int x_hi = direct_row ? PGB_MIN(bx_cnt, sw - g->dst_x0) : bx_cnt;

    int r0 = (int)((int64_t)cidx * mc->nrows / mc->n_chunks);
    int r1 = (int)((int64_t)(cidx + 1) * mc->nrows / mc->n_chunks);
    giant_acc acc = { NULL, NULL, NULL, NULL, NULL };

    for (int ri = r0; ri < r1; ri++) {
        int dy = g->vis_dy0 + ri;
        int across = g->swap_xy ? g->dst_x0 + (g->flip_y ? (g->dst_w - 1 - dy) : dy)
                                : g->dst_y0 + (g->flip_y ? (g->dst_h - 1 - dy) : dy);
        if ((unsigned)across >= (unsigned)across_lim) continue;
        int64_t ey0 = g->edge_y[dy], ey1 = g->edge_y[dy + 1];
        if (ey1 <= ey0) continue;
        int sy0 = (int)(ey0 / PGB_GIANT_ONE);
        int sy1 = (int)((ey1 - 1) / PGB_GIANT_ONE);

        if (mc->fast_rgb && sy0 == sy1) {
            const uint8_t *srow = mc->dec + (size_t)sy0 * g->src_row_bytes;
            const bool full_row = direct_row && g->cov_y[dy] >= 1.0f;
            uint8_t *drow = full_row ? (g->dst->rgba + (size_t)across * (size_t)sw * 4u) : NULL;
            for (int x = x_lo; x < x_hi; x++) {
                int along = along_base + (g->flip_x ? (bx_cnt - 1 - x) : x);
                if (!direct_row && (unsigned)along >= (unsigned)along_lim) continue;
                const giant_xbin *xb = &xbins[x];
                if (xb->wx_total == 0) continue;
                uint8_t r, gr, b;
                if (xb->sx0 == xb->sx1) {
                    const uint8_t *p = srow + (size_t)xb->sx0 * 3u;
                    r = p[0]; gr = p[1]; b = p[2];
                } else if (xb->sx1 == xb->sx0 + 1) {
                    const uint8_t *p = srow + (size_t)xb->sx0 * 3u;
                    uint32_t w0 = xb->w0, w1 = xb->w1, h = xb->wx_total >> 1;
                    uint64_t rec = xb->recip38;
                    r  = (uint8_t)(((uint64_t)(p[0] * w0 + p[3] * w1 + h) * rec) >> 38);
                    gr = (uint8_t)(((uint64_t)(p[1] * w0 + p[4] * w1 + h) * rec) >> 38);
                    b  = (uint8_t)(((uint64_t)(p[2] * w0 + p[5] * w1 + h) * rec) >> 38);
                } else {
                    const uint8_t *p0 = srow + (size_t)xb->sx0 * 3u;
                    const uint8_t *p1 = srow + (size_t)xb->sx1 * 3u;
                    uint32_t mid[3];
                    giant_sum_rgb(p0 + 3, xb->sx1 - xb->sx0 - 1, mid);
                    uint64_t sr = (uint64_t)p0[0] * xb->w0 + (uint64_t)mid[0] * PGB_GIANT_ONE + (uint64_t)p1[0] * xb->w1;
                    uint64_t sg = (uint64_t)p0[1] * xb->w0 + (uint64_t)mid[1] * PGB_GIANT_ONE + (uint64_t)p1[1] * xb->w1;
                    uint64_t sb = (uint64_t)p0[2] * xb->w0 + (uint64_t)mid[2] * PGB_GIANT_ONE + (uint64_t)p1[2] * xb->w1;
                    uint64_t wx = xb->wx_total, h = wx >> 1;
                    if (xb->recip38) {
                        r  = (uint8_t)(((sr + h) * xb->recip38) >> 38);
                        gr = (uint8_t)(((sg + h) * xb->recip38) >> 38);
                        b  = (uint8_t)(((sb + h) * xb->recip38) >> 38);
                    } else {
                        r  = (uint8_t)((sr + h) / wx);
                        gr = (uint8_t)((sg + h) / wx);
                        b  = (uint8_t)((sb + h) / wx);
                    }
                }
                if (full_row && g->cov_x[x] >= 1.0f) {
                    uint8_t *dp = drow + (size_t)along * 4u;
                    dp[0] = r; dp[1] = gr; dp[2] = b; dp[3] = 255;
                } else {
                    giant_put_px(g, dy, x, across, along, r, gr, b, mc->plain);
                }
            }
            continue;
        }

        if (mc->fast_rgb && sy1 == sy0 + 1) {
            const uint32_t wy0 = (uint32_t)((int64_t)(sy0 + 1) * PGB_GIANT_ONE - ey0);
            const uint32_t wy1 = (uint32_t)(ey1 - (int64_t)sy1 * PGB_GIANT_ONE);
            const uint32_t wyt = wy0 + wy1;
            const uint32_t hy = wyt >> 1;
            const uint64_t rec_y = ((1ULL << 38) + wyt - 1u) / wyt;
            const uint8_t *s0 = mc->dec + (size_t)sy0 * g->src_row_bytes;
            const uint8_t *s1 = mc->dec + (size_t)sy1 * g->src_row_bytes;
            const bool full_row = direct_row && g->cov_y[dy] >= 1.0f;
            uint8_t *drow = full_row ? (g->dst->rgba + (size_t)across * (size_t)sw * 4u) : NULL;
            for (int x = x_lo; x < x_hi; x++) {
                int along = along_base + (g->flip_x ? (bx_cnt - 1 - x) : x);
                if (!direct_row && (unsigned)along >= (unsigned)along_lim) continue;
                const giant_xbin *xb = &xbins[x];
                if (xb->wx_total == 0) continue;
                uint8_t r, gr, b;
                if (xb->sx0 == xb->sx1) {
                    const uint8_t *pa = s0 + (size_t)xb->sx0 * 3u;
                    const uint8_t *pb = s1 + (size_t)xb->sx0 * 3u;
                    r  = (uint8_t)(((uint64_t)(pa[0] * wy0 + pb[0] * wy1 + hy) * rec_y) >> 38);
                    gr = (uint8_t)(((uint64_t)(pa[1] * wy0 + pb[1] * wy1 + hy) * rec_y) >> 38);
                    b  = (uint8_t)(((uint64_t)(pa[2] * wy0 + pb[2] * wy1 + hy) * rec_y) >> 38);
                } else if (xb->sx1 == xb->sx0 + 1) {
                    const uint8_t *pa = s0 + (size_t)xb->sx0 * 3u;
                    const uint8_t *pb = s1 + (size_t)xb->sx0 * 3u;
                    uint32_t w00 = wy0 * xb->w0, w10 = wy0 * xb->w1;
                    uint32_t w01 = wy1 * xb->w0, w11 = wy1 * xb->w1;
                    uint32_t cnt = wyt * xb->wx_total, h = cnt >> 1;
                    r  = (uint8_t)((pa[0] * w00 + pa[3] * w10 + pb[0] * w01 + pb[3] * w11 + h) / cnt);
                    gr = (uint8_t)((pa[1] * w00 + pa[4] * w10 + pb[1] * w01 + pb[4] * w11 + h) / cnt);
                    b  = (uint8_t)((pa[2] * w00 + pa[5] * w10 + pb[2] * w01 + pb[5] * w11 + h) / cnt);
                } else {
                    const uint8_t *pa0 = s0 + (size_t)xb->sx0 * 3u, *pa1 = s0 + (size_t)xb->sx1 * 3u;
                    const uint8_t *pb0 = s1 + (size_t)xb->sx0 * 3u, *pb1 = s1 + (size_t)xb->sx1 * 3u;
                    uint32_t ma[3], mb[3];
                    giant_sum_rgb(pa0 + 3, xb->sx1 - xb->sx0 - 1, ma);
                    giant_sum_rgb(pb0 + 3, xb->sx1 - xb->sx0 - 1, mb);
                    uint64_t sr = (uint64_t)wy0 * ((uint64_t)pa0[0] * xb->w0 + (uint64_t)ma[0] * PGB_GIANT_ONE + (uint64_t)pa1[0] * xb->w1)
                                + (uint64_t)wy1 * ((uint64_t)pb0[0] * xb->w0 + (uint64_t)mb[0] * PGB_GIANT_ONE + (uint64_t)pb1[0] * xb->w1);
                    uint64_t sg = (uint64_t)wy0 * ((uint64_t)pa0[1] * xb->w0 + (uint64_t)ma[1] * PGB_GIANT_ONE + (uint64_t)pa1[1] * xb->w1)
                                + (uint64_t)wy1 * ((uint64_t)pb0[1] * xb->w0 + (uint64_t)mb[1] * PGB_GIANT_ONE + (uint64_t)pb1[1] * xb->w1);
                    uint64_t sb = (uint64_t)wy0 * ((uint64_t)pa0[2] * xb->w0 + (uint64_t)ma[2] * PGB_GIANT_ONE + (uint64_t)pa1[2] * xb->w1)
                                + (uint64_t)wy1 * ((uint64_t)pb0[2] * xb->w0 + (uint64_t)mb[2] * PGB_GIANT_ONE + (uint64_t)pb1[2] * xb->w1);
                    uint64_t cnt = (uint64_t)wyt * (uint64_t)xb->wx_total, h = cnt >> 1;
                    r  = (uint8_t)((sr + h) / cnt);
                    gr = (uint8_t)((sg + h) / cnt);
                    b  = (uint8_t)((sb + h) / cnt);
                }
                if (full_row && g->cov_x[x] >= 1.0f) {
                    uint8_t *dp = drow + (size_t)along * 4u;
                    dp[0] = r; dp[1] = gr; dp[2] = b; dp[3] = 255;
                } else {
                    giant_put_px(g, dy, x, across, along, r, gr, b, mc->plain);
                }
            }
            continue;
        }

        if (!acc.r) {
            if (!giant_acc_alloc(&acc, bx_cnt, g->ncomp == 4)) return;
        } else {
            giant_acc_clear(&acc, bx_cnt);
        }
        for (int sy = sy0; sy <= sy1; sy++) {
            int64_t rlo = (int64_t)sy * PGB_GIANT_ONE, rhi = rlo + PGB_GIANT_ONE;
            uint64_t wy = (uint64_t)((ey1 < rhi ? ey1 : rhi) - (ey0 > rlo ? ey0 : rlo));
            giant_add_row_xbins(g, xbins, &acc, mc->dec + (size_t)sy * g->src_row_bytes, wy);
        }
        giant_write_dst_row(g, dy, &acc);
    }
    free(acc.r);
}

static bool giant_mem_render(const giant_img_ctx *g, const uint8_t *dec, int nthreads) {
    int nrows = g->vis_dy1 - g->vis_dy0;
    if (nrows <= 0 || g->bin_x_cnt <= 0) return true;
    giant_xbin *xbins = (giant_xbin *)malloc((size_t)g->bin_x_cnt * sizeof(giant_xbin));
    if (!xbins) return false;
    for (int x = 0; x < g->bin_x_cnt; x++) {
        int64_t ex0 = g->edge_x[x], ex1 = g->edge_x[x + 1];
        if (ex1 <= ex0) {
            xbins[x] = (giant_xbin){ 0, -1, 0, 0, 0, 0 };
            continue;
        }
        int64_t first = ex0 / PGB_GIANT_ONE;
        int64_t last = (ex1 - 1) / PGB_GIANT_ONE;
        uint32_t wx = (uint32_t)(ex1 - ex0);
        uint32_t w0 = (first == last) ? wx : (uint32_t)((first + 1) * PGB_GIANT_ONE - ex0);
        uint32_t w1 = (first == last) ? 0u : (uint32_t)(ex1 - last * PGB_GIANT_ONE);
        uint64_t rec = (wx >= 1u && wx <= 32767u) ? (((1ULL << 38) + wx - 1u) / wx) : 0ULL;
        xbins[x] = (giant_xbin){ (int)first, (int)last, w0, w1, wx, rec };
    }
    int n_chunks = (nthreads > 1 && nrows >= 32) ? PGB_MIN(nrows, nthreads * 4) : 1;
    giant_mem_ctx mc = {
        .g = g, .dec = dec, .xbins = xbins, .nrows = nrows, .n_chunks = n_chunks,
        .plain = (g->bm == PGB_BM_NORMAL && g->alpha >= 0.999 && !g->dst->clip && !g->smask),
        .fast_rgb = (!g->icc && !g->has_decode && g->ncomp == 3)
    };
    if (n_chunks > 1) pgb_parallel_for(n_chunks, nthreads, giant_mem_chunk_task, &mc);
    else giant_mem_chunk_task(0, 0, &mc);
    free(xbins);
    return true;
}

/* Undoes the predictor of an image as it is inflated. A row whose filter does not look at the one above starts afresh:
 * from there on, another core can go ahead */
typedef struct giant_pred {
    giant_img_ctx *g;
    size_t stride, tag;     /* bytes of a row as stored, and how many of those are for its filter */
    uint8_t *carry;         /* row cut by the end of what came before */
    size_t carry_len;
    uint8_t *above, *next;  /* last row done; and the one that will be */
    uint64_t row;           /* rows done */
    const uint8_t *const *bufs; /* what is at hand now, with where each piece starts */
    size_t *start;
    int n_bufs;
    size_t rows;
    size_t cut[PGB_GIANT_MAX_WORKERS + 1];
    bool failed;
} giant_pred;

static int giant_pred_piece(const giant_pred *c, size_t at) {
    int a = 0, b = c->n_bufs - 1;
    while (a < b) {
        const int m = (a + b + 1) / 2;
        if (c->start[m] <= at) a = m; else b = m - 1;
    }
    return a;
}

static uint8_t giant_pred_filter(const giant_pred *c, size_t row) {
    if (c->tag == 0) return 1;
    const size_t at = row * c->stride;
    const int k = giant_pred_piece(c, at);
    return c->bufs[k][at - c->start[k]];
}

static PGB_ALWAYS_INLINE uint8_t paeth(int a, int b, int c) {
    const int pa = abs(b - c), pb = abs(a - c), pc = abs(a + b - 2 * c);
    const int bc = pb <= pc ? b : c;
    return (uint8_t)(pa <= pb && pa <= pc ? a : bc);
}

static PGB_ALWAYS_INLINE void row_unfilter_n(uint8_t filter, uint8_t *restrict out, const uint8_t *restrict in,
                                             const uint8_t *restrict up, size_t n, const size_t bpp) {
    uint8_t a[4] = {0}, c[4] = {0};
    if (filter == 1) {
        for (size_t i = 0; i + bpp <= n; i += bpp) for (size_t k = 0; k < bpp; k++) out[i + k] = a[k] = (uint8_t)(a[k] + in[i + k]);
    } else if (filter == 2) {
        for (size_t i = 0; i < n; i++) out[i] = (uint8_t)(in[i] + up[i]);
    } else if (filter == 3) {
        for (size_t i = 0; i + bpp <= n; i += bpp) for (size_t k = 0; k < bpp; k++) out[i + k] = a[k] = (uint8_t)(in[i + k] + ((a[k] + up[i + k]) >> 1));
    } else if (filter == 4) {
        for (size_t i = 0; i + bpp <= n; i += bpp) {
            for (size_t k = 0; k < bpp; k++) {
                out[i + k] = a[k] = (uint8_t)(in[i + k] + paeth(a[k], up[i + k], c[k]));
                c[k] = up[i + k];
            }
        }
    } else {
        memcpy(out, in, n);
    }
}

static void row_unfilter(uint8_t filter, uint8_t *out, const uint8_t *in, const uint8_t *up, size_t n, int bpp) {
    if (bpp == 3) row_unfilter_n(filter, out, in, up, n, 3);
    else if (bpp == 4) row_unfilter_n(filter, out, in, up, n, 4);
    else row_unfilter_n(filter, out, in, up, n, 1);
}

static void giant_pred_task(int t, int wid, void *v) {
    (void)wid;
    giant_pred *c = (giant_pred *)v;
    const size_t rb = c->g->src_row_bytes, r0 = c->cut[t], r1 = c->cut[t + 1];
    if (r0 >= r1) return;
    uint8_t *mem = (uint8_t *)malloc(2u * rb + c->stride);
    if (!mem) { __atomic_store_n(&c->failed, true, __ATOMIC_RELAXED); return; }
    uint8_t *row[2] = { mem, mem + rb }, *whole = mem + 2u * rb;
    const uint8_t *up = c->above;
    for (size_t r = r0; r < r1; r++) {
        const size_t at = r * c->stride;
        int k = giant_pred_piece(c, at);
        const uint8_t *in = c->bufs[k] + (at - c->start[k]);
        if (c->start[k + 1] - at < c->stride) { /* in more than one piece */
            for (size_t got = 0; got < c->stride; k++) {
                const size_t off = at + got - c->start[k], n = PGB_MIN(c->start[k + 1] - (at + got), c->stride - got);
                memcpy(whole + got, c->bufs[k] + off, n);
                got += n;
            }
            in = whole;
        }
        uint8_t *out = row[r & 1u];
        row_unfilter(c->tag ? in[0] : 1, out, in + c->tag, up, rb, c->g->ncomp);
        giant_img_par_cb(out, rb, (c->row + r) * rb, t, c->g); /* `wid` may be shared by two tasks at once */
        up = out;
    }
    if (r1 == c->rows) memcpy(c->next, up, rb);
    free(mem);
}

static int giant_pred_wave(const uint8_t *const *bufs, const size_t *lens, int n_bufs, pgb_async *spare, void *ahead, void *v) {
    (void)spare; /* all of it is shared out: there are no idle cores */
    (void)ahead;
    giant_pred *c = (giant_pred *)v;
    const uint8_t **piece = (const uint8_t **)malloc(((size_t)n_bufs + 1u) * sizeof(*piece));
    size_t *start = (size_t *)malloc(((size_t)n_bufs + 2u) * sizeof(*start));
    if (!piece || !start) { free(piece); free(start); return -1; }
    int n = 0;
    start[0] = 0;
    if (c->carry_len) { piece[0] = c->carry; start[1] = c->carry_len; n = 1; }
    for (int i = 0; i < n_bufs; i++) {
        if (lens[i] == 0) continue;
        piece[n] = bufs[i];
        start[n + 1] = start[n] + lens[i];
        n++;
    }
    c->bufs = piece;
    c->start = start;
    c->n_bufs = n;
    c->rows = start[n] / c->stride;
    if (c->rows > 0) {
        const int nt = PGB_MAX(1, PGB_MIN(c->g->nthreads, PGB_GIANT_MAX_WORKERS));
        const int tasks = (int)PGB_MIN((size_t)PGB_MIN(nt * 4, PGB_GIANT_MAX_WORKERS), c->rows);
        c->cut[0] = 0;
        c->cut[tasks] = c->rows;
        for (int t = 1; t < tasks; t++) {
            size_t r = PGB_MAX(c->rows * (size_t)t / (size_t)tasks, c->cut[t - 1]);
            while (r < c->rows) {
                const uint8_t f = giant_pred_filter(c, r);
                if (f < 2 || f > 4) break;
                r++;
            }
            c->cut[t] = r;
        }
        pgb_parallel_for(tasks, nt, giant_pred_task, c);
        uint8_t *q = c->above;
        c->above = c->next;
        c->next = q;
        c->row += c->rows;
    }
    /* What is left, less than a row; it may be, whole or in part, the one kept before */
    const size_t done = c->rows * c->stride, left = start[n] - done;
    for (size_t got = 0, at = done; got < left;) {
        const int k = giant_pred_piece(c, at);
        const size_t m = start[k + 1] - at;
        if (piece[k] != c->carry || at != start[k]) memmove(c->carry + got, piece[k] + (at - start[k]), m);
        got += m;
        at += m;
    }
    c->carry_len = left;
    free(piece);
    free(start);
    return c->failed || c->row >= (uint64_t)c->g->src_h ? 1 : 0;
}

enum { GIANT_PRED_PX = 16000000 }; /* smaller ones fit in memory */

static bool giant_pred_run(giant_img_ctx *g, render_ctx *rc, const pgb_flate_src *f, bool tagged) {
    const size_t rb = g->src_row_bytes;
    uint8_t *mem = (uint8_t *)calloc(3u * rb + 1u, 1);
    if (!mem) return false;
    g->nthreads = rc->nthreads;
    giant_pred c = { .g = g, .tag = tagged ? 1u : 0u, .stride = rb + (tagged ? 1u : 0u), .above = mem, .next = mem + rb, .carry = mem + 2u * rb };
    if (f->fd >= 0) {
        pgb_inflate_zlib_parallel_stream_fd_wave(f->fd, f->off, f->len, rc->nthreads, giant_pred_wave, &c);
    } else {
        pgb_inflate_zlib_parallel_stream_wave(f->data, f->len, rc->nthreads, giant_pred_wave, &c);
    }
    free(mem);
    return !c.failed;
}

static inline bool render_mat_eq(pgb_mat a, pgb_mat b) {
    return fabs(a.a - b.a) <= 1e-12 && fabs(a.b - b.b) <= 1e-12 &&
           fabs(a.c - b.c) <= 1e-12 && fabs(a.d - b.d) <= 1e-12 &&
           fabs(a.e - b.e) <= 1e-12 && fabs(a.f - b.f) <= 1e-12;
}

/* ============================================================================
 * ISO 32000-1 Functions (Types 0/2/3/4) & Color Spaces (Lab, Separation, DeviceN, Indexed)
 * ============================================================================ */
/* One-off colour conversion; anything evaluated per pixel keeps its pgb_cs instead. */
static bool eval_cs_obj_rgb(pgb_doc *doc, const pgb_obj *res, const pgb_obj *cs_raw,
                            const double *comps, int n_comps, float *or_, float *og_, float *ob_) {
    pgb_cs *cs = pgb_cs_load(doc, res, cs_raw);
    if (!cs) return false;
    bool ok = n_comps >= pgb_cs_components(cs) && pgb_cs_get_kind(cs) != PGB_CS_PATTERN;
    if (ok) {
        float rgb[3];
        pgb_cs_to_rgb(cs, comps, rgb);
        *or_ = rgb[0]; *og_ = rgb[1]; *ob_ = rgb[2];
    }
    pgb_cs_free(doc, cs);
    return ok;
}

/* Where a name is written: what the resources of a form lack may be in those of its page */
static const pgb_obj *resources_with(const render_ctx *rc, const char *kind, const char *name) {
    const pgb_obj *const page = rc->doc->page_res;
    if (rc->resources == page || !page) return rc->resources;
    const pgb_obj *const all[2] = { rc->resources, page };
    for (int i = 0; i < 2; i++) {
        const pgb_obj *const d = pgb_dict_val(rc->doc, all[i], kind);
        if (d && d->type == PGB_OBJ_DICT && pgb_dict_get(d, name)) return all[i];
    }
    return rc->resources;
}

static bool eval_named_cs_rgb(render_ctx *rc, const char *cs_name,
                              const double *comps, int n_comps,
                              float *or_, float *og_, float *ob_) {
    if (!cs_name || !cs_name[0]) return false;
    if (strncmp(cs_name, "Device", 6) == 0) {
        const int n = cs_name[6] == 'G' ? 1 : cs_name[6] == 'R' ? 3 : 4;
        const pgb_cs *const def = def_spaces(rc)[n == 1 ? 0 : n - 2];
        if (def && n_comps >= n) {
            float rgb[3];
            pgb_cs_to_rgb(def, comps, rgb);
            *or_ = rgb[0]; *og_ = rgb[1]; *ob_ = rgb[2];
            return true;
        }
    }
    if (strcmp(cs_name, "DeviceRGB") == 0) {
        if (n_comps >= 3) {
            *or_ = (float)pgb_clampd(comps[0], 0.0, 1.0);
            *og_ = (float)pgb_clampd(comps[1], 0.0, 1.0);
            *ob_ = (float)pgb_clampd(comps[2], 0.0, 1.0);
            return true;
        }
        return false;
    }
    if (strcmp(cs_name, "DeviceGray") == 0) {
        if (n_comps >= 1) {
            *or_ = *og_ = *ob_ = (float)pgb_clampd(comps[0], 0.0, 1.0);
            return true;
        }
        return false;
    }
    if (strcmp(cs_name, "DeviceCMYK") == 0) {
        if (n_comps >= 4) {
            float rgb[3];
            pgb_icc_cmyk(NULL, comps, rgb);
            *or_ = rgb[0]; *og_ = rgb[1]; *ob_ = rgb[2];
            return true;
        }
        return false;
    }
    if (!rc->resources) return false;
    pgb_obj *csd = pgb_dict_get(resources_with(rc, "ColorSpace", cs_name), "ColorSpace");
    bool cd_o = false;
    csd = pgb_resolve(rc->doc, csd, &cd_o);
    bool ok = false;
    if (csd && csd->type == PGB_OBJ_DICT) {
        pgb_obj *cso = pgb_dict_get(csd, cs_name);
        if (cso) ok = eval_cs_obj_rgb(rc->doc, rc->resources, cso, comps, n_comps, or_, og_, ob_);
    }
    if (cd_o) pgb_obj_free(csd);
    return ok;
}

/* Converts decoded image samples of any depth and colour space to RGBA. Pixels whose raw samples all fall
 * inside [ck_min, ck_max] (colour key mask, §8.9.6.4) are left transparent. */
typedef struct img_conv_ctx {
    const pgb_cs *cs;
    const float *cmyk;
    const uint8_t *data;
    size_t len, row_bytes;
    int iw, ih, ncomp, bpc;
    const double *dec;
    const int64_t *ck_min, *ck_max;
    uint8_t *rgba;
    uint32_t lut1[2];
    const uint32_t *lut8;
    bool is_1bpc_1comp;
} img_conv_ctx;

static void image_samples_rows_task(int band_idx, int wid, void *v) {
    (void)wid;
    const img_conv_ctx *ctx = (const img_conv_ctx *)v;
    const int y0 = band_idx * 32;
    const int y1 = PGB_MIN(y0 + 32, ctx->ih);
    const int iw = ctx->iw;
    const size_t row_bytes = ctx->row_bytes;
    if (ctx->is_1bpc_1comp) {
        const uint32_t c0 = ctx->lut1[0], c1 = ctx->lut1[1];
        for (int y = y0; y < y1; y++) {
            size_t roff = (size_t)y * row_bytes;
            if (roff >= ctx->len) break;
            const uint8_t *row = ctx->data + roff;
            size_t avail = ctx->len - roff;
            uint32_t *dst = (uint32_t *)(ctx->rgba + (size_t)y * (size_t)iw * 4u);
            int x = 0;
            size_t full_bytes = (size_t)iw >> 3;
            if (full_bytes > avail) full_bytes = avail;
            for (size_t bi = 0; bi < full_bytes; bi++, x += 8) {
                uint8_t b = row[bi];
                if (b == 0u) {
                    dst[x] = dst[x+1] = dst[x+2] = dst[x+3] = dst[x+4] = dst[x+5] = dst[x+6] = dst[x+7] = c0;
                } else if (b == 0xFFu) {
                    dst[x] = dst[x+1] = dst[x+2] = dst[x+3] = dst[x+4] = dst[x+5] = dst[x+6] = dst[x+7] = c1;
                } else {
                    dst[x+0] = (b & 0x80u) ? c1 : c0;
                    dst[x+1] = (b & 0x40u) ? c1 : c0;
                    dst[x+2] = (b & 0x20u) ? c1 : c0;
                    dst[x+3] = (b & 0x10u) ? c1 : c0;
                    dst[x+4] = (b & 0x08u) ? c1 : c0;
                    dst[x+5] = (b & 0x04u) ? c1 : c0;
                    dst[x+6] = (b & 0x02u) ? c1 : c0;
                    dst[x+7] = (b & 0x01u) ? c1 : c0;
                }
            }
            for (; x < iw; x++) {
                size_t bi = (size_t)x >> 3;
                uint32_t bit = bi < avail ? ((uint32_t)(row[bi] >> (7 - (x & 7))) & 1u) : 0u;
                dst[x] = bit ? c1 : c0;
            }
        }
        return;
    }

    if (ctx->lut8) {
        const uint32_t *lut = ctx->lut8;
        const bool has_ck = ctx->ck_min != NULL;
        for (int y = y0; y < y1; y++) {
            size_t roff = (size_t)y * row_bytes;
            if (roff >= ctx->len) break;
            const uint8_t *row = ctx->data + roff;
            size_t avail = ctx->len - roff;
            uint32_t *dst = (uint32_t *)(ctx->rgba + (size_t)y * (size_t)iw * 4u);
            int nx = (size_t)iw < avail ? iw : (int)avail;
            if (!has_ck) {
                for (int x = 0; x < nx; x++) dst[x] = lut[row[x]];
                if (nx < iw) {
                    const uint32_t z = lut[0];
                    for (int x = nx; x < iw; x++) dst[x] = z;
                }
            } else {
                for (int x = 0; x < nx; x++) {
                    uint32_t u = lut[row[x]];
                    if (u != 0u) dst[x] = u;
                }
                if (nx < iw && lut[0] != 0u) {
                    const uint32_t z = lut[0];
                    for (int x = nx; x < iw; x++) dst[x] = z;
                }
            }
        }
        return;
    }

    const int ncomp = ctx->ncomp, bpc = ctx->bpc;
    const double inv_max = 1.0 / (double)((1u << bpc) - 1u);
    const size_t band_px = (size_t)(y1 - y0) * (size_t)iw;
    uint32_t mk_stk[256], mv_stk[256];
    uint32_t *memo_key = NULL, *memo_val = NULL;
    uint32_t memo_shift = 20u;
    bool memo_heap = false;
    bool memo_ok = (ncomp * bpc <= 32) && (band_px >= 16u);
    if (memo_ok) {
        if (band_px < 512u) {
            memo_key = mk_stk;
            memo_val = mv_stk;
            memset(mv_stk, 0, sizeof(mv_stk));
            memo_shift = 24u;
        } else {
            memo_key = (uint32_t *)malloc(4096u * sizeof(uint32_t));
            memo_val = (uint32_t *)calloc(4096u, sizeof(uint32_t));
            if (memo_key && memo_val) { memo_heap = true; memo_shift = 20u; }
            else { free(memo_key); free(memo_val); memo_key = memo_val = NULL; memo_ok = false; }
        }
    }

    double dec_off[PGB_FN_MAX_OUT], dec_step[PGB_FN_MAX_OUT];
    for (int c = 0; c < ncomp; c++) {
        dec_off[c] = ctx->dec[c * 2];
        dec_step[c] = (ctx->dec[c * 2 + 1] - ctx->dec[c * 2]) * inv_max;
    }

    for (int y = y0; y < y1; y++) {
        size_t roff = (size_t)y * row_bytes;
        if (roff >= ctx->len) break;
        const uint8_t *row = ctx->data + roff;
        size_t avail = ctx->len - roff;
        if (bpc == 8 && ncomp <= 4 && !ctx->ck_min && (size_t)iw * (size_t)ncomp <= avail) {
            uint8_t *drow = ctx->rgba + (size_t)y * (size_t)iw * 4u;
            const uint8_t *sp = row;
            for (int x = 0; x < iw; x++, sp += ncomp, drow += 4) {
                uint32_t key = 0u;
                if (ncomp == 4)      key = ((uint32_t)sp[0] << 24) | ((uint32_t)sp[1] << 16) | ((uint32_t)sp[2] << 8) | sp[3];
                else if (ncomp == 3) key = ((uint32_t)sp[0] << 16) | ((uint32_t)sp[1] << 8) | sp[2];
                else if (ncomp == 2) key = ((uint32_t)sp[0] << 8) | sp[1];
                else                 key = sp[0];
                uint32_t h = (key * 2654435761u) >> memo_shift;
                if (memo_ok && memo_val[h] != 0u && memo_key[h] == key) {
                    memcpy(drow, &memo_val[h], 4);
                    continue;
                }
                double cv[4];
                float rgb[3];
                for (int c = 0; c < ncomp; c++) cv[c] = dec_off[c] + (double)sp[c] * dec_step[c];
                if (ctx->cmyk) pgb_icc_fast_cmyk(ctx->cmyk, cv, rgb);
                else if (ctx->cs) pgb_cs_to_rgb(ctx->cs, cv, rgb);
                else for (int c = 0; c < 3; c++) rgb[c] = (float)cv[ncomp >= 3 ? c : 0];
                drow[0] = pgb_f2u8(rgb[0]);
                drow[1] = pgb_f2u8(rgb[1]);
                drow[2] = pgb_f2u8(rgb[2]);
                drow[3] = 255u;
                if (memo_ok) {
                    memo_key[h] = key;
                    memcpy(&memo_val[h], drow, 4);
                }
            }
            continue;
        }
        for (int x = 0; x < iw; x++) {
            uint32_t raw[PGB_FN_MAX_OUT];
            uint32_t key = 0;
            bool ck_hit = ctx->ck_min != NULL;
            for (int c = 0; c < ncomp; c++) {
                size_t bit = ((size_t)x * (size_t)ncomp + (size_t)c) * (size_t)bpc;
                size_t bi = bit >> 3;
                uint32_t val = 0;
                if (bi < avail) {
                    if (bpc == 8) val = row[bi];
                    else if (bpc == 16) val = ((uint32_t)row[bi] << 8) | (bi + 1 < avail ? row[bi + 1] : 0u);
                    else val = (uint32_t)(row[bi] >> (8 - bpc - (int)(bit & 7u))) & ((1u << bpc) - 1u);
                }
                raw[c] = val;
                key = bpc == 16 && ncomp > 2 ? 0 : (uint32_t)(((uint64_t)key << bpc) | val);
                if (ck_hit && ((int64_t)val < ctx->ck_min[c] || (int64_t)val > ctx->ck_max[c])) ck_hit = false;
            }
            if (ck_hit) continue;
            uint8_t *px = ctx->rgba + ((size_t)y * (size_t)iw + (size_t)x) * 4u;
            uint32_t h = (key * 2654435761u) >> memo_shift;
            if (memo_ok && memo_val[h] != 0 && memo_key[h] == key) {
                memcpy(px, &memo_val[h], 4);
                continue;
            }
            double cv[PGB_FN_MAX_OUT];
            float rgb[3];
            for (int c = 0; c < ncomp; c++) cv[c] = dec_off[c] + (double)raw[c] * dec_step[c];
            if (ctx->cmyk) {
                pgb_icc_fast_cmyk(ctx->cmyk, cv, rgb);
            } else if (ctx->cs) {
                pgb_cs_to_rgb(ctx->cs, cv, rgb);
            } else {
                for (int c = 0; c < 3; c++) rgb[c] = (float)cv[ncomp >= 3 ? c : 0];
            }
            px[0] = pgb_f2u8(rgb[0]);
            px[1] = pgb_f2u8(rgb[1]);
            px[2] = pgb_f2u8(rgb[2]);
            px[3] = 255;
            if (memo_ok) {
                memo_key[h] = key;
                memcpy(&memo_val[h], px, 4);
            }
        }
    }
    if (memo_heap) {
        free(memo_key);
        free(memo_val);
    }
}

static void image_samples_to_rgba_mt(const pgb_cs *cs, const uint8_t *data, size_t len, int iw, int ih,
                                     int ncomp, int bpc, const double *dec,
                                     const int64_t *ck_min, const int64_t *ck_max, uint8_t *rgba, int nthreads) {
    size_t row_bytes = ((size_t)iw * (size_t)ncomp * (size_t)bpc + 7u) / 8u;
    const size_t npx = (size_t)iw * (size_t)ih;
    const float *cmyk = cs && pgb_cs_get_kind(cs) == PGB_CS_CMYK && npx > 40000u
                        ? pgb_icc_fast_table(pgb_cs_profile(cs)) : NULL;
    uint32_t lut8_buf[256];
    img_conv_ctx ctx = { cs, cmyk, data, len, row_bytes, iw, ih, ncomp, bpc, dec, ck_min, ck_max, rgba, {0, 0}, NULL, false };
    if (bpc == 1 && ncomp == 1 && !ck_min) {
        ctx.is_1bpc_1comp = true;
        for (int b = 0; b < 2; b++) {
            double cv = dec[0] + (double)b * (dec[1] - dec[0]);
            float rgb[3];
            if (cs) pgb_cs_to_rgb(cs, &cv, rgb);
            else rgb[0] = rgb[1] = rgb[2] = (float)cv;
            uint8_t px[4] = { pgb_f2u8(rgb[0]), pgb_f2u8(rgb[1]), pgb_f2u8(rgb[2]), 255u };
            memcpy(&ctx.lut1[b], px, 4);
        }
    } else if (bpc == 8 && ncomp == 1 && npx >= 256u) {
        const double off = dec[0], step = (dec[1] - dec[0]) / 255.0;
        for (int v = 0; v < 256; v++) {
            if (ck_min && ((int64_t)v >= ck_min[0] && (int64_t)v <= ck_max[0])) {
                lut8_buf[v] = 0u;
                continue;
            }
            double cv = off + (double)v * step;
            float rgb[3];
            if (cs) pgb_cs_to_rgb(cs, &cv, rgb);
            else rgb[0] = rgb[1] = rgb[2] = (float)cv;
            uint8_t px[4] = { pgb_f2u8(rgb[0]), pgb_f2u8(rgb[1]), pgb_f2u8(rgb[2]), 255u };
            memcpy(&lut8_buf[v], px, 4);
        }
        ctx.lut8 = lut8_buf;
    }
    int n_bands = (ih + 31) / 32;
    const uint64_t px_cost = (cmyk != NULL || (cs && ncomp >= 3 && pgb_cs_get_kind(cs) != PGB_CS_RGB)) ? 12u : 2u;
    pgb_parallel_for_work(n_bands, nthreads, (uint64_t)npx * px_cost, image_samples_rows_task, &ctx);
}

static void image_samples_to_rgba(const pgb_cs *cs, const uint8_t *data, size_t len, int iw, int ih,
                                  int ncomp, int bpc, const double *dec,
                                  const int64_t *ck_min, const int64_t *ck_max, uint8_t *rgba) {
    image_samples_to_rgba_mt(cs, data, len, iw, ih, ncomp, bpc, dec, ck_min, ck_max, rgba, 1);
}

static bool stream_is_mask(pgb_doc *doc, const pgb_obj *stm) {
    bool own = false;
    pgb_obj *im = pgb_resolve(doc, pgb_dict_get(stm, "ImageMask"), &own);
    bool yes = im && im->type == PGB_OBJ_BOOL && im->u.b;
    if (own) pgb_obj_free(im);
    return yes;
}

/* The colour that the samples of an image were blended with beforehand (§11.6.5.3) */
static bool image_matte(pgb_doc *doc, const pgb_obj *mask, const pgb_cs *cs, int ncomp, float rgb[3]) {
    bool own = false;
    pgb_obj *arr = pgb_resolve(doc, pgb_dict_get(mask, "Matte"), &own);
    const bool ok = arr && arr->type == PGB_OBJ_ARRAY && arr->u.arr.len >= 1;
    if (ok) {
        double v[PGB_FN_MAX_OUT] = {0};
        int n = arr->u.arr.len > PGB_FN_MAX_OUT ? PGB_FN_MAX_OUT : (int)arr->u.arr.len;
        for (int i = 0; i < n; i++) pgb_obj_as_num(pgb_val(doc, arr->u.arr.items[i]), &v[i]);
        if (cs && n >= ncomp) pgb_cs_to_rgb(cs, v, rgb);
        else for (int c = 0; c < 3; c++) rgb[c] = (float)pgb_clampd(v[n >= 3 ? c : 0], 0.0, 1.0);
    }
    if (own) pgb_obj_free(arr);
    return ok;
}

static void paint_pattern_mask_box(render_ctx *rc, const pgb_obj *po, int num, bool stroke,
                                   uint8_t *mask, int mx0, int my0, int mw, int mh);
static pgb_obj *find_pattern(render_ctx *rc, bool stroke, int *num, bool *own);

static inline bool rgba_zero_16px(const uint8_t *p) {
#if PGB_AVX2
    __m256i a = _mm256_loadu_si256((const __m256i *)p);
    __m256i b = _mm256_loadu_si256((const __m256i *)(p + 32));
    __m256i o = _mm256_or_si256(a, b);
    return _mm256_testz_si256(o, o) != 0;
#elif defined(__SSE2__)
    __m128i o = _mm_or_si128(_mm_or_si128(_mm_loadu_si128((const __m128i *)p),
                                          _mm_loadu_si128((const __m128i *)(p + 16))),
                             _mm_or_si128(_mm_loadu_si128((const __m128i *)(p + 32)),
                                          _mm_loadu_si128((const __m128i *)(p + 48))));
    return _mm_movemask_epi8(_mm_cmpeq_epi8(o, _mm_setzero_si128())) == 0xFFFF;
#elif PGB_ARM64
    uint32x4_t o = vorrq_u32(vorrq_u32(vld1q_u32((const uint32_t *)p),
                                       vld1q_u32((const uint32_t *)(p + 16))),
                             vorrq_u32(vld1q_u32((const uint32_t *)(p + 32)),
                                       vld1q_u32((const uint32_t *)(p + 48))));
    return vmaxvq_u32(o) == 0u;
#else
    static const uint8_t zero64[64] = {0};
    return memcmp(p, zero64, 64) == 0;
#endif
}

/* Takes what was painted on `obj` (placed at (ox, oy) on rc->surf) as the shape for the current fill pattern,
 * trimming to its non-zero alpha bounding box so small ImageMasks and glyphs avoid full-page buffers. */
static void paint_alpha_with_pattern_box(render_ctx *rc, const pgb_surface *obj, int ox, int oy,
                                         bool apply_surf_clip, int out_dirty[4]) {
    if (out_dirty) out_dirty[0] = out_dirty[1] = out_dirty[2] = out_dirty[3] = 0;
    if (!obj || !obj->rgba || obj->w <= 0 || obj->h <= 0) return;
    int ow = obj->w, oh = obj->h;
    int scan_x0 = 0, scan_y0 = 0, scan_x1 = ow, scan_y1 = oh;
    if (obj->track_dirty) {
        scan_x0 = PGB_MAX(0, obj->dirty_x0);
        scan_y0 = PGB_MAX(0, obj->dirty_y0);
        scan_x1 = PGB_MIN(ow, obj->dirty_x1);
        scan_y1 = PGB_MIN(oh, obj->dirty_y1);
        if (scan_x0 >= scan_x1 || scan_y0 >= scan_y1) return;
    }
    int y0 = oh, y1 = 0, x0 = ow, x1 = 0;
    const bool use_clip = apply_surf_clip && rc->surf->clip != NULL;
    for (int y = scan_y0; y < scan_y1; y++) {
        int rcx0 = 0, rcx1 = rc->surf->w;
        const uint8_t *crow = use_clip ? pgb_surf_clip_row(rc->surf, oy + y, &rcx0, &rcx1) : NULL;
        if (use_clip && !crow) continue;
        int sx0 = crow ? PGB_MAX(scan_x0, rcx0 - ox) : scan_x0;
        int sx1 = crow ? PGB_MIN(scan_x1, rcx1 - ox) : scan_x1;
        if (sx0 >= sx1) continue;
        const uint8_t *row = obj->rgba + (size_t)y * (size_t)ow * 4u;
        int a = sx0, e = sx1;
        while (a + 16 <= e && rgba_zero_16px(row + (size_t)a * 4u)) a += 16;
        while (a < e && (row[(size_t)a * 4u + 3u] == 0u || (crow && crow[ox + a - rcx0] == 0u))) a++;
        if (a == e) continue;
        while (e - 16 >= a && rgba_zero_16px(row + (size_t)(e - 16) * 4u)) e -= 16;
        while (e > a && (row[(size_t)(e - 1) * 4u + 3u] == 0u || (crow && crow[ox + e - 1 - rcx0] == 0u))) e--;
        if (a < x0) x0 = a;
        if (e > x1) x1 = e;
        if (y < y0) y0 = y;
        y1 = y + 1;
    }
    if (y1 <= y0 || x1 <= x0) return;
    if (out_dirty) { out_dirty[0] = x0; out_dirty[1] = y0; out_dirty[2] = x1; out_dirty[3] = y1; }
    int mw = x1 - x0, mh = y1 - y0;
    int num = 0;
    bool own = false;
    pgb_obj *po = find_pattern(rc, false, &num, &own);
    if (!po) return;
    uint8_t *mask = (uint8_t *)malloc((size_t)mw * (size_t)mh);
    if (mask) {
        for (int y = y0; y < y1; y++) {
            int rcx0 = 0, rcx1 = rc->surf->w;
            const uint8_t *crow = use_clip ? pgb_surf_clip_row(rc->surf, oy + y, &rcx0, &rcx1) : NULL;
            const uint8_t *srow = obj->rgba + ((size_t)y * (size_t)ow + (size_t)x0) * 4u;
            uint8_t *drow = mask + (size_t)(y - y0) * (size_t)mw;
            if (!use_clip) {
                for (int x = 0; x < mw; x++) drow[x] = srow[(size_t)x * 4u + 3u];
            } else if (!crow) {
                memset(drow, 0, (size_t)mw);
            } else {
                for (int x = 0; x < mw; x++) {
                    int gx = ox + x0 + x;
                    if (gx < rcx0 || gx >= rcx1) { drow[x] = 0u; continue; }
                    uint32_t cv = crow[gx - rcx0];
                    uint32_t a = srow[(size_t)x * 4u + 3u];
                    if (cv == 255u) drow[x] = (uint8_t)a;
                    else if (cv == 0u || a == 0u) drow[x] = 0u;
                    else { uint32_t t = a * cv + 128u; drow[x] = (uint8_t)((t + (t >> 8)) >> 8); }
                }
            }
        }
        paint_pattern_mask_box(rc, po, num, false, mask, ox + x0, oy + y0, mw, mh);
        free(mask);
    }
    if (own) pgb_obj_free(po);
}

/* By how much a soft mask has to be reduced to stay under 16 million samples */
static int64_t mask_reduction(int64_t w, int64_t h) {
    int64_t k = 1;
    while (w / k > 0 && h / k > 0 && (w / k) * (h / k) > 16777216) k++;
    return k;
}

static int64_t samples_enough(int64_t n, double seen);
/* The size that a soft mask is brought down to before it is used */
static void mask_size_for(int64_t *w, int64_t *h, double seen_w, double seen_h, bool as_it_is) {
    const int64_t nw = samples_enough(*w, seen_w), nh = samples_enough(*h, seen_h);
    if (!as_it_is && *w * *h >= 4000000 && nw * nh * 4 <= *w * *h) { *w = nw; *h = nh; }
    const int64_t cut = mask_reduction(*w, *h);
    *w /= cut;
    *h /= cut;
}

/* How many samples are enough for something that is seen `seen` pixels long: past these, each one is the average of
 * those that fall in it */
enum { PER_PIXEL = 4 };
static int64_t samples_enough(int64_t n, double seen) {
    return seen * PER_PIXEL < (double)n ? PGB_MAX((int64_t)ceil(seen * PER_PIXEL), 1) : n;
}

static inline uint32_t bits_set(const uint8_t *p, size_t from, size_t to) {
    uint32_t n = 0;
    size_t a = from >> 3, b = to >> 3;
    const uint32_t first = 0xffu >> (from & 7u), last = ~(0xffu >> (to & 7u)) & 0xffu;
    if (a == b) return (uint32_t)__builtin_popcount(p[a] & first & last);
    n = (uint32_t)__builtin_popcount(p[a++] & first);
    for (; a + 8u <= b; a += 8u) {
        uint64_t v;
        memcpy(&v, p + a, 8);
        n += (uint32_t)__builtin_popcountll(v);
    }
    for (; a < b; a++) n += (uint32_t)__builtin_popcount(p[a]);
    return last ? n + (uint32_t)__builtin_popcount(p[b] & last) : n;
}

typedef struct mask_shrink_ctx {
    const uint8_t *data;
    uint8_t *out;
    size_t len, row, step;
    int64_t w, h, nw, nh;
    int bits;
    atomic_bool failed;
} mask_shrink_ctx;

static void mask_shrink_task(int y, int wid, void *v) {
    (void)wid;
    mask_shrink_ctx *c = (mask_shrink_ctx *)v;
    uint64_t *sum = (uint64_t *)calloc((size_t)c->nw, sizeof(uint64_t));
    if (!sum) { atomic_store(&c->failed, true); return; }
    const uint32_t top = (1u << c->bits) - 1u;
    const int64_t y0 = y * c->h / c->nh, y1 = (y + 1) * c->h / c->nh;
    for (int64_t j = y0; j < y1; j++) {
        const size_t at = (size_t)j * c->row;
        if (at >= c->len) break;
        const uint8_t *p = c->data + at;
        const size_t has = (c->len - at) * 8u / ((size_t)c->bits * c->step);
        for (int64_t x = 0; x < c->nw; x++) {
            const size_t a = (size_t)(x * c->w / c->nw), b = PGB_MIN((size_t)((x + 1) * c->w / c->nw), has);
            if (a >= b) continue;
            if (c->bits == 1 && c->step == 1) { sum[x] += bits_set(p, a, b); continue; }
            uint64_t t = 0;
            if (c->bits == 8) for (size_t i = a; i < b; i++) t += p[i * c->step];
            else if (c->bits == 16) for (size_t i = a; i < b; i++) t += (uint32_t)p[i * c->step * 2u] << 8 | p[i * c->step * 2u + 1u];
            else for (size_t i = a, bit = a * c->step * (size_t)c->bits; i < b; i++, bit += c->step * (size_t)c->bits) {
                t += ((uint32_t)p[bit >> 3] >> (8u - (uint32_t)c->bits - (bit & 7u))) & top;
            }
            sum[x] += t;
        }
    }
    for (int64_t x = 0; x < c->nw; x++) {
        const uint64_t n = (uint64_t)((x + 1) * c->w / c->nw - x * c->w / c->nw) * (uint64_t)(y1 - y0) * top;
        c->out[(size_t)y * (size_t)c->nw + (size_t)x] = (uint8_t)((sum[x] * 255u + n / 2u) / n);
    }
    free(sum);
}

/* Averages a mask into nw by nh samples of 8 bits */
static bool mask_shrink(uint8_t **data, size_t *len, size_t row, int64_t w, int64_t h, int bits, size_t step, int64_t nw, int64_t nh, int nthreads) {
    if (nw < 1 || nh < 1 || nw > w || nh > h) return false;
    mask_shrink_ctx c = { *data, (uint8_t *)malloc((size_t)(nw * nh)), *len, row, step, w, h, nw, nh, bits, false };
    if (!c.out) return false;
    pgb_parallel_for((int)nh, nthreads, mask_shrink_task, &c);
    if (atomic_load(&c.failed)) { free(c.out); return false; }
    free(*data);
    *data = c.out;
    *len = (size_t)(nw * nh);
    return true;
}

typedef struct image_shrink_ctx {
    const pgb_cs *cs;
    const uint8_t *data;
    size_t len, row;
    int64_t w, h, nw, nh;
    int ncomp, bpc;
    const double *dec;
    const int64_t *ck_min, *ck_max;
    bool two;          /* one bit for each pixel: just two colours */
    _Alignas(uint32_t) uint8_t tone[2][4];
    uint8_t *out;
    atomic_bool failed;
} image_shrink_ctx;

static void image_shrink_task(int y, int wid, void *v) {
    (void)wid;
    image_shrink_ctx *c = (image_shrink_ctx *)v;
    const int64_t y0 = y * c->h / c->nh, y1 = (y + 1) * c->h / c->nh;
    uint64_t *sum = (uint64_t *)calloc((size_t)c->nw * 4u, sizeof(uint64_t));
    uint8_t *px = c->two ? NULL : (uint8_t *)malloc((size_t)c->w * 4u);
    if (!sum || (!px && !c->two)) atomic_store(&c->failed, true);
    for (int64_t j = y0; j < y1 && sum && (px || c->two); j++) {
        const size_t at = (size_t)j * c->row;
        if (at >= c->len) break;
        const uint8_t *p = c->data + at;
        if (c->two) {
            const size_t has = (c->len - at) * 8u;
            for (int64_t x = 0; x < c->nw; x++) {
                const size_t a = (size_t)(x * c->w / c->nw), b = PGB_MIN((size_t)((x + 1) * c->w / c->nw), has);
                if (a >= b) continue;
                const uint32_t on = bits_set(p, a, b), off = (uint32_t)(b - a) - on;
                for (int k = 0; k < 4; k++) sum[x * 4 + k] += on * c->tone[1][k] + off * c->tone[0][k];
            }
            continue;
        }
        memset(px, 0, (size_t)c->w * 4u);
        image_samples_to_rgba(c->cs, p, PGB_MIN(c->len - at, c->row), (int)c->w, 1, c->ncomp, c->bpc, c->dec, c->ck_min, c->ck_max, px);
        const uint8_t *s = px;
        for (int64_t x = 0; x < c->nw; x++) {
            uint32_t t[4] = { 0, 0, 0, 0 };
            for (int64_t i = x * c->w / c->nw, b = (x + 1) * c->w / c->nw; i < b; i++, s += 4) for (int k = 0; k < 4; k++) t[k] += s[k];
            for (int k = 0; k < 4; k++) sum[x * 4 + k] += t[k];
        }
    }
    for (int64_t x = 0; x < c->nw && sum; x++) {
        const uint64_t n = (uint64_t)((x + 1) * c->w / c->nw - x * c->w / c->nw) * (uint64_t)(y1 - y0);
        for (int k = 0; k < 4; k++) c->out[((size_t)y * (size_t)c->nw + (size_t)x) * 4u + (size_t)k] = (uint8_t)((sum[x * 4 + k] + n / 2u) / n);
    }
    free(px);
    free(sum);
}


/* Last step of an image: its rows, repeated to the size of a finer mask, through that mask. All of it row by row */
typedef struct image_finish_ctx {
    const uint8_t *raw;     /* 8-bit gray or RGB, or NULL: then what is in rgba */
    size_t raw_len;
    int ncomp;
    const uint8_t *rgba;
    int iw, ih;
    uint8_t *out;
    int w, h;
    const int32_t *from;    /* for each column, that of the image, or NULL if it is the same one */
    const uint8_t *mask;    /* or NULL */
    size_t mask_len, mask_row;
    int mw, mh, mbpc, mstep;
    const int32_t *mask_from;
    uint8_t tone[256];      /* opacity for each sample */
    bool plain_tone, matted;
    double d0, d1;
    float matte[3];
    int32_t unmatte[256][4]; /* for each sample, what its pixels get added, in 16.16 with the rounding */
    atomic_bool failed;
} image_finish_ctx;

static void gray_or_rgb_to_rgba(uint8_t *dst, const uint8_t *src, int ncomp, int n) {
    int i = 0;
    if (ncomp == 1) {
#if PGB_ARM64
        for (; i + 16 <= n; i += 16) {
            const uint8x16_t v = vld1q_u8(src + i);
            vst4q_u8(dst + (size_t)i * 4u, ((uint8x16x4_t){{ v, v, v, vdupq_n_u8(255) }}));
        }
#elif defined(__SSE2__)
        for (; i + 16 <= n; i += 16) {
            const __m128i v = _mm_loadu_si128((const __m128i *)(src + i)), all = _mm_set1_epi8(-1);
            const __m128i a0 = _mm_unpacklo_epi8(v, v), a1 = _mm_unpackhi_epi8(v, v), b0 = _mm_unpacklo_epi8(v, all), b1 = _mm_unpackhi_epi8(v, all);
            _mm_storeu_si128((__m128i *)(dst + (size_t)i * 4u), _mm_unpacklo_epi16(a0, b0));
            _mm_storeu_si128((__m128i *)(dst + (size_t)i * 4u + 16), _mm_unpackhi_epi16(a0, b0));
            _mm_storeu_si128((__m128i *)(dst + (size_t)i * 4u + 32), _mm_unpacklo_epi16(a1, b1));
            _mm_storeu_si128((__m128i *)(dst + (size_t)i * 4u + 48), _mm_unpackhi_epi16(a1, b1));
        }
#endif
        for (; i < n; i++) {
            uint8_t *d = dst + (size_t)i * 4u;
            d[0] = d[1] = d[2] = src[i];
            d[3] = 255;
        }
        return;
    }
#if PGB_ARM64
    for (; i + 16 <= n; i += 16) {
        const uint8x16x3_t v = vld3q_u8(src + (size_t)i * 3u);
        vst4q_u8(dst + (size_t)i * 4u, ((uint8x16x4_t){{ v.val[0], v.val[1], v.val[2], vdupq_n_u8(255) }}));
    }
#endif
    static const uint8_t opaque[4] = { 0, 0, 0, 255 };
    uint32_t a;
    memcpy(&a, opaque, 4);
    for (; i + 1 < n; i++) {
        uint32_t v;
        memcpy(&v, src + (size_t)i * 3u, 4);
        v |= a;
        memcpy(dst + (size_t)i * 4u, &v, 4);
    }
    for (; i < n; i++) {
        memcpy(dst + (size_t)i * 4u, src + (size_t)i * 3u, 3);
        dst[(size_t)i * 4u + 3u] = 255;
    }
}

/* Gives n pixels these opacities, whatever they had, and leaves them multiplied by them */
static void row_through_mask(uint8_t *px, const uint8_t *a, int n) {
    int i = 0;
#if PGB_ARM64
    for (; i + 8 <= n; i += 8) {
        uint8x8x4_t s = vld4_u8(px + (size_t)i * 4u);
        const uint8x8_t m = vld1_u8(a + i);
        for (int k = 0; k < 3; k++) {
            const uint16x8_t t = vaddq_u16(vmull_u8(s.val[k], m), vdupq_n_u16(128));
            s.val[k] = vshrn_n_u16(vsraq_n_u16(t, t, 8), 8);
        }
        s.val[3] = m;
        vst4_u8(px + (size_t)i * 4u, s);
    }
#elif defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128(), half = _mm_set1_epi16(128), opaque = _mm_set1_epi32((int)0xff000000u);
    for (; i + 4 <= n; i += 4) {
        int32_t four;
        memcpy(&four, a + i, 4);
        if (four == -1) {
            _mm_storeu_si128((__m128i *)(px + (size_t)i * 4u), _mm_or_si128(_mm_loadu_si128((const __m128i *)(px + (size_t)i * 4u)), opaque));
            continue;
        }
        if (four == 0) {
            _mm_storeu_si128((__m128i *)(px + (size_t)i * 4u), zero);
            continue;
        }
        __m128i m = _mm_cvtsi32_si128(four);
        m = _mm_unpacklo_epi8(m, m);
        m = _mm_unpacklo_epi16(m, m);
        const __m128i s = _mm_or_si128(_mm_loadu_si128((const __m128i *)(px + (size_t)i * 4u)), opaque);
        __m128i lo = _mm_add_epi16(_mm_mullo_epi16(_mm_unpacklo_epi8(s, zero), _mm_unpacklo_epi8(m, zero)), half);
        __m128i hi = _mm_add_epi16(_mm_mullo_epi16(_mm_unpackhi_epi8(s, zero), _mm_unpackhi_epi8(m, zero)), half);
        lo = _mm_srli_epi16(_mm_add_epi16(lo, _mm_srli_epi16(lo, 8)), 8);
        hi = _mm_srli_epi16(_mm_add_epi16(hi, _mm_srli_epi16(hi, 8)), 8);
        _mm_storeu_si128((__m128i *)(px + (size_t)i * 4u), _mm_packus_epi16(lo, hi));
    }
#endif
    for (; i < n; i++) {
        uint8_t *p = px + (size_t)i * 4u;
        for (int k = 0; k < 3; k++) {
            const uint32_t t = (uint32_t)p[k] * a[i] + 128u;
            p[k] = (uint8_t)((t + (t >> 8)) >> 8);
        }
        p[3] = a[i];
    }
}

/* The same for colours that were blended with a matte: m + (c - m) / a, times a, is c - m (1 - a), between 0 and a */
static inline void pixel_through_matte(uint8_t *px, const int32_t add[4], uint8_t a) {
#if PGB_ARM64
    const uint16x4_t p = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vld1_dup_u32((const uint32_t *)(const void *)px))));
    const int16x4_t v = vshrn_n_s32(vaddq_s32(vreinterpretq_s32_u32(vshll_n_u16(p, 16)), vld1q_s32(add)), 16);
    vst1_lane_u32((uint32_t *)(void *)px, vreinterpret_u32_u8(vmin_u8(vqmovun_s16(vcombine_s16(v, v)), vdup_n_u8(a))), 0);
#elif defined(__SSE2__)
    int32_t four;
    memcpy(&four, px, 4);
    const __m128i zero = _mm_setzero_si128();
    __m128i v = _mm_unpacklo_epi16(zero, _mm_unpacklo_epi8(_mm_cvtsi32_si128(four), zero));
    v = _mm_srai_epi32(_mm_add_epi32(v, _mm_loadu_si128((const __m128i *)add)), 16);
    v = _mm_packs_epi32(v, v);
    v = _mm_min_epu8(_mm_packus_epi16(v, v), _mm_set1_epi8((char)a));
    four = _mm_cvtsi128_si32(v);
    memcpy(px, &four, 4);
#else
    for (int k = 0; k < 4; k++) {
        const int32_t v = ((int32_t)px[k] * 65536 + add[k]) >> 16;
        px[k] = (uint8_t)(v < 0 ? 0 : v > a ? a : v);
    }
#endif
}

enum { IMAGE_ROWS = 16 };
static void image_finish_task(int band, int wid, void *v) {
    (void)wid;
    image_finish_ctx *c = (image_finish_ctx *)v;
    uint8_t *line = c->raw && c->from ? (uint8_t *)malloc((size_t)c->iw * 4u) : NULL;
    uint8_t *alpha = c->mask && !c->matted ? (uint8_t *)malloc((size_t)c->w) : NULL;
    if ((c->raw && c->from && !line) || (c->mask && !c->matted && !alpha)) {
        atomic_store(&c->failed, true);
        free(line);
        free(alpha);
        return;
    }
    int64_t line_y = -1;
    for (int64_t y = (int64_t)band * IMAGE_ROWS; y < c->h && y < ((int64_t)band + 1) * IMAGE_ROWS; y++) {
        const int64_t sy = c->h == c->ih ? y : y * c->ih / c->h;
        uint8_t *d = c->out + (size_t)y * (size_t)c->w * 4u;
        const uint8_t *s = c->rgba ? c->rgba + (size_t)sy * (size_t)c->iw * 4u : line;
        if (c->raw && !(c->from && sy == line_y)) {
            uint8_t *const to = c->from ? line : d;
            const size_t px = (size_t)c->ncomp, at = (size_t)sy * (size_t)c->iw * px, has = at < c->raw_len ? (c->raw_len - at) / px : 0;
            const int n = has < (size_t)c->iw ? (int)has : c->iw;
            gray_or_rgb_to_rgba(to, c->raw + at, c->ncomp, n);
            if (n < c->iw) memset(to + (size_t)n * 4u, 0, (size_t)(c->iw - n) * 4u);
            line_y = sy;
        }
        if (c->from) {
            for (int x = 0; x < c->w; x++) memcpy(d + (size_t)x * 4u, s + (size_t)c->from[x] * 4u, 4);
        } else if (c->rgba && s != d) {
            memcpy(d, s, (size_t)c->w * 4u);
        }
        if (!c->mask) continue;

        const size_t at = (size_t)(c->mh == c->h ? y : y * c->mh / c->h) * c->mask_row, left = at < c->mask_len ? c->mask_len - at : 0;
        const uint8_t *m = c->mask + (left ? at : 0);
        if (c->mbpc == 8 && c->mstep == 1 && !c->mask_from && !c->matted && left >= (size_t)c->w) {
            if (!c->plain_tone) {
                for (int x = 0; x < c->w; x++) alpha[x] = c->tone[m[x]];
                m = alpha;
            }
            row_through_mask(d, m, c->w);
            continue;
        }
        const uint32_t most = (1u << PGB_MIN(c->mbpc, 8)) - 1u;
        for (int x = 0; x < c->w; x++) {
            const size_t bit = (size_t)(c->mask_from ? c->mask_from[x] : x) * (size_t)c->mbpc * (size_t)c->mstep, bi = bit >> 3;
            if (c->matted && c->mbpc <= 8) {
                const uint32_t raw = bi >= left ? 0u : ((uint32_t)m[bi] >> (8 - c->mbpc - (int)(bit & 7u))) & most;
                uint8_t *px = d + (size_t)x * 4u;
                pixel_through_matte(px, c->unmatte[raw], c->tone[raw]);
            } else if (c->matted) {
                const uint32_t raw = bi >= left ? 0u : ((uint32_t)m[bi] << 8) | (bi + 1 < left ? m[bi + 1] : 0u);
                const double am = pgb_clampd(c->d0 + (double)raw / (double)((1u << c->mbpc) - 1u) * (c->d1 - c->d0), 0.0, 1.0);
                uint8_t *px = d + (size_t)x * 4u;
                if (am <= 1e-6) { memset(px, 0, 4); continue; }
                for (int k = 0; k < 3; k++) px[k] = pgb_f2u8(pgb_clampd(c->matte[k] + ((double)px[k] / 255.0 - c->matte[k]) / am, 0.0, 1.0) * am);
                px[3] = pgb_f2u8(am);
            } else {
                alpha[x] = c->tone[bi >= left ? 0u : c->mbpc >= 8 ? m[bi] : ((uint32_t)m[bi] >> (8 - c->mbpc - (int)(bit & 7u))) & most];
            }
        }
        if (!c->matted) row_through_mask(d, alpha, c->w);
    }
    free(line);
    free(alpha);
}

/* For each of n columns, the one of m that falls there */
static int32_t *columns_from(int64_t n, int64_t m) {
    int32_t *t = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    for (int64_t x = 0; t && x < n; x++) t[x] = (int32_t)(x * m / n);
    return t;
}

static inline bool ctm_is_upright(pgb_mat m) {
    return (fabs(m.b) < 1e-4 && fabs(m.c) < 1e-4) || (fabs(m.a) < 1e-4 && fabs(m.d) < 1e-4);
}

static size_t sample_gcd(size_t a, size_t b) {
    while (b) { size_t r = a % b; a = b; b = r; }
    return a;
}

/* A constant-cell image admits a coarser uniform lattice precisely when
 * every change of sample lies on it. Keep all rows for a wide image, or
 * all columns for a tall one. Caller already bounded the byte product. */
static bool quotient_samples(uint8_t *p, size_t nc, int64_t *iw, int64_t *ih, size_t *len) {
    size_t w = (size_t)*iw, h = (size_t)*ih, row = w * nc;
    if (!p || *len != row * h) return false;
    if (w > 100000) {
        size_t g = w;
        for (size_t y = 0; y < h; ++y) {
            const uint8_t *s = p + y * row;
            for (size_t x = 1; x < w; ++x)
                if (memcmp(s + x * nc, s + (x - 1) * nc, nc)) {
                    g = sample_gcd(g, x);
                    if (w / g > 100000) return false;
                }
        }
        for (size_t y = 0; y < h; ++y)
            for (size_t x = 0; x < w / g; ++x)
                memmove(p + (y * (w / g) + x) * nc, p + y * row + x * g * nc, nc);
        *iw = (int64_t)(w / g); *len /= g;
    } else {
        size_t g = h;
        for (size_t y = 1; y < h; ++y)
            if (memcmp(p + y * row, p + (y - 1) * row, row)) {
                g = sample_gcd(g, y);
                if (h / g > 100000) return false;
            }
        for (size_t y = 0; y < h / g; ++y)
            memmove(p + y * row, p + y * g * row, row);
        *ih = (int64_t)(h / g); *len /= g;
    }
    return true;
}

#include "pgb_binary.inc"
/* Which sides of an image that ends by area lie on one of another drawn before. Of two that meet, each takes a part of the pixels between them
 * and the page would be seen through: the second takes them whole */
static uint8_t image_joins(render_ctx *rc, pgb_mat ctm, bool by_area) {
    pgb_doc *const doc = rc->doc;
    if (!by_area && (fabs(ctm.b) + fabs(ctm.c) < 1e-6 * (fabs(ctm.a) + fabs(ctm.d)) || fabs(ctm.a) + fabs(ctm.d) < 1e-6 * (fabs(ctm.b) + fabs(ctm.c)))) return 0;
    const unsigned most = (unsigned)(sizeof(doc->slants) / sizeof(doc->slants[0]));
    double x[4], y[4];
    for (int i = 0; i < 4; i++) pgb_mat_apply(ctm, i == 1 || i == 2, i < 2, &x[i], &y[i]);
    uint8_t joins = 0;
    for (unsigned k = 0; k < PGB_MIN(doc->n_slants, most); k++) {
        if (doc->slants[k].on != rc->surf) continue;
        const double *const X = doc->slants[k].x, *const Y = doc->slants[k].y;
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) {
            const double dx = X[(j + 1) & 3] - X[j], dy = Y[(j + 1) & 3] - Y[j], len = hypot(dx, dy);
            if (!(len > 1e-6)) continue;
            const double ax = x[i] - X[j], ay = y[i] - Y[j], bx = x[(i + 1) & 3] - X[j], by = y[(i + 1) & 3] - Y[j];
            if (fabs(ax * dy - ay * dx) > 0.05 * len || fabs(bx * dy - by * dx) > 0.05 * len) continue;
            const double a = (ax * dx + ay * dy) / len, b = (bx * dx + by * dy) / len;
            if (fmax(a, b) > 0.5 && fmin(a, b) < len - 0.5) joins |= (uint8_t)(1u << i);
        }
    }
    const unsigned at = doc->n_slants++ % most;
    doc->slants[at].on = rc->surf;
    memcpy(doc->slants[at].x, x, sizeof(x));
    memcpy(doc->slants[at].y, y, sizeof(y));
    return joins;
}

/* ============================================================================
 * Images that come again. The first time one is seen it is drawn as it comes. The second time in a page it is left ready to be laid,
 * with more points than are needed for that, and from then on that is what is laid: nothing is decoded again. One that was in an
 * earlier page is kept just as it was drawn, for another where it is seen at the same size. So a page comes out the same whatever
 * was drawn before it
 * ============================================================================ */
enum { KEPT_IMAGE_MOST = 64 << 20, KEPT_IMAGES_ROOM = 160 << 20 };

typedef struct image_use {
    int num; /* 0: nothing of it is kept */
    uint32_t color;
    bool blocks, again, keeps;
    double seen_w, seen_h;
} image_use;

static bool sees_no_resources(const pgb_obj *cs) {
    static const char *const own[] = { "DeviceGray", "DeviceRGB", "DeviceCMYK" };
    if (!cs || cs->type != PGB_OBJ_NAME) return true;
    for (int i = 0; i < 3; i++) if (strcmp(cs->u.name, own[i]) == 0) return true;
    return false;
}

static image_use image_seen(render_ctx *rc, const pgb_obj *img, bool stencil, double seen_w, double seen_h) {
    pgb_doc *const doc = rc->doc;
    const int num = img->type == PGB_OBJ_STREAM ? img->u.stm.obj_num : 0;
    image_use u = { .seen_w = seen_w, .seen_h = seen_h };
    if (num <= 0 || pgb_in_parallel() || !(seen_w > 0.0 && seen_h > 0.0 && seen_w < 1e6 && seen_h < 1e6)) return u;
    if (!stencil) {
        pgb_cs *const *const def = def_spaces(rc);
        if (def[0] || def[1] || def[2] || !sees_no_resources(pgb_dict_val(doc, img, "ColorSpace"))) return u;
    }
    const unsigned slot = (unsigned)num % (sizeof(doc->image_uses) / sizeof(doc->image_uses[0]));
    if (doc->image_uses[slot].num != num) {
        memset(&doc->image_uses[slot], 0, sizeof(doc->image_uses[slot]));
        doc->image_uses[slot].num = num;
        doc->image_uses[slot].page_seq = doc->page_seq;
    } else if (doc->image_uses[slot].page_seq != doc->page_seq) {
        doc->image_uses[slot].page_seq = doc->page_seq;
        doc->image_uses[slot].here = 0;
        doc->image_uses[slot].before = true;
    }
    const gs_state *const g = &rc->stk[rc->sp];
    u.num = num;
    u.blocks = doc->placed_nesting > 0;
    u.color = stencil ? (uint32_t)pgb_f2u8(g->fr) << 16 | (uint32_t)pgb_f2u8(g->fg) << 8 | pgb_f2u8(g->fb) : 0u;
    u.again = ++doc->image_uses[slot].here > 1;
    u.keeps = u.again || doc->image_uses[slot].before;
    return u;
}

static pgb_kept_image *image_kept(pgb_doc *doc, const image_use *u) {
    for (int i = 0; u->num > 0 && u->keeps && i < PGB_KEPT_IMAGES; i++) {
        pgb_kept_image *const k = &doc->kept_images[i];
        if (k->num != u->num || k->color != u->color || k->blocks != u->blocks || k->again != u->again) continue;
        if (u->again ? k->page_seq != doc->page_seq : k->seen_w != u->seen_w || k->seen_h != u->seen_h) continue;
        if (u->again && !k->all && (u->seen_w > 2.0 * k->seen_w || u->seen_h > 2.0 * k->seen_h)) continue;
        k->last = ++doc->kept_images_now;
        return k;
    }
    return NULL;
}

static void kept_image_drop(pgb_doc *doc, pgb_kept_image *k) {
    free(k->rgba);
    doc->kept_images_bytes -= k->num ? (size_t)k->w * (size_t)k->h * 4u : 0u;
    memset(k, 0, sizeof(*k));
}

/* Takes the pixels of s, or false: it is still of the caller */
static bool image_keep(pgb_doc *doc, const image_use *u, pgb_surface *s, bool all) {
    const size_t bytes = (size_t)s->w * (size_t)s->h * 4u;
    if (bytes > KEPT_IMAGE_MOST) return false;
    pgb_kept_image *to = NULL;
    for (int i = 0; i < PGB_KEPT_IMAGES; i++) {
        pgb_kept_image *const k = &doc->kept_images[i];
        if (k->num == u->num && k->color == u->color && k->blocks == u->blocks && k->again == u->again) kept_image_drop(doc, k);
    }
    while (!to || doc->kept_images_bytes + bytes > KEPT_IMAGES_ROOM) {
        pgb_kept_image *oldest = NULL;
        to = NULL;
        for (int i = 0; i < PGB_KEPT_IMAGES; i++) {
            pgb_kept_image *const k = &doc->kept_images[i];
            if (!k->num) to = k;
            else if (!oldest || k->last < oldest->last) oldest = k;
        }
        if (to && doc->kept_images_bytes + bytes <= KEPT_IMAGES_ROOM) break;
        kept_image_drop(doc, oldest);
    }
    *to = (pgb_kept_image){ .num = u->num, .color = u->color, .page_seq = doc->page_seq, .blocks = u->blocks, .again = u->again, .all = all,
                            .w = s->w, .h = s->h, .seen_w = u->seen_w, .seen_h = u->seen_h, .rgba = s->rgba, .last = ++doc->kept_images_now };
    doc->kept_images_bytes += bytes;
    return true;
}

static int lay_image(render_ctx *rc, const pgb_obj *img_obj, pgb_surface src, bool owned, bool is_image_mask, const double seen_box[4]);

static int draw_image_xobject(render_ctx *rc, const pgb_obj *img_obj) {
    int64_t iw = 0, ih = 0, bpc = 8;
    pgb_obj_as_int(pgb_dict_val(rc->doc, img_obj, "Width"), &iw);
    pgb_obj_as_int(pgb_dict_val(rc->doc, img_obj, "Height"), &ih);
    pgb_obj_as_int(pgb_dict_val(rc->doc, img_obj, "BitsPerComponent"), &bpc);
    pgb_obj *im_mask = pgb_dict_val(rc->doc, img_obj, "ImageMask");
    bool is_image_mask = (im_mask && im_mask->type == PGB_OBJ_BOOL && im_mask->u.b);
    if (is_image_mask) bpc = 1;
    if (iw <= 0 || ih <= 0 ||
        (bpc != 1 && bpc != 2 && bpc != 4 && bpc != 8 && bpc != 16)) return -1;
    /* All images accepted by the general renderer retain that route.
     * Beyond its axis bound only a proven smaller sample lattice is safe. */
    const bool long_axis = iw > 1000000 || ih > 1000000;
    if (long_axis) {
        if (bpc != 8 || is_image_mask || iw > (1 << 24) / ih ||
            pgb_dict_get(img_obj, "Mask") || pgb_dict_get(img_obj, "SMask") ||
            pgb_dict_get(img_obj, "SMaskInData")) return -1;
        const pgb_obj *ip = pgb_dict_val(rc->doc, img_obj, "Interpolate");
        if (ip && (ip->type != PGB_OBJ_BOOL || ip->u.b)) return -1;
    }

    /* Skip images whose entire unit square lies strictly outside the surface or active rect clip */
    gs_state *g = &rc->stk[rc->sp];
    pgb_mat ctm = g->ctm;
    double cxs[4], cys[4];
    pgb_mat_apply(ctm, 0.0, 0.0, &cxs[0], &cys[0]);
    pgb_mat_apply(ctm, 1.0, 0.0, &cxs[1], &cys[1]);
    pgb_mat_apply(ctm, 0.0, 1.0, &cxs[2], &cys[2]);
    pgb_mat_apply(ctm, 1.0, 1.0, &cxs[3], &cys[3]);
    double bx0 = fmin(fmin(cxs[0], cxs[1]), fmin(cxs[2], cxs[3]));
    double bx1 = fmax(fmax(cxs[0], cxs[1]), fmax(cxs[2], cxs[3]));
    double by0 = fmin(fmin(cys[0], cys[1]), fmin(cys[2], cys[3]));
    double by1 = fmax(fmax(cys[0], cys[1]), fmax(cys[2], cys[3]));
    if (isfinite(bx0) && isfinite(bx1) && isfinite(by0) && isfinite(by1)) {
        double lim_x0 = 0.0, lim_y0 = 0.0, lim_x1 = (double)rc->surf->w, lim_y1 = (double)rc->surf->h;
        if (rc->surf->clip && g->clip_is_rect) {
            if (g->clip_x0 > lim_x0) lim_x0 = g->clip_x0;
            if (g->clip_y0 > lim_y0) lim_y0 = g->clip_y0;
            if (g->clip_x1 < lim_x1) lim_x1 = g->clip_x1;
            if (g->clip_y1 < lim_y1) lim_y1 = g->clip_y1;
        }
        if (bx1 <= lim_x0 - 1.0 || bx0 >= lim_x1 + 1.0 || by1 <= lim_y0 - 1.0 || by0 >= lim_y1 + 1.0) {
            return 0;
        }
    }

    double seen_w = hypot(ctm.a, ctm.b), seen_h = hypot(ctm.c, ctm.d);
    const double seen_box[4] = { bx0, by0, bx1, by1 };
    const image_use use = long_axis ? (image_use){ 0 } : image_seen(rc, img_obj, is_image_mask, seen_w, seen_h);
    const pgb_kept_image *const was = image_kept(rc->doc, &use);
    if (was) return lay_image(rc, img_obj, (pgb_surface){ .w = was->w, .h = was->h, .rgba = was->rgba }, false, is_image_mask, seen_box);
    /* All the samples it has, or those of its mask if they are more. It is left with enough of them for twice the size */
    int64_t all_w = iw, all_h = ih;
    static const char *const masks[] = { "SMask", "Mask" };
    for (int i = 0; i < 2 && use.keeps; i++) {
        const pgb_obj *const m = pgb_dict_val(rc->doc, img_obj, masks[i]);
        int64_t mw = 0, mh = 0;
        if (!m || m->type != PGB_OBJ_STREAM) continue;
        pgb_obj_as_int(pgb_dict_val(rc->doc, m, "Width"), &mw);
        pgb_obj_as_int(pgb_dict_val(rc->doc, m, "Height"), &mh);
        all_w = PGB_MAX(all_w, mw);
        all_h = PGB_MAX(all_h, mh);
    }
    const double enough = (double)samples_enough(all_w, 2.0 * seen_w) * (double)samples_enough(all_h, 2.0 * seen_h);
    const bool again = use.again && enough * 4.0 <= KEPT_IMAGE_MOST;
    if (again) { seen_w *= 2.0; seen_h *= 2.0; }

    /* JPEG and JPEG 2000 data carry their own geometry, which wins over the dictionary's */
    uint8_t *dec = NULL; size_t dlen = 0;
    pgb_image_info info = { 0 };
    int ncomp = 1;
    pgb_cs *cs = is_image_mask ? NULL : rc_load_cs(rc, pgb_dict_get(img_obj, "ColorSpace"));
    if (cs && pgb_cs_is_none(cs)) { pgb_cs_free(rc->doc, cs); return 0; }
    if (!is_image_mask) ncomp = cs ? pgb_cs_components(cs) : 3;
    if (long_axis) {
        const uint64_t bytes = (uint64_t)(iw * ih) * (unsigned)ncomp;
        if (!cs || !((ncomp == 1 && pgb_cs_get_kind(cs) == PGB_CS_GRAY) ||
                     (ncomp == 3 && pgb_cs_get_kind(cs) == PGB_CS_RGB)) ||
            bytes > (1u << 24) || rc->doc->lattice_work + bytes > PGB_FILTER_MAX_OUT) {
            pgb_cs_free(rc->doc, cs);
            return -1;
        }
        rc->doc->lattice_work += bytes;
        info.sample_limit = (size_t)bytes * 2u + 1024u;
        if (pgb_decode_image(rc->doc, img_obj, rc->nthreads, &info, &dec, &dlen) ||
            !quotient_samples(dec, (size_t)ncomp, &iw, &ih, &dlen)) {
            free(dec); pgb_cs_free(rc->doc, cs);
            return -1;
        }
    } else if (!is_image_mask && pgb_image_self_described(rc->doc, img_obj)) {
        info.raw_index = cs && pgb_cs_get_kind(cs) == PGB_CS_INDEXED;
        pgb_obj *pre_mask = pgb_dict_val(rc->doc, img_obj, "Mask");
        pgb_obj *pre_smask = pgb_dict_val(rc->doc, img_obj, "SMask");
        bool has_ck = (pre_mask && pre_mask->type == PGB_OBJ_ARRAY);
        bool has_mt = (pre_smask && pre_smask->type == PGB_OBJ_STREAM && pgb_dict_get(pre_smask, "Matte") != NULL);
        if (!info.raw_index && !has_ck && !has_mt && seen_w >= 1.0 && seen_h >= 1.0 && seen_w < 1e6 && seen_h < 1e6) {
            info.whole_blocks = rc->doc->placed_nesting > 0;
            info.want_w = (int)ceil(seen_w);
            info.want_h = (int)ceil(seen_h);
        }
        const pgb_cs_kind kind = cs ? pgb_cs_get_kind(cs) : PGB_CS_RGB;
        info.want_rgba = (kind == PGB_CS_GRAY || kind == PGB_CS_RGB) && !(cs && pgb_cs_profile(cs)) && !has_ck &&
                         !pgb_dict_get(img_obj, "Decode") && ctm_is_upright(ctm);
        if (pgb_decode_image(rc->doc, img_obj, rc->nthreads, &info, &dec, &dlen) != 0 || info.w <= 0) {
            pgb_cs_free(rc->doc, cs);
            return -1;
        }
        iw = info.w;
        ih = info.h;
        bpc = 8;
        if (cs && ncomp > info.ncomp && pgb_cs_get_kind(cs) == PGB_CS_TINT) {
            /* Colorants without a channel are taken as zero */
            size_t px = (size_t)iw * (size_t)ih;
            uint8_t *full = (uint8_t *)calloc(px, (size_t)ncomp);
            for (size_t i = 0; full && i < px; i++) memcpy(full + i * (size_t)ncomp, dec + i * (size_t)info.ncomp, (size_t)info.ncomp);
            if (full) {
                free(dec);
                dec = full;
                dlen = px * (size_t)ncomp;
                info.ncomp = ncomp;
            }
        }
        int64_t in_data = 0;
        pgb_obj_as_int(pgb_dict_val(rc->doc, img_obj, "SMaskInData"), &in_data);
        if (in_data > 0 && !info.alpha && ((cs && info.ncomp == ncomp + 1) || (!cs && info.ncomp == 2))) {
            /* No box says which channel is the opacity: it is the one the colour space leaves over */
            size_t px = (size_t)iw * (size_t)ih;
            info.alpha = (uint8_t *)malloc(px);
            for (size_t i = 0; info.alpha && i < px; i++) info.alpha[i] = dec[(i + 1) * (size_t)info.ncomp - 1u];
        }
        if (!cs || ncomp != info.ncomp) {
            pgb_cs *dev = pgb_cs_device(info.ncomp == 2 ? 1 : info.ncomp > 4 ? 3 : info.ncomp);
            pgb_cs_free(rc->doc, cs);
            cs = dev;
            ncomp = cs ? pgb_cs_components(cs) : 0;
            if (ncomp > 0 && ncomp < info.ncomp) {
                /* Extra channels have no meaning here */
                size_t px = (size_t)iw * (size_t)ih;
                for (size_t i = 0; i < px; i++) memmove(dec + i * (size_t)ncomp, dec + i * (size_t)info.ncomp, (size_t)ncomp);
            }
        }
    }
    if (ncomp < 1) { free(dec); free(info.alpha); pgb_cs_free(rc->doc, cs); return -1; }
    pgb_cs_kind cs_kind = cs ? pgb_cs_get_kind(cs) : PGB_CS_RGB;
    bool cs_simple = !is_image_mask && (cs_kind == PGB_CS_GRAY || cs_kind == PGB_CS_RGB || cs_kind == PGB_CS_CMYK);

    /* Certify identity /Decode array and read decode bounds */
    double dec_bounds[2 * PGB_FN_MAX_OUT] = {0}, dec_default[2 * PGB_FN_MAX_OUT];
    for (int i = 0; i < ncomp; i++) {
        dec_default[i * 2] = 0.0;
        dec_default[i * 2 + 1] = 1.0;
        if (cs) pgb_cs_default_decode(cs, (int)bpc, i, &dec_default[i * 2], &dec_default[i * 2 + 1]);
    }
    memcpy(dec_bounds, dec_default, sizeof(double) * 2u * (size_t)ncomp);
    bool dec_owned = false;
    pgb_obj *dec_arr = pgb_resolve(rc->doc, pgb_dict_get(img_obj, "Decode"), &dec_owned);
    if (dec_arr && dec_arr->type == PGB_OBJ_ARRAY && dec_arr->u.arr.len >= (size_t)(2 * ncomp)) {
        for (int i = 0; i < 2 * ncomp; i++) pgb_obj_as_num(pgb_val(rc->doc, dec_arr->u.arr.items[i]), &dec_bounds[i]);
    }
    if (dec_owned) pgb_obj_free(dec_arr);
    bool decode_identity = true;
    for (int i = 0; i < 2 * ncomp; i++) {
        if (fabs(dec_bounds[i] - dec_default[i]) > 1e-6) decode_identity = false;
    }

    bool has_img_mask = is_image_mask ||
                        pgb_dict_get(img_obj, "Mask") != NULL ||
                        pgb_dict_get(img_obj, "SMask") != NULL;

    /* General axis-aligned streaming giant image path: supports ALL 8 dihedral orientations
     * (0/90/180/270 + flip), arbitrary margins/positions, linear /Decode, and viewport/clip row skip! */
    double x0, y0, x1, y1;
    int64_t few_w = samples_enough(iw, seen_w), few_h = samples_enough(ih, seen_h);
    const pgb_mat to = again ? (pgb_mat){ (double)few_w, 0.0, 0.0, -(double)few_h, 0.0, (double)few_h } : ctm; /* one to be kept, onto pixels of its own */
    pgb_mat_apply(to, 0.0, 0.0, &x0, &y0);
    pgb_mat_apply(to, 1.0, 1.0, &x1, &y1);
    bool aa_norm = (fabs(to.b) < 1e-4 && fabs(to.c) < 1e-4);
    bool aa_swap = (!aa_norm && fabs(to.a) < 1e-4 && fabs(to.d) < 1e-4);
    const bool axis_aligned = ctm_is_upright(ctm);
    uint64_t total_px = (uint64_t)iw * (uint64_t)ih;
    double rx0 = fmin(x0, x1), rx1 = fmax(x0, x1);
    double ry0 = fmin(y0, y1), ry1 = fmax(y0, y1);
    int ox0 = pgb_ifloor(rx0 + 1e-6), ox1 = pgb_iceil(rx1 - 1e-6);
    int oy0 = pgb_ifloor(ry0 + 1e-6), oy1 = pgb_iceil(ry1 - 1e-6);
    int dw = ox1 - ox0, dh = oy1 - oy0;

    if ((again || (!rc->grp && axis_aligned)) && bpc == 8 && cs_simple && !has_img_mask && total_px >= 4000000ULL &&
        dw >= 1 && dh >= 1 && dw <= 16384 && dh <= 16384) {
        pgb_surface own = again ? pgb_surface_create((int)few_w, (int)few_h, 0) : (pgb_surface){ 0 };
        pgb_surface *const onto = again ? &own : rc->surf;
        if (!onto->rgba && !onto->rgba16) { free(dec); free(info.alpha); pgb_cs_free(rc->doc, cs); return -1; }
        const pgb_icc *icc = cs ? pgb_cs_profile(cs) : NULL; /* it outlives the space */
        pgb_cs_free(rc->doc, cs);
        free(info.alpha);
        if (ox1 <= 0 || ox0 >= onto->w || oy1 <= 0 || oy0 >= onto->h) { free(dec); return 0; }
        giant_img_ctx gi;
        memset(&gi, 0, sizeof(gi));
        gi.src_w = (int)iw;
        gi.src_h = (int)ih;
        gi.dst_x0 = ox0;
        gi.dst_y0 = oy0;
        gi.dst_w = dw;
        gi.dst_h = dh;
        gi.swap_xy = aa_swap;
        gi.bin_x_cnt = aa_swap ? dh : dw;
        gi.bin_y_cnt = aa_swap ? dw : dh;
        gi.ncomp = ncomp;
        gi.icc = icc;
        gi.src_row_bytes = (size_t)iw * (size_t)ncomp;
        if (!aa_swap) {
            gi.flip_x = (to.a < 0.0);
            gi.flip_y = (to.d > 0.0);
        } else {
            gi.flip_x = (to.b < 0.0);
            gi.flip_y = (to.c > 0.0);
        }
        gi.has_decode = !decode_identity;
        for (int i = 0; i < 8; i++) gi.dec[i] = dec_bounds[i];
        gi.dst = onto;
        gi.alpha = again ? 1.0 : g->ca;
        gi.bm = again ? PGB_BM_NORMAL : g->bm;
        gi.smask = again ? NULL : g->smask;

        /* Compute visible dy range [vis_dy0, vis_dy1) against viewport & optional rect clip */
        int v_lo = 0, v_hi = gi.bin_y_cnt;
        int clip_lo_px = 0, clip_hi_px = aa_swap ? onto->w : onto->h;
        if (onto->clip && g->clip_is_rect) {
            int clo = pgb_ifloorf(aa_swap ? g->clip_x0 : g->clip_y0);
            int chi = pgb_iceilf(aa_swap ? g->clip_x1 : g->clip_y1);
            if (clo > clip_lo_px) clip_lo_px = clo;
            if (chi < clip_hi_px) clip_hi_px = chi;
        }
        int base_px = aa_swap ? ox0 : oy0;
        if (!gi.flip_y) {
            int a = clip_lo_px - base_px;
            int b = clip_hi_px - base_px;
            if (a > v_lo) v_lo = a;
            if (b < v_hi) v_hi = b;
        } else {
            int a = base_px + gi.bin_y_cnt - clip_hi_px;
            int b = base_px + gi.bin_y_cnt - clip_lo_px;
            if (a > v_lo) v_lo = a;
            if (b < v_hi) v_hi = b;
        }
        if (v_lo >= v_hi) { free(dec); return 0; }
        gi.vis_dy0 = v_lo;
        gi.vis_dy1 = v_hi;

        for (int i = 0; i < PGB_GIANT_MAX_WORKERS; i++) gi.workers[i].cur_dy = -1;
        pthread_mutex_init(&gi.mu, NULL);

        const double lead_x = (aa_swap ? gi.flip_y : gi.flip_x) ? (double)ox1 - rx1 : rx0 - (double)ox0;
        const double lead_y = (aa_swap ? gi.flip_x : gi.flip_y) ? (double)oy1 - ry1 : ry0 - (double)oy0;
        if (!giant_axis(gi.bin_x_cnt, gi.src_w, aa_swap ? lead_y : lead_x, aa_swap ? ry1 - ry0 : rx1 - rx0,
                        &gi.edge_x, &gi.cov_x) ||
            !giant_axis(gi.bin_y_cnt, gi.src_h, aa_swap ? lead_x : lead_y, aa_swap ? rx1 - rx0 : ry1 - ry0,
                        &gi.edge_y, &gi.cov_y)) {
            free(gi.edge_x); free(gi.edge_y); free(gi.cov_x); free(gi.cov_y);
            pthread_mutex_destroy(&gi.mu);
            free(dec);
            pgb_surface_free(&own);
            return -1;
        }

        pgb_surface_begin_u8_write(onto);
        pgb_surface_mark_dirty_full(gi.dst);
        pgb_flate_src f = { .fd = -1 };
        const bool flate = !dec && pgb_flate_open(rc->doc, img_obj, rc->nthreads, &f);
        if (flate && (f.pred == 2 || f.pred >= 10) && f.colors == ncomp && f.bpc == 8 && f.cols == iw && total_px >= GIANT_PRED_PX) {
            giant_pred_run(&gi, rc, &f, f.pred >= 10);
        } else if (flate && f.pred <= 1) {
            if (f.fd >= 0) pgb_inflate_zlib_parallel_stream_fd_par(f.fd, f.off, f.len, rc->nthreads, giant_img_par_cb, &gi);
            else pgb_inflate_zlib_parallel_stream_par(f.data, f.len, rc->nthreads, giant_img_par_cb, &gi);
        } else {
            if (dec || pgb_decode_stream(rc->doc, img_obj, rc->nthreads, &dec, &dlen) == 0) {
                if (dlen < (size_t)gi.src_h * gi.src_row_bytes || !giant_mem_render(&gi, dec, rc->nthreads)) {
                    giant_img_par_cb(dec, dlen, 0, 0, &gi);
                }
                free(dec);
            }
        }
        pgb_flate_close(&f);

        for (int wi = 0; wi < PGB_GIANT_MAX_WORKERS; wi++) {
            giant_flush_worker_to_slot(&gi, &gi.workers[wi]);
            free(gi.workers[wi].a.r);
        }
        for (int si = 0; si < gi.slots_cap; si++) {
            if (gi.slots[si].dy >= 0) giant_write_dst_row(&gi, gi.slots[si].dy, &gi.slots[si].a);
            free(gi.slots[si].a.r);
        }
        free(gi.slots);
        pthread_mutex_destroy(&gi.mu);
        free(gi.edge_x); free(gi.edge_y);
        free(gi.cov_x); free(gi.cov_y);
        if (!again) return 0;
        const bool stays = image_keep(rc->doc, &use, &own, few_w == all_w && few_h == all_h);
        return lay_image(rc, img_obj, own, !stays, is_image_mask, seen_box);
    }

    /* General small image, ImageMask, Color-Key Mask, & Image /SMask path */
    const size_t packed_row = ((size_t)iw * (size_t)ncomp * (size_t)bpc + 7u) / 8u;
    pgb_obj *own_mask = pgb_dict_val(rc->doc, img_obj, "Mask"), *own_smask = pgb_dict_val(rc->doc, img_obj, "SMask");
    const bool shrinks = (total_px >= 4000000ULL || !axis_aligned) && (uint64_t)few_w * (uint64_t)few_h * 4u <= total_px && !info.alpha &&
                         (is_image_mask || ((!own_mask || own_mask->type != PGB_OBJ_STREAM || own_smask) &&
                                            (!own_smask || own_smask->type != PGB_OBJ_STREAM || !pgb_dict_get(own_smask, "Matte"))));
    if (shrinks ? (uint64_t)packed_row * (uint64_t)ih > 1200000000ULL : total_px > 100000000ULL) { free(dec); free(info.alpha); pgb_cs_free(rc->doc, cs); return -1; }
    if (!dec && pgb_decode_stream(rc->doc, img_obj, rc->nthreads, &dec, &dlen) != 0) {
        pgb_cs_free(rc->doc, cs);
        return -1;
    }
    /* Reuse the already decoded bytes below the general axis limit.
     * A failed proof leaves bytes, geometry and length untouched. Keep
     * giant inputs on their streaming path and honor Interpolate. */
    if (!long_axis && !shrinks && !has_img_mask && !info.alpha && !info.rgba && bpc == 8 &&
        (iw > 100000 || ih > 100000) && cs &&
        ((cs_kind == PGB_CS_GRAY && ncomp == 1) || (cs_kind == PGB_CS_RGB && ncomp == 3)) &&
        !pgb_dict_get(img_obj, "SMaskInData") && !pgb_image_self_described(rc->doc, img_obj) &&
        dlen <= (1u << 24) && rc->doc->lattice_work + dlen <= PGB_FILTER_MAX_OUT) {
        const pgb_obj *ip = pgb_dict_val(rc->doc, img_obj, "Interpolate");
        if (!ip || (ip->type == PGB_OBJ_BOOL && !ip->u.b)) {
            rc->doc->lattice_work += dlen;
            if (quotient_samples(dec, (size_t)ncomp, &iw, &ih, &dlen))
                total_px = (uint64_t)iw * (uint64_t)ih;
        }
    }
    if (!shrinks && !has_img_mask && !info.alpha && !info.rgba && bpc==1 && ncomp==1 &&
        cs && cs_kind==PGB_CS_GRAY && !pgb_cs_profile(cs) && total_px>=4096 &&
        !pgb_dict_get(img_obj,"Interpolate") &&
        ((dec_bounds[0]==0 && dec_bounds[1]==1) || (dec_bounds[0]==1 && dec_bounds[1]==0)) &&
        binary_paint(rc,ctm,(int)iw,(int)ih,dec,dlen,dec_bounds[0]==1)) {
        free(dec);
        pgb_cs_free(rc->doc,cs);
        return 0;
    }

    /* Resolve /SMask (ISO §11.6.5.1 overrides /Mask) and /Mask (ISO §8.9.6.3-4) */
    bool sm_owned = false;
    pgb_obj *img_sm = (!is_image_mask) ? pgb_resolve(rc->doc, pgb_dict_get(img_obj, "SMask"), &sm_owned) : NULL;
    bool has_img_smask = (img_sm && img_sm->type == PGB_OBJ_STREAM);

    bool mk_owned = false;
    pgb_obj *img_mk = (!is_image_mask && !has_img_smask)
                          ? pgb_resolve(rc->doc, pgb_dict_get(img_obj, "Mask"), &mk_owned) : NULL;
    bool has_ck_mask = false;
    int64_t ck_min[PGB_FN_MAX_OUT] = {0}, ck_max[PGB_FN_MAX_OUT] = {0};
    if (img_mk && img_mk->type == PGB_OBJ_ARRAY && img_mk->u.arr.len >= (size_t)(2 * ncomp)) {
        has_ck_mask = true;
        for (int c = 0; c < ncomp; c++) {
            if (!pgb_obj_as_int(pgb_val(rc->doc, img_mk->u.arr.items[c * 2]), &ck_min[c]) ||
                !pgb_obj_as_int(pgb_val(rc->doc, img_mk->u.arr.items[c * 2 + 1]), &ck_max[c])) {
                has_ck_mask = false;
                break;
            }
        }
    }

    image_finish_ctx fin = { .ncomp = ncomp };
    pgb_surface src = { 0 };
    if (info.rgba) {
        src.w = (int)iw;
        src.h = (int)ih;
        src.rgba = dec;
        dec = NULL;
    } else if (!shrinks && !is_image_mask && bpc == 8 && cs_simple && decode_identity && !has_ck_mask && !info.alpha &&
        (ncomp == 1 || ncomp == 3) && !(cs && pgb_cs_profile(cs))) {
        fin.raw = dec;
        fin.raw_len = dlen;
    } else {
        src = shrinks ? pgb_surface_create((int)few_w, (int)few_h, 0) : pgb_surface_create((int)iw, (int)ih, 0);
        if (!src.rgba) {
            free(dec);
            free(info.alpha);
            if (sm_owned) pgb_obj_free(img_sm);
            if (mk_owned) pgb_obj_free(img_mk);
            pgb_cs_free(rc->doc, cs);
            return -1;
        }
    }

    if (fin.raw || info.rgba) {
        /* All of it in the last step */
    } else if (shrinks) {
        image_shrink_ctx c = { cs, dec, dlen, packed_row, iw, ih, few_w, few_h, ncomp, (int)bpc, dec_bounds,
                               has_ck_mask ? ck_min : NULL, ck_max, is_image_mask || ncomp * bpc == 1, {{0}}, src.rgba, false };
        if (is_image_mask) {
            for (int k = 0; k < 2; k++) {
                if (!(dec_bounds[0] + k * (dec_bounds[1] - dec_bounds[0]) < 0.5)) continue;
                c.tone[k][0] = pgb_f2u8(g->fr);
                c.tone[k][1] = pgb_f2u8(g->fg);
                c.tone[k][2] = pgb_f2u8(g->fb);
                c.tone[k][3] = 255;
            }
        } else if (c.two) {
            static const uint8_t both = 0x40;
            image_samples_to_rgba(cs, &both, 1, 2, 1, 1, 1, dec_bounds, c.ck_min, ck_max, c.tone[0]);
        }
        pgb_parallel_for((int)few_h, rc->nthreads, image_shrink_task, &c);
        iw = few_w;
        ih = few_h;
    } else if (is_image_mask) {
        size_t row_bytes = ((size_t)iw + 7u) / 8u;
        uint8_t fr = pgb_f2u8(g->fr), fg = pgb_f2u8(g->fg), fb = pgb_f2u8(g->fb);
        double d0 = dec_bounds[0], d1 = dec_bounds[1];
        for (int64_t y = 0; y < ih; y++) {
            size_t roff = (size_t)y * row_bytes;
            if (roff >= dlen) break;
            for (int64_t x = 0; x < iw; x++) {
                size_t bi = roff + (size_t)(x >> 3);
                if (bi >= dlen) break;
                int bit = (dec[bi] >> (7 - (x & 7))) & 1;
                double val = d0 + (double)bit * (d1 - d0);
                size_t pi = ((size_t)y * (size_t)iw + (size_t)x) * 4u;
                if (val < 0.5) {
                    src.rgba[pi + 0] = fr;
                    src.rgba[pi + 1] = fg;
                    src.rgba[pi + 2] = fb;
                    src.rgba[pi + 3] = 255;
                }
            }
        }
    } else {
        image_samples_to_rgba_mt(cs, dec, dlen, (int)iw, (int)ih, ncomp, (int)bpc, dec_bounds,
                                 has_ck_mask ? ck_min : NULL, ck_max, src.rgba, rc->nthreads);
    }
    if (!fin.raw) {
        free(dec);
        dec = NULL;
    }

    if (info.alpha) {
        int64_t in_data = 0;
        pgb_obj_as_int(pgb_dict_val(rc->doc, img_obj, "SMaskInData"), &in_data);
        float matte[3];
        const bool undo = in_data == 2 && image_matte(rc->doc, img_obj, cs, ncomp, matte);
        for (size_t i = 0; in_data > 0 && i < (size_t)total_px; i++) {
            uint32_t a = info.alpha[i];
            uint8_t *px = src.rgba + i * 4u;
            for (int c = 0; undo && a > 0 && c < 3; c++) {
                px[c] = pgb_f2u8(matte[c] + ((float)px[c] / 255.0f - matte[c]) * 255.0f / (float)a);
            }
            for (int c = 0; c < 4; c++) px[c] = (uint8_t)((px[c] * a + 127u) / 255u);
        }
        free(info.alpha);
    }

    /* A mask finer than its image keeps its own resolution: repeat image pixels to match it */
    int64_t to_w = iw, to_h = ih;
    pgb_obj *fine = has_img_smask ? img_sm : ((img_mk && img_mk->type == PGB_OBJ_STREAM) ? img_mk : NULL);
    if (fine) {
        int64_t fw = 0, fh = 0;
        pgb_obj_as_int(pgb_dict_val(rc->doc, fine, "Width"), &fw);
        pgb_obj_as_int(pgb_dict_val(rc->doc, fine, "Height"), &fh);
        mask_size_for(&fw, &fh, seen_w, seen_h, fine == img_sm && pgb_dict_get(img_sm, "Matte") != NULL);
        if (fw < iw) fw = iw;
        if (fh < ih) fh = ih;
        if ((fw > iw || fh > ih) && fw <= 100000 && fh <= 100000 && fw * fh <= 16777216) {
            to_w = fw;
            to_h = fh;
        }
    }

    uint8_t *mask_data = NULL;
    /* Apply Image /SMask stream (ISO 32000-1 §11.6.5.1-3: 1/2/4/8 bpc + /Decode + /Matte) */
    if (has_img_smask) {
        int64_t smw = 0, smh = 0, smbpc = 8;
        pgb_obj_as_int(pgb_dict_val(rc->doc, img_sm, "Width"), &smw);
        pgb_obj_as_int(pgb_dict_val(rc->doc, img_sm, "Height"), &smh);
        pgb_obj_as_int(pgb_dict_val(rc->doc, img_sm, "BitsPerComponent"), &smbpc);
        if (smw > 0 && smh > 0 && smw <= 1000000 && smh <= 1000000 &&
            (smbpc == 1 || smbpc == 2 || smbpc == 4 || smbpc == 8 || smbpc == 16)) {
            double sm_d0 = 0.0, sm_d1 = 1.0;
            bool smdo = false;
            pgb_obj *sdec = pgb_resolve(rc->doc, pgb_dict_get(img_sm, "Decode"), &smdo);
            if (sdec && sdec->type == PGB_OBJ_ARRAY && sdec->u.arr.len >= 2) {
                pgb_obj_as_num(pgb_val(rc->doc, sdec->u.arr.items[0]), &sm_d0);
                pgb_obj_as_num(pgb_val(rc->doc, sdec->u.arr.items[1]), &sm_d1);
            }
            if (smdo) pgb_obj_free(sdec);

            float matte[3] = { 0.0f, 0.0f, 0.0f };
            const bool has_matte = image_matte(rc->doc, img_sm, cs, ncomp, matte);

            uint8_t *sdata = NULL; size_t slen = 0;
            pgb_image_info si = { 0 };
            if (!has_matte && seen_w >= 1.0 && seen_h >= 1.0 && seen_w < 1e6 && seen_h < 1e6) {
                si.whole_blocks = rc->doc->placed_nesting > 0;
                si.want_w = (int)ceil(seen_w);
                si.want_h = (int)ceil(seen_h);
            }
            const pgb_obj *sm_ref = pgb_dict_get(img_obj, "SMask");
            const int sm_num = sm_ref && sm_ref->type == PGB_OBJ_REF ? sm_ref->u.ref.num : 0;
            int64_t less_w = smw, less_h = smh;
            mask_size_for(&less_w, &less_h, seen_w, seen_h, has_matte);
            const bool less = less_w != smw || less_h != smh;
            bool kept = false;
            if (less && sm_num > 0) {
                /* The same one is often drawn again, and at the same size */
                pthread_mutex_lock(&rc->doc->cache_mu);
                for (int i = 0; i < rc->doc->small_masks_len && !kept; i++) {
                    if (rc->doc->small_masks[i].num != sm_num || rc->doc->small_masks[i].w != less_w || rc->doc->small_masks[i].h != less_h) continue;
                    slen = (size_t)(less_w * less_h);
                    sdata = (uint8_t *)malloc(slen);
                    if (sdata) memcpy(sdata, rc->doc->small_masks[i].data, slen);
                    kept = sdata != NULL;
                }
                pthread_mutex_unlock(&rc->doc->cache_mu);
                if (kept) { smw = less_w; smh = less_h; smbpc = 8; }
            }
            if (kept || pgb_decode_image(rc->doc, img_sm, rc->nthreads, &si, &sdata, &slen) == 0) {
                free(si.alpha);
                size_t sstep = 1;
                if (si.w > 0) { smw = si.w; smh = si.h; smbpc = 8; sstep = (size_t)si.ncomp; }
                size_t srb = ((size_t)smw * (size_t)smbpc * sstep + 7u) / 8u;
                if (!kept) {
                    int64_t sw = smw, sh = smh; /* what is in the data may not be what the dictionary says */
                    mask_size_for(&sw, &sh, seen_w, seen_h, has_matte);
                    if ((sw != smw || sh != smh) && mask_shrink(&sdata, &slen, srb, smw, smh, (int)smbpc, sstep, sw, sh, rc->nthreads)) {
                        smw = sw;
                        smh = sh;
                        smbpc = 8;
                        sstep = 1;
                        if (sm_num > 0 && sw == less_w && sh == less_h && slen <= 4194304u) {
                            uint8_t *copy = (uint8_t *)malloc(slen);
                            if (copy) memcpy(copy, sdata, slen);
                            pthread_mutex_lock(&rc->doc->cache_mu);
                            const int most = (int)(sizeof(rc->doc->small_masks) / sizeof(rc->doc->small_masks[0]));
                            const int at = copy && rc->doc->small_masks_len < most ? rc->doc->small_masks_len++ : -1;
                            if (at >= 0) {
                                rc->doc->small_masks[at].num = sm_num;
                                rc->doc->small_masks[at].w = (int)sw;
                                rc->doc->small_masks[at].h = (int)sh;
                                rc->doc->small_masks[at].data = copy;
                            } else free(copy);
                            pthread_mutex_unlock(&rc->doc->cache_mu);
                        }
                    }
                }
                srb = ((size_t)smw * (size_t)smbpc * sstep + 7u) / 8u;
                for (uint32_t k = 0, most = (1u << PGB_MIN(smbpc, 8)) - 1u; k <= most; k++) {
                    const double am = pgb_clampd(sm_d0 + (double)k / most * (sm_d1 - sm_d0), 0.0, 1.0);
                    fin.tone[k] = pgb_f2u8(am);
                    for (int i = 0; i < 3; i++) fin.unmatte[k][i] = (int32_t)lrint((0.5 - 255.0 * pgb_clampd(matte[i], 0.0, 1.0) * (1.0 - am)) * 65536.0);
                    fin.unmatte[k][3] = 255 * 65536; /* past any opacity: that of the mask is left */
                }
                fin.plain_tone = smbpc == 8 && sm_d0 == 0.0 && sm_d1 == 1.0;
                fin.matted = has_matte;
                fin.d0 = sm_d0;
                fin.d1 = sm_d1;
                memcpy(fin.matte, matte, sizeof(matte));
                fin.mask = mask_data = sdata;
                fin.mask_len = slen;
                fin.mask_row = srb;
                fin.mw = (int)smw;
                fin.mh = (int)smh;
                fin.mbpc = (int)smbpc;
                fin.mstep = (int)sstep;
            }
        }
    } else if (img_mk && img_mk->type == PGB_OBJ_STREAM && stream_is_mask(rc->doc, img_mk)) {
        /* Explicit stencil ImageMask stream (ISO 32000-1 §8.9.6.3) */
        int64_t mw = 0, mh = 0;
        pgb_obj_as_int(pgb_dict_val(rc->doc, img_mk, "Width"), &mw);
        pgb_obj_as_int(pgb_dict_val(rc->doc, img_mk, "Height"), &mh);
        if (mw > 0 && mh > 0 && mw <= 1000000 && mh <= 1000000) {
            double md0 = 0.0, md1 = 1.0;
            bool mdo = false;
            pgb_obj *mdec = pgb_resolve(rc->doc, pgb_dict_get(img_mk, "Decode"), &mdo);
            if (mdec && mdec->type == PGB_OBJ_ARRAY && mdec->u.arr.len >= 2) {
                pgb_obj_as_num(pgb_val(rc->doc, mdec->u.arr.items[0]), &md0);
                pgb_obj_as_num(pgb_val(rc->doc, mdec->u.arr.items[1]), &md1);
            }
            if (mdo) pgb_obj_free(mdec);
            uint8_t *mdata = NULL; size_t mlen = 0;
            if (pgb_decode_stream(rc->doc, img_mk, 1, &mdata, &mlen) == 0) {
                for (int k = 0; k < 2; k++) fin.tone[k] = md0 + (double)k * (md1 - md0) >= 0.5 ? 0 : 255;
                const size_t need = (((size_t)mw + 7u) / 8u) * (size_t)mh;
                if (mlen < need) { /* what is missing reads as ones */
                    uint8_t *all = (uint8_t *)realloc(mdata, need);
                    if (all) {
                        memset(all + mlen, 255, need - mlen);
                        mdata = all;
                        mlen = need;
                    }
                }
                fin.mbpc = fin.mstep = 1;
                fin.mask_row = ((size_t)mw + 7u) / 8u;
                int64_t less_w = mw, less_h = mh;
                mask_size_for(&less_w, &less_h, seen_w, seen_h, false);
                if ((less_w != mw || less_h != mh) &&
                    mask_shrink(&mdata, &mlen, fin.mask_row, mw, mh, 1, 1, less_w, less_h, rc->nthreads)) {
                    /* How much of it is ones */
                    const double d0 = pgb_clampd(md0, 0.0, 1.0), d1 = pgb_clampd(md1, 0.0, 1.0);
                    for (int k = 0; k < 256; k++) fin.tone[k] = pgb_f2u8(1.0 - (d0 + k / 255.0 * (d1 - d0)));
                    mw = less_w;
                    mh = less_h;
                    fin.mask_row = (size_t)mw;
                    fin.mbpc = 8;
                }
                fin.mask = mask_data = mdata;
                fin.mask_len = mlen;
                fin.mw = (int)mw;
                fin.mh = (int)mh;
            }
        }
    }

    if (fin.raw || fin.mask || to_w != iw || to_h != ih) {
        fin.iw = (int)iw;
        fin.ih = (int)ih;
        fin.w = (int)to_w;
        fin.h = (int)to_h;
        fin.rgba = src.rgba;
        int32_t *const from = to_w != iw ? columns_from(to_w, iw) : NULL;
        int32_t *const mask_from = fin.mask && fin.mw != to_w ? columns_from(to_w, fin.mw) : NULL;
        const bool in_place = src.rgba && to_w == iw && to_h == ih;
        pgb_surface done = in_place ? src : pgb_surface_create((int)to_w, (int)to_h, 0);
        fin.out = done.rgba;
        fin.from = from;
        fin.mask_from = mask_from;
        bool ok = done.rgba && (from || to_w == iw) && (mask_from || !fin.mask || fin.mw == to_w);
        if (ok) {
            pgb_parallel_for_work((int)((to_h + IMAGE_ROWS - 1) / IMAGE_ROWS), rc->nthreads, (uint64_t)to_w * (uint64_t)to_h * 2u,
                                  image_finish_task, &fin);
            ok = !atomic_load(&fin.failed);
        }
        if (!in_place) pgb_surface_free(&src);
        src = done;
        iw = to_w;
        ih = to_h;
        free(from);
        free(mask_from);
        free(mask_data);
        free(dec);
        if (!ok) {
            pgb_surface_free(&src);
            if (sm_owned) pgb_obj_free(img_sm);
            if (mk_owned) pgb_obj_free(img_mk);
            pgb_cs_free(rc->doc, cs);
            return -1;
        }
    }

    if (sm_owned) pgb_obj_free(img_sm);
    if (mk_owned) pgb_obj_free(img_mk);
    pgb_cs_free(rc->doc, cs);

    if (again) {
        const int w = (int)samples_enough(iw, seen_w), h = (int)samples_enough(ih, seen_h);
        pgb_surface less = { 0 };
        if ((uint64_t)w * (uint64_t)h * 2u <= (uint64_t)iw * (uint64_t)ih) less = pgb_surface_create(w, h, 0);
        if (less.rgba) {
            src.is_image = true;
            pgb_composite_surface(&less, &src, (pgb_mat){ (double)w / (double)iw, 0.0, 0.0, (double)h / (double)ih, 0.0, 0.0 }, 1.0, PGB_BM_NORMAL,
                                  NULL, rc->nthreads);
            pgb_surface_free(&src);
            src = less;
        }
    }
    const bool stays = use.keeps && (again || !use.again) && image_keep(rc->doc, &use, &src, src.w >= all_w && src.h >= all_h);
    return lay_image(rc, img_obj, src, !stays, is_image_mask, seen_box);
}

/* A stencil with no holes is a rectangle, as many programs write their lines: it takes whole pixels, as images do. Not in a letter, that
 * would not match the others */
static bool paints_all(const pgb_surface *s) {
    const size_t n = (size_t)s->w * (size_t)s->h;
    if (n > 1u << 20) return false;
    for (size_t i = 0; i < n; i++) if (s->rgba[i * 4u + 3u] != 255u) return false;
    return true;
}

/* Lays the samples of an image, `owned` if they are to be freed, within the box it is seen in */
static int lay_image(render_ctx *rc, const pgb_obj *img_obj, pgb_surface src, bool owned, bool is_image_mask, const double seen_box[4]) {
    const gs_state *const g = &rc->stk[rc->sp];
    const pgb_mat ctm = g->ctm;
    const double bx0 = seen_box[0], by0 = seen_box[1], bx1 = seen_box[2], by1 = seen_box[3];
    int64_t iw = src.w, ih = src.h;

    /* Enlarged samples are flat boxes unless /Interpolate asks for smoothing (§8.9.5.3): axis-aligned
     * images are sampled directly by exact box area in comp_surf_task with zero temporary allocation. */
    pgb_obj *ip = pgb_dict_val(rc->doc, img_obj, "Interpolate");
    bool want_interp = (ip && ip->type == PGB_OBJ_BOOL && ip->u.b);
    double kx = hypot(ctm.a, ctm.b) / (double)iw, ky = hypot(ctm.c, ctm.d) / (double)ih;
    bool ctm_axis = (fabs(ctm.b) < 1e-6 * fabs(ctm.a) && fabs(ctm.c) < 1e-6 * fabs(ctm.d)) ||
                    (fabs(ctm.a) < 1e-6 * fabs(ctm.b) && fabs(ctm.d) < 1e-6 * fabs(ctm.c));
    if (!want_interp && (kx > 1.5 || ky > 1.5) && kx < 1e5 && ky < 1e5) {
        if (ctm_axis) {
            src.sharp_enlarge = true;
        } else {
            int rx = kx > 1.0 ? pgb_iceil(kx) : 1, ry = ky > 1.0 ? pgb_iceil(ky) : 1;
            if ((double)iw * rx * (double)ih * ry <= 3.2e7) {
                pgb_surface big = pgb_surface_create((int)iw * rx, (int)ih * ry, 0);
                if (big.rgba) {
                    size_t row = (size_t)big.w * 4u;
                    for (int64_t y = 0; y < ih; y++) {
                        const uint8_t *s = src.rgba + (size_t)y * (size_t)iw * 4u;
                        uint8_t *d = big.rgba + (size_t)y * (size_t)ry * row, *p = d;
                        for (int64_t x = 0; x < iw; x++, s += 4) for (int k = 0; k < rx; k++, p += 4) memcpy(p, s, 4);
                        for (int k = 1; k < ry; k++) memcpy(d + (size_t)k * row, d, row);
                    }
                    if (owned) pgb_surface_free(&src);
                    src = big;
                    owned = true;
                    iw = big.w;
                    ih = big.h;
                }
            }
        }
    }

    src.is_image = true;
    src.by_area = is_image_mask && (!want_interp || (kx < 1.0 && ky < 1.0)) && (rc->letter || !paints_all(&src));
    src.joins = image_joins(rc, ctm, src.by_area);
    /* Map src pixel (px, py) -> unit square (px/iw, 1 - py/ih) -> ctm */
    pgb_mat img_to_unit = { 1.0 / (double)iw, 0.0, 0.0, -1.0 / (double)ih, 0.0, 1.0 };
    pgb_mat src_to_dst = pgb_mat_mul(img_to_unit, ctm);
    bool with_pattern = is_image_mask && g->fill_is_pat;
    if (rc->grp && !with_pattern) {
        int ix0 = 0, iy0 = 0, ix1 = rc->surf->w, iy1 = rc->surf->h;
        if (isfinite(bx0) && isfinite(bx1) && isfinite(by0) && isfinite(by1)) {
            ix0 = (int)pgb_clampd(floor(bx0) - 2.0, 0.0, rc->surf->w);
            iy0 = (int)pgb_clampd(floor(by0) - 2.0, 0.0, rc->surf->h);
            ix1 = (int)pgb_clampd(ceil(bx1) + 2.0, 0.0, rc->surf->w);
            iy1 = (int)pgb_clampd(ceil(by1) + 2.0, 0.0, rc->surf->h);
        }
        if (ix1 > ix0 && iy1 > iy0) {
            pgb_surface obj = pgb_surface_create(ix1 - ix0, iy1 - iy0, 0);
            if (obj.rgba) {
                pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)ix0, -(double)iy0 };
                pgb_composite_surface(&obj, &src, pgb_mat_mul(src_to_dst, shift), 1.0, PGB_BM_NORMAL, NULL, rc->nthreads);
                group_commit_object_box(rc->grp, &obj, ix0, iy0, rc->surf, false, 0, 0, 0, g->ca, g->bm, g->smask, NULL, rc->nthreads);
                pgb_surface_free(&obj);
            }
        }
    } else if (with_pattern) {
        int cx0, cy0, cx1, cy1;
        pgb_surf_clip_bounds(rc->surf, &cx0, &cy0, &cx1, &cy1);
        int ix0 = cx0, iy0 = cy0, ix1 = cx1, iy1 = cy1;
        if (isfinite(bx0) && isfinite(bx1) && isfinite(by0) && isfinite(by1)) {
            ix0 = PGB_MAX(cx0, (int)pgb_clampd(floor(bx0) - 2.0, 0.0, rc->surf->w));
            iy0 = PGB_MAX(cy0, (int)pgb_clampd(floor(by0) - 2.0, 0.0, rc->surf->h));
            ix1 = PGB_MIN(cx1, (int)pgb_clampd(ceil(bx1) + 2.0, 0.0, rc->surf->w));
            iy1 = PGB_MIN(cy1, (int)pgb_clampd(ceil(by1) + 2.0, 0.0, rc->surf->h));
        }
        if (ix1 > ix0 && iy1 > iy0) {
            pgb_surface obj = pgb_surface_create(ix1 - ix0, iy1 - iy0, 0);
            if (obj.rgba) {
                pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)ix0, -(double)iy0 };
                pgb_composite_surface(&obj, &src, pgb_mat_mul(src_to_dst, shift), 1.0, PGB_BM_NORMAL, NULL, rc->nthreads);
                paint_alpha_with_pattern_box(rc, &obj, ix0, iy0, true, NULL);
                pgb_surface_free(&obj);
            }
        }
    } else {
        pgb_composite_surface(rc->surf, &src, src_to_dst, g->ca, g->bm, g->smask, rc->nthreads);
    }
    if (owned) pgb_surface_free(&src);
    return 0;
}

/* An image takes whole pixels, so one cut by a rectangle does too, and so does a shading: what comes in strips, each within its
 * own clip, would let the paper through where they meet. The clip in place of that of the page, or NULL: to be freed */
static uint8_t *clip_whole_pixels(const render_ctx *rc) {
    pgb_surface *const s = rc->surf;
    const gs_state *const g = &rc->stk[rc->sp];
    if (!s->clip || !g->clip_is_rect || !rc->clip_ref || s->clip != rc->clip_ref->data) return NULL;
    const double least = 1.0 / 64.0; /* of a pixel, to be in it */
    const int x0 = (int)pgb_clampd(floor(g->clip_x0 + least), 0.0, s->w), x1 = (int)pgb_clampd(ceil(g->clip_x1 - least), 0.0, s->w);
    const int y0 = (int)pgb_clampd(floor(g->clip_y0 + least), 0.0, s->h), y1 = (int)pgb_clampd(ceil(g->clip_y1 - least), 0.0, s->h);
    uint8_t *const whole = x1 > x0 && y1 > y0 ? (uint8_t *)malloc((size_t)(x1 - x0) * 3u) : NULL;
    if (!whole) return NULL;
    memset(whole, 255, (size_t)(x1 - x0) * 3u);
    pgb_surf_set_clip_box(s, whole, x0, y0, x1 - x0, y1 - y0, true);
    return whole;
}

static int render_image_xobject(render_ctx *rc, const pgb_obj *img_obj) {
    gs_state *g = &rc->stk[rc->sp];
    if (!g->smask && !g->clip_is_rect) return draw_image_xobject(rc, img_obj);
    const pgb_obj *const bits = pgb_dict_val(rc->doc, img_obj, "ImageMask");
    if (bits && bits->type == PGB_OBJ_BOOL && bits->u.b) return draw_image_xobject(rc, img_obj);

    /* Its soft mask takes the place of that of the state (ISO 32000-1 11.6.5.3) */
    const uint8_t *const smask = g->smask;
    if (smask) {
        int64_t in_data = 0;
        bool owned = false;
        pgb_obj *const own = pgb_resolve(rc->doc, pgb_dict_get(img_obj, "SMask"), &owned);
        pgb_obj_as_int(pgb_dict_val(rc->doc, img_obj, "SMaskInData"), &in_data);
        if ((own && own->type == PGB_OBJ_STREAM) || in_data > 0) g->smask = NULL;
        if (owned) pgb_obj_free(own);
    }
    pgb_surface *const surf = rc->surf;
    const pgb_clip_state clip = pgb_surf_save_clip(surf);
    uint8_t *const whole = clip_whole_pixels(rc);
    const int r = draw_image_xobject(rc, img_obj);
    pgb_surf_restore_clip(surf, clip);
    free(whole);
    rc->stk[rc->sp].smask = smask;
    return r;
}

/* ============================================================================
 * Shadings: Type 1 (Function-Based), Type 2 (Axial), Type 3 (Radial), Type 5 (Mesh)
 * ============================================================================ */
typedef struct pdf_func_t2 {
    double d0, d1;
    double c0[4], c1[4];
    double N;
    int n_out;
} pdf_func_t2;

static bool load_func_t2(pgb_doc *doc, pgb_obj *fobj, pdf_func_t2 *out) {
    bool owned = false;
    fobj = pgb_resolve(doc, fobj, &owned);
    if (!fobj) return false;
    int64_t ftype = 0;
    pgb_obj_as_int(pgb_dict_val(doc, fobj, "FunctionType"), &ftype);
    if (ftype != 2) { if (owned) pgb_obj_free(fobj); return false; }
    out->d0 = 0.0; out->d1 = 1.0; out->N = 1.0; out->n_out = 1;
    out->c0[0] = 0.0; out->c1[0] = 1.0;
    pgb_obj *dom = pgb_dict_get(fobj, "Domain");
    if (dom && dom->type == PGB_OBJ_ARRAY && dom->u.arr.len >= 2) {
        pgb_obj_as_num(pgb_val(doc, dom->u.arr.items[0]), &out->d0);
        pgb_obj_as_num(pgb_val(doc, dom->u.arr.items[1]), &out->d1);
    }
    pgb_obj_as_num(pgb_dict_val(doc, fobj, "N"), &out->N);
    pgb_obj *c0 = pgb_dict_get(fobj, "C0");
    if (c0 && c0->type == PGB_OBJ_ARRAY && c0->u.arr.len > 0) {
        out->n_out = (int)c0->u.arr.len;
        if (out->n_out > 4) out->n_out = 4;
        for (int i = 0; i < out->n_out; i++) pgb_obj_as_num(pgb_val(doc, c0->u.arr.items[i]), &out->c0[i]);
    }
    pgb_obj *c1 = pgb_dict_get(fobj, "C1");
    if (c1 && c1->type == PGB_OBJ_ARRAY) {
        for (int i = 0; i < out->n_out && i < (int)c1->u.arr.len; i++) pgb_obj_as_num(pgb_val(doc, c1->u.arr.items[i]), &out->c1[i]);
    }
    if (owned) pgb_obj_free(fobj);
    return true;
}

/* Colours along the parameter of an axial or radial shading, sampled at u = i / n */
typedef struct shading_lut { int n; float c[][3]; } shading_lut;

/* `px_len` is how many pixels the ramp spans: four samples per pixel are beyond 8-bit resolution.
 * Only u in [u0, u1] will be looked up. Returns NULL when the shading cannot be evaluated. */
static shading_lut *shading_lut_build(render_ctx *rc, const pgb_obj *sh, double t0, double t1,
                                      double px_len, double u0, double u1) {
    int n = !(px_len < 1024.0) ? 4096 : (px_len < 64.0 ? 256 : (int)(px_len * 4.0));
    pgb_cs *cs = rc_load_cs(rc, pgb_dict_get(sh, "ColorSpace"));
    pgb_fn *fn = pgb_fn_load(rc->doc, pgb_dict_get(sh, "Function"));
    shading_lut *lut = NULL;
    if (cs && fn && pgb_fn_inputs(fn) == 1 && pgb_cs_components(cs) >= 1) {
        lut = (shading_lut *)calloc(1, sizeof(*lut) + (size_t)(n + 1) * sizeof(lut->c[0]));
        if (lut) {
            lut->n = n;
            int i0 = pgb_ifloor(pgb_clampd(u0, 0.0, 1.0) * n) - 1, i1 = pgb_iceil(pgb_clampd(u1, 0.0, 1.0) * n) + 1;
            for (int i = i0 < 0 ? 0 : i0; i <= n && i <= i1; i++) {
                double t = t0 + ((double)i / n) * (t1 - t0), out[PGB_FN_MAX_OUT] = {0};
                pgb_fn_eval(fn, &t, 1, out);
                pgb_cs_to_rgb(cs, out, lut->c[i]);
            }
        }
    }
    pgb_fn_free(rc->doc, fn);
    pgb_cs_free(rc->doc, cs);
    return lut;
}

/* Pixels that the current clip lets through; false when there are none. */
typedef struct px_box { int x0, y0, x1, y1; } px_box;
static bool clip_px_box(const pgb_surface *surf, px_box *b) {
    *b = (px_box){ 0, 0, surf->w, surf->h };
    if (!surf->clip) return true;
    static const uint8_t zero[64];
    int ox = surf->clip_bounded ? surf->clip_x0 : 0;
    int oy = surf->clip_bounded ? surf->clip_y0 : 0;
    int cw = surf->clip_bounded ? surf->clip_w : surf->w;
    int ch = surf->clip_bounded ? surf->clip_h : surf->h;
    if (cw <= 0 || ch <= 0) { *b = (px_box){ 0, 0, 0, 0 }; return false; }
    int x0 = cw, x1 = 0, y0 = ch, y1 = 0;
    for (int y = 0; y < ch; y++) {
        if (surf->clip_flat && y == 2) y = ch - 1; /* the ones between are like the second */
        const uint8_t *row = surf->clip + (size_t)(surf->clip_flat ? pgb_clip_flat_row(y, ch) : y) * (size_t)cw;
        int a = 0, e = cw;
        while (a + 64 <= e && memcmp(row + a, zero, 64) == 0) a += 64;
        while (a < e && row[a] == 0) a++;
        if (a == e) continue;
        while (e - 64 >= a && memcmp(row + e - 64, zero, 64) == 0) e -= 64;
        while (e > a && row[e - 1] == 0) e--;
        if (a < x0) x0 = a;
        if (e > x1) x1 = e;
        if (y < y0) y0 = y;
        y1 = y + 1;
    }
    if (y1 <= y0) { *b = (px_box){ 0, 0, 0, 0 }; return false; }
    *b = (px_box){ ox + x0, oy + y0, ox + x1, oy + y1 };
    return true;
}

/* True when a single exponential function writes straight into gray or RGB, the closed form the band tasks use. */
static bool shading_is_plain(render_ctx *rc, const pgb_obj *sh, const pdf_func_t2 *f2) {
    pgb_cs *cs = rc_load_cs(rc, pgb_dict_get(sh, "ColorSpace"));
    bool ok = cs && !pgb_cs_profile(cs) && ((pgb_cs_get_kind(cs) == PGB_CS_RGB && f2->n_out == 3) ||
                     (pgb_cs_get_kind(cs) == PGB_CS_GRAY && f2->n_out == 1));
    pgb_cs_free(rc->doc, cs);
    return ok;
}

#include "pgb_shade.inc"

/* Type 1 shading with any function and colour space, evaluated at pixel centres */
typedef struct fn_plane_ctx {
    const pgb_fn *fn;
    const pgb_cs *cs;
    const double *dom;
    pgb_mat dev_to_dom;
    pgb_surface *dst;
} fn_plane_ctx;

static void fn_plane_band_task(int band, int wid, void *v) {
    (void)wid;
    fn_plane_ctx *c = (fn_plane_ctx *)v;
    int y1 = (band + 1) * 16 < c->dst->h ? (band + 1) * 16 : c->dst->h;
    for (int y = band * 16; y < y1; y++) {
        uint8_t *row = c->dst->rgba + (size_t)y * (size_t)c->dst->w * 4u;
        for (int x = 0; x < c->dst->w; x++) {
            double in[2], out[PGB_FN_MAX_OUT] = {0};
            float rgb[3];
            pgb_mat_apply(c->dev_to_dom, x + 0.5, y + 0.5, &in[0], &in[1]);
            if (in[0] < c->dom[0] || in[0] > c->dom[1] || in[1] < c->dom[2] || in[1] > c->dom[3]) continue;
            pgb_fn_eval(c->fn, in, 2, out);
            pgb_cs_to_rgb(c->cs, out, rgb);
            for (int k = 0; k < 3; k++) row[x * 4 + k] = pgb_f2u8(rgb[k]);
            row[x * 4 + 3] = 255;
        }
    }
}

static void shade_function_plane(render_ctx *rc, const pgb_obj *sh, const pgb_cs *cs,
                                 const double dom[4], pgb_mat dev_to_dom) {
    gs_state *g = &rc->stk[rc->sp];
    pgb_fn *fn = pgb_fn_load(rc->doc, pgb_dict_get(sh, "Function"));
    if (fn && pgb_fn_inputs(fn) == 2 && cs && pgb_cs_components(cs) >= 1 && pgb_fn_outputs(fn) >= pgb_cs_components(cs)) {
        pgb_surface tmp = pgb_surface_create(rc->surf->w, rc->surf->h, 0);
        if (tmp.rgba) {
            fn_plane_ctx c = { fn, cs, dom, dev_to_dom, &tmp };
            pgb_parallel_for((tmp.h + 15) / 16, rc->nthreads, fn_plane_band_task, &c);
            pgb_composite_surface(rc->surf, &tmp, pgb_mat_ident(), g->ca, g->bm, g->smask, rc->nthreads);
            pgb_surface_free(&tmp);
        }
    }
    pgb_fn_free(rc->doc, fn);
}

static int render_shading_body(render_ctx *rc, const pgb_obj *sh, int sh_num, pgb_mat sh_ctm);

static void shading_extend(pgb_doc *doc, const pgb_obj *sh, bool *e0, bool *e1) {
    bool own = false;
    pgb_obj *a = pgb_resolve(doc, pgb_dict_get(sh, "Extend"), &own);
    if (a && a->type == PGB_OBJ_ARRAY && a->u.arr.len >= 2) {
        *e0 = a->u.arr.items[0]->type == PGB_OBJ_BOOL && a->u.arr.items[0]->u.b;
        *e1 = a->u.arr.items[1]->type == PGB_OBJ_BOOL && a->u.arr.items[1]->u.b;
    }
    if (own) pgb_obj_free(a);
}

static int render_shading_obj(render_ctx *rc, const pgb_obj *sh, int sh_num, pgb_mat sh_ctm) {
    if (!sh) return -1;
    double bb[4];
    bool own = false;
    pgb_obj *ba = pgb_resolve(rc->doc, pgb_dict_get(sh, "BBox"), &own);
    bool has_bb = ba && ba->type == PGB_OBJ_ARRAY && ba->u.arr.len >= 4;
    for (int i = 0; has_bb && i < 4; i++) has_bb = pgb_obj_as_num(pgb_val(rc->doc, ba->u.arr.items[i]), &bb[i]);
    if (own) pgb_obj_free(ba);
    if (!has_bb) return render_shading_body(rc, sh, sh_num, sh_ctm);

    /* /BBox is a temporary extra clip in the shading's own space (Table 78) */
    double bminx = 1e30, bminy = 1e30, bmaxx = -1e30, bmaxy = -1e30;
    for (int ci = 0; ci < 4; ci++) {
        double dx, dy;
        pgb_mat_apply(sh_ctm, (ci & 1) ? bb[2] : bb[0], (ci & 2) ? bb[3] : bb[1], &dx, &dy);
        if (dx < bminx) bminx = dx;
        if (dx > bmaxx) bmaxx = dx;
        if (dy < bminy) bminy = dy;
        if (dy > bmaxy) bmaxy = dy;
    }
    int ox0, oy0, ox1, oy1;
    pgb_surf_clip_bounds(rc->surf, &ox0, &oy0, &ox1, &oy1);
    int nx0 = PGB_MAX(ox0, (int)pgb_clampd(floor(bminx) - 1.0, 0.0, (double)rc->surf->w));
    int ny0 = PGB_MAX(oy0, (int)pgb_clampd(floor(bminy) - 1.0, 0.0, (double)rc->surf->h));
    int nx1 = PGB_MIN(ox1, (int)pgb_clampd(ceil(bmaxx) + 1.0, 0.0, (double)rc->surf->w));
    int ny1 = PGB_MIN(oy1, (int)pgb_clampd(ceil(bmaxy) + 1.0, 0.0, (double)rc->surf->h));
    if (nx0 >= nx1 || ny0 >= ny1) return 0;
    int nbw = nx1 - nx0, nbh = ny1 - ny0;
    const pgb_clip_state old = pgb_surf_save_clip(rc->surf);
    pgb_path box;
    pgb_path_init(&box);
    pgb_path_moveto(&box, bb[0], bb[1]);
    pgb_path_lineto(&box, bb[2], bb[1]);
    pgb_path_lineto(&box, bb[2], bb[3]);
    pgb_path_lineto(&box, bb[0], bb[3]);
    pgb_path_close(&box);
    uint8_t *const clip = surf_cut_box(rc->surf, &box, sh_ctm, nx0, ny0, nbw, nbh, rc->nthreads);
    pgb_path_free(&box);
    if (!clip) return -1;
    int r = render_shading_body(rc, sh, sh_num, sh_ctm);
    pgb_surf_restore_clip(rc->surf, old);
    free(clip);
    return r;
}

/* m takes some space to the pixels of rc->surf. The same to the space of the page, if that is what is being drawn on */
static const pgb_pixels *pixels_of_page(const render_ctx *rc, pgb_mat m, pgb_mat *to_page) {
    const pgb_doc *const doc = rc->doc;
    const pgb_mat p = doc->page_to_dev;
    if (rc->surf != doc->page_surf) return NULL;
    if (!memcmp(&m, &p, sizeof(m))) *to_page = pgb_mat_ident();
    else if (doc->page_pixels.turned) *to_page = (pgb_mat){ m.b / p.b, m.a / p.c, m.d / p.b, m.c / p.c, (m.f - p.f) / p.b, (m.e - p.e) / p.c };
    else *to_page = (pgb_mat){ m.a / p.a, m.b / p.d, m.c / p.a, m.d / p.d, (m.e - p.e) / p.a, (m.f - p.f) / p.d };
    return &doc->page_pixels;
}

static int render_shading_body(render_ctx *rc, const pgb_obj *sh, int sh_num, pgb_mat sh_ctm) {
    pgb_surface_mark_dirty_full(rc->surf);
    gs_state *g = &rc->stk[rc->sp];
    int64_t sh_type = 0;
    pgb_obj_as_int(pgb_dict_val(rc->doc, sh, "ShadingType"), &sh_type);

    int res_rc = 0;
    if (sh_type == 5) {
        pgb_surface_begin_u8_write(rc->surf);
        res_rc = pgb_render_shading_mesh(rc->doc, sh, sh_num, sh_ctm, rc->surf,
                                         g->ca, g->bm, g->smask, rc->nthreads);
    } else if (sh_type == 4) {
        pgb_surface_begin_u8_write(rc->surf);
        res_rc = pgb_render_shading_type4(rc->doc, sh, sh_ctm, rc->surf,
                                          g->ca, g->bm, g->smask, rc->nthreads);
    } else if (sh_type == 6 || sh_type == 7) {
        pgb_surface_begin_u8_write(rc->surf);
        res_rc = pgb_render_shading_type67(rc->doc, sh, (int)sh_type, sh_ctm, rc->surf,
                                           g->ca, g->bm, g->smask, rc->nthreads);
    } else if (sh_type == 1) {
        /* Type 1 Function-Based Shading (used in fractal leaf & oraculo!) */
        double dom[4] = { 0, 1, 0, 1 };
        pgb_dict_nums(rc->doc, sh, "Domain", dom, 4);
        pgb_mat smat = pgb_mat_ident();
        pgb_dict_mat(rc->doc, sh, "Matrix", &smat);
        pgb_mat dom_to_dev = pgb_mat_mul(smat, sh_ctm);
        pgb_mat dev_to_dom, dom_to_there = dom_to_dev;
        const pgb_pixels *const pixels = pixels_of_page(rc, sh_ctm, &dom_to_there);
        if (pixels) dom_to_there = pgb_mat_mul(smat, dom_to_there);
        if (pgb_mat_invert(dom_to_dev, &dev_to_dom)) {
            pgb_obj *fobj = pgb_dict_get(sh, "Function");
            bool f_owned = false;
            fobj = pgb_resolve(rc->doc, fobj, &f_owned);
            pgb_cs *cs = rc_load_cs(rc, pgb_dict_get(sh, "ColorSpace"));
            int64_t ftype = 0;
            if (fobj) pgb_obj_as_int(pgb_dict_val(rc->doc, fobj, "FunctionType"), &ftype);
            bool ps_direct = ftype == 4 && (!cs || (!pgb_cs_profile(cs) && (pgb_cs_get_kind(cs) == PGB_CS_RGB || pgb_cs_get_kind(cs) == PGB_CS_GRAY)));
            if (!ps_direct) {
                pgb_surface_begin_u8_write(rc->surf);
                shade_function_plane(rc, sh, cs, dom, dev_to_dom);
            }
            pgb_cs_free(rc->doc, cs);
            /* The compiled grid paints every pixel: when the domain does not cover the page, clip to it */
            pgb_clip_state old_clip = pgb_surf_save_clip(rc->surf);
            uint8_t *dom_clip = NULL;
            bool covers = true;
            for (int i = 0; i < 4; i++) {
                double u, v;
                pgb_mat_apply(dev_to_dom, (i & 1) ? rc->surf->w : 0, (i & 2) ? rc->surf->h : 0, &u, &v);
                if (u < dom[0] || u > dom[1] || v < dom[2] || v > dom[3]) covers = false;
            }
            /* Only what is within the clip and the domain, and one pixel more, to which those at the border are compared */
            px_box box = { 0, 0, rc->surf->w, rc->surf->h };
            if (ps_direct && !clip_px_box(rc->surf, &box)) box.x1 = box.x0;
            if (ps_direct && !covers && box.x0 < box.x1) {
                pgb_path quad;
                pgb_path_init(&quad);
                pgb_path_rect(&quad, dom[0], dom[2], dom[1] - dom[0], dom[3] - dom[2]);
                double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
                for (int i = 0; i < 4; i++) {
                    double x, y;
                    pgb_mat_apply(dom_to_dev, dom[i & 1], dom[2 + (i >> 1)], &x, &y);
                    x0 = fmin(x0, x); y0 = fmin(y0, y);
                    x1 = fmax(x1, x); y1 = fmax(y1, y);
                }
                box.x0 = pgb_ifloor(fmax(x0, box.x0)); box.y0 = pgb_ifloor(fmax(y0, box.y0));
                box.x1 = pgb_iceil(fmin(x1, box.x1)); box.y1 = pgb_iceil(fmin(y1, box.y1));
                if (box.x0 < box.x1 && box.y0 < box.y1) {
                    dom_clip = surf_cut_box(rc->surf, &quad, dom_to_dev, box.x0, box.y0, box.x1 - box.x0, box.y1 - box.y0, rc->nthreads);
                    /* Border pixels are only partly inside: evaluate them just past the edge */
                    double ex = 2.0 * hypot(dev_to_dom.a, dev_to_dom.c), ey = 2.0 * hypot(dev_to_dom.b, dev_to_dom.d);
                    dom[0] -= ex; dom[1] += ex;
                    dom[2] -= ey; dom[3] += ey;
                }
                pgb_path_free(&quad);
            }
            const bool seen = box.x0 < box.x1 && box.y0 < box.y1;
            box.x0 = PGB_MAX(box.x0 - 1, 0); box.y0 = PGB_MAX(box.y0 - 1, 0);
            box.x1 = PGB_MIN(box.x1 + 1, rc->surf->w); box.y1 = PGB_MIN(box.y1 + 1, rc->surf->h);
            if (ps_direct && seen && fobj->type == PGB_OBJ_STREAM) {
                {
                    double fdom[4] = { dom[0], dom[1], dom[2], dom[3] };
                    double frng[8] = { 0, 1, 0, 1, 0, 1, 0, 1 };
                    pgb_obj *fd = pgb_dict_get(fobj, "Domain");
                    if (fd && fd->type == PGB_OBJ_ARRAY && fd->u.arr.len >= 4) {
                        for (int i = 0; i < 4; i++) pgb_obj_as_num(pgb_val(rc->doc, fd->u.arr.items[i]), &fdom[i]);
                    }
                    pgb_obj *fr = pgb_dict_get(fobj, "Range");
                    int n_out = 3;
                    if (fr && fr->type == PGB_OBJ_ARRAY && fr->u.arr.len >= 2) {
                        n_out = (int)(fr->u.arr.len / 2);
                        if (n_out > 4) n_out = 4;
                        for (int i = 0; i < n_out * 2; i++) pgb_obj_as_num(pgb_val(rc->doc, fr->u.arr.items[i]), &frng[i]);
                    }
                    uint8_t *code = NULL; size_t clen = 0;
                    if (pgb_decode_stream(rc->doc, fobj, 1, &code, &clen) == 0) {
                        pgb_ps_func *ps = pgb_ps_compile(code, clen, 2, n_out, fdom, frng);
                        free(code);
                        if (ps) {
                            bool direct = (g->bm == PGB_BM_NORMAL && g->ca >= 0.999 &&
                                           !rc->surf->clip && !g->smask);
                            if (direct) {
                                uint16_t *dst16 = (covers && rc->surf->rgba16 && rc->surf->hi_state == 1)
                                                      ? rc->surf->rgba16 : NULL;
                                if (!dst16) {
                                    pgb_surface_begin_u8_write(rc->surf);
                                } else if (!rc->surf->rgba) {
                                    rc->surf->rgba = (uint8_t *)calloc((size_t)rc->surf->w * (size_t)rc->surf->h * 4u, 1);
                                }
                                if (rc->surf->rgba) {
                                    pgb_ps_eval_grid_2d_rgb(ps, pixels, dom_to_there, 0, 0, rc->surf->w, rc->surf->h,
                                                            rc->nthreads, rc->surf->rgba, dst16, NULL, dom,
                                                            dev_to_dom);
                                }
                            } else {
                                const int bw = box.x1 - box.x0, bh = box.y1 - box.y0;
                                pgb_surface tmp = pgb_surface_create(bw, bh, 0);
                                if (rc->surf->rgba16 && rc->surf->hi_state == 1 &&
                                    (uint64_t)tmp.w * (uint64_t)tmp.h <= 4194304ULL) {
                                    tmp.rgba16 = (uint16_t *)calloc((size_t)tmp.w * (size_t)tmp.h * 4u, sizeof(uint16_t));
                                    if (tmp.rgba16) tmp.hi_state = 1;
                                }
                                uint8_t *const in = rc->surf->clip ? (uint8_t *)malloc((size_t)bw * (size_t)bh) : NULL;
                                if (tmp.rgba && (in || !rc->surf->clip)) {
                                    if (in) surf_copy_clip_subrect(rc->surf, box.x0, box.y0, bw, bh, in);
                                    pgb_ps_eval_grid_2d_rgb(ps, pixels, dom_to_there, box.x0, box.y0, tmp.w, tmp.h,
                                                            rc->nthreads, tmp.rgba, tmp.rgba16, in, dom,
                                                            dev_to_dom);
                                    pgb_composite_surface(rc->surf, &tmp, (pgb_mat){ 1.0, 0.0, 0.0, 1.0, box.x0, box.y0 },
                                                          g->ca, g->bm, g->smask, rc->nthreads);
                                }
                                free(in);
                                pgb_surface_free(&tmp);
                            }
                            pgb_ps_free(ps);
                        }
                    }
                }
            }
            pgb_surf_restore_clip(rc->surf, old_clip);
            free(dom_clip);
            if (f_owned) pgb_obj_free(fobj);
        }
    } else if (sh_type == 2) {
        pgb_surface_begin_u8_write(rc->surf);
        /* Type 2 Axial Shading */
        double coords[4] = {0, 0, 1, 0};
        pgb_dict_nums(rc->doc, sh, "Coords", coords, 4);
        double dom[2] = { 0.0, 1.0 };
        pgb_dict_nums(rc->doc, sh, "Domain", dom, 2);
        bool ext0 = false, ext1 = false;
        shading_extend(rc->doc, sh, &ext0, &ext1);
        double dx = coords[2] - coords[0], dy = coords[3] - coords[1];
        double len2 = dx * dx + dy * dy;
        pgb_mat inv_ctm;
        if (len2 > 1e-18 && pgb_mat_invert(sh_ctm, &inv_ctm)) {
            px_box box;
            if (!clip_px_box(rc->surf, &box)) return 0;
            pdf_func_t2 f2;
            shading_lut *lut = NULL;
            memset(&f2, 0, sizeof(f2));
            if (!load_func_t2(rc->doc, pgb_dict_get(sh, "Function"), &f2) || !shading_is_plain(rc, sh, &f2)) {
                double u_lo = 1e30, u_hi = -1e30;
                for (int i = 0; i < 4; i++) {
                    double px, py;
                    pgb_mat_apply(inv_ctm, (i & 1) ? box.x1 : box.x0, (i & 2) ? box.y1 : box.y0, &px, &py);
                    double u = ((px - coords[0]) * dx + (py - coords[1]) * dy) / len2;
                    if (u < u_lo) u_lo = u;
                    if (u > u_hi) u_hi = u;
                }
                double du = hypot(inv_ctm.a * dx + inv_ctm.b * dy, inv_ctm.c * dx + inv_ctm.d * dy) / len2;
                lut = shading_lut_build(rc, sh, dom[0], dom[1], 1.0 / (du + 1e-12), u_lo, u_hi);
                if (!lut) return -1;
            }
            shade_ctx c = {
                .surf = rc->surf, .smask = g->smask, .box = box, .m = inv_ctm, .ext0 = ext0, .ext1 = ext1,
                .x0 = coords[0], .y0 = coords[1], .dx = dx, .dy = dy, .inv_len2 = 1.0 / len2,
                .ink = { .lut = lut, .f2 = f2, .dom0 = dom[0], .dom1 = dom[1], .ca = g->ca, .bm = g->bm }
            };
            shade_box(&c, rc->nthreads);
            free(lut);
        }
    } else if (sh_type == 3) {
        pgb_surface_begin_u8_write(rc->surf);
        /* Type 3 Radial Shading (used in fractal's radial Luminosity SMask!) */
        double coords[6] = {0};
        pgb_dict_nums(rc->doc, sh, "Coords", coords, 6);
        bool ext0 = false, ext1 = false;
        shading_extend(rc->doc, sh, &ext0, &ext1);
        double dom[2] = { 0.0, 1.0 };
        pgb_dict_nums(rc->doc, sh, "Domain", dom, 2);
        pdf_func_t2 f2;
        pgb_mat inv_ctm;
        px_box box;
        if (clip_px_box(rc->surf, &box) && pgb_mat_invert(sh_ctm, &inv_ctm)) {
            shading_lut *lut = NULL;
            memset(&f2, 0, sizeof(f2));
            if (!load_func_t2(rc->doc, pgb_dict_get(sh, "Function"), &f2) || !shading_is_plain(rc, sh, &f2) ||
                dom[0] != 0.0 || dom[1] != 1.0 || f2.d0 > 0.0 || f2.d1 < 1.0) {
                double span = fmax(fabs(coords[5] - coords[2]), hypot(coords[3] - coords[0], coords[4] - coords[1]));
                lut = shading_lut_build(rc, sh, dom[0], dom[1], span * pgb_mat_scale(sh_ctm), 0.0, 1.0);
                if (!lut) return -1;
            }
            double dx = coords[3] - coords[0], dy = coords[4] - coords[1], dr = coords[5] - coords[2];
            shade_ctx c = {
                .surf = rc->surf, .smask = g->smask, .box = box, .m = inv_ctm, .radial = true, .ext0 = ext0, .ext1 = ext1,
                .x0 = coords[0], .y0 = coords[1], .dx = dx, .dy = dy, .r0 = coords[2], .dr = dr, .A = dx * dx + dy * dy - dr * dr,
                .ink = { .lut = lut, .f2 = f2, .dom1 = 1.0, .ca = g->ca, .bm = g->bm }
            };
            shade_box(&c, rc->nthreads);
            free(lut);
        }
    }
    return res_rc;
}

/* What there is inside of the clip, for a painter of many parts, up to pgb_inside_close */
static struct pgb_inside_all *open_inside(render_ctx *rc, const int box[4]) {
    if (rc->grp || !rc->surf->inside || !rc->surf->clip_of) return NULL;
    later_settle(rc);
    return pgb_inside_open(rc->surf, box, rc->nthreads);
}

static int render_shading(render_ctx *rc, const char *sh_name) {
    if (!rc->resources) return -1;
    pgb_obj *sh_dict = pgb_dict_get(resources_with(rc, "Shading", sh_name), "Shading");
    bool sd_owned = false;
    sh_dict = pgb_resolve(rc->doc, sh_dict, &sd_owned);
    if (!sh_dict) return -1;
    pgb_obj *sh_ref = pgb_dict_get(sh_dict, sh_name);
    int sh_num = (sh_ref && sh_ref->type == PGB_OBJ_REF) ? sh_ref->u.ref.num : 0;
    bool sh_owned = false;
    pgb_obj *sh = pgb_resolve(rc->doc, sh_ref, &sh_owned);
    int res_rc = -1;
    if (sh) {
        struct pgb_inside_all *const in = open_inside(rc, (const int[4]){ 0, 0, rc->surf->w, rc->surf->h });
        res_rc = render_shading_obj(rc, sh, sh_num, rc->stk[rc->sp].ctm);
        pgb_inside_close(in, rc->nthreads);
    }
    if (sh_owned) pgb_obj_free(sh);
    if (sd_owned) pgb_obj_free(sh_dict);
    return res_rc;
}

/* ============================================================================
 * ExtGState & SoftMask (/ca, /CA, /BM, /SMask + /BC + /TR + Neutral Cache)
 * ============================================================================ */
static void exec_content_bytes(render_ctx *rc, const uint8_t *buf, size_t len, bool is_final);
static void exec_content_end(render_ctx *rc);
static void run_content_stream_obj(render_ctx *rc, const pgb_obj *stm);
static bool content_is_long(const pgb_obj *stm);
/* The content of a form, given whole if it is short */
static bool form_text(pgb_doc *doc, const pgb_obj *form_obj, int nthreads, uint8_t **code, size_t *len) {
    return content_is_long(form_obj) || pgb_decode_stream(doc, form_obj, nthreads, code, len) == 0;
}
static void exec_form_text(render_ctx *sub, const pgb_obj *form_obj, const uint8_t *code, size_t len) {
    if (code) exec_content_bytes(sub, code, len, true);
    else run_content_stream_obj(sub, form_obj);
}
static void free_ir_pool(render_ctx *rc);
static int render_form_xobject_ex(pgb_doc *doc, int form_obj_num, const pgb_obj *form_obj,
                                  pgb_mat ctm, pgb_surface *dst, pgb_group_plane *parent_grp,
                                  double alpha, pgb_blend_mode bm, const uint8_t *smask,
                                  int nthreads, int depth, bool force_isolated, render_ctx *from);

static bool extgstate_dict_is_neutral(const pgb_obj *gs) {
    if (!gs || gs->type != PGB_OBJ_DICT) return false;
    if (pgb_dict_get(gs, "ca") || pgb_dict_get(gs, "CA") ||
        pgb_dict_get(gs, "BM") || pgb_dict_get(gs, "SMask") ||
        pgb_dict_get(gs, "LW") || pgb_dict_get(gs, "LC") ||
        pgb_dict_get(gs, "LJ") || pgb_dict_get(gs, "ML") ||
        pgb_dict_get(gs, "D")  || pgb_dict_get(gs, "Font") || pgb_dict_get(gs, "TK")) {
        return false;
    }
    return true;
}

static void cache_neutral_gs_name(render_ctx *rc, const char *gs_name) {
    if (!gs_name || !gs_name[0] || strlen(gs_name) >= 32) return;
    if (rc->neutral_gs_res != rc->resources) {
        rc->n_neutral_gs = 0;
        rc->neutral_gs_res = rc->resources;
    }
    for (int i = 0; i < rc->n_neutral_gs; i++) {
        if (strcmp(rc->neutral_gs[i], gs_name) == 0) return;
    }
    if (rc->n_neutral_gs < 8) {
        snprintf(rc->neutral_gs[rc->n_neutral_gs++], 32, "%s", gs_name);
    }
}

static bool is_cached_neutral_gs(const render_ctx *rc, const char *gs_name) {
    if (rc->neutral_gs_res != rc->resources || !gs_name || !gs_name[0]) return false;
    for (int i = 0; i < rc->n_neutral_gs; i++) {
        if (strcmp(rc->neutral_gs[i], gs_name) == 0) return true;
    }
    return false;
}

static void collect_neutral_gs_from_resources(render_ctx *rc) {
    if (rc->neutral_gs_res == rc->resources) return;
    rc->n_neutral_gs = 0;
    rc->neutral_gs_res = rc->resources;
    if (!rc->resources) return;
    pgb_obj *gsd = pgb_dict_get(rc->resources, "ExtGState");
    bool gd_o = false;
    gsd = pgb_resolve(rc->doc, gsd, &gd_o);
    if (gsd && gsd->type == PGB_OBJ_DICT) {
        for (size_t i = 0; i < gsd->u.dict.len && rc->n_neutral_gs < 8; i++) {
            const char *k = gsd->u.dict.items[i].key;
            if (!k || strlen(k) >= 32) continue;
            bool go = false;
            pgb_obj *gv = pgb_resolve(rc->doc, gsd->u.dict.items[i].val, &go);
            if (extgstate_dict_is_neutral(gv)) {
                snprintf(rc->neutral_gs[rc->n_neutral_gs++], 32, "%s", k);
            }
            if (go) pgb_obj_free(gv);
        }
    }
    if (gd_o) pgb_obj_free(gsd);
}

/* /D [[lengths] phase] and /Font [reference size] (Table 58) */
static void extgstate_dash_and_font(render_ctx *rc, const pgb_obj *gs) {
    gs_state *st = &rc->stk[rc->sp];
    bool o = false, lo = false;
    pgb_obj *a = pgb_resolve(rc->doc, pgb_dict_get(gs, "D"), &o);
    if (a && a->type == PGB_OBJ_ARRAY && a->u.arr.len >= 2) {
        pgb_obj *len = pgb_resolve_kept(rc->doc, a->u.arr.items[0], &lo);
        if (len && len->type == PGB_OBJ_ARRAY) {
            const size_t max = len->u.arr.len < (1u << 24) ? len->u.arr.len : (1u << 24);
            double *v = (double *)malloc((max + 1) * sizeof(double)), phase = 0.0;
            int n = 0;
            while (v && (size_t)n < max && pgb_obj_as_num(pgb_val(rc->doc, len->u.arr.items[n]), &v[n])) n++;
            pgb_obj_as_num(pgb_val(rc->doc, a->u.arr.items[1]), &phase);
            if (v) gs_set_dash(rc->doc, st, v, n, phase);
            free(v);
        }
        if (lo) pgb_obj_free(len);
    }
    if (o) pgb_obj_free(a);
    a = pgb_resolve(rc->doc, pgb_dict_get(gs, "Font"), &o);
    double size;
    if (a && a->type == PGB_OBJ_ARRAY && a->u.arr.len >= 2 && a->u.arr.items[0]->type == PGB_OBJ_REF &&
        pgb_obj_as_num(pgb_val(rc->doc, a->u.arr.items[1]), &size)) {
        snprintf(rc->font_name, sizeof(rc->font_name), "%c%d", FONT_BY_NUMBER, a->u.arr.items[0]->u.ref.num);
        rc->font_size = size;
    }
    if (o) pgb_obj_free(a);
}

/* A group that paints nothing, not even with other objects: no more than q and Q */
static bool form_is_blank(pgb_doc *doc, const pgb_obj *form, int nthreads) {
    uint8_t *code = NULL;
    size_t n = 0;
    if (form->u.stm.data_len > 64 || pgb_decode_stream(doc, form, nthreads, &code, &n) != 0) return false;
    bool blank = n > 0;
    for (size_t i = 0; i < n && blank; i++) blank = strchr("qQ \r\n\t\f", code[i]) != NULL;
    free(code);
    return blank;
}

/* The mode a /BM asks for: a name, or the first one of a list that is known (ISO 32000-1 11.6.3). NULL if it has none */
static const char *blend_mode_name(pgb_doc *doc, const pgb_obj *bm) {
    if (!bm) return NULL;
    if (bm->type == PGB_OBJ_NAME) return bm->u.name;
    if (bm->type != PGB_OBJ_ARRAY) return NULL;
    const char *first = NULL;
    for (size_t i = 0; i < bm->u.arr.len; i++) {
        const pgb_obj *const m = pgb_val(doc, bm->u.arr.items[i]);
        if (!m || m->type != PGB_OBJ_NAME) continue;
        if (pgb_parse_blend_mode(m->u.name) != PGB_BM_NORMAL || !strcmp(m->u.name, "Normal") || !strcmp(m->u.name, "Compatible")) return m->u.name;
        if (!first) first = m->u.name;
    }
    return first;
}

static void parse_form_bbox_matrix(pgb_doc *doc, const pgb_obj *form_obj, double bbox[4], pgb_mat *fmat);

/* The three colours of four pixels, by weight */
static PGB_ALWAYS_INLINE pgb_f4 px_weigh(pgb_i4 v, float r, float g, float b, float more) {
    const pgb_i4 low = i4_all(255);
    const pgb_f4 vr = i4_float(i4_and(v, low)), vg = i4_float(i4_and(i4_shr(v, 8), low)), vb = i4_float(i4_and(i4_shr(v, 16), low));
    return f4_add(f4_add(f4_add(f4_mul(f4_all(r), vr), f4_mul(f4_all(g), vg)), f4_mul(f4_all(b), vb)), f4_all(more));
}

/* Each pixel to its gray, as gray_of */
static void px_to_gray(uint8_t *px, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4, px += 16) {
        int32_t at[4];
        memcpy(at, px, 16);
        if ((at[0] | at[1] | at[2] | at[3]) == 0) continue;
        const pgb_i4 v = i4_load(at), y = f4_trunc(px_weigh(v, 0.3f, 0.59f, 0.11f, 0.5f));
        i4_store(at, i4_or(i4_or(y, i4_shl(y, 8)), i4_or(i4_shl(y, 16), i4_and(v, i4_all((int32_t)0xff000000u)))));
        memcpy(px, at, 16);
    }
    for (; i < n; i++, px += 4) px[0] = px[1] = px[2] = (uint8_t)(gray_of(px[0], px[1], px[2]) + 0.5f);
}

/* (77 r + 151 g + 28 b + 128) / 256 of each pixel */
static void px_lum_row(const uint8_t *px, uint8_t *out, int n) {
    int x = 0;
    for (; x + 4 <= n; x += 4, px += 16) {
        int32_t at[4];
        memcpy(at, px, 16);
        i4_to_bytes(out + x, f4_trunc(f4_mul(px_weigh(i4_load(at), 77.0f, 151.0f, 28.0f, 128.0f), f4_all(1.0f / 256.0f))));
    }
    for (; x < n; x++, px += 4) out[x] = (uint8_t)((77u * px[0] + 151u * px[1] + 28u * px[2] + 128u) >> 8);
}

typedef struct smask_extract_ctx {
    const uint8_t *srgba;
    uint8_t *mbuf;
    int W, gx0, gy0, gw, gh;
    bool is_lum, has_tr;
    const uint8_t *tr_lut;
} smask_extract_ctx;

static void smask_extract_task(int band, int wid, void *v) {
    (void)wid;
    const smask_extract_ctx *c = (const smask_extract_ctx *)v;
    int y0 = band * 32;
    int y1 = y0 + 32;
    if (y1 > c->gh) y1 = c->gh;
    for (int y = y0; y < y1; y++) {
        const uint8_t *sr = c->srgba + (size_t)y * (size_t)c->gw * 4u;
        uint8_t *dr = c->mbuf + (size_t)(c->gy0 + y) * (size_t)c->W + (size_t)c->gx0;
        if (c->is_lum) {
            px_lum_row(sr, dr, c->gw);
            if (c->has_tr) for (int x = 0; x < c->gw; x++) dr[x] = c->tr_lut[dr[x]];
        } else {
            if (c->has_tr) {
                for (int x = 0; x < c->gw; x++) dr[x] = c->tr_lut[sr[x * 4 + 3]];
            } else {
                for (int x = 0; x < c->gw; x++) dr[x] = sr[x * 4 + 3];
            }
        }
    }
}

static void apply_extgstate(render_ctx *rc, const char *gs_name) {
    if (!rc->resources || !gs_name || !gs_name[0]) return;
    if (is_cached_neutral_gs(rc, gs_name)) return;
    pgb_obj *gsd = pgb_dict_get(resources_with(rc, "ExtGState", gs_name), "ExtGState");
    bool gd_owned = false;
    gsd = pgb_resolve(rc->doc, gsd, &gd_owned);
    if (!gsd) return;
    pgb_obj *gs = pgb_dict_get(gsd, gs_name);
    bool g_owned = false;
    gs = pgb_resolve(rc->doc, gs, &g_owned);
    if (gs && gs->type == PGB_OBJ_DICT) {
        gs_state *st = &rc->stk[rc->sp];
        bool touched = false;
        double v;
        if (pgb_obj_as_num(pgb_dict_val(rc->doc, gs, "ca"), &v)) { st->ca = (float)pgb_clampd(v, 0.0, 1.0); touched = true; }
        if (pgb_obj_as_num(pgb_dict_val(rc->doc, gs, "CA"), &v)) { st->CA = (float)pgb_clampd(v, 0.0, 1.0); touched = true; }
        if (pgb_obj_as_num(pgb_dict_val(rc->doc, gs, "LW"), &v)) { st->lw = v; touched = true; }
        if (pgb_obj_as_num(pgb_dict_val(rc->doc, gs, "LC"), &v)) { st->line_cap = pgb_itrunc(v); touched = true; }
        if (pgb_obj_as_num(pgb_dict_val(rc->doc, gs, "LJ"), &v)) { st->line_join = pgb_itrunc(v); touched = true; }
        if (pgb_obj_as_num(pgb_dict_val(rc->doc, gs, "ML"), &v) && v >= 1.0) { st->miter_limit = v; touched = true; }
        const pgb_obj *const tk = pgb_dict_val(rc->doc, gs, "TK");
        if (tk && tk->type == PGB_OBJ_BOOL) { st->letters_add_up = !tk->u.b; touched = true; }
        extgstate_dash_and_font(rc, gs);
        bool bm_owned = false;
        pgb_obj *bm = pgb_resolve(rc->doc, pgb_dict_get(gs, "BM"), &bm_owned);
        const char *const mode = blend_mode_name(rc->doc, bm);
        if (mode) { st->bm = pgb_parse_blend_mode(mode); touched = true; }
        if (bm_owned) pgb_obj_free(bm);

        pgb_obj *sm = pgb_dict_val(rc->doc, gs, "SMask");
        if (sm) {
            touched = true;
            bool sm_owned = false;
            sm = pgb_resolve(rc->doc, sm, &sm_owned);
            if (sm && sm->type == PGB_OBJ_NAME && strcmp(sm->u.name, "None") == 0) {
                mask_ref_release(st->smask_ref);
                st->smask_ref = NULL;
                st->smask = NULL;
            } else if (sm && sm->type == PGB_OBJ_DICT) {
                pgb_obj *sub = pgb_dict_val(rc->doc, sm, "S");
                bool is_lum = (sub && sub->type == PGB_OBJ_NAME && strcmp(sub->u.name, "Luminosity") == 0);
                pgb_obj *gref = pgb_dict_get(sm, "G");
                int gnum = (gref && gref->type == PGB_OBJ_REF) ? gref->u.ref.num : 0;
                bool gr_owned = false;
                pgb_obj *gform = pgb_resolve(rc->doc, gref, &gr_owned);
                if (gform && gform->type == PGB_OBJ_STREAM && is_lum && !pgb_dict_get(sm, "BC") &&
                    form_is_blank(rc->doc, gform, rc->nthreads)) {
                    /* Editors leave these behind: to the letter they would hide everything, and no reader does */
                    mask_ref_release(st->smask_ref);
                    st->smask_ref = NULL;
                    st->smask = NULL;
                } else if (gform && gform->type == PGB_OBJ_STREAM) {
                    /* Parse /BC backdrop color (ISO 32000-1 §11.6.5.2-3) */
                    double bc[4] = { 0.0, 0.0, 0.0, 0.0 };
                    int bc_len = 0;
                    bool bco = false;
                    pgb_obj *bc_arr = pgb_resolve(rc->doc, pgb_dict_get(sm, "BC"), &bco);
                    if (bc_arr && bc_arr->type == PGB_OBJ_ARRAY && bc_arr->u.arr.len > 0) {
                        bc_len = (int)(bc_arr->u.arr.len > 4 ? 4 : bc_arr->u.arr.len);
                        for (int i = 0; i < bc_len; i++) pgb_obj_as_num(pgb_val(rc->doc, bc_arr->u.arr.items[i]), &bc[i]);
                    }
                    if (bco) pgb_obj_free(bc_arr);

                    /* Parse /TR transfer function (ISO 32000-1 §11.6.5.2) */
                    bool has_tr = false;
                    int tr_obj_num = 0;
                    uint64_t tr_hash = 0;
                    uint8_t tr_lut[256];
                    pgb_obj *tr_ref = pgb_dict_get(sm, "TR");
                    if (tr_ref) {
                        if (tr_ref->type == PGB_OBJ_REF) tr_obj_num = tr_ref->u.ref.num;
                        bool tro = false;
                        pgb_obj *tr_obj = pgb_resolve(rc->doc, tr_ref, &tro);
                        if (tr_obj && !(tr_obj->type == PGB_OBJ_NAME && strcmp(tr_obj->u.name, "Identity") == 0)) {
                            has_tr = true;
                            uint64_t h = 14695981039346656037ULL;
                            pgb_fn *trf = pgb_fn_load(rc->doc, tr_ref);
                            for (int i = 0; i < 256; i++) {
                                double x_in = (double)i / 255.0;
                                double y_out[PGB_FN_MAX_OUT] = { x_in };
                                if (trf) pgb_fn_eval(trf, &x_in, 1, y_out);
                                tr_lut[i] = pgb_f2u8(y_out[0]);
                                h ^= (uint64_t)tr_lut[i];
                                h *= 1099511628211ULL;
                            }
                            tr_hash = h;
                            pgb_fn_free(rc->doc, trf);
                        }
                        if (tro) pgb_obj_free(tr_obj);
                    }

                    int W = rc->surf->w, H = rc->surf->h;
                    size_t npx = (size_t)W * (size_t)H;
                    /* Check doc->smask_cache first (keyed by obj_num, W, H, is_lum, ctm, bc, tr!) */
                    uint8_t *cached_m = NULL;
                    if (gnum > 0) {
                        for (int ci = 0; ci < rc->doc->smask_cache_len; ci++) {
                            pgb_smask_cache_entry *se = &rc->doc->smask_cache[ci];
                            if (se->obj_num == gnum && se->w == W && se->h == H &&
                                se->is_lum == is_lum && render_mat_eq(se->ctm, st->ctm) &&
                                se->bc_len == bc_len && se->has_tr == has_tr &&
                                (!has_tr || (se->tr_obj_num == tr_obj_num && se->tr_hash == tr_hash))) {
                                bool bc_eq = true;
                                for (int bi = 0; bi < bc_len; bi++) {
                                    if (fabs(se->bc[bi] - bc[bi]) > 1e-6) { bc_eq = false; break; }
                                }
                                if (bc_eq) { cached_m = se->mask; break; }
                            }
                        }
                    }
                    mask_ref_release(st->smask_ref);
                    st->smask_ref = NULL;
                    st->smask = NULL;
                    if (cached_m) {
                        st->smask = cached_m;
                    } else {
                        /* Determine clear color for mask surface from /BC in /G's /Group /CS */
                        uint32_t mbg = 0x00000000u;
                        if (is_lum) {
                            float br = 0.0f, bg = 0.0f, bb = 0.0f;
                            if (bc_len > 0) {
                                bool grpo = false;
                                pgb_obj *ggrp = pgb_resolve(rc->doc, pgb_dict_get(gform, "Group"), &grpo);
                                pgb_obj *gcs = (ggrp && ggrp->type == PGB_OBJ_DICT) ? pgb_dict_get(ggrp, "CS") : NULL;
                                if (!gcs || !eval_cs_obj_rgb(rc->doc, rc->resources, gcs, bc, bc_len, &br, &bg, &bb)) {
                                    if (bc_len == 1) {
                                        br = bg = bb = (float)pgb_clampd(bc[0], 0.0, 1.0);
                                    } else if (bc_len >= 4) {
                                        float rgb[3];
                                        pgb_icc_cmyk(NULL, bc, rgb);
                                        br = rgb[0]; bg = rgb[1]; bb = rgb[2];
                                    } else if (bc_len >= 3) {
                                        br = (float)pgb_clampd(bc[0], 0.0, 1.0);
                                        bg = (float)pgb_clampd(bc[1], 0.0, 1.0);
                                        bb = (float)pgb_clampd(bc[2], 0.0, 1.0);
                                    }
                                }
                                if (grpo) pgb_obj_free(ggrp);
                            }
                            mbg = ((uint32_t)pgb_f2u8(br) << 24) |
                                  ((uint32_t)pgb_f2u8(bg) << 16) |
                                  ((uint32_t)pgb_f2u8(bb) << 8)  | 0xFFu;
                        }
                        bool can_cache = (gnum > 0 && rc->doc->smask_cache_len < PGB_SMASK_CACHE_MAX);
                        pgb_mask_ref *mref = can_cache ? NULL : mask_ref_alloc(npx);
                        uint8_t *mbuf = can_cache ? (uint8_t *)malloc(npx) : (mref ? mref->data : NULL);
                        if (mbuf) {
                            uint8_t bg_mv = is_lum
                                ? (uint8_t)((77u * ((mbg >> 24) & 0xFFu) + 151u * ((mbg >> 16) & 0xFFu) + 28u * ((mbg >> 8) & 0xFFu) + 128u) >> 8)
                                : (uint8_t)(mbg & 0xFFu);
                            if (has_tr) bg_mv = tr_lut[bg_mv];

                            /* Bound /SMask /G rendering to its projected device /BBox (avoids 64 MB surface on small masks) */
                            double sbb[4];
                            pgb_mat sfmat;
                            parse_form_bbox_matrix(rc->doc, gform, sbb, &sfmat);
                            pgb_mat sfull = pgb_mat_mul(sfmat, st->ctm);
                            double sminx = 1e30, sminy = 1e30, smaxx = -1e30, smaxy = -1e30;
                            bool sfin = true;
                            for (int ci = 0; ci < 4; ci++) {
                                double dx, dy;
                                pgb_mat_apply(sfull, (ci & 1) ? sbb[2] : sbb[0], (ci & 2) ? sbb[3] : sbb[1], &dx, &dy);
                                if (!isfinite(dx) || !isfinite(dy)) { sfin = false; break; }
                                if (dx < sminx) sminx = dx;
                                if (dx > smaxx) smaxx = dx;
                                if (dy < sminy) sminy = dy;
                                if (dy > smaxy) smaxy = dy;
                            }
                            int gx0 = 0, gy0 = 0, gx1 = W, gy1 = H;
                            if (sfin && sminx <= smaxx && sminy <= smaxy) {
                                gx0 = (int)pgb_clampd(floor(sminx) - 1.0, 0.0, (double)W);
                                gy0 = (int)pgb_clampd(floor(sminy) - 1.0, 0.0, (double)H);
                                gx1 = (int)pgb_clampd(ceil(smaxx) + 1.0, 0.0, (double)W);
                                gy1 = (int)pgb_clampd(ceil(smaxy) + 1.0, 0.0, (double)H);
                            }
                            int gw = gx1 - gx0, gh = gy1 - gy0;
                            if (gw <= 0 || gh <= 0) {
                                memset(mbuf, bg_mv, npx);
                            } else {
                                if (gx0 > 0 || gy0 > 0 || gx1 < W || gy1 < H) memset(mbuf, bg_mv, npx);
                                pgb_surface msurf = pgb_surface_create(gw, gh, mbg);
                                if (msurf.rgba) {
                                    pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)gx0, -(double)gy0 };
                                    pgb_mat sm_ctm = (gx0 == 0 && gy0 == 0) ? st->ctm : pgb_mat_mul(st->ctm, shift);
                                    /* Per ISO §11.6.5.2, /G is ALWAYS rendered as an isolated group! */
                                    const int open_was = rc->doc->n_forms_open;
                                    if (form_opens(rc->doc, gnum)) {
                                        render_form_xobject_ex(rc->doc, gnum, gform, sm_ctm, &msurf, NULL,
                                                               1.0, PGB_BM_NORMAL, NULL, rc->nthreads,
                                                               rc->depth + 1, true, NULL);
                                    }
                                    rc->doc->n_forms_open = open_was;
                                    smask_extract_ctx ectx = { msurf.rgba, mbuf, W, gx0, gy0, gw, gh, is_lum, has_tr, tr_lut };
                                    int nb = (gh + 31) / 32;
                                    pgb_parallel_for_work(nb, rc->nthreads, (uint64_t)gw * (uint64_t)gh * 2u, smask_extract_task, &ectx);
                                    pgb_surface_free(&msurf);
                                } else {
                                    memset(mbuf, bg_mv, npx);
                                }
                            }
                            /* The masks inside this one may have taken the last places */
                            if (can_cache && rc->doc->smask_cache_len >= PGB_SMASK_CACHE_MAX) {
                                can_cache = false;
                                mref = mask_ref_alloc(npx);
                                if (mref) memcpy(mref->data, mbuf, npx);
                                free(mbuf);
                            }
                            if (can_cache) {
                                pgb_smask_cache_entry *se = &rc->doc->smask_cache[rc->doc->smask_cache_len++];
                                memset(se, 0, sizeof(*se));
                                se->obj_num = gnum;
                                se->w = W; se->h = H;
                                se->is_lum = is_lum;
                                se->ctm = st->ctm;
                                for (int bi = 0; bi < 4; bi++) se->bc[bi] = bc[bi];
                                se->bc_len = bc_len;
                                se->has_tr = has_tr;
                                se->tr_obj_num = tr_obj_num;
                                se->tr_hash = tr_hash;
                                se->mask = mbuf;
                                st->smask = mbuf;
                                st->smask_ref = NULL;
                            } else {
                                st->smask_ref = mref;
                                st->smask = mref ? mref->data : NULL;
                            }
                        }
                    }
                }
                if (gr_owned) pgb_obj_free(gform);
            }
            if (sm_owned) pgb_obj_free(sm);
        }
        if (!touched && !pgb_dict_get(gs, "D") && !pgb_dict_get(gs, "Font")) {
            cache_neutral_gs_name(rc, gs_name);
        }
        if (rc->as_shape) {
            mask_ref_release(st->smask_ref);
            st->smask_ref = NULL;
            st->smask = NULL;
            st->ca = st->CA = 1.0f;
            st->bm = PGB_BM_NORMAL;
        }
    }
    if (g_owned) pgb_obj_free(gs);
    if (gd_owned) pgb_obj_free(gsd);
}

/* ============================================================================
 * Projected-Size Form XObject Cache (Theorem 9 Minimax Reuse + (F, A, R) Groups)
 * ============================================================================ */
#define PGB_GROUP_OVERSAMPLE 2
#define PGB_TURNED_OVERSAMPLE 3 /* where no pixel of the texture falls right on one of the page */

static int quantize_res_bucket(double px, int max_dim, int fine) {
    int target = pgb_iceil(px * (fine > 1 ? (double)fine : 1.05));
    max_dim *= fine;
    if (target >= max_dim) return max_dim;
    /* 64, 96, 128, 192, 256... so that uses of similar size share one texture */
    int size = 64;
    while (size < target) size = (size & (size - 1)) == 0 ? size / 2 * 3 : size / 3 * 4;
    return size < max_dim ? size : max_dim;
}

static void parse_form_bbox_matrix(pgb_doc *doc, const pgb_obj *form_obj, double bbox[4], pgb_mat *fmat) {
    static const double none[4] = { 0.0, 0.0, 1000.0, 1000.0 };
    if (pgb_dict_nums(doc, form_obj, "BBox", bbox, 4) != 4) memcpy(bbox, none, sizeof(none));
    for (int i = 0; i < 2; i++) {
        if (bbox[i] > bbox[i + 2]) { double t = bbox[i]; bbox[i] = bbox[i + 2]; bbox[i + 2] = t; }
    }
    *fmat = pgb_mat_ident();
    pgb_dict_mat(doc, form_obj, "Matrix", fmat);
}

static pgb_tex_cache_entry *find_tex_cache_entry(pgb_doc *doc, int form_obj_num, int cw, int ch, uint64_t look,
                                                 bool require_same_page) {
    if (form_obj_num <= 0) return NULL;
    for (int i = 0; i < doc->tex_cache_len; i++) {
        pgb_tex_cache_entry *e = &doc->tex_cache[i];
        if (e->obj_num == form_obj_num && !e->is_mesh && e->w == cw && e->h == ch && e->look == look &&
            (!require_same_page || e->page_seq == doc->page_seq)) {
            return e;
        }
    }
    return NULL;
}

/* Whether the textures kept, all of them together, leave room for this one: 512 MiB */
static bool group_texture_fits(const pgb_doc *doc, int w, int h) {
    uint64_t held = (uint64_t)w * (uint64_t)h;
    for (int i = 0; i < doc->tex_cache_len; i++) {
        const pgb_tex_cache_entry *e = &doc->tex_cache[i];
        if (e->obj_num > 0 && (e->rgba || e->rgba16)) {
            uint64_t mult = (e->rgba ? 1ULL : 0ULL) + (e->rgba16 ? 2ULL : 0ULL);
            held += (uint64_t)e->w * (uint64_t)e->h * mult;
        }
    }
    return held <= 128ULL * 1024 * 1024;
}

/* Free cached textures from earlier pages in-place so earlier pages never shrink or disable buffers on this page. */
static void evict_old_tex_cache(pgb_doc *doc, int need_w, int need_h, bool need_slot) {
    while ((!group_texture_fits(doc, need_w, need_h) || (need_slot && doc->tex_cache_len >= PGB_TEX_CACHE_MAX))) {
        int victim = -1;
        uint32_t oldest = UINT32_MAX;
        for (int i = 0; i < doc->tex_cache_len; i++) {
            pgb_tex_cache_entry *e = &doc->tex_cache[i];
            if (e->obj_num > 0 && e->page_seq != doc->page_seq && e->page_seq < oldest) {
                oldest = e->page_seq;
                victim = i;
            }
        }
        if (victim < 0) break;
        pgb_tex_cache_entry *e = &doc->tex_cache[victim];
        free(e->rgba);
        free(e->rgba16);
        free(e->drawn);
        memset(e, 0, sizeof(*e));
        if (need_slot) break;
    }
}

static pgb_tex_cache_entry *alloc_tex_cache_slot(pgb_doc *doc) {
    for (int i = 0; i < doc->tex_cache_len; i++) {
        if (doc->tex_cache[i].obj_num == 0 && !doc->tex_cache[i].is_mesh) return &doc->tex_cache[i];
    }
    if (doc->tex_cache_len < PGB_TEX_CACHE_MAX) return &doc->tex_cache[doc->tex_cache_len++];
    evict_old_tex_cache(doc, 0, 0, true);
    for (int i = 0; i < doc->tex_cache_len; i++) {
        if (doc->tex_cache[i].obj_num == 0 && !doc->tex_cache[i].is_mesh) return &doc->tex_cache[i];
    }
    return NULL;
}

/* Neither upright nor by right angles */
static bool mat_turns(pgb_mat m) {
    const double a = fabs(m.a), b = fabs(m.b), c = fabs(m.c), d = fabs(m.d);
    return fmin(a, b) > 1e-3 * fmax(a, b) || fmin(c, d) > 1e-3 * fmax(c, d);
}

/* Size of the texture for a group that measures proj_w x proj_h on its destination. Groups are drawn finer than the
 * page, once: what they nest already lands on a fine surface. A group that cannot be kept is drawn again wherever it
 * appears, and nested ones multiply, so when room runs out the texture gets smaller instead. */
static void fine_texture_size(double proj_w, double proj_h, int max_dim, int fine, int *w, int *h) {
    *w = quantize_res_bucket(proj_w, max_dim, fine);
    *h = quantize_res_bucket(proj_h, max_dim, fine);
    while (fine > 1 && (uint64_t)*w * (uint64_t)*h > 8000000ULL) {
        fine--;
        *w = quantize_res_bucket(proj_w, max_dim, fine);
        *h = quantize_res_bucket(proj_h, max_dim, fine);
    }
}

static void pick_group_texture_size(pgb_doc *doc, int obj_num, double proj_w, double proj_h, int max_dim, bool turned, uint64_t look,
                                    int *w, int *h) {
    fine_texture_size(proj_w, proj_h, max_dim, doc->tex_nesting > 0 ? 1 : turned ? PGB_TURNED_OVERSAMPLE : PGB_GROUP_OVERSAMPLE, w, h);
    while (*w > 64 && *h > 64) {
        const pgb_tex_cache_entry *e = find_tex_cache_entry(doc, obj_num, *w, *h, look, false);
        if ((e && (e->rgba || e->rgba16)) || group_texture_fits(doc, *w, *h)) break;
        evict_old_tex_cache(doc, *w, *h, false);
        if (group_texture_fits(doc, *w, *h)) break;
        *w /= 2;
        *h /= 2;
    }
}

/* Any name but those of the device spaces */
static bool names_resources(const uint8_t *code, size_t len) {
    for (const uint8_t *p = code, *end = code + len; p < end && (p = (const uint8_t *)memchr(p, '/', (size_t)(end - p))); p++) {
        if (end - p < 11 || memcmp(p, "/Device", 7) != 0) return true;
    }
    return false;
}

static pgb_obj *form_resources(pgb_doc *doc, const pgb_obj *obj, bool *owned);

/* The resources that a form may use: those of its page only if its content names any. A long one is not read to know it: with an empty
 * dictionary it has said that it uses none */
static pgb_obj *form_resources_named(pgb_doc *doc, const pgb_obj *obj, bool *owned) {
    pgb_obj *const res = form_resources(doc, obj, owned);
    if (!res || res != doc->page_res || obj->type != PGB_OBJ_STREAM) return res;
    if (content_is_long(obj)) return pgb_dict_get(obj, "Resources") ? NULL : res;
    const int num = obj->u.stm.obj_num;
    const unsigned slot = (unsigned)num % (sizeof(doc->names_memo) / sizeof(doc->names_memo[0]));
    if (num > 0 && doc->names_memo[slot].num == num) return doc->names_memo[slot].names ? res : NULL;
    uint8_t *code = NULL;
    size_t len = 0;
    const bool names = pgb_decode_stream(doc, obj, 1, &code, &len) != 0 || names_resources(code, len);
    free(code);
    if (num > 0) {
        doc->names_memo[slot].num = num;
        doc->names_memo[slot].names = names;
    }
    return names ? res : NULL;
}

/* Does it draw other transparency groups? What they paint is resampled to the pixels of this one */
static bool form_nests_groups(pgb_doc *doc, const pgb_obj *form_obj) {
    bool ro = false, xo = false, found = false;
    pgb_obj *res = form_resources_named(doc, form_obj, &ro);
    pgb_obj *xod = res && res->type == PGB_OBJ_DICT ? pgb_resolve(doc, pgb_dict_get(res, "XObject"), &xo) : NULL;
    if (xod && xod->type == PGB_OBJ_DICT) {
        for (size_t i = 0; i < xod->u.dict.len && i < 64 && !found; i++) {
            bool co = false;
            pgb_obj *child = pgb_resolve(doc, xod->u.dict.items[i].val, &co);
            found = child && child->type == PGB_OBJ_STREAM && pgb_dict_get(child, "Group") != NULL;
            const pgb_obj *st = found ? pgb_dict_val(doc, child, "Subtype") : NULL;
            found = st && st->type == PGB_OBJ_NAME && strcmp(st->u.name, "Form") == 0;
            if (co) pgb_obj_free(child);
        }
    }
    if (xo) pgb_obj_free(xod);
    if (ro) pgb_obj_free(res);
    return found;
}

/* A form or pattern without /Resources, or with none in them, uses those of its page (§7.8.3) */
static pgb_obj *form_resources(pgb_doc *doc, const pgb_obj *obj, bool *owned) {
    *owned = false;
    pgb_obj *res = pgb_resolve_kept(doc, pgb_dict_get(obj, "Resources"), owned);
    if (res && res->type == PGB_OBJ_DICT && res->u.dict.len > 0) return res;
    if (*owned) pgb_obj_free(res);
    *owned = false;
    return (pgb_obj *)(uintptr_t)doc->page_res;
}

static bool extgstate_dict_has_non_normal_bm(pgb_doc *doc, const pgb_obj *res) {
    bool go = false;
    pgb_obj *gsd = pgb_resolve(doc, pgb_dict_get(res, "ExtGState"), &go);
    bool uses_bm = false;
    if (gsd && gsd->type == PGB_OBJ_DICT) {
        for (size_t i = 0; i < gsd->u.dict.len; i++) {
            bool evo = false;
            pgb_obj *gs = pgb_resolve(doc, gsd->u.dict.items[i].val, &evo);
            if (gs && gs->type == PGB_OBJ_DICT) {
                pgb_obj *bm = pgb_dict_val(doc, gs, "BM");
                const char *const bn = blend_mode_name(doc, bm);
                if ((bm && bm->type == PGB_OBJ_REF) || (bn && strcmp(bn, "Normal") != 0 && strcmp(bn, "Compatible") != 0)) uses_bm = true;
            }
            if (evo) pgb_obj_free(gs);
            if (uses_bm) break;
        }
    }
    if (go) pgb_obj_free(gsd);
    return uses_bm;
}

static bool extgstate_dict_has_transparency(pgb_doc *doc, const pgb_obj *res) {
    if (!res || res->type != PGB_OBJ_DICT) return false;
    bool go = false;
    pgb_obj *gsd = pgb_resolve(doc, pgb_dict_get(res, "ExtGState"), &go);
    bool has_tr = false;
    if (gsd && gsd->type == PGB_OBJ_DICT) {
        for (size_t i = 0; i < gsd->u.dict.len && !has_tr; i++) {
            bool evo = false;
            pgb_obj *gs = pgb_resolve(doc, gsd->u.dict.items[i].val, &evo);
            if (gs && gs->type == PGB_OBJ_DICT) {
                double v = 1.0;
                if (pgb_obj_as_num(pgb_dict_val(doc, gs, "ca"), &v) && v < 0.999) has_tr = true;
                v = 1.0;
                if (!has_tr && pgb_obj_as_num(pgb_dict_val(doc, gs, "CA"), &v) && v < 0.999) has_tr = true;
                if (!has_tr) {
                    pgb_obj *bm = pgb_dict_val(doc, gs, "BM");
                    const char *bn = blend_mode_name(doc, bm);
                    if ((bm && bm->type == PGB_OBJ_REF) || (bn && strcmp(bn, "Normal") != 0 && strcmp(bn, "Compatible") != 0))
                        has_tr = true;
                }
                if (!has_tr) {
                    pgb_obj *sm = pgb_dict_val(doc, gs, "SMask");
                    if (sm && !(sm->type == PGB_OBJ_NAME && strcmp(sm->u.name, "None") == 0))
                        has_tr = true;
                }
            }
            if (evo) pgb_obj_free(gs);
        }
    }
    if (go) pgb_obj_free(gsd);
    return has_tr;
}

/* Exact ISO 32000-1 §11.4.4 backdrop-dependency check for non-knockout (/K false), non-isolated (/I false) groups:
 * By Porter-Duff associativity of Normal blend mode, a /K=false /I=false group produces identical (C_g, alpha_g)
 * to an isolated group UNLESS some elementary object or non-isolated child group in its transitive closure uses
 * a non-Normal /BM or knockout /K=true! Memoized by visited obj_num so Form DAGs are O(V).
 * `deep`: also in Type 3 glyphs and shading patterns */
static bool form_may_use_backdrop_rec(pgb_doc *doc, const pgb_obj *form_obj,
                                      int *visited, int *n_vis, int depth, bool deep) {
    if (depth > 24) return true;
    bool ro = false;
    pgb_obj *res = form_resources_named(doc, form_obj, &ro);
    if (!res || res->type != PGB_OBJ_DICT) {
        if (ro) pgb_obj_free(res);
        return false;
    }
    if (extgstate_dict_has_non_normal_bm(doc, res)) {
        if (ro) pgb_obj_free(res);
        return true;
    }
    /* Check Tiling Patterns in /Pattern (could contain non-Normal /BM in their own /Resources) */
    bool po = false;
    pgb_obj *pats = pgb_resolve(doc, pgb_dict_get(res, "Pattern"), &po);
    if (pats && pats->type == PGB_OBJ_DICT) {
        for (size_t i = 0; i < pats->u.dict.len; i++) {
            bool pto = false;
            pgb_obj *pat = pgb_resolve(doc, pats->u.dict.items[i].val, &pto);
            bool pat_bm = false;
            if (pat && pat->type == PGB_OBJ_STREAM) {
                int64_t ptype = 0;
                pgb_obj_as_int(pgb_dict_val(doc, pat, "PatternType"), &ptype);
                if (ptype == 1) {
                    pat_bm = form_may_use_backdrop_rec(doc, pat, visited, n_vis, depth + 1, deep);
                }
            } else if (deep && pat && pat->type == PGB_OBJ_DICT) {
                bool gso = false;
                pgb_obj *gs = pgb_resolve(doc, pgb_dict_get(pat, "ExtGState"), &gso);
                const char *const bn = gs && gs->type == PGB_OBJ_DICT ? blend_mode_name(doc, pgb_dict_val(doc, gs, "BM")) : NULL;
                pat_bm = bn && strcmp(bn, "Normal") != 0 && strcmp(bn, "Compatible") != 0;
                if (gso) pgb_obj_free(gs);
            }
            if (pto) pgb_obj_free(pat);
            if (pat_bm) {
                if (po) pgb_obj_free(pats);
                if (ro) pgb_obj_free(res);
                return true;
            }
        }
    }
    if (po) pgb_obj_free(pats);

    if (deep) {
        bool fo = false, uses = false;
        pgb_obj *fonts = pgb_resolve(doc, pgb_dict_get(res, "Font"), &fo);
        for (size_t i = 0; fonts && fonts->type == PGB_OBJ_DICT && i < fonts->u.dict.len && !uses; i++) {
            bool o = false;
            pgb_obj *f = pgb_resolve(doc, fonts->u.dict.items[i].val, &o);
            const pgb_obj *st = f && f->type == PGB_OBJ_DICT ? pgb_dict_val(doc, f, "Subtype") : NULL;
            if (st && st->type == PGB_OBJ_NAME && strcmp(st->u.name, "Type3") == 0)
                uses = form_may_use_backdrop_rec(doc, f, visited, n_vis, depth + 1, deep);
            if (o) pgb_obj_free(f);
        }
        if (fo) pgb_obj_free(fonts);
        if (uses) {
            if (ro) pgb_obj_free(res);
            return true;
        }
    }

    /* Recursively inspect only non-isolated child Form XObjects (Images & /I true groups ignore parent backdrop) */
    bool xo_o = false;
    pgb_obj *xod = pgb_resolve(doc, pgb_dict_get(res, "XObject"), &xo_o);
    bool uses = false;
    if (xod && xod->type == PGB_OBJ_DICT) {
        for (size_t i = 0; i < xod->u.dict.len; i++) {
            pgb_obj *xref = xod->u.dict.items[i].val;
            int xnum = (xref && xref->type == PGB_OBJ_REF) ? xref->u.ref.num : 0;
            if (xnum > 0) {
                bool seen = false;
                for (int vi = 0; vi < *n_vis; vi++) {
                    if (visited[vi] == xnum) { seen = true; break; }
                }
                if (seen) continue;
            }
            bool co = false;
            pgb_obj *child = pgb_resolve(doc, xref, &co);
            if (child && child->type == PGB_OBJ_STREAM) {
                pgb_obj *st = pgb_dict_val(doc, child, "Subtype");
                if (st && st->type == PGB_OBJ_NAME && strcmp(st->u.name, "Form") == 0) {
                    bool child_iso = false, child_ko = false;
                    bool cgo = false;
                    pgb_obj *cgrp = pgb_resolve(doc, pgb_dict_get(child, "Group"), &cgo);
                    if (cgrp && cgrp->type == PGB_OBJ_DICT) {
                        pgb_obj *io = pgb_dict_val(doc, cgrp, "I");
                        if (io && io->type == PGB_OBJ_BOOL) child_iso = io->u.b;
                        pgb_obj *ko = pgb_dict_val(doc, cgrp, "K");
                        if (ko && ko->type == PGB_OBJ_BOOL) child_ko = ko->u.b;
                    }
                    if (cgo) pgb_obj_free(cgrp);

                    if (child_ko) {
                        uses = true;
                    } else if (!child_iso) {
                        if (xnum > 0) {
                            if (*n_vis < 64) {
                                visited[(*n_vis)++] = xnum;
                            } else {
                                uses = true;
                            }
                        }
                        if (!uses && form_may_use_backdrop_rec(doc, child, visited, n_vis, depth + 1, deep)) {
                            uses = true;
                        }
                    }
                }
            }
            if (co) pgb_obj_free(child);
            if (uses) break;
        }
    }
    if (xo_o) pgb_obj_free(xod);
    if (ro) pgb_obj_free(res);
    return uses;
}

#include "pgb_reach.inc"
static bool form_may_use_backdrop(pgb_doc *doc, const pgb_obj *form_obj) {
    int visited[64];
    int n_vis = 0;
    const int num = form_obj->type == PGB_OBJ_STREAM ? form_obj->u.stm.obj_num : 0;
    const unsigned slot = (unsigned)num % (sizeof(doc->backdrop_memo) / sizeof(doc->backdrop_memo[0]));
    if (num > 0 && doc->backdrop_memo[slot].num == num && doc->backdrop_memo[slot].page_seq == doc->page_seq) return doc->backdrop_memo[slot].uses;
    const int query=reach_try(doc,form_obj,num);
    const bool uses = query<0 ? form_may_use_backdrop_rec(doc, form_obj, visited, &n_vis, 0, false) : query!=0;
    if (num > 0) {
        doc->backdrop_memo[slot].num = num;
        doc->backdrop_memo[slot].page_seq = doc->page_seq;
        doc->backdrop_memo[slot].uses = uses;
    }
    return uses;
}

static inline void clear_cached_font(render_ctx *rc) {
    if (rc->cached_font_owned && rc->cached_font_obj) {
        pgb_obj_free(rc->cached_font_obj);
    }
    if (rc->cached_fdict_owned && rc->cached_fdict_obj) {
        pgb_obj_free(rc->cached_fdict_obj);
    }
    rc->cached_fdict_res = NULL;
    rc->cached_fdict_obj = NULL;
    rc->cached_fdict_owned = false;
    rc->cached_font_name[0] = '\0';
    rc->cached_font_obj = NULL;
    rc->cached_font_owned = false;
    rc->cached_font_is_t3 = false;
}

/* A name that is not among the resources: the text still has to be legible, so Helvetica takes its place */
static pgb_obj *missing_font(pgb_obj *dict, pgb_kv items[2], pgb_obj *type, pgb_obj *name) {
    memset(dict, 0, sizeof(*dict));
    memset(type, 0, sizeof(*type));
    memset(name, 0, sizeof(*name));
    type->type = name->type = PGB_OBJ_NAME;
    type->u.name = (char *)"Type1";
    name->u.name = (char *)"Helvetica";
    items[0].key = (char *)"Subtype"; items[0].val = type;
    items[1].key = (char *)"BaseFont"; items[1].val = name;
    dict->type = PGB_OBJ_DICT;
    dict->u.dict.items = items;
    dict->u.dict.len = 2;
    return dict;
}

/* A font that the current resources lack: those of the page and then of the nodes above it may have it */
static pgb_obj *font_from_above(pgb_doc *doc, const char *name, bool *owned) {
    pgb_obj *node = NULL, *found = NULL;
    for (int depth = 0; depth < 64 && !found; depth++) {
        const pgb_obj *res = depth == 0 ? doc->page_res : node ? pgb_dict_get(node, "Resources") : NULL;
        bool ro = false, fo = false;
        pgb_obj *rd = pgb_resolve(doc, (pgb_obj *)(uintptr_t)res, &ro);
        pgb_obj *fonts = rd && rd->type == PGB_OBJ_DICT ? pgb_resolve(doc, pgb_dict_get(rd, "Font"), &fo) : NULL;
        pgb_obj *f = fonts && fonts->type == PGB_OBJ_DICT ? pgb_dict_get(fonts, name) : NULL;
        if (f && f->type == PGB_OBJ_REF) found = pgb_resolve_kept(doc, f, owned);
        if (fo) pgb_obj_free(fonts);
        if (ro) pgb_obj_free(rd);
        pgb_obj *up = depth == 0 ? NULL : pgb_dict_get(node, "Parent");
        pgb_obj *next = depth == 0 ? pgb_load_obj(doc, doc->page_obj_num)
                                   : up && up->type == PGB_OBJ_REF ? pgb_load_obj(doc, up->u.ref.num) : NULL;
        pgb_obj_free(node);
        node = next;
        if (!node || node->type != PGB_OBJ_DICT) break;
    }
    pgb_obj_free(node);
    return found;
}

static pgb_obj *resolve_cached_font(render_ctx *rc, bool *out_is_t3) {
    if (!rc->resources || !rc->font_name[0]) {
        if (out_is_t3) *out_is_t3 = false;
        return NULL;
    }
    if (rc->cached_fdict_res == rc->resources &&
        strcmp(rc->cached_font_name, rc->font_name) == 0) {
        if (out_is_t3) *out_is_t3 = rc->cached_font_is_t3;
        return rc->cached_font_obj;
    }
    if (rc->cached_fdict_res != rc->resources) {
        clear_cached_font(rc);
        bool fd_o = false;
        pgb_obj *fdict = pgb_resolve(rc->doc, pgb_dict_get(rc->resources, "Font"), &fd_o);
        rc->cached_fdict_res = rc->resources;
        rc->cached_fdict_obj = (fdict && fdict->type == PGB_OBJ_DICT) ? fdict : NULL;
        rc->cached_fdict_owned = fd_o && (rc->cached_fdict_obj != NULL);
        if (fd_o && !rc->cached_fdict_obj) pgb_obj_free(fdict);
    } else if (rc->cached_font_owned && rc->cached_font_obj) {
        pgb_obj_free(rc->cached_font_obj);
        rc->cached_font_obj = NULL;
        rc->cached_font_owned = false;
    }
    rc->cached_font_obj = NULL;
    rc->cached_font_owned = false;
    rc->cached_font_is_t3 = false;
    snprintf(rc->cached_font_name, sizeof(rc->cached_font_name), "%s", rc->font_name);
    pgb_obj by_number = { .type = PGB_OBJ_REF };
    bool numbered = rc->font_name[0] == FONT_BY_NUMBER;
    if (numbered) by_number.u.ref.num = atoi(rc->font_name + 1);
    if (rc->cached_fdict_obj || numbered || rc->doc->page_res) {
        bool f_o = false;
        pgb_obj *fo = pgb_resolve_kept(rc->doc, numbered ? &by_number : pgb_dict_get(rc->cached_fdict_obj, rc->font_name), &f_o);
        if (!fo && !numbered) fo = font_from_above(rc->doc, rc->font_name, &f_o);
        rc->cached_font_obj = fo;
        rc->cached_font_owned = f_o;
        if (fo && fo->type == PGB_OBJ_DICT) {
            pgb_obj *sub = pgb_dict_val(rc->doc, fo, "Subtype");
            if (sub && sub->type == PGB_OBJ_NAME && strcmp(sub->u.name, "Type3") == 0) {
                rc->cached_font_is_t3 = true;
            }
        }
    }
    if (out_is_t3) *out_is_t3 = rc->cached_font_is_t3;
    return rc->cached_font_obj;
}

/* Squared scale of text space on the device along its larger axis. /Tz and /Tm may split one size in any way, and
 * may stretch it: one axis alone says nothing */
static inline double text_scale2(pgb_mat tm, pgb_mat ctm, double tz) {
    double xa = tm.a * ctm.a + tm.b * ctm.c, xb = tm.a * ctm.b + tm.b * ctm.d;
    double ya = tm.c * ctm.a + tm.d * ctm.c, yb = tm.c * ctm.b + tm.d * ctm.d;
    double h = tz * 0.01, x2 = h * h * (xa * xa + xb * xb), y2 = ya * ya + yb * yb;
    return x2 > y2 ? x2 : y2;
}

/* Whether all the letters of a Type 3 font are the same drawing. It says nothing to who looks at it: programs that read
 * scanned pages put such a font under them, invisible, so that their text can be found */
static bool type3_says_nothing(pgb_doc *doc, const pgb_obj *font) {
    const pgb_obj *const enc = pgb_dict_val(doc, font, "Encoding");
    const pgb_obj *const diff = enc && enc->type == PGB_OBJ_DICT ? pgb_dict_val(doc, enc, "Differences") : NULL;
    const char *one = NULL;
    int letters = 0;
    for (size_t i = 0; diff && diff->type == PGB_OBJ_ARRAY && i < diff->u.arr.len; i++) {
        const pgb_obj *const o = pgb_val(doc, diff->u.arr.items[i]);
        if (!o || o->type != PGB_OBJ_NAME) continue;
        if (one && strcmp(one, o->u.name) != 0) return false;
        one = o->u.name;
        letters++;
    }
    return letters > 1;
}

/* Text under a third of a pixel both ways is not drawn. In a Type 3 font it is /FontMatrix that sets the scale, so
 * its size alone says nothing */
static bool text_is_tiny(render_ctx *rc) {
    const gs_state *g = &rc->stk[rc->sp];
    double px2 = rc->font_size * rc->font_size * text_scale2(rc->tm, g->ctm, g->tz);
    if (!(px2 < 0.1225)) return false;
    bool t3 = false;
    if (px2 > 0.0) resolve_cached_font(rc, &t3);
    return !t3;
}

/* Tf. A name too long to keep is replaced by the number of its object */
static void select_font(render_ctx *rc) {
    size_t n = strlen(rc->last_name);
    if (n < sizeof(rc->font_name)) {
        memcpy(rc->font_name, rc->last_name, n + 1);
        return;
    }
    memcpy(rc->font_name, rc->last_name, sizeof(rc->font_name) - 1);
    rc->font_name[sizeof(rc->font_name) - 1] = '\0';
    bool fo = false;
    pgb_obj *fonts = rc->resources ? pgb_resolve(rc->doc, pgb_dict_get(rc->resources, "Font"), &fo) : NULL;
    pgb_obj *f = fonts && fonts->type == PGB_OBJ_DICT ? pgb_dict_get(fonts, rc->last_name) : NULL;
    if (f && f->type == PGB_OBJ_REF) snprintf(rc->font_name, sizeof(rc->font_name), "%c%d", FONT_BY_NUMBER, f->u.ref.num);
    if (fo) pgb_obj_free(fonts);
}

static bool resources_have_type3(render_ctx *rc) {
    bool fo = false, found = false;
    pgb_obj *fonts = rc->resources ? pgb_resolve(rc->doc, pgb_dict_get(rc->resources, "Font"), &fo) : NULL;
    for (size_t i = 0; fonts && fonts->type == PGB_OBJ_DICT && i < fonts->u.dict.len && !found; i++) {
        bool o = false;
        pgb_obj *f = pgb_resolve(rc->doc, fonts->u.dict.items[i].val, &o);
        pgb_obj *st = f && f->type == PGB_OBJ_DICT ? pgb_dict_get(f, "Subtype") : NULL;
        found = st && st->type == PGB_OBJ_NAME && strcmp(st->u.name, "Type3") == 0;
        if (o) pgb_obj_free(f);
    }
    if (fo) pgb_obj_free(fonts);
    return found;
}

/* What a form takes from whoever draws it (§8.10.1): all but blending, opacity and mask, which apply to it as a whole
 * when it is drawn apart (§11.6.6). `to`: the space of the form in what it is drawn on, `was` on the surface of `from` */
static inline void commit_clip_path_cow(render_ctx *rc, const pgb_path *cpath, pgb_mat ctm, bool eo, bool check_rect);

/* The clip that a form begins with: what its /BBox leaves of the one its surface has */
static void cut_form_box(render_ctx *sub, const double bbox[4], pgb_mat m) {
    pgb_path box;
    pgb_path_init(&box);
    pgb_path_rect(&box, bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]);
    commit_clip_path_cow(sub, &box, m, false, true);
    pgb_path_free(&box);
}

/* Whether the box is turned, so that the pixels of the surface it needs have more than it */
static bool box_is_turned(pgb_mat m) {
    return !(fabs(m.b) < 1e-6 && fabs(m.c) < 1e-6) && !(fabs(m.a) < 1e-6 && fabs(m.d) < 1e-6);
}

/* Takes from a finished group what is out of its box. If there is nothing, its marks end where the box does: their edge
 * already is that of the box, and cutting it again would thin it */
static void group_plane_cut(pgb_group_plane *gp, const double bbox[4], pgb_mat m) {
    uint8_t *const in = (uint8_t *)malloc((size_t)gp->w * (size_t)gp->h);
    if (!in) return;
    pgb_path box;
    pgb_path_init(&box);
    pgb_path_rect(&box, bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]);
    pgb_raster_clip_mask(&box, m, false, gp->w, gp->h, in, false);
    pgb_path_free(&box);
    bool beyond = false;
    for (int pass = 0; pass < 1 + beyond; pass++) {
        for (int y = 0; y < gp->h; y++) {
            for (int x = gp->row[y][0]; x < gp->row[y][1]; x++) {
                const size_t i = (size_t)y * (size_t)gp->w + (size_t)x;
                float *const px = gp->px + i * 4u;
                if (pass == 0) {
                    beyond |= in[i] == 0 && (px[3] > 0.0f || (gp->F && gp->F[i] > 0.0f));
                } else if (in[i] != 255) {
                    const float c = (float)in[i] * (1.0f / 255.0f);
                    for (int k = 0; k < 4; k++) px[k] *= c;
                    if (gp->F) gp->F[i] *= c;
                }
            }
        }
    }
    free(in);
}

static void form_inherits(render_ctx *sub, const render_ctx *from, pgb_mat was, pgb_mat to) {
    gs_state *g = &sub->stk[0];
    gs_init_default(g, to);
    if (!from) return;
    const gs_state *o = &from->stk[from->sp];
    g->fr = o->fr; g->fg = o->fg; g->fb = o->fb;
    g->sr = o->sr; g->sg = o->sg; g->sb = o->sb;
    g->lw = o->lw; g->line_cap = o->line_cap; g->line_join = o->line_join; g->miter_limit = o->miter_limit;
    memcpy(g->dash, o->dash, (size_t)PGB_MIN(o->dash_len, 32) * sizeof(double));
    g->dash_long = o->dash_long; g->dash_len = o->dash_len; g->dash_phase = o->dash_phase;
    g->text_render_mode = o->text_render_mode;
    g->tc = o->tc; g->tw = o->tw; g->tz = o->tz; g->tl = o->tl; g->trise = o->trise;
    g->fill_none = o->fill_none; g->stroke_none = o->stroke_none;
    snprintf(g->fill_cs_name, sizeof(g->fill_cs_name), "%s", o->fill_cs_name);
    snprintf(g->stroke_cs_name, sizeof(g->stroke_cs_name), "%s", o->stroke_cs_name);
    g->letters_add_up = o->letters_add_up;
    sub->uncolored = from->uncolored;
    sub->as_shape = from->as_shape;
    sub->font_size = from->font_size;
    snprintf(sub->font_name, sizeof(sub->font_name), "%s", from->font_name);
    pgb_mat back;
    if ((o->fill_is_pat || o->stroke_is_pat) && pgb_mat_invert(was, &back)) {
        const pgb_mat move = pgb_mat_mul(back, to);
        g->fill_is_pat = o->fill_is_pat; g->stroke_is_pat = o->stroke_is_pat;
        memcpy(g->fill_pat_name, o->fill_pat_name, sizeof(g->fill_pat_name));
        memcpy(g->stroke_pat_name, o->stroke_pat_name, sizeof(g->stroke_pat_name));
        g->fill_pat_res = o->fill_pat_res; g->stroke_pat_res = o->stroke_pat_res;
        g->fill_pat_base = pgb_mat_mul(o->fill_pat_base, move);
        g->stroke_pat_base = pgb_mat_mul(o->stroke_pat_base, move);
    }
}

/* A number for all of that, 0 if nothing was set. `own` false: with a pattern, which stays still while the form moves */
static uint64_t form_look(const pgb_doc *doc, const render_ctx *from, bool *own) {
    *own = true;
    if (!from) return 0;
    const gs_state *o = &from->stk[from->sp];
    *own = !o->fill_is_pat && !o->stroke_is_pat;
    const double nums[] = { o->fr, o->fg, o->fb, o->sr, o->sg, o->sb, o->lw, o->line_cap, o->line_join, o->miter_limit, o->dash_len,
                            o->dash_len ? o->dash_phase : 0.0, o->text_render_mode, o->tc, o->tw, o->tz, o->tl, o->trise,
                            from->uncolored, o->fill_none, o->stroke_none, o->letters_add_up };
    static const double unset[] = { 0, 0, 0, 0, 0, 0, 1.0, 0, 0, 10.0, 0, 0, 0, 0, 0, 100.0, 0, 0, 0, 0, 0, 0 };
    _Static_assert(sizeof(nums) == sizeof(unset), "one for each");
    bool same = !o->fill_cs_name[0] && !o->stroke_cs_name[0] && !from->font_name[0];
    uint64_t h = 14695981039346656037ull;
#define LOOK_AT(p, len) do { const uint8_t *q_ = (const uint8_t *)(p); \
        for (size_t i_ = 0; i_ < (len); i_++) h = (h ^ q_[i_]) * 1099511628211ull; } while (0)
    for (size_t i = 0; i < sizeof(nums) / sizeof(nums[0]); i++) {
        const double v = nums[i] + 0.0; /* no -0 */
        same = same && v == unset[i];
        LOOK_AT(&v, sizeof(v));
    }
    if (same) return 0;
    if (o->dash_len > 0) LOOK_AT(gs_dash(o), (size_t)o->dash_len * sizeof(double));
    LOOK_AT(o->fill_cs_name, strlen(o->fill_cs_name) + 1);
    LOOK_AT(o->stroke_cs_name, strlen(o->stroke_cs_name) + 1);
    if (from->font_name[0]) { /* the name may be of the page */
        LOOK_AT(from->font_name, strlen(from->font_name) + 1);
        LOOK_AT(&from->font_size, sizeof(from->font_size));
        LOOK_AT(&doc->page_obj_num, sizeof(doc->page_obj_num));
    }
#undef LOOK_AT
    return h ? h : 1;
}

enum brief_with { BRIEF_PLAIN, BRIEF_SHADED, BRIEF_MASKED };

/* A few outlines or words, and perhaps shadings and soft masks: `more` tells if there may be any */
static bool form_is_brief(pgb_doc *doc, const pgb_obj *form_obj, enum brief_with *more) {
    *more = BRIEF_PLAIN;
    if (form_obj->type != PGB_OBJ_STREAM || form_obj->u.stm.data_len > 512 || content_is_long(form_obj)) return false;
    static const char *const kinds[] = { "XObject", "Pattern", "Shading" };
    bool ro = false, brief = true;
    pgb_obj *res = form_resources_named(doc, form_obj, &ro);
    if (res && res->type == PGB_OBJ_DICT) {
        for (int i = 0; i < 3; i++) {
            const pgb_obj *const d = pgb_dict_val(doc, res, kinds[i]);
            if (!d || d->type != PGB_OBJ_DICT || d->u.dict.len == 0) continue;
            if (i < 2) brief = false;
            else *more = BRIEF_SHADED;
        }
        const pgb_obj *const states = pgb_dict_val(doc, res, "ExtGState");
        for (size_t i = 0; brief && states && states->type == PGB_OBJ_DICT && i < states->u.dict.len; i++) {
            const pgb_obj *const gs = pgb_val(doc, states->u.dict.items[i].val);
            const pgb_obj *const mask = gs && gs->type == PGB_OBJ_DICT ? pgb_dict_val(doc, gs, "SMask") : NULL;
            if (mask && mask->type == PGB_OBJ_DICT) *more = BRIEF_MASKED;
        }
    }
    if (ro) pgb_obj_free(res);
    return brief;
}

/* Turned, a brief form costs less drawn again than read from a texture with many points for each pixel. To shade a pixel costs like
 * some of those points, and a mask is one more drawing */
static bool form_is_cheap(pgb_doc *doc, const pgb_obj *form_obj, double proj_w, double proj_h, int max_dim) {
    enum brief_with more;
    if (!form_is_brief(doc, form_obj, &more)) return false;
    if (more == BRIEF_PLAIN) return true;
    int w, h;
    fine_texture_size(proj_w, proj_h, max_dim, PGB_TURNED_OVERSAMPLE, &w, &h);
    return (double)w * h >= (more == BRIEF_MASKED ? 9.0 : 4.0) * proj_w * proj_h;
}

/* A group drawn few times on a page is drawn on a surface that matches its pixels one to one, only where it is seen:
 * what it holds is never resampled. Groups that reach each other many times go back to shared textures, and
 * those that lie deep as soon as they come twice: drawn in place at each level, their cost would multiply.
 * A group that changes its look each time goes on being drawn in place: a texture would serve once, and they would
 * fill the cache, and so does what is `brief`. `place` identifies the form with its look, matrix and window. *again: it was the last place of this
 * form too */
static bool group_in_place(pgb_doc *doc, int num, uint64_t look, uint64_t place, double seen, size_t data_len, bool brief, bool *again) {
    enum { USES = 8, DEEP = 2, ROOM = 256 * 1024 * 1024 };
    const uint64_t work = (uint64_t)seen + 64u * (uint64_t)data_len + 20000u;
    *again = false;
    if (doc->tex_nesting > 0 || (!brief && doc->dissolved_work + work > ROOM)) return false;
    const unsigned slot = (unsigned)num % (sizeof(doc->window_memo) / sizeof(doc->window_memo[0]));
    if (num > 0) {
        if (doc->window_memo[slot].num != num) {
            doc->window_memo[slot].num = num;
            doc->window_memo[slot].place = 0;
            doc->window_memo[slot].uses = 0;
        }
        if (doc->window_memo[slot].page_seq != doc->page_seq) {
            doc->window_memo[slot].page_seq = doc->page_seq;
            doc->window_memo[slot].uses = 0;
        }
        const bool new_look = doc->window_nesting == 0 && doc->window_memo[slot].look != look;
        doc->window_memo[slot].look = look;
        if (!brief && doc->window_memo[slot].uses >= (doc->window_nesting < DEEP ? USES : 1) && !new_look) return false;
        if (doc->window_memo[slot].uses < USES) doc->window_memo[slot].uses++;
        *again = doc->window_memo[slot].place == place;
        doc->window_memo[slot].place = place;
    }
    if (!brief) doc->dissolved_work += work;
    return true;
}

static void scale_px(uint8_t *px, uint32_t f) {
    for (int k = 0; k < 4; k++) {
        const uint32_t t = px[k] * f + 128u;
        px[k] = (uint8_t)((t + (t >> 8)) >> 8);
    }
}

static void scale_px16(uint16_t *px, uint32_t f) {
    for (int k = 0; k < 4; k++) px[k] = (uint16_t)((px[k] * f + 127u) / 255u);
}

/* Cuts t along one side of a box that ends at `at`, across x or y, with what is kept after it (`low`) or before it.
 * The pixels it splits take the part inside only as far as what was drawn goes on past them: what ends right at the
 * box has its own edge already, and would lose it twice. The line of pixels next to those has to be in the surface */
static void cut_side(pgb_surface *t, bool across_x, bool low, double at) {
    const int n = across_x ? t->w : t->h, m = across_x ? t->h : t->w;
    const int e = low ? pgb_ifloor(at + 1.0 / 512.0) : pgb_iceil(at - 1.0 / 512.0) - 1; /* the last pixel with something inside */
    const ptrdiff_t step = across_x ? 4 : (ptrdiff_t)t->w * 4, next = across_x ? (ptrdiff_t)t->w * 4 : 4;
    const bool hi = t->rgba16 && t->hi_state == 1;
    uint8_t *const bytes = hi ? (uint8_t *)t->rgba16 : t->rgba;
    const size_t each = hi ? 8u : 4u;
    if (low ? e <= 0 : e >= n - 1) return;
    const int past = low ? e - 1 : e + 1;
    const double in = low ? e + 1.0 - at : at - e;
    if (e >= 0 && e < n && in < 1.0 - 1.0 / 512.0) {
        const float out = (float)(1.0 - in);
        for (int i = 0; i < m; i++) {
            const ptrdiff_t k = e * step + i * next;
            const uint32_t a = hi ? t->rgba16[k + 3] : t->rgba[k + 3];
            const uint32_t o = hi ? t->rgba16[k + 3 + (past - e) * step] : t->rgba[k + 3 + (past - e) * step];
            if (!a || !o) continue;
            const uint32_t f = (uint32_t)(255.0f * (1.0f - out * (o >= a ? 1.0f : (float)o / (float)a)) + 0.5f);
            if (hi) scale_px16(t->rgba16 + k, f);
            else scale_px(t->rgba + k, f);
        }
    }
    const int from = low ? 0 : PGB_MAX(past, 0), to = low ? PGB_MIN(past + 1, n) : n;
    if (!across_x) {
        if (to > from) memset(bytes + (size_t)from * (size_t)t->w * each, 0, (size_t)(to - from) * (size_t)t->w * each);
    } else {
        for (int y = 0; y < m && to > from; y++) memset(bytes + ((size_t)y * (size_t)n + (size_t)from) * each, 0, (size_t)(to - from) * each);
    }
}

#include "pgb_tree.inc"

/* What the planes of a page's groups had when they were finished. The same group drawn again over the same comes out the
 * same, and groups that draw others many times would otherwise multiply. Of each, only the box it touched is kept, with
 * what there was below: no pixel depends on another's. Pages with few groups do not keep any */
enum { PLANES_MANY = 64, PLANES_KEPT = 128, PLANES_ROOM = 64 * 1024 * 1024 };
typedef struct plane_key {
    pgb_mat ctm;
    uint64_t look;
    int num, box[4], nesting;
    bool isolated, knockout, observed, gray, has_shape;
} plane_key;
typedef struct pgb_kept_planes {
    struct { plane_key key; pgb_group_plane *plane; float *below; size_t bytes; uint32_t used; } at[PLANES_KEPT];
    uint32_t clock, idle; /* idle: how many were drawn since one was of use */
    size_t bytes;
} pgb_kept_planes;

static void kept_plane_drop(pgb_kept_planes *k, int i) {
    group_plane_free(NULL, k->at[i].plane);
    free(k->at[i].below);
    k->bytes -= k->at[i].bytes;
    memset(&k->at[i], 0, sizeof(k->at[i]));
}
static void kept_planes_free(pgb_doc *doc) {
    for (int i = 0; doc->kept_planes && i < PLANES_KEPT; i++) kept_plane_drop(doc->kept_planes, i);
    free(doc->kept_planes);
    doc->kept_planes = NULL;
}

/* The one that was drawn over what there is now below: a surface or, if not NULL, an open group. Or NULL */
static const pgb_group_plane *kept_plane(pgb_doc *doc, const plane_key *key, const pgb_group_plane *grp, const pgb_surface *dst) {
    pgb_kept_planes *const k = doc->kept_planes;
    for (int i = 0; k && i < PLANES_KEPT; i++) {
        const pgb_group_plane *const was = k->at[i].plane;
        if (!was || memcmp(&k->at[i].key, key, sizeof(*key)) != 0) continue;
        bool same = true;
        const float *b = k->at[i].below;
        for (int y = 0; same && b && y < was->h; y++) {
            for (int x = 0, n; same && x < was->w; x += n, b += (size_t)n * 4u) {
                float now[PLANE_RUN * 4], room[PLANE_RUN * 4];
                n = PGB_MIN(PLANE_RUN, was->w - x);
                if (grp) plane_seen(grp, was->y0 + y, was->x0 + x, was->x0 + x + n, now, room);
                else     surface_seen(dst, dst->rgba16 && dst->hi_state == 1, was->y0 + y, was->x0 + x, was->x0 + x + n, now);
                same = memcmp(now, b, (size_t)n * 4u * sizeof(float)) == 0;
            }
        }
        if (!same) continue;
        k->at[i].used = ++k->clock;
        k->idle = 0;
        return was;
    }
    return NULL;
}

static void keep_plane(pgb_doc *doc, const plane_key *key, const pgb_group_plane *gp) {
    if (!doc->kept_planes) doc->kept_planes = (pgb_kept_planes *)calloc(1, sizeof(pgb_kept_planes));
    pgb_kept_planes *const k = doc->kept_planes;
    /* Where none is ever of use, only one of many goes on being kept */
    if (k && ++k->idle > PLANES_KEPT && (k->idle & 15u)) return;
    int x0 = gp->w, y0 = gp->h, x1 = 0, y1 = 0;
    for (int y = 0; y < gp->h; y++) {
        if (gp->row[y][0] >= gp->row[y][1]) continue;
        x0 = PGB_MIN(x0, gp->row[y][0]);
        x1 = PGB_MAX(x1, gp->row[y][1]);
        y0 = PGB_MIN(y0, y);
        y1 = y + 1;
    }
    if (x0 >= x1) x0 = y0 = 0, x1 = y1 = 1; /* it drew nothing, which is worth knowing too */
    const int w = x1 - x0, h = y1 - y0;
    const size_t n = (size_t)w * (size_t)h, bytes = n * 9u * sizeof(float);
    if (!k || bytes > PLANES_ROOM / 4) return;
    pgb_group_plane *const own = plane_copy(gp, x0, y0, w, h);
    float *const below = gp->isolated ? NULL : (float *)malloc(n * 4u * sizeof(float));
    if (!own || (!below && !gp->isolated)) {
        group_plane_free(NULL, own);
        free(below);
        return;
    }
    for (int y = 0; below && y < h; y++) {
        for (int x = 0, c; x < w; x += c) {
            float room[PLANE_RUN * 4], *const to = below + ((size_t)y * (size_t)w + (size_t)x) * 4u;
            c = PGB_MIN(PLANE_RUN, w - x);
            const float *const b = plane_below(gp, y0 + y, x0 + x, x0 + x + c, room);
            if (b) memcpy(to, b, (size_t)c * 4u * sizeof(float));
            else   memset(to, 0, (size_t)c * 4u * sizeof(float));
        }
    }
    int slot;
    for (;;) { /* those used longest ago leave room */
        int old = -1;
        slot = -1;
        for (int i = 0; i < PLANES_KEPT; i++) {
            if (!k->at[i].plane) slot = i;
            else if (old < 0 || k->at[i].used < k->at[old].used) old = i;
        }
        if (slot >= 0 && k->bytes + bytes <= PLANES_ROOM) break;
        kept_plane_drop(k, old);
    }
    k->at[slot].key = *key;
    k->at[slot].plane = own;
    k->at[slot].below = below;
    k->at[slot].bytes = bytes;
    k->at[slot].used = ++k->clock;
    k->bytes += bytes;
}

/* Whether all it does is to lay shadings, that have no edge of their own */
static bool form_only_shades(pgb_doc *doc, const pgb_obj *form_obj) {
    static const char *const ops[] = { "q", "Q", "cm", "gs", "sh", "ri", "i" };
    uint8_t *text = NULL;
    size_t n = 0;
    if (form_obj->type != PGB_OBJ_STREAM || form_obj->u.stm.data_len > 512 || pgb_decode_stream(doc, form_obj, 1, &text, &n) != 0 || !text) {
        free(text);
        return false;
    }
    bool shades = false, only = n <= 4096;
    for (size_t i = 0; only && i < n;) {
        if ((text[i] <= ' ')) { i++; continue; }
        const size_t from = i;
        while (i < n && !(text[i] <= ' ') && (i == from || text[i] != '/')) i++;
        if (text[from] == '/' || text[from] == '-' || text[from] == '+' || text[from] == '.' || (text[from] >= '0' && text[from] <= '9')) continue;
        only = false;
        for (size_t k = 0; k < sizeof(ops) / sizeof(ops[0]) && !only; k++) only = strlen(ops[k]) == i - from && memcmp(ops[k], text + from, i - from) == 0;
        shades |= only && i - from == 2 && memcmp(text + from, "sh", 2) == 0;
    }
    free(text);
    if (!only || !shades) return false;
    bool ro = false;
    pgb_obj *const res = form_resources_named(doc, form_obj, &ro);
    const pgb_obj *const all = res && res->type == PGB_OBJ_DICT ? pgb_dict_val(doc, res, "Shading") : NULL;
    for (size_t i = 0; only && all && all->type == PGB_OBJ_DICT && i < all->u.dict.len; i++) {
        const pgb_obj *const sh = pgb_val(doc, all->u.dict.items[i].val);
        int64_t type = 0;
        only = sh && (sh->type == PGB_OBJ_DICT || sh->type == PGB_OBJ_STREAM) && !pgb_dict_get(sh, "BBox") &&
               pgb_obj_as_int(pgb_dict_val(doc, sh, "ShadingType"), &type) && type >= 1 && type <= 3;
    }
    if (ro) pgb_obj_free(res);
    return only;
}

/* Whether a side of a box is between two pixels, or out of the `n` there are */
static bool whole_side(double at, int n) { return at <= 0.0 || at >= n || fabs(at - rint(at)) < 1.0 / 512.0; }

static int render_form_xobject_ex(pgb_doc *doc, int form_obj_num, const pgb_obj *form_obj,
                                  pgb_mat ctm, pgb_surface *dst, pgb_group_plane *parent_grp,
                                  double alpha, pgb_blend_mode bm, const uint8_t *smask,
                                  int nthreads, int depth, bool force_isolated, render_ctx *from) {
    if (!form_obj || form_obj->type != PGB_OBJ_STREAM || too_deep_for(doc, depth, dst)) return -1;

    double bbox[4];
    pgb_mat fmat;
    parse_form_bbox_matrix(doc, form_obj, bbox, &fmat);

    pgb_mat full_ctm = pgb_mat_mul(fmat, ctm);
    double bw = fabs(bbox[2] - bbox[0]);
    double bh = fabs(bbox[3] - bbox[1]);
    if (bw <= 1e-9 || bh <= 1e-9) return 0;

    double proj_w = hypot(full_ctm.a * bw, full_ctm.b * bw);
    double proj_h = hypot(full_ctm.c * bh, full_ctm.d * bh);
    if (proj_w < 0.05 && proj_h < 0.05) return 0;

    /* Parse /Group dictionary (ISO 32000-1 §11.6.6: /I defaults to false, /K defaults to false!) */
    bool grp_o = false;
    pgb_obj *grp = pgb_resolve(doc, pgb_dict_get(form_obj, "Group"), &grp_o);
    bool is_group = (grp != NULL && grp->type == PGB_OBJ_DICT);
    bool grp_isolated = force_isolated;
    bool grp_knockout = false, grp_gray = false;
    if (is_group) {
        if (!force_isolated) {
            pgb_obj *io = pgb_dict_val(doc, grp, "I");
            if (io && io->type == PGB_OBJ_BOOL) grp_isolated = io->u.b;
        }
        pgb_obj *ko = pgb_dict_val(doc, grp, "K");
        if (ko && ko->type == PGB_OBJ_BOOL) grp_knockout = ko->u.b;
        /* Only an isolated group chooses its blending space; the others take that of their parent (Table 147) */
        pgb_cs *space = grp_isolated ? pgb_cs_load(doc, NULL, pgb_dict_get(grp, "CS")) : NULL;
        grp_gray = space && pgb_cs_components(space) == 1 && pgb_cs_get_kind(space) != PGB_CS_INDEXED;
        pgb_cs_free(doc, space);
    }
    if (grp_o) pgb_obj_free(grp);

    double bminx = 1e30, bminy = 1e30, bmaxx = -1e30, bmaxy = -1e30;
    for (int ci = 0; ci < 4; ci++) {
        double cx = (ci & 1) ? bbox[2] : bbox[0];
        double cy = (ci & 2) ? bbox[3] : bbox[1];
        double dx, dy;
        pgb_mat_apply(full_ctm, cx, cy, &dx, &dy);
        if (dx < bminx) bminx = dx;
        if (dx > bmaxx) bmaxx = dx;
        if (dy < bminy) bminy = dy;
        if (dy > bmaxy) bmaxy = dy;
    }

    /* Non-isolated (/I false with non-Normal BM or child XObjects) OR Knockout (/K true) Group:
     * Execute exact Theorem 6 parametric (F, A, R) compositing plane! NEVER cache /I false! */
    /* In a knockout, the previous sibling survives with coefficient 1-F,
     * not 1-A. An RGBA texture loses that distinction. Propagate the demand
     * through nested groups, including isolated groups with no backdrop. */
    const bool needs_shape = parent_grp && (parent_grp->knockout || parent_grp->shape_observed);
    const bool intrinsic_plane = is_group && (grp_knockout || (!grp_isolated && form_may_use_backdrop(doc, form_obj)));
    const bool shape_plane = is_group && needs_shape && !intrinsic_plane;
    const bool needs_far_group = intrinsic_plane || shape_plane;
    /* What the content before it left for later must be on the page before anything reads or writes it here */
    render_ctx *const caller = from; /* whose waiting list goes first, whatever look the form is given */
#define SETTLE_DST() do { if (caller && caller->surf == dst) later_settle(caller); } while (0)
    if (needs_far_group) {
        if (doc->shape_failed) return -1;
        SETTLE_DST();
        int dcx0, dcy0, dcx1, dcy1;
        pgb_surf_clip_bounds(dst, &dcx0, &dcy0, &dcx1, &dcy1);
        int gx0 = pgb_ifloor(bminx); if (gx0 < dcx0) gx0 = dcx0;
        int gy0 = pgb_ifloor(bminy); if (gy0 < dcy0) gy0 = dcy0;
        int gx1 = pgb_iceil(bmaxx);  if (gx1 > dcx1) gx1 = dcx1;
        int gy1 = pgb_iceil(bmaxy);  if (gy1 > dcy1) gy1 = dcy1;
        int gw = gx1 - gx0, gh = gy1 - gy0;
        if (gw <= 0 || gh <= 0) return 0;

        /* The shape path bypasses a texture cache. Bound both simultaneous
         * storage and fan-out, including tiny repeated groups. A page which
         * exhausts this allowance must not be reported as rendered. */
        const uint64_t area = (uint64_t)gw * (uint64_t)gh;
        plane_key key;
        bool keep = false;
        if (++doc->planes_drawn > PLANES_MANY && form_obj_num > 0 && !pgb_in_parallel() && !(from && from->as_shape)) {
            memset(&key, 0, sizeof(key)); /* it is compared whole */
            key.look = form_look(doc, from, &keep);
        }
        if (keep) {
            key.ctm = full_ctm;
            key.num = form_obj_num;
            key.box[0] = gx0; key.box[1] = gy0; key.box[2] = gw; key.box[3] = gh;
            key.nesting = doc->tex_nesting;
            key.isolated = grp_isolated; key.knockout = grp_knockout; key.gray = grp_gray;
            key.has_shape = parent_grp != NULL; key.observed = needs_shape;
            const pgb_group_plane *const was = kept_plane(doc, &key, parent_grp, dst);
            if (was) {
                group_plane_composite_exit(was, dst, parent_grp, (float)alpha, bm, smask, nthreads);
                return 0;
            }
        }
        const uint32_t cut_was = doc->forms_cut;
        if (shape_plane) {
            const uint64_t work = area + 20000u;
            if (area + doc->shape_live > (UINT64_C(1) << 27) ||
                work + doc->shape_work > UINT64_C(2000000000)) {
                doc->shape_failed = true;
                return -1;
            }
            doc->shape_work += work;
        }
        pgb_group_plane *gp = group_plane_create(doc, gx0, gy0, gw, gh, grp_isolated, grp_knockout,
                                                 dst, parent_grp);
        if (!gp) {
            if (needs_shape) doc->shape_failed = true;
            return -1;
        }
        if (shape_plane) doc->shape_live += area;
        gp->gray = grp_gray;

        pgb_surface sub_surf = { .w = gw, .h = gh };
        pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)gx0, -(double)gy0 };
        pgb_mat sub_ctm = pgb_mat_mul(full_ctm, shift);

        bool r_owned = false;
        pgb_obj *res = form_resources(doc, form_obj, &r_owned);

        uint8_t *code = NULL; size_t clen = 0;
        render_ctx *const sub = ctx_new();
        if (sub && form_text(doc, form_obj, nthreads, &code, &clen)) {
            sub->doc = doc; sub->surf = &sub_surf; sub->resources = res;
            sub->page_to_dev = sub_ctm; sub->nthreads = nthreads; sub->depth = depth + 1;
            sub->grp = gp;
            form_inherits(sub, from, full_ctm, sub_ctm);
            pgb_path_init(&sub->path);
            pgb_path_init(&sub->text_clip_path);
            exec_form_text(sub, form_obj, code, clen);
            exec_content_end(sub);
            flush_stroke_batch(sub);
            free_ir_pool(sub);
            free(sub->dot_mask);
            free(sub->hair_room.p);
            free(sub->specks);
            free(sub->specks_in);
            free(sub->speck_tab);
            free(sub->stroke_batch);
            free(sub->str_more);
            free(sub->md_flushed);
            free(sub->ink_fine);
            gs_stack_free(sub);
            mask_ref_release(sub->clip_ref);
            clear_cached_font(sub);
            pgb_path_free(&sub->path);
            pgb_path_free(&sub->text_clip_path);
            pgb_surface_free(&sub->t3_obj);
            free(code);
        } else if (shape_plane) {
            doc->shape_failed = true;
        }
        free(sub);
        if (r_owned) pgb_obj_free(res);
        if (box_is_turned(sub_ctm)) group_plane_cut(gp, bbox, sub_ctm);
        if (keep && !doc->shape_failed && doc->forms_cut == cut_was) keep_plane(doc, &key, gp);

        group_plane_composite_exit(gp, dst, parent_grp, (float)alpha, bm, smask, nthreads);
        group_plane_free(doc, gp);
        if (shape_plane) doc->shape_live -= area;
        return 0;
    }

    /* Drawn once for each look it is given. Past what a page can take, forms within forms are drawn as if given none */
    bool own_look = true;
    uint64_t look = form_look(doc, from, &own_look);
    if (look || !own_look) {
        enum { ROOM = 2000000000 };
        if (doc->inline_work > ROOM) { from = NULL; look = 0; own_look = true; }
    }

    int max_dim = dst->w > dst->h ? dst->w : dst->h;
    if (max_dim < 64) max_dim = 64;
    int cw, ch;
    /* A box much larger than the page would spread the texture over what is not seen: only the visible part is drawn,
     * pixel for pixel. It cannot be kept, so forms that reach each other many times go back to the texture */
    int dcx0, dcy0, dcx1, dcy1;
    pgb_surf_clip_bounds(dst, &dcx0, &dcy0, &dcx1, &dcy1);
    int wx0 = pgb_ifloor(fmax(bminx, (double)dcx0)), wy0 = pgb_ifloor(fmax(bminy, (double)dcy0));
    int wx1 = pgb_iceil(fmin(bmaxx, (double)dcx1)), wy1 = pgb_iceil(fmin(bmaxy, (double)dcy1));
    if (wx1 <= wx0 || wy1 <= wy0) return 0;
    if (is_group && !parent_grp && doc->tex_nesting == 0 && !doc->tree_open && form_nests_groups(doc, form_obj) && form_may_use_backdrop(doc, form_obj)) {
        pgb_surface s = { .w = wx1 - wx0, .h = wy1 - wy0, .hi_state = 1 };
        s.rgba16 = (uint16_t *)malloc((size_t)s.w * (size_t)s.h * 8u);
        SETTLE_DST();
        const pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)wx0, -(double)wy0 }, back = { 1.0, 0.0, 0.0, 1.0, (double)wx0, (double)wy0 };
        const bool drawn = s.rgba16 && draw_as_tree(doc, form_obj_num, form_obj, pgb_mat_mul(full_ctm, shift), s.w, s.h, s.rgba16, nthreads, depth);
        if (drawn) pgb_composite_surface(dst, &s, back, alpha, bm, smask, nthreads);
        free(s.rgba16);
        if (drawn) return 0;
    }
    bool window = (proj_w > 1.05 * max_dim || proj_h > 1.05 * max_dim) && doc->window_groups < 1000;
    bool keep_window = false, cut_sides = false;
    uint64_t kept_as = look;
    if (window) {
        doc->window_groups++;
    } else if (is_group || force_isolated) {
        const double at[] = { full_ctm.a, full_ctm.b, full_ctm.c, full_ctm.d, full_ctm.e, full_ctm.f, wx0, wy0 };
        uint64_t place = (look ^ 14695981039346656037ull) * 1099511628211ull;
        for (size_t i = 0; i < sizeof(at); i++) place = (place ^ ((const uint8_t *)at)[i]) * 1099511628211ull;
        window = group_in_place(doc, form_obj_num, look, place, (double)(wx1 - wx0) * (wy1 - wy0), form_obj->u.stm.data_len,
                                mat_turns(full_ctm) && form_is_cheap(doc, form_obj, proj_w, proj_h, max_dim), &keep_window);
        if (window) {
            kept_as = place ? place : 1;
            cut_sides = !mat_turns(full_ctm) && bmaxx - bminx > 2.0 && bmaxy - bminy > 2.0;
            if (cut_sides) {
                wx0 -= bminx >= dcx0; wy0 -= bminy >= dcy0;
                wx1 += bmaxx <= dcx1; wy1 += bmaxy <= dcy1;
            }
        }
    }
    if (window) {
        cw = wx1 - wx0;
        ch = wy1 - wy0;
    } else if (fabs(full_ctm.b) < 1e-6 && fabs(full_ctm.c) < 1e-6 &&
        fabs(proj_w - (double)dst->w) < 1.5 && fabs(proj_h - (double)dst->h) < 1.5) {
        const int fine = is_group && doc->tex_nesting == 0 && (uint64_t)dst->w * (uint64_t)dst->h <= 2000000u &&
                         form_nests_groups(doc, form_obj) ? PGB_GROUP_OVERSAMPLE : 1;
        cw = dst->w * fine;
        ch = dst->h * fine;
    } else {
        pick_group_texture_size(doc, form_obj_num, proj_w, proj_h, max_dim, mat_turns(full_ctm), look, &cw, &ch);
    }

    bool bbox_covers_dst = (bminx <= 0.5 && bminy <= 0.5 &&
                            bmaxx >= (double)dst->w - 0.5 && bmaxy >= (double)dst->h - 0.5);
    const bool can_keep = own_look && (!window || keep_window);
    if (can_keep) evict_old_tex_cache(doc, cw, ch, false);
    bool too_big_for_cache = !can_keep || !group_texture_fits(doc, cw, ch);

    /* Check Form XObject texture cache with Theorem 9 minimax reuse threshold:
     *  - depth == 0 (top-level page Form, e.g. envolver / pergamino): B = 2 (render direct on 1st use, cache on 2nd!)
     *  - depth >= 1 (nested Form DAG, e.g. fractal): B = 1 (cache on 1st use to keep O(d) DAG complexity!)
     * Non-group forms only reuse tex_cache within the same page so solo vs multi-page draws never switch paths. */
    pgb_tex_cache_entry *ce = !can_keep ? NULL : find_tex_cache_entry(doc, form_obj_num, cw, ch, kept_as, !is_group);
    bool has_cached = (ce && (ce->rgba || ce->rgba16));
    if (ce) {
        ce->use_count++;
        ce->page_seq = doc->page_seq;
    }

    /* Without /Group the content blends straight with the page, so its blend modes must see it (§8.10.1) */
    bool sees_page = !is_group && !parent_grp && !force_isolated && bm == PGB_BM_NORMAL && alpha >= 0.999 && !smask &&
                     depth <= 2 && form_may_use_backdrop(doc, form_obj);
    /* The group of a soft mask, on its own surface. If it only lays one thing over another, that is the same as laying them there. Not if
     * its box splits a pixel and something may end right at it: it would lose that edge twice */
    const bool as_laid = force_isolated && !parent_grp && bm == PGB_BM_NORMAL && alpha >= 0.999 && !smask && !dst->rgba16 && !has_cached &&
                         !grp_knockout && !form_nests_groups(doc, form_obj) && !form_may_use_backdrop(doc, form_obj) &&
                         ((!mat_turns(full_ctm) && whole_side(bminx, dst->w) && whole_side(bminy, dst->h) && whole_side(bmaxx, dst->w) &&
                           whole_side(bmaxy, dst->h)) || form_only_shades(doc, form_obj));
    bool direct_ok = sees_page || as_laid || (!is_group && !parent_grp && !force_isolated &&
                      bm == PGB_BM_NORMAL && alpha >= 0.999 && !smask &&
                      !has_cached &&
                      ((depth <= 1 && (uint64_t)cw * (uint64_t)ch > 8000000ULL && bbox_covers_dst) ||
                       (depth == 0 && (!ce || ce->use_count < 2) && bbox_covers_dst)));
    if (direct_ok) {
        SETTLE_DST();
        if (!sees_page && !as_laid && !ce && form_obj_num > 0 && !too_big_for_cache) {
            pgb_tex_cache_entry *ne = alloc_tex_cache_slot(doc);
            if (ne) {
                memset(ne, 0, sizeof(*ne));
                ne->obj_num = form_obj_num;
                ne->w = cw; ne->h = ch;
                ne->is_mesh = false;
                ne->is_group = is_group;
                ne->page_seq = doc->page_seq;
                ne->look = look;
                ne->use_count = 1;
                ne->rgba = NULL;
            }
        }
        bool r_owned = false;
        pgb_obj *res = form_resources(doc, form_obj, &r_owned);
        render_ctx *const sub = ctx_new();
        if (!sub) {
            if (r_owned) pgb_obj_free(res);
            return -1;
        }
        const pgb_clip_state dst_clip = pgb_surf_save_clip(dst);
        sub->doc = doc; sub->surf = dst; sub->resources = res;
        sub->ext_clip = pgb_surf_save_clip(dst);
        sub->page_to_dev = full_ctm; sub->nthreads = nthreads; sub->depth = depth + 1;
        if (nthreads > 1 && !pgb_in_parallel() && !dst->rgba16 && form_obj->u.stm.data_len >= 1024)
            sub->later = pgb_later_new(dst, nthreads);
        form_inherits(sub, from, full_ctm, full_ctm);
        if (!bbox_covers_dst) cut_form_box(sub, bbox, full_ctm);
        pgb_path_init(&sub->path);
        pgb_path_init(&sub->text_clip_path);
        run_content_stream_obj(sub, form_obj);
        exec_content_end(sub);
        flush_stroke_batch(sub);
        later_settle(sub);
        pgb_later_free(sub->later);
        free_ir_pool(sub);
        free(sub->dot_mask);
        free(sub->hair_room.p);
        free(sub->specks);
        free(sub->specks_in);
        free(sub->speck_tab);
        free(sub->stroke_batch);
        free(sub->str_more);
        free(sub->md_flushed);
        free(sub->ink_fine);
        gs_stack_free(sub);
        mask_ref_release(sub->clip_ref);
        clear_cached_font(sub);
        pgb_surf_restore_clip(dst, dst_clip);
        pgb_path_free(&sub->path);
        pgb_path_free(&sub->text_clip_path);
        pgb_surface_free(&sub->t3_obj);
        free(sub);
        if (r_owned) pgb_obj_free(res);
        return 0;
    }

    pgb_surface tex;
    bool owned_tex = false;
    if (has_cached) {
        /* Of use only where it goes pixel for pixel, again and again */
        const bool same_size = cw == dst->w && ch == dst->h && depth == 0 && bm == PGB_BM_NORMAL;
        if (!ce->drawn && same_size) {
            ce->drawn = ce->rgba16 ? pgb_surface_drawn_map16(ce->rgba16, cw, ch)
                                   : pgb_surface_drawn_map(ce->rgba, cw, ch);
        }
        if (!ce->has_ink) {
            pgb_surface_ink(ce->rgba, ce->rgba16, cw, ch, ce->ink);
            ce->has_ink = true;
        }
        tex = (pgb_surface){ .w = cw, .h = ch, .rgba = ce->rgba, .drawn = ce->drawn, .ink = ce->ink, .rgba16 = ce->rgba16, .hi_state = ce->rgba16 ? 1u : 0u };
    } else {
        bool r_owned = false;
        pgb_obj *res = form_resources(doc, form_obj, &r_owned);

        const bool reduces = ((double)cw > proj_w * 1.05 || (double)ch > proj_h * 1.05);
        const bool partial_comp = (alpha < 0.999 || bm != PGB_BM_NORMAL || smask != NULL);
        const bool nests = form_nests_groups(doc, form_obj); /* 8 bits would round at each level of a chain of them */
        const bool nested_levels = (depth >= 1 || (dst->rgba16 != NULL && dst->hi_state == 1) || nests);
        const bool want_hi = (is_group || (dst->rgba16 != NULL && dst->hi_state == 1))
                          && (!window || (kept_as != look && nests))
                          && (uint64_t)cw * (uint64_t)ch <= 4194304ULL
                          && (nested_levels || partial_comp || reduces || extgstate_dict_has_transparency(doc, res));

        memset(&tex, 0, sizeof(tex));
        owned_tex = true;
        if (want_hi) {
            evict_old_tex_cache(doc, cw * 2, ch, false);
            if (group_texture_fits(doc, cw * 2, ch)) {
                tex.rgba16 = (uint16_t *)pgb_large_pages(calloc((size_t)cw * (size_t)ch * 4u, sizeof(uint16_t)), (size_t)cw * (size_t)ch * 8u);
                if (tex.rgba16) {
                    tex.w = cw; tex.h = ch;
                    tex.hi_state = 1;
                }
            }
        }
        if (!tex.rgba16) {
            tex = pgb_surface_create(cw, ch, 0x00000000u); /* transparent isolated group backdrop */
        }
        if (look || !own_look) doc->inline_work += (uint64_t)cw * (uint64_t)ch + 64u * (uint64_t)form_obj->u.stm.data_len + 20000u;

        pgb_mat form_to_tex = {
            (double)cw / bw, 0.0,
            0.0, -(double)ch / bh,
            -bbox[0] * (double)cw / bw, bbox[3] * (double)ch / bh
        };
        if (window) {
            const pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)wx0, -(double)wy0 };
            form_to_tex = pgb_mat_mul(full_ctm, shift);
        }
        pgb_inside_begin(&tex);

        uint8_t *code = NULL; size_t clen = 0;
        render_ctx *const sub = ctx_new();
        if (sub && (tex.rgba || tex.rgba16) && form_text(doc, form_obj, nthreads, &code, &clen)) {
            sub->doc = doc; sub->surf = &tex; sub->resources = res;
            sub->ext_clip = pgb_surf_save_clip(&tex);
            sub->page_to_dev = form_to_tex; sub->nthreads = nthreads; sub->depth = depth + 1;
            if (nthreads > 1 && !pgb_in_parallel() && !tex.rgba16 && (!code || clen >= 2048) && (uint64_t)cw * (uint64_t)ch >= 32768ULL)
                sub->later = pgb_later_new(&tex, nthreads);
            form_inherits(sub, from, full_ctm, form_to_tex);
            if (window && !cut_sides) cut_form_box(sub, bbox, form_to_tex);
            pgb_path_init(&sub->path);
            pgb_path_init(&sub->text_clip_path);
            if (is_group && !window && depth == 1 && (uint64_t)cw * (uint64_t)ch <= 4194304ULL) {
                sub->lt = pgb_clip_lt_create(cw, ch, 0x00000000u, nthreads);
                sub->lt_run_need = LT_RUN_NEED;
                sub->surf_is_uniform = true;
            }
            const bool placed = window && kept_as != look;
            doc->tex_nesting += !window;
            doc->window_nesting += window;
            doc->placed_nesting += placed;
            exec_form_text(sub, form_obj, code, clen);
            exec_content_end(sub);
            materialize_lt_if_active(sub, false);
            flush_stroke_batch(sub);
            later_settle(sub);
            pgb_later_free(sub->later);
            doc->tex_nesting -= !window;
            doc->window_nesting -= window;
            doc->placed_nesting -= placed;
            pgb_clip_lt_free(sub->lt);
            free_ir_pool(sub);
            free(sub->dot_mask);
            free(sub->hair_room.p);
            free(sub->specks);
            free(sub->specks_in);
            free(sub->speck_tab);
            free(sub->stroke_batch);
            free(sub->str_more);
            free(sub->md_flushed);
            free(sub->ink_fine);
            gs_stack_free(sub);
            mask_ref_release(sub->clip_ref);
            clear_cached_font(sub);
            pgb_path_free(&sub->path);
            pgb_path_free(&sub->text_clip_path);
            pgb_surface_free(&sub->t3_obj);
            free(code);
        }
        free(sub);
        pgb_surf_clear_clip(&tex);
        pgb_inside_end(&tex);
        if (r_owned) pgb_obj_free(res);
        if (cut_sides && (tex.rgba || tex.rgba16)) {
            cut_side(&tex, true, true, bminx - wx0);
            cut_side(&tex, true, false, bmaxx - wx0);
            cut_side(&tex, false, true, bminy - wy0);
            cut_side(&tex, false, false, bmaxy - wy0);
        }
        if (grp_gray && (tex.rgba || tex.rgba16)) {
            if (tex.rgba16 && tex.hi_state == 1) {
                uint16_t *px16 = tex.rgba16;
                for (size_t i = (size_t)cw * (size_t)ch; i > 0; i--, px16 += 4) {
                    uint16_t g16 = (uint16_t)(gray_of(px16[0], px16[1], px16[2]) + 0.5f);
                    px16[0] = px16[1] = px16[2] = g16;
                }
            } else if (tex.rgba) {
                px_to_gray(tex.rgba, (size_t)cw * (size_t)ch);
            }
        }

        if (tex.rgba16) {
            if (tex.hi_state == 1) {
                /* Keep only authoritative rgba16 (saves 4 B/px RAM & avoids 16->8 conversion). */
                free(tex.rgba);
                tex.rgba = NULL;
            } else {
                free(tex.rgba16);
                tex.rgba16 = NULL;
                tex.hi_state = 0;
            }
        }

        if (form_obj_num > 0 && !too_big_for_cache && (tex.rgba || tex.rgba16)) {
            if (ce && (ce->rgba || ce->rgba16)) {
                /* a form that reaches itself already filled the entry */
            } else if (ce) {
                ce->rgba = tex.rgba;
                ce->rgba16 = tex.rgba16;
                ce->page_seq = doc->page_seq;
                owned_tex = false;
            } else {
                pgb_tex_cache_entry *ne = alloc_tex_cache_slot(doc);
                if (ne) {
                    memset(ne, 0, sizeof(*ne));
                    ne->obj_num = form_obj_num;
                    ne->w = cw; ne->h = ch;
                    ne->is_mesh = false;
                    ne->is_group = is_group;
                    ne->page_seq = doc->page_seq;
                    ne->look = kept_as;
                    ne->use_count = 1;
                    ne->rgba = tex.rgba;
                    ne->rgba16 = tex.rgba16;
                    owned_tex = false;
                }
            }
        }
    }

    pgb_mat tex_to_form = {
        bw / (double)cw, 0.0,
        0.0, -bh / (double)ch,
        bbox[0], bbox[3]
    };
    pgb_mat tex_to_dst = window ? (pgb_mat){ 1.0, 0.0, 0.0, 1.0, (double)wx0, (double)wy0 } : pgb_mat_mul(tex_to_form, full_ctm);
    if (parent_grp) {
        const int x0 = PGB_MAX(pgb_ifloor(fmax(bminx, 0.0)) - 2, dcx0), x1 = PGB_MIN(pgb_iceil(fmin(bmaxx, dst->w)) + 2, dcx1);
        const int y0 = PGB_MAX(pgb_ifloor(fmax(bminy, 0.0)) - 2, dcy0), y1 = PGB_MIN(pgb_iceil(fmin(bmaxy, dst->h)) + 2, dcy1);
        pgb_surface obj = { 0 };
        if (x1 > x0 && y1 > y0) obj = pgb_surface_create(x1 - x0, y1 - y0, 0);
        if (obj.rgba) {
            const pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)x0, -(double)y0 };
            pgb_composite_surface(&obj, &tex, pgb_mat_mul(tex_to_dst, shift), 1.0, PGB_BM_NORMAL, NULL, nthreads);
            group_commit_object_box(parent_grp, &obj, x0, y0, dst, false, 0, 0, 0, (float)alpha, bm, smask, NULL, nthreads);
            pgb_surface_free(&obj);
        }
    } else {
        if (caller && caller->surf == dst && caller->later && !caller->clip_pending) {
            const gs_state *const g = &caller->stk[caller->sp];
            free(tex.clip);
            tex.clip = NULL;
            field_close(caller);
            if (pgb_later_laid(caller->later, dst, caller->clip_ref, &tex, owned_tex, tex_to_dst, alpha, bm, smask, smask == g->smask ? g->smask_ref : NULL)) {
                caller->later_waits = true;
                return 0;
            }
        }
        SETTLE_DST();
        pgb_composite_surface(dst, &tex, tex_to_dst, alpha, bm, smask, nthreads);
    }
#undef SETTLE_DST

    if (owned_tex) pgb_surface_free(&tex);
    else free(tex.clip);
    return 0;
}

int pgb_render_form_xobject(pgb_doc *doc, int form_obj_num, const pgb_obj *form_obj,
                            pgb_mat ctm, pgb_surface *dst,
                            double alpha, pgb_blend_mode bm, const uint8_t *smask,
                            int nthreads, int depth) {
    return render_form_xobject_ex(doc, form_obj_num, form_obj, ctm, dst, NULL,
                                  alpha, bm, smask, nthreads, depth, false, NULL);
}

/* Inherited graphics state for the next Type 3 glyph, set by show_type3_text */
typedef struct t3_gs_snap {
    float sr, sg, sb, CA;
    double lw, miter_limit, dash_phase;
    int line_cap, line_join, dash_len;
    double dash[32];
} t3_gs_snap;
static _Thread_local const t3_gs_snap *g_t3_gs, *g_t3_text_gs;

/* Runs a self-contained content stream (Type 3 glyph, pattern cell) with a fresh graphics state */
static void exec_cell(pgb_doc *doc, const pgb_obj *resources,
                      const uint8_t *code, size_t clen, pgb_mat glyph_to_dev,
                      pgb_surface *surf, float r, float g, float b, float alpha,
                      pgb_blend_mode bm, const uint8_t *smask, int nthreads, int depth, bool uncolored, bool as_shape, bool letter) {
    if (!code || clen == 0 || depth > 16) return;
    render_ctx sub;
    memset(&sub, 0, sizeof(sub));
    gs_stack_init(&sub);
    sub.doc = doc;
    sub.surf = surf;
    sub.ext_clip = pgb_surf_save_clip(surf);
    sub.resources = resources;
    sub.page_to_dev = glyph_to_dev;
    sub.nthreads = nthreads;
    sub.depth = depth + 1;
    sub.uncolored = uncolored;
    sub.as_shape = as_shape;
    sub.letter = letter;
    gs_init_default(&sub.stk[0], glyph_to_dev);
    sub.stk[0].fr = sub.stk[0].sr = r;
    sub.stk[0].fg = sub.stk[0].sg = g;
    sub.stk[0].fb = sub.stk[0].sb = b;
    sub.stk[0].ca = sub.stk[0].CA = alpha;
    if (g_t3_gs) {
        /* A Type 3 glyph starts with the enclosing text graphics state (stroke colour, width, caps, dashes, CA) */
        sub.stk[0].sr = g_t3_gs->sr; sub.stk[0].sg = g_t3_gs->sg; sub.stk[0].sb = g_t3_gs->sb;
        sub.stk[0].CA = g_t3_gs->CA;
        sub.stk[0].lw = g_t3_gs->lw;
        sub.stk[0].line_cap = g_t3_gs->line_cap;
        sub.stk[0].line_join = g_t3_gs->line_join;
        sub.stk[0].miter_limit = g_t3_gs->miter_limit;
        sub.stk[0].dash_len = g_t3_gs->dash_len;
        sub.stk[0].dash_phase = g_t3_gs->dash_phase;
        if (g_t3_gs->dash_len > 0) memcpy(sub.stk[0].dash, g_t3_gs->dash, (size_t)g_t3_gs->dash_len * sizeof(double));
        g_t3_gs = NULL;
    }
    sub.stk[0].bm = bm;
    sub.stk[0].smask = smask;
    sub.stk[0].smask_ref = NULL;
    pgb_path_init(&sub.path);
    pgb_path_init(&sub.text_clip_path);
    exec_content_bytes(&sub, code, clen, true);
    exec_content_end(&sub);
    flush_stroke_batch(&sub);
    free(sub.dot_mask);
    free(sub.hair_room.p);
    free(sub.specks);
    free(sub.specks_in);
    free(sub.speck_tab);
    free(sub.stroke_batch);
    free(sub.str_more);
    free(sub.md_flushed);
    free(sub.ink_fine);
    gs_stack_free(&sub);
    mask_ref_release(sub.clip_ref);
    clear_cached_font(&sub);
    pgb_surf_restore_clip(surf, sub.ext_clip);
    pgb_path_free(&sub.path);
    pgb_path_free(&sub.text_clip_path);
    pgb_surface_free(&sub.t3_obj);
}

void pgb_exec_glyph_stream(pgb_doc *doc, const pgb_obj *resources,
                           const uint8_t *code, size_t clen, pgb_mat glyph_to_dev,
                           pgb_surface *surf, float r, float g, float b, float alpha,
                           pgb_blend_mode bm, const uint8_t *smask, int nthreads, int depth) {
    g_t3_gs = g_t3_text_gs;
    exec_cell(doc, resources, code, clen, glyph_to_dev, surf, r, g, b, alpha, bm, smask, nthreads, depth, false, false, true);
}

/* ============================================================================
 * Unified ISO 32000-1 §8.5.4 Path-Ending Exit (paint under OLD clip, THEN commit W/W*, THEN reset)
 * ============================================================================ */
typedef enum path_end_op {
    PGB_END_N = 0,
    PGB_END_F,
    PGB_END_F_EO,
    PGB_END_S,
    PGB_END_S_CLOSE,
    PGB_END_B,
    PGB_END_B_EO,
    PGB_END_B_CLOSE,
    PGB_END_B_CLOSE_EO
} path_end_op;

/* Ready to take specks of a colour, together with those that wait if it is the same */
static bool specks_begin(render_ctx *rc, float r, float gr, float b) {
    const int W = rc->surf->w, H = rc->surf->h;
    if (rc->stroke_len > 0) flush_stroke_batch(rc);
    const uint8_t cr = pgb_f2u8(r), cg = pgb_f2u8(gr), cb = pgb_f2u8(b);
    if (rc->dot_active && (!rc->dot_specks || rc->dot_r != cr || rc->dot_g != cg || rc->dot_b != cb)) flush_dot_batch(rc);
    if (!rc->specks && !(rc->specks = (speck_px *)calloc((size_t)W * (size_t)H, sizeof(speck_px)))) return false;
    if (!rc->specks_in) rc->specks_in = (uint32_t *)malloc(SPECKS_IN * sizeof(uint32_t));
    if (!rc->dot_active) {
        rc->dot_y0 = H; rc->dot_y1 = 0;
        rc->dot_x0 = W; rc->dot_x1 = 0;
        rc->dot_active = rc->dot_specks = true;
        rc->dot_r = cr; rc->dot_g = cg; rc->dot_b = cb;
    }
    return true;
}
static inline void specks_add(render_ctx *rc, const speck *s, size_t n) {
    speck_px *const all = rc->specks;
    const size_t W = (size_t)rc->surf->w;
    int x0 = rc->dot_x0, x1 = rc->dot_x1, y0 = rc->dot_y0, y1 = rc->dot_y1;
    uint32_t in = rc->specks_in ? rc->n_specks_in : SPECKS_IN;
    for (size_t i = 0; i < n; i++, s++) {
        speck_px *q = &all[s->y * W + s->x];
        if (in < SPECKS_IN && q->area == 0) rc->specks_in[in++] = (uint32_t)(s->y * W + s->x);
        q->held |= s->held;
        q->area = q->area > UINT32_MAX - s->area ? UINT32_MAX : q->area + s->area;
        q->hits = q->hits > UINT32_MAX - s->hits ? UINT32_MAX : q->hits + s->hits;
        x0 = PGB_MIN(x0, s->x); x1 = PGB_MAX(x1, s->x + 1);
        y0 = PGB_MIN(y0, s->y); y1 = PGB_MAX(y1, s->y + 1);
    }
    rc->n_specks_in = in;
    rc->dot_x0 = x0; rc->dot_x1 = x1; rc->dot_y0 = y0; rc->dot_y1 = y1;
}

/* Strokes with round ends so short that they are dots */
static bool try_stroke_specks(render_ctx *rc, const gs_state *g) {
    const int W = rc->surf->w, H = rc->surf->h;
    if (g->line_cap != 1 || rc->grp || rc->path.has_deferred_cubics || rc->path.subs_len == 0 ||
        g->bm != PGB_BM_NORMAL || g->smask || !pen_is_fine(g, g->lw, W, H)) return false;
    bool any = false;
    for (size_t si = 0; si < rc->path.subs_len; si++) {
        const pgb_subpath *sp = &rc->path.subs[si];
        if (sp->count == 1 && !sp->closed) continue; /* a lone point leaves no mark (§8.5.3.2) */
        if (!line_is_speck(rc->path.pts + sp->start, sp->count, sp->closed, g->ctm_scale)) return false;
        any = true;
    }
    if (!any) return true;
    if (!speck_tab_for(&rc->speck_tab, 0.5 * g->lw * g->ctm_scale) || !specks_begin(rc, g->sr, g->sg, g->sb)) return false;
    for (size_t si = 0; si < rc->path.subs_len; si++) {
        const pgb_subpath *sp = &rc->path.subs[si];
        speck s[4];
        if (sp->count > 1 || sp->closed) specks_add(rc, s, (size_t)specks_of_line(rc->speck_tab, rc->path.pts + sp->start, sp->count, g->ctm, W, H, s));
    }
    return true;
}

/* A tiny upright rectangle, filled with a fine round pen at hand: part of the same drawing as its dots */
static bool try_fill_speck(render_ctx *rc, const gs_state *g) {
    const int W = rc->surf->w, H = rc->surf->h;
    double b[4];
    if (g->line_cap != 1 || rc->path.subs_len != 1 || rc->grp || rc->path.has_deferred_cubics || g->fill_is_pat ||
        g->bm != PGB_BM_NORMAL || g->ca < 0.999f || g->smask || !pen_is_fine(g, g->lw, W, H) ||
        !box_is_speck(rc->path.pts + rc->path.subs[0].start, rc->path.subs[0].count, g->ctm, b) ||
        !specks_begin(rc, g->fr, g->fg, g->fb)) return false;
    speck s[4];
    specks_add(rc, s, (size_t)specks_of_rect(b[0], b[1], b[2], b[3], W, H, s));
    return true;
}

static bool try_stroke_zero_len_dots(render_ctx *rc, const gs_state *g) {
    if (rc->grp || rc->path.has_deferred_cubics || rc->path.subs_len == 0) return false;
    for (size_t si = 0; si < rc->path.subs_len; si++) {
        const pgb_subpath *sp = &rc->path.subs[si];
        if (sp->count == 1) continue;
        if (sp->count >= 2) {
            const pgb_pt *pts = rc->path.pts + sp->start;
            bool all_eq = true;
            for (uint32_t k = 1; k < sp->count; k++) {
                if (pts[k].x != pts[0].x || pts[k].y != pts[0].y) { all_eq = false; break; }
            }
            if (all_eq) continue;
        }
        return false;
    }
    /* All subpaths are zero-length: ISO 32000-1 §8.4.3.3 draws filled circles ONLY for round cap (1 J) */
    if (g->line_cap != 1) return true;
    double wpx = g->lw * g->ctm_scale;
    if (wpx <= 0.0) wpx = PGB_THINNEST_PX;
    int W = rc->surf->w, H = rc->surf->h;
    if (g->bm == PGB_BM_NORMAL && g->CA >= 0.999f && !g->smask && g->dash_len == 0 &&
        wpx <= 8.0 && (int64_t)W * (int64_t)H <= PLANE_MOST_PX) {
        if (rc->stroke_len > 0) flush_stroke_batch(rc);
        uint8_t cr = pgb_f2u8(g->sr), cg = pgb_f2u8(g->sg), cb = pgb_f2u8(g->sb);
        if (rc->dot_active && (rc->dot_specks || rc->dot_r != cr || rc->dot_g != cg || rc->dot_b != cb)) {
            flush_dot_batch(rc);
        }
        if (!rc->dot_mask) {
            rc->dot_mask = (uint16_t *)calloc((size_t)W * (size_t)H, sizeof(uint16_t));
            if (!rc->dot_mask) return false;
            rc->dot_y0 = H; rc->dot_y1 = 0;
            rc->dot_x0 = W; rc->dot_x1 = 0;
        }
        rc->dot_active = true;
        rc->dot_r = cr; rc->dot_g = cg; rc->dot_b = cb;
        float r4 = (float)(2.0 * wpx);
        float r2_16 = r4 * r4;
        float ma4 = (float)(g->ctm.a * 4.0), mb4 = (float)(g->ctm.b * 4.0);
        float mc4 = (float)(g->ctm.c * 4.0), md4 = (float)(g->ctm.d * 4.0);
        float me4 = (float)(g->ctm.e * 4.0 - 0.5), mf4 = (float)(g->ctm.f * 4.0 - 0.5);
        int cgx0, cgx1, cgy0, cgy1;
        dot_4x4_clip_bounds(W, H, g->clip_is_rect, g->clip_x0, g->clip_y0, g->clip_x1, g->clip_y1,
                            &cgx0, &cgx1, &cgy0, &cgy1);
        bool iso = ctm_is_isotropic(g->ctm);
        double r_u = (g->lw > 0.0) ? (0.5 * g->lw) : (0.5 * PGB_THINNEST_PX / (g->ctm_scale + 1e-18));
        float reach4 = iso ? r4 : (float)(4.0 * r_u * (fabs(g->ctm.a) + fabs(g->ctm.c)));
        for (size_t si = 0; si < rc->path.subs_len; si++) {
            const pgb_subpath *sp = &rc->path.subs[si];
            /* ISO 32000-1 §8.5.3.2: a lone unclosed moveto produces NO mark */
            if (sp->count == 1 && !sp->closed) continue;
            const pgb_pt pt = rc->path.pts[sp->start];
            float scx = ma4 * pt.x + mc4 * pt.y + me4;
            float scy = mb4 * pt.x + md4 * pt.y + mf4;
            /* columns touched, with a pixel to spare: colours that change at every dot must not sweep the whole page */
            float lo = (scx - reach4) * 0.25f - 1.0f, hi = (scx + reach4) * 0.25f + 2.0f;
            if (lo < (float)rc->dot_x0) rc->dot_x0 = lo > 0.0f ? (int)lo : 0;
            if (hi > (float)rc->dot_x1) rc->dot_x1 = hi < (float)W ? (int)hi + 1 : W;
            if (PGB_LIKELY(iso)) {
                stamp_dot_4x4_subpx(rc->dot_mask, W, scx, scy, r4, r2_16,
                                    cgx0, cgx1, cgy0, cgy1, &rc->dot_y0, &rc->dot_y1);
            } else {
                stamp_dot_4x4_ellipse(rc->dot_mask, W, scx, scy, g->ctm, r_u,
                                      cgx0, cgx1, cgy0, cgy1, &rc->dot_y0, &rc->dot_y1);
            }
        }
        return true;
    }
    /* General fallback (translucent, blend mode, smask, or large diameter > 8 px) -> draw_segment_analytic */
    return false;
}

/* Lines with round ends up to this wide go with the rest, and the wider ones by their outline */
#define THIN_CAP 4.0

/* More than one segment: they are painted once, all together, so where they meet or share a pixel is one coverage */
static inline bool stroke_is_many(const pgb_path *path) {
    size_t seg = 0;
    for (size_t si = 0; si < path->subs_len && seg < 2; si++) {
        const pgb_subpath *sp = &path->subs[si];
        if (sp->count >= 2) seg += sp->closed ? sp->count : sp->count - 1u; /* two points and back: joined at both */
    }
    return seg > 1;
}
/* A line of no length with round ends is a dot, which has no direction to go with the segments in */
static inline bool stroke_has_dots(const gs_state *g, const pgb_path *path) {
    for (size_t si = 0; g->line_cap == 1 && si < path->subs_len; si++) {
        const pgb_subpath *sp = &path->subs[si];
        const pgb_pt *const p = path->pts + sp->start;
        uint32_t k = 1;
        while (k < sp->count && p[k].x == p[0].x && p[k].y == p[0].y) k++;
        if (k >= sp->count && (sp->count > 1 || sp->closed)) return true;
    }
    return false;
}
/* Does a stroke have the same width whatever its direction? */
static inline bool stroke_is_even(const gs_state *g) {
    double l1 = g->ctm.a * g->ctm.a + g->ctm.b * g->ctm.b, l2 = g->ctm.c * g->ctm.c + g->ctm.d * g->ctm.d;
    return g->lw <= 0.0 || (fabs(l1 - l2) <= 4e-3 * (l1 + l2) && fabs(g->ctm.a * g->ctm.c + g->ctm.b * g->ctm.d) <= 2e-3 * (l1 + l2));
}
/* Under a CTM that stretches, single segments with flat ends that still come out as rectangles */
static bool stroke_is_boxes(const gs_state *g, const pgb_path *path) {
    if (g->line_cap != 0) return false;
    for (size_t si = 0; si < path->subs_len; si++) {
        const pgb_subpath *sp = &path->subs[si];
        if (sp->count < 2) continue;
        if (sp->count > 2 || sp->closed) return false;
        const pgb_pt *p = path->pts + sp->start;
        double dx = p[1].x - p[0].x, dy = p[1].y - p[0].y;
        double ax = g->ctm.a * dx + g->ctm.c * dy, ay = g->ctm.b * dx + g->ctm.d * dy;
        double nx = g->ctm.c * dx - g->ctm.a * dy, ny = g->ctm.d * dx - g->ctm.b * dy;
        if (!(fabs(ax * nx + ay * ny) <= 1e-3 * sqrt((ax * ax + ay * ay) * (nx * nx + ny * ny)))) return false;
    }
    return true;
}
/* Width on the page of the stroke of one of those segments */
static inline double stroke_box_width(const gs_state *g, double dx, double dy) {
    double nx = g->ctm.c * dx - g->ctm.a * dy, ny = g->ctm.d * dx - g->ctm.b * dy;
    return g->lw * sqrt((nx * nx + ny * ny) / (dx * dx + dy * dy + 1e-300));
}


/* Whether a device rectangle leaves the whole visible part of the clip inside */
static bool mask_inside_rect(pgb_mask_ref *m, int w, int h, float x0, float y0, float x1, float y1) {
    (void)w; (void)h;
    if (m->bw <= 0 || m->bh <= 0) return true;
    if (x0 <= (float)m->x0 && y0 <= (float)m->y0 &&
        x1 >= (float)(m->x0 + m->bw) && y1 >= (float)(m->y0 + m->bh)) return true;
    if (!m->has_box) {
        int bw = m->bw, bh = m->bh;
        int bx0 = bw, by0 = bh, bx1 = 0, by1 = 0;
        for (int y = 0; y < bh; y++) {
            if (m->flat && y == 2) y = bh - 1;
            const uint8_t *row = mask_ref_row(m, y);
            int a = 0, b = bw;
            while (a + 8 <= bw) {
                uint64_t v;
                memcpy(&v, row + a, 8);
                if (v) break;
                a += 8;
            }
            while (a < bw && !row[a]) a++;
            if (a == bw) continue;
            while (!row[b - 1]) b--;
            if (a < bx0) bx0 = a;
            if (b > bx1) bx1 = b;
            if (by0 == bh) by0 = y;
            by1 = y + 1;
        }
        if (bx0 >= bx1) {
            m->box[0] = m->box[1] = m->box[2] = m->box[3] = 0;
        } else {
            m->box[0] = m->x0 + bx0; m->box[1] = m->y0 + by0;
            m->box[2] = m->x0 + bx1; m->box[3] = m->y0 + by1;
        }
        m->has_box = true;
    }
    if (m->box[0] >= m->box[2]) return true;
    return x0 <= (float)m->box[0] && y0 <= (float)m->box[1] && x1 >= (float)m->box[2] && y1 >= (float)m->box[3];
}

enum { OUTLINE_KEY_PTS = 4096 };
static bool outline_key_of(const pgb_path *path, pgb_mat ctm, bool eo, outline_key *key) {
    if (path->pts_len == 0 || path->pts_len > OUTLINE_KEY_PTS || path->has_deferred_cubics) return false;
    float rect[4];
    if (path_is_axis_aligned_rect(path, ctm, &rect[0], &rect[1], &rect[2], &rect[3])) {
        /* A rectangle is the same outline however it was written */
        key->a = 0x52454354u;
        key->b = 0;
        for (int i = 0; i < 4; i++) key->b = (key->b ^ (uint64_t)llrint(pgb_clampd(rect[i] * 64.0, -1e15, 1e15))) * 0x100000001B3ULL;
        return true;
    }
    uint64_t a = eo ? 0x9E3779B97F4A7C15ULL : 0xC2B2AE3D27D4EB4FULL, b = path->subs_len;
    for (size_t si = 0; si < path->subs_len; si++) {
        const pgb_subpath *sp = &path->subs[si];
        a = (a ^ sp->count) * 0x100000001B3ULL;
        for (uint32_t k = 0; k < sp->count; k++) {
            double x, y;
            pgb_mat_apply(ctm, path->pts[sp->start + k].x, path->pts[sp->start + k].y, &x, &y);
            const float f[2] = { (float)x, (float)y };
            uint64_t v;
            memcpy(&v, f, sizeof(v));
            a = (a ^ v) * 0x9FB21C651E98DF25ULL;
            a ^= a >> 32;
            b = (b + v) * 0xD6E8FEB86659FD93ULL;
            b ^= b >> 29;
        }
    }
    key->a = a;
    key->b = b;
    return true;
}

static inline int cover_at(const cover *c, int x, int y) {
    return x < c->x0 || y < c->y0 || x >= c->x1 || y >= c->y1 ? 0 : c->px[(size_t)(y - c->y0) * c->row + (size_t)(x - c->x0) * c->step];
}

/* What two clips let through of a pixel, when each one alone lets through a part of it. The parts are multiplied, which is right if
 * their edges have nothing to do with each other. But one that was cut within the other often goes along its edge, and then it is
 * the lesser part: so it is if one of them is within the other in all the pixels around */
static uint8_t cover_both(const pgb_surface *old, const cover *own, int x, int y) {
    enum { SLACK = 2 };
    const int a = pgb_surf_clip_px(old, x, y), b = cover_at(own, x, y);
    bool own_in = b <= a + SLACK, old_in = a <= b + SLACK;
    for (int k = 0; k < 9 && (own_in || old_in); k++) {
        const int px = x + k % 3 - 1, py = y + k / 3 - 1;
        if (k == 4 || px < 0 || py < 0 || px >= old->w || py >= old->h) continue;
        const int m = pgb_surf_clip_px(old, px, py), n = cover_at(own, px, py);
        own_in = own_in && n <= m + SLACK;
        old_in = old_in && m <= n + SLACK;
    }
    return (uint8_t)(own_in ? b : old_in ? a : (a * b + 127) / 255);
}

static bool rim_in_box(pgb_mask_ref *m, int x0, int y0, int x1, int y1) {
    pgb_rim *const rim = pgb_mask_ref_rim(m);
    if (!rim) return false;
    for (int y = PGB_MAX(y0, rim->y0); y < PGB_MIN(y1, rim->y0 + rim->h); y++) {
        const pgb_rim_px *end;
        for (const pgb_rim_px *i = pgb_rim_row(rim, y - rim->y0, &end); i < end; i++)
            if ((int)i->x >= x0 && (int)i->x < x1) return true;
    }
    return false;
}

/* `m`, not flat, is cut by the clip of the surface */
static void mask_meet(const pgb_surface *s, pgb_mask_ref *m) {
    typedef struct both { size_t at; uint8_t v; } both;
    both *list = NULL;
    size_t n = 0, cap = 0;
    const cover own = { m->data, (size_t)m->bw, 1, m->x0, m->y0, m->x0 + m->bw, m->y0 + m->bh };
    pgb_rim *const rim = pgb_mask_ref_rim(s->clip_of);
    for (int y = PGB_MAX(own.y0, rim->y0); y < PGB_MIN(own.y1, rim->y0 + rim->h); y++) {
        const pgb_rim_px *end;
        for (const pgb_rim_px *i = pgb_rim_row(rim, y - rim->y0, &end); i < end; i++) {
            const int x = (int)i->x;
            if (x < own.x0 || x >= own.x1) continue;
            const size_t at = (size_t)(y - own.y0) * own.row + (size_t)(x - own.x0);
            if (m->data[at] == 0u || m->data[at] == 255u) continue;
            if (n == cap) {
                both *const more = (both *)realloc(list, (cap = cap * 2u + 256u) * sizeof(*list));
                if (!more) { cap = n; break; } /* it stays as the product */
                list = more;
            }
            list[n++] = (both){ at, cover_both(s, &own, x, y) };
        }
    }
    for (int y = 0; y < m->bh; y++) {
        int cx0 = 0, cx1 = 0;
        const uint8_t *const old = pgb_surf_clip_row(s, m->y0 + y, &cx0, &cx1);
        uint8_t *const row = m->data + (size_t)y * (size_t)m->bw;
        if (!old) { memset(row, 0, (size_t)m->bw); continue; }
        const uint8_t *const from = old + (m->x0 - cx0);
        for (int x = 0; x < m->bw; x++) row[x] = (uint8_t)((row[x] * from[x] + 127u) / 255u);
    }
    for (size_t i = 0; i < n; i++) m->data[list[i].at] = list[i].v;
    free(list);
}

static bool mask_has_cut(const pgb_mask_ref *m, outline_key key) {
    for (uint32_t i = 0; i < m->n_cut && i < 4; i++) if (m->cut[i].a == key.a && m->cut[i].b == key.b) return true;
    return false;
}

static inline void commit_clip_path_cow(render_ctx *rc, const pgb_path *cpath, pgb_mat ctm,
                                        bool eo, bool check_rect) {
    int W = rc->surf->w, H = rc->surf->h;
    bool had = (rc->surf->clip != NULL);
    float rx0 = 0.0f, ry0 = 0.0f, rx1 = 0.0f, ry1 = 0.0f;
    bool is_rect = check_rect && path_is_axis_aligned_rect(cpath, ctm, &rx0, &ry0, &rx1, &ry1);
    if (is_rect && rx0 <= 0.0f && ry0 <= 0.0f && rx1 >= (float)W && ry1 >= (float)H) return; /* the whole surface: nothing */
    const gs_state *cur = &rc->stk[rc->sp];
    if (had && is_rect && cur->clip_is_rect && rx0 <= cur->clip_x0 && ry0 <= cur->clip_y0 &&
        rx1 >= cur->clip_x1 && ry1 >= cur->clip_y1) return; /* contains the current clip: cuts nothing */
    if (is_rect && rc->clip_ref && mask_inside_rect(rc->clip_ref, W, H, rx0, ry0, rx1, ry1)) return;
    /* The coverage of two outlines is multiplied, which is right when their edges have nothing to do with each other.
     * Those of an outline with itself are the same, and its second time would only thin them out */
    outline_key key = { 0, 0 };
    const bool keyed = outline_key_of(cpath, ctm, eo, &key);
    if (keyed && rc->clip_ref && rc->surf->clip == rc->clip_ref->data && mask_has_cut(rc->clip_ref, key)) return;

    /* Compute tight device pixel box of the incoming clip path intersected with existing clip bounds */
    int px0 = 0, py0 = 0, px1 = W, py1 = H;
    if (is_rect) {
        px0 = (int)pgb_clampd(floor((double)rx0), 0.0, (double)W);
        py0 = (int)pgb_clampd(floor((double)ry0), 0.0, (double)H);
        px1 = (int)pgb_clampd(ceil((double)rx1), 0.0, (double)W);
        py1 = (int)pgb_clampd(ceil((double)ry1), 0.0, (double)H);
    } else if (cpath->pts_len == 0) {
        px0 = py0 = px1 = py1 = 0;
    } else {
        double minx = 1e30, miny = 1e30, maxx = -1e30, maxy = -1e30;
        bool all_fin = true;
        for (size_t i = 0; i < cpath->pts_len; i++) {
            double x, y;
            pgb_mat_apply(ctm, cpath->pts[i].x, cpath->pts[i].y, &x, &y);
            if (!isfinite(x) || !isfinite(y)) { all_fin = false; break; }
            if (x < minx) minx = x;
            if (x > maxx) maxx = x;
            if (y < miny) miny = y;
            if (y > maxy) maxy = y;
        }
        if (all_fin && minx <= maxx && miny <= maxy) {
            px0 = (int)pgb_clampd(floor(minx) - 1.0, 0.0, (double)W);
            py0 = (int)pgb_clampd(floor(miny) - 1.0, 0.0, (double)H);
            px1 = (int)pgb_clampd(ceil(maxx) + 1.0, 0.0, (double)W);
            py1 = (int)pgb_clampd(ceil(maxy) + 1.0, 0.0, (double)H);
        }
    }
    int ox0, oy0, ox1, oy1;
    pgb_surf_clip_bounds(rc->surf, &ox0, &oy0, &ox1, &oy1);
    int nx0 = PGB_MAX(ox0, px0), ny0 = PGB_MAX(oy0, py0);
    int nx1 = PGB_MIN(ox1, px1), ny1 = PGB_MIN(oy1, py1);
    int nbw = nx1 - nx0, nbh = ny1 - ny0;

    if (rc->dot_active || rc->stroke_len > 0) flush_stroke_batch(rc);

    if (nbw <= 0 || nbh <= 0) {
        mask_ref_release(rc->clip_ref);
        rc->clip_ref = mask_ref_alloc_box(0, 0, 0, 0);
        rc_apply_clip(rc);
        rc->stk[rc->sp].clip_is_rect = false;
        rc->surf_is_uniform = false;
        return;
    }

    pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)nx0, -(double)ny0 };
    pgb_mat sctm = (nx0 == 0 && ny0 == 0) ? ctm : pgb_mat_mul(ctm, shift);
    static const uint32_t none[PGB_RIM_UP];
    uint32_t from_up[PGB_RIM_UP];
    pgb_mask_ref *const from = rc->surf->clip_of;
    const uint32_t from_id = from ? from->id : 0u;
    memcpy(from_up, from ? from->up : none, sizeof(from_up));

    /* Two rectangles leave another one */
    pgb_path meet;
    const bool all_rects = had && is_rect && cur->clip_is_rect;
    if (all_rects) {
        pgb_path_init(&meet);
        const double x0 = PGB_MAX(rx0, cur->clip_x0) - (double)nx0, x1 = PGB_MIN(rx1, cur->clip_x1) - (double)nx0;
        const double y0 = PGB_MAX(ry0, cur->clip_y0) - (double)ny0, y1 = PGB_MIN(ry1, cur->clip_y1) - (double)ny0;
        pgb_path_moveto(&meet, x0, y0);
        pgb_path_lineto(&meet, x1, y0);
        pgb_path_lineto(&meet, x1, y1);
        pgb_path_lineto(&meet, x0, y1);
        pgb_path_close(&meet);
        pgb_path_ensure_flat(&meet);
        cpath = &meet;
        sctm = pgb_mat_ident();
        eo = false;
    }
    const bool cuts = had && !all_rects; /* what there was, too, must let it through */
    const bool meets = cuts && from && rim_in_box(from, nx0, ny0, nx1, ny1);

    pgb_mask_ref *flat = NULL;
    if ((size_t)nbw * (size_t)nbh >= FLAT_FROM && nbh > 3 && (!cuts || rc->surf->clip_flat) && (flat = mask_ref_alloc_flat(nx0, ny0, nbw, nbh)) &&
        !(cuts ? surf_cut_flat(rc->surf, cpath, sctm, nx0, ny0, nbw, nbh, flat->data) : pgb_raster_clip_mask_flat(cpath, sctm, nbw, nbh, flat->data, false))) {
        mask_ref_release(flat);
        flat = NULL;
    }
    if (!flat && !meets && rc->clip_ref && rc->clip_ref->refs == 1 && !rc->clip_ref->flat &&
        rc->clip_ref->x0 == nx0 && rc->clip_ref->y0 == ny0 &&
        rc->clip_ref->bw == nbw && rc->clip_ref->bh == nbh) {
        rc->clip_ref->has_box = false;
        mask_drop_rim(rc->clip_ref);
        pgb_raster_clip_mask_mt(cpath, sctm, eo, nbw, nbh, rc->clip_ref->data, cuts, rc->nthreads);
        mask_comes_from(rc->clip_ref, from_id, from_up, keyed && (from || !had) ? &key : NULL);
        rc_apply_clip(rc);
    } else {
        pgb_mask_ref *nm = flat ? flat : mask_ref_alloc_box(nx0, ny0, nbw, nbh);
        if (!nm) { if (all_rects) pgb_path_free(&meet); return; }
        if (cuts && !flat && !meets) surf_copy_clip_subrect(rc->surf, nx0, ny0, nbw, nbh, nm->data);
        if (!flat) pgb_raster_clip_mask_mt(cpath, sctm, eo, nbw, nbh, nm->data, cuts && !meets, rc->nthreads);
        if (meets && !flat) mask_meet(rc->surf, nm);
        if (rc->clip_ref && rc->clip_ref->flat == nm->flat &&
            rc->clip_ref->x0 == nx0 && rc->clip_ref->y0 == ny0 &&
            rc->clip_ref->bw == nbw && rc->clip_ref->bh == nbh &&
            memcmp(rc->clip_ref->data, nm->data, nm->size) == 0) {
            /* Nothing new was cut off: keep sharing the outer mask */
            mask_ref_release(nm);
        } else {
            if (rc->clip_ref) {
                memcpy(nm->cut, rc->clip_ref->cut, sizeof(nm->cut));
                nm->n_cut = rc->clip_ref->n_cut;
            }
            mask_comes_from(nm, from_id, from_up, keyed && (from || !had) ? &key : NULL);
            mask_ref_release(rc->clip_ref);
            rc->clip_ref = nm;
            rc_apply_clip(rc);
        }
    }
    if (all_rects) pgb_path_free(&meet);
    if (rc->clip_ref) {
        if (keyed) rc->clip_ref->cut[rc->clip_ref->n_cut++ & 3u] = key;
        gs_state *g = &rc->stk[rc->sp];
        if (!had && is_rect) {
            g->clip_is_rect = true;
            g->clip_x0 = rx0; g->clip_y0 = ry0;
            g->clip_x1 = rx1; g->clip_y1 = ry1;
        } else if (had && g->clip_is_rect && is_rect) {
            if (rx0 > g->clip_x0) g->clip_x0 = rx0;
            if (ry0 > g->clip_y0) g->clip_y0 = ry0;
            if (rx1 < g->clip_x1) g->clip_x1 = rx1;
            if (ry1 < g->clip_y1) g->clip_y1 = ry1;
        } else {
            g->clip_is_rect = false;
        }
        if (rc->clip_ref->bw > 0) mask_is_rect(rc->clip_ref, g->clip_is_rect, g->clip_x0, g->clip_y0, g->clip_x1, g->clip_y1);
    }
    rc->surf_is_uniform = false;
}

static void commit_text_clip(render_ctx *rc) {
    if (!rc->has_text_clip) return;
    rc->has_text_clip = false;
    if (rc->text_clip_path.subs_len > 0) {
        materialize_lt_if_active(rc, true);
        flush_stroke_batch(rc);
        pgb_path_ensure_flat(&rc->text_clip_path);
        commit_clip_path_cow(rc, &rc->text_clip_path, pgb_mat_ident(), false, false);
    }
    pgb_path_reset(&rc->text_clip_path);
}

static pgb_mat dict_matrix(pgb_doc *doc, const pgb_obj *dict) {
    pgb_mat m = pgb_mat_ident();
    pgb_dict_mat(doc, dict, "Matrix", &m);
    return m;
}

typedef struct tile_cell {
    render_ctx *rc;
    const pgb_obj *res;
    uint8_t *code;
    size_t clen;
    double bbox[4], xs, ys;
    bool uncolored;
    float r, g, b;
} tile_cell;

/* Draws one copy of the cell, clipped to its /BBox */
static void tile_cell_draw(const tile_cell *t, pgb_surface *surf, pgb_mat m, uint8_t *clip_buf) {
    double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
    for (int i = 0; i < 4; i++) {
        double x, y;
        pgb_mat_apply(m, t->bbox[(i & 1) ? 2 : 0], t->bbox[(i & 2) ? 3 : 1], &x, &y);
        x0 = fmin(x0, x); x1 = fmax(x1, x);
        y0 = fmin(y0, y); y1 = fmax(y1, y);
    }
    if (x1 <= 0 || y1 <= 0 || x0 >= surf->w || y0 >= surf->h) return;
    bool aligned = (fabs(m.b) < 1e-9 && fabs(m.c) < 1e-9) || (fabs(m.a) < 1e-9 && fabs(m.d) < 1e-9);
    bool covers = aligned && x0 <= 0.01 && y0 <= 0.01 && x1 >= surf->w - 0.01 && y1 >= surf->h - 0.01;
    if (!covers) {
        pgb_path box;
        pgb_path_init(&box);
        pgb_path_rect(&box, t->bbox[0], t->bbox[1], t->bbox[2] - t->bbox[0], t->bbox[3] - t->bbox[1]);
        memset(clip_buf, 0, (size_t)surf->w * (size_t)surf->h);
        pgb_raster_clip_mask(&box, m, false, surf->w, surf->h, clip_buf, false);
        pgb_path_free(&box);
        pgb_surf_set_clip_full(surf, clip_buf);
    }
    exec_cell(t->rc->doc, t->res, t->code, t->clen, m, surf, t->r, t->g, t->b, 1.0f, PGB_BM_NORMAL, NULL,
              t->rc->nthreads, t->rc->depth, t->uncolored, t->rc->as_shape, t->rc->letter);
    pgb_surf_clear_clip(surf);
}

typedef struct tile_x_tap {
    uint16_t ix0, jx0, ix1, jx1;
    uint16_t fx0, fx1;
} tile_x_tap;

typedef struct tile_sample_ctx {
    const pgb_surface *tex;
    pgb_surface *dst;
    const uint8_t *mask;
    int mask_x0, mask_y0, mask_w;
    bool direct_over;
    uint32_t alpha_u8;
    pgb_mat dev_to_tex;
    px_box box;
    const tile_x_tap *x_taps;
} tile_sample_ctx;

static inline double tile_wrap(double u, double period, double inv_period) {
    u -= floor(u * inv_period) * period;
    if (u < 0.0) u += period;
    if (u >= period) u -= period;
    return u;
}

static inline uint32_t tile_div255(uint32_t v) {
    uint32_t t = v + 128u;
    return (t + (t >> 8)) >> 8;
}

static inline void tile_bilinear_tap(const uint8_t *r0, const uint8_t *r1,
                                     int ix, int jx, uint32_t fx, uint32_t fy,
                                     uint32_t acc[4]) {
    uint32_t ifx = 256u - fx, ify = 256u - fy;
    const uint8_t *p00 = r0 + (size_t)ix * 4u, *p10 = r0 + (size_t)jx * 4u;
    const uint8_t *p01 = r1 + (size_t)ix * 4u, *p11 = r1 + (size_t)jx * 4u;
    for (int k = 0; k < 4; k++) {
        uint32_t a = (uint32_t)p00[k] * ifx + (uint32_t)p10[k] * fx;
        uint32_t b = (uint32_t)p01[k] * ifx + (uint32_t)p11[k] * fx;
        acc[k] += (a * ify + b * fy + 32768u) >> 16;
    }
}

static inline void tile_write_rgba(uint8_t *out, uint32_t sr, uint32_t sg, uint32_t sb, uint32_t sa,
                                   bool direct_over, uint32_t m, uint32_t alpha_u8) {
    if (!direct_over) {
        out[0] = (uint8_t)sr; out[1] = (uint8_t)sg; out[2] = (uint8_t)sb; out[3] = (uint8_t)sa;
        return;
    }
    if (sa == 0u) return;
    uint32_t eff = (m == 255u) ? alpha_u8 : tile_div255(m * alpha_u8);
    if (eff == 0u) return;
    if (eff < 255u) {
        sr = tile_div255(sr * eff);
        sg = tile_div255(sg * eff);
        sb = tile_div255(sb * eff);
        sa = tile_div255(sa * eff);
    }
    if (sa == 255u) {
        out[0] = (uint8_t)sr; out[1] = (uint8_t)sg; out[2] = (uint8_t)sb; out[3] = 255u;
    } else if (sa > 0u) {
        uint32_t inv = 255u - sa;
        uint32_t dr = sr + tile_div255((uint32_t)out[0] * inv);
        uint32_t dg = sg + tile_div255((uint32_t)out[1] * inv);
        uint32_t db = sb + tile_div255((uint32_t)out[2] * inv);
        uint32_t da = sa + tile_div255((uint32_t)out[3] * inv);
        out[0] = (uint8_t)(dr > 255u ? 255u : dr);
        out[1] = (uint8_t)(dg > 255u ? 255u : dg);
        out[2] = (uint8_t)(db > 255u ? 255u : db);
        out[3] = (uint8_t)(da > 255u ? 255u : da);
    }
}

static inline void tile_write_px(uint8_t *out, const uint32_t acc[4],
                                 bool direct_over, uint32_t m, uint32_t alpha_u8) {
    tile_write_rgba(out, (acc[0] + 2u) >> 2, (acc[1] + 2u) >> 2,
                    (acc[2] + 2u) >> 2, (acc[3] + 2u) >> 2, direct_over, m, alpha_u8);
}

static inline bool tile_u64_zero(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v == 0u;
}

static void tile_sample_task(int band, int wid, void *v) {
    (void)wid;
    const tile_sample_ctx *c = (const tile_sample_ctx *)v;
    int y1 = c->box.y0 + (band + 1) * 16;
    if (y1 > c->box.y1) y1 = c->box.y1;
    const int W = c->tex->w, H = c->tex->h;
    const double dW = (double)W, dH = (double)H;
    const double invW = 1.0 / dW, invH = 1.0 / dH;
    const pgb_mat m = c->dev_to_tex;
    const bool aa = (fabs(m.b) < 1e-9 && fabs(m.c) < 1e-9);
    const bool inc_u = (fabs(m.a) < dW);
    const bool inc_uv = (fabs(m.a) < dW && fabs(m.b) < dH);

    if (aa) {
        uint16_t v_stk[512 * 8];
        uint16_t *v_buf = NULL;
        if (c->x_taps && W <= 2048) {
            v_buf = (W <= 512) ? v_stk : (uint16_t *)malloc((size_t)W * 8u * sizeof(uint16_t));
        }
        uint16_t *v0 = v_buf;
        uint16_t *v1 = v_buf ? (v_buf + (size_t)W * 4u) : NULL;
        const bool direct_opaque = c->direct_over && c->alpha_u8 == 255u;

        const int mx0 = c->mask_x0;
        for (int y = c->box.y0 + band * 16; y < y1; y++) {
            const uint8_t *mrow = c->mask ? (c->mask + (size_t)(y - c->mask_y0) * (size_t)c->mask_w) : NULL;
            int rx0 = c->box.x0, rx1 = c->box.x1;
            if (mrow) {
                while (rx0 + 8 <= rx1 && tile_u64_zero(mrow + (rx0 - mx0))) rx0 += 8;
                while (rx0 < rx1 && mrow[rx0 - mx0] == 0u) rx0++;
                if (rx0 >= rx1) continue;
                while (rx1 - 8 >= rx0 && tile_u64_zero(mrow + (rx1 - 8 - mx0))) rx1 -= 8;
                while (rx1 > rx0 && mrow[rx1 - 1 - mx0] == 0u) rx1--;
                if (rx0 >= rx1) continue;
            }
            uint8_t *dst_row = c->dst->rgba + (size_t)y * (size_t)c->dst->w * 4u;
            double v0y = tile_wrap(m.d * (y + 0.25) + m.f - 0.5, dH, invH);
            double v1y = tile_wrap(m.d * (y + 0.75) + m.f - 0.5, dH, invH);
            int iy0 = (int)v0y; if (iy0 >= H) iy0 = 0;
            int iy1 = (int)v1y; if (iy1 >= H) iy1 = 0;
            int jy0 = (iy0 + 1 < H) ? (iy0 + 1) : 0;
            int jy1 = (iy1 + 1 < H) ? (iy1 + 1) : 0;
            uint32_t fy0 = (uint32_t)((v0y - iy0) * 256.0 + 0.5); if (fy0 > 256u) fy0 = 256u;
            uint32_t fy1 = (uint32_t)((v1y - iy1) * 256.0 + 0.5); if (fy1 > 256u) fy1 = 256u;
            const uint8_t *r00 = c->tex->rgba + (size_t)iy0 * (size_t)W * 4u;
            const uint8_t *r01 = c->tex->rgba + (size_t)jy0 * (size_t)W * 4u;
            const uint8_t *r10 = c->tex->rgba + (size_t)iy1 * (size_t)W * 4u;
            const uint8_t *r11 = c->tex->rgba + (size_t)jy1 * (size_t)W * 4u;

            /* Separable vertical pre-blend over the W texels of the period, then SIMD horizontal taps */
            if (v_buf && (rx1 - rx0) >= 16) {
                const uint32_t ify0 = 256u - fy0, ify1 = 256u - fy1;
                uint16_t or_a = 0;
                for (int u = 0; u < W; u++) {
                    const uint8_t *a0 = r00 + (size_t)u * 4u, *a1 = r01 + (size_t)u * 4u;
                    const uint8_t *b0 = r10 + (size_t)u * 4u, *b1 = r11 + (size_t)u * 4u;
                    uint16_t *d0 = v0 + (size_t)u * 4u, *d1 = v1 + (size_t)u * 4u;
                    d0[0] = (uint16_t)((uint32_t)a0[0] * ify0 + (uint32_t)a1[0] * fy0);
                    d0[1] = (uint16_t)((uint32_t)a0[1] * ify0 + (uint32_t)a1[1] * fy0);
                    d0[2] = (uint16_t)((uint32_t)a0[2] * ify0 + (uint32_t)a1[2] * fy0);
                    d0[3] = (uint16_t)((uint32_t)a0[3] * ify0 + (uint32_t)a1[3] * fy0);
                    d1[0] = (uint16_t)((uint32_t)b0[0] * ify1 + (uint32_t)b1[0] * fy1);
                    d1[1] = (uint16_t)((uint32_t)b0[1] * ify1 + (uint32_t)b1[1] * fy1);
                    d1[2] = (uint16_t)((uint32_t)b0[2] * ify1 + (uint32_t)b1[2] * fy1);
                    d1[3] = (uint16_t)((uint32_t)b0[3] * ify1 + (uint32_t)b1[3] * fy1);
                    or_a = (uint16_t)(or_a | d0[3] | d1[3]);
                }
                if (or_a == 0u) continue;
                uint64_t ref0, ref1;
                memcpy(&ref0, v0, 8);
                memcpy(&ref1, v1, 8);
                bool same = true;
                for (int u = 1; u < W; u++) {
                    uint64_t q0, q1;
                    memcpy(&q0, v0 + (size_t)u * 4u, 8);
                    memcpy(&q1, v1 + (size_t)u * 4u, 8);
                    if (q0 != ref0 || q1 != ref1) { same = false; break; }
                }
                if (same) {
                    uint32_t sr = (2u * ((((uint32_t)v0[0] * 256u + 32768u) >> 16) + (((uint32_t)v1[0] * 256u + 32768u) >> 16)) + 2u) >> 2;
                    uint32_t sg = (2u * ((((uint32_t)v0[1] * 256u + 32768u) >> 16) + (((uint32_t)v1[1] * 256u + 32768u) >> 16)) + 2u) >> 2;
                    uint32_t sb = (2u * ((((uint32_t)v0[2] * 256u + 32768u) >> 16) + (((uint32_t)v1[2] * 256u + 32768u) >> 16)) + 2u) >> 2;
                    uint32_t sa = (2u * ((((uint32_t)v0[3] * 256u + 32768u) >> 16) + (((uint32_t)v1[3] * 256u + 32768u) >> 16)) + 2u) >> 2;
                    uint8_t *out = dst_row + (size_t)rx0 * 4u;
                    if (!mrow && (!c->direct_over || (direct_opaque && sa == 255u))) {
                        uint8_t px4[4] = { (uint8_t)sr, (uint8_t)sg, (uint8_t)sb, (uint8_t)sa };
                        for (int x = rx0; x < rx1; x++, out += 4) memcpy(out, px4, 4);
                    } else {
                        for (int x = rx0; x < rx1; x++, out += 4) {
                            uint32_t mv = mrow ? mrow[x - mx0] : 255u;
                            if (mv == 0u) continue;
                            tile_write_rgba(out, sr, sg, sb, sa, c->direct_over, mv, c->alpha_u8);
                        }
                    }
                    continue;
                }

                const tile_x_tap *taps = c->x_taps + (rx0 - c->box.x0);
                uint8_t *out = dst_row + (size_t)rx0 * 4u;
                for (int x = rx0; x < rx1;) {
                    if (mrow) {
                        if (mrow[x - mx0] == 0u) {
                            int x0 = x;
                            while (x + 8 <= rx1 && tile_u64_zero(mrow + (x - mx0))) x += 8;
                            while (x < rx1 && mrow[x - mx0] == 0u) x++;
                            int skip = x - x0;
                            taps += skip;
                            out += (size_t)skip * 4u;
                            if (x >= rx1) break;
                        }
                    }
                    const tile_x_tap t = *taps++;
                    uint32_t px[4];
#if PGB_AVX2
                    __m128i p0 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(v0 + (size_t)t.ix0 * 4u)),
                                                    _mm_loadl_epi64((const __m128i *)(v1 + (size_t)t.ix0 * 4u)));
                    __m128i q0 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(v0 + (size_t)t.jx0 * 4u)),
                                                    _mm_loadl_epi64((const __m128i *)(v1 + (size_t)t.jx0 * 4u)));
                    __m128i p1 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(v0 + (size_t)t.ix1 * 4u)),
                                                    _mm_loadl_epi64((const __m128i *)(v1 + (size_t)t.ix1 * 4u)));
                    __m128i q1 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)(v0 + (size_t)t.jx1 * 4u)),
                                                    _mm_loadl_epi64((const __m128i *)(v1 + (size_t)t.jx1 * 4u)));
                    __m256i half16 = _mm256_set1_epi32(32768);
                    __m256i s0 = _mm256_srli_epi32(_mm256_add_epi32(
                        _mm256_add_epi32(_mm256_mullo_epi32(_mm256_cvtepu16_epi32(p0), _mm256_set1_epi32(256 - (int)t.fx0)),
                                         _mm256_mullo_epi32(_mm256_cvtepu16_epi32(q0), _mm256_set1_epi32((int)t.fx0))), half16), 16);
                    __m256i s1 = _mm256_srli_epi32(_mm256_add_epi32(
                        _mm256_add_epi32(_mm256_mullo_epi32(_mm256_cvtepu16_epi32(p1), _mm256_set1_epi32(256 - (int)t.fx1)),
                                         _mm256_mullo_epi32(_mm256_cvtepu16_epi32(q1), _mm256_set1_epi32((int)t.fx1))), half16), 16);
                    __m256i tot = _mm256_add_epi32(s0, s1);
                    __m128i acc4 = _mm_add_epi32(_mm256_castsi256_si128(tot), _mm256_extracti128_si256(tot, 1));
                    acc4 = _mm_srli_epi32(_mm_add_epi32(acc4, _mm_set1_epi32(2)), 2);
                    _mm_storeu_si128((__m128i *)px, acc4);
#elif PGB_ARM64
                    uint16x4_t a0 = vld1_u16(v0 + (size_t)t.ix0 * 4u), b0 = vld1_u16(v0 + (size_t)t.jx0 * 4u);
                    uint16x4_t a1 = vld1_u16(v0 + (size_t)t.ix1 * 4u), b1 = vld1_u16(v0 + (size_t)t.jx1 * 4u);
                    uint16x4_t c0 = vld1_u16(v1 + (size_t)t.ix0 * 4u), d0 = vld1_u16(v1 + (size_t)t.jx0 * 4u);
                    uint16x4_t c1 = vld1_u16(v1 + (size_t)t.ix1 * 4u), d1 = vld1_u16(v1 + (size_t)t.jx1 * 4u);
                    uint16_t ifx0 = (uint16_t)(256u - t.fx0), ifx1 = (uint16_t)(256u - t.fx1);
                    uint32x4_t t00 = vrshrq_n_u32(vmlal_n_u16(vmull_n_u16(a0, ifx0), b0, t.fx0), 16);
                    uint32x4_t t01 = vrshrq_n_u32(vmlal_n_u16(vmull_n_u16(a1, ifx1), b1, t.fx1), 16);
                    uint32x4_t t10 = vrshrq_n_u32(vmlal_n_u16(vmull_n_u16(c0, ifx0), d0, t.fx0), 16);
                    uint32x4_t t11 = vrshrq_n_u32(vmlal_n_u16(vmull_n_u16(c1, ifx1), d1, t.fx1), 16);
                    vst1q_u32(px, vrshrq_n_u32(vaddq_u32(vaddq_u32(t00, t01), vaddq_u32(t10, t11)), 2));
#else
                    uint32_t ifx0 = 256u - t.fx0, ifx1 = 256u - t.fx1;
                    const uint16_t *p00 = v0 + (size_t)t.ix0 * 4u, *p01 = v0 + (size_t)t.jx0 * 4u;
                    const uint16_t *p10 = v0 + (size_t)t.ix1 * 4u, *p11 = v0 + (size_t)t.jx1 * 4u;
                    const uint16_t *q00 = v1 + (size_t)t.ix0 * 4u, *q01 = v1 + (size_t)t.jx0 * 4u;
                    const uint16_t *q10 = v1 + (size_t)t.ix1 * 4u, *q11 = v1 + (size_t)t.jx1 * 4u;
                    for (int k = 0; k < 4; k++) {
                        uint32_t s = (((uint32_t)p00[k] * ifx0 + (uint32_t)p01[k] * t.fx0 + 32768u) >> 16)
                                   + (((uint32_t)p10[k] * ifx1 + (uint32_t)p11[k] * t.fx1 + 32768u) >> 16)
                                   + (((uint32_t)q00[k] * ifx0 + (uint32_t)q01[k] * t.fx0 + 32768u) >> 16)
                                   + (((uint32_t)q10[k] * ifx1 + (uint32_t)q11[k] * t.fx1 + 32768u) >> 16);
                        px[k] = (s + 2u) >> 2;
                    }
#endif
                    uint32_t mv = mrow ? mrow[x - mx0] : 255u;
                    if (direct_opaque && mv == 255u && px[3] == 255u) {
                        out[0] = (uint8_t)px[0]; out[1] = (uint8_t)px[1]; out[2] = (uint8_t)px[2]; out[3] = 255u;
                    } else {
                        tile_write_rgba(out, px[0], px[1], px[2], px[3], c->direct_over, mv, c->alpha_u8);
                    }
                    out += 4;
                    x++;
                }
                continue;
            }

            uint8_t *out = dst_row + (size_t)rx0 * 4u;
            bool have_u = false;
            double u0 = 0.0, u1 = 0.0;
            for (int x = rx0; x < rx1; x++, out += 4) {
                uint32_t mv = mrow ? mrow[x - mx0] : 255u;
                if (mv == 0u) { have_u = false; continue; }
                int ix0, jx0, ix1, jx1;
                uint32_t fx0, fx1;
                if (c->x_taps) {
                    const tile_x_tap t = c->x_taps[x - c->box.x0];
                    ix0 = t.ix0; jx0 = t.jx0; ix1 = t.ix1; jx1 = t.jx1;
                    fx0 = t.fx0; fx1 = t.fx1;
                } else {
                    if (!have_u || !inc_u) {
                        u0 = tile_wrap(m.a * (x + 0.25) + m.e - 0.5, dW, invW);
                        u1 = tile_wrap(m.a * (x + 0.75) + m.e - 0.5, dW, invW);
                        have_u = true;
                    } else {
                        u0 += m.a; if (u0 >= dW) u0 -= dW; else if (u0 < 0.0) u0 += dW;
                        u1 += m.a; if (u1 >= dW) u1 -= dW; else if (u1 < 0.0) u1 += dW;
                    }
                    ix0 = (int)u0; if (ix0 >= W) ix0 = 0;
                    ix1 = (int)u1; if (ix1 >= W) ix1 = 0;
                    jx0 = (ix0 + 1 < W) ? (ix0 + 1) : 0;
                    jx1 = (ix1 + 1 < W) ? (ix1 + 1) : 0;
                    fx0 = (uint32_t)((u0 - ix0) * 256.0 + 0.5); if (fx0 > 256u) fx0 = 256u;
                    fx1 = (uint32_t)((u1 - ix1) * 256.0 + 0.5); if (fx1 > 256u) fx1 = 256u;
                }
                uint32_t acc[4] = { 0, 0, 0, 0 };
                tile_bilinear_tap(r00, r01, ix0, jx0, fx0, fy0, acc);
                tile_bilinear_tap(r00, r01, ix1, jx1, fx1, fy0, acc);
                tile_bilinear_tap(r10, r11, ix0, jx0, fx0, fy1, acc);
                tile_bilinear_tap(r10, r11, ix1, jx1, fx1, fy1, acc);
                tile_write_px(out, acc, c->direct_over, mv, c->alpha_u8);
            }
        }
        if (v_buf && v_buf != v_stk) free(v_buf);
        return;
    }

    static const double sx[4] = { 0.25, 0.75, 0.25, 0.75 };
    static const double sy[4] = { 0.25, 0.25, 0.75, 0.75 };
    const int mx0 = c->mask_x0;
    for (int y = c->box.y0 + band * 16; y < y1; y++) {
        const uint8_t *mrow = c->mask ? (c->mask + (size_t)(y - c->mask_y0) * (size_t)c->mask_w) : NULL;
        uint8_t *out = c->dst->rgba + ((size_t)y * (size_t)c->dst->w + (size_t)c->box.x0) * 4u;
        bool have_uv = false;
        double su[4] = {0}, sv[4] = {0};
        for (int x = c->box.x0; x < c->box.x1; x++, out += 4) {
            uint32_t mv = mrow ? mrow[x - mx0] : 255u;
            if (mv == 0u) { have_uv = false; continue; }
            uint32_t acc[4] = { 0, 0, 0, 0 };
            for (int s = 0; s < 4; s++) {
                double u, w;
                if (!have_uv || !inc_uv) {
                    pgb_mat_apply(m, x + sx[s], y + sy[s], &u, &w);
                    u = tile_wrap(u - 0.5, dW, invW);
                    w = tile_wrap(w - 0.5, dH, invH);
                    su[s] = u; sv[s] = w;
                } else {
                    u = su[s] + m.a; if (u >= dW) u -= dW; else if (u < 0.0) u += dW;
                    w = sv[s] + m.b; if (w >= dH) w -= dH; else if (w < 0.0) w += dH;
                    su[s] = u; sv[s] = w;
                }
                int ix = (int)u; if (ix >= W) ix = 0;
                int iy = (int)w; if (iy >= H) iy = 0;
                int jx = (ix + 1 < W) ? (ix + 1) : 0;
                int jy = (iy + 1 < H) ? (iy + 1) : 0;
                uint32_t fx = (uint32_t)((u - ix) * 256.0 + 0.5); if (fx > 256u) fx = 256u;
                uint32_t fy = (uint32_t)((w - iy) * 256.0 + 0.5); if (fy > 256u) fy = 256u;
                const uint8_t *r0 = c->tex->rgba + (size_t)iy * (size_t)W * 4u;
                const uint8_t *r1 = c->tex->rgba + (size_t)jy * (size_t)W * 4u;
                tile_bilinear_tap(r0, r1, ix, jx, fx, fy, acc);
            }
            have_uv = true;
            tile_write_px(out, acc, c->direct_over, mv, c->alpha_u8);
        }
    }
}

#include "pgb_turned.inc"

/* Each fx x fy pixels become one, their average */
static void shrink_whole(pgb_surface *s, int fx, int fy) {
    if (fx * fy == 1 || !s->rgba) return;
    const int w = s->w / fx, h = s->h / fy;
    const uint32_t n = (uint32_t)(fx * fy);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            uint32_t sum[4] = { n / 2u, n / 2u, n / 2u, n / 2u };
            for (int j = 0; j < fy; j++) {
                const uint8_t *p = s->rgba + ((size_t)(y * fy + j) * (size_t)s->w + (size_t)(x * fx)) * 4u;
                for (int i = 0; i < fx; i++, p += 4) for (int k = 0; k < 4; k++) sum[k] += p[k];
            }
            uint8_t *const out = s->rgba + ((size_t)y * (size_t)w + (size_t)x) * 4u; /* never past what is read next */
            for (int k = 0; k < 4; k++) out[k] = (uint8_t)(sum[k] / n);
        }
    }
    s->w = w;
    s->h = h;
}

/* Tiling pattern whose cell needs the whole interpreter (text, images, shadings, clips...).
 * When direct_dst is non-NULL and the tiled texture path is chosen, composites directly onto direct_dst
 * through mask (avoiding a full-page intermediate surface) and returns true. */
static bool render_tiling_general(render_ctx *rc, const pgb_obj *po, int num, pgb_mat base,
                                  const uint8_t *mask, int mx0, int my0, int mw, int mh,
                                  float r, float g, float b, pgb_surface *obj,
                                  pgb_surface *direct_dst, float direct_alpha) {
    /* The patterns being drawn, each within the one before: one that comes back to itself has no picture */
    static _Thread_local int open[16], n_open;
    if (rc->depth > 12 || n_open >= 16) return false;
    for (int i = 0; num > 0 && i < n_open; i++) if (open[i] == num) return false;
    pgb_surface *ref_surf = direct_dst ? direct_dst : obj;
    if (rc->depth > 2) {
        rc->doc->nested_area += (uint64_t)ref_surf->w * (uint64_t)ref_surf->h;
        if (++rc->doc->nested_cells > 4000 || rc->doc->nested_area > ((uint64_t)1 << 30)) return false;
    }
    tile_cell t;
    memset(&t, 0, sizeof(t));
    pgb_mat unused;
    parse_form_bbox_matrix(rc->doc, po, t.bbox, &unused);
    if (t.bbox[0] > t.bbox[2]) { double q = t.bbox[0]; t.bbox[0] = t.bbox[2]; t.bbox[2] = q; }
    if (t.bbox[1] > t.bbox[3]) { double q = t.bbox[1]; t.bbox[1] = t.bbox[3]; t.bbox[3] = q; }
    pgb_obj_as_num(pgb_dict_val(rc->doc, po, "XStep"), &t.xs);
    pgb_obj_as_num(pgb_dict_val(rc->doc, po, "YStep"), &t.ys);
    t.xs = fabs(t.xs);
    t.ys = fabs(t.ys);
    if (t.xs < 1e-9) t.xs = t.bbox[2] - t.bbox[0];
    if (t.ys < 1e-9) t.ys = t.bbox[3] - t.bbox[1];
    pgb_mat p2d = pgb_mat_mul(dict_matrix(rc->doc, po), base), d2p;
    pgb_surface probe = *ref_surf;
    if (mx0 == 0 && my0 == 0 && mw == ref_surf->w && mh == ref_surf->h)
        pgb_surf_set_clip_full(&probe, (uint8_t *)mask);
    else
        pgb_surf_set_clip_box(&probe, (uint8_t *)mask, mx0, my0, mw, mh, false);
    px_box box;
    if (!(t.xs > 1e-9) || !(t.ys > 1e-9) || !pgb_mat_invert(p2d, &d2p) || !clip_px_box(&probe, &box)) return true;
    if (pgb_decode_stream(rc->doc, po, rc->nthreads, &t.code, &t.clen) != 0) return true;
    int64_t paint = 1;
    pgb_obj_as_int(pgb_dict_val(rc->doc, po, "PaintType"), &paint);
    t.rc = rc;
    t.uncolored = paint == 2;
    if (t.uncolored) { t.r = r; t.g = g; t.b = b; }
    bool own = false;
    pgb_obj *res = form_resources(rc->doc, po, &own);
    t.res = res ? res : rc->resources;

    open[n_open++] = num;
    double u0 = 1e300, v0 = 1e300, u1 = -1e300, v1 = -1e300;
    for (int i = 0; i < 4; i++) {
        double u, v;
        pgb_mat_apply(d2p, (i & 1) ? box.x1 : box.x0, (i & 2) ? box.y1 : box.y0, &u, &v);
        u0 = fmin(u0, u); u1 = fmax(u1, u);
        v0 = fmin(v0, v); v1 = fmax(v1, v);
    }
    double ix0 = floor((u0 - t.bbox[2]) / t.xs) + 1, ix1 = ceil((u1 - t.bbox[0]) / t.xs) - 1;
    double iy0 = floor((v0 - t.bbox[3]) / t.ys) + 1, iy1 = ceil((v1 - t.bbox[1]) / t.ys) - 1;
    double nx = ix1 - ix0 + 1, ny = iy1 - iy0 + 1;
    size_t npx = (size_t)ref_surf->w * (size_t)ref_surf->h;
    double lx = hypot(p2d.a, p2d.b) * t.xs, ly = hypot(p2d.c, p2d.d) * t.ys;
    bool did_direct = false;
    if (nx >= 1 && ny >= 1 && (nx * ny <= 24 || lx * ly * 8 > (double)npx) && nx * ny <= 4096) {
        if (obj && obj->rgba) {
            /* Few copies: each one straight at its place, with no resampling */
            uint8_t *clip = (uint8_t *)malloc(npx);
            /* Counted apart: adding 1 to a place far enough away leaves it as it was */
            for (int j = 0; clip && j < (int)ny; j++) {
                for (int i = 0; i < (int)nx; i++) {
                    pgb_mat shift = { 1, 0, 0, 1, (ix0 + i) * t.xs, (iy0 + j) * t.ys };
                    tile_cell_draw(&t, obj, pgb_mat_mul(shift, p2d), clip);
                }
            }
            free(clip);
        }
    } else if (nx >= 1 && ny >= 1) {
        /* Many copies: one period of the plane as a texture that wraps around */
        double ss = lx < 256 && ly < 256 ? 4.0 : 2.0;
        int tw = (int)pgb_clampd(ceil(lx * ss), 1.0, 2048.0), th = (int)pgb_clampd(ceil(ly * ss), 1.0, 2048.0);
        bool keep=rc->field && !rc->depth && n_open==1 && !rc->doc->n_forms_open &&
                  num>0 && !po->u.stm.mem && paint==1 && res && res->type==PGB_OBJ_DICT &&
                  (size_t)tw*th<=262144u;
        bool hit=keep && rc->period_num==num && rc->period_off==po->u.stm.data_off &&
                 rc->period.w==tw && rc->period.h==th && rc->period.rgba;
        if (!hit && keep) { pgb_surface_free(&rc->period); rc->period_num=0; }
        /* So few texels do not tell where the marks are in it: drawn finer, and then reduced */
        const int fine_x = tw < 8 ? (31 + tw) / tw : 1, fine_y = th < 8 ? (31 + th) / th : 1;
        pgb_surface tex = hit ? rc->period : pgb_surface_create(tw * fine_x, th * fine_y, 0);
        uint8_t *clip = hit ? NULL : (uint8_t *)malloc((size_t)tex.w * (size_t)tex.h);
        if (tex.rgba && (hit || clip)) {
            pgb_mat to_tex = { tw / t.xs, 0, 0, th / t.ys, 0, 0 };
            double kx0 = floor(-t.bbox[2] / t.xs) + 1, kx1 = ceil((t.xs - t.bbox[0]) / t.xs) - 1;
            double ky0 = floor(-t.bbox[3] / t.ys) + 1, ky1 = ceil((t.ys - t.bbox[1]) / t.ys) - 1;
            double bounds[4];
            if ((kx1-kx0>=1 || ky1-ky0>=1) && support_bounds(t.code,t.clen,bounds)) {
                /* The mark, not the declared BBox, determines which translations
                 * can contribute. Retain both neighbouring periods at a seam. */
                kx0=fmax(kx0,floor(-bounds[2]/t.xs)-1);
                kx1=fmin(kx1,ceil((t.xs-bounds[0])/t.xs)+1);
                ky0=fmax(ky0,floor(-bounds[3]/t.ys)-1);
                ky1=fmin(ky1,ceil((t.ys-bounds[1])/t.ys)+1);
            }
            /* A box of many steps reaches the cell from as many places: all of them, as far as the work allows */
            const double most = pgb_clampd((double)(1 << 30) / ((double)tw * th + 64.0 * (double)t.clen), 17.0 * 17.0, 4096.0);
            double kx = pgb_clampd(kx1 - kx0 + 1, 0.0, most), ky = pgb_clampd(ky1 - ky0 + 1, 0.0, most);
            if (kx * ky > most) {
                const double side = floor(sqrt(most));
                if (kx <= side) ky = floor(most / kx);
                else if (ky <= side) kx = floor(most / ky);
                else kx = ky = side;
            }
            const pgb_mat to_fine = { to_tex.a * fine_x, 0, 0, to_tex.d * fine_y, 0, 0 };
            for (int j = 0; !hit && j < ky; j++) {
                for (int i = 0; i < kx; i++) {
                    pgb_mat shift = { 1, 0, 0, 1, (kx0 + i) * t.xs, (ky0 + j) * t.ys };
                    tile_cell_draw(&t, &tex, pgb_mat_mul(shift, to_fine), clip);
                }
            }
            if (!hit) shrink_whole(&tex, fine_x, fine_y);
            uint32_t au8 = (uint32_t)pgb_f2u8(direct_alpha);
            pgb_mat d2t = pgb_mat_mul(d2p, to_tex);
            tile_x_tap x_taps_stk[1024];
            tile_x_tap *x_taps = NULL;
            int span_x = box.x1 - box.x0;
            if (fabs(d2t.b) < 1e-9 && fabs(d2t.c) < 1e-9 && tw <= 2048 && span_x > 0) {
                x_taps = (span_x <= 1024) ? x_taps_stk : (tile_x_tap *)malloc((size_t)span_x * sizeof(tile_x_tap));
                if (x_taps) {
                    const double dW = (double)tw, invW = 1.0 / dW;
                    for (int i = 0; i < span_x; i++) {
                        double x = (double)(box.x0 + i);
                        double u0 = tile_wrap(d2t.a * (x + 0.25) + d2t.e - 0.5, dW, invW);
                        double u1 = tile_wrap(d2t.a * (x + 0.75) + d2t.e - 0.5, dW, invW);
                        int ix0 = (int)u0; if (ix0 >= tw) ix0 = 0;
                        int ix1 = (int)u1; if (ix1 >= tw) ix1 = 0;
                        uint32_t fx0 = (uint32_t)((u0 - ix0) * 256.0 + 0.5); if (fx0 > 256u) fx0 = 256u;
                        uint32_t fx1 = (uint32_t)((u1 - ix1) * 256.0 + 0.5); if (fx1 > 256u) fx1 = 256u;
                        x_taps[i].ix0 = (uint16_t)ix0;
                        x_taps[i].jx0 = (uint16_t)((ix0 + 1 < tw) ? (ix0 + 1) : 0);
                        x_taps[i].ix1 = (uint16_t)ix1;
                        x_taps[i].jx1 = (uint16_t)((ix1 + 1 < tw) ? (ix1 + 1) : 0);
                        x_taps[i].fx0 = (uint16_t)fx0;
                        x_taps[i].fx1 = (uint16_t)fx1;
                    }
                }
            }
            tile_sample_ctx sc = {
                &tex, direct_dst ? direct_dst : obj, mask, mx0, my0, mw,
                direct_dst != NULL, au8, d2t, box, x_taps
            };
            pgb_surface_mark_dirty(sc.dst, box.x0, box.y0, box.x1, box.y1);
            const bool turned = !(fabs(d2t.b) < 1e-9 && fabs(d2t.c) < 1e-9);
            if (!turned || !tile_lay_turned(&sc, rc->nthreads))
                pgb_parallel_for((box.y1 - box.y0 + 15) / 16, rc->nthreads, tile_sample_task, &sc);
            if (x_taps && x_taps != x_taps_stk) free(x_taps);
            did_direct = (direct_dst != NULL);
        }
        free(clip);
        if (keep && (hit || (tex.rgba && did_direct))) {
            rc->period=tex;
            rc->period_num=num;
            rc->period_off=po->u.stm.data_off;
        } else pgb_surface_free(&tex);
    }
    n_open--;
    free(t.code);
    if (own) pgb_obj_free(res);
    return did_direct;
}

/* /Background of a shading pattern: covers what the shading leaves unpainted (never applies to `sh`) */
static bool shading_background(render_ctx *rc, const pgb_obj *sh, float rgb[3]) {
    bool own = false;
    pgb_obj *a = pgb_resolve(rc->doc, pgb_dict_get(sh, "Background"), &own);
    pgb_cs *cs = a && a->type == PGB_OBJ_ARRAY ? rc_load_cs(rc, pgb_dict_get(sh, "ColorSpace")) : NULL;
    bool ok = cs && (int)a->u.arr.len >= pgb_cs_components(cs);
    if (ok) {
        double v[PGB_FN_MAX_OUT] = {0};
        for (size_t i = 0; i < a->u.arr.len && i < PGB_FN_MAX_OUT; i++) pgb_obj_as_num(pgb_val(rc->doc, a->u.arr.items[i]), &v[i]);
        pgb_cs_to_rgb(cs, v, rgb);
    }
    pgb_cs_free(rc->doc, cs);
    if (own) pgb_obj_free(a);
    return ok;
}

static void mask_px(uint8_t *px, const uint8_t *mask, size_t n) {
    for (size_t i = 0; i < n; i++, px += 4) {
        const uint32_t a = mask[i];
        if (a == 255u) continue;
        if (a == 0u) { px[0] = px[1] = px[2] = px[3] = 0u; continue; }
        for (int k = 0; k < 4; k++) {
            const uint32_t t = (uint32_t)px[k] * a + 128u;
            px[k] = (uint8_t)((t + (t >> 8)) >> 8);
        }
    }
}

/* Paints the current fill or stroke pattern through `mask` (mw x mh coverage at (mx0, my0), already combined with clip) */
static void paint_pattern_mask_box(render_ctx *rc, const pgb_obj *po, int num, bool stroke,
                                   uint8_t *mask, int mx0, int my0, int mw, int mh) {
    if (mw <= 0 || mh <= 0) return;
    gs_state *g = &rc->stk[rc->sp];
    pgb_mat base = stroke ? g->stroke_pat_base : g->fill_pat_base;
    float alpha = stroke ? g->CA : g->ca;
    int64_t ptype = 1;
    pgb_obj_as_int(pgb_dict_val(rc->doc, po, "PatternType"), &ptype);
    int w = rc->surf->w, h = rc->surf->h;
    bool full_box = (mx0 == 0 && my0 == 0 && mw == w && mh == h);
    bool sh_o = false;
    pgb_obj *sh_ref = pgb_dict_get(po, "Shading");
    pgb_obj *sh = ptype == 2 ? pgb_resolve(rc->doc, sh_ref, &sh_o) : NULL;
    int sh_num = (sh_ref && sh_ref->type == PGB_OBJ_REF) ? sh_ref->u.ref.num : 0;
    float bg[3] = {0};
    bool has_bg = sh && shading_background(rc, sh, bg);
    pgb_mat m = pgb_mat_mul(dict_matrix(rc->doc, po), base);

    gs_state saved = *g;
    pgb_surface *surf = rc->surf;
    pgb_surface_begin_u8_write(surf);
    pgb_surface_mark_dirty(surf, mx0, my0, mx0 + mw, my0 + mh);
    if (sh && !rc->grp && !has_bg) {
        /* Straight onto the page, with the bounded shape as the clip */
        pgb_clip_state old = pgb_surf_save_clip(surf);
        if (full_box) pgb_surf_set_clip_full(surf, mask);
        else pgb_surf_set_clip_box(surf, mask, mx0, my0, mw, mh, false);
        g->ca = alpha;
        render_shading_obj(rc, sh, sh_num, m);
        g->ca = saved.ca;
        pgb_surf_restore_clip(surf, old);
    } else if (!sh && ptype == 1 && !rc->grp && g->bm == PGB_BM_NORMAL && !g->smask &&
               render_tiling_general(rc, po, num, base, mask, mx0, my0, mw, mh,
                                     stroke ? g->sr : g->fr, stroke ? g->sg : g->fg,
                                     stroke ? g->sb : g->fb, NULL, surf, alpha)) {
        /* Composited directly onto surf through mask without intermediate surface */
    } else if (sh || ptype == 1) {
        pgb_surface obj = pgb_surface_create(mw, mh, 0), shape = { 0 };
        if (obj.rgba) {
            size_t box_px = (size_t)mw * (size_t)mh;
            pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)mx0, -(double)my0 };
            pgb_mat m_box = full_box ? m : pgb_mat_mul(m, shift);
            pgb_mat base_box = full_box ? base : pgb_mat_mul(base, shift);
            if (sh) {
                if (has_bg) {
                    uint8_t px[4] = { pgb_f2u8(bg[0]), pgb_f2u8(bg[1]), pgb_f2u8(bg[2]), 255 };
                    for (size_t i = 0; i < box_px; i++) memcpy(obj.rgba + i * 4u, px, 4);
                }
                rc->surf = &obj;
                g->ca = 1.0f;
                g->bm = PGB_BM_NORMAL;
                g->smask = NULL;
                render_shading_obj(rc, sh, sh_num, m_box);
                rc->surf = surf;
                g->ca = saved.ca;
                g->bm = saved.bm;
                g->smask = saved.smask;
            } else {
                render_tiling_general(rc, po, num, base_box, mask, 0, 0, mw, mh,
                                      stroke ? g->sr : g->fr, stroke ? g->sg : g->fg,
                                      stroke ? g->sb : g->fb, &obj, NULL, 1.0f);
                /* What is below a knockout goes where the cells paint, no matter how opaque they are */
                if (rc->grp && !rc->as_shape && (rc->grp->knockout || rc->grp->shape_observed) &&
                    extgstate_dict_has_transparency(rc->doc, pgb_dict_val(rc->doc, po, "Resources"))) {
                    shape = pgb_surface_create(mw, mh, 0);
                    rc->as_shape = true;
                    if (shape.rgba) render_tiling_general(rc, po, num, base_box, mask, 0, 0, mw, mh, 0, 0, 0, &shape, NULL, 1.0f);
                    rc->as_shape = false;
                }
            }
            mask_px(obj.rgba, mask, box_px);
            if (shape.rgba) mask_px(shape.rgba, mask, box_px);
            if (rc->grp) {
                group_commit_object_box(rc->grp, &obj, mx0, my0, NULL, false, 0, 0, 0, alpha, g->bm, g->smask, shape.rgba ? &shape : NULL, rc->nthreads);
            } else {
                pgb_clip_state old = pgb_surf_save_clip(surf);
                pgb_surf_clear_clip(surf);
                pgb_mat back = { 1.0, 0.0, 0.0, 1.0, (double)mx0, (double)my0 };
                pgb_composite_surface(surf, &obj, back, alpha, g->bm, g->smask, rc->nthreads);
                pgb_surf_restore_clip(surf, old);
            }
        }
        pgb_surface_free(&obj);
        pgb_surface_free(&shape);
    }
    if (sh_o) pgb_obj_free(sh);
}

static bool stroke_box(const render_ctx *rc, const pgb_path *path, pgb_mat m, int box[4]);

static pgb_obj *find_pattern(render_ctx *rc, bool stroke, int *num, bool *own) {
    const gs_state *g = &rc->stk[rc->sp];
    const char *name = stroke ? g->stroke_pat_name : g->fill_pat_name;
    const pgb_obj *res = stroke ? g->stroke_pat_res : g->fill_pat_res;
    *own = false;
    *num = 0;
    if ((stroke ? g->stroke_none : g->fill_none) || !res || !name[0]) return NULL;
    bool pd_o = false;
    pgb_obj *pd = pgb_resolve(rc->doc, pgb_dict_get(res, "Pattern"), &pd_o);
    pgb_obj *ref = pd ? pgb_dict_get(pd, name) : NULL, *po = NULL;
    if (ref && ref->type == PGB_OBJ_REF) {
        *num = ref->u.ref.num;
        po = pgb_resolve(rc->doc, ref, own);
    } else if (ref && !pd_o) {
        po = ref;
    }
    if (pd_o) pgb_obj_free(pd);
    return po;
}

/* Coverage of a stroke inside [mx0..mx0+mw) x [my0..my0+mh), combined with rc->surf's clip */
static bool stroke_mask_box(render_ctx *rc, const pgb_path *path, pgb_mat path_mat,
                            int mx0, int my0, int mw, int mh, uint8_t *mask) {
    const gs_state *g = &rc->stk[rc->sp];
    pgb_surface tmp = pgb_surface_create(mw, mh, 0);
    if (!tmp.rgba) return false;
    pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)mx0, -(double)my0 };
    pgb_mat sm = (mx0 == 0 && my0 == 0) ? path_mat : pgb_mat_mul(path_mat, shift);
    pgb_raster_stroke(&tmp, path, sm, g->lw, g->line_cap, g->line_join, g->miter_limit,
                      gs_dash(g), g->dash_len, g->dash_phase, 0, 0, 0, 1.0f, PGB_BM_NORMAL, NULL, rc->nthreads);
    const bool has_clip = rc->surf->clip != NULL;
    for (int y = 0; y < mh; y++) {
        const uint8_t *srow = tmp.rgba + (size_t)y * (size_t)mw * 4u;
        uint8_t *drow = mask + (size_t)y * (size_t)mw;
        if (!has_clip) {
            for (int x = 0; x < mw; x++) drow[x] = srow[(size_t)x * 4u + 3u];
        } else {
            int rcx0 = 0, rcx1 = rc->surf->w;
            const uint8_t *crow = pgb_surf_clip_row(rc->surf, my0 + y, &rcx0, &rcx1);
            if (!crow) { memset(drow, 0, (size_t)mw); continue; }
            for (int x = 0; x < mw; x++) {
                int gx = mx0 + x;
                if (gx < rcx0 || gx >= rcx1) { drow[x] = 0u; continue; }
                uint32_t cv = crow[gx - rcx0];
                uint32_t a = srow[(size_t)x * 4u + 3u];
                if (cv == 255u) drow[x] = (uint8_t)a;
                else if (cv == 0u || a == 0u) drow[x] = 0u;
                else { uint32_t t = a * cv + 128u; drow[x] = (uint8_t)((t + (t >> 8)) >> 8); }
            }
        }
    }
    pgb_surface_free(&tmp);
    return true;
}

static void pattern_over_path(render_ctx *rc, const pgb_path *path, pgb_mat path_mat, bool eo, bool stroke) {
    gs_state *g = &rc->stk[rc->sp];
    int num = 0;
    bool own = false;
    pgb_obj *po = find_pattern(rc, stroke, &num, &own);
    if (!po) return;
    int64_t ptype = 1;
    pgb_obj_as_int(pgb_dict_val(rc->doc, po, "PatternType"), &ptype);
    /* Vector-only cells have an exact evaluator that also survives extreme zooms */
    bool done = !stroke && ptype != 2 && !rc->grp &&
                pgb_render_tiling_pattern(rc->doc, num, po, g->fill_pat_base, path_mat, path, eo, g->fr, g->fg, g->fb,
                                          rc->surf, g->ca, g->bm, g->smask, rc->nthreads, (const int[4]){ 0, 0, rc->surf->w, rc->surf->h }) <= 0;
    if (!done && !stroke && ptype != 2 && rc->grp) {
        int box[4], x0, y0, x1, y1;
        pgb_surf_clip_bounds(rc->surf, &x0, &y0, &x1, &y1);
        if (pgb_path_dev_box(path, path_mat, 2.0, rc->surf->w, rc->surf->h, box)) {
            x0 = PGB_MAX(x0, box[0]); y0 = PGB_MAX(y0, box[1]);
            x1 = PGB_MIN(x1, box[2]); y1 = PGB_MIN(y1, box[3]);
        }
        if (x1 <= x0 || y1 <= y0) {
            if (own) pgb_obj_free(po);
            return;
        }
        pgb_surface obj = pgb_surface_create(x1 - x0, y1 - y0, 0);
        if (obj.rgba) {
            const pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)x0, -(double)y0 };
            done = pgb_render_tiling_pattern(rc->doc, num, po, pgb_mat_mul(g->fill_pat_base, shift), pgb_mat_mul(path_mat, shift), path, eo,
                                             g->fr, g->fg, g->fb, &obj, 1.0, PGB_BM_NORMAL, NULL, rc->nthreads, (const int[4]){ x0, y0, rc->surf->w, rc->surf->h }) <= 0;
            if (done) group_commit_object_box(rc->grp, &obj, x0, y0, rc->surf, false, 0, 0, 0, g->ca, g->bm, g->smask, NULL, rc->nthreads);
        }
        pgb_surface_free(&obj);
    }
    if (!done) {
        int box[4], cx0, cy0, cx1, cy1;
        pgb_surf_clip_bounds(rc->surf, &cx0, &cy0, &cx1, &cy1);
        bool has_box = stroke ? stroke_box(rc, path, path_mat, box)
                              : pgb_path_dev_box(path, path_mat, 2.0, rc->surf->w, rc->surf->h, box);
        int mx0 = has_box ? PGB_MAX(box[0], cx0) : cx0;
        int my0 = has_box ? PGB_MAX(box[1], cy0) : cy0;
        int mx1 = has_box ? PGB_MIN(box[2], cx1) : cx1;
        int my1 = has_box ? PGB_MIN(box[3], cy1) : cy1;
        int mw = mx1 - mx0, mh = my1 - my0;
        if (mw > 0 && mh > 0) {
            uint8_t *mask = (uint8_t *)calloc((size_t)mw * (size_t)mh, 1);
            bool ok = mask != NULL;
            if (ok && stroke) {
                ok = stroke_mask_box(rc, path, path_mat, mx0, my0, mw, mh, mask);
            } else if (ok) {
                if (rc->surf->clip) surf_copy_clip_subrect(rc->surf, mx0, my0, mw, mh, mask);
                pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)mx0, -(double)my0 };
                pgb_mat sm = (mx0 == 0 && my0 == 0) ? path_mat : pgb_mat_mul(path_mat, shift);
                pgb_raster_clip_mask_mt(path, sm, eo, mw, mh, mask, rc->surf->clip != NULL, rc->nthreads);
            }
            if (ok) paint_pattern_mask_box(rc, po, num, stroke, mask, mx0, my0, mw, mh);
            free(mask);
        }
    }
    if (own) pgb_obj_free(po);
}

static void paint_path_with_pattern(render_ctx *rc, const pgb_path *path, pgb_mat path_mat, bool eo, bool stroke) {
    int box[4];
    if (!(stroke ? stroke_box(rc, path, path_mat, box) : pgb_path_dev_box(path, path_mat, 2.0, rc->surf->w, rc->surf->h, box))) {
        box[0] = box[1] = 0;
        box[2] = rc->surf->w; box[3] = rc->surf->h;
    }
    struct pgb_inside_all *const in = open_inside(rc, box);
    pattern_over_path(rc, path, path_mat, eo, stroke);
    pgb_inside_close(in, rc->nthreads);
}

/* Composites an 8-bit coverage box [bx0..bx1) x [by0..by1) with exact float color onto a 16-bit surface,
 * keeping hi_state == 1 so vector fills/strokes inside nested Form XObjects never quantize the surface to 8-bit. */
typedef struct cov16_ctx {
    pgb_surface *dst;
    const uint8_t *cov;
    int stride, px_step, px_off;
    int bx0, by0, bx1, by1;
    float cr, cg, cb, alpha;
    pgb_blend_mode bm;
    const uint8_t *smask;
    bool use_lut;
    uint16_t lut[256][4];
} cov16_ctx;

static PGB_ALWAYS_INLINE void over_premul16_lut_px(uint16_t *q, const uint16_t L[4]) {
    uint32_t sa = L[3];
    if (sa >= 65535u) {
        memcpy(q, L, 8);
    } else if (sa > 0u) {
#if PGB_ARM64
        uint16x4_t dv = vld1_u16(q);
        uint16x4_t sv = vld1_u16(L);
        uint32x4_t t = vaddq_u32(vmull_n_u16(dv, (uint16_t)(65535u - sa)), vdupq_n_u32(32768u));
        t = vsraq_n_u32(t, t, 16);
        vst1_u16(q, vqadd_u16(sv, vshrn_n_u32(t, 16)));
#elif defined(__SSE2__)
        __m128i dv = _mm_loadl_epi64((const __m128i *)q);
        __m128i sv = _mm_loadl_epi64((const __m128i *)L);
        __m128i inv = _mm_set1_epi16((short)(65535u - sa));
        __m128i lo = _mm_mullo_epi16(dv, inv);
        __m128i hi = _mm_mulhi_epu16(dv, inv);
        __m128i t = _mm_add_epi32(_mm_unpacklo_epi16(lo, hi), _mm_set1_epi32(32768));
        t = _mm_srli_epi32(_mm_add_epi32(t, _mm_srli_epi32(t, 16)), 16);
        __m128i prod = _mm_xor_si128(_mm_packs_epi32(_mm_sub_epi32(t, _mm_set1_epi32(32768)), _mm_setzero_si128()),
                                     _mm_set1_epi16((short)0x8000));
        _mm_storel_epi64((__m128i *)q, _mm_adds_epu16(sv, prod));
#else
        uint32_t inv = 65535u - sa;
        uint32_t t0 = q[0] * inv + 32768u; uint32_t r16 = L[0] + ((t0 + (t0 >> 16)) >> 16);
        uint32_t t1 = q[1] * inv + 32768u; uint32_t g16 = L[1] + ((t1 + (t1 >> 16)) >> 16);
        uint32_t t2 = q[2] * inv + 32768u; uint32_t b16 = L[2] + ((t2 + (t2 >> 16)) >> 16);
        uint32_t t3 = q[3] * inv + 32768u; uint32_t a16 = sa   + ((t3 + (t3 >> 16)) >> 16);
        q[0] = (uint16_t)(r16 > 65535u ? 65535u : r16);
        q[1] = (uint16_t)(g16 > 65535u ? 65535u : g16);
        q[2] = (uint16_t)(b16 > 65535u ? 65535u : b16);
        q[3] = (uint16_t)(a16 > 65535u ? 65535u : a16);
#endif
    }
}

static void over_premul16_const_span(uint16_t *q, int n, const uint16_t L[4]) {
    const uint32_t sa = L[3];
    if (sa == 0u || n <= 0) return;
    int i = 0;
    if (sa >= 65535u) {
#if PGB_ARM64
        uint16x8_t v_src = vcombine_u16(vld1_u16(L), vld1_u16(L));
        for (; i + 2 <= n; i += 2) vst1q_u16(q + (size_t)i * 4u, v_src);
#elif defined(__SSE2__)
        __m128i s64 = _mm_loadl_epi64((const __m128i *)L);
        __m128i v_src = _mm_unpacklo_epi64(s64, s64);
        for (; i + 2 <= n; i += 2) _mm_storeu_si128((__m128i *)(q + (size_t)i * 4u), v_src);
#endif
        for (; i < n; i++) memcpy(q + (size_t)i * 4u, L, 8);
        return;
    }
#if PGB_ARM64
    const uint16_t inv16 = (uint16_t)(65535u - sa);
    const uint32x4_t c32768 = vdupq_n_u32(32768u);
    const uint16x8_t v_src = vcombine_u16(vld1_u16(L), vld1_u16(L));
    for (; i + 2 <= n; i += 2) {
        uint16x8_t dv = vld1q_u16(q + (size_t)i * 4u);
        uint32x4_t lo = vaddq_u32(vmull_n_u16(vget_low_u16(dv), inv16), c32768);
        uint32x4_t hi = vaddq_u32(vmull_high_n_u16(dv, inv16), c32768);
        lo = vsraq_n_u32(lo, lo, 16);
        hi = vsraq_n_u32(hi, hi, 16);
        uint16x8_t prod = vshrn_high_n_u32(vshrn_n_u32(lo, 16), hi, 16);
        vst1q_u16(q + (size_t)i * 4u, vqaddq_u16(v_src, prod));
    }
#elif defined(__SSE2__)
    const __m128i v_inv = _mm_set1_epi16((short)(65535u - sa));
    const __m128i c32 = _mm_set1_epi32(32768);
    const __m128i bias = _mm_set1_epi16((short)0x8000);
    const __m128i s64 = _mm_loadl_epi64((const __m128i *)L);
    const __m128i v_src = _mm_unpacklo_epi64(s64, s64);
    for (; i + 2 <= n; i += 2) {
        __m128i dv = _mm_loadu_si128((const __m128i *)(q + (size_t)i * 4u));
        __m128i p_lo = _mm_mullo_epi16(dv, v_inv);
        __m128i p_hi = _mm_mulhi_epu16(dv, v_inv);
        __m128i t0 = _mm_add_epi32(_mm_unpacklo_epi16(p_lo, p_hi), c32);
        __m128i t1 = _mm_add_epi32(_mm_unpackhi_epi16(p_lo, p_hi), c32);
        t0 = _mm_srli_epi32(_mm_add_epi32(t0, _mm_srli_epi32(t0, 16)), 16);
        t1 = _mm_srli_epi32(_mm_add_epi32(t1, _mm_srli_epi32(t1, 16)), 16);
        __m128i prod = _mm_xor_si128(_mm_packs_epi32(_mm_sub_epi32(t0, c32), _mm_sub_epi32(t1, c32)), bias);
        _mm_storeu_si128((__m128i *)(q + (size_t)i * 4u), _mm_adds_epu16(v_src, prod));
    }
#endif
    for (; i < n; i++) over_premul16_lut_px(q + (size_t)i * 4u, L);
}

static void composite_cov_to_rgba16_task(int band_idx, int wid, void *v) {
    (void)wid;
    const cov16_ctx *c = (const cov16_ctx *)v;
    const int y0 = c->by0 + band_idx * 32;
    const int y1 = PGB_MIN(y0 + 32, c->by1);
    const int dw = c->dst->w;
    const uint8_t *dclip = c->dst->clip;
    const int px_step = c->px_step;

    for (int y = y0; y < y1; y++) {
        uint16_t *drow = c->dst->rgba16 + (size_t)y * (size_t)dw * 4u;
        int rcx0 = 0, rcx1 = dw;
        const uint8_t *crow = pgb_surf_clip_row(c->dst, y, &rcx0, &rcx1);
        if (dclip && !crow) continue;
        int sx0 = crow ? PGB_MAX(c->bx0, rcx0) : c->bx0;
        int sx1 = crow ? PGB_MIN(c->bx1, rcx1) : c->bx1;
        if (sx0 >= sx1) continue;
        pgb_own_pages(drow + (size_t)sx0 * 4u, (size_t)(sx1 - sx0) * 4u * sizeof(uint16_t));
        const uint8_t *mrow = c->smask ? (c->smask + (size_t)y * (size_t)dw) : NULL;
        const uint8_t *srow = c->cov + (size_t)(y - c->by0) * (size_t)c->stride + (size_t)c->px_off + (size_t)(sx0 - c->bx0) * (size_t)px_step;
        if (c->use_lut && !crow && !mrow) {
            const bool step4_a = (px_step == 4 && c->px_off == 3);
            for (int x = sx0; x < sx1;) {
                if (px_step == 1 && *srow == 0u) {
                    while (x + 8 <= sx1) {
                        uint64_t z;
                        memcpy(&z, srow, 8);
                        if (z != 0ULL) break;
                        x += 8; srow += 8;
                    }
                    while (x < sx1 && *srow == 0u) { x++; srow++; }
                    if (x >= sx1) break;
                } else if (step4_a && *srow == 0u) {
#if PGB_ARM64
                    const uint32x4_t am = vdupq_n_u32(0xFF000000u);
                    while (x + 4 <= sx1) {
                        uint32x4_t v = vreinterpretq_u32_u8(vld1q_u8(srow - 3));
                        if (vmaxvq_u32(vandq_u32(v, am)) != 0u) break;
                        x += 4; srow += 16;
                    }
#elif defined(__SSE2__)
                    const __m128i am = _mm_set1_epi32((int)0xFF000000u), z0 = _mm_setzero_si128();
                    while (x + 4 <= sx1) {
                        __m128i v = _mm_loadu_si128((const __m128i *)(srow - 3));
                        if (_mm_movemask_epi8(_mm_cmpeq_epi32(_mm_and_si128(v, am), z0)) != 0xFFFF) break;
                        x += 4; srow += 16;
                    }
#endif
                    while (x < sx1 && *srow == 0u) { x++; srow += 4; }
                    if (x >= sx1) break;
                }
                if (px_step == 1 && *srow == 255u) {
                    int rx0 = x;
                    while (x + 8 <= sx1) {
                        uint64_t z;
                        memcpy(&z, srow, 8);
                        if (z != ~0ULL) break;
                        x += 8; srow += 8;
                    }
                    while (x < sx1 && *srow == 255u) { x++; srow++; }
                    over_premul16_const_span(drow + (size_t)rx0 * 4u, x - rx0, c->lut[255]);
                    continue;
                } else if (step4_a && *srow == 255u) {
                    int rx0 = x;
#if PGB_ARM64
                    const uint32x4_t am = vdupq_n_u32(0xFF000000u);
                    while (x + 4 <= sx1) {
                        uint32x4_t v = vreinterpretq_u32_u8(vld1q_u8(srow - 3));
                        if (vminvq_u32(vandq_u32(v, am)) != 0xFF000000u) break;
                        x += 4; srow += 16;
                    }
#elif defined(__SSE2__)
                    const __m128i am = _mm_set1_epi32((int)0xFF000000u);
                    while (x + 4 <= sx1) {
                        __m128i v = _mm_loadu_si128((const __m128i *)(srow - 3));
                        if (_mm_movemask_epi8(_mm_cmpeq_epi32(_mm_and_si128(v, am), am)) != 0xFFFF) break;
                        x += 4; srow += 16;
                    }
#endif
                    while (x < sx1 && *srow == 255u) { x++; srow += 4; }
                    over_premul16_const_span(drow + (size_t)rx0 * 4u, x - rx0, c->lut[255]);
                    continue;
                }
                uint8_t c8 = *srow;
                srow += px_step;
                if (c8 != 0u) over_premul16_lut_px(drow + (size_t)x * 4u, c->lut[c8]);
                x++;
            }
            continue;
        }
        if (c->use_lut && crow && !mrow) {
            const bool step4_a = (px_step == 4 && c->px_off == 3);
            for (int x = sx0; x < sx1;) {
                uint8_t cv = crow[x - rcx0];
                if (cv == 0u) {
                    while (x + 8 <= sx1) {
                        uint64_t z;
                        memcpy(&z, crow + (x - rcx0), 8);
                        if (z != 0ULL) break;
                        x += 8; srow += (size_t)px_step * 8u;
                    }
                    while (x < sx1 && crow[x - rcx0] == 0u) { x++; srow += px_step; }
                    continue;
                }
                if (px_step == 1 && *srow == 0u) {
                    while (x + 8 <= sx1) {
                        uint64_t z;
                        memcpy(&z, srow, 8);
                        if (z != 0ULL) break;
                        x += 8; srow += 8;
                    }
                    while (x < sx1 && *srow == 0u) { x++; srow++; }
                    continue;
                } else if (step4_a && *srow == 0u) {
#if PGB_ARM64
                    const uint32x4_t am = vdupq_n_u32(0xFF000000u);
                    while (x + 4 <= sx1) {
                        uint32x4_t v = vreinterpretq_u32_u8(vld1q_u8(srow - 3));
                        if (vmaxvq_u32(vandq_u32(v, am)) != 0u) break;
                        x += 4; srow += 16;
                    }
#elif defined(__SSE2__)
                    const __m128i am = _mm_set1_epi32((int)0xFF000000u), z0 = _mm_setzero_si128();
                    while (x + 4 <= sx1) {
                        __m128i v = _mm_loadu_si128((const __m128i *)(srow - 3));
                        if (_mm_movemask_epi8(_mm_cmpeq_epi32(_mm_and_si128(v, am), z0)) != 0xFFFF) break;
                        x += 4; srow += 16;
                    }
#endif
                    while (x < sx1 && *srow == 0u) { x++; srow += 4; }
                    continue;
                }
                if (px_step == 1 && cv == 255u && *srow == 255u) {
                    int rx0 = x;
                    while (x + 8 <= sx1) {
                        uint64_t zs, zc;
                        memcpy(&zs, srow, 8);
                        memcpy(&zc, crow + (x - rcx0), 8);
                        if ((zs & zc) != ~0ULL) break;
                        x += 8; srow += 8;
                    }
                    while (x < sx1 && crow[x - rcx0] == 255u && *srow == 255u) { x++; srow++; }
                    over_premul16_const_span(drow + (size_t)rx0 * 4u, x - rx0, c->lut[255]);
                    continue;
                } else if (step4_a && cv == 255u && *srow == 255u) {
                    int rx0 = x;
#if PGB_ARM64
                    const uint32x4_t am = vdupq_n_u32(0xFF000000u);
                    while (x + 4 <= sx1) {
                        uint32_t zc;
                        memcpy(&zc, crow + (x - rcx0), 4);
                        if (zc != 0xFFFFFFFFu) break;
                        uint32x4_t v = vreinterpretq_u32_u8(vld1q_u8(srow - 3));
                        if (vminvq_u32(vandq_u32(v, am)) != 0xFF000000u) break;
                        x += 4; srow += 16;
                    }
#elif defined(__SSE2__)
                    const __m128i am = _mm_set1_epi32((int)0xFF000000u);
                    while (x + 4 <= sx1) {
                        uint32_t zc;
                        memcpy(&zc, crow + (x - rcx0), 4);
                        if (zc != 0xFFFFFFFFu) break;
                        __m128i v = _mm_loadu_si128((const __m128i *)(srow - 3));
                        if (_mm_movemask_epi8(_mm_cmpeq_epi32(_mm_and_si128(v, am), am)) != 0xFFFF) break;
                        x += 4; srow += 16;
                    }
#endif
                    while (x < sx1 && crow[x - rcx0] == 255u && *srow == 255u) { x++; srow += 4; }
                    over_premul16_const_span(drow + (size_t)rx0 * 4u, x - rx0, c->lut[255]);
                    continue;
                }
                uint8_t c8 = *srow;
                srow += px_step;
                if (c8 == 0u) { x++; continue; }
                uint16_t *q = drow + (size_t)x * 4u;
                if (cv == 255u) {
                    over_premul16_lut_px(q, c->lut[c8]);
                } else {
                    float a = (float)c8 * (1.0f / 255.0f) * c->alpha * ((float)cv * (1.0f / 255.0f));
                    uint32_t sa = (uint32_t)(a * 65535.0f + 0.5f);
                    if (sa > 65535u) sa = 65535u;
                    if (sa > 0u) {
                        uint16_t Lpx[4] = {
                            (uint16_t)PGB_MIN((uint32_t)(c->cr * a * 65535.0f + 0.5f), 65535u),
                            (uint16_t)PGB_MIN((uint32_t)(c->cg * a * 65535.0f + 0.5f), 65535u),
                            (uint16_t)PGB_MIN((uint32_t)(c->cb * a * 65535.0f + 0.5f), 65535u),
                            (uint16_t)sa
                        };
                        over_premul16_lut_px(q, Lpx);
                    }
                }
                x++;
            }
            continue;
        }
        for (int x = sx0; x < sx1; x++, srow += px_step) {
            uint8_t c8 = *srow;
            if (c8 == 0) continue;
            float a = (float)c8 * (1.0f / 255.0f) * c->alpha;
            if (crow) a *= (float)crow[x - rcx0] * (1.0f / 255.0f);
            if (mrow) a *= (float)mrow[x] * (1.0f / 255.0f);
            if (a <= 1e-7f) continue;
            uint16_t *q = drow + (size_t)x * 4u;
            if (c->bm == PGB_BM_NORMAL) {
                uint32_t sa = (uint32_t)(a * 65535.0f + 0.5f);
                if (sa > 65535u) sa = 65535u;
                uint32_t sr = (uint32_t)(c->cr * a * 65535.0f + 0.5f);
                uint32_t sg = (uint32_t)(c->cg * a * 65535.0f + 0.5f);
                uint32_t sb = (uint32_t)(c->cb * a * 65535.0f + 0.5f);
                if (sa >= 65535u) {
                    q[0] = (uint16_t)(sr > 65535u ? 65535u : sr);
                    q[1] = (uint16_t)(sg > 65535u ? 65535u : sg);
                    q[2] = (uint16_t)(sb > 65535u ? 65535u : sb);
                    q[3] = 65535u;
                } else {
                    uint32_t inv = 65535u - sa;
                    uint32_t t0 = q[0] * inv + 32768u; uint32_t r16 = sr + ((t0 + (t0 >> 16)) >> 16);
                    uint32_t t1 = q[1] * inv + 32768u; uint32_t g16 = sg + ((t1 + (t1 >> 16)) >> 16);
                    uint32_t t2 = q[2] * inv + 32768u; uint32_t b16 = sb + ((t2 + (t2 >> 16)) >> 16);
                    uint32_t t3 = q[3] * inv + 32768u; uint32_t a16 = sa + ((t3 + (t3 >> 16)) >> 16);
                    q[0] = (uint16_t)(r16 > 65535u ? 65535u : r16);
                    q[1] = (uint16_t)(g16 > 65535u ? 65535u : g16);
                    q[2] = (uint16_t)(b16 > 65535u ? 65535u : b16);
                    q[3] = (uint16_t)(a16 > 65535u ? 65535u : a16);
                }
            } else {
                const float inv = 1.0f / 65535.0f;
                float d0 = q[0] * inv, d1 = q[1] * inv, d2 = q[2] * inv, da = q[3] * inv;
                float s0 = c->cr * a, s1 = c->cg * a, s2 = c->cb * a;
                float o0, o1, o2, oa;
                if (da <= 1e-7f) {
                    o0 = s0; o1 = s1; o2 = s2; oa = a;
                } else {
                    float cbr = pgb_clampf(d0 / da, 0.0f, 1.0f);
                    float cbg = pgb_clampf(d1 / da, 0.0f, 1.0f);
                    float cbb = pgb_clampf(d2 / da, 0.0f, 1.0f);
                    float m[4];
                    f4_store(m, blend_px(c->bm, f4_of(cbr, cbg, cbb, 1.0f), f4_of(c->cr, c->cg, c->cb, 1.0f)));
                    float ab_as = da * a, c1 = (1.0f - a) * da, c2 = (1.0f - da) * a;
                    o0 = c1 * cbr + c2 * c->cr + ab_as * m[0];
                    o1 = c1 * cbg + c2 * c->cg + ab_as * m[1];
                    o2 = c1 * cbb + c2 * c->cb + ab_as * m[2];
                    oa = da + a - ab_as;
                }
                q[0] = (uint16_t)(pgb_clampf(o0, 0.0f, 1.0f) * 65535.0f + 0.5f);
                q[1] = (uint16_t)(pgb_clampf(o1, 0.0f, 1.0f) * 65535.0f + 0.5f);
                q[2] = (uint16_t)(pgb_clampf(o2, 0.0f, 1.0f) * 65535.0f + 0.5f);
                q[3] = (uint16_t)(pgb_clampf(oa, 0.0f, 1.0f) * 65535.0f + 0.5f);
            }
        }
    }
}

static void composite_cov_to_rgba16(pgb_surface *dst, const uint8_t *cov, int stride, int px_step, int px_off,
                                    int bx0, int by0, int bx1, int by1,
                                    float cr, float cg, float cb, float alpha,
                                    pgb_blend_mode bm, const uint8_t *smask, int nthreads) {
    if (bx0 >= bx1 || by0 >= by1) return;
    cov16_ctx ctx;
    ctx.dst = dst; ctx.cov = cov; ctx.stride = stride; ctx.px_step = px_step; ctx.px_off = px_off;
    ctx.bx0 = bx0; ctx.by0 = by0; ctx.bx1 = bx1; ctx.by1 = by1;
    ctx.cr = cr; ctx.cg = cg; ctx.cb = cb; ctx.alpha = alpha;
    ctx.bm = bm; ctx.smask = smask;
    ctx.use_lut = (bm == PGB_BM_NORMAL && !smask);
    if (ctx.use_lut) {
        ctx.lut[0][0] = ctx.lut[0][1] = ctx.lut[0][2] = ctx.lut[0][3] = 0u;
        for (int c8 = 1; c8 < 256; c8++) {
            float a = (float)c8 * (1.0f / 255.0f) * alpha;
            uint32_t sa = (uint32_t)(a * 65535.0f + 0.5f);
            if (sa > 65535u) sa = 65535u;
            uint32_t sr = (uint32_t)(cr * a * 65535.0f + 0.5f);
            uint32_t sg = (uint32_t)(cg * a * 65535.0f + 0.5f);
            uint32_t sb = (uint32_t)(cb * a * 65535.0f + 0.5f);
            ctx.lut[c8][0] = (uint16_t)(sr > 65535u ? 65535u : sr);
            ctx.lut[c8][1] = (uint16_t)(sg > 65535u ? 65535u : sg);
            ctx.lut[c8][2] = (uint16_t)(sb > 65535u ? 65535u : sb);
            ctx.lut[c8][3] = (uint16_t)sa;
        }
    }
    int nb = (by1 - by0 + 31) / 32;
    const uint64_t cov_work = (uint64_t)(bx1 - bx0) * (uint64_t)(by1 - by0) * (ctx.use_lut ? 2u : 6u);
#ifdef PGB_DISPATCH_PROF
    const char *cov_tag = (bm == PGB_BM_NORMAL) ? (smask ? "cov16:norm_smask" : "cov16:norm")
                        : (bm == PGB_BM_SCREEN || bm == PGB_BM_MULTIPLY || bm == PGB_BM_EXCLUSION ||
                           bm == PGB_BM_DIFFERENCE || bm == PGB_BM_DARKEN || bm == PGB_BM_LIGHTEN)
                          ? "cov16:intbm" : "cov16:floatbm";
    pgb_parallel_for_work_prof(nb, nthreads, cov_work, composite_cov_to_rgba16_task, &ctx, cov_tag);
#else
    pgb_parallel_for_work(nb, nthreads, cov_work, composite_cov_to_rgba16_task, &ctx);
#endif
}

static bool stroke_box(const render_ctx *rc, const pgb_path *path, pgb_mat m, int box[4]);

static void paint_fill(render_ctx *rc, const pgb_path *path, pgb_mat path_mat, bool eo) {
    gs_state *g = &rc->stk[rc->sp];
    const bool keep_hi = (!rc->grp && !g->fill_is_pat && rc->surf->rgba16 && rc->surf->hi_state == 1);
    if (!rc->grp && !keep_hi) pgb_surface_begin_u8_write(rc->surf);
    outline_key key;
    if (rc->clip_ref && rc->surf->clip == rc->clip_ref->data && rc->clip_ref->n_cut > 0 &&
        outline_key_of(path, path_mat, eo, &key) && mask_has_cut(rc->clip_ref, key)) {
        /* An outline filled inside itself: its edge is already in the clip, and all that is left is ink */
        double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
        for (size_t i = 0; i < path->pts_len; i++) {
            double x, y;
            pgb_mat_apply(path_mat, path->pts[i].x, path->pts[i].y, &x, &y);
            x0 = fmin(x0, x); x1 = fmax(x1, x); y0 = fmin(y0, y); y1 = fmax(y1, y);
        }
        pgb_path box;
        pgb_path_init(&box);
        x0 = fmax(floor(x0) - 1.0, -1.0); x1 = fmin(ceil(x1) + 1.0, rc->surf->w + 1.0);
        y0 = fmax(floor(y0) - 1.0, -1.0); y1 = fmin(ceil(y1) + 1.0, rc->surf->h + 1.0);
        if (x1 > x0 && y1 > y0) {
            pgb_path_rect(&box, x0, y0, x1 - x0, y1 - y0);
            outline_key none;
            if (!outline_key_of(&box, pgb_mat_ident(), false, &none) || !mask_has_cut(rc->clip_ref, none)) {
                paint_fill(rc, &box, pgb_mat_ident(), false);
                pgb_path_free(&box);
                return;
            }
        }
        pgb_path_free(&box);
    }
    if (rc->field && rc->field->surface==rc->surf && !rc->grp && !rc->surf->rgba16 &&
        !rc->surf->clip && !rc->clip_pending && !g->fill_is_pat && !g->smask && g->bm==PGB_BM_NORMAL) {
        if (field_record(rc->field,path,path_mat,g->fr,g->fg,g->fb,g->ca)) {
            rc->later_waits=true;
            return;
        }
        if (rc->field->n>=FIELD_LIMIT) {
            field_close(rc);
            if (field_record(rc->field,path,path_mat,g->fr,g->fg,g->fb,g->ca)) {
                rc->later_waits=true;
                return;
            }
        }
    }
    if (rc->field && rc->field->surface == rc->surf && !rc->grp && !rc->surf->rgba16 && !rc->clip_pending && !g->fill_is_pat && !g->smask &&
        g->bm == PGB_BM_NORMAL && g->ca == 1.0f) {
        if (rc->field->n && !run_add_field(rc)) field_close(rc);
        const float ink[3] = { g->fr, g->fg, g->fb };
        if (run_add(rc, path, path_mat, eo, ink)) { rc->later_waits = true; return; }
    }
    field_close(rc);
    if (rc->later && !rc->grp && !keep_hi && !g->fill_is_pat && !rc->clip_pending &&
        pgb_later_fill(rc->later, rc->surf, rc->clip_ref, path, path_mat, eo, g->fr, g->fg, g->fb, g->ca, g->bm, g->smask, g->smask_ref, NULL)) {
        rc->later_waits = true;
        return;
    }
    later_settle(rc);
    if (g->fill_is_pat) {
        paint_path_with_pattern(rc, path, path_mat, eo, false);
    } else if (rc->grp) {
        int box[4], cx0, cy0, cx1, cy1;
        pgb_surf_clip_bounds(rc->surf, &cx0, &cy0, &cx1, &cy1);
        if (pgb_path_dev_box(path, path_mat, 2.0, rc->surf->w, rc->surf->h, box)) {
            if (box[0] < cx0) box[0] = cx0;
            if (box[1] < cy0) box[1] = cy0;
            if (box[2] > cx1) box[2] = cx1;
            if (box[3] > cy1) box[3] = cy1;
        } else {
            box[0] = box[2] = 0;
        }
        if (box[2] > box[0] && box[3] > box[1]) {
            pgb_surface obj = pgb_surface_create(box[2] - box[0], box[3] - box[1], 0);
            if (obj.rgba) {
                pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)box[0], -(double)box[1] };
                pgb_raster_fill(&obj, path, pgb_mat_mul(path_mat, shift), eo,
                                g->fr, g->fg, g->fb, 1.0f, PGB_BM_NORMAL, NULL, rc->nthreads);
                group_commit_object_box(rc->grp, &obj, box[0], box[1], rc->surf,
                                        true, g->fr, g->fg, g->fb, g->ca, g->bm, g->smask, NULL, rc->nthreads);
                pgb_surface_free(&obj);
            }
        }
    } else if (keep_hi) {
        double bx0 = 1e30, by0 = 1e30, bx1 = -1e30, by1 = -1e30;
        for (size_t i = 0; i < path->pts_len; i++) {
            double x, y;
            pgb_mat_apply(path_mat, path->pts[i].x, path->pts[i].y, &x, &y);
            if (x < bx0) bx0 = x;
            if (x > bx1) bx1 = x;
            if (y < by0) by0 = y;
            if (y > by1) by1 = y;
        }
        int ix0 = (int)pgb_clampd(floor(bx0) - 1.0, 0.0, rc->surf->w);
        int iy0 = (int)pgb_clampd(floor(by0) - 1.0, 0.0, rc->surf->h);
        int ix1 = (int)pgb_clampd(ceil(bx1) + 1.0, 0.0, rc->surf->w);
        int iy1 = (int)pgb_clampd(ceil(by1) + 1.0, 0.0, rc->surf->h);
        if (rc->surf->clip) {
            int cx0, cy0, cx1, cy1;
            pgb_surf_clip_bounds(rc->surf, &cx0, &cy0, &cx1, &cy1);
            if (cx0 > ix0) ix0 = cx0;
            if (cy0 > iy0) iy0 = cy0;
            if (cx1 < ix1) ix1 = cx1;
            if (cy1 < iy1) iy1 = cy1;
        }
        if (ix1 > ix0 && iy1 > iy0) {
            int bw = ix1 - ix0, bh = iy1 - iy0;
            uint8_t mask_stk[4096];
            size_t msz = (size_t)bw * (size_t)bh;
            uint8_t *mask = msz <= sizeof(mask_stk) ? (memset(mask_stk, 0, msz), mask_stk) : (uint8_t *)calloc(msz, 1);
            if (mask) {
                pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)ix0, -(double)iy0 };
                pgb_raster_clip_mask_mt(path, pgb_mat_mul(path_mat, shift), eo, bw, bh, mask, false, rc->nthreads);
                composite_cov_to_rgba16(rc->surf, mask, bw, 1, 0, ix0, iy0, ix1, iy1,
                                        g->fr, g->fg, g->fb, g->ca, g->bm, g->smask, rc->nthreads);
                if (mask != mask_stk) free(mask);
            } else {
                pgb_surface_begin_u8_write(rc->surf);
                pgb_raster_fill(rc->surf, path, path_mat, eo, g->fr, g->fg, g->fb, g->ca, g->bm, g->smask, rc->nthreads);
            }
        }
    } else {
        pgb_raster_fill(rc->surf, path, path_mat, eo, g->fr, g->fg, g->fb, g->ca, g->bm, g->smask, rc->nthreads);
    }
}

/* `path` in the user space of the CTM, into `user` if it was not there. NULL if there is none */
static const pgb_path *path_in_user(const pgb_path *path, pgb_mat path_mat, pgb_mat ctm, pgb_path *user) {
    pgb_mat inv;
    if (memcmp(&path_mat, &ctm, sizeof(pgb_mat)) == 0) return path;
    if (!pgb_mat_invert(ctm, &inv)) return NULL;
    pgb_path_through(path, pgb_mat_mul(path_mat, inv), user);
    return user;
}

/* `path` goes through `path_mat`; line width and dashes are always in the user space of the CTM */
static void paint_stroke(render_ctx *rc, const pgb_path *path, pgb_mat path_mat) {
    gs_state *g = &rc->stk[rc->sp];
    const bool keep_hi = (!rc->grp && !g->stroke_is_pat && rc->surf->rgba16 && rc->surf->hi_state == 1);
    if (!rc->grp && !keep_hi) pgb_surface_begin_u8_write(rc->surf);
    pgb_path user;
    pgb_path_init(&user);
    path = path_in_user(path, path_mat, g->ctm, &user);
    if (!path) return;
    field_close(rc);
    if (rc->later && !rc->grp && !keep_hi && !g->stroke_is_pat && !rc->clip_pending && path->subs_len < 4096 && /* those may be hairlines */
        pgb_later_stroke(rc->later, rc->surf, rc->clip_ref, path, g->ctm, g->lw, g->line_cap, g->line_join, g->miter_limit, gs_dash(g), g->dash_len,
                         g->dash_phase, g->sr, g->sg, g->sb, g->CA, g->bm, g->smask, g->smask_ref)) {
        rc->later_waits = true;
        pgb_path_free(&user);
        return;
    }
    later_settle(rc);
    if (g->stroke_is_pat) {
        paint_path_with_pattern(rc, path, g->ctm, false, true);
    } else if (keep_hi) {
        int box[4];
        if (stroke_box(rc, path, g->ctm, box)) {
            int bw = box[2] - box[0], bh = box[3] - box[1];
            pgb_surface obj = pgb_surface_create(bw, bh, 0);
            if (obj.rgba) {
                pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)box[0], -(double)box[1] };
                pgb_mat sm = pgb_mat_mul(g->ctm, shift);
                if (!(g->dash_len == 0 && stroke_is_even(g) &&
                      pgb_raster_hairlines(&obj, path, sm, g->lw * g->ctm_scale, g->line_cap == 0, 1.0f, 1.0f, 1.0f, 1.0f, PGB_BM_NORMAL, NULL, rc->nthreads, &rc->hair_room))) {
                    pgb_raster_stroke(&obj, path, sm, g->lw, g->line_cap, g->line_join, g->miter_limit,
                                      gs_dash(g), g->dash_len, g->dash_phase, 1.0f, 1.0f, 1.0f,
                                      1.0f, PGB_BM_NORMAL, NULL, rc->nthreads);
                }
                composite_cov_to_rgba16(rc->surf, obj.rgba, bw * 4, 4, 3, box[0], box[1], box[2], box[3],
                                        g->sr, g->sg, g->sb, g->CA, g->bm, g->smask, rc->nthreads);
                pgb_surface_free(&obj);
            } else {
                pgb_surface_begin_u8_write(rc->surf);
                pgb_raster_stroke(rc->surf, path, g->ctm, g->lw, g->line_cap, g->line_join, g->miter_limit,
                                  gs_dash(g), g->dash_len, g->dash_phase, g->sr, g->sg, g->sb,
                                  g->CA, g->bm, g->smask, rc->nthreads);
            }
        }
    } else if (rc->grp) {
        int box[4], cx0, cy0, cx1, cy1;
        pgb_surf_clip_bounds(rc->surf, &cx0, &cy0, &cx1, &cy1);
        if (stroke_box(rc, path, g->ctm, box)) {
            if (box[0] < cx0) box[0] = cx0;
            if (box[1] < cy0) box[1] = cy0;
            if (box[2] > cx1) box[2] = cx1;
            if (box[3] > cy1) box[3] = cy1;
        } else {
            box[0] = box[2] = 0;
        }
        if (box[2] > box[0] && box[3] > box[1]) {
            pgb_surface obj = pgb_surface_create(box[2] - box[0], box[3] - box[1], 0);
            if (obj.rgba) {
                pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)box[0], -(double)box[1] };
                pgb_mat sm = pgb_mat_mul(g->ctm, shift);
                if (!(g->dash_len == 0 && stroke_is_even(g) &&
                      pgb_raster_hairlines(&obj, path, sm, g->lw * g->ctm_scale, g->line_cap == 0, g->sr, g->sg, g->sb, 1.0f, PGB_BM_NORMAL, NULL, rc->nthreads, &rc->hair_room))) {
                    pgb_raster_stroke(&obj, path, sm, g->lw, g->line_cap, g->line_join, g->miter_limit,
                                      gs_dash(g), g->dash_len, g->dash_phase, g->sr, g->sg, g->sb,
                                      1.0f, PGB_BM_NORMAL, NULL, rc->nthreads);
                }
                group_commit_object_box(rc->grp, &obj, box[0], box[1], rc->surf,
                                        true, g->sr, g->sg, g->sb, g->CA, g->bm, g->smask, NULL, rc->nthreads);
                pgb_surface_free(&obj);
            }
        }
    } else {
        if (rc->surf->rgba && !(g->dash_len == 0 && stroke_is_even(g) &&
                           pgb_raster_hairlines(rc->surf, path, g->ctm, g->lw * g->ctm_scale, g->line_cap == 0, g->sr, g->sg, g->sb, g->CA, g->bm, g->smask, rc->nthreads, &rc->hair_room))) {
            pgb_raster_stroke(rc->surf, path, g->ctm, g->lw, g->line_cap, g->line_join, g->miter_limit,
                              gs_dash(g), g->dash_len, g->dash_phase, g->sr, g->sg, g->sb,
                              g->CA, g->bm, g->smask, rc->nthreads);
        }
    }
    pgb_path_free(&user);
}

/* Pixels a stroke of `path` can touch, inside the surface */
static bool stroke_box(const render_ctx *rc, const pgb_path *path, pgb_mat m, int box[4]) {
    const gs_state *g = &rc->stk[rc->sp];
    double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
    for (size_t i = 0; i < path->pts_len; i++) {
        double x, y;
        pgb_mat_apply(m, path->pts[i].x, path->pts[i].y, &x, &y);
        x0 = fmin(x0, x); x1 = fmax(x1, x); y0 = fmin(y0, y); y1 = fmax(y1, y);
    }
    const double reach = 0.5 * fabs(g->lw) * fmax(g->line_join == 0 ? g->miter_limit : 1.0, 1.5) *
                         hypot(hypot(g->ctm.a, g->ctm.b), hypot(g->ctm.c, g->ctm.d)) + 3.0;
    box[0] = (int)pgb_clampd(floor(x0 - reach), 0.0, rc->surf->w); box[1] = (int)pgb_clampd(floor(y0 - reach), 0.0, rc->surf->h);
    box[2] = (int)pgb_clampd(ceil(x1 + reach), 0.0, rc->surf->w); box[3] = (int)pgb_clampd(ceil(y1 + reach), 0.0, rc->surf->h);
    return box[2] > box[0] && box[3] > box[1];
}

static void copy_box(uint8_t *to, size_t to_row, const uint8_t *from, size_t from_row, int w, int h) {
    for (int y = 0; y < h; y++) memcpy(to + (size_t)y * to_row, from + (size_t)y * from_row, (size_t)w * 4u);
}

/* Fill and stroke of one object (§11.7.4.4): a knockout group, where the stroke covers what it meets of the fill */
static void paint_both(render_ctx *rc, const pgb_path *path, pgb_mat path_mat, bool eo) {
    gs_state *g = &rc->stk[rc->sp];
    int box[4];
    const bool over_all = g->CA >= 0.999f && g->bm == PGB_BM_NORMAL && !g->smask;
    /* With one colour for both they are one shape */
    if (!g->fill_is_pat && !g->stroke_is_pat && g->dash_len == 0 && g->lw > 0.0 && g->ca == g->CA &&
        g->fr == g->sr && g->fg == g->sg && g->fb == g->sb) {
        pgb_path user, grown;
        pgb_path_init(&user);
        pgb_path_init(&grown);
        const pgb_path *const in_user = path_in_user(path, path_mat, g->ctm, &user);
        bool done = false;
        if (in_user && g->ca >= 0.999f && over_all && !rc->grp && !(rc->surf->rgba16 && rc->surf->hi_state == 1)) {
            pgb_surface_begin_u8_write(rc->surf);
            field_close(rc);
            if (rc->later && !rc->clip_pending &&
                pgb_later_both(rc->later, rc->surf, rc->clip_ref, in_user, g->ctm, eo, g->lw, g->line_cap, g->line_join, g->miter_limit, g->fr, g->fg, g->fb)) {
                rc->later_waits = true;
            } else {
                later_settle(rc);
                pgb_raster_both(rc->surf, in_user, g->ctm, eo, g->lw, g->line_cap, g->line_join, g->miter_limit, g->fr, g->fg, g->fb, rc->nthreads);
            }
            done = true;
        } else if (in_user && pgb_path_grow(in_user, g->ctm, eo, g->lw, g->line_cap, g->line_join, g->miter_limit, &grown, rc->nthreads)) {
            if (grown.subs_len > 0) paint_fill(rc, &grown, g->ctm, eo && !grown.piled);
            done = true;
        }
        pgb_path_free(&grown);
        pgb_path_free(&user);
        if (done) return;
    }
    if (over_all || !stroke_box(rc, path, path_mat, box)) {
        paint_fill(rc, path, path_mat, eo);
        paint_stroke(rc, path, path_mat);
        return;
    }
    if (rc->grp) {
        pgb_group_plane *outer = rc->grp, *both = group_plane_create(rc->doc, 0, 0, outer->w, outer->h, false, true, NULL, outer);
        if (both) {
            both->gray = outer->gray;
            rc->grp = both;
        }
        paint_fill(rc, path, path_mat, eo);
        paint_stroke(rc, path, path_mat);
        rc->grp = outer;
        if (both) group_plane_composite_exit(both, NULL, outer, 1.0f, PGB_BM_NORMAL, NULL, rc->nthreads); /* each object has the clip already */
        group_plane_free(rc->doc, both);
        return;
    }
    later_settle(rc);
    pgb_later *const later = rc->later;
    rc->later = NULL; /* what is painted here is read back at once */
    /* The stroke goes over what was there before the fill; the fill stays in the share of each pixel it leaves free */
    pgb_surface *surf = rc->surf;
    pgb_surface_begin_u8_write(surf);
    pgb_surface_mark_dirty(surf, box[0], box[1], box[2], box[3]);
    const int w = box[2] - box[0], h = box[3] - box[1];
    const size_t row = (size_t)surf->w * 4u, small = (size_t)w * 4u;
    uint8_t *at = surf->rgba + (size_t)box[1] * row + (size_t)box[0] * 4u;
    uint8_t *before = (uint8_t *)malloc(small * (size_t)h * 2u), *filled = before ? before + small * (size_t)h : NULL;
    pgb_surface shape = pgb_surface_create(w, h, 0);
    const bool ready = before && shape.rgba;
    if (ready) copy_box(before, small, at, row, w, h);
    paint_fill(rc, path, path_mat, eo);
    if (rc->field && (rc->field->n || run_waits(rc))) later_settle(rc);
    if (ready) {
        const pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)box[0], -(double)box[1] };
        const gs_state saved = *g;
        copy_box(filled, small, at, row, w, h);
        copy_box(at, row, before, small, w, h);
        g->ctm = pgb_mat_mul(g->ctm, shift);
        g->stroke_pat_base = pgb_mat_mul(g->stroke_pat_base, shift);
        g->CA = 1.0f;
        g->bm = PGB_BM_NORMAL;
        g->smask = NULL;
        rc->surf = &shape;
        paint_stroke(rc, path, pgb_mat_mul(path_mat, shift));
        rc->surf = surf;
        g->ctm = saved.ctm;
        g->stroke_pat_base = saved.stroke_pat_base;
        g->CA = saved.CA;
        g->bm = saved.bm;
        g->smask = saved.smask;
    }
    paint_stroke(rc, path, path_mat);
    for (int y = 0; ready && y < h; y++) {
        int rcx0 = 0, rcx1 = surf->w;
        const uint8_t *crow = pgb_surf_clip_row(surf, box[1] + y, &rcx0, &rcx1);
        const uint8_t *b = before + (size_t)y * small, *f = filled + (size_t)y * small, *sh = shape.rgba + (size_t)y * small;
        uint8_t *d = at + (size_t)y * row;
        for (int x = 0; x < w; x++, b += 4, f += 4, sh += 4, d += 4) {
            if (memcmp(b, f, 4) == 0) continue;
            const int gx = box[0] + x;
            const int cv = !surf->clip ? 255 : (crow && gx >= rcx0 && gx < rcx1 ? crow[gx - rcx0] : 0);
            const int left = 255 * 255 - sh[3] * cv;
            for (int k = 0; k < 4; k++) {
                const int v = d[k] * 65025 + left * (f[k] - b[k]);
                d[k] = v <= 0 ? 0 : (uint8_t)((v + 32512) / 65025 > 255 ? 255 : (v + 32512) / 65025);
            }
            for (int k = 0; k < 3; k++) if (d[k] > d[3]) d[k] = d[3];
        }
    }
    pgb_surface_free(&shape);
    free(before);
    rc->later = later;
}

static void path_append(pgb_path *dst, const pgb_path *src) {
    for (size_t i = 0; i < src->subs_len; i++) {
        const pgb_subpath *sp = &src->subs[i];
        if (sp->count == 0) continue;
        const pgb_pt *p = src->pts + sp->start;
        pgb_path_moveto(dst, p[0].x, p[0].y);
        for (uint32_t k = 1; k < sp->count; k++) pgb_path_lineto(dst, p[k].x, p[k].y);
        if (sp->closed) pgb_path_close(dst);
    }
}

static inline const uint8_t *str_bytes(const render_ctx *rc) { return rc->str_more ? rc->str_more : rc->str_buf; }

static void str_put_more(render_ctx *rc, uint8_t c) {
    if (rc->str_len >= rc->str_cap) {
        const size_t cap = PGB_MAX(rc->str_len, sizeof(rc->str_buf)) * 2u;
        uint8_t *const more = (uint8_t *)realloc(rc->str_more, cap);
        if (!more) return;
        if (!rc->str_more) memcpy(more, rc->str_buf, rc->str_len);
        rc->str_more = more;
        rc->str_cap = cap;
    }
    rc->str_more[rc->str_len++] = c;
}

static PGB_ALWAYS_INLINE void str_put(render_ctx *rc, uint8_t c) {
    if (PGB_LIKELY(rc->str_len < sizeof(rc->str_buf) && !rc->str_more)) rc->str_buf[rc->str_len++] = c;
    else str_put_more(rc, c);
}

/* Type 3 text: directly, or on its own surface when a group or a pattern has to take it as one object */
static bool show_type3_text(render_ctx *rc, const pgb_obj *font, bool paints, double *adv_x, double *adv_y) {
    gs_state *g = &rc->stk[rc->sp];
    bool pat = g->fill_is_pat && paints, apart = paints && (rc->grp || pat);
    pgb_surface obj = { 0 };
    int ox = 0, oy = 0;
    bool bounded = false;
    pgb_mat use_ctm = g->ctm;
    if (apart) {
        int cx0, cy0, cx1, cy1;
        pgb_surf_clip_bounds(rc->surf, &cx0, &cy0, &cx1, &cy1);
        if (cx1 <= cx0 || cy1 <= cy0) {
            return pgb_render_font_text(rc->doc, rc->resources, font, str_bytes(rc), rc->str_len,
                                        rc->font_size, g->tc, g->tw, g->tz, g->trise, rc->tm, g->ctm,
                                        rc->surf, g->fr, g->fg, g->fb, g->ca, g->bm, g->smask,
                                        3, adv_x, adv_y, rc->nthreads, rc->depth);
        }
        if (rc->surf->clip && rc->surf->clip_bounded &&
            rc->surf->clip_w == (cx1 - cx0) && rc->surf->clip_h == (cy1 - cy0)) {
            ox = cx0; oy = cy0; bounded = true;
            obj = pgb_surface_create(cx1 - cx0, cy1 - cy0, 0);
            if (!obj.rgba) return false;
            pgb_surf_set_clip_box(&obj, rc->surf->clip, 0, 0, obj.w, obj.h, rc->surf->clip_flat);
            pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)ox, -(double)oy };
            use_ctm = pgb_mat_mul(g->ctm, shift);
        } else {
            if (rc->t3_obj.rgba &&
                rc->t3_obj.w == rc->surf->w && rc->t3_obj.h == rc->surf->h) {
                obj = rc->t3_obj;
                memset(&rc->t3_obj, 0, sizeof(rc->t3_obj));
            } else {
                obj = pgb_surface_create(rc->surf->w, rc->surf->h, 0);
                if (!obj.rgba) return false;
            }
            pgb_surf_restore_clip(&obj, pgb_surf_save_clip(rc->surf));
        }
        pgb_surface_dirty_reset(&obj);
    }
    t3_gs_snap snap;
    snap.sr = g->sr; snap.sg = g->sg; snap.sb = g->sb;
    snap.CA = apart ? (g->ca > 1e-6f ? pgb_clampf(g->CA / g->ca, 0.0f, 1.0f) : g->CA) : g->CA;
    snap.lw = g->lw; snap.miter_limit = g->miter_limit;
    snap.line_cap = g->line_cap; snap.line_join = g->line_join;
    snap.dash_len = PGB_MIN(g->dash_len, 32);
    snap.dash_phase = g->dash_phase;
    if (snap.dash_len > 0) memcpy(snap.dash, gs_dash(g), (size_t)snap.dash_len * sizeof(double));
    const t3_gs_snap *outer = g_t3_text_gs;
    g_t3_text_gs = &snap;
    bool ok = pgb_render_font_text(rc->doc, rc->resources, font, str_bytes(rc), rc->str_len,
                                   rc->font_size, g->tc, g->tw, g->tz, g->trise, rc->tm, use_ctm,
                                   apart ? &obj : rc->surf, g->fr, g->fg, g->fb, apart ? 1.0f : g->ca,
                                   apart ? PGB_BM_NORMAL : g->bm, apart ? NULL : g->smask,
                                   paints ? 0 : 3, adv_x, adv_y, rc->nthreads, rc->depth);
    g_t3_text_gs = outer;
    pgb_surf_clear_clip(&obj);
    if (ok && pat) {
        paint_alpha_with_pattern_box(rc, &obj, ox, oy, false, NULL);
    } else if (ok && apart) {
        if (bounded) group_commit_object_box(rc->grp, &obj, ox, oy, NULL, false, 0, 0, 0, g->ca, g->bm, g->smask, NULL, rc->nthreads);
        else group_commit_object(rc->grp, &obj, false, 0, 0, 0, g->ca, g->bm, g->smask, rc->nthreads);
    }
    if (apart && !bounded && !rc->t3_obj.rgba && obj.rgba) {
        int zx0 = PGB_MAX(0, obj.dirty_x0), zy0 = PGB_MAX(0, obj.dirty_y0);
        int zx1 = PGB_MIN(obj.w, obj.dirty_x1), zy1 = PGB_MIN(obj.h, obj.dirty_y1);
        if (zx1 > zx0 && zy1 > zy0) {
            size_t span = (size_t)(zx1 - zx0) * 4u;
            for (int y = zy0; y < zy1; y++) {
                memset(obj.rgba + ((size_t)y * (size_t)obj.w + (size_t)zx0) * 4u, 0, span);
            }
        }
        obj.track_dirty = false;
        rc->t3_obj = obj;
    } else {
        pgb_surface_free(&obj);
    }
    return ok;
}

/* The path that was just filled is the clip from now on. All there is within it is of that colour, and what comes next covers it
 * whole, also in the pixels that the edge splits */
static void clip_to_what_was_filled(render_ctx *rc) {
    const gs_state *const g = &rc->stk[rc->sp];
    if (rc->grp || g->fill_is_pat || g->smask || g->bm != PGB_BM_NORMAL || g->ca < 0.999f || rc->surf->rgba16) return;
    float b[4];
    if (path_is_axis_aligned_rect(&rc->path, g->ctm, &b[0], &b[1], &b[2], &b[3])) {
        bool whole = true;
        for (int i = 0; i < 4; i++) whole = whole && (fabsf(b[i] - roundf(b[i])) <= 1.0f / 512.0f || b[i] <= 0.0f || b[i] >= (float)(i % 2 ? rc->surf->h : rc->surf->w));
        if (whole) return;
    }
    if (rc->dot_active || rc->stroke_len > 0) flush_stroke_batch(rc);
    materialize_lt_if_active(rc, true);
    pgb_path_ensure_flat(&rc->path);
    commit_clip_path_cow(rc, &rc->path, g->ctm, rc->clip_eo, true);
    rc->clip_pending = false;
    const pgb_rim *const rim = rc->surf->clip_of ? pgb_mask_ref_rim(rc->surf->clip_of) : NULL;
    if (!rim || rim->h <= 0) return;
    later_settle(rc);
    const uint8_t color[4] = { pgb_f2u8(g->fr), pgb_f2u8(g->fg), pgb_f2u8(g->fb), 255u };
    pgb_inside_set(rc->surf, color);
}

static void end_path(render_ctx *rc, path_end_op op) {
    gs_state *g = &rc->stk[rc->sp];
    bool do_close  = (op == PGB_END_S_CLOSE || op == PGB_END_B_CLOSE || op == PGB_END_B_CLOSE_EO);
    bool do_fill   = (op == PGB_END_F || op == PGB_END_F_EO || op == PGB_END_B || op == PGB_END_B_EO ||
                      op == PGB_END_B_CLOSE || op == PGB_END_B_CLOSE_EO);
    bool fill_eo   = (op == PGB_END_F_EO || op == PGB_END_B_EO || op == PGB_END_B_CLOSE_EO);
    bool do_stroke = (op == PGB_END_S || op == PGB_END_S_CLOSE || op == PGB_END_B || op == PGB_END_B_EO ||
                      op == PGB_END_B_CLOSE || op == PGB_END_B_CLOSE_EO);

    if (do_close) pgb_path_close(&rc->path);

    if (rc->oc_hidden_depth > 0) {
        do_fill = false;
        do_stroke = false;
    }

    const double stroke_pad = !do_stroke ? 0.0 : 0.5 * fabs(g->lw) * fmax(g->line_join == 0 ? g->miter_limit : 1.0, 1.5) *
                              hypot(hypot(g->ctm.a, g->ctm.b), hypot(g->ctm.c, g->ctm.d)) + 3.0;
    if ((do_fill || do_stroke) && lt_leaves_out(rc, &rc->path, g->ctm, stroke_pad)) do_fill = do_stroke = false;

    /* 1. Submit requested painting operation under OLD clip */
    if (do_fill && !do_stroke && !pgb_clip_lt_is_active(rc->lt) && try_fill_speck(rc, g)) {
        rc->surf_is_uniform = false;
    } else if (do_fill) {
        bool handled_by_lt = false;
        /* The clip most pages set before anything else is no chain: the rest goes faster when it is known to be the only one */
        if (rc->lt_is_box && ++rc->lt_box_paints > LT_BOX_PAINTS) materialize_lt_if_active(rc, true);
        if (!rc->grp && pgb_clip_lt_is_active(rc->lt) && !do_stroke && !g->fill_is_pat && !g->smask && rc->stroke_len == 0) {
            if (pgb_clip_lt_paint(rc->lt, &rc->path, g->ctm, g->fr, g->fg, g->fb, g->ca, g->bm)) {
                handled_by_lt = true;
            }
        }
        if (!handled_by_lt) {
            materialize_lt_if_active(rc, true);
            pgb_path_ensure_flat(&rc->path);
            flush_stroke_batch_for_path(rc, &rc->path, g->ctm, do_stroke ? stroke_pad : 2.0);
            if (!rc->grp && rc->bg_pending) {
                if (!g->fill_is_pat && g->bm == PGB_BM_NORMAL && g->ca >= 0.999f &&
                    !rc->surf->clip && !g->smask &&
                    path_covers_full_surface_opaque_rect(&rc->path, g->ctm, rc->surf->w, rc->surf->h)) {
                    bg_not_needed(rc);
                } else {
                    ensure_bg_for_later(rc);
                }
            }
            if (do_stroke) paint_both(rc, &rc->path, g->ctm, fill_eo);
            else paint_fill(rc, &rc->path, g->ctm, fill_eo);
            rc->surf_is_uniform = false;
        }
    }

    if (do_stroke && !do_fill) {
        materialize_lt_if_active(rc, true);
        if (!rc->grp) ensure_bg_for_later(rc);
        pgb_path_ensure_flat(&rc->path);
        rc->surf_is_uniform = false;
        bool batched = (!rc->grp && !g->stroke_is_pat && !rc->clip_pending && (try_stroke_specks(rc, g) || try_stroke_zero_len_dots(rc, g)));
        if (!batched && !rc->grp && !g->stroke_is_pat && !rc->clip_pending && g->bm == PGB_BM_NORMAL && !g->smask) {
            double scale = g->ctm_scale;
            double wpx = g->lw * scale;
            if (wpx <= 0.0) wpx = PGB_THINNEST_PX;
            const bool even = stroke_is_even(g);
            bool joins_matter = !(even || stroke_is_boxes(g, &rc->path)) || stroke_is_many(&rc->path) || stroke_has_dots(g, &rc->path);
            if (!joins_matter && (g->line_cap != 1 || wpx <= THIN_CAP)) {
                float eff_a = g->CA;
                bool can_batch = true;
                uint8_t is_md = 0;
                if (g->dash_len > 0) {
                    const int dn = g->dash_len;
                    const double *dash = gs_dash(g);
                    double total_p = 0.0, on_p = 0.0;
                    if (dn & 1) {
                        for (int k = 0; k < dn; k++) total_p += dash[k] * 2.0;
                        on_p = total_p * 0.5;
                    } else {
                        for (int k = 0; k < dn; k++) { total_p += dash[k]; if ((k & 1) == 0) on_p += dash[k]; }
                    }
                    if (total_p > 0.0) {
                        if (total_p * scale < 0.002) { eff_a *= (float)(on_p / total_p); is_md = 1; }
                        else can_batch = false;
                    }
                }
                if (can_batch && (!rc->surf->clip || is_md) &&
                    !(rc->stroke_len > 0 && rc->stroke_batch[0].is_micro_dash && !is_md)) {
                    /* Flush when color or micro-dash mode changes so each same-color micro-dash family
                     * is accumulated cleanly without conflation holes! */
                    if (rc->stroke_len > 0 &&
                        (rc->stroke_batch[0].is_micro_dash != is_md ||
                         (is_md && (rc->stroke_batch[0].fr != g->sr * 255.0f ||
                                    rc->stroke_batch[0].fg != g->sg * 255.0f ||
                                    rc->stroke_batch[0].fb != g->sb * 255.0f)))) {
                        flush_stroke_batch(rc);
                    }
                    uint8_t cr = pgb_f2u8(g->sr), cg = pgb_f2u8(g->sg), cb = pgb_f2u8(g->sb), ca = pgb_f2u8(eff_a);
                    if (eff_a > 1e-6f) {
                        uint8_t cap_code = (uint8_t)g->line_cap;
                        for (size_t si = 0; si < rc->path.subs_len; si++) {
                            const pgb_subpath *sp = &rc->path.subs[si];
                            if (sp->count < 2) continue;
                            const pgb_pt *pts = rc->path.pts + sp->start;
                            size_t nseg = sp->closed ? sp->count : (sp->count - 1);
                            for (size_t k = 0; k < nseg; k++) {
                                size_t j = (k + 1 == sp->count) ? 0 : (k + 1);
                                double x0, y0, x1, y1;
                                pgb_mat_apply(g->ctm, pts[k].x, pts[k].y, &x0, &y0);
                                pgb_mat_apply(g->ctm, pts[j].x, pts[j].y, &x1, &y1);
                                push_stroke_seg(rc, x0, y0, x1, y1, even ? wpx : stroke_box_width(g, pts[j].x - pts[k].x, pts[j].y - pts[k].y), cap_code,
                                                g->sr, g->sg, g->sb, eff_a, cr, cg, cb, ca, is_md);
                            }
                            if (rc->stroke_len >= 262144) flush_stroke_batch(rc);
                        }
                        if (rc->stroke_len >= 65536) flush_stroke_batch(rc);
                    }
                    batched = true;
                }
            }
        }
        if (!batched) {
            flush_stroke_batch_for_path(rc, &rc->path, g->ctm, stroke_pad);
            paint_stroke(rc, &rc->path, g->ctm);
            if (!rc->clip_pending && rc->path.pts_cap > 262144) { /* a path that large is rarely followed by another */
                pgb_path_free(&rc->path);
                pgb_path_init(&rc->path);
            }
        }
    }

    if (rc->clip_pending && do_fill && !do_stroke && fill_eo == rc->clip_eo) clip_to_what_was_filled(rc);

    /* An upright rectangle that leaves out less than half an 8-bit level of the edge cuts nothing;
     * one seen before over an unclipped surface reuses its CoW mask instead of redrawing it */
    if (rc->clip_pending) {
        float b[4];
        if (path_is_axis_aligned_rect(&rc->path, g->ctm, &b[0], &b[1], &b[2], &b[3])) {
            const float e = 1.0f / 512.0f, W = (float)rc->surf->w, H = (float)rc->surf->h;
            if (b[0] <= e && b[1] <= e && b[2] >= W - e && b[3] >= H - e) {
                rc->clip_pending = false;
            } else if (!rc->surf->clip && !rc->clip_ref && !rc->grp && !pgb_clip_lt_is_active(rc->lt)) {
                const size_t npx = (size_t)rc->surf->w * (size_t)rc->surf->h;
                const int cap = npx <= (4u << 20) ? 4 : npx <= (16u << 20) ? 2 : npx <= (32u << 20) ? 1 : 0;
                int k = 0;
                while (k < cap && !(rc->seen_valid[k] &&
                                    rc->seen_box[k][0] == b[0] && rc->seen_box[k][1] == b[1] &&
                                    rc->seen_box[k][2] == b[2] && rc->seen_box[k][3] == b[3])) k++;
                if (k < cap) {
                    if (rc->dot_active || rc->stroke_len > 0) flush_stroke_batch(rc);
                    if (rc->seen_mask[k]) {
                        rc->clip_ref = mask_ref_retain(rc->seen_mask[k]);
                        rc_apply_clip(rc);
                        gs_state *t = &rc->stk[rc->sp];
                        t->clip_is_rect = true;
                        t->clip_x0 = b[0]; t->clip_y0 = b[1]; t->clip_x1 = b[2]; t->clip_y1 = b[3];
                        rc->surf_is_uniform = false;
                    } else {
                        pgb_path_ensure_flat(&rc->path);
                        commit_clip_path_cow(rc, &rc->path, g->ctm, rc->clip_eo, true);
                        if (rc->clip_ref) rc->seen_mask[k] = mask_ref_retain(rc->clip_ref);
                    }
                    rc->clip_pending = false;
                } else if (cap > 0) {
                    k = (int)(rc->seen_next++ % (unsigned)cap);
                    mask_ref_release(rc->seen_mask[k]);
                    rc->seen_mask[k] = NULL;
                    memcpy(rc->seen_box[k], b, sizeof b);
                    rc->seen_valid[k] = true;
                }
            }
        }
    }

    /* 2. Commit pending clip (W / W*) AFTER painting under old clip */
    if (rc->clip_pending) {
        if (rc->dot_active || rc->stroke_len > 0) flush_stroke_batch(rc);
        /* If lt is active at a shallower q depth, materialize & backfill saved clips before clipping! */
        if (pgb_clip_lt_is_active(rc->lt) && rc->sp > rc->lt_base_sp) {
            materialize_lt_if_active(rc, true);
        }
        bool admitted = false;
        const bool was_active = pgb_clip_lt_is_active(rc->lt);
        const bool over_mask = !was_active && rc->clip_ref && rc->surf->clip == rc->clip_ref->data && ++rc->lt_run >= rc->lt_run_need;
        /* What a session costs goes with the page. On a large one it pays only for a run of clips, one within another */
        const bool too_soon = !was_active && !over_mask && rc->lt_session == 0 && (uint64_t)rc->surf->w * (uint64_t)rc->surf->h > (2u << 20);
        if (!rc->grp && rc->lt && !too_soon && (!rc->surf->clip || over_mask || rc->lt_session > 0)) {
            bool use_overlay = !rc->surf_is_uniform || rc->sp > 0 || over_mask;
            float q[4];
            const bool box = !rc->surf->clip && !over_mask && rc->lt_session == 0 && (!was_active || rc->lt_is_box) &&
                             path_is_axis_aligned_rect(&rc->path, g->ctm, &q[0], &q[1], &q[2], &q[3]);
            if (pgb_clip_lt_add_clip(rc->lt, &rc->path, g->ctm, use_overlay)) {
                for (int i = 0; box && i < 4; i++)
                    rc->lt_box[i] = !was_active ? q[i] : i < 2 ? PGB_MAX(q[i], rc->lt_box[i]) : PGB_MIN(q[i], rc->lt_box[i]);
                rc->lt_is_box = box;
                rc->lt_box_paints = 0;
                lt_reach_cut(rc, !was_active, &rc->path, g->ctm);
                admitted = true;
                if (!was_active) rc->lt_base_sp = rc->sp;
                if (over_mask || rc->lt_session > 0) rc->lt_session++;
                rc->lt_run = 0;
                rc->path.defer_flatten = true;
            }
        }
        /* A chain of disks that met something else goes on as arcs, over the mask that the disks left */
        if (!admitted && pgb_clip_lt_is_disk_mode(rc->lt)) {
            materialize_lt_if_active(rc, true);
            if (!rc->grp && pgb_clip_lt_add_clip(rc->lt, &rc->path, g->ctm, true)) {
                rc->lt_is_box = false;
                rc->lt_box_paints = 0;
                lt_reach_cut(rc, true, &rc->path, g->ctm);
                admitted = true;
                rc->lt_base_sp = rc->sp;
                rc->lt_session = 1;
                rc->lt_run = 0;
                rc->path.defer_flatten = true;
            }
        }
        if (!admitted) {
            materialize_lt_if_active(rc, true);
            pgb_path_ensure_flat(&rc->path);
            commit_clip_path_cow(rc, &rc->path, g->ctm, rc->clip_eo, true);
        }
        rc->clip_pending = false;
    }

    /* 3. Discard current path on this single exit */
    pgb_path_reset(&rc->path);
    if (pgb_clip_lt_is_active(rc->lt)) rc->path.defer_flatten = true;
}

/* Nothing set yet that a form could inherit and show */
static bool gs_is_untouched(const gs_state *g) {
    return g->bm == PGB_BM_NORMAL && g->ca >= 0.999f && g->CA >= 0.999f && !g->smask && !g->fill_is_pat && !g->stroke_is_pat &&
           g->fr == 0.0f && g->fg == 0.0f && g->fb == 0.0f && g->sr == 0.0f && g->sg == 0.0f && g->sb == 0.0f && g->lw == 1.0 &&
           g->line_cap == 0 && g->line_join == 0 && g->miter_limit == 10.0 && g->dash_len == 0 && g->text_render_mode == 0 &&
           g->tc == 0.0 && g->tw == 0.0 && g->tz == 100.0 && g->trise == 0.0;
}

/* A form that is not a group is its content, as if written in place of the Do (§8.10.1): with the colours, widths and
 * opacity that were set, each object blended on its own. A texture of it, that is kept, only stands in for it when forms
 * within forms multiply beyond what a page can take */
static bool form_goes_in_place(render_ctx *rc, const pgb_obj *form_obj) {
    enum { ROOM = 2000000000 };
    const uint64_t work = (uint64_t)rc->surf->w * (uint64_t)rc->surf->h + 64u * (uint64_t)form_obj->u.stm.data_len + 20000u;
    if (rc->doc->inline_work + work > ROOM) return false;
    rc->doc->inline_work += work;
    return true;
}

/* Whether it can be told what a form inherits from here, and it leaves the same marks over anything */
static bool form_look_of(render_ctx *rc, pgb_form_look *k) {
    pgb_cs *const *def = def_spaces(rc);
    if (def[0] || def[1] || def[2]) return false; /* the form may take them from here */
    const gs_state *g = &rc->stk[rc->sp];
    if (rc->depth > 0 || rc->grp || rc->uncolored || rc->in_text || rc->clip_pending || rc->font_name[0] || rc->surf->clip ||
        pgb_clip_lt_is_active(rc->lt) || g->bm != PGB_BM_NORMAL || g->ca < 0.999f || g->CA < 0.999f || g->smask || g->fill_is_pat ||
        g->stroke_is_pat || g->dash_len || g->text_render_mode || g->tc != 0.0 || g->tw != 0.0 || g->tz != 100.0 || g->tl != 0.0 ||
        g->trise != 0.0 || (g->fill_cs_name[0] && strncmp(g->fill_cs_name, "Device", 6) != 0) ||
        (g->stroke_cs_name[0] && strncmp(g->stroke_cs_name, "Device", 6) != 0) ||
        (uint64_t)rc->surf->w * (uint64_t)rc->surf->h > 4000000u) return false;
    memset(k, 0, sizeof(*k)); /* they are compared byte by byte */
    k->lw = g->lw; k->miter_limit = g->miter_limit;
    k->fill[0] = g->fr; k->fill[1] = g->fg; k->fill[2] = g->fb;
    k->stroke[0] = g->sr; k->stroke[1] = g->sg; k->stroke[2] = g->sb;
    k->w = rc->surf->w; k->h = rc->surf->h; k->line_cap = g->line_cap; k->line_join = g->line_join;
    snprintf(k->fill_cs, sizeof(k->fill_cs), "%s", g->fill_cs_name);
    snprintf(k->stroke_cs, sizeof(k->stroke_cs), "%s", g->stroke_cs_name);
    return true;
}

/* Draws the form alone, on nothing. False if it is not to be kept */
static bool keep_form(render_ctx *rc, const pgb_obj *form_obj, const double bbox[4], pgb_kept_form *kf) {
    pgb_doc *doc = rc->doc;
    const pgb_form_look *k = &kf->look;
    if (form_may_use_backdrop(doc, form_obj)) return false;
    uint8_t *code = NULL;
    size_t clen = 0;
    if (pgb_decode_stream(doc, form_obj, rc->nthreads, &code, &clen) != 0) return false;
    /* Without resources, any name in it is of the page that shows it */
    const pgb_obj *const its = pgb_dict_val(doc, form_obj, "Resources");
    if (!(its && its->type == PGB_OBJ_DICT && its->u.dict.len > 0) && names_resources(code, clen)) { free(code); return false; }
    pgb_surface tex = pgb_surface_create(k->w, k->h, 0);
    if (!tex.rgba) { free(code); return false; }
    pgb_inside_begin(&tex);
    bool r_owned = false;
    pgb_obj *res = form_resources(doc, form_obj, &r_owned);
    render_ctx sub;
    memset(&sub, 0, sizeof(sub));
    gs_stack_init(&sub);
    sub.doc = doc; sub.surf = &tex; sub.resources = res;
    sub.ext_clip = pgb_surf_save_clip(&tex);
    sub.page_to_dev = kf->ctm; sub.nthreads = rc->nthreads; sub.depth = rc->depth + 1;
    if (sub.nthreads > 1 && clen >= 2048 && (uint64_t)tex.w * (uint64_t)tex.h >= 32768ULL)
        sub.later = pgb_later_new(&tex, sub.nthreads);
    gs_state *g = &sub.stk[0];
    gs_init_default(g, kf->ctm);
    g->lw = k->lw; g->miter_limit = k->miter_limit; g->line_cap = k->line_cap; g->line_join = k->line_join;
    g->fr = k->fill[0]; g->fg = k->fill[1]; g->fb = k->fill[2];
    g->sr = k->stroke[0]; g->sg = k->stroke[1]; g->sb = k->stroke[2];
    memcpy(g->fill_cs_name, k->fill_cs, sizeof(k->fill_cs));
    memcpy(g->stroke_cs_name, k->stroke_cs, sizeof(k->stroke_cs));
    cut_form_box(&sub, bbox, kf->ctm);
    pgb_path_init(&sub.path);
    pgb_path_init(&sub.text_clip_path);
    exec_content_bytes(&sub, code, clen, true);
    exec_content_end(&sub);
    flush_stroke_batch(&sub);
    later_settle(&sub);
    pgb_later_free(sub.later);
    free_ir_pool(&sub);
    free(sub.dot_mask);
    free(sub.hair_room.p);
    free(sub.specks);
    free(sub.specks_in);
    free(sub.speck_tab);
    free(sub.stroke_batch);
    free(sub.str_more);
    free(sub.md_flushed);
    free(sub.ink_fine);
    gs_stack_free(&sub);
    mask_ref_release(sub.clip_ref);
    clear_cached_font(&sub);
    pgb_path_free(&sub.path);
    pgb_path_free(&sub.text_clip_path);
    pgb_surface_free(&sub.t3_obj);
    if (r_owned) pgb_obj_free(res);
    free(code);
    pgb_inside_end(&tex);
    kf->rgba = tex.rgba;
    kf->drawn = NULL;
    return true;
}

/* Exact placement match so a cached form never shifts pixels relative to drawing a page alone */
static bool same_place(pgb_mat a, pgb_mat b, const double box[4]) {
    (void)box;
    return a.a == b.a && a.b == b.b && a.c == b.c && a.d == b.d && a.e == b.e && a.f == b.f;
}

/* On multi-page documents, render qualifying reusable forms through the same offscreen texture on the first
 * sighting as on subsequent ones so any page renders identically whether drawn alone or after other pages. */
static bool show_kept_form(render_ctx *rc, int num, const pgb_obj *form_obj, const double bbox[4], pgb_mat ctm) {
    enum { WORTH = 2000, MAX_KEEP_LEN = 262144 };
    pgb_form_look look;
    pgb_doc *doc = rc->doc;
    if (doc->page_count <= 1 || num <= 0 ||
        form_obj->u.stm.data_len < WORTH || form_obj->u.stm.data_len > MAX_KEEP_LEN ||
        !form_look_of(rc, &look)) return false;
    pgb_kept_form *kf = NULL;
    for (int i = 0; i < PGB_KEPT_FORMS && !kf; i++) {
        pgb_kept_form *e = &doc->kept_forms[i];
        if (e->obj_num == num && memcmp(&e->look, &look, sizeof(look)) == 0 && same_place(e->ctm, ctm, bbox)) kf = e;
    }
    if (!kf) {
        kf = &doc->kept_forms[doc->kept_forms_next++ % PGB_KEPT_FORMS];
        free(kf->rgba);
        free(kf->drawn);
        *kf = (pgb_kept_form){ .obj_num = num, .ctm = ctm };
        memcpy(&kf->look, &look, sizeof(look));
    }
    const bool cached_hit = (!kf->never && kf->rgba != NULL);
    if (!kf->never) later_settle(rc);
    if (!kf->never && !kf->rgba) kf->never = !keep_form(rc, form_obj, bbox, kf);
    if (kf->never) return false;
    if (cached_hit && !kf->drawn) kf->drawn = pgb_surface_drawn_map(kf->rgba, look.w, look.h);
    ensure_bg_cleared(rc);
    flush_stroke_batch(rc);
    rc->surf_is_uniform = false;
    const pgb_surface tex = { .w = look.w, .h = look.h, .rgba = kf->rgba, .drawn = kf->drawn };
    pgb_composite_surface(rc->surf, &tex, pgb_mat_ident(), 1.0, PGB_BM_NORMAL, NULL, rc->nthreads);
    return true;
}

/* Inline a non-group Form XObject directly onto caller's render_ctx (preserves rc->lt & CoW clip!) */
static void inline_form_xobject(render_ctx *rc, const pgb_obj *form_obj,
                                const double bbox[4], pgb_mat full_ctm, bool bbox_covers_dst) {
    if (too_deep(rc->doc, rc->depth)) return;
    /* Save outer streaming tail & state */
    uint8_t *saved_tail = rc->tail;
    size_t saved_tail_len = rc->tail_len, saved_tail_cap = rc->tail_cap;
    rc->tail = NULL;
    rc->tail_len = rc->tail_cap = 0;
    const pgb_obj *saved_res = rc->resources;
    pgb_mat saved_p2d = rc->page_to_dev;
    int saved_depth = rc->depth;
    int saved_sp = rc->sp;
    int saved_oc_sp = rc->oc_sp;
    int saved_oc_hidden = rc->oc_hidden_depth;
    const int saved_floor = rc->sp_floor, saved_oc_floor = rc->oc_floor, saved_lost = rc->lost_q;
    const bool saved_in_text = rc->in_text;
    const pgb_mat saved_tm = rc->tm, saved_tlm = rc->tlm;
    char saved_font[sizeof(rc->font_name)];
    double saved_size = rc->font_size;
    memcpy(saved_font, rc->font_name, sizeof(saved_font));

    /* Implicit ISO §8.10.1 Form q-frame (CoW, preserves rc->lt!) */
    if (gs_push_room(rc)) {
        gs_state *g = &rc->stk[rc->sp];
        gs_copy(&rc->stk[rc->sp + 1], g);
        if (pgb_clip_lt_is_active(rc->lt)) {
            rc->stk[rc->sp + 1].lt_saved_clip = true;
            rc->stk[rc->sp + 1].saved_clip_ref = NULL;
        } else {
            rc->stk[rc->sp + 1].lt_saved_clip = false;
            rc->stk[rc->sp + 1].saved_clip_ref = mask_ref_retain(rc->clip_ref);
        }
        rc->sp++;
    }
    rc->sp_floor = rc->sp;
    rc->oc_floor = rc->oc_sp;
    rc->lost_q = 0;
    gs_state *fg = &rc->stk[rc->sp];
    fg->ctm = full_ctm;
    fg->ctm_scale = pgb_mat_scale(full_ctm);
    rc->page_to_dev = full_ctm;
    rc->depth = saved_depth + 1;

    bool r_owned = false;
    pgb_obj *const res_entry = pgb_dict_get(form_obj, "Resources");
    pgb_obj *fres = pgb_resolve_kept(rc->doc, res_entry, &r_owned);
    if (fres && !(fres->type == PGB_OBJ_DICT && fres->u.dict.len == 0)) { def_drop(rc); rc->resources = fres; }

    /* Clip to Form /BBox unless it already provably covers the entire destination */
    if (!bbox_covers_dst) {
        if (rc->dot_active || rc->stroke_len > 0) flush_stroke_batch_later(rc);
        pgb_path bpath;
        pgb_path_init(&bpath);
        pgb_path_rect(&bpath, bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]);
        if (pgb_clip_lt_is_active(rc->lt) && rc->sp > rc->lt_base_sp) {
            materialize_lt_if_active(rc, true);
        }
        materialize_lt_if_active(rc, true);
        pgb_path_ensure_flat(&bpath);
        commit_clip_path_cow(rc, &bpath, full_ctm, false, true);
        pgb_path_free(&bpath);
    }

    rc->n_nums = 0;
    rc->in_array = false;
    rc->has_str = false;
    rc->str_len = 0;
    rc->tm = rc->tlm = pgb_mat_ident();

    run_content_stream_obj(rc, form_obj);
    exec_content_end(rc);
    flush_stroke_batch_later(rc);
    if (r_owned) later_settle(rc);

    /* A path or a text it leaves open ends with it */
    pgb_path_reset(&rc->path);
    rc->clip_pending = false;
    if (!saved_in_text) {
        pgb_path_reset(&rc->text_clip_path);
        rc->has_text_clip = false;
    }
    rc->in_text = saved_in_text;
    rc->tm = saved_tm;
    rc->tlm = saved_tlm;
    rc->sp_floor = saved_floor;
    rc->oc_floor = saved_oc_floor;
    rc->lost_q = saved_lost;

    /* Unwind Form q-frame (and any unbalanced inner q frames) back to saved_sp */
    while (rc->sp > saved_sp) {
        gs_state *top = &rc->stk[rc->sp];
        if (pgb_clip_lt_is_active(rc->lt)) {
            if (!top->lt_saved_clip) {
                materialize_lt_if_active(rc, false);
                mask_ref_release(rc->clip_ref);
                rc->clip_ref = top->saved_clip_ref;
                top->saved_clip_ref = NULL;
                rc_apply_clip(rc);
            }
        } else {
            mask_ref_release(rc->clip_ref);
            rc->clip_ref = top->saved_clip_ref;
            top->saved_clip_ref = NULL;
            rc_apply_clip(rc);
        }
        gs_cleanup(top);
        rc->sp--;
    }

    if (rc->resources != saved_res) def_drop(rc);
    rc->resources = saved_res;
    rc->page_to_dev = saved_p2d;
    rc->depth = saved_depth;
    rc->oc_sp = saved_oc_sp;
    rc->oc_hidden_depth = saved_oc_hidden;
    memcpy(rc->font_name, saved_font, sizeof(saved_font));
    rc->font_size = saved_size;
    /* They may go away now, or with the form they are written in, and others take their address */
    if (fres && (r_owned || fres == res_entry)) {
        if (rc->cached_fdict_res == fres) clear_cached_font(rc);
        if (rc->neutral_gs_res == fres) rc->neutral_gs_res = NULL;
    }
    if (r_owned) pgb_obj_free(fres);

    free(rc->tail);
    rc->tail = saved_tail;
    rc->tail_len = saved_tail_len;
    rc->tail_cap = saved_tail_cap;
}

/* Whether this box and the clip in force cut s only between pixels, or at its border. Objects painted straight on are
 * cut one by one, which leaves what a surface cut once would only where each pixel is wholly in or out */
static bool cuts_whole_pixels(const pgb_surface *s, double x0, double y0, double x1, double y1) {
    const double side[4] = { x0, y0, x1, y1 }, rim[4] = { 1.0, 1.0, s->w - 1.0, s->h - 1.0 };
    for (int i = 0; i < 4; i++) {
        if (i < 2 ? side[i] <= rim[i] : side[i] >= rim[i]) continue;
        if (!(fabs(side[i] - nearbyint(side[i])) <= 1.0 / 16.0)) return false;
    }
    if (!s->clip) return true;
    int cx0, cy0, cx1, cy1;
    pgb_surf_clip_bounds(s, &cx0, &cy0, &cx1, &cy1);
    const int ax = PGB_MAX(PGB_MAX(cx0, 1), (int)pgb_clampd(floor(x0), 0.0, s->w));
    const int ay = PGB_MAX(PGB_MAX(cy0, 1), (int)pgb_clampd(floor(y0), 0.0, s->h));
    const int bx = PGB_MIN(PGB_MIN(cx1, s->w - 1), (int)pgb_clampd(ceil(x1), 0.0, s->w));
    const int by = PGB_MIN(PGB_MIN(cy1, s->h - 1), (int)pgb_clampd(ceil(y1), 0.0, s->h));
    const int ox = s->clip_bounded ? s->clip_x0 : 0, oy = s->clip_bounded ? s->clip_y0 : 0;
    const size_t stride = (size_t)(s->clip_bounded ? s->clip_w : s->w);
    for (int y = ay; y < by; y++) {
        if (s->clip_flat && y > ay + 1 && y < by - 1) continue; /* like the one before */
        const uint8_t *m = s->clip + (size_t)(s->clip_flat ? pgb_clip_flat_row(y - oy, s->clip_h) : y - oy) * stride;
        unsigned part = 0;
        for (int x = ax - ox; x < bx - ox; x++) part |= (unsigned)((uint8_t)(m[x] - 1u) < 254u);
        if (part) return false;
    }
    return true;
}

/* A transparency group drawn with Normal, opaque and without mask, onto something that is not a knockout, needs no
 * surface of its own (ISO 32000-1 §11.4): painted straight on, the result is the same if it is not a knockout itself
 * and, when isolated, nothing in it looks behind, as long as no edge that cuts it splits a pixel. Drawn many times, it
 * keeps its texture instead. False if not drawn */
static bool dissolve_group(render_ctx *rc, int num, const pgb_obj *form_obj) {
    enum { USES = 16, ROOM = 256 * 1024 * 1024 };
    pgb_doc *doc = rc->doc;
    const gs_state *g = &rc->stk[rc->sp];
    if (num <= 0 || rc->grp || g->bm != PGB_BM_NORMAL || g->ca < 0.999f || g->CA < 0.999f || g->smask || rc->depth > 24 ||
        rc->in_text || rc->clip_pending || rc->path.pts_len) /* what is left open would run into the content */
        return false;
    const unsigned slot = (unsigned)num % (sizeof(doc->group_memo) / sizeof(doc->group_memo[0]));
    if (doc->group_memo[slot].num != num || doc->group_memo[slot].page_seq != doc->page_seq) {
        bool o = false, ro = false, plain = false;
        pgb_obj *grp = pgb_resolve(doc, pgb_dict_get(form_obj, "Group"), &o);
        pgb_obj *res = pgb_resolve(doc, pgb_dict_get(form_obj, "Resources"), &ro);
        if (grp && grp->type == PGB_OBJ_DICT && res && res->type == PGB_OBJ_DICT) {
            const pgb_obj *iso = pgb_dict_val(doc, grp, "I"), *ko = pgb_dict_val(doc, grp, "K");
            plain = !(ko && ko->type == PGB_OBJ_BOOL && ko->u.b);
            if (plain && iso && iso->type == PGB_OBJ_BOOL && iso->u.b) {
                /* A gray group turns what it holds gray: that takes its texture */
                pgb_cs *space = pgb_cs_load(doc, NULL, pgb_dict_get(grp, "CS"));
                const bool gray = space && pgb_cs_components(space) == 1 && pgb_cs_get_kind(space) != PGB_CS_INDEXED;
                pgb_cs_free(doc, space);
                int visited[64], n_vis = 0;
                plain = !gray && !form_may_use_backdrop_rec(doc, form_obj, visited, &n_vis, 0, true);
            }
        }
        if (ro) pgb_obj_free(res);
        if (o) pgb_obj_free(grp);
        doc->group_memo[slot].num = num;
        doc->group_memo[slot].page_seq = doc->page_seq;
        doc->group_memo[slot].uses = 0;
        doc->group_memo[slot].plain = plain;
    }
    if (!doc->group_memo[slot].plain || doc->group_memo[slot].uses >= USES) return false;

    double bbox[4];
    pgb_mat fmat;
    parse_form_bbox_matrix(doc, form_obj, bbox, &fmat);
    const pgb_mat full_ctm = pgb_mat_mul(fmat, g->ctm);
    const double bw = bbox[2] - bbox[0], bh = bbox[3] - bbox[1];
    if (!(bw > 1e-9 && bh > 1e-9)) return false;
    if (hypot(full_ctm.a * bw, full_ctm.b * bw) < 0.05 && hypot(full_ctm.c * bh, full_ctm.d * bh) < 0.05) return false;
    double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
    for (int i = 0; i < 4; i++) {
        double x, y;
        pgb_mat_apply(full_ctm, i & 1 ? bbox[2] : bbox[0], i & 2 ? bbox[3] : bbox[1], &x, &y);
        x0 = fmin(x0, x); x1 = fmax(x1, x); y0 = fmin(y0, y); y1 = fmax(y1, y);
    }
    const double W = rc->surf->w, H = rc->surf->h, btol = 1.0 / 512.0;
    if (mat_turns(full_ctm) || !(x1 > 0.0 && y1 > 0.0 && x0 < W && y0 < H)) return false;
    materialize_lt_if_active(rc, true);
    if (!cuts_whole_pixels(rc->surf, x0, y0, x1, y1)) return false;
    const double seen = (fmin(x1, W) - fmax(x0, 0.0)) * (fmin(y1, H) - fmax(y0, 0.0));
    const uint64_t work = (uint64_t)seen + 64u * (uint64_t)form_obj->u.stm.data_len + 20000u;
    if (doc->dissolved_work + work > ROOM) return false;
    doc->dissolved_work += work;
    doc->group_memo[slot].uses++;
    inline_form_xobject(rc, form_obj, bbox, full_ctm, x0 <= btol && y0 <= btol && x1 >= W - btol && y1 >= H - btol);
    return true;
}

/* Colour operators (§8.6.8), shared by the fill and stroke sides of the state */
static void set_rgb(gs_state *g, bool stroke, float r, float gr, float b) {
    if (stroke) { g->sr = r; g->sg = gr; g->sb = b; }
    else { g->fr = r; g->fg = gr; g->fb = b; }
}
static bool set_color_by_count(render_ctx *rc, bool stroke, int n) {
    const double *v = rc->nums + rc->n_nums - n;
    gs_state *g = &rc->stk[rc->sp];
    if (rc->n_nums < n) return false;
    const pgb_cs *const def = def_spaces(rc)[n == 1 ? 0 : n - 2];
    if (PGB_UNLIKELY(def != NULL)) {
        float rgb[3];
        pgb_cs_to_rgb(def, v, rgb);
        set_rgb(g, stroke, rgb[0], rgb[1], rgb[2]);
    } else if (n == 1) {
        float y = (float)pgb_clampd(v[0], 0.0, 1.0);
        set_rgb(g, stroke, y, y, y);
    } else if (n == 3) {
        set_rgb(g, stroke, (float)pgb_clampd(v[0], 0.0, 1.0), (float)pgb_clampd(v[1], 0.0, 1.0),
                (float)pgb_clampd(v[2], 0.0, 1.0));
    } else {
        float rgb[3];
        pgb_icc_cmyk(NULL, v, rgb);
        set_rgb(g, stroke, rgb[0], rgb[1], rgb[2]);
    }
    return true;
}
static void set_device_color(render_ctx *rc, bool stroke, int n) {
    gs_state *g = &rc->stk[rc->sp];
    if (rc->uncolored || !set_color_by_count(rc, stroke, n)) return;
    if (stroke) { g->stroke_is_pat = false; g->stroke_cs_name[0] = '\0'; }
    else { g->fill_is_pat = false; g->fill_cs_name[0] = '\0'; }
}
static pgb_cs *load_named_cs(render_ctx *rc, const char *name) {
    pgb_obj nm;
    memset(&nm, 0, sizeof(nm));
    nm.type = PGB_OBJ_NAME;
    nm.u.name = (char *)name;
    return rc_load_cs(rc, &nm);
}
static void set_color_space(render_ctx *rc, bool stroke) {
    if (rc->uncolored) return;
    gs_state *g = &rc->stk[rc->sp];
    char *name = stroke ? g->stroke_cs_name : g->fill_cs_name;
    snprintf(name, sizeof(g->fill_cs_name), "%.63s", rc->last_name);
    pgb_cs *cs = load_named_cs(rc, rc->last_name);
    const bool none = cs && pgb_cs_is_none(cs);
    bool pat = none || (cs && pgb_cs_get_kind(cs) == PGB_CS_PATTERN); /* no colour stands for /None: it paints like a missing pattern */
    if (stroke) g->stroke_none = none; else g->fill_none = none;
    if (stroke) { g->stroke_is_pat = pat; g->stroke_pat_name[0] = '\0'; }
    else { g->fill_is_pat = pat; g->fill_pat_name[0] = '\0'; }
    if (cs && !pat) {
        /* Initial colour: full tint for Separation and DeviceN, black for CMYK, zero for the rest */
        double v[PGB_FN_MAX_OUT] = {0};
        float rgb[3];
        pgb_cs_kind kind = pgb_cs_get_kind(cs);
        if (kind == PGB_CS_TINT) for (int i = 0; i < PGB_FN_MAX_OUT; i++) v[i] = 1.0;
        if (kind == PGB_CS_CMYK) v[3] = 1.0;
        pgb_cs_to_rgb(cs, v, rgb);
        set_rgb(g, stroke, rgb[0], rgb[1], rgb[2]);
    }
    pgb_cs_free(rc->doc, cs);
    if (strcmp(name, "DeviceRGB") == 0) name[0] = '\0';
}
static void set_color(render_ctx *rc, bool stroke) {
    if (rc->uncolored) return;
    gs_state *g = &rc->stk[rc->sp];
    const char *cs_name = stroke ? g->stroke_cs_name : g->fill_cs_name;
    int nn = rc->n_nums;
    if (stroke ? g->stroke_is_pat : g->fill_is_pat) {
        if (!rc->last_name[0] || (stroke ? g->stroke_none : g->fill_none)) return;
        snprintf(stroke ? g->stroke_pat_name : g->fill_pat_name, sizeof(g->fill_pat_name), "%.63s", rc->last_name);
        const pgb_obj *const res = resources_with(rc, "Pattern", rc->last_name);
        if (stroke) { g->stroke_pat_res = res; g->stroke_pat_base = rc->page_to_dev; }
        else { g->fill_pat_res = res; g->fill_pat_base = rc->page_to_dev; }
        if (nn == 0) return;
        /* Uncoloured tiling patterns take their colour from the operands, in the underlying space */
        pgb_cs *cs = load_named_cs(rc, cs_name);
        const pgb_cs *base = cs ? pgb_cs_base(cs) : NULL;
        bool done = base && nn >= pgb_cs_components(base);
        if (done) {
            float rgb[3];
            pgb_cs_to_rgb(base, rc->nums, rgb);
            set_rgb(g, stroke, rgb[0], rgb[1], rgb[2]);
        }
        pgb_cs_free(rc->doc, cs);
        if (!done) set_color_by_count(rc, stroke, nn >= 4 ? 4 : nn >= 3 ? 3 : 1);
        return;
    }
    if (cs_name[0] && (stroke ? eval_named_cs_rgb(rc, cs_name, rc->nums, nn, &g->sr, &g->sg, &g->sb)
                              : eval_named_cs_rgb(rc, cs_name, rc->nums, nn, &g->fr, &g->fg, &g->fb))) return;
    if (nn == 1 || nn >= 3) set_color_by_count(rc, stroke, nn == 4 ? 4 : nn >= 3 ? 3 : 1); /* four: the space that k left */
}

/* ============================================================================
 * Content Stream Operator Dispatch (supports all ISO 32000 + Pluma variants!)
 * ============================================================================ */
static bool support_draw(render_ctx *rc,int num,const pgb_obj *xo,bool repeated) {
    const gs_state *g=&rc->stk[rc->sp];
    if (num<=0 || !rc->field || rc->depth || rc->grp || rc->in_text || rc->uncolored ||
        rc->surf!=rc->field->surface || rc->surf->clip || rc->clip_pending || rc->path.pts_len ||
        pgb_clip_lt_is_active(rc->lt) || g->bm!=PGB_BM_NORMAL || g->ca!=1.f || g->CA!=1.f ||
        g->smask || g->fill_is_pat || g->fill_none || xo->u.stm.mem || pgb_dict_get(xo,"OC")) return false;
    if (!repeated && (xo->u.stm.data_len>256 || pgb_dict_get(xo,"Group"))) return false;
    if (rc->proof_num!=num || rc->proof_off!=xo->u.stm.data_off) {
        if (rc->proof_attempts>=128) return false;
        rc->proof_attempts++;
        rc->proof_num=num; rc->proof_off=xo->u.stm.data_off;
        rc->proved_stamp=false;
        int fuel=24;
        rc->proved_opaque=support_form(rc->doc,xo,0,&fuel,rc->stamp,&rc->proved_stamp);
    }
    if (!rc->proved_opaque) return false;
    if (repeated && !def_spaces(rc)[0] && !def_spaces(rc)[1] && !def_spaces(rc)[2]) return true;
    if (!rc->proved_stamp) return false;
    double box[4];
    pgb_mat m;
    if (pgb_dict_nums(rc->doc,xo,"BBox",box,4)!=4) return false;
    parse_form_bbox_matrix(rc->doc,xo,box,&m);
    m=pgb_mat_mul(m,g->ctm);
    const double *v=rc->stamp;
    const double x0=fmax(box[0],fmin(v[0],v[0]+v[2])),y0=fmax(box[1],fmin(v[1],v[1]+v[3]));
    const double x1=fmin(box[2],fmax(v[0],v[0]+v[2])),y1=fmin(box[3],fmax(v[1],v[1]+v[3]));
    if (!(x0<x1 && y0<y1)) return true;
    /* A rectangle through a Form is clipped in its own coordinate space.
     * In particular the caller's ink cannot be lost to a texture quota. */
    flush_stroke_batch_later(rc);
    ensure_bg_for_later(rc);
    pgb_path rect;
    pgb_path_init(&rect);
    pgb_path_rect(&rect,x0,y0,x1-x0,y1-y0);
    pgb_path_ensure_flat(&rect);
    paint_fill(rc,&rect,m,false);
    pgb_path_free(&rect);
    rc->surf_is_uniform=false;
    return true;
}

static void dispatch_op(render_ctx *rc, const uint8_t *os, size_t olen);

/* Where glyphs that lie one on another are not to be painted as a single shape, and it would be seen */
static bool letters_show_through(const render_ctx *rc) {
    const gs_state *g = &rc->stk[rc->sp];
    return g->letters_add_up && !rc->by_letter && rc->str_len > 1 && (g->ca < 0.999f || g->CA < 0.999f || g->bm != PGB_BM_NORMAL || g->smask);
}

static void show_letter_by_letter(render_ctx *rc) {
    uint8_t few[sizeof(rc->str_buf)], *const more = rc->str_more, *const str = more ? more : few;
    pgb_tj_adj tj[sizeof(rc->tj) / sizeof(rc->tj[0])];
    const size_t n = rc->str_len;
    const int n_tj = rc->n_tj;
    if (!more) memcpy(few, rc->str_buf, n);
    rc->str_more = NULL;
    memcpy(tj, rc->tj, (size_t)n_tj * sizeof(tj[0]));
    rc->by_letter = true;
    int k = 0;
    for (size_t at = 0; at < n;) {
        rc->str_len = PGB_MIN(n - at, (size_t)4); /* no code is longer */
        memcpy(rc->str_buf, str + at, rc->str_len);
        rc->n_tj = 0;
        for (int i = k; i < n_tj && tj[i].offset <= at + rc->str_len; i++) rc->tj[rc->n_tj++] = (pgb_tj_adj){ tj[i].offset - (uint32_t)at, tj[i].value };
        rc->has_str = true;
        dispatch_op(rc, (const uint8_t *)"Tj", 2);
        at += PGB_MAX(pgb_font_code_bytes(), (size_t)1);
        while (k < n_tj && tj[k].offset <= at) k++;
    }
    rc->str_more = more;
    rc->by_letter = false;
}

static void dispatch_op(render_ctx *rc, const uint8_t *os, size_t olen) {
    gs_state *g = &rc->stk[rc->sp];
    double *N = rc->nums;
    int nn = rc->n_nums;

    if (olen == 1 && (os[0] == '\'' || os[0] == '"')) {
        /* ISO 32000-1 Table 109: next line (setting Tw and Tc first for ") and show the string */
        if (os[0] == '"' && nn >= 2) { g->tw = N[nn - 2]; g->tc = N[nn - 1]; }
        pgb_mat tr = { 1, 0, 0, 1, 0.0, -g->tl };
        rc->tlm = pgb_mat_mul(tr, rc->tlm);
        rc->tm = rc->tlm;
        os = (const uint8_t *)"Tj";
        olen = 2;
    }

    if (olen == 1) {
        switch (os[0]) {
        case 'q':
            /* CoW frame push: NEVER eagerly materialize rc->lt or memcpy(W*H)! */
            rc->lt_run = 0;
            flush_before_state_change(rc);
            if (gs_is_as_saved(rc)) {
                rc->stk[rc->sp].again++;
            } else if (gs_push_room(rc)) {
                g = &rc->stk[rc->sp];
                snprintf(g->saved_font, sizeof(g->saved_font), "%s", rc->font_name);
                g->saved_font_size = rc->font_size;
                gs_copy(&rc->stk[rc->sp + 1], g);
                if (pgb_clip_lt_is_active(rc->lt)) {
                    rc->stk[rc->sp + 1].lt_saved_clip = true;
                    rc->stk[rc->sp + 1].saved_clip_ref = NULL;
                } else {
                    rc->stk[rc->sp + 1].lt_saved_clip = false;
                    rc->stk[rc->sp + 1].saved_clip_ref = mask_ref_retain(rc->clip_ref);
                }
                rc->sp++;
            } else {
                rc->lost_q++;
            }
            break;
        case 'Q':
            flush_before_state_change(rc);
            rc->lt_run = 0;
            if (rc->lost_q > 0) {
                rc->lost_q--;
            } else if (rc->sp > rc->sp_floor) {
                const bool clip_changes = pgb_clip_lt_is_active(rc->lt) ? !g->lt_saved_clip : (g->saved_clip_ref != rc->clip_ref);
                if (rc->stroke_len > 0 && clip_changes)
                    flush_stroke_batch(rc);
                if (pgb_clip_lt_is_active(rc->lt)) {
                    if (!g->lt_saved_clip) {
                        /* lt started inside this q..Q frame -> materialize pixels and restore outer clip */
                        materialize_lt_if_active(rc, false);
                        mask_ref_release(rc->clip_ref);
                        rc->clip_ref = g->saved_clip_ref;
                        g->saved_clip_ref = NULL;
                        rc_apply_clip(rc);
                    }
                    /* else: no clip modified inside q..Q -> keep rc->lt live in O(1)! */
                } else {
                    mask_ref_release(rc->clip_ref);
                    rc->clip_ref = g->saved_clip_ref;
                    g->saved_clip_ref = NULL;
                    rc_apply_clip(rc);
                }
                const uint32_t again = g->again;
                gs_cleanup(g);
                rc->sp--;
                g = &rc->stk[rc->sp];
                snprintf(rc->font_name, sizeof(rc->font_name), "%s", g->saved_font);
                rc->font_size = g->saved_font_size;
                if (again > 0) { /* and saves it again: there is room */
                    gs_copy(&rc->stk[rc->sp + 1], g);
                    rc->stk[rc->sp + 1].lt_saved_clip = pgb_clip_lt_is_active(rc->lt);
                    rc->stk[rc->sp + 1].saved_clip_ref = pgb_clip_lt_is_active(rc->lt) ? NULL : mask_ref_retain(rc->clip_ref);
                    rc->stk[++rc->sp].again = again - 1;
                }
            }
            break;
        case 'm':
            if (nn >= 2) pgb_path_moveto(&rc->path, N[nn - 2], N[nn - 1]);
            break;
        case 'l':
            if (nn >= 2) pgb_path_lineto(&rc->path, N[nn - 2], N[nn - 1]);
            break;
        case 'c':
            rc->path.straight_tol = straight_tol_of(g);
            if (nn >= 6) pgb_path_curveto(&rc->path, N[nn - 6], N[nn - 5], N[nn - 4], N[nn - 3], N[nn - 2], N[nn - 1]);
            break;
        case 'v':
            rc->path.straight_tol = straight_tol_of(g);
            if (nn >= 4) pgb_path_curveto(&rc->path, rc->path.cur_x, rc->path.cur_y, N[nn - 4], N[nn - 3], N[nn - 2], N[nn - 1]);
            break;
        case 'y':
            rc->path.straight_tol = straight_tol_of(g);
            if (nn >= 4) pgb_path_curveto(&rc->path, N[nn - 4], N[nn - 3], N[nn - 2], N[nn - 1], N[nn - 2], N[nn - 1]);
            break;
        case 'h':
            pgb_path_close(&rc->path);
            break;
        case 'w':
            if (nn >= 1) g->lw = N[nn - 1];
            break;
        case 'J':
            if (nn >= 1) g->line_cap = pgb_itrunc(N[nn - 1]);
            break;
        case 'j':
            if (nn >= 1) g->line_join = pgb_itrunc(N[nn - 1]);
            break;
        case 'M':
            if (nn >= 1 && N[nn - 1] >= 1.0) g->miter_limit = N[nn - 1];
            break;
        case 'd':
            if (nn >= 1) {
                static const double solid[1];
                gs_set_dash(rc->doc, g, rc->n_arr_nums > 0 ? rc->arr_nums : solid, rc->n_arr_nums, N[nn - 1]);
                if (rc->n_arr_nums > 0) rc->tm = rc->arr_tm; /* these numbers moved no text */
                rc->n_arr_nums = 0;
            }
            break;
        case 'g': case 'G': case 'k': case 'K':
            set_device_color(rc, os[0] == 'G' || os[0] == 'K', (os[0] | 32) == 'g' ? 1 : 4);
            break;
        case 'W':
            rc->clip_pending = true; rc->clip_eo = false;
            break;
        case 'n':
            end_path(rc, PGB_END_N);
            break;
        case 'f': case 'F':
            end_path(rc, PGB_END_F);
            break;
        case 'S':
            end_path(rc, PGB_END_S);
            break;
        case 's':
            end_path(rc, PGB_END_S_CLOSE);
            break;
        case 'B':
            end_path(rc, PGB_END_B);
            break;
        case 'b':
            end_path(rc, PGB_END_B_CLOSE);
            break;
        }
    } else if (olen == 2) {
        if (memcmp(os, "cm", 2) == 0 && nn >= 6) {
            pgb_mat m = { N[nn-6], N[nn-5], N[nn-4], N[nn-3], N[nn-2], N[nn-1] };
            if (!(fabs(m.a - 1.0) <= 1e-12 && fabs(m.b) <= 1e-12 && fabs(m.c) <= 1e-12 &&
                  fabs(m.d - 1.0) <= 1e-12 && fabs(m.e) <= 1e-12 && fabs(m.f) <= 1e-12)) {
                g->ctm = pgb_mat_mul(m, g->ctm);
                g->ctm_scale = pgb_mat_scale(g->ctm);
            }
        } else if (memcmp(os, "re", 2) == 0 && nn >= 4) {
            pgb_path_rect(&rc->path, N[nn-4], N[nn-3], N[nn-2], N[nn-1]);
        } else if (memcmp(os, "rg", 2) == 0 || memcmp(os, "RG", 2) == 0) {
            set_device_color(rc, os[0] == 'R', 3);
        } else if (memcmp(os, "cs", 2) == 0 || memcmp(os, "CS", 2) == 0) {
            set_color_space(rc, os[0] == 'C');
        } else if (memcmp(os, "sc", 2) == 0 || memcmp(os, "SC", 2) == 0) {
            set_color(rc, os[0] == 'S');
        } else if (memcmp(os, "d1", 2) == 0) {
            rc->uncolored = true; /* the glyph is a stencil: colour comes from the text state (§9.6.5.2) */
        } else if (memcmp(os, "gs", 2) == 0) {
            apply_extgstate(rc, rc->last_name);
        } else if (memcmp(os, "sh", 2) == 0) {
            if (rc->oc_hidden_depth == 0) {
                materialize_lt_if_active(rc, true);
                if (!rc->grp) ensure_bg_cleared(rc);
                flush_stroke_batch(rc);
                rc->surf_is_uniform = false;
                pgb_surface *const page = rc->surf;
                const pgb_clip_state clip = pgb_surf_save_clip(page);
                uint8_t *const whole = clip_whole_pixels(rc);
                if (rc->grp) {
                    int x0, y0, x1, y1;
                    pgb_surf_clip_bounds(rc->surf, &x0, &y0, &x1, &y1);
                    pgb_surface obj = { 0 };
                    if (x1 > x0 && y1 > y0) obj = pgb_surface_create(x1 - x0, y1 - y0, 0);
                    if (obj.rgba) {
                        const pgb_mat shift = { 1.0, 0.0, 0.0, 1.0, -(double)x0, -(double)y0 }, saved_ctm = g->ctm;
                        pgb_surface *saved_surf = rc->surf;
                        float saved_ca = g->ca;
                        pgb_blend_mode saved_bm = g->bm;
                        const uint8_t *saved_sm = g->smask;
                        rc->surf = &obj; g->ca = 1.0f; g->bm = PGB_BM_NORMAL; g->smask = NULL;
                        g->ctm = pgb_mat_mul(g->ctm, shift);
                        render_shading(rc, rc->last_name);
                        rc->surf = saved_surf; g->ca = saved_ca; g->bm = saved_bm; g->smask = saved_sm;
                        g->ctm = saved_ctm;
                        group_commit_object_box(rc->grp, &obj, x0, y0, rc->surf, false, 0, 0, 0, g->ca, g->bm, g->smask, NULL, rc->nthreads);
                        pgb_surface_free(&obj);
                    }
                } else {
                    render_shading(rc, rc->last_name);
                }
                pgb_surf_restore_clip(page, clip);
                free(whole);
            }
        } else if (memcmp(os, "Do", 2) == 0) {
            bool repeated=rc->repeat_do;
            rc->repeat_do=false;
            if (rc->oc_hidden_depth == 0 && rc->resources && rc->last_name[0]) {
                pgb_obj *xod = pgb_dict_get(resources_with(rc, "XObject", rc->last_name), "XObject");
                bool xd_o = false; xod = pgb_resolve(rc->doc, xod, &xd_o);
                if (xod) {
                    pgb_obj *xref = pgb_dict_get(xod, rc->last_name);
                    int xnum = (xref && xref->type == PGB_OBJ_REF) ? xref->u.ref.num : 0;
                    bool x_o = false; pgb_obj *xo = pgb_resolve_kept(rc->doc, xref, &x_o);
                    if (xo && xo->type == PGB_OBJ_STREAM) {
                        /* ISO §8.11.3.2: check XObject /OC visibility via OCMD/OCG */
                        pgb_obj *xoc = pgb_dict_get(xo, "OC");
                        if (!xoc || !pgb_oc_dict_is_hidden(rc->doc, xoc)) {
                            pgb_obj *st = pgb_dict_val(rc->doc, xo, "Subtype");
                            if (st && st->type == PGB_OBJ_NAME) {
                                const int open_was = rc->doc->n_forms_open;
                                if (!form_opens(rc->doc, xnum)) {
                                } else if (rc->tree) {
                                    tree_take_layer(rc, xnum, xo);
                                } else if (strcmp(st->u.name, "Form") == 0 && xo->u.stm.data_len == 0) {
                                    /* Empty Form XObject draws nothing and leaves caller state intact (§8.10.1) */
                                } else if (strcmp(st->u.name,"Form")==0 && support_draw(rc,xnum,xo,repeated)) {
                                    /* Directly drawn or overwritten at every point of its support. */
                                } else if (strcmp(st->u.name, "Form") == 0) {
                                    /* A group is painted in place if it needs no surface, else by render_form_xobject_ex */
                                    bool has_group_key = (pgb_dict_get(xo, "Group") != NULL);
                                    if (rc->grp) later_settle(rc);
                                    bool did_inline = has_group_key && dissolve_group(rc, xnum, xo);
                                    if (!has_group_key) {
                                        double bbox[4];
                                        pgb_mat fmat;
                                        parse_form_bbox_matrix(rc->doc, xo, bbox, &fmat);
                                        pgb_mat full_ctm = pgb_mat_mul(fmat, g->ctm);
                                        double bw = fabs(bbox[2] - bbox[0]), bh = fabs(bbox[3] - bbox[1]);
                                        double proj_w = hypot(full_ctm.a * bw, full_ctm.b * bw);
                                        double proj_h = hypot(full_ctm.c * bh, full_ctm.d * bh);
                                        double bminx = 1e30, bminy = 1e30, bmaxx = -1e30, bmaxy = -1e30;
                                        for (int ci = 0; ci < 4; ci++) {
                                            double cx = (ci & 1) ? bbox[2] : bbox[0];
                                            double cy = (ci & 2) ? bbox[3] : bbox[1];
                                            double dx, dy;
                                            pgb_mat_apply(full_ctm, cx, cy, &dx, &dy);
                                            if (dx < bminx) bminx = dx;
                                            if (dx > bmaxx) bmaxx = dx;
                                            if (dy < bminy) bminy = dy;
                                            if (dy > bmaxy) bmaxy = dy;
                                        }
                                        const double btol = 1.0 / 512.0;
                                        bool bbox_covers_dst = (bminx <= btol && bminy <= btol &&
                                                                bmaxx >= (double)rc->surf->w - btol &&
                                                                bmaxy >= (double)rc->surf->h - btol);
                                        int max_dim = rc->surf->w > rc->surf->h ? rc->surf->w : rc->surf->h;
                                        if (max_dim < 64) max_dim = 64;
                                        int cw, ch;
                                        if (fabs(full_ctm.b) < 1e-6 && fabs(full_ctm.c) < 1e-6 &&
                                            fabs(proj_w - (double)rc->surf->w) < 1.5 &&
                                            fabs(proj_h - (double)rc->surf->h) < 1.5) {
                                            cw = rc->surf->w; ch = rc->surf->h;
                                        } else {
                                            pick_group_texture_size(rc->doc, xnum, proj_w, proj_h, max_dim, mat_turns(full_ctm), 0, &cw, &ch);
                                        }
                                        bool too_big = (uint64_t)cw * (uint64_t)ch > 8000000ULL;
                                        pgb_tex_cache_entry *ce = find_tex_cache_entry(rc->doc, xnum, cw, ch, 0, true);
                                        bool has_cached = (ce && (ce->rgba != NULL || ce->rgba16 != NULL));
                                        bool can_inline = (rc->grp != NULL ||
                                                           (!has_cached && bbox_covers_dst &&
                                                            ((rc->depth <= 2 && (!ce || ce->use_count < 1)) ||
                                                             (rc->depth <= 1 && too_big))));
                                        /* Over the whole page and with nothing to inherit, a second time on the same page comes from its texture */
                                        const bool plain = gs_is_untouched(g);
                                        if (!plain && !rc->grp) can_inline = false;
                                        did_inline = !rc->grp && show_kept_form(rc, xnum, xo, bbox, full_ctm);
                                        const bool in_place = !did_inline && !can_inline && !(plain && bbox_covers_dst) && form_goes_in_place(rc, xo);
                                        can_inline = !did_inline && (can_inline || in_place);
                                        if (can_inline && bw > 1e-9 && bh > 1e-9 && (proj_w >= 0.05 || proj_h >= 0.05)) {
                                            if (!rc->grp && !in_place && !ce && xnum > 0 && !too_big) {
                                                pgb_tex_cache_entry *ne = alloc_tex_cache_slot(rc->doc);
                                                if (ne) {
                                                    memset(ne, 0, sizeof(*ne));
                                                    ne->obj_num = xnum; ne->w = cw; ne->h = ch;
                                                    ne->is_mesh = false; ne->is_group = false;
                                                    ne->page_seq = rc->doc->page_seq;
                                                    ne->use_count = 1; ne->rgba = NULL;
                                                }
                                            }
                                            inline_form_xobject(rc, xo, bbox, full_ctm, bbox_covers_dst);
                                            did_inline = true;
                                        }
                                    }
                                    if (!did_inline) {
                                        materialize_lt_if_active(rc, true);
                                        if (!rc->grp) ensure_bg_cleared(rc);
                                        flush_stroke_batch(rc);
                                        rc->surf_is_uniform = false;
                                        render_form_xobject_ex(rc->doc, xnum, xo, g->ctm, rc->surf, rc->grp,
                                                               g->ca, g->bm, g->smask, rc->nthreads,
                                                               rc->depth + 1, false, rc);
                                    }
                                } else if (strcmp(st->u.name, "Image") == 0) {
                                    later_settle(rc);
                                    materialize_lt_if_active(rc, true);
                                    if (!rc->grp) ensure_bg_cleared(rc);
                                    flush_stroke_batch(rc);
                                    rc->surf_is_uniform = false;
                                    render_image_xobject(rc, xo);
                                }
                                rc->doc->n_forms_open = open_was;
                            }
                        }
                    }
                    if (x_o) {
                        later_settle(rc);
                        pgb_obj_free(xo);
                    }
                }
                if (xd_o) pgb_obj_free(xod);
            }
        } else if (memcmp(os, "f*", 2) == 0) {
            end_path(rc, PGB_END_F_EO);
        } else if (memcmp(os, "B*", 2) == 0) {
            end_path(rc, PGB_END_B_EO);
        } else if (memcmp(os, "b*", 2) == 0) {
            end_path(rc, PGB_END_B_CLOSE_EO);
        } else if (memcmp(os, "W*", 2) == 0) {
            rc->clip_pending = true; rc->clip_eo = true;
        } else if (memcmp(os, "BT", 2) == 0) {
            rc->in_text = true;
            rc->tm = pgb_mat_ident();
            rc->tlm = pgb_mat_ident();
            pgb_path_reset(&rc->text_clip_path);
            rc->has_text_clip = false;
        } else if (memcmp(os, "ET", 2) == 0) {
            rc->in_text = false;
            commit_text_clip(rc);
        } else if (memcmp(os, "Tf", 2) == 0 && nn >= 1) {
            rc->font_size = N[nn - 1];
            select_font(rc);
        } else if (memcmp(os, "Tr", 2) == 0 && nn >= 1) {
            int rm = pgb_itrunc(N[nn - 1]);
            if (rm >= 0 && rm <= 7) g->text_render_mode = rm;
        } else if (memcmp(os, "Tc", 2) == 0 && nn >= 1) {
            g->tc = N[nn - 1];
        } else if (memcmp(os, "Tw", 2) == 0 && nn >= 1) {
            g->tw = N[nn - 1];
        } else if (memcmp(os, "Tz", 2) == 0 && nn >= 1) {
            g->tz = N[nn - 1];
        } else if (memcmp(os, "TL", 2) == 0 && nn >= 1) {
            g->tl = N[nn - 1];
        } else if (memcmp(os, "Ts", 2) == 0 && nn >= 1) {
            g->trise = N[nn - 1];
        } else if (memcmp(os, "T*", 2) == 0) {
            pgb_mat tr = { 1, 0, 0, 1, 0.0, -g->tl };
            rc->tlm = pgb_mat_mul(tr, rc->tlm);
            rc->tm = rc->tlm;
        } else if ((memcmp(os, "Td", 2) == 0 || memcmp(os, "TD", 2) == 0) && nn >= 2) {
            if (os[1] == 'D') g->tl = -N[nn - 1];
            pgb_mat tr = { 1, 0, 0, 1, N[nn - 2], N[nn - 1] };
            rc->tlm = pgb_mat_mul(tr, rc->tlm);
            rc->tm = rc->tlm;
        } else if (memcmp(os, "Tm", 2) == 0 && nn >= 6) {
            rc->tm = (pgb_mat){ N[nn-6], N[nn-5], N[nn-4], N[nn-3], N[nn-2], N[nn-1] };
            rc->tlm = rc->tm;
        } else if (os[0] == 'T' && (os[1] == 'j' || os[1] == 'J') && rc->has_str && letters_show_through(rc)) {
            show_letter_by_letter(rc);
        } else if ((memcmp(os, "Tj", 2) == 0 || memcmp(os, "TJ", 2) == 0) && rc->has_str) {
            {
                pgb_mat t2d = pgb_mat_mul(rc->tm, g->ctm);
                bool is_type3 = false;
                int trm = g->text_render_mode;
                const pgb_obj *const shown = trm ? resolve_cached_font(rc, &is_type3) : NULL;
                /* No mode has an effect on a Type 3 font (ISO 32000-1 9.3.6) */
                if (is_type3 && !(trm == 3 && type3_says_nothing(rc->doc, shown))) trm = 0;
                /* not drawn, but what follows starts where it ends */
                if (rc->oc_hidden_depth > 0) trm = trm < 4 ? 3 : 7;
                else if (trm < 4 && text_is_tiny(rc)) trm = 3;
                {
                    const bool paints = trm != 3 && trm != 7 && rc->str_len > 0;
                    if (paints) {
                        materialize_lt_if_active(rc, true);
                        if (!rc->grp) ensure_bg_for_later(rc);
                        flush_stroke_batch_later(rc);
                        rc->surf_is_uniform = false;
                    }
                    /* Resolve font_dict from /Resources /Font via per-context O(1) cache */
                    pgb_obj *font_obj = resolve_cached_font(rc, &is_type3);
                    if (trm >= 4) rc->has_text_clip = true;

                    pgb_kv miss_items[2];
                    pgb_obj miss_type, miss_name, miss;
                    if (!font_obj) font_obj = missing_font(&miss, miss_items, &miss_type, &miss_name);

                    double adv_x = 0.0, adv_y = 0.0;
                    bool handled = false;
                    bool text_fills = (trm == 0 || trm == 2 || trm == 4 || trm == 6);
                    pgb_font_set_tj(rc->tj, rc->n_tj);
                    pgb_font_set_one_code(rc->by_letter);
                    const bool can_wait = rc->later && !rc->grp && trm == 0 && font_obj && !is_type3 && !g->fill_is_pat;
                    bool text_strokes = (trm == 1 || trm == 2 || trm == 5 || trm == 6);
                    /* Text that is not seen, or whose outlines are painted as paths, which wait or not by themselves */
                    const bool no_ink = rc->later && !rc->grp && font_obj && !is_type3 &&
                                        (trm == 3 || (trm < 3 && (text_strokes || g->fill_is_pat)));
                    if (!can_wait && !no_ink) later_settle(rc);
                    else field_close(rc);
                    if (no_ink) { /* the font of what waits may have to leave its place */
                        pgb_font_set_later(rc->later);
                        pgb_font_set_later_refs(rc->later, rc->clip_ref, g->smask_ref);
                    }
                    if (is_type3) {
                        handled = show_type3_text(rc, font_obj, trm != 3 && trm != 7, &adv_x, &adv_y);
                    } else if (font_obj && (text_strokes || (g->fill_is_pat && text_fills))) {
                        /* Outlines in device space, painted like any other path */
                        pgb_path glyphs;
                        pgb_path_init(&glyphs);
                        handled = pgb_render_font_text_ex(rc->doc, font_obj, str_bytes(rc), rc->str_len,
                                                          rc->font_size, g->tc, g->tw, g->tz, g->trise,
                                                          rc->tm, g->ctm, rc->surf,
                                                          g->fr, g->fg, g->fb, g->ca, g->bm, g->smask,
                                                          7, &glyphs, &adv_x, &adv_y);
                        pgb_font_set_later(NULL);
                        if (handled && glyphs.subs_len > 0) {
                            pgb_path_ensure_flat(&glyphs);
                            if (text_fills && text_strokes) paint_both(rc, &glyphs, pgb_mat_ident(), false);
                            else if (text_fills) paint_fill(rc, &glyphs, pgb_mat_ident(), false);
                            else paint_stroke(rc, &glyphs, pgb_mat_ident());
                            if (trm >= 4) path_append(&rc->text_clip_path, &glyphs);
                        }
                        pgb_path_free(&glyphs);
                    } else if (font_obj) {
                        if (rc->grp && paints && !is_type3 && (trm == 0 || trm == 4)) {
                            pgb_path glyphs;
                            pgb_path_init(&glyphs);
                            handled = pgb_render_font_text_ex(rc->doc, font_obj, str_bytes(rc), rc->str_len,
                                                              rc->font_size, g->tc, g->tw, g->tz, g->trise,
                                                              rc->tm, g->ctm, rc->surf,
                                                              g->fr, g->fg, g->fb, g->ca, g->bm, g->smask,
                                                              7, &glyphs, &adv_x, &adv_y);
                            if (handled && glyphs.subs_len > 0) {
                                pgb_path_ensure_flat(&glyphs);
                                paint_fill(rc, &glyphs, pgb_mat_ident(), false);
                                if (trm >= 4) path_append(&rc->text_clip_path, &glyphs);
                            }
                            pgb_path_free(&glyphs);
                        } else if (rc->grp && paints) {
                            pgb_surface obj = pgb_surface_create(rc->surf->w, rc->surf->h, 0);
                            if (obj.rgba) {
                                pgb_surf_restore_clip(&obj, pgb_surf_save_clip(rc->surf));
                                handled = pgb_render_font_text_ex(rc->doc, font_obj, str_bytes(rc), rc->str_len,
                                                                  rc->font_size, g->tc, g->tw, g->tz, g->trise,
                                                                  rc->tm, g->ctm, &obj,
                                                                  g->fr, g->fg, g->fb, 1.0f, PGB_BM_NORMAL, NULL,
                                                                  trm, (trm >= 4 ? &rc->text_clip_path : NULL),
                                                                  &adv_x, &adv_y);
                                pgb_surf_clear_clip(&obj);
                                if (handled) {
                                    group_commit_object(rc->grp, &obj, true, g->fr, g->fg, g->fb,
                                                        g->ca, g->bm, g->smask, rc->nthreads);
                                }
                                pgb_surface_free(&obj);
                            }
                        } else {
                            if (paints) pgb_surface_begin_u8_write(rc->surf);
                            if (can_wait) {
                                rc->later_waits = true;
                                pgb_font_set_later(rc->later);
                                pgb_font_set_later_refs(rc->later, rc->clip_ref, g->smask_ref);
                            }
                            handled = pgb_render_font_text_ex(rc->doc, font_obj, str_bytes(rc), rc->str_len,
                                                              rc->font_size, g->tc, g->tw, g->tz, g->trise,
                                                              rc->tm, g->ctm, rc->surf,
                                                              g->fr, g->fg, g->fb, g->ca, g->bm, g->smask,
                                                              trm, (trm >= 4 ? &rc->text_clip_path : NULL),
                                                              &adv_x, &adv_y);
                        }
                    }
                    if (handled && (adv_x != 0.0 || adv_y != 0.0)) {
                        rc->tm.e += adv_x * rc->tm.a + adv_y * rc->tm.c;
                        rc->tm.f += adv_x * rc->tm.b + adv_y * rc->tm.d;
                    }
                    pgb_font_set_tj(NULL, 0);
                    pgb_font_set_later(NULL);
                    if (!handled && paints) {
                        later_settle(rc);
                        if (rc->grp) {
                            pgb_surface obj = pgb_surface_create(rc->surf->w, rc->surf->h, 0);
                            if (obj.rgba) {
                                pgb_surf_restore_clip(&obj, pgb_surf_save_clip(rc->surf));
                                pgb_raster_text(&obj, str_bytes(rc), rc->str_len, t2d, rc->font_size,
                                                g->fr, g->fg, g->fb, 1.0f, PGB_BM_NORMAL, NULL);
                                pgb_surf_clear_clip(&obj);
                                group_commit_object(rc->grp, &obj, true, g->fr, g->fg, g->fb,
                                                    g->ca, g->bm, g->smask, rc->nthreads);
                                pgb_surface_free(&obj);
                            }
                        } else {
                            pgb_surface_begin_u8_write(rc->surf);
                            pgb_raster_text(rc->surf, str_bytes(rc), rc->str_len, t2d, rc->font_size,
                                            g->fr, g->fg, g->fb, g->ca, g->bm, g->smask);
                        }
                    }
                }
            }
            rc->has_str = false;
            rc->str_len = 0;
            rc->n_tj = 0;
        }
    } else if (olen == 3) {
        if (memcmp(os, "scn", 3) == 0 || memcmp(os, "SCN", 3) == 0) {
            set_color(rc, os[0] == 'S');
        } else if (memcmp(os, "BMC", 3) == 0) {
            if (rc->oc_sp < 64) rc->oc_stack[rc->oc_sp++] = 0;
        } else if (memcmp(os, "BDC", 3) == 0) {
            uint8_t hidden = 0;
            if (strcmp(rc->prev_name, "OC") == 0 && rc->resources && rc->last_name[0]) {
                pgb_obj *props = pgb_dict_get(resources_with(rc, "Properties", rc->last_name), "Properties");
                bool po = false; props = pgb_resolve(rc->doc, props, &po);
                if (props && props->type == PGB_OBJ_DICT) {
                    pgb_obj *ocg = pgb_dict_get(props, rc->last_name);
                    if (ocg && pgb_oc_dict_is_hidden(rc->doc, ocg)) hidden = 1;
                }
                if (po) pgb_obj_free(props);
            }
            if (rc->oc_sp < 64) rc->oc_stack[rc->oc_sp++] = hidden;
            if (hidden) rc->oc_hidden_depth++;
        } else if (memcmp(os, "EMC", 3) == 0) {
            if (rc->oc_sp > rc->oc_floor) {
                uint8_t hidden = rc->oc_stack[--rc->oc_sp];
                if (hidden && rc->oc_hidden_depth > 0) rc->oc_hidden_depth--;
            }
        }
    }

    rc->n_nums = 0;
    rc->has_str = false;
    rc->str_len = 0;
    rc->prev_name[0] = '\0';
}

/* TJ numbers that come before any shown byte (or with no string at all) just move the text matrix. */
static void tj_apply_leading(render_ctx *rc, double value) {
    const gs_state *g = &rc->stk[rc->sp];
    const double t = -0.001 * value * rc->font_size, tx = t * g->tz * 0.01;
    bool type3;
    if (pgb_font_is_vertical(rc->doc, resolve_cached_font(rc, &type3))) { /* down, and not stretched */
        rc->tm.e += t * rc->tm.c;
        rc->tm.f += t * rc->tm.d;
        return;
    }
    rc->tm.e += tx * rc->tm.a;
    rc->tm.f += tx * rc->tm.b;
}

static void tj_push(render_ctx *rc, double value) {
    if (rc->str_len == 0) { tj_apply_leading(rc, value); return; }
    if (rc->n_tj >= (int)(sizeof(rc->tj) / sizeof(rc->tj[0]))) {
        dispatch_op(rc, (const uint8_t *)"TJ", 2); /* flush what is already queued */
        tj_apply_leading(rc, value);
        return;
    }
    rc->tj[rc->n_tj].offset = (uint32_t)rc->str_len;
    rc->tj[rc->n_tj].value = value;
    rc->n_tj++;
}

/* Start a string operand: a plain one replaces the previous, inside an array it is appended. */
static inline void begin_string(render_ctx *rc) {
    if (!rc->in_array) {
        rc->str_len = 0;
        rc->n_tj = 0;
    } else if (rc->has_str && rc->str_len > sizeof(rc->str_buf) / 2u) {
        dispatch_op(rc, (const uint8_t *)"TJ", 2);
    }
}

static inline int hex_nibble(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* Exact Sutherland-Hodgman half-plane clip of a small polygon against x <= v / x >= v / y <= v / y >= v. */
static int sh_clip_poly_axis(const float *ix, const float *iy, int n,
                             float *ox, float *oy, int max_out,
                             bool is_y, bool keep_ge, float bound) {
    if (n < 3) return 0;
    int m = 0;
    float px = ix[n - 1], py = iy[n - 1];
    float pv = is_y ? py : px;
    bool p_in = keep_ge ? (pv >= bound) : (pv <= bound);
    for (int i = 0; i < n; i++) {
        float cx = ix[i], cy = iy[i];
        float cv = is_y ? cy : cx;
        bool c_in = keep_ge ? (cv >= bound) : (cv <= bound);
        if (p_in != c_in) {
            float dv = cv - pv;
            float t = (fabsf(dv) > 1e-12f) ? ((bound - pv) / dv) : 0.0f;
            if (m < max_out) {
                ox[m] = px + t * (cx - px);
                oy[m] = py + t * (cy - py);
                m++;
            }
        }
        if (c_in) {
            if (m < max_out) { ox[m] = cx; oy[m] = cy; m++; }
        }
        px = cx; py = cy; pv = cv; p_in = c_in;
    }
    return m;
}

static PGB_ALWAYS_INLINE float poly_area_f(const float *x, const float *y, int n) {
    if (n < 3) return 0.0f;
    float a2 = 0.0f;
    for (int i = 0; i < n; i++) {
        int j = (i + 1 == n) ? 0 : (i + 1);
        a2 += x[i] * y[j] - x[j] * y[i];
    }
    return 0.5f * fabsf(a2);
}

static inline float turn_f(const float *x, const float *y, int a, int b, int c) {
    return (x[b] - x[a]) * (y[c] - y[a]) - (y[b] - y[a]) * (x[c] - x[a]);
}
/* Does the outline cross itself? Then the signed area is not that of the ink. Most shapes are settled by being convex */
static PGB_ALWAYS_INLINE bool poly_crosses_f(const float *x, const float *y, int n) {
    if (n < 4) return false;
    int pos = 0, neg = 0, flips = 0;
    float dir = 0.0f, first = 0.0f;
    for (int i = 0; i < n; i++) {
        int j = i + 1 < n ? i + 1 : 0, k = j + 1 < n ? j + 1 : 0;
        float t = turn_f(x, y, i, j, k), d = x[j] - x[i];
        pos |= t > 0.0f;
        neg |= t < 0.0f;
        if (d != 0.0f) {
            if (dir == 0.0f) first = d;
            else if ((d > 0.0f) != (dir > 0.0f)) flips++;
            dir = d;
        }
    }
    if (dir != 0.0f && (first > 0.0f) != (dir > 0.0f)) flips++;
    if (!(pos && neg) && flips <= 2) return false;
    for (int i = 0; i < n; i++) {
        int i1 = i + 1 < n ? i + 1 : 0;
        for (int j = i + 2; j < n; j++) {
            int j1 = j + 1 < n ? j + 1 : 0;
            if (j1 == i) continue;
            float a = turn_f(x, y, i, i1, j), b = turn_f(x, y, i, i1, j1);
            float c = turn_f(x, y, j, j1, i), d = turn_f(x, y, j, j1, i1);
            if (((a > 0.0f && b < 0.0f) || (a < 0.0f && b > 0.0f)) && ((c > 0.0f && d < 0.0f) || (c < 0.0f && d > 0.0f))) return true;
        }
    }
    return false;
}

/* The same for polygons of up to 16 corners, which are nearly all the tiny ones, with little to foresee corner by corner.
 * The sums come out bit for bit as above */
#if PGB_AVX2 || PGB_ARM64
#define PGB_POLY16 1
enum { POLY16 = 16, F16_PARTS = PGB_AVX2 ? 2 : 4 };
#if PGB_AVX2
typedef __m256 f8;
static const uint32_t k_lanes[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
#define F_LOAD(p)      _mm256_loadu_ps(p)
#define F_STORE(p, a)  _mm256_storeu_ps(p, a)
#define F_ALL(v)       _mm256_set1_ps(v)
#define F_SUB(a, b)    _mm256_sub_ps(a, b)
#define F_DIV(a, b)    _mm256_div_ps(a, b)
#define F_LEAST(a, b)  _mm256_min_ps(a, b)
#define F_MOST(a, b)   _mm256_max_ps(a, b)
/* a where d is not next to nothing, and 0 there */
#define F_UNLESS_TINY(a, d) _mm256_and_ps(a, _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), d), _mm256_set1_ps(1e-12f), _CMP_GT_OQ))
#define F_BITS_LT(a, b) ((unsigned)_mm256_movemask_ps(_mm256_cmp_ps(a, b, _CMP_LT_OQ)))
#define F_BITS_LE(a, b) ((unsigned)_mm256_movemask_ps(_mm256_cmp_ps(a, b, _CMP_LE_OQ)))
/* The lanes of part k below n, and v in the rest */
#define F_FILL(a, k, n, v) _mm256_blendv_ps(v, a, _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(n), \
                                            _mm256_loadu_si256((const __m256i *)(k_lanes + 8 * (k))))))
#define F_NEXT(a, after)  _mm256_permutevar8x32_ps(_mm256_blend_ps(a, after, 1), _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0))
#define F_PREV(a, before) _mm256_permutevar8x32_ps(_mm256_blend_ps(a, before, 0x80), _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6))
enum { F_WIDE = 8 };
#else
typedef float32x4_t f8;
static const uint32_t k_lanes[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
static PGB_ALWAYS_INLINE unsigned f_bits(uint32x4_t m) {
    static const uint32_t k_weight[4] = { 1, 2, 4, 8 };
    return vaddvq_u32(vandq_u32(m, vld1q_u32(k_weight)));
}
#define F_LOAD(p)      vld1q_f32(p)
#define F_STORE(p, a)  vst1q_f32(p, a)
#define F_ALL(v)       vdupq_n_f32(v)
#define F_SUB(a, b)    vsubq_f32(a, b)
#define F_DIV(a, b)    vdivq_f32(a, b)
#define F_LEAST(a, b)  vminq_f32(a, b)
#define F_MOST(a, b)   vmaxq_f32(a, b)
#define F_UNLESS_TINY(a, d) vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a), vcagtq_f32(d, vdupq_n_f32(1e-12f))))
#define F_BITS_LT(a, b) f_bits(vcltq_f32(a, b))
#define F_BITS_LE(a, b) f_bits(vcleq_f32(a, b))
#define F_FILL(a, k, n, v) vbslq_f32(vcltq_u32(vld1q_u32(k_lanes + 4 * (k)), vdupq_n_u32((uint32_t)(n))), a, v)
#define F_NEXT(a, after)  vextq_f32(a, after, 1)
#define F_PREV(a, before) vextq_f32(before, a, 3)
enum { F_WIDE = 4 };
#endif
/* Left to the compiler to fuse or not, as in the plain code, which gives the same numbers then. Only gcc for ARM fuses the
 * other product in vectors than in plain code, so there it is told */
#if PGB_ARM64 && !defined(__clang__)
#define F_CROSS(a, b, c, d) vfmaq_f32(vnegq_f32(vmulq_f32(c, d)), a, b)
#else
#define F_CROSS(a, b, c, d) ((a) * (b) - (c) * (d))
#endif
#define F_MULADD(a, b, c)   ((c) + (a) * (b))
#define F_EACH(k) for (int k = 0; k < F16_PARTS; k++)
typedef struct f16 { f8 p[F16_PARTS]; } f16;

/* n numbers, and in the places left over the first again */
static PGB_ALWAYS_INLINE f16 f16_ring(const float *v, int n) {
    f16 r;
    const f8 first = F_ALL(v[0]);
    F_EACH(k) r.p[k] = F_FILL(F_LOAD(v + F_WIDE * k), k, n, first);
    return r;
}
/* For each corner the one after, with `fill` in the places left over, and the one before. `first` is what f16_ring fills with */
static PGB_ALWAYS_INLINE f16 f16_next(const f16 *a, int n, float first, float fill) {
    f16 r;
    F_EACH(k) r.p[k] = F_FILL(F_NEXT(a->p[k], k + 1 < F16_PARTS ? a->p[(k + 1) % F16_PARTS] : F_ALL(first)), k, n, F_ALL(fill));
    return r;
}
static PGB_ALWAYS_INLINE f16 f16_prev(const f16 *a, float last) {
    f16 r;
    F_EACH(k) r.p[k] = F_PREV(a->p[k], k > 0 ? a->p[k > 0 ? k - 1 : 0] : F_ALL(last));
    return r;
}
static PGB_ALWAYS_INLINE unsigned ring_next(unsigned bits, int n) { return bits >> 1 | (bits & 1) << (n - 1); }
static PGB_ALWAYS_INLINE unsigned ring_prev(unsigned bits, int n) { return (bits << 1 | bits >> (n - 1)) & ((1u << n) - 1u); }

/* poly_crosses_f, for those that are not convex */
static __attribute__((noinline)) bool poly16_crosses(const float *x, const float *y, int n) {
    const unsigned all = (1u << n) - 1u;
    const f16 cx = f16_ring(x, n), cy = f16_ring(y, n);
    unsigned apart[16]; /* of each edge, the others whose ends it leaves one on each side */
    for (int i = 0; i < n; i++) {
        const int j = i + 1 < n ? i + 1 : 0;
        const f8 xi = F_ALL(x[i]), yi = F_ALL(y[i]), dx = F_ALL(x[j] - x[i]), dy = F_ALL(y[j] - y[i]), zero = F_ALL(0.0f);
        unsigned left = 0, right = 0;
        F_EACH(k) {
            const f8 t = F_CROSS(dx, F_SUB(cy.p[k], yi), dy, F_SUB(cx.p[k], xi));
            left |= F_BITS_LT(zero, t) << (F_WIDE * k);
            right |= F_BITS_LT(t, zero) << (F_WIDE * k);
        }
        left &= all;
        right &= all;
        apart[i] = (left & ring_next(right, n)) | (right & ring_next(left, n));
    }
    for (int i = 0; i < n; i++) {
        unsigned m = apart[i] & ~((4u << i) - 1u); /* from i + 2 on */
        if (i == 0) m &= ~(1u << (n - 1));
        for (; m; m &= m - 1) if (apart[__builtin_ctz(m)] >> i & 1) return true;
    }
    return false;
}

/* Its area, and whether it is certain that the outline does not cross itself. `upright`: two edges in a row go straight up or
 * down, and that is for poly_crosses_f to tell */
static PGB_ALWAYS_INLINE bool poly16_measure(const float *x, const float *y, int n, float *area, bool *upright) {
    const f16 x0 = f16_ring(x, n), y0 = f16_ring(y, n);
    const f16 x1 = f16_next(&x0, n, x[0], x[1]), y1 = f16_next(&y0, n, y[0], y[1]);
    const f16 x2 = f16_next(&x1, n, x[1], x[1]), y2 = f16_next(&y1, n, y[1], y[1]);
    const unsigned all = (1u << n) - 1u;
    float part[16], sum = 0.0f;
    unsigned east = 0, west = 0, left = 0, right = 0;
    F_EACH(k) {
        const f8 dx = F_SUB(x1.p[k], x0.p[k]), dy = F_SUB(y1.p[k], y0.p[k]), zero = F_ALL(0.0f);
        const f8 turn = F_CROSS(dx, F_SUB(y2.p[k], y0.p[k]), dy, F_SUB(x2.p[k], x0.p[k]));
        F_STORE(part + F_WIDE * k, F_CROSS(x0.p[k], y1.p[k], x1.p[k], y0.p[k]));
        east |= F_BITS_LT(x0.p[k], x1.p[k]) << (F_WIDE * k);
        west |= F_BITS_LT(x1.p[k], x0.p[k]) << (F_WIDE * k);
        left |= F_BITS_LT(zero, turn) << (F_WIDE * k);
        right |= F_BITS_LT(turn, zero) << (F_WIDE * k);
    }
    for (int i = 0; i < n; i++) sum += part[i];
    *area = 0.5f * fabsf(sum);
    /* An edge that goes straight up or down counts as the one before it */
    const unsigned still = all & ~(east | west);
    east &= all;
    east |= ring_prev(east, n) & still;
    *upright = (still & ring_prev(still, n)) != 0;
    return n < 4 || (!*upright && ((left & all) == 0 || (right & all) == 0) && __builtin_popcount(east ^ ring_prev(east, n)) <= 2);
}

/* sh_clip_poly_axis on both sides of a line at once */
static PGB_ALWAYS_INLINE void poly16_cut(const float *x, const float *y, int n, bool is_y, float bound,
                                         float ox[2][34], float oy[2][34], int on[2]) {
    const f16 cx = f16_ring(x, n), cy = f16_ring(y, n), px = f16_prev(&cx, x[n - 1]), py = f16_prev(&cy, y[n - 1]);
    const f8 at = F_ALL(bound);
    float qx[16], qy[16];
    unsigned in0 = 0, in1 = 0;
    F_EACH(k) {
        const f8 cv = is_y ? cy.p[k] : cx.p[k], pv = is_y ? py.p[k] : px.p[k], dv = F_SUB(cv, pv);
        const f8 t = F_UNLESS_TINY(F_DIV(F_SUB(at, pv), dv), dv);
        F_STORE(qx + F_WIDE * k, F_MULADD(t, F_SUB(cx.p[k], px.p[k]), px.p[k]));
        F_STORE(qy + F_WIDE * k, F_MULADD(t, F_SUB(cy.p[k], py.p[k]), py.p[k]));
        in0 |= F_BITS_LE(cv, at) << (F_WIDE * k);
        in1 |= F_BITS_LE(at, cv) << (F_WIDE * k);
    }
    in0 &= (1u << n) - 1u;
    in1 &= (1u << n) - 1u;
    unsigned cross0 = in0 ^ ring_prev(in0, n), cross1 = in1 ^ ring_prev(in1, n);
    int a = 0, b = 0;
    for (int i = 0; i < n; i++, in0 >>= 1, in1 >>= 1, cross0 >>= 1, cross1 >>= 1) {
        ox[0][a] = ox[1][b] = qx[i];
        oy[0][a] = oy[1][b] = qy[i];
        a += cross0 & 1;
        b += cross1 & 1;
        ox[0][a] = ox[1][b] = x[i];
        oy[0][a] = oy[1][b] = y[i];
        a += in0 & 1;
        b += in1 & 1;
    }
    on[0] = a;
    on[1] = b;
}
#else
#define PGB_POLY16 0
#endif

/* Split a sub-pixel polygon (bbox <= 1x1 px) into exact pixel coverages (1, 2, or 4 pixels).
 * Zero-floorf integer binning + exact 4-mul box split for rectangles! */
static PGB_ALWAYS_INLINE int subpx_poly_to_pixels(const float *tx, const float *ty, int n,
                                       float minx, float miny, float maxx, float maxy,
                                       int W, int H,
                                       int out_ix[4], int out_iy[4], float out_cov[4]) {
    int ix0 = (int)minx; if (minx < (float)ix0) ix0--;
    float mx1 = maxx - 1e-6f;
    int ix1 = (int)mx1; if (mx1 < (float)ix1) ix1--;
    int iy0 = (int)miny; if (miny < (float)iy0) iy0--;
    float my1 = maxy - 1e-6f;
    int iy1 = (int)my1; if (my1 < (float)iy1) iy1--;
    if (ix1 < ix0) ix1 = ix0;
    if (iy1 < iy0) iy1 = iy0;
    float area;
#if PGB_POLY16
    if (PGB_LIKELY(n <= POLY16)) {
        bool upright;
        if (!poly16_measure(tx, ty, n, &area, &upright) && (upright ? poly_crosses_f(tx, ty, n) : poly16_crosses(tx, ty, n))) return -1;
    } else
#endif
    {
        if (PGB_UNLIKELY(poly_crosses_f(tx, ty, n))) return -1;
        area = poly_area_f(tx, ty, n);
    }
    if (PGB_LIKELY(ix0 == ix1 && iy0 == iy1)) {
        if ((unsigned)ix0 >= (unsigned)W || (unsigned)iy0 >= (unsigned)H) return 0;
        if (area <= 1e-7f) return 0;
        out_ix[0] = ix0; out_iy[0] = iy0;
        out_cov[0] = area > 1.0f ? 1.0f : area;
        return 1;
    }
    if (ix1 - ix0 > 1 || iy1 - iy0 > 1) return -1; /* spans > 2x2 -> fallback to general rasterizer */

    if (area <= 1e-7f) return 0;
    float bw = maxx - minx, bh = maxy - miny;
    float box_a = bw * bh;

    /* Fast exact 4-multiply box split, only for what fills its box: any other shape is clipped to each pixel */
    if (n == 4 && fabsf(area - box_a) <= 1e-3f * box_a + 1e-7f) {
        float scale = (box_a > 1e-9f) ? (area / box_a) : 1.0f;
        float wx[2], hy[2];
        if (ix0 == ix1) { wx[0] = bw; wx[1] = 0.0f; }
        else            { float xc = (float)ix1; wx[0] = xc - minx; wx[1] = maxx - xc; }
        if (iy0 == iy1) { hy[0] = bh; hy[1] = 0.0f; }
        else            { float yc = (float)iy1; hy[0] = yc - miny; hy[1] = maxy - yc; }
        if (n < 3 || n > 32) return -1;
    int cnt = 0;
        for (int dx = 0; dx <= (ix1 - ix0); dx++) {
            int px = ix0 + dx;
            if ((unsigned)px >= (unsigned)W || wx[dx] <= 1e-7f) continue;
            for (int dy = 0; dy <= (iy1 - iy0); dy++) {
                int py = iy0 + dy;
                if ((unsigned)py >= (unsigned)H || hy[dy] <= 1e-7f) continue;
                float cov = wx[dx] * hy[dy] * scale;
                if (cov > 1e-4f) {
                    out_ix[cnt] = px; out_iy[cnt] = py;
                    out_cov[cnt] = cov > 1.0f ? 1.0f : cov;
                    cnt++;
                }
            }
        }
        return cnt;
    }

    if (n < 3 || n > 32) return -1;
    int cnt = 0;
    float xsplit = (float)ix1;
    float ysplit = (float)iy1;
#if PGB_POLY16
    if (PGB_LIKELY(n <= 12)) { /* so that what the first cut leaves fits too */
        float hx[2][34], hy[2][34];
        int hn[2] = { n, 0 };
        if (ix0 != ix1) poly16_cut(tx, ty, n, false, xsplit, hx, hy, hn);
        for (int px = ix0; px <= ix1; px++) {
            const float *const bx = ix0 == ix1 ? tx : hx[px - ix0], *const by = ix0 == ix1 ? ty : hy[px - ix0];
            const int bn = hn[px - ix0];
            if ((unsigned)px >= (unsigned)W || bn < 3) continue;
            float qx[2][34], qy[2][34];
            int qn[2];
            if (iy0 != iy1 && PGB_LIKELY(bn <= 14)) {
                poly16_cut(bx, by, bn, true, ysplit, qx, qy, qn);
            } else if (iy0 != iy1) {
                for (int k = 0; k < 2; k++) qn[k] = sh_clip_poly_axis(bx, by, bn, qx[k], qy[k], 34, true, k == 1, ysplit);
            }
            for (int py = iy0; py <= iy1; py++) {
                if ((unsigned)py >= (unsigned)H) continue;
                const float a = iy0 == iy1 ? poly_area_f(bx, by, bn) : poly_area_f(qx[py - iy0], qy[py - iy0], qn[py - iy0]);
                if (a > 1e-7f) {
                    out_ix[cnt] = px; out_iy[cnt] = py;
                    out_cov[cnt] = a > 1.0f ? 1.0f : a;
                    cnt++;
                }
            }
        }
        return cnt;
    }
#endif
    for (int px = ix0; px <= ix1; px++) {
        if ((unsigned)px >= (unsigned)W) continue;
        float bx[64], by[64];
        int bn;
        if (ix0 == ix1) {
            memcpy(bx, tx, (size_t)n * sizeof(float));
            memcpy(by, ty, (size_t)n * sizeof(float));
            bn = n;
        } else {
            bn = sh_clip_poly_axis(tx, ty, n, bx, by, 64, false, px == ix1, xsplit);
        }
        if (bn < 3) continue;
        for (int py = iy0; py <= iy1; py++) {
            if ((unsigned)py >= (unsigned)H) continue;
            if (iy0 == iy1) {
                float a = poly_area_f(bx, by, bn);
                if (a > 1e-7f) {
                    out_ix[cnt] = px; out_iy[cnt] = py;
                    out_cov[cnt] = a > 1.0f ? 1.0f : a;
                    cnt++;
                }
            } else {
                float cx[96], cy[96];
                int cn = sh_clip_poly_axis(bx, by, bn, cx, cy, 96, true, py == iy1, ysplit);
                float a = poly_area_f(cx, cy, cn);
                if (a > 1e-7f) {
                    out_ix[cnt] = px; out_iy[cnt] = py;
                    out_cov[cnt] = a > 1.0f ? 1.0f : a;
                    cnt++;
                }
            }
        }
    }
    return cnt;
}

/* Inline fast sub-pixel Shoelace fill for tiny 3..16-vertex single-subpath polygons (exact pixel clip!) */
/* What a tiny polygon leaves on a pixel, already multiplied by its coverage. The clip comes last, on the rounded values:
 * the slices of a wave do not know it */
static PGB_ALWAYS_INLINE void paint_dot(pgb_surface *surf, int x, int y, uint32_t sr, uint32_t sg, uint32_t sb, uint32_t sa) {
    pgb_surface_mark_dirty(surf, x, y, x + 1, y + 1);
    if (surf->clip) {
        const uint32_t c = pgb_surf_clip_px(surf, x, y);
        if (c == 0) return;
        if (c < 255u) {
            sr = (sr * c + 127u) / 255u; sg = (sg * c + 127u) / 255u;
            sb = (sb * c + 127u) / 255u; sa = (sa * c + 127u) / 255u;
        }
    }
    const size_t i = (size_t)y * (size_t)surf->w + (size_t)x;
    const uint32_t inv = 255u - sa;
    uint8_t *const dp = surf->rgba + i * 4u;
    uint32_t t0 = dp[0] * inv + 128u; dp[0] = (uint8_t)(sr + ((t0 + (t0 >> 8)) >> 8));
    uint32_t t1 = dp[1] * inv + 128u; dp[1] = (uint8_t)(sg + ((t1 + (t1 >> 8)) >> 8));
    uint32_t t2 = dp[2] * inv + 128u; dp[2] = (uint8_t)(sb + ((t2 + (t2 >> 8)) >> 8));
    uint32_t t3 = dp[3] * inv + 128u; dp[3] = (uint8_t)(sa + ((t3 + (t3 >> 8)) >> 8));
}

static inline bool try_fast_subpixel_fill(render_ctx *rc, const gs_state *g) {
    if (rc->grp || rc->path.has_deferred_cubics || rc->path.subs_len != 1) return false;
    uint32_t n = rc->path.subs[0].count;
    if (n < 3 || n > 32 || g->bm != PGB_BM_NORMAL || g->smask) return false;
    const pgb_pt *pts = rc->path.pts + rc->path.subs[0].start;
    float ma = (float)g->ctm.a, mb = (float)g->ctm.b, mc = (float)g->ctm.c, md = (float)g->ctm.d;
    float me = (float)g->ctm.e, mf = (float)g->ctm.f;
    float tx[32], ty[32];
    float minx = 1e30f, miny = 1e30f, maxx = -1e30f, maxy = -1e30f;
    for (uint32_t i = 0; i < n; i++) {
        float px = pts[i].x, py = pts[i].y;
        float dx = ma * px + mc * py + me;
        float dy = mb * px + md * py + mf;
        tx[i] = dx; ty[i] = dy;
        if (dx < minx) minx = dx;
        if (dx > maxx) maxx = dx;
        if (dy < miny) miny = dy;
        if (dy > maxy) maxy = dy;
    }
    int W = rc->surf->w, H = rc->surf->h;
    if (maxx <= 0.0f || minx >= (float)W || maxy <= 0.0f || miny >= (float)H) return true;
    if ((maxx - minx) > 1.0f || (maxy - miny) > 1.0f) return false;
    /* Independent coverage loses the difference between two equal
     * half-pixels and two complementary ones. Keep rectangle geometry
     * alive even when both dimensions fit inside one pixel. */
    if (n==4 && rc->field && rc->field->surface==rc->surf && !rc->surf->rgba16 &&
        !rc->surf->clip && !rc->clip_pending && !g->fill_is_pat) {
        double x[4],y[4];
        if (field_rectangle(&rc->path,g->ctm,x,y)) return false;
    }
    int pix_x[4], pix_y[4];
    float pix_cov[4];
    int np = subpx_poly_to_pixels(tx, ty, (int)n, minx, miny, maxx, maxy, W, H, pix_x, pix_y, pix_cov);
    if (np < 0) return false;
    if (np > 0) {
        later_settle(rc);
        ensure_bg_cleared(rc);
        pgb_surface_begin_u8_write(rc->surf);
        for (int k = 0; k < np; k++) {
            uint32_t sa = (uint32_t)(pix_cov[k] * g->ca * 255.0f + 0.5f);
            if (sa > 0) {
                paint_dot(rc->surf, pix_x[k], pix_y[k], (uint8_t)(g->fr * (float)sa + 0.5f),
                          (uint8_t)(g->fg * (float)sa + 0.5f), (uint8_t)(g->fb * (float)sa + 0.5f), (uint8_t)sa);
            }
        }
    }
    return true;
}

/* Streaming zero-alloc content stream parser: splices tail in-place on stack (zero 8 MB memcpy!) */
/* Inline image (§8.9.7): BI <key/value pairs> ID <data> EI, turned into an ordinary image stream whose
 * data stays in the content buffer. `*pp` ends after EI. */
static pgb_obj *parse_inline_image(render_ctx *rc, const uint8_t *buf, size_t parse_end,
                                   const uint8_t **pp, const uint8_t *end, bool more) {
    static const char *const k_names[][2] = {
        {"W","Width"}, {"H","Height"}, {"BPC","BitsPerComponent"}, {"CS","ColorSpace"}, {"F","Filter"},
        {"DP","DecodeParms"}, {"D","Decode"}, {"IM","ImageMask"}, {"I","Interpolate"}
    };
    const uint8_t *p = *pp;
    pgb_obj *img = (pgb_obj *)calloc(1, sizeof(pgb_obj)), *dict = (pgb_obj *)calloc(1, sizeof(pgb_obj));
    if (!img || !dict) { free(img); free(dict); return NULL; }
    dict->type = PGB_OBJ_DICT;
    img->type = PGB_OBJ_STREAM;
    img->u.stm.dict = dict;
    while (p < end) {
        while (p < end && *p <= ' ') p++;
        if (p + 2 <= end && p[0] == 'I' && p[1] == 'D' && (p + 2 == end || p[2] <= ' ')) {
            p += 2;
            if (p + 1 < end && p[0] == '\r' && p[1] == '\n') p += 2;
            else if (p < end) p++;
            break;
        }
        if (p >= end) break;
        if (*p != '/') { p++; continue; }
        p++;
        char key[32];
        size_t kl = 0;
        while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' && *p != '<' && *p != '>' && *p != '(') {
            if (kl + 1 < sizeof(key)) key[kl++] = (char)*p;
            p++;
        }
        key[kl] = '\0';
        size_t vpos = (size_t)(p - buf);
        pgb_obj *v = pgb_parse_obj_at(buf, parse_end, &vpos);
        p = buf + vpos;
        const char *full = key;
        for (size_t i = 0; i < sizeof(k_names) / sizeof(k_names[0]); i++) {
            if (strcmp(key, k_names[i][0]) == 0) full = k_names[i][1];
        }
        if (v && dict->u.dict.len == dict->u.dict.cap) {
            size_t nc = dict->u.dict.cap ? dict->u.dict.cap * 2 : 8;
            pgb_kv *ni = nc <= 256 ? (pgb_kv *)realloc(dict->u.dict.items, nc * sizeof(pgb_kv)) : NULL;
            if (!ni) { pgb_obj_free(v); continue; }
            dict->u.dict.items = ni;
            dict->u.dict.cap = nc;
        }
        if (!v) continue;
        dict->u.dict.items[dict->u.dict.len].key = strdup(full);
        dict->u.dict.items[dict->u.dict.len++].val = v;
    }

    const uint8_t *data = p, *stop = NULL;
    bool sized = false;
    int64_t w = 0, h = 0, bpc = 8;
    pgb_obj_as_int(pgb_dict_val(rc->doc, dict, "Width"), &w);
    pgb_obj_as_int(pgb_dict_val(rc->doc, dict, "Height"), &h);
    pgb_obj_as_int(pgb_dict_val(rc->doc, dict, "BitsPerComponent"), &bpc);
    pgb_obj *im = pgb_dict_val(rc->doc, dict, "ImageMask");
    if (!pgb_dict_get(dict, "Filter") && w > 0 && h > 0 && w <= 100000 && h <= 100000 && bpc > 0 && bpc <= 16) {
        /* Without filters the size of the data is known */
        int64_t nc = 1;
        if (im && im->type == PGB_OBJ_BOOL && im->u.b) {
            bpc = 1;
        } else {
            pgb_cs *cs = rc_load_cs(rc, pgb_dict_get(dict, "ColorSpace"));
            if (cs) nc = pgb_cs_components(cs);
            pgb_cs_free(rc->doc, cs);
        }
        int64_t need = ((w * nc * bpc + 7) / 8) * h;
        if (need <= end - data) {
            const uint8_t *q = data + need;
            while (q < end && *q <= ' ') q++;
            if (q + 2 <= end && q[0] == 'E' && q[1] == 'I') { stop = data + need; p = q + 2; sized = true; }
        }
    }
    /* With them, the first one says it: an EI may be among the data */
    const pgb_obj *flt = pgb_dict_val(rc->doc, dict, "Filter"), *parms = pgb_dict_val(rc->doc, dict, "DecodeParms");
    if (flt && flt->type == PGB_OBJ_ARRAY) flt = flt->u.arr.len ? pgb_val(rc->doc, flt->u.arr.items[0]) : NULL;
    if (parms && parms->type == PGB_OBJ_ARRAY) parms = parms->u.arr.len ? pgb_val(rc->doc, parms->u.arr.items[0]) : NULL;
    const uint8_t *from = data;
    if (flt && flt->type == PGB_OBJ_NAME) {
        int64_t early = 1;
        if (parms && parms->type == PGB_OBJ_DICT) pgb_obj_as_int(pgb_dict_val(rc->doc, parms, "EarlyChange"), &early);
        const ptrdiff_t n = pgb_filter_end(flt->u.name, early != 0, data, (size_t)(end - data), &rc->bi_end);
        if (n == 0 && more) {
            pgb_obj_free(img);
            return NULL;
        }
        rc->bi_end = (pgb_data_end){ 0 };
        if (n > 0) {
            from = data + n;
            const uint8_t *q = from + (end - from > 4 && (!strcmp(flt->u.name, "FlateDecode") || !strcmp(flt->u.name, "Fl")) ? 4 : 0); /* past the checksum */
            while (q < end && *q <= ' ') q++;
            if (q + 2 <= end && q[0] == 'E' && q[1] == 'I') { stop = q; p = q + 2; sized = true; }
        }
    }
    for (const uint8_t *q = from; !stop && q + 2 <= end; q++) {
        /* EI stands alone and what follows reads as content, not as binary data */
        if (q[0] != 'E' || q[1] != 'I' || (q > data && q[-1] > ' ') || (q + 2 < end && q[2] > ' ')) continue;
        bool text = true;
        for (const uint8_t *t = q + 2; t < end && t < q + 14; t++) {
            if ((*t < ' ' && *t != '\n' && *t != '\r' && *t != '\t') || *t > 126) text = false;
        }
        if (!text) continue;
        stop = q > data ? q - 1 : q;
        p = q + 2;
    }
    if (!more) rc->bi_end = (pgb_data_end){ 0 };
    if (more && (!stop || (!sized && end - p < 14))) { /* the rest is still to come, or what tells a real EI is */
        pgb_obj_free(img);
        return NULL;
    }
    if (!stop) { stop = end; p = end; }
    *pp = p;
    img->u.stm.mem = data;
    img->u.stm.data_len = (size_t)(stop - data);
    return img;
}

static void draw_inline_image(render_ctx *rc, pgb_obj *img) {
    if (rc->oc_hidden_depth == 0) {
        materialize_lt_if_active(rc, true);
        ensure_bg_cleared(rc);
        flush_stroke_batch(rc);
        rc->surf_is_uniform = false;
        render_image_xobject(rc, img);
    }
    pgb_obj_free(img);
}

#define INLINE_IMAGE_MAX ((size_t)256 << 20)

/* More bytes for the inline image left open. Once whole it is drawn, and what follows runs as content */
static void inline_image_feed(render_ctx *rc, const uint8_t *add, size_t n, bool is_final, bool last) {
    size_t old = rc->bi_len;
    if (n > 0) {
        if (old + n > rc->bi_cap) {
            size_t nc = (old + n) + (old + n) / 2u;
            uint8_t *nb = (uint8_t *)realloc(rc->bi_buf, nc);
            if (!nb) { rc->bi_len = 0; return; }
            rc->bi_buf = nb;
            rc->bi_cap = nc;
        }
        memcpy(rc->bi_buf + old, add, n);
        rc->bi_len += n;
    }
    const uint8_t *b = rc->bi_buf, *end = b + rc->bi_len;
    if (rc->bi_len > INLINE_IMAGE_MAX) last = true;
    if (!last) {
        bool ei = false; /* only the new part, and the little that could complete an EI from before */
        for (size_t i = old > 24 ? old - 24 : 0; i + 2 <= rc->bi_len && !ei; i++) ei = b[i] == 'E' && b[i + 1] == 'I';
        if (!ei) return;
    }
    const uint8_t *p = b;
    pgb_obj *img = parse_inline_image(rc, b, rc->bi_len, &p, end, !last);
    if (!img && !last) return;
    uint8_t *own = rc->bi_buf;
    rc->bi_buf = NULL;
    rc->bi_len = rc->bi_cap = 0;
    if (img) draw_inline_image(rc, img);
    if (p < end) exec_content_bytes(rc, p, (size_t)(end - p), is_final);
    free(own);
}

static void inline_image_open(render_ctx *rc, const uint8_t *p, size_t n) {
    rc->bi_buf = (uint8_t *)malloc(n);
    if (!rc->bi_buf) return;
    memcpy(rc->bi_buf, p, n);
    rc->bi_len = rc->bi_cap = n;
}

/* End of a whole content: nothing is left waiting for more */
static void exec_content_end(render_ctx *rc) {
    exec_content_bytes(rc, NULL, 0, true);
    while (rc->bi_len > 0) inline_image_feed(rc, NULL, 0, true, true);
    free(rc->bi_buf);
    rc->bi_buf = NULL;
    rc->bi_cap = 0;
    free(rc->tail);
    rc->tail = NULL;
    rc->tail_len = rc->tail_cap = 0;
    rc->in_comment = false;
}

/* Leaves `n` bytes for the next chunk to go on with */
static void tail_put(render_ctx *rc, const uint8_t *p, size_t n) {
    if (n > rc->tail_cap) {
        uint8_t *nb = (uint8_t *)malloc(n + 256u);
        if (!nb) { rc->tail_len = 0; return; }
        free(rc->tail);
        rc->tail = nb;
        rc->tail_cap = n + 256u;
    }
    memcpy(rc->tail, p, n);
    rc->tail_len = n;
}

/* The bytes of a chunk that belong to a comment of the one before */
static size_t comment_rest(render_ctx *rc, const uint8_t *p, size_t n) {
    size_t k = 0;
    while (rc->in_comment && k < n) {
        if (p[k] == '\n' || p[k] == '\r') rc->in_comment = false;
        else k++;
    }
    return k;
}

static inline bool ends_token(uint8_t c) {
    return c <= ' ' || c == '/' || c == '[' || c == ']' || c == '(' || c == ')' || c == '<' || c == '>' || c == '%';
}

static size_t exec_tokens(render_ctx *rc, const uint8_t *buf, size_t len, size_t stop_at, bool is_final);

enum { TOKEN_MOST = 1 << 20 }; /* one still without its end after so many bytes ends there */

static void exec_content_chunk(render_ctx *rc, const uint8_t *chunk, size_t chunk_len, bool is_final) {
    const size_t skip = comment_rest(rc, chunk, chunk_len);
    if (skip > 0) { chunk += skip; chunk_len -= skip; }
    if (rc->tail_len > 0) {
        /* Joined with as much of this chunk as it takes to complete it; the rest is run where it is */
        uint8_t *held = rc->tail;
        size_t n = rc->tail_len, cap = rc->tail_cap, from = 0;
        rc->tail = NULL;
        rc->tail_len = rc->tail_cap = 0;
        for (size_t want = 256;; want *= 8) {
            const size_t take = PGB_MIN(want, chunk_len);
            if (n + take > cap) {
                uint8_t *nb = (uint8_t *)realloc(held, n + take);
                if (!nb) { free(held); return; }
                held = nb;
                cap = n + take;
            }
            if (take > 0) memcpy(held + n, chunk, take);
            const bool all = take == chunk_len, last = all && is_final;
            from += exec_tokens(rc, held + from, n + take - from, n - from, last);
            if (from >= n) break;
            if (all) {
                tail_put(rc, held + from, n + take - from);
                free(held);
                return;
            }
        }
        free(held);
        if (from > n) {
            chunk += from - n;
            chunk_len -= from - n;
        }
        const size_t rest = comment_rest(rc, chunk, chunk_len); /* of one that began in what was joined */
        if (rest > 0) { /* there may be no chunk */
            chunk += rest;
            chunk_len -= rest;
        }
    }
    if (chunk_len == 0) return;
    if (PGB_UNLIKELY(rc->bi_len > 0)) {
        inline_image_feed(rc, chunk, chunk_len, is_final, false);
        return;
    }
    size_t done = exec_tokens(rc, chunk, chunk_len, chunk_len, is_final);
    if (done < chunk_len) tail_put(rc, chunk + done, chunk_len - done);
}

static void exec_content_bytes(render_ctx *rc, const uint8_t *chunk, size_t chunk_len, bool is_final) {
    exec_content_chunk(rc, chunk, chunk_len, is_final);
    if (!rc->later_goes_on) later_settle(rc);
}

/* Operators before which what waits to be drawn need not be: they paint nothing, or what paints for them sees to it,
 * and the clip and the soft mask stay as they were (Q, gs, and clip commits look) */
static bool op_lets_wait(const uint8_t *op, size_t len) {
    static const char one[] = "mlcvyhSsfFBbqQgGkKwdiJjM'\"Wn";
    static const char two[] = "BTETTfTmTdTDT*TjTJTcTwTzTLTsTrcmrgRGref*B*b*csCSscSCW*gsriMPDPBXEXDo";
    if (len == 1) return memchr(one, *op, sizeof(one) - 1) != NULL;
    if (len == 2) for (size_t i = 0; i + 1 < sizeof(two); i += 2) if (op[0] == (uint8_t)two[i] && op[1] == (uint8_t)two[i + 1]) return true;
    if (len == 3) {
        return memcmp(op, "scn", 3) == 0 || memcmp(op, "SCN", 3) == 0 ||
               memcmp(op, "BMC", 3) == 0 || memcmp(op, "BDC", 3) == 0 || memcmp(op, "EMC", 3) == 0;
    }
    return false;
}

/* Past the dictionary that starts at p, whose strings may hold anything; NULL if it does not end before `most` */
static const uint8_t *skip_inline_dict(const uint8_t *p, const uint8_t *most) {
    for (int depth = 0; p < most;) {
        const uint8_t c = *p++;
        if (c == '(') {
            for (int parens = 1; parens > 0; p++) {
                if (p >= most) return NULL;
                if (*p == '\\') p++;
                else if (*p == '(') parens++;
                else if (*p == ')') parens--;
            }
        } else if (c == '<' && p < most && *p == '<') {
            depth++;
            p++;
        } else if (c == '<') {
            while (p < most && *p != '>') p++;
            p++;
        } else if (c == '>' && p < most && *p == '>') {
            p++;
            if (--depth == 0) return p;
        }
    }
    return NULL;
}

/* Past the blanks that start at p, eight at a time: some files are filled with megabytes of them */
static const uint8_t *past_blanks(const uint8_t *p, const uint8_t *end) {
    for (uint64_t v; end - p >= 8; p += 8) {
        memcpy(&v, p, 8);
        if ((v | ((v & 0x7F7F7F7F7F7F7F7Full) + 0x5F5F5F5F5F5F5F5Full)) & 0x8080808080808080ull) break; /* one is above 0x20 */
    }
    while (p < end && *p <= ' ') p++;
    return p;
}

static size_t exec_tokens(render_ctx *rc, const uint8_t *buf, size_t len, size_t stop_at, bool is_final) {
    if (!buf || len == 0) return 0;
    const uint8_t *p = buf;
    const uint8_t *const end = buf + len, *const stop = buf + stop_at;
    const uint8_t *near = end; /* where the name, number or operator that touches the end starts */
    while (!is_final && near > buf && !ends_token(near[-1])) near--;
    if (!is_final && near > buf && near[-1] == '/') near--;
    if (end - near > TOKEN_MOST) near = end;

    while (p < stop) {
        uint8_t c = *p;
        if (c <= ' ') {
            p++;
            if (PGB_UNLIKELY(p < stop && *p <= ' ')) p = past_blanks(p, stop);
            continue;
        }
        if (c == '%') {
            p++;
            while (p < end && *p != '\n' && *p != '\r') p++;
            if (p == end) rc->in_comment = !is_final;
            continue;
        }
        const uint8_t *const from = p;
        if (PGB_UNLIKELY(p >= near)) return (size_t)(from - buf);
        const bool cut = end - from > TOKEN_MOST + 8;
        const uint8_t *const most = cut ? from + TOKEN_MOST : end;

        /* Number (tight consecutive-number fast loop for 35M+ numbers in huge vector streams!) */
        if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.') {
            const uint8_t *num_start = p;
            for (;;) {
                double v = 0.0;
                const uint8_t *np = pgb_fast_parse_double(p, end, &v);
                if (PGB_UNLIKELY(np == p)) break;
                if (PGB_UNLIKELY(rc->in_array)) {
                    arr_push(rc, v);
                    tj_push(rc, v);
                } else {
                    if (rc->n_nums < 64) rc->nums[rc->n_nums++] = v;
                }
                p = np;
                while (p < end && *p <= ' ') p++;
                if (p >= near) break;
                uint8_t nc = *p;
                if (PGB_UNLIKELY(p == np && nc == '-')) {
                    p = pgb_number_rest(p, end);
                    break;
                }
                if (!((nc >= '0' && nc <= '9') || nc == '-' || nc == '+' || nc == '.')) break;
            }
            if (PGB_UNLIKELY(p == num_start)) p++;
            continue;
        }

        if (c == '[') {
            rc->in_array = true;
            rc->arr_tm = rc->tm;
            rc->n_arr_nums = 0;
            rc->n_tj = 0;
            rc->str_len = 0;
            rc->has_str = false;
            p++;
            continue;
        }
        if (c == ']') {
            rc->in_array = false;
            p++;
            continue;
        }
        if (c == '/') {
            memcpy(rc->prev_name, rc->last_name, sizeof(rc->prev_name) - 1); /* the last byte stays zero */
            p++;
            size_t k = 0;
            while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' && *p != '(' && *p != ')' && *p != '<' && *p != '>' && *p != '%') {
                uint8_t ch = *p++;
                if (ch == '#' && p + 2 <= end) {
                    int h1 = hex_nibble(p[0]), h2 = hex_nibble(p[1]);
                    if (h1 >= 0 && h2 >= 0) {
                        ch = (uint8_t)((h1 << 4) | h2);
                        p += 2;
                    }
                }
                if (k + 1 < sizeof(rc->last_name)) rc->last_name[k++] = (char)ch;
            }
            rc->last_name[k] = '\0';
            continue;
        }
        if (c == '(') {
            p++;
            int parens = 1;
            begin_string(rc);
            const size_t before = rc->str_len;
            while (p < most && parens > 0) {
                uint8_t ch = *p++;
                if (ch == '\\' && p < end) {
                    uint8_t e = *p++;
                    if (e == '\r') { if (p < end && *p == '\n') p++; continue; }
                    if (e == '\n') continue;
                    switch (e) {
                    case 'n': ch = '\n'; break; case 'r': ch = '\r'; break;
                    case 't': ch = '\t'; break; case 'b': ch = '\b'; break;
                    case 'f': ch = '\f'; break;
                    default:
                        ch = e;
                        if (e >= '0' && e <= '7') { /* \ddd: one to three octal digits */
                            int v = e - '0';
                            for (int k = 0; k < 2 && p < end && *p >= '0' && *p <= '7'; k++) v = v * 8 + (*p++ - '0');
                            ch = (uint8_t)v;
                        }
                        break;
                    }
                } else if (ch == '(') {
                    parens++;
                } else if (ch == ')') {
                    parens--;
                    if (parens == 0) break;
                }
                str_put(rc, ch);
            }
            if (PGB_UNLIKELY(parens > 0) && !cut && !is_final) {
                rc->str_len = before;
                return (size_t)(from - buf);
            }
            rc->has_str = true;
            continue;
        }
        if (c == '<') {
            if (p + 1 == end && !is_final) return (size_t)(from - buf);
            if (p + 1 < end && p[1] == '<') {
                /* Inline dictionary in content stream (e.g. BMC/BDC properties) -> skip */
                const uint8_t *const past = skip_inline_dict(p, most);
                if (!past && !cut && !is_final) return (size_t)(from - buf);
                p = past ? past : p + 2;
                continue;
            }
            p++;
            begin_string(rc);
            const size_t before = rc->str_len;
            int hi = -1;
            while (p < most && *p != '>') {
                int hv = hex_nibble(*p++);
                if (hv < 0) continue;
                if (hi < 0) hi = hv;
                else {
                    str_put(rc, (uint8_t)((hi << 4) | hv));
                    hi = -1;
                }
            }
            if (p == end && !cut && !is_final) {
                rc->str_len = before;
                return (size_t)(from - buf);
            }
            if (hi >= 0) str_put(rc, (uint8_t)(hi << 4));
            if (p < end && *p == '>') p++;
            rc->has_str = true;
            continue;
        }

        /* Operator token (inlined hot path operators m/l/h/re/rg for 400 MB content streams!) */
        const uint8_t *os = p;
        while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' && *p != '(' && *p != ')' && *p != '<' && *p != '>' && *p != '%') {
            p++;
        }
        size_t olen = (size_t)(p - os);
        if (PGB_UNLIKELY(rc->in_array)) {
            /* The state of text is not set in the middle of a TJ: the word goes out with its number. Any other means that `]` is missing */
            if (olen == 2 && os[0] == 'T' && memchr("cwzLrs", os[1], 6)) {
                if (rc->n_tj > 0 && rc->tj[rc->n_tj - 1].offset == rc->str_len) rc->n_tj--;
                continue;
            }
            rc->in_array = false;
        }
        if (PGB_UNLIKELY(rc->later_waits) && !op_lets_wait(os, olen)) later_settle(rc);
        if (olen == 1) {
            uint8_t oc = os[0];
            if (oc == 'l' && rc->n_nums >= 2) {
                pgb_path_lineto(&rc->path, rc->nums[rc->n_nums - 2], rc->nums[rc->n_nums - 1]);
                rc->n_nums = 0;
                continue;
            }
            if (oc == 'm' && rc->n_nums >= 2) {
                pgb_path_moveto(&rc->path, rc->nums[rc->n_nums - 2], rc->nums[rc->n_nums - 1]);
                rc->n_nums = 0;
                continue;
            }
            if (oc == 'c' && rc->n_nums >= 6) {
                int nn = rc->n_nums;
                rc->path.straight_tol = straight_tol_of(&rc->stk[rc->sp]);
                pgb_path_curveto(&rc->path, rc->nums[nn - 6], rc->nums[nn - 5],
                                 rc->nums[nn - 4], rc->nums[nn - 3],
                                 rc->nums[nn - 2], rc->nums[nn - 1]);
                rc->n_nums = 0;
                continue;
            }
            if (oc == 'h') {
                pgb_path_close(&rc->path);
                rc->n_nums = 0;
                continue;
            }
            if (oc == 'S' && !rc->grp && !rc->stk[rc->sp].stroke_is_pat && !rc->clip_pending && !pgb_clip_lt_is_active(rc->lt) && rc->oc_hidden_depth == 0) {
                gs_state *g = &rc->stk[rc->sp];
                if (rc->path.subs_len == 1 && !rc->path.has_deferred_cubics) {
                    const pgb_subpath *sp0 = &rc->path.subs[0];
                    const pgb_pt *p0 = rc->path.pts + sp0->start;
                    if (sp0->count == 1 || (sp0->count == 2 && p0[0].x == p0[1].x && p0[0].y == p0[1].y)) {
                        if (try_stroke_specks(rc, g) || try_stroke_zero_len_dots(rc, g)) {
                            pgb_path_reset(&rc->path);
                            rc->n_nums = 0;
                            continue;
                        }
                    } else if (g->line_cap == 1 && sp0->count == 2 && try_stroke_specks(rc, g)) {
                        pgb_path_reset(&rc->path);
                        rc->n_nums = 0;
                        continue;
                    }
                }
                if (PGB_LIKELY(g->bm == PGB_BM_NORMAL && !rc->surf->clip && !g->smask && g->dash_len == 0 &&
                               !rc->path.defer_flatten && rc->path.subs_len > 0 && rc->path.subs_len < 4096 &&
                               !(rc->stroke_len > 0 && rc->stroke_batch[0].is_micro_dash))) {
                    double wpx = g->lw * g->ctm_scale;
                    if (wpx <= 0.0) wpx = PGB_THINNEST_PX;
                    const bool even = stroke_is_even(g);
                    bool joins_matter = !(even || stroke_is_boxes(g, &rc->path)) || stroke_is_many(&rc->path) || stroke_has_dots(g, &rc->path);
                    if (!joins_matter && (g->line_cap != 1 || wpx <= THIN_CAP)) {
                        uint8_t cr = pgb_f2u8(g->sr), cg = pgb_f2u8(g->sg), cb = pgb_f2u8(g->sb), ca = pgb_f2u8(g->CA);
                        if (ca > 0) {
                            if (PGB_UNLIKELY(rc->dot_active)) flush_dot_batch(rc);
                            if (rc->stroke_len > 0 && rc->stroke_batch[0].is_micro_dash) flush_stroke_batch(rc);
                            uint8_t cap_code = (uint8_t)g->line_cap;
                            for (size_t si = 0; si < rc->path.subs_len; si++) {
                                const pgb_subpath *sp = &rc->path.subs[si];
                                if (sp->count < 2) continue;
                                const pgb_pt *pts = rc->path.pts + sp->start;
                                size_t nseg = sp->closed ? sp->count : (sp->count - 1);
                                for (size_t k = 0; k < nseg; k++) {
                                    size_t j = (k + 1 == sp->count) ? 0 : (k + 1);
                                    double x0, y0, x1, y1; /* rounded as end_path does it, or the threads would show */
                                    pgb_mat_apply(g->ctm, pts[k].x, pts[k].y, &x0, &y0);
                                    pgb_mat_apply(g->ctm, pts[j].x, pts[j].y, &x1, &y1);
                                    push_stroke_seg(rc, x0, y0, x1, y1, even ? wpx : stroke_box_width(g, pts[j].x - pts[k].x, pts[j].y - pts[k].y), cap_code,
                                                    g->sr, g->sg, g->sb, g->CA, cr, cg, cb, ca, 0);
                                }
                            }
                            if (rc->stroke_len >= 65536) flush_stroke_batch(rc);
                        }
                        rc->surf_is_uniform = false;
                        pgb_path_reset(&rc->path);
                        rc->n_nums = 0;
                        continue;
                    }
                }
            }
            if (oc == 'f' && !rc->grp && !rc->clip_pending && !pgb_clip_lt_is_active(rc->lt) && rc->oc_hidden_depth == 0) {
                gs_state *g = &rc->stk[rc->sp];
                if (!g->fill_is_pat) {
                    if (g->line_cap == 1 && try_fill_speck(rc, g)) {
                        rc->surf_is_uniform = false;
                        pgb_path_reset(&rc->path);
                        rc->n_nums = 0;
                        continue;
                    }
                    if (PGB_UNLIKELY(rc->stroke_len > 0 && rc->stroke_batch[0].is_micro_dash)) {
                        pgb_path_ensure_flat(&rc->path);
                        flush_stroke_batch_for_path(rc, &rc->path, g->ctm, 2.0);
                    } else {
                        flush_stroke_batch_later(rc);
                    }
                    if (!try_fast_subpixel_fill(rc, g)) {
                        pgb_path_ensure_flat(&rc->path);
                        if (rc->bg_pending) {
                            if (g->bm == PGB_BM_NORMAL && g->ca >= 0.999f && !rc->surf->clip && !g->smask &&
                                path_covers_full_surface_opaque_rect(&rc->path, g->ctm, rc->surf->w, rc->surf->h)) {
                                bg_not_needed(rc);
                            } else {
                                ensure_bg_for_later(rc);
                            }
                        }
                        paint_fill(rc, &rc->path, g->ctm, false);
                    }
                    rc->surf_is_uniform = false;
                    pgb_path_reset(&rc->path);
                    rc->n_nums = 0;
                    continue;
                }
            }
            dispatch_op(rc, os, 1);
        } else if (olen == 2) {
            uint32_t op2 = ((uint32_t)os[0] << 8) | (uint32_t)os[1];
            int nn = rc->n_nums;
            switch (op2) {
            case (('r' << 8) | 'e'):
                if (nn >= 4) pgb_path_rect(&rc->path, rc->nums[nn - 4], rc->nums[nn - 3], rc->nums[nn - 2], rc->nums[nn - 1]);
                rc->n_nums = 0;
                continue;
            case (('r' << 8) | 'g'):
                if (PGB_UNLIKELY(def_spaces(rc)[1] != NULL)) {
                    set_device_color(rc, false, 3);
                } else if (nn >= 3 && !rc->uncolored) {
                    gs_state *g = &rc->stk[rc->sp];
                    g->fr = (float)pgb_clampd(rc->nums[nn - 3], 0.0, 1.0);
                    g->fg = (float)pgb_clampd(rc->nums[nn - 2], 0.0, 1.0);
                    g->fb = (float)pgb_clampd(rc->nums[nn - 1], 0.0, 1.0);
                    g->fill_is_pat = false;
                    g->fill_cs_name[0] = '\0';
                }
                rc->n_nums = 0;
                continue;
            case (('R' << 8) | 'G'):
                if (PGB_UNLIKELY(def_spaces(rc)[1] != NULL)) {
                    set_device_color(rc, true, 3);
                } else if (nn >= 3 && !rc->uncolored) {
                    gs_state *g = &rc->stk[rc->sp];
                    g->stroke_is_pat = false;
                    g->sr = (float)pgb_clampd(rc->nums[nn - 3], 0.0, 1.0);
                    g->sg = (float)pgb_clampd(rc->nums[nn - 2], 0.0, 1.0);
                    g->sb = (float)pgb_clampd(rc->nums[nn - 1], 0.0, 1.0);
                    g->stroke_cs_name[0] = '\0';
                }
                rc->n_nums = 0;
                continue;
            case (('B' << 8) | 'T'):
                rc->in_text = true;
                rc->tm = pgb_mat_ident();
                rc->tlm = pgb_mat_ident();
                pgb_path_reset(&rc->text_clip_path);
                rc->has_text_clip = false;
                rc->n_nums = 0;
                continue;
            case (('E' << 8) | 'T'):
                rc->in_text = false;
                commit_text_clip(rc);
                rc->n_nums = 0;
                continue;
            case (('T' << 8) | 'f'):
                if (nn >= 1) rc->font_size = rc->nums[nn - 1];
                select_font(rc);
                rc->n_nums = 0;
                continue;
            case (('B' << 8) | 'I'): {
                const uint8_t *data = p;
                pgb_obj *img = parse_inline_image(rc, buf, len, &p, end, true);
                rc->n_nums = 0;
                if (img) {
                    draw_inline_image(rc, img);
                } else {
                    p = end;
                    if (data < end) inline_image_open(rc, data, (size_t)(end - data));
                    else inline_image_open(rc, (const uint8_t *)" ", 1);
                }
                rc->n_nums = 0;
                continue;
            }
            case (('T' << 8) | 'd'):
            case (('T' << 8) | 'D'):
                if (nn >= 2) {
                    if (os[1] == 'D') rc->stk[rc->sp].tl = -rc->nums[nn - 1];
                    double tx = rc->nums[nn - 2], ty = rc->nums[nn - 1];
                    rc->tlm.e += tx * rc->tlm.a + ty * rc->tlm.c;
                    rc->tlm.f += tx * rc->tlm.b + ty * rc->tlm.d;
                    rc->tm = rc->tlm;
                }
                rc->n_nums = 0;
                continue;
            case (('T' << 8) | 'm'):
                if (nn >= 6) {
                    rc->tm = (pgb_mat){ rc->nums[nn-6], rc->nums[nn-5], rc->nums[nn-4],
                                        rc->nums[nn-3], rc->nums[nn-2], rc->nums[nn-1] };
                    rc->tlm = rc->tm;
                }
                rc->n_nums = 0;
                continue;
            case (('T' << 8) | 'j'):
            case (('T' << 8) | 'J'):
                if (!rc->has_str) {
                    rc->n_nums = 0;
                    continue;
                }
                /* Tiny text at the end of its line: where it ends does not matter */
                if (rc->stk[rc->sp].text_render_mode < 4) {
                    const uint8_t *q = p;
                    while (q < end && *q <= ' ') q++;
                    if (end - q > 2 && q[2] <= ' ' && ((q[0] == 'E' && q[1] == 'T') || (q[0] == 'T' && q[1] == '*')) &&
                        text_is_tiny(rc)) {
                        rc->has_str = false;
                        rc->str_len = 0;
                        rc->n_tj = 0;
                        rc->n_nums = 0;
                        continue;
                    }
                }
                break;
            default:
                break;
            }
            if (op2==(('D' << 8) | 'o') && rc->field && !rc->depth && !rc->in_array)
                rc->repeat_do=support_repeats(p,near<stop?near:stop,rc->last_name);
            dispatch_op(rc, os, 2);
            rc->repeat_do=false;
        } else if (olen > 0) {
            dispatch_op(rc, os, olen);
        } else {
            p++;
        }
    }

    return (size_t)(p - buf);
}

/* ============================================================================
 * Parallel Content-Stream IR Pre-Parser & Sub-Pixel Reducer
 *   - Splits large decoded chunks (>= 128 KB) at newline boundaries across P-cores.
 *   - Parses ASCII numbers, flattens cubics, skips invisible sub-pixel BT..ET text,
 *     and reduces closed sub-pixel polygons to 8-byte premultiplied dots IN PARALLEL.
 *   - Any slice with state changes (q/Q/cm/W/Do/sh/BI/visible text) bails in <50 ns
 *     and falls back cleanly to exact sequential exec_content_bytes().
 * ============================================================================ */
typedef enum ir_op_kind {
    IR_DOT_RUN = 0,
    IR_PATH_CONT,
    IR_PATH_APPEND,
    IR_SET_FRGB,
    IR_SET_SRGB,
    IR_SET_LW,
    IR_FILL,
    IR_STROKE,
    IR_DISK_CLIP,
    IR_FULL_FILL,
    IR_TEXT_BLOCK,
    IR_SET_FONT, /* the Tf of text that is not drawn */
    IR_SET_TL,   /* and its TD */
    IR_SPECKS    /* flags: in the colour of the fills, not of the strokes */
} ir_op_kind;

/* Compact 8-byte premultiplied sub-pixel dot record (3x smaller than 24B ir_op!) */
typedef struct ir_dot {
    uint16_t ix, iy;
    uint8_t sr, sg, sb, sa;
} ir_dot;

typedef struct ir_op {
    uint8_t kind;
    uint8_t flags;
    uint16_t pad;
    union {
        struct { uint32_t start, cnt; } run;
        struct { uint32_t pt_start, pt_cnt, sub_start, sub_cnt, bends; } path;
        struct { float a, b, c; } f3;
        struct { float cx, cy, r, slack; } disk;
        struct { uint32_t off, len; } text;
        double num;
    } u;
} ir_op;

typedef struct ir_slice {
    ir_op *ops;
    size_t ops_len, ops_cap;
    ir_dot *dots;
    size_t dots_len, dots_cap;
    pgb_pt *pts;
    size_t pts_len, pts_cap;
    pgb_subpath *subs;
    size_t subs_len, subs_cap;
    speck *specks;
    size_t specks_len, specks_cap;
    speck *near_specks;  /* those of the last pixels, still to be added to, while `specks_open` */
    struct speck_tab *speck_tab;
    bool specks_open;
    bool asked_pen, asked_first_lw; /* what became of something depended on the pen; and on the width there was before */
    uint16_t *dot_mask;
    size_t dot_mask_cap;
    int dot_y0, dot_y1;
    bool has_dots;
    bool dot_has_own_rgb;
    bool dot_has_own_lw;
    float dot_sr, dot_sg, dot_sb;
    bool used_stroke_cap;
    double end_cur_x, end_cur_y, end_start_x, end_start_y;
    bool has_end_cur;
    bool ok;
    bool read_inherited_frgb;
    bool read_inherited_fcs;
    bool read_inherited_scs;
    bool needs_empty_path_at_entry;
    bool has_cont;
    bool has_disk_clip;
    size_t done_len;   /* bytes the ops cover: less than the slice when it met something only the serial path does */
    size_t stop_off;   /* where that something is */
} ir_slice;

#define IR_MAX_SLICES  64
#define IR_WAVE_SLICES 32
#define IR_BRIDGE_SZ   8192u
#define IR_MAX_BRIDGES 64

static void free_ir_slices(ir_slice *sl) {
    for (int i = 0; sl && i < IR_MAX_SLICES; i++) {
        free(sl[i].ops);
        free(sl[i].dots);
        free(sl[i].pts);
        free(sl[i].subs);
        free(sl[i].dot_mask);
        free(sl[i].specks);
        free(sl[i].near_specks);
        free(sl[i].speck_tab);
    }
    free(sl);
}

static void free_ir_pool(render_ctx *rc) {
    free_ir_slices(rc->ir_pool);
    rc->ir_pool = NULL;
    free(rc->ir_bridges);
    rc->ir_bridges = NULL;
}

typedef struct ir_wave_ctx {
    const uint8_t *s_ptr[IR_MAX_SLICES];
    const pgb_text *s_text[IR_MAX_SLICES];
    size_t s_off[IR_MAX_SLICES];
    size_t s_len[IR_MAX_SLICES];
    ir_slice *slices;
    pgb_mat ctm;
    double ctm_scale;
    double ctm_scale2;
    double flat_tol_u;
    float ma, mb, mc, md, me, mf;
    int W, H;
    float init_fr, init_fg, init_fb;
    double init_lw;
    float init_sr, init_sg, init_sb;
    int stroke_cap;
    float dot_radius;
    bool allow_disk_clip;
    bool allow_full_fill;
    bool stroke_dot_ok;
    bool pen_could; /* pen_is_fine but for its width */
    speck_tab *speck_tab; /* for the width at the start, or NULL */
    bool has_rect_clip;
    bool has_mask_clip; /* of any other shape: the slices need not know which, it is applied when they are painted */
    float clip_x0, clip_y0, clip_x1, clip_y1;
    char neutral_gs[8][32];
    int n_neutral_gs;
    const char (*cs_names)[32];
    pgb_cs *const *cs_objs;
    int n_cs;
    int init_fcs_id;
    int init_scs_id;
    pgb_cs *const *def; /* the default spaces, see def_spaces */
    bool keep_tiny; /* some font has its scale in /FontMatrix, or text also clips: its size alone says nothing */
    double tz;
    int n_slices, most_slices;
    pgb_async *spare;
} ir_wave_ctx;

enum { NEAR_X = 32, NEAR_Y = 8 };

static bool ir_keep_speck(ir_slice *sl, const speck *s) {
    if (PGB_UNLIKELY(sl->specks_len >= sl->specks_cap)) {
        size_t nc = sl->specks_cap ? sl->specks_cap * 2u : 1024u;
        speck *ns = (speck *)realloc(sl->specks, nc * sizeof(speck));
        if (!ns) return false;
        sl->specks = ns; sl->specks_cap = nc;
    }
    sl->specks[sl->specks_len++] = *s;
    return true;
}

/* The last pixels, to the list of their op, which is the last one */
static bool ir_specks_close(ir_slice *sl) {
    bool ok = true;
    for (int i = 0; i < NEAR_X * NEAR_Y; i++) {
        if (sl->near_specks[i].area && !ir_keep_speck(sl, &sl->near_specks[i])) ok = false;
        sl->near_specks[i].area = 0;
    }
    ir_op *op = &sl->ops[sl->ops_len - 1];
    op->u.run.cnt = (uint32_t)sl->specks_len - op->u.run.start;
    sl->specks_open = false;
    return ok;
}

static inline bool ir_push_op(ir_slice *sl, ir_op op) {
    if (PGB_UNLIKELY(sl->specks_open) && !ir_specks_close(sl)) return false;
    if (PGB_UNLIKELY(sl->ops_len >= sl->ops_cap)) {
        size_t nc = sl->ops_cap ? sl->ops_cap * 2u : 256u;
        ir_op *no = (ir_op *)realloc(sl->ops, nc * sizeof(ir_op));
        if (!no) return false;
        sl->ops = no; sl->ops_cap = nc;
    }
    sl->ops[sl->ops_len++] = op;
    return true;
}

enum { IR_CS_UNKNOWN = -1, IR_CS_DEVRGB = 0, IR_CS_DEVGRAY = 1, IR_CS_DEVCMYK = 2, IR_CS_RES_BASE = 3 };

static void ir_collect_cs(render_ctx *rc) {
    if (rc->ir_cs_for == rc->resources) return;
    ir_cs_drop(rc);
    rc->ir_cs_for = rc->resources;
    if (!rc->resources) return;
    bool cso = false;
    pgb_obj *csd = pgb_resolve(rc->doc, pgb_dict_get(rc->resources, "ColorSpace"), &cso);
    if (csd && csd->type == PGB_OBJ_DICT) {
        for (size_t i = 0; i < csd->u.dict.len && rc->ir_n_cs < 16; i++) {
            const char *nm = csd->u.dict.items[i].key;
            if (!nm || !nm[0] || strlen(nm) >= 32) continue;
            if (strcmp(nm, "DefaultGray") == 0 || strcmp(nm, "DefaultRGB") == 0 || strcmp(nm, "DefaultCMYK") == 0) continue;
            pgb_cs *cs = rc_load_cs(rc, csd->u.dict.items[i].val);
            if (!cs) continue;
            pgb_cs_kind k = pgb_cs_get_kind(cs);
            if (!pgb_cs_is_none(cs) && (k == PGB_CS_GRAY || k == PGB_CS_RGB || k == PGB_CS_CMYK ||
                                        k == PGB_CS_CALGRAY || k == PGB_CS_CALRGB || k == PGB_CS_LAB ||
                                        k == PGB_CS_INDEXED)) {
                snprintf(rc->ir_cs_names[rc->ir_n_cs], sizeof(rc->ir_cs_names[0]), "%s", nm);
                rc->ir_cs_objs[rc->ir_n_cs++] = cs;
            } else {
                pgb_cs_free(rc->doc, cs);
            }
        }
    }
    if (cso) pgb_obj_free(csd);
}

static int ir_lookup_cs_id(const char (*names)[32], int n_cs, const char *name) {
    if (!name || !name[0] || strcmp(name, "DeviceRGB") == 0) return IR_CS_DEVRGB;
    if (strcmp(name, "DeviceGray") == 0) return IR_CS_DEVGRAY;
    if (strcmp(name, "DeviceCMYK") == 0) return IR_CS_DEVCMYK;
    for (int i = 0; i < n_cs; i++) {
        if (strcmp(names[i], name) == 0) return IR_CS_RES_BASE + i;
    }
    return IR_CS_UNKNOWN;
}

static void ir_apply_cs_name(const ir_wave_ctx *w, uint8_t id, char *dst, size_t cap) {
    if (id == IR_CS_DEVRGB) dst[0] = '\0';
    else if (id == IR_CS_DEVGRAY) snprintf(dst, cap, "DeviceGray");
    else if (id == IR_CS_DEVCMYK) snprintf(dst, cap, "DeviceCMYK");
    else if (id >= IR_CS_RES_BASE && (int)(id - IR_CS_RES_BASE) < w->n_cs) {
        snprintf(dst, cap, "%s", w->cs_names[id - IR_CS_RES_BASE]);
    } else {
        dst[0] = '\0';
    }
}

static bool ir_cs_eval(const ir_wave_ctx *ctx, int cs_id, const double *vals, int n_vals, float rgb[3]) {
    if (cs_id == IR_CS_DEVRGB) {
        if (n_vals == 1) {
            if (PGB_UNLIKELY(ctx->def[0] != NULL)) pgb_cs_to_rgb(ctx->def[0], vals, rgb);
            else rgb[0] = rgb[1] = rgb[2] = (float)pgb_clampd(vals[0], 0.0, 1.0);
            return true;
        }
        if (n_vals == 3) {
            if (PGB_UNLIKELY(ctx->def[1] != NULL)) pgb_cs_to_rgb(ctx->def[1], vals, rgb);
            else { rgb[0] = (float)pgb_clampd(vals[0], 0.0, 1.0); rgb[1] = (float)pgb_clampd(vals[1], 0.0, 1.0); rgb[2] = (float)pgb_clampd(vals[2], 0.0, 1.0); }
            return true;
        }
        if (n_vals == 4) {
            if (PGB_UNLIKELY(ctx->def[2] != NULL)) pgb_cs_to_rgb(ctx->def[2], vals, rgb);
            else pgb_icc_cmyk(NULL, vals, rgb);
            return true;
        }
        return false;
    }
    if (cs_id == IR_CS_DEVGRAY) {
        if (n_vals != 1) return false;
        if (PGB_UNLIKELY(ctx->def[0] != NULL)) pgb_cs_to_rgb(ctx->def[0], vals, rgb);
        else rgb[0] = rgb[1] = rgb[2] = (float)pgb_clampd(vals[0], 0.0, 1.0);
        return true;
    }
    if (cs_id == IR_CS_DEVCMYK) {
        if (n_vals != 4) return false;
        if (PGB_UNLIKELY(ctx->def[2] != NULL)) pgb_cs_to_rgb(ctx->def[2], vals, rgb);
        else pgb_icc_cmyk(NULL, vals, rgb);
        return true;
    }
    if (cs_id >= IR_CS_RES_BASE && cs_id - IR_CS_RES_BASE < ctx->n_cs) {
        const pgb_cs *cs = ctx->cs_objs[cs_id - IR_CS_RES_BASE];
        if (n_vals != pgb_cs_components(cs)) return false;
        pgb_cs_to_rgb(cs, vals, rgb);
        return true;
    }
    return false;
}

static bool ir_cs_initial(const ir_wave_ctx *ctx, int cs_id, float rgb[3]) {
    double v[4] = { 0.0, 0.0, 0.0, 0.0 };
    if (cs_id == IR_CS_DEVRGB) return ir_cs_eval(ctx, IR_CS_DEVRGB, v, 3, rgb);
    if (cs_id == IR_CS_DEVGRAY) return ir_cs_eval(ctx, IR_CS_DEVGRAY, v, 1, rgb);
    if (cs_id == IR_CS_DEVCMYK) { v[3] = 1.0; return ir_cs_eval(ctx, IR_CS_DEVCMYK, v, 4, rgb); }
    if (cs_id >= IR_CS_RES_BASE && cs_id - IR_CS_RES_BASE < ctx->n_cs) {
        const pgb_cs *cs = ctx->cs_objs[cs_id - IR_CS_RES_BASE];
        if (pgb_cs_get_kind(cs) == PGB_CS_CMYK) v[3] = 1.0;
        pgb_cs_to_rgb(cs, v, rgb);
        return true;
    }
    return false;
}

static inline bool ir_push_srgb(ir_slice *sl, float r, float g, float b, uint8_t cs_id) {
    ir_op op;
    memset(&op, 0, sizeof(op));
    op.kind = IR_SET_SRGB;
    op.flags = cs_id;
    op.u.f3.a = r;
    op.u.f3.b = g;
    op.u.f3.c = b;
    if (sl->ops_len > 0 && sl->ops[sl->ops_len - 1].kind == IR_SET_SRGB) {
        sl->ops[sl->ops_len - 1] = op;
        return true;
    }
    return ir_push_op(sl, op);
}

/* Specks come by the million, and one beside the other: those of the same pixel are added up here, in each slice */
static bool ir_push_specks(ir_slice *sl, const speck *s, int n, bool fill) {
    if (!sl->near_specks && !(sl->near_specks = (speck *)calloc(NEAR_X * NEAR_Y, sizeof(speck)))) return false;
    if (!sl->specks_open || (sl->ops[sl->ops_len - 1].flags != 0) != fill) {
        ir_op op;
        memset(&op, 0, sizeof(op));
        op.kind = IR_SPECKS;
        op.flags = fill;
        if (sl->specks_open && !ir_specks_close(sl)) return false;
        op.u.run.start = (uint32_t)sl->specks_len;
        if (!ir_push_op(sl, op)) return false;
        sl->specks_open = true;
    }
    for (; n > 0; n--, s++) {
        speck *q = &sl->near_specks[(s->y % NEAR_Y) * NEAR_X + s->x % NEAR_X];
        if (q->area && (q->x != s->x || q->y != s->y || q->area >= 1u << 31)) {
            if (!ir_keep_speck(sl, q)) return false;
            q->area = 0;
        }
        if (q->area == 0) { *q = *s; continue; }
        q->held |= s->held;
        q->area += s->area;
        q->hits += s->hits;
    }
    return true;
}

/* What outlives ET (§9.3.1) in the text a slice leaves out: later text may count on it */
typedef struct ir_text_state { bool has_font, has_tl; uint32_t font_off, font_len; double tl; } ir_text_state;

static bool ir_push_text_state(ir_slice *sl, const ir_text_state *t, bool font) {
    ir_op op;
    memset(&op, 0, sizeof(op));
    if (t->has_tl) {
        op.kind = IR_SET_TL;
        op.u.num = t->tl;
        if (!ir_push_op(sl, op)) return false;
    }
    if (!font || !t->has_font) return true;
    op.kind = IR_SET_FONT;
    op.u.text.off = t->font_off;
    op.u.text.len = t->font_len;
    return ir_push_op(sl, op);
}

static inline bool ir_push_dot(ir_slice *sl, uint16_t ix, uint16_t iy,
                               uint8_t sr, uint8_t sg, uint8_t sb, uint8_t sa) {
    if (PGB_UNLIKELY(sl->dots_len >= sl->dots_cap)) {
        size_t nc = sl->dots_cap ? sl->dots_cap * 2u : 1024u;
        ir_dot *nd = (ir_dot *)realloc(sl->dots, nc * sizeof(ir_dot));
        if (!nd) return false;
        sl->dots = nd; sl->dots_cap = nc;
    }
    uint32_t idx = (uint32_t)sl->dots_len;
    sl->dots[sl->dots_len++] = (ir_dot){ ix, iy, sr, sg, sb, sa };
    if (sl->ops_len > 0 && sl->ops[sl->ops_len - 1].kind == IR_DOT_RUN &&
        sl->ops[sl->ops_len - 1].u.run.start + sl->ops[sl->ops_len - 1].u.run.cnt == idx) {
        sl->ops[sl->ops_len - 1].u.run.cnt++;
        return true;
    }
    ir_op op;
    memset(&op, 0, sizeof(op));
    op.kind = IR_DOT_RUN;
    op.u.run.start = idx;
    op.u.run.cnt = 1u;
    return ir_push_op(sl, op);
}

/* A fill that leaves no ink closes, like any other, the strokes that wait to be painted together */
static inline bool ir_push_no_ink(ir_slice *sl) {
    if (sl->ops_len > 0 && sl->ops[sl->ops_len - 1].kind == IR_DOT_RUN) return true;
    ir_op op;
    memset(&op, 0, sizeof(op));
    op.kind = IR_DOT_RUN;
    op.u.run.start = (uint32_t)sl->dots_len;
    return ir_push_op(sl, op);
}

static PGB_ALWAYS_INLINE int ir_emit_subpx_poly(ir_slice *sl, const float *tx, const float *ty, int n,
                                     float minx, float miny, float maxx, float maxy,
                                     int W, int H, float fr, float fg, float fb) {
    /* A quad may be a field rectangle. IR_FILL will run the same
     * device-space test as the serial interpreter with the actual CTM.
     * Reducing it to IR_DOT_RUN here would lose subpixel correlations. */
    if (n == 4) return -1;
    int pix_x[4], pix_y[4];
    float pix_cov[4];
    int np = subpx_poly_to_pixels(tx, ty, n, minx, miny, maxx, maxy, W, H, pix_x, pix_y, pix_cov);
    if (np < 0) return -1;
    for (int k = 0; k < np; k++) if (pix_x[k] >= 65536 || pix_y[k] >= 65536) return -1; /* before any is given out */
    if (!ir_push_no_ink(sl)) return -2;
    for (int k = 0; k < np; k++) {
        uint32_t sa = (uint32_t)(pix_cov[k] * 255.0f + 0.5f);
        if (sa > 0) {
            if (!ir_push_dot(sl, (uint16_t)pix_x[k], (uint16_t)pix_y[k],
                             (uint8_t)(fr * (float)sa + 0.5f),
                             (uint8_t)(fg * (float)sa + 0.5f),
                             (uint8_t)(fb * (float)sa + 0.5f), (uint8_t)sa)) {
                return -2;
            }
        }
    }
    return 1;
}

static inline bool ir_push_pt(ir_slice *sl, float x, float y) {
    if (PGB_UNLIKELY(sl->pts_len >= sl->pts_cap)) {
        size_t nc = sl->pts_cap ? sl->pts_cap * 2u : 1024u;
        pgb_pt *np = (pgb_pt *)realloc(sl->pts, nc * sizeof(pgb_pt));
        if (!np) return false;
        sl->pts = np; sl->pts_cap = nc;
    }
    sl->pts[sl->pts_len++] = (pgb_pt){ x, y };
    return true;
}

static bool ir_flush_lpath(ir_slice *sl, pgb_path *lp) {
    if (lp->subs_len == 0) return true;
    const size_t bend = sizeof(pgb_bend) / sizeof(pgb_pt), n_pts = lp->pts_len + lp->n_bends * bend; /* the bends after the points */
    if (sl->pts_len + n_pts > sl->pts_cap) {
        size_t nc = sl->pts_cap ? sl->pts_cap * 2u : 1024u;
        while (nc < sl->pts_len + n_pts) nc *= 2u;
        pgb_pt *np = (pgb_pt *)realloc(sl->pts, nc * sizeof(pgb_pt));
        if (!np) return false;
        sl->pts = np; sl->pts_cap = nc;
    }
    if (sl->subs_len + lp->subs_len > sl->subs_cap) {
        size_t nc = sl->subs_cap ? sl->subs_cap * 2u : 256u;
        while (nc < sl->subs_len + lp->subs_len) nc *= 2u;
        pgb_subpath *ns = (pgb_subpath *)realloc(sl->subs, nc * sizeof(pgb_subpath));
        if (!ns) return false;
        sl->subs = ns; sl->subs_cap = nc;
    }
    uint32_t pt_base = (uint32_t)sl->pts_len;
    uint32_t sub_base = (uint32_t)sl->subs_len;
    memcpy(sl->pts + pt_base, lp->pts, lp->pts_len * sizeof(pgb_pt));
    memcpy(sl->subs + sub_base, lp->subs, lp->subs_len * sizeof(pgb_subpath));
    if (lp->n_bends > 0) memcpy(sl->pts + pt_base + lp->pts_len, lp->bends, lp->n_bends * sizeof(pgb_bend));
    sl->pts_len += n_pts;
    sl->subs_len += lp->subs_len;
    sl->end_cur_x = lp->cur_x; sl->end_cur_y = lp->cur_y;
    sl->end_start_x = lp->start_x; sl->end_start_y = lp->start_y;
    sl->has_end_cur = lp->has_cur;
    ir_op op;
    memset(&op, 0, sizeof(op));
    op.kind = IR_PATH_APPEND;
    op.u.path.bends = (uint32_t)lp->n_bends;
    op.u.path.pt_start = pt_base;
    op.u.path.pt_cnt = (uint32_t)lp->pts_len;
    op.u.path.sub_start = sub_base;
    op.u.path.sub_cnt = (uint32_t)lp->subs_len;
    pgb_path_reset(lp);
    lp->raw_overflow = true;
    return ir_push_op(sl, op);
}

static inline void ir_flush_raw_cubics(pgb_path *lpath, const double *raw_c, int *n_raw_c,
                                       bool *raw_c_active, bool *raw_c_closed, double raw_sx, double raw_sy) {
    if (!*raw_c_active) return;
    pgb_path_moveto(lpath, raw_sx, raw_sy);
    for (int i = 0; i < *n_raw_c; i++) {
        const double *q = raw_c + i * 8;
        pgb_path_curveto(lpath, q[2], q[3], q[4], q[5], q[6], q[7]);
    }
    if (*raw_c_closed) pgb_path_close(lpath);
    *raw_c_active = *raw_c_closed = false;
    *n_raw_c = 0;
}

static inline void ir_flush_sp(pgb_path *lpath, const float *spx, const float *spy,
                               int *sp_n, bool *sp_active, bool *sp_closed) {
    if (!*sp_active) return;
    if (*sp_n > 0) {
        pgb_path_moveto(lpath, spx[0], spy[0]);
        for (int i = 1; i < *sp_n; i++) pgb_path_lineto(lpath, spx[i], spy[i]);
        if (*sp_closed) pgb_path_close(lpath);
    }
    *sp_active = false;
    *sp_n = 0;
    *sp_closed = false;
}

static inline bool ir_lpath_covers_surface(const pgb_path *lp, pgb_mat ctm, int W, int H) {
    if (lp->subs_len != 1) return false;
    uint32_t cnt = lp->subs[0].count;
    if (cnt < 3 || cnt > 64) return false;
    const pgb_pt *pts = lp->pts + lp->subs[0].start;
    double vx[64], vy[64];
    int nv = 0;
    for (uint32_t i = 0; i < cnt; i++) {
        double px, py;
        pgb_mat_apply(ctm, pts[i].x, pts[i].y, &px, &py);
        if (nv == 0 || hypot(px - vx[nv - 1], py - vy[nv - 1]) > 1e-6) {
            vx[nv] = px; vy[nv] = py; nv++;
        }
    }
    if (nv > 1 && hypot(vx[nv - 1] - vx[0], vy[nv - 1] - vy[0]) <= 1e-6) nv--;
    if (nv < 3) return false;
    const int sign = pgb_convex_turn(vx, vy, nv, 1e-6);
    if (sign == 0) return false;
    double cx[4] = { 0.0, (double)W, (double)W, 0.0 };
    double cy[4] = { 0.0, 0.0, (double)H, (double)H };
    for (int c = 0; c < 4; c++) {
        for (int i = 0; i < nv; i++) {
            int j = (i + 1) % nv;
            double cr = (vx[j] - vx[i]) * (cy[c] - vy[i]) - (vy[j] - vy[i]) * (cx[c] - vx[i]);
            if ((double)sign * cr < -1e-6) return false;
        }
    }
    return true;
}

static void content_ir_slice_task(int idx, int wid, void *v) {
    (void)wid;
    ir_wave_ctx *ctx = (ir_wave_ctx *)v;
    if (ctx->spare && idx == ctx->n_slices - 1) pgb_async_go(ctx->spare); /* who asks for another slice finds none left */
    ir_slice *sl = &ctx->slices[idx];
    const pgb_text *const src_t = ctx->s_text[idx];
    const size_t src_base = ctx->s_off[idx];
    const size_t total_len = ctx->s_len[idx];
    enum { STRIP_CAP = 16384, STRIP_REFILL = 4096 };
    uint8_t strip[STRIP_CAP + 64];
    uint8_t lut[PGB_TEXT_LUT_SZ];
    bool lut_ready = false;
    size_t win_off = 0, win_len = total_len;
    const uint8_t *sbuf;
    if (src_t) {
        sbuf = strip;
        win_len = PGB_MIN((size_t)STRIP_CAP, total_len);
        if (win_len > 0) pgb_text_read_lut(src_t, src_base, src_base + win_len, strip, lut, &lut_ready);
    } else {
        sbuf = ctx->s_ptr[idx];
    }
    const uint8_t *p = sbuf;
    const uint8_t *end = sbuf + win_len;

    pgb_path lpath;
    pgb_path_init(&lpath);
    lpath.raw_overflow = true;
    lpath.straight_tol = ctx->flat_tol_u;

#if !PGB_ARM64
    const uint8_t *bl_at = p; /* the blanks from here on */
    uint64_t bl = 0;
#endif
    double own_nums[64], *nums = own_nums;
    int n_nums = 0;
#if PGB_WORDS
    pgb_words words;
    words_init(&words, p);
#endif
    const uint8_t *tnum_s = NULL, *tnum_e = NULL;
    double raw_c[64 * 8];
    int n_raw_c = 0;
    bool raw_c_active = false, raw_c_closed = false;
    double raw_sx = 0.0, raw_sy = 0.0, raw_cx = 0.0, raw_cy = 0.0;
    float spx[16], spy[16];
    int sp_n = 0;
    bool sp_active = false;
    bool sp_closed = false;
    bool ir_clip_pending = false;

    float fr = ctx->init_fr, fg = ctx->init_fg, fb = ctx->init_fb;
    float cur_sr = ctx->init_sr, cur_sg = ctx->init_sg, cur_sb = ctx->init_sb;
    double cur_lw = ctx->init_lw;
    bool has_own_frgb = false;
    bool has_own_srgb = false;
    bool has_own_fcs = false;
    bool has_own_scs = false;
    bool has_own_lw = false;
    bool frgb_dirty = false;
    bool cur_name_is_oc = false;
    bool prev_name_is_oc = false;
    char last_name[32];
    last_name[0] = '\0';
    int bmc_depth = 0;
    int q_depth = 0;
    int fill_cs = ctx->init_fcs_id;
    int stroke_cs = ctx->init_scs_id;
    bool in_text = false, tiny_text = false;
    bool bt_has_visible = false, bt_saw_tf = false;
    size_t bt_start = 0, tname_off = 0;
    bool has_tname = false;
    ir_text_state left_out = { false, false, 0, 0, 0.0 }, before_bt = left_out;
    double cur_fs = 0.0;
    bool fs_known = false; /* until the slice has a Tf, the size is one it cannot see */
    double tm_scale2 = ctx->ctm_scale2;
    bool in_cont = false;
    bool had_paint = false;
    bool has_non_dot_paint = false;
    bool has_flushed_path = false;
    bool dot_lw_ok = ctx->stroke_dot_ok;
    bool fine_pen = ctx->pen_could && ctx->init_lw * ctx->ctm_scale > 0.0 && ctx->init_lw * ctx->ctm_scale <= 1.0;
    uint32_t cont_start = 0, cont_cnt = 0;
    int dot_cgx0, dot_cgx1, dot_cgy0, dot_cgy1;
    dot_4x4_clip_bounds(ctx->W, ctx->H, ctx->has_rect_clip,
                        ctx->clip_x0, ctx->clip_y0, ctx->clip_x1, ctx->clip_y1,
                        &dot_cgx0, &dot_cgx1, &dot_cgy0, &dot_cgy1);
    float dot_r4 = ctx->dot_radius * 4.0f;
    float dot_r2_16 = dot_r4 * dot_r4;
    bool dot_iso = ctm_is_isotropic(ctx->ctm);
    double dot_r_u = (ctx->init_lw > 0.0) ? (0.5 * ctx->init_lw) : (0.5 * PGB_THINNEST_PX / (ctx->ctm_scale + 1e-18));
    float dot_ma4 = (float)(ctx->ctm.a * 4.0), dot_mb4 = (float)(ctx->ctm.b * 4.0);
    float dot_mc4 = (float)(ctx->ctm.c * 4.0), dot_md4 = (float)(ctx->ctm.d * 4.0);
    float dot_me4 = (float)(ctx->ctm.e * 4.0 - 0.5), dot_mf4 = (float)(ctx->ctm.f * 4.0 - 0.5);
    bool ok = true;
    /* Last point with nothing half done. An operator that needs the serial path goes back only to here */
    struct { bool set; size_t off, ops_len, dots_len, specks_len, pts_len, subs_len; ir_op last; float fr, fg, fb; bool frgb_dirty; int fill_cs, stroke_cs; bool has_own_fcs, has_own_scs, read_inherited_fcs, read_inherited_scs; ir_text_state left_out; } ck;
    memset(&ck, 0, sizeof(ck));
    size_t next_ck_off = 0;
    bool name_pending = false;

    while (p < end || (src_t && win_off + win_len < total_len)) {
        const uint8_t *os, *word_end = NULL; /* the word, and where it ends if that is known already */
        size_t olen;
#if PGB_WORDS
        if (PGB_LIKELY(words.next < words.n)) {
            const int more = words.nums[words.next] - words.used;
            if (PGB_LIKELY(n_nums + more <= 64)) {
                n_nums += more;
                words.used += more;
                nums = words.v + words.used - n_nums;
                p = os = words.from + words.at[words.next];
                word_end = words.from + words.end[words.next++];
                olen = (size_t)(word_end - os);
                if (PGB_LIKELY((unsigned)(*os | 32) - 'a' < 26u)) {
                    p = word_end;
                    if (in_text) goto text_operator;
                    goto operator;
                }
            } else {
                words.next = words.n;
            }
        }
        if (words.next == words.n && !word_end) {
            if (src_t && (size_t)(end - p) < STRIP_REFILL && win_off + win_len < total_len) {
                const uint8_t *keep = (tnum_s && tnum_s < p) ? tnum_s : p;
                const size_t drop = (size_t)(keep - strip);
                const size_t rem = win_len - drop;
                if (drop > 0 && rem <= STRIP_CAP - 4096u) {
                    if (rem > 0) memmove(strip, keep, rem);
                    size_t want = STRIP_CAP - rem;
                    const size_t left = total_len - (win_off + win_len);
                    if (want > left) want = left;
                    pgb_text_read_lut(src_t, src_base + win_off + win_len,
                                      src_base + win_off + win_len + want,
                                      strip + rem, lut, &lut_ready);
                    win_off += drop;
                    win_len = rem + want;
                    p -= drop;
                    end = strip + win_len;
                    if (tnum_s) { tnum_s -= drop; tnum_e -= drop; }
                    words.again = (words.again > keep) ? (words.again - drop) : p;
#if !PGB_ARM64
                    bl_at = p; bl = 0;
#endif
                }
            }
            if (PGB_UNLIKELY(p >= end)) { ok = false; break; }
            const size_t p_off = win_off + (size_t)(p - sbuf);
            if (PGB_UNLIKELY(p_off >= next_ck_off) && !sp_active && !raw_c_active && !in_cont && !in_text && !ir_clip_pending &&
                q_depth == 0 && bmc_depth == 0 && lpath.subs_len == 0 && !lpath.has_cur && !has_flushed_path && n_nums == 0 &&
                !name_pending && !sl->has_dots && !sl->has_cont) {
                if (sl->specks_open && !ir_specks_close(sl)) { ok = false; break; }
                ck.set = true;
                ck.specks_len = sl->specks_len;
                ck.off = p_off;
                ck.ops_len = sl->ops_len; ck.dots_len = sl->dots_len; ck.pts_len = sl->pts_len; ck.subs_len = sl->subs_len;
                if (sl->ops_len > 0) ck.last = sl->ops[sl->ops_len - 1];
                ck.fr = fr; ck.fg = fg; ck.fb = fb; ck.frgb_dirty = frgb_dirty;
                ck.fill_cs = fill_cs; ck.stroke_cs = stroke_cs;
                ck.has_own_fcs = has_own_fcs; ck.has_own_scs = has_own_scs;
                ck.read_inherited_fcs = sl->read_inherited_fcs; ck.read_inherited_scs = sl->read_inherited_scs;
                ck.left_out = left_out;
                next_ck_off = ck.off + 4096u;
            }
            if (n_nums == 0 && !tnum_s && p >= words.again && end - p >= WORDS_LEAST) {
                words_read(&words, p, end);
                if (words.next < words.n) continue;
            }
        }
        if (PGB_UNLIKELY(nums != own_nums && !word_end)) {
            memcpy(own_nums, nums, (size_t)n_nums * sizeof(double));
            nums = own_nums;
        }
#else
        if (src_t && (size_t)(end - p) < STRIP_REFILL && win_off + win_len < total_len) {
            const uint8_t *keep = (tnum_s && tnum_s < p) ? tnum_s : p;
            const size_t drop = (size_t)(keep - strip);
            const size_t rem = win_len - drop;
            if (drop > 0 && rem <= STRIP_CAP - 4096u) {
                if (rem > 0) memmove(strip, keep, rem);
                size_t want = STRIP_CAP - rem;
                const size_t left = total_len - (win_off + win_len);
                if (want > left) want = left;
                pgb_text_read_lut(src_t, src_base + win_off + win_len,
                                  src_base + win_off + win_len + want,
                                  strip + rem, lut, &lut_ready);
                win_off += drop;
                win_len = rem + want;
                p -= drop;
                end = strip + win_len;
                if (tnum_s) { tnum_s -= drop; tnum_e -= drop; }
#if !PGB_ARM64
                bl_at = p; bl = 0;
#endif
            }
        }
        if (PGB_UNLIKELY(p >= end)) { ok = false; break; }
        const size_t p_off = win_off + (size_t)(p - sbuf);
        if (PGB_UNLIKELY(p_off >= next_ck_off) && !sp_active && !raw_c_active && !in_cont && !in_text && !ir_clip_pending &&
            q_depth == 0 && bmc_depth == 0 && lpath.subs_len == 0 && !lpath.has_cur && !has_flushed_path && n_nums == 0 &&
            !name_pending && !sl->has_dots && !sl->has_cont) {
            if (sl->specks_open && !ir_specks_close(sl)) { ok = false; break; }
            ck.set = true;
            ck.specks_len = sl->specks_len;
            ck.off = p_off;
            ck.ops_len = sl->ops_len; ck.dots_len = sl->dots_len; ck.pts_len = sl->pts_len; ck.subs_len = sl->subs_len;
            if (sl->ops_len > 0) ck.last = sl->ops[sl->ops_len - 1];
            ck.fr = fr; ck.fg = fg; ck.fb = fb; ck.frgb_dirty = frgb_dirty;
            ck.fill_cs = fill_cs; ck.stroke_cs = stroke_cs;
            ck.has_own_fcs = has_own_fcs; ck.has_own_scs = has_own_scs;
            ck.read_inherited_fcs = sl->read_inherited_fcs; ck.read_inherited_scs = sl->read_inherited_scs;
            ck.left_out = left_out;
            next_ck_off = ck.off + 4096u;
        }
#endif
        uint8_t c = *p;
        if (c <= ' ') { p++; continue; }
        if (c == '%') {
            p++;
            while (p < end && *p != '\n' && *p != '\r') p++;
            if (p == end) { ok = false; break; } /* it may go on in the next slice */
            continue;
        }
        if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.') {
            if (PGB_UNLIKELY(in_text && tiny_text)) {
                if (!tnum_s) tnum_s = p;
                while (p < end) {
                    uint8_t ch = *p;
                    if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+' || ch == '.') {
                        p++;
                        while (p < end && (((unsigned)(*p - '0') < 10u) || *p == '.' || *p == '-' || *p == '+' || *p == 'e' || *p == 'E')) p++;
                        tnum_e = p;
                        while (p < end && *p <= ' ') p++;
                    } else break;
                }
                continue;
            }
            const uint8_t *ns = p;
            for (;;) {
                double val = 0.0;
                const uint8_t *np = pgb_fast_parse_double(p, end, &val);
                if (PGB_UNLIKELY(np == p)) break;
                if (n_nums < 64) nums[n_nums++] = val;
#if PGB_ARM64 /* no gain there: such a mask takes too many steps */
                p = np;
#else
                /* Where the number ends is had sooner from the blanks than from its digits, and the next one can be
                 * under way before this one is done. The compiler is not to see that both are the same */
                size_t from = (size_t)(p - bl_at);
                uint64_t ends = from < 64 ? bl >> from : 0;
                if (PGB_UNLIKELY(ends == 0)) { bl_at = p; ends = bl = pgb_blanks64(p, end); }
                const uint8_t *blank = p + (ends ? __builtin_ctzll(ends) : 0);
                PGB_OPAQUE(blank);
                p = PGB_LIKELY(blank == np) ? blank : np;
#endif
                while (p < end && *p <= ' ') p++;
                if (p >= end) break;
                uint8_t nc = *p;
                if (PGB_UNLIKELY(p == np && nc == '-')) {
                    p = pgb_number_rest(p, end);
                    break;
                }
                if (!((nc >= '0' && nc <= '9') || nc == '-' || nc == '+' || nc == '.')) break;
            }
            if (PGB_UNLIKELY(p == ns)) { ok = false; break; }
            continue;
        }
        if (in_text) {
            if (c == '/') {
                tname_off = win_off + (size_t)(p - sbuf);
                has_tname = true;
                if (word_end) { p = word_end; continue; }
                p++;
                while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' &&
                       *p != '(' && *p != ')' && *p != '<' && *p != '>' && *p != '%') p++;
                continue;
            }
            if (c == '(') {
                const uint8_t *const s0 = p;
                if (word_end) { p = word_end; continue; }
                p++;
                int parens = 1;
                while (p < end && parens > 0) {
                    uint8_t ch = *p++;
                    if (ch == '\\' && p < end) p++;
                    else if (ch == '(') parens++;
                    else if (ch == ')') parens--;
                }
                if (parens != 0 || p - s0 > TOKEN_MOST) { ok = false; break; }
                continue;
            }
            if (c == '<') {
                if (p + 1 < end && p[1] == '<') { ok = false; break; }
                const uint8_t *gt = (const uint8_t *)memchr(p + 1, '>', (size_t)(end - (p + 1)));
                if (!gt) { ok = false; break; }
                p = gt + 1;
                continue;
            }
            if (c == '[') {
                if (word_end) {
                    p = word_end;
                    if (tiny_text) n_nums = 0;
                    continue;
                }
                p++;
                while (p < end && *p != ']') {
                    uint8_t ch = *p++;
                    if (ch == '(') {
                        int parens = 1;
                        while (p < end && parens > 0) {
                            uint8_t sc = *p++;
                            if (sc == '\\' && p < end) p++;
                            else if (sc == '(') parens++;
                            else if (sc == ')') parens--;
                        }
                        if (parens != 0) { ok = false; break; }
                    } else if (ch == '<') {
                        if (p < end && *p == '<') { ok = false; break; }
                        const uint8_t *gt = (const uint8_t *)memchr(p, '>', (size_t)(end - p));
                        if (!gt) { ok = false; break; }
                        p = gt + 1;
                    } else if (ch == '[') {
                        ok = false; break;
                    }
                }
                if (!ok || p >= end || *p != ']') { ok = false; break; }
                p++;
                tnum_s = tnum_e = NULL;
                continue;
            }
            if (c == ']') { ok = false; break; }
            os = p;
            while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' &&
                   *p != '(' && *p != ')' && *p != '<' && *p != '>' && *p != '%') p++;
            olen = (size_t)(p - os);
        text_operator:
            if (olen == 2) {
                uint32_t op2 = ((uint32_t)os[0] << 8) | (uint32_t)os[1];
                if (op2 == (('T' << 8) | 'd') || op2 == (('T' << 8) | 'D')) {
                    if ((tiny_text && (tnum_s || n_nums > 0)) || n_nums >= 2) {
                        if (os[1] == 'D') {
                            double ty = n_nums > 0 ? nums[n_nums - 1] : 0.0;
                            for (const uint8_t *q = tnum_s; q && q < tnum_e;) {
                                const uint8_t *nq = pgb_fast_parse_double(q, tnum_e, &ty);
                                if (nq == q) break;
                                for (q = pgb_number_rest(nq, tnum_e); q < tnum_e && *q <= ' ';) q++;
                            }
                            left_out.has_tl = true;
                            left_out.tl = -ty;
                        }
                        tnum_s = tnum_e = NULL; n_nums = 0;
                        continue;
                    }
                }
                if (op2 == (('T' << 8) | '*')) {
                    tnum_s = tnum_e = NULL; n_nums = 0;
                    continue;
                }
                if (op2 == (('T' << 8) | 'j') || op2 == (('T' << 8) | 'J')) {
                    if (!tiny_text) {
                        if (!bt_saw_tf || sl->has_dots) { ok = false; break; }
                        bt_has_visible = true;
                    }
                    tnum_s = tnum_e = NULL; n_nums = 0;
                    continue;
                }
                if (op2 == (('E' << 8) | 'T')) {
                    if (bt_has_visible) {
                        if (sp_active || raw_c_active || in_cont || lpath.subs_len > 0 || sl->has_dots) {
                            ok = false; break;
                        }
                        if (frgb_dirty) {
                            ir_op fop; memset(&fop, 0, sizeof(fop));
                            fop.kind = IR_SET_FRGB; fop.flags = (uint8_t)fill_cs; fop.u.f3.a = fr; fop.u.f3.b = fg; fop.u.f3.c = fb;
                            if (!ir_push_op(sl, fop)) { ok = false; break; }
                            frgb_dirty = false;
                        }
                        if (!ir_push_text_state(sl, &before_bt, false)) { ok = false; break; } /* its font it sets itself */
                        left_out.has_font = left_out.has_tl = false;
                        ir_op top; memset(&top, 0, sizeof(top));
                        top.kind = IR_TEXT_BLOCK;
                        top.u.text.off = (uint32_t)bt_start;
                        top.u.text.len = (uint32_t)((win_off + (size_t)(p - sbuf)) - bt_start);
                        if (!ir_push_op(sl, top)) { ok = false; break; }
                        had_paint = true;
                        has_non_dot_paint = true;
                    }
                    in_text = false; tiny_text = false; bt_has_visible = false; bt_saw_tf = false;
                    tnum_s = tnum_e = NULL; n_nums = 0;
                    continue;
                }
                if (op2 == (('T' << 8) | 'f') || op2 == (('T' << 8) | 'm')) {
                    if (tnum_s) {
                        const uint8_t *q = tnum_s;
                        while (q < tnum_e) {
                            while (q < tnum_e && *q <= ' ') q++;
                            if (q >= tnum_e) break;
                            double val = 0.0;
                            const uint8_t *nq = pgb_fast_parse_double(q, tnum_e, &val);
                            if (nq == q) break;
                            if (n_nums < 64) nums[n_nums++] = val;
                            q = pgb_number_rest(nq, tnum_e);
                        }
                        tnum_s = tnum_e = NULL;
                    }
                    if (op2 == (('T' << 8) | 'f') && n_nums >= 1) {
                        cur_fs = nums[n_nums - 1];
                        fs_known = true;
                        tiny_text = !ctx->keep_tiny && cur_fs * cur_fs * tm_scale2 < 0.1225;
                        bt_saw_tf = true;
                        if (!has_tname) { ok = false; break; }
                        left_out.has_font = true;
                        left_out.font_off = (uint32_t)tname_off;
                        left_out.font_len = (uint32_t)((win_off + (size_t)(p - sbuf)) - tname_off);
                        n_nums = 0;
                        continue;
                    }
                    if (op2 == (('T' << 8) | 'm') && n_nums >= 6) {
                        pgb_mat tm = { nums[n_nums - 6], nums[n_nums - 5], nums[n_nums - 4], nums[n_nums - 3], 0, 0 };
                        tm_scale2 = text_scale2(tm, ctx->ctm, ctx->tz);
                        tiny_text = fs_known && !ctx->keep_tiny && cur_fs * cur_fs * tm_scale2 < 0.1225;
                        n_nums = 0;
                        continue;
                    }
                }
            }
            ok = false; break;
        }

        if (c == '/') {
            p++;
            name_pending = true;
            const uint8_t *ns = p;
            if (word_end) p = word_end;
            else while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' &&
                        *p != '(' && *p != ')' && *p != '<' && *p != '>' && *p != '%') p++;
            size_t nl = (size_t)(p - ns);
            prev_name_is_oc = cur_name_is_oc;
            cur_name_is_oc = (nl == 2 && ns[0] == 'O' && ns[1] == 'C');
            size_t cl = nl < sizeof(last_name) - 1 ? nl : sizeof(last_name) - 1;
            memcpy(last_name, ns, cl);
            last_name[cl] = '\0';
            continue;
        }
        if (c == '<' && p + 1 < end && p[1] == '<') {
            /* Inline property dictionary (e.g. /Span << /Lang (es) >> BDC): skip balanced << ... >> */
            int dd = 1;
            p += 2;
            while (p < end && dd > 0) {
                if (*p == '(') {
                    p++;
                    int par = 1;
                    while (p < end && par > 0) {
                        uint8_t sc = *p++;
                        if (sc == '\\' && p < end) p++;
                        else if (sc == '(') par++;
                        else if (sc == ')') par--;
                    }
                    if (par != 0) { ok = false; break; }
                } else if (p + 1 < end && p[0] == '<' && p[1] == '<') {
                    dd++; p += 2;
                } else if (p + 1 < end && p[0] == '>' && p[1] == '>') {
                    dd--; p += 2;
                } else {
                    p++;
                }
            }
            if (!ok || dd != 0) { ok = false; break; }
            continue;
        }
        if (c == '(' || c == ')' || c == '<' || c == '>' || c == '[' || c == ']') {
            ok = false; break;
        }
        os = p;
        while (p < end && *p > ' ' && *p != '/' && *p != '[' && *p != ']' &&
               *p != '(' && *p != ')' && *p != '<' && *p != '>' && *p != '%') p++;
        olen = (size_t)(p - os);
    operator:
        name_pending = false;
        if (olen == 1) {
            uint8_t oc = os[0];
            if (PGB_UNLIKELY(q_depth > 0 && oc != 'q' && oc != 'Q')) { ok = false; break; }
            switch (oc) {
            case 'q':
                if (ir_clip_pending) { ok = false; break; }
                q_depth++;
                n_nums = 0;
                continue;
            case 'Q':
                if (ir_clip_pending || q_depth <= 0) { ok = false; break; }
                q_depth--;
                n_nums = 0;
                continue;
            case 'l': {
                if (n_nums < 2 || ir_clip_pending) { ok = false; break; }
                double nx = nums[n_nums - 2], ny = nums[n_nums - 1];
                if (sp_active) {
                    if (!sp_closed && sp_n < 16) {
                        spx[sp_n] = (float)nx; spy[sp_n] = (float)ny; sp_n++;
                        raw_cx = nx; raw_cy = ny;
                        n_nums = 0;
                        continue;
                    }
                    ir_flush_sp(&lpath, spx, spy, &sp_n, &sp_active, &sp_closed);
                }
                if (raw_c_active) ir_flush_raw_cubics(&lpath, raw_c, &n_raw_c, &raw_c_active, &raw_c_closed, raw_sx, raw_sy);
                if (lpath.has_cur) {
                    pgb_path_lineto(&lpath, nx, ny);
                } else if (!had_paint && lpath.subs_len == 0 && sl->ops_len == 0) {
                    if (!in_cont) { in_cont = true; sl->has_cont = true; cont_start = (uint32_t)sl->pts_len; cont_cnt = 0; }
                    if (!ir_push_pt(sl, (float)nx, (float)ny)) { ok = false; break; }
                    cont_cnt++;
                } else {
                    ok = false; break;
                }
                n_nums = 0;
                continue;
            }
            case 'm': {
                if (n_nums < 2 || ir_clip_pending) { ok = false; break; }
                if (in_cont) {
                    ir_op op; memset(&op, 0, sizeof(op));
                    op.kind = IR_PATH_CONT; op.flags = 0;
                    op.u.path.pt_start = cont_start; op.u.path.pt_cnt = cont_cnt;
                    if (!ir_push_op(sl, op)) { ok = false; break; }
                    in_cont = false;
                }
                double mx = nums[n_nums - 2], my = nums[n_nums - 1];
                if (sp_active) {
                    ir_flush_sp(&lpath, spx, spy, &sp_n, &sp_active, &sp_closed);
                    pgb_path_moveto(&lpath, mx, my);
                } else if (raw_c_active) {
                    ir_flush_raw_cubics(&lpath, raw_c, &n_raw_c, &raw_c_active, &raw_c_closed, raw_sx, raw_sy);
                    pgb_path_moveto(&lpath, mx, my);
                } else if (lpath.subs_len == 0 && !has_flushed_path) {
                    sp_active = true;
                    sp_closed = false;
                    sp_n = 1;
                    spx[0] = (float)mx; spy[0] = (float)my;
                    raw_sx = raw_cx = mx;
                    raw_sy = raw_cy = my;
                } else {
                    if (PGB_UNLIKELY(lpath.subs_len >= 2048)) {
                        if (!ir_flush_lpath(sl, &lpath)) { ok = false; break; }
                        has_flushed_path = true;
                    }
                    pgb_path_moveto(&lpath, mx, my);
                }
                n_nums = 0;
                continue;
            }
            case 'c': case 'v': case 'y': {
                if ((oc == 'c' ? n_nums < 6 : n_nums < 4) || ir_clip_pending) { ok = false; break; }
                double x1, y1, x2, y2, x3, y3;
                if (sp_active) {
                    if (oc == 'c') {
                        x1 = nums[n_nums - 6]; y1 = nums[n_nums - 5];
                        x2 = nums[n_nums - 4]; y2 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                    } else if (oc == 'v') {
                        x1 = raw_cx;           y1 = raw_cy;
                        x2 = nums[n_nums - 4]; y2 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                    } else {
                        x1 = nums[n_nums - 4]; y1 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                        x2 = x3;               y2 = y3;
                    }
                    if (!sp_closed && sp_n < 16 &&
                        pgb_cubic_is_straight(raw_cx, raw_cy, x1, y1, x2, y2, x3, y3, ctx->flat_tol_u)) {
                        spx[sp_n] = (float)x3; spy[sp_n] = (float)y3; sp_n++;
                        raw_cx = x3; raw_cy = y3;
                        n_nums = 0;
                        continue;
                    }
                    if (!sp_closed && sp_n == 1 && ctx->allow_disk_clip) {
                        /* Promote curved single-subpath directly into raw_c[] for exact disk-clip certification! */
                        sp_active = false; sp_n = 0;
                        raw_c_active = true; raw_c_closed = false; n_raw_c = 1;
                        raw_c[0] = raw_sx; raw_c[1] = raw_sy;
                        raw_c[2] = x1;     raw_c[3] = y1;
                        raw_c[4] = x2;     raw_c[5] = y2;
                        raw_c[6] = x3;     raw_c[7] = y3;
                        raw_cx = x3;       raw_cy = y3;
                        n_nums = 0;
                        continue;
                    }
                    ir_flush_sp(&lpath, spx, spy, &sp_n, &sp_active, &sp_closed);
                    lpath.start_x = raw_sx; lpath.start_y = raw_sy; /* spx has them rounded, and that would split the curve elsewhere */
                    lpath.cur_x = raw_cx; lpath.cur_y = raw_cy;
                    pgb_path_curveto(&lpath, x1, y1, x2, y2, x3, y3);
                    n_nums = 0;
                    continue;
                }
                if (raw_c_active && !raw_c_closed && n_raw_c < 64) {
                    if (oc == 'c') {
                        x1 = nums[n_nums - 6]; y1 = nums[n_nums - 5];
                        x2 = nums[n_nums - 4]; y2 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                    } else if (oc == 'v') {
                        x1 = raw_cx;           y1 = raw_cy;
                        x2 = nums[n_nums - 4]; y2 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                    } else {
                        x1 = nums[n_nums - 4]; y1 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                        x2 = x3;               y2 = y3;
                    }
                    double *q = raw_c + n_raw_c * 8;
                    q[0] = raw_cx; q[1] = raw_cy;
                    q[2] = x1;     q[3] = y1;
                    q[4] = x2;     q[5] = y2;
                    q[6] = x3;     q[7] = y3;
                    raw_cx = x3;   raw_cy = y3;
                    n_raw_c++;
                    n_nums = 0;
                    continue;
                }
                if (raw_c_active) ir_flush_raw_cubics(&lpath, raw_c, &n_raw_c, &raw_c_active, &raw_c_closed, raw_sx, raw_sy);
                if (lpath.has_cur) {
                    if (oc == 'c') {
                        x1 = nums[n_nums - 6]; y1 = nums[n_nums - 5];
                        x2 = nums[n_nums - 4]; y2 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                    } else if (oc == 'v') {
                        x1 = lpath.cur_x;      y1 = lpath.cur_y;
                        x2 = nums[n_nums - 4]; y2 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                    } else {
                        x1 = nums[n_nums - 4]; y1 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                        x2 = x3;               y2 = y3;
                    }
                    pgb_path_curveto(&lpath, x1, y1, x2, y2, x3, y3);
                    n_nums = 0;
                    continue;
                } else if (in_cont && cont_cnt > 0) {
                    pgb_pt prev = sl->pts[cont_start + cont_cnt - 1];
                    double x0 = prev.x, y0 = prev.y;
                    if (oc == 'c') {
                        x1 = nums[n_nums - 6]; y1 = nums[n_nums - 5];
                        x2 = nums[n_nums - 4]; y2 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                    } else if (oc == 'v') {
                        x1 = x0;               y1 = y0;
                        x2 = nums[n_nums - 4]; y2 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                    } else {
                        x1 = nums[n_nums - 4]; y1 = nums[n_nums - 3];
                        x3 = nums[n_nums - 2]; y3 = nums[n_nums - 1];
                        x2 = x3;               y2 = y3;
                    }
                    if (pgb_cubic_is_straight(x0, y0, x1, y1, x2, y2, x3, y3, ctx->flat_tol_u)) {
                        if (!ir_push_pt(sl, (float)x3, (float)y3)) { ok = false; break; }
                        cont_cnt++;
                        n_nums = 0;
                        continue;
                    }
                }
                ok = false; break;
            }
            case 'h':
                if (ir_clip_pending) { ok = false; break; }
                if (sp_active) {
                    sp_closed = true;
                    raw_cx = raw_sx; raw_cy = raw_sy;
                    n_nums = 0;
                    continue;
                }
                if (raw_c_active) {
                    if (n_raw_c == 0) ir_flush_raw_cubics(&lpath, raw_c, &n_raw_c, &raw_c_active, &raw_c_closed, raw_sx, raw_sy);
                    else { raw_c_closed = true; n_nums = 0; continue; }
                }
                if (in_cont) {
                    ir_op op; memset(&op, 0, sizeof(op));
                    op.kind = IR_PATH_CONT; op.flags = 1;
                    op.u.path.pt_start = cont_start; op.u.path.pt_cnt = cont_cnt;
                    if (!ir_push_op(sl, op)) { ok = false; break; }
                    in_cont = false;
                } else if (lpath.has_cur) {
                    pgb_path_close(&lpath);
                } else {
                    ok = false; break;
                }
                n_nums = 0;
                continue;
            case 'W':
                if (ctx->allow_disk_clip && raw_c_active && n_raw_c >= 4 && !in_cont && lpath.subs_len == 0) {
                    ir_clip_pending = true;
                    n_nums = 0;
                    continue;
                }
                ok = false; break;
            case 'n':
                if (ir_clip_pending && raw_c_active && n_raw_c >= 4) {
                    pgb_disk disk;
                    if (pgb_clip_lt_certify_disk_cubics(raw_c, n_raw_c, ctx->ctm, &disk)) {
                        if (!had_paint) sl->needs_empty_path_at_entry = true;
                        had_paint = true;
                        sl->has_disk_clip = true;
                        ir_op op; memset(&op, 0, sizeof(op));
                        op.kind = IR_DISK_CLIP;
                        op.flags = disk.bezier;
                        op.u.disk.cx = disk.cx;
                        op.u.disk.cy = disk.cy;
                        op.u.disk.r = disk.r;
                        op.u.disk.slack = disk.slack;
                        if (!ir_push_op(sl, op)) { ok = false; break; }
                        raw_c_active = false; n_raw_c = 0; ir_clip_pending = false;
                        n_nums = 0;
                        continue;
                    }
                    ok = false; break;
                }
                if (!ir_clip_pending && !in_cont && !has_flushed_path) {
                    sp_active = false; sp_n = 0; sp_closed = false;
                    raw_c_active = false; n_raw_c = 0;
                    pgb_path_reset(&lpath); lpath.raw_overflow = true;
                    n_nums = 0;
                    continue;
                }
                ok = false; break;
            case 'f': case 'F':
                if (ir_clip_pending || sl->has_dots) { ok = false; break; }
                if (!in_cont && !sl->has_cont && !has_flushed_path && !raw_c_active &&
                    (sp_active ? (sp_n == 4 || sp_n == 5) && lpath.subs_len == 0 : lpath.subs_len == 1 && (lpath.subs[0].count == 4 || lpath.subs[0].count == 5))) {
                    pgb_pt bp[5];
                    double box[4];
                    const uint32_t bn = sp_active ? (uint32_t)sp_n : lpath.subs[0].count;
                    for (uint32_t i = 0; i < bn; i++) bp[i] = sp_active ? (pgb_pt){ spx[i], spy[i] } : lpath.pts[lpath.subs[0].start + i];
                    if (box_is_speck(bp, bn, ctx->ctm, box)) {
                        sl->used_stroke_cap = true;
                        if (ctx->stroke_cap == 1) {
                            sl->asked_pen = true;
                            if (!has_own_lw) sl->asked_first_lw = true;
                        }
                        if (fine_pen) {
                            if (frgb_dirty) {
                                ir_op fop; memset(&fop, 0, sizeof(fop));
                                fop.kind = IR_SET_FRGB; fop.flags = (uint8_t)fill_cs; fop.u.f3.a = fr; fop.u.f3.b = fg; fop.u.f3.c = fb;
                                if (!ir_push_op(sl, fop)) { ok = false; break; }
                                frgb_dirty = false;
                            }
                            speck out[4];
                            if (!ir_push_specks(sl, out, specks_of_rect(box[0], box[1], box[2], box[3], ctx->W, ctx->H, out), true)) { ok = false; break; }
                            if (!had_paint) sl->needs_empty_path_at_entry = true;
                            had_paint = has_non_dot_paint = true;
                            sp_active = false; sp_n = 0; sp_closed = false;
                            pgb_path_reset(&lpath); lpath.raw_overflow = true;
                            n_nums = 0;
                            continue;
                        }
                    }
                }
                if (sp_active) {
                    if (!in_cont && !sl->has_cont && !has_flushed_path && sp_n >= 3) {
                        float tx[16], ty[16];
                        float minx = 1e30f, miny = 1e30f, maxx = -1e30f, maxy = -1e30f;
                        for (int i = 0; i < sp_n; i++) {
                            float x = ctx->ma * spx[i] + ctx->mc * spy[i] + ctx->me;
                            float y = ctx->mb * spx[i] + ctx->md * spy[i] + ctx->mf;
                            tx[i] = x; ty[i] = y;
                            if (x < minx) minx = x;
                            if (x > maxx) maxx = x;
                            if (y < miny) miny = y;
                            if (y > maxy) maxy = y;
                        }
                        if (maxx <= 0.0f || minx >= (float)ctx->W || maxy <= 0.0f || miny >= (float)ctx->H) {
                            if (!had_paint) sl->needs_empty_path_at_entry = true;
                            if (!ir_push_no_ink(sl)) { ok = false; break; }
                            had_paint = true;
                            sp_active = false; sp_n = 0; sp_closed = false;
                            n_nums = 0;
                            continue;
                        }
                        if ((maxx - minx) <= 1.0f && (maxy - miny) <= 1.0f) {
                            int er = ir_emit_subpx_poly(sl, tx, ty, sp_n, minx, miny, maxx, maxy,
                                                        ctx->W, ctx->H, fr, fg, fb);
                            if (er == -2) { ok = false; break; }
                            if (er > 0) {
                                if (!had_paint) sl->needs_empty_path_at_entry = true;
                                if (!has_own_frgb) sl->read_inherited_frgb = true;
                                had_paint = true;
                                has_non_dot_paint = true;
                                sp_active = false; sp_n = 0; sp_closed = false;
                                n_nums = 0;
                                continue;
                            }
                        }
                    }
                    ir_flush_sp(&lpath, spx, spy, &sp_n, &sp_active, &sp_closed);
                }
                if (raw_c_active) ir_flush_raw_cubics(&lpath, raw_c, &n_raw_c, &raw_c_active, &raw_c_closed, raw_sx, raw_sy);
                if (ctx->allow_full_fill && !in_cont && !sl->has_cont && !has_flushed_path && ir_lpath_covers_surface(&lpath, ctx->ctm, ctx->W, ctx->H)) {
                    if (!had_paint) sl->needs_empty_path_at_entry = true;
                    had_paint = true;
                    if (frgb_dirty) {
                        ir_op fop; memset(&fop, 0, sizeof(fop));
                        fop.kind = IR_SET_FRGB; fop.flags = (uint8_t)fill_cs; fop.u.f3.a = fr; fop.u.f3.b = fg; fop.u.f3.c = fb;
                        if (!ir_push_op(sl, fop)) { ok = false; break; }
                        frgb_dirty = false;
                    }
                    ir_op op; memset(&op, 0, sizeof(op)); op.kind = IR_FULL_FILL;
                    if (!ir_push_op(sl, op)) { ok = false; break; }
                    pgb_path_reset(&lpath); lpath.raw_overflow = true;
                    n_nums = 0;
                    continue;
                }
                if (!in_cont && !sl->has_cont && !has_flushed_path && lpath.subs_len == 1 &&
                    lpath.subs[0].count >= 3 && lpath.subs[0].count <= 32) {
                    const pgb_pt *pts = lpath.pts + lpath.subs[0].start;
                    uint32_t n = lpath.subs[0].count;
                    float tx[32], ty[32];
                    float minx = 1e30f, miny = 1e30f, maxx = -1e30f, maxy = -1e30f;
                    for (uint32_t i = 0; i < n; i++) {
                        float x = ctx->ma * pts[i].x + ctx->mc * pts[i].y + ctx->me;
                        float y = ctx->mb * pts[i].x + ctx->md * pts[i].y + ctx->mf;
                        tx[i] = x; ty[i] = y;
                        if (x < minx) minx = x;
                        if (x > maxx) maxx = x;
                        if (y < miny) miny = y;
                        if (y > maxy) maxy = y;
                    }
                    if (maxx <= 0.0f || minx >= (float)ctx->W || maxy <= 0.0f || miny >= (float)ctx->H) {
                        if (!had_paint) sl->needs_empty_path_at_entry = true;
                        if (!ir_push_no_ink(sl)) { ok = false; break; }
                        had_paint = true;
                        pgb_path_reset(&lpath); lpath.raw_overflow = true;
                        n_nums = 0;
                        continue;
                    }
                    if ((maxx - minx) <= 1.0f && (maxy - miny) <= 1.0f) {
                        int er = ir_emit_subpx_poly(sl, tx, ty, (int)n, minx, miny, maxx, maxy,
                                                    ctx->W, ctx->H, fr, fg, fb);
                        if (er == -2) { ok = false; break; }
                        if (er > 0) {
                            if (!had_paint) sl->needs_empty_path_at_entry = true;
                            if (!has_own_frgb) sl->read_inherited_frgb = true;
                            had_paint = true;
                            has_non_dot_paint = true;
                            pgb_path_reset(&lpath); lpath.raw_overflow = true;
                            n_nums = 0;
                            continue;
                        }
                    }
                }
                if (in_cont) {
                    ir_op op; memset(&op, 0, sizeof(op));
                    op.kind = IR_PATH_CONT; op.flags = 0;
                    op.u.path.pt_start = cont_start; op.u.path.pt_cnt = cont_cnt;
                    if (!ir_push_op(sl, op)) { ok = false; break; }
                    in_cont = false;
                }
                if (!ir_flush_lpath(sl, &lpath)) { ok = false; break; }
                if (frgb_dirty) {
                    ir_op fop; memset(&fop, 0, sizeof(fop));
                    fop.kind = IR_SET_FRGB; fop.flags = (uint8_t)fill_cs; fop.u.f3.a = fr; fop.u.f3.b = fg; fop.u.f3.c = fb;
                    if (!ir_push_op(sl, fop)) { ok = false; break; }
                    frgb_dirty = false;
                }
                {
                    ir_op op; memset(&op, 0, sizeof(op)); op.kind = IR_FILL; op.flags = 0;
                    if (!ir_push_op(sl, op)) { ok = false; break; }
                }
                had_paint = true;
                has_non_dot_paint = true;
                has_flushed_path = false;
                n_nums = 0;
                continue;
            case 'S': case 's':
                if (ir_clip_pending) { ok = false; break; }
                if (fine_pen && sp_active && !in_cont && !sl->has_cont && !has_flushed_path && lpath.subs_len == 0 && sp_n <= 2 &&
                    !(sp_n == 1 && !sp_closed && oc == 'S')) {
                    const pgb_pt lp[2] = { { spx[0], spy[0] }, { sp_n > 1 ? spx[1] : spx[0], sp_n > 1 ? spy[1] : spy[0] } };
                    if (line_is_speck(lp, (uint32_t)sp_n, sp_closed || oc == 's', ctx->ctm_scale)) {
                        speck_tab *t = ctx->speck_tab && ctx->speck_tab->r == 0.5 * cur_lw * ctx->ctm_scale ? ctx->speck_tab : NULL;
                        if (!t && speck_tab_for(&sl->speck_tab, 0.5 * cur_lw * ctx->ctm_scale)) t = sl->speck_tab;
                        speck out[4];
                        if (!t || !ir_push_specks(sl, out, specks_of_line(t, lp, (uint32_t)sp_n, ctx->ctm, ctx->W, ctx->H, out), false)) { ok = false; break; }
                        if (!had_paint) sl->needs_empty_path_at_entry = true;
                        had_paint = has_non_dot_paint = true;
                        sl->used_stroke_cap = sl->asked_pen = true;
                        if (!has_own_lw) sl->asked_first_lw = true;
                        sp_active = false; sp_n = 0; sp_closed = false;
                        n_nums = 0;
                        continue;
                    }
                }
                /* Exact ISO 32000-1 §8.4.3.3 & §8.5.3.2 zero-length subpath fast path (even after RG/w!) */
                if (sp_active && !in_cont && !sl->has_cont && !has_flushed_path && lpath.subs_len == 0 &&
                    (sp_n == 1 || (sp_n == 2 && spx[0] == spx[1] && spy[0] == spy[1]))) {
                    bool is_lone_open = (sp_n == 1 && !sp_closed && oc == 'S');
                    if (is_lone_open || ctx->stroke_cap != 1) {
                        if (!had_paint) sl->needs_empty_path_at_entry = true;
                        had_paint = true;
                        if (!is_lone_open) sl->used_stroke_cap = true;
                        sp_active = false; sp_n = 0; sp_closed = false;
                        n_nums = 0;
                        continue;
                    }
                    if (ctx->stroke_cap == 1 && dot_lw_ok && !has_non_dot_paint && !fine_pen) {
                        if (!had_paint) sl->needs_empty_path_at_entry = true;
                        had_paint = true;
                        sl->used_stroke_cap = true;
                        sl->dot_has_own_rgb = has_own_srgb;
                        sl->dot_has_own_lw = has_own_lw;
                        sl->dot_sr = cur_sr; sl->dot_sg = cur_sg; sl->dot_sb = cur_sb;
                        size_t npx = (size_t)ctx->W * (size_t)ctx->H;
                        if (sl->dot_mask_cap < npx) {
                            free(sl->dot_mask);
                            sl->dot_mask = (uint16_t *)calloc(npx, sizeof(uint16_t));
                            sl->dot_mask_cap = sl->dot_mask ? npx : 0;
                            sl->dot_y0 = ctx->H; sl->dot_y1 = 0;
                        }
                        if (!sl->dot_mask) { ok = false; break; }
                        float scx = dot_ma4 * spx[0] + dot_mc4 * spy[0] + dot_me4;
                        float scy = dot_mb4 * spx[0] + dot_md4 * spy[0] + dot_mf4;
                        if (PGB_LIKELY(dot_iso)) {
                            stamp_dot_4x4_subpx(sl->dot_mask, ctx->W, scx, scy, dot_r4, dot_r2_16,
                                                dot_cgx0, dot_cgx1, dot_cgy0, dot_cgy1,
                                                &sl->dot_y0, &sl->dot_y1);
                        } else {
                            stamp_dot_4x4_ellipse(sl->dot_mask, ctx->W, scx, scy, ctx->ctm, dot_r_u,
                                                  dot_cgx0, dot_cgx1, dot_cgy0, dot_cgy1,
                                                  &sl->dot_y0, &sl->dot_y1);
                        }
                        sl->has_dots = true;
                        sp_active = false; sp_n = 0; sp_closed = false;
                        n_nums = 0;
                        continue;
                    }
                }
                if (sl->has_dots) { ok = false; break; }
                if (sp_active) ir_flush_sp(&lpath, spx, spy, &sp_n, &sp_active, &sp_closed);
                if (raw_c_active) ir_flush_raw_cubics(&lpath, raw_c, &n_raw_c, &raw_c_active, &raw_c_closed, raw_sx, raw_sy);
                if (in_cont) {
                    ir_op op; memset(&op, 0, sizeof(op));
                    op.kind = IR_PATH_CONT; op.flags = (oc == 's') ? 1 : 0;
                    op.u.path.pt_start = cont_start; op.u.path.pt_cnt = cont_cnt;
                    if (!ir_push_op(sl, op)) { ok = false; break; }
                    in_cont = false;
                } else if (oc == 's' && lpath.has_cur) {
                    pgb_path_close(&lpath);
                }
                if (!ir_flush_lpath(sl, &lpath)) { ok = false; break; }
                {
                    ir_op op; memset(&op, 0, sizeof(op)); op.kind = IR_STROKE;
                    if (!ir_push_op(sl, op)) { ok = false; break; }
                }
                had_paint = true;
                has_non_dot_paint = true;
                has_flushed_path = false;
                n_nums = 0;
                continue;
            case 'g': {
                if (n_nums < 1) { ok = false; break; }
                float gv = (float)pgb_clampd(nums[n_nums - 1], 0.0, 1.0);
                fr = fg = fb = gv;
                if (PGB_UNLIKELY(ctx->def[0] != NULL)) { float rgb[3]; pgb_cs_to_rgb(ctx->def[0], nums + n_nums - 1, rgb); fr = rgb[0]; fg = rgb[1]; fb = rgb[2]; }
                has_own_frgb = true;
                has_own_fcs = true;
                frgb_dirty = true;
                fill_cs = IR_CS_DEVRGB;
                n_nums = 0;
                continue;
            }
            case 'k': {
                if (n_nums < 4) { ok = false; break; }
                float rgb[3];
                if (PGB_UNLIKELY(ctx->def[2] != NULL)) pgb_cs_to_rgb(ctx->def[2], nums + n_nums - 4, rgb);
                else pgb_icc_cmyk(NULL, nums + n_nums - 4, rgb);
                fr = rgb[0]; fg = rgb[1]; fb = rgb[2];
                has_own_frgb = true;
                has_own_fcs = true;
                frgb_dirty = true;
                fill_cs = IR_CS_DEVRGB;
                n_nums = 0;
                continue;
            }
            case 'G': {
                if (n_nums < 1 || sl->has_dots) { ok = false; break; }
                float gv = (float)pgb_clampd(nums[n_nums - 1], 0.0, 1.0);
                cur_sr = cur_sg = cur_sb = gv;
                if (PGB_UNLIKELY(ctx->def[0] != NULL)) { float rgb[3]; pgb_cs_to_rgb(ctx->def[0], nums + n_nums - 1, rgb); cur_sr = rgb[0]; cur_sg = rgb[1]; cur_sb = rgb[2]; }
                has_own_srgb = true;
                has_own_scs = true;
                stroke_cs = IR_CS_DEVRGB;
                if (!ir_push_srgb(sl, cur_sr, cur_sg, cur_sb, (uint8_t)stroke_cs)) { ok = false; break; }
                n_nums = 0;
                continue;
            }
            case 'K': {
                if (n_nums < 4 || sl->has_dots) { ok = false; break; }
                float rgb[3];
                if (PGB_UNLIKELY(ctx->def[2] != NULL)) pgb_cs_to_rgb(ctx->def[2], nums + n_nums - 4, rgb);
                else pgb_icc_cmyk(NULL, nums + n_nums - 4, rgb);
                cur_sr = rgb[0]; cur_sg = rgb[1]; cur_sb = rgb[2];
                has_own_srgb = true;
                has_own_scs = true;
                stroke_cs = IR_CS_DEVRGB;
                if (!ir_push_srgb(sl, cur_sr, cur_sg, cur_sb, (uint8_t)stroke_cs)) { ok = false; break; }
                n_nums = 0;
                continue;
            }
            case 'w': {
                if (n_nums < 1 || sl->has_dots) { ok = false; break; }
                cur_lw = nums[n_nums - 1];
                has_own_lw = true;
                double wpx_new = cur_lw * ctx->ctm_scale;
                if (wpx_new <= 0.0) wpx_new = PGB_THINNEST_PX;
                dot_lw_ok = (ctx->stroke_dot_ok && wpx_new <= 8.0);
                fine_pen = ctx->pen_could && cur_lw * ctx->ctm_scale > 0.0 && cur_lw * ctx->ctm_scale <= 1.0;
                dot_r4 = (float)(2.0 * wpx_new);
                dot_r2_16 = dot_r4 * dot_r4;
                dot_r_u = (cur_lw > 0.0) ? (0.5 * cur_lw) : (0.5 * PGB_THINNEST_PX / (ctx->ctm_scale + 1e-18));
                ir_op op; memset(&op, 0, sizeof(op));
                op.kind = IR_SET_LW;
                op.u.num = cur_lw;
                if (!ir_push_op(sl, op)) { ok = false; break; }
                n_nums = 0;
                continue;
            }
            default:
                ok = false; break;
            }
            break;
        } else if (olen == 2) {
            uint32_t op2 = ((uint32_t)os[0] << 8) | (uint32_t)os[1];
            if (PGB_UNLIKELY(q_depth > 0 && op2 != (('r' << 8) | 'i') && op2 != (('c' << 8) | 'm') && op2 != (('g' << 8) | 's'))) {
                ok = false; break;
            }
            switch (op2) {
            case (('r' << 8) | 'i'):
                n_nums = 0; last_name[0] = '\0'; prev_name_is_oc = cur_name_is_oc = false;
                continue;
            case (('c' << 8) | 'm'):
                if (n_nums >= 6 &&
                    fabs(nums[n_nums - 6] - 1.0) <= 1e-12 && fabs(nums[n_nums - 5]) <= 1e-12 &&
                    fabs(nums[n_nums - 4]) <= 1e-12 && fabs(nums[n_nums - 3] - 1.0) <= 1e-12 &&
                    fabs(nums[n_nums - 2]) <= 1e-12 && fabs(nums[n_nums - 1]) <= 1e-12) {
                    n_nums = 0;
                    continue;
                }
                ok = false; break;
            case (('g' << 8) | 's'): {
                bool is_neut = false;
                for (int gi = 0; gi < ctx->n_neutral_gs; gi++) {
                    if (strcmp(ctx->neutral_gs[gi], last_name) == 0) { is_neut = true; break; }
                }
                if (is_neut) {
                    n_nums = 0; last_name[0] = '\0'; prev_name_is_oc = cur_name_is_oc = false;
                    continue;
                }
                ok = false; break;
            }
            case (('W' << 8) | '*'):
                if (ctx->allow_disk_clip && raw_c_active && n_raw_c >= 4 && !in_cont && lpath.subs_len == 0) {
                    ir_clip_pending = true;
                    n_nums = 0;
                    continue;
                }
                ok = false; break;
            case (('f' << 8) | '*'):
                if (ir_clip_pending || sl->has_dots) { ok = false; break; }
                if (sp_active) ir_flush_sp(&lpath, spx, spy, &sp_n, &sp_active, &sp_closed);
                if (raw_c_active) ir_flush_raw_cubics(&lpath, raw_c, &n_raw_c, &raw_c_active, &raw_c_closed, raw_sx, raw_sy);
                if (ctx->allow_full_fill && !in_cont && !sl->has_cont && !has_flushed_path && ir_lpath_covers_surface(&lpath, ctx->ctm, ctx->W, ctx->H)) {
                    if (!had_paint) sl->needs_empty_path_at_entry = true;
                    had_paint = true;
                    has_non_dot_paint = true;
                    if (frgb_dirty) {
                        ir_op fop; memset(&fop, 0, sizeof(fop));
                        fop.kind = IR_SET_FRGB; fop.flags = (uint8_t)fill_cs; fop.u.f3.a = fr; fop.u.f3.b = fg; fop.u.f3.c = fb;
                        if (!ir_push_op(sl, fop)) { ok = false; break; }
                        frgb_dirty = false;
                    }
                    ir_op op; memset(&op, 0, sizeof(op)); op.kind = IR_FULL_FILL;
                    if (!ir_push_op(sl, op)) { ok = false; break; }
                    pgb_path_reset(&lpath); lpath.raw_overflow = true;
                    n_nums = 0;
                    continue;
                }
                ok = false; break;
            case (('r' << 8) | 'e'):
                if (n_nums < 4 || ir_clip_pending) { ok = false; break; }
                if (fine_pen && !sp_active && !raw_c_active && !in_cont && lpath.subs_len == 0 && !lpath.has_cur && !has_flushed_path) {
                    const double x = nums[n_nums - 4], y = nums[n_nums - 3], x1 = x + nums[n_nums - 2], y1 = y + nums[n_nums - 1];
                    spx[0] = spx[3] = (float)x; spx[1] = spx[2] = (float)x1;
                    spy[0] = spy[1] = (float)y; spy[2] = spy[3] = (float)y1;
                    raw_sx = raw_cx = x; raw_sy = raw_cy = y;
                    sp_n = 4;
                    sp_active = sp_closed = true;
                    n_nums = 0;
                    continue;
                }
                if (sp_active) ir_flush_sp(&lpath, spx, spy, &sp_n, &sp_active, &sp_closed);
                if (raw_c_active) ir_flush_raw_cubics(&lpath, raw_c, &n_raw_c, &raw_c_active, &raw_c_closed, raw_sx, raw_sy);
                if (in_cont) {
                    ir_op op; memset(&op, 0, sizeof(op));
                    op.kind = IR_PATH_CONT; op.flags = 0;
                    op.u.path.pt_start = cont_start; op.u.path.pt_cnt = cont_cnt;
                    if (!ir_push_op(sl, op)) { ok = false; break; }
                    in_cont = false;
                }
                if (PGB_UNLIKELY(lpath.subs_len >= 2048)) {
                    if (!ir_flush_lpath(sl, &lpath)) { ok = false; break; }
                    has_flushed_path = true;
                }
                pgb_path_rect(&lpath, nums[n_nums - 4], nums[n_nums - 3], nums[n_nums - 2], nums[n_nums - 1]);
                n_nums = 0;
                continue;
            case (('c' << 8) | 's'): {
                int cid = ir_lookup_cs_id(ctx->cs_names, ctx->n_cs, last_name);
                float rgb[3];
                if (cid < 0 || !ir_cs_initial(ctx, cid, rgb)) { ok = false; break; }
                fr = rgb[0]; fg = rgb[1]; fb = rgb[2];
                has_own_frgb = true;
                has_own_fcs = true;
                frgb_dirty = true;
                fill_cs = cid;
                last_name[0] = '\0'; n_nums = 0;
                continue;
            }
            case (('C' << 8) | 'S'): {
                int cid = ir_lookup_cs_id(ctx->cs_names, ctx->n_cs, last_name);
                float rgb[3];
                if (cid < 0 || sl->has_dots || !ir_cs_initial(ctx, cid, rgb)) { ok = false; break; }
                cur_sr = rgb[0]; cur_sg = rgb[1]; cur_sb = rgb[2];
                has_own_srgb = true;
                has_own_scs = true;
                stroke_cs = cid;
                if (!ir_push_srgb(sl, cur_sr, cur_sg, cur_sb, (uint8_t)stroke_cs)) { ok = false; break; }
                last_name[0] = '\0'; n_nums = 0;
                continue;
            }
            case (('r' << 8) | 'g'):
                if (n_nums < 3) { ok = false; break; }
                fr = (float)pgb_clampd(nums[n_nums - 3], 0.0, 1.0);
                fg = (float)pgb_clampd(nums[n_nums - 2], 0.0, 1.0);
                fb = (float)pgb_clampd(nums[n_nums - 1], 0.0, 1.0);
                if (PGB_UNLIKELY(ctx->def[1] != NULL)) { float rgb[3]; pgb_cs_to_rgb(ctx->def[1], nums + n_nums - 3, rgb); fr = rgb[0]; fg = rgb[1]; fb = rgb[2]; }
                has_own_frgb = true;
                has_own_fcs = true;
                frgb_dirty = true;
                fill_cs = IR_CS_DEVRGB;
                n_nums = 0;
                continue;
            case (('s' << 8) | 'c'): {
                float rgb[3];
                if (!has_own_fcs) sl->read_inherited_fcs = true;
                if (!ir_cs_eval(ctx, fill_cs, nums, n_nums, rgb)) { ok = false; break; }
                fr = rgb[0]; fg = rgb[1]; fb = rgb[2];
                has_own_frgb = true;
                frgb_dirty = true;
                n_nums = 0;
                continue;
            }
            case (('R' << 8) | 'G'):
                if (n_nums < 3 || sl->has_dots) { ok = false; break; }
                cur_sr = (float)pgb_clampd(nums[n_nums - 3], 0.0, 1.0);
                cur_sg = (float)pgb_clampd(nums[n_nums - 2], 0.0, 1.0);
                cur_sb = (float)pgb_clampd(nums[n_nums - 1], 0.0, 1.0);
                if (PGB_UNLIKELY(ctx->def[1] != NULL)) { float rgb[3]; pgb_cs_to_rgb(ctx->def[1], nums + n_nums - 3, rgb); cur_sr = rgb[0]; cur_sg = rgb[1]; cur_sb = rgb[2]; }
                has_own_srgb = true;
                has_own_scs = true;
                stroke_cs = IR_CS_DEVRGB;
                if (!ir_push_srgb(sl, cur_sr, cur_sg, cur_sb, (uint8_t)stroke_cs)) { ok = false; break; }
                n_nums = 0;
                continue;
            case (('S' << 8) | 'C'): {
                float rgb[3];
                if (sl->has_dots) { ok = false; break; }
                if (!has_own_scs) sl->read_inherited_scs = true;
                if (!ir_cs_eval(ctx, stroke_cs, nums, n_nums, rgb)) { ok = false; break; }
                cur_sr = rgb[0]; cur_sg = rgb[1]; cur_sb = rgb[2];
                has_own_srgb = true;
                if (!ir_push_srgb(sl, cur_sr, cur_sg, cur_sb, (uint8_t)stroke_cs)) { ok = false; break; }
                n_nums = 0;
                continue;
            }
            case (('B' << 8) | 'T'):
                in_text = true; tiny_text = false; bt_has_visible = false; bt_saw_tf = false;
                bt_start = win_off + (size_t)(os - sbuf);
                before_bt = left_out;
                has_tname = false;
                tm_scale2 = ctx->ctm_scale2;
                tiny_text = fs_known && !ctx->keep_tiny && cur_fs * cur_fs * tm_scale2 < 0.1225;
                tnum_s = tnum_e = NULL; n_nums = 0;
                continue;
            default:
                ok = false; break;
            }
            break;
        } else if (olen == 3) {
            if (os[0] == 'B' && os[1] == 'M' && os[2] == 'C') {
                if (cur_name_is_oc) { ok = false; break; }
                bmc_depth++;
                n_nums = 0; last_name[0] = '\0'; prev_name_is_oc = cur_name_is_oc = false;
                continue;
            }
            if (os[0] == 'B' && os[1] == 'D' && os[2] == 'C') {
                if (cur_name_is_oc || prev_name_is_oc) { ok = false; break; }
                bmc_depth++;
                n_nums = 0; last_name[0] = '\0'; prev_name_is_oc = cur_name_is_oc = false;
                continue;
            }
            if (os[0] == 'E' && os[1] == 'M' && os[2] == 'C') {
                if (bmc_depth <= 0) { ok = false; break; }
                bmc_depth--;
                n_nums = 0; last_name[0] = '\0'; prev_name_is_oc = cur_name_is_oc = false;
                continue;
            }
            if (PGB_UNLIKELY(q_depth > 0)) { ok = false; break; }
            if (os[0] == 's' && os[1] == 'c' && os[2] == 'n') {
                float rgb[3];
                if (!has_own_fcs) sl->read_inherited_fcs = true;
                if (!ir_cs_eval(ctx, fill_cs, nums, n_nums, rgb)) { ok = false; break; }
                fr = rgb[0]; fg = rgb[1]; fb = rgb[2];
                has_own_frgb = true;
                frgb_dirty = true;
                n_nums = 0;
                continue;
            }
            if (os[0] == 'S' && os[1] == 'C' && os[2] == 'N') {
                float rgb[3];
                if (sl->has_dots) { ok = false; break; }
                if (!has_own_scs) sl->read_inherited_scs = true;
                if (!ir_cs_eval(ctx, stroke_cs, nums, n_nums, rgb)) { ok = false; break; }
                cur_sr = rgb[0]; cur_sg = rgb[1]; cur_sb = rgb[2];
                has_own_srgb = true;
                if (!ir_push_srgb(sl, cur_sr, cur_sg, cur_sb, (uint8_t)stroke_cs)) { ok = false; break; }
                n_nums = 0;
                continue;
            }
            ok = false; break;
        } else {
            ok = false; break;
        }
    }

    const size_t cur_off = win_off + (size_t)(p - sbuf);
    if (sl->specks_open && !ir_specks_close(sl)) ok = false;
    sl->done_len = total_len;
    if (!ok && ck.set && ck.off >= 4096 && !sl->has_dots && !sl->has_cont && cur_off < total_len) {
        sl->ops_len = ck.ops_len; sl->dots_len = ck.dots_len; sl->specks_len = ck.specks_len; sl->pts_len = ck.pts_len; sl->subs_len = ck.subs_len;
        if (ck.ops_len > 0) sl->ops[ck.ops_len - 1] = ck.last;
        fr = ck.fr; fg = ck.fg; fb = ck.fb; frgb_dirty = ck.frgb_dirty;
        fill_cs = ck.fill_cs; stroke_cs = ck.stroke_cs;
        has_own_fcs = ck.has_own_fcs; has_own_scs = ck.has_own_scs;
        sl->read_inherited_fcs = ck.read_inherited_fcs; sl->read_inherited_scs = ck.read_inherited_scs;
        left_out = ck.left_out;
        sl->done_len = ck.off;
        sl->stop_off = cur_off;
        pgb_path_reset(&lpath);
        sp_active = in_text = ir_clip_pending = raw_c_active = in_cont = false;
        n_nums = bmc_depth = q_depth = 0;
        ok = true;
    } else if (!ok) {
        sl->done_len = 0;
        sl->stop_off = cur_off;
    }

    /* NEVER flush an incomplete deferred cubic path across a slice boundary (preserves raw_seg!) */
    if (ok && (in_text || n_nums != 0 || ir_clip_pending || raw_c_active ||
               bmc_depth != 0 || q_depth != 0 ||
               (sp_active && sp_n == 1 && ctx->allow_disk_clip))) ok = false;
    if (ok && sp_active) ir_flush_sp(&lpath, spx, spy, &sp_n, &sp_active, &sp_closed);
    if (ok && frgb_dirty) {
        ir_op fop; memset(&fop, 0, sizeof(fop));
        fop.kind = IR_SET_FRGB; fop.flags = (uint8_t)fill_cs; fop.u.f3.a = fr; fop.u.f3.b = fg; fop.u.f3.c = fb;
        if (!ir_push_op(sl, fop)) ok = false;
    }
    if (ok && !ir_push_text_state(sl, &left_out, true)) ok = false;
    if (ok && in_cont) {
        ir_op op; memset(&op, 0, sizeof(op));
        op.kind = IR_PATH_CONT; op.flags = 0;
        op.u.path.pt_start = cont_start; op.u.path.pt_cnt = cont_cnt;
        if (!ir_push_op(sl, op)) ok = false;
    }
    if (ok && !ir_flush_lpath(sl, &lpath)) ok = false;
    pgb_path_free(&lpath);
    sl->ok = ok;
}

/* Find a clean statement boundary (whitespace right after f, F, f-star, S, s, ET outside strings/comments)
 * so Pluma-injected mid-command newlines never split a cubic clip or polygon across IR slices! */
static inline bool ir_is_ws(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\0';
}

static inline bool ir_next_is_num(const uint8_t *data, size_t pos, size_t limit) {
    while (pos < limit && ir_is_ws(data[pos])) pos++;
    if (pos >= limit) return false;
    uint8_t ch = data[pos];
    return (ch >= '0' && ch <= '9') || ch == '-' || ch == '+' || ch == '.';
}

static size_t ir_find_stmt_split(const uint8_t *data, size_t start, size_t limit) {
    size_t scan_end = start + 2048;
    if (scan_end > limit) scan_end = limit;
    int parens = 0;
    bool in_hex = false;
    size_t first_sub = 0;
    size_t first_nl = 0;
    for (size_t p = start; p < scan_end; p++) {
        uint8_t c = data[p];
        if (parens > 0) {
            if (c == '\\' && p + 1 < scan_end) { p++; continue; }
            if (c == '(') parens++;
            else if (c == ')') parens--;
            continue;
        }
        if (in_hex) {
            if (c == '>') in_hex = false;
            continue;
        }
        if (c == '(') { parens = 1; continue; }
        if (c == '<') {
            if (p + 1 < scan_end && data[p + 1] == '<') { p++; continue; }
            in_hex = true;
            continue;
        }
        if (c == '%') {
            while (p < scan_end && data[p] != '\n' && data[p] != '\r') p++;
            continue;
        }
        if (c == '\n' && first_nl == 0 && p + 1 < limit) first_nl = p + 1;
        if (ir_is_ws(c) && p >= start + 1) {
            uint8_t b1 = data[p - 1];
            /* Never split inside inline image data (BI ... ID <binary> EI) */
            if (b1 == 'I' && p >= 2 && data[p - 2] == 'B' && (p < 3 || ir_is_ws(data[p - 3]))) {
                if (first_sub > 0) return first_sub;
                if (first_nl > 0) return first_nl;
                return p > 2 ? p - 2 : start;
            }
            if ((b1 == 'f' || b1 == 'F' || b1 == 'S' || b1 == 's') &&
                (p < 2 || ir_is_ws(data[p - 2]))) {
                return p + 1;
            }
            if (b1 == '*' && p >= 2 && data[p - 2] == 'f' &&
                (p < 3 || ir_is_ws(data[p - 3]))) {
                return p + 1;
            }
            if (b1 == 'T' && p >= 2 && data[p - 2] == 'E' &&
                (p < 3 || ir_is_ws(data[p - 3]))) {
                return p + 1;
            }
            if (first_sub == 0 &&
                ((b1 == 'h' && (p < 2 || ir_is_ws(data[p - 2]))) ||
                 (b1 == 'e' && p >= 2 && data[p - 2] == 'r' && (p < 3 || ir_is_ws(data[p - 3])))) &&
                ir_next_is_num(data, p + 1, limit)) {
                first_sub = p + 1;
            }
        }
    }
    if (first_sub > 0) return first_sub;
    if (first_nl > 0) return first_nl;
    size_t p = start;
    while (p < limit && data[p] != '\n') p++;
    if (p < limit) p++;
    return p;
}

typedef struct ir_wave_item {
    bool is_slice;
    int slice_idx;
    const uint8_t *ptr;
    size_t len;
    const pgb_text *text;
    size_t text_off;
} ir_wave_item;

static size_t ir_find_stmt_end(const uint8_t *data, size_t len) {
    if (len < 4) return 0;
    size_t lim = (len > 4096) ? (len - 4096) : 0;
    for (size_t cut = len - 1; cut > lim + 2; cut--) {
        if (ir_is_ws(data[cut])) {
            uint8_t b1 = data[cut - 1];
            if (((b1 == 'f' || b1 == 'F' || b1 == 'S' || b1 == 's') && ir_is_ws(data[cut - 2])) ||
                (b1 == '*' && data[cut - 2] == 'f' && cut > 2 && ir_is_ws(data[cut - 3])) ||
                (b1 == 'T' && data[cut - 2] == 'E' && cut > 2 && ir_is_ws(data[cut - 3]))) {
                return cut + 1;
            }
        }
    }
    for (size_t cut = len - 1; cut > lim + 2; cut--) {
        if (ir_is_ws(data[cut])) {
            uint8_t b1 = data[cut - 1];
            if (((b1 == 'h' && ir_is_ws(data[cut - 2])) ||
                 (b1 == 'e' && data[cut - 2] == 'r' && cut > 2 && ir_is_ws(data[cut - 3]))) &&
                ir_next_is_num(data, cut + 1, len)) {
                return cut + 1;
            }
        }
    }
    size_t cut = len - 1;
    while (cut > lim && data[cut] != '\n' && data[cut] != '\r') cut--;
    if (data[cut] == '\n' || data[cut] == '\r') return cut + 1;
    return 0;
}

static void exec_content_parallel_wave(render_ctx *rc, const uint8_t *const *bufs,
                                       const size_t *lens, int n_bufs);

/* Points and subpaths the slices of a wave still owe to the current path: their place is reserved in stream order and the copy,
 * which is most of the cost in a path of millions of points, is shared out among the cores */
typedef struct ir_owed {
    int n;
    size_t pts;
    pgb_pt *base;
    pgb_subpath *subs;
    struct { const pgb_pt *src; size_t dst, cnt; const pgb_subpath *subs; size_t dst_subs, cnt_subs; } c[64];
    /* And the dots that go one after another with nothing painted between them */
    int n_runs;
    size_t dots;
    uint32_t rows; /* for each task */
    pgb_surface *surf;
    struct { const ir_dot *d; size_t n; } runs[64];
} ir_owed;

/* The dots that fall on some rows; each pixel gets its own in stream order */
static void ir_dots_task(int idx, int wid, void *v) {
    (void)wid;
    const ir_owed *o = (const ir_owed *)v;
    const uint32_t rows = o->rows, y0 = (uint32_t)idx * rows;
    for (int k = 0; k < o->n_runs; k++) {
        const ir_dot *const d = o->runs[k].d;
        for (size_t di = 0; di < o->runs[k].n; di++) {
            if ((uint32_t)d[di].iy - y0 >= rows) continue;
            paint_dot(o->surf, d[di].ix, d[di].iy, d[di].sr, d[di].sg, d[di].sb, d[di].sa);
        }
    }
}

static void ir_dots_pay(render_ctx *rc, ir_owed *o) {
    if (o->n_runs == 0) return;
    pgb_surface_begin_u8_write(rc->surf);
    o->surf = rc->surf;
    /* A task looks at all the dots to find its own: worth it with a good many dots, and in few tasks */
    const int bands = o->dots >= 16384u ? PGB_MAX(1, PGB_MIN(rc->nthreads, 8)) : 1;
    o->rows = (uint32_t)((o->surf->h + bands - 1) / bands);
    if (bands > 1) pgb_parallel_for(bands, rc->nthreads, ir_dots_task, o);
    else ir_dots_task(0, 0, o);
    o->n_runs = 0;
    o->dots = 0;
}

static void ir_owed_task(int idx, int wid, void *v) {
    (void)wid;
    const ir_owed *o = (const ir_owed *)v;
    memcpy(o->base + o->c[idx].dst, o->c[idx].src, o->c[idx].cnt * sizeof(pgb_pt));
    const pgb_subpath *const from = o->c[idx].subs;
    pgb_subpath *const to = o->subs + o->c[idx].dst_subs;
    for (size_t i = 0; i < o->c[idx].cnt_subs; i++) {
        to[i] = from[i];
        to[i].start += (uint32_t)o->c[idx].dst;
    }
}

static void ir_owed_pay(render_ctx *rc, ir_owed *o) {
    ir_dots_pay(rc, o);
    if (o->n == 0) return;
    o->base = rc->path.pts;
    o->subs = rc->path.subs;
    pgb_parallel_for(o->n, o->pts >= 32768u ? rc->nthreads : 1, ir_owed_task, o);
    o->n = 0;
    o->pts = 0;
}

/* Whether what a slice was reduced to is still right with the state its turn finds */
static bool slice_fits(const render_ctx *rc, const ir_wave_ctx *w, const ir_slice *sl) {
    const gs_state *g = &rc->stk[rc->sp];
    const bool slice_lt_ok = pgb_clip_lt_takes_disks(rc->lt);
    bool slice_clip_ok = (!rc->surf->clip && !w->has_rect_clip && !w->has_mask_clip) ||
                         (rc->surf->clip && w->has_mask_clip && !g->clip_is_rect) ||
                         (rc->surf->clip && w->has_rect_clip && g->clip_is_rect &&
                          g->clip_x0 == w->clip_x0 && g->clip_y0 == w->clip_y0 &&
                          g->clip_x1 == w->clip_x1 && g->clip_y1 == w->clip_y1);
    bool dot_state_ok = (!sl->used_stroke_cap || g->line_cap == w->stroke_cap) &&
                        (!sl->asked_pen || pen_is_fine(g, 1.0 / g->ctm_scale, w->W, w->H) == w->pen_could) &&
                        (!sl->asked_first_lw || g->lw == w->init_lw) &&
                        ((!sl->has_dots) ||
                         (g->dash_len == 0 && g->line_cap == 1 && g->CA >= 0.999f &&
                          (sl->dot_has_own_lw || g->lw == w->init_lw) &&
                          (sl->dot_has_own_rgb ||
                           (g->sr == w->init_sr && g->sg == w->init_sg && g->sb == w->init_sb))));
    return rc->bi_len == 0 && rc->tail_len == 0 && !rc->in_comment && !rc->in_text && !rc->in_array &&
                  !rc->clip_pending && slice_lt_ok && slice_clip_ok && dot_state_ok &&
                  rc->oc_hidden_depth == 0 && !g->smask &&
                  g->bm == PGB_BM_NORMAL && g->ca >= 0.999f && !g->fill_is_pat && !g->stroke_is_pat &&
                  g->text_render_mode < 4 &&
                  ir_lookup_cs_id(w->cs_names, w->n_cs, g->fill_cs_name) >= 0 &&
                  ir_lookup_cs_id(w->cs_names, w->n_cs, g->stroke_cs_name) >= 0 &&
                  (!sl->read_inherited_fcs || ir_lookup_cs_id(w->cs_names, w->n_cs, g->fill_cs_name) == w->init_fcs_id) &&
                  (!sl->read_inherited_scs || ir_lookup_cs_id(w->cs_names, w->n_cs, g->stroke_cs_name) == w->init_scs_id) &&
                  memcmp(&g->ctm, &w->ctm, sizeof(pgb_mat)) == 0 &&
                  (!sl->has_disk_clip || (!rc->surf->clip && rc->lt != NULL &&
                                          (!pgb_clip_lt_is_active(rc->lt) || rc->sp <= rc->lt_base_sp))) &&
                  (!sl->read_inherited_frgb ||
                   (g->fr == w->init_fr && g->fg == w->init_fg && g->fb == w->init_fb)) &&
                  (!sl->needs_empty_path_at_entry || rc->path.subs_len == 0) &&
                  (!sl->has_cont || (rc->path.has_cur && !rc->path.ended && rc->path.subs_len > 0));
}

/* A slice that is not going to be used leaves its dots clean for the next one */
static void slice_drop_dots(const ir_slice *sl, int W, int H) {
    if (!sl->has_dots || !sl->dot_mask) return;
    const int y0 = PGB_MAX(sl->dot_y0, 0), y1 = PGB_MIN(sl->dot_y1, H);
    if (y0 < y1) memset(sl->dot_mask + (size_t)y0 * (size_t)W, 0, (size_t)(y1 - y0) * (size_t)W * sizeof(uint16_t));
}

/* Runs text that follows on as a wave of its own, split again with the state there is now */
static void exec_as_new_wave(render_ctx *rc, const uint8_t *const *bufs, const size_t *lens, int n) {
    struct ir_slice *pool = rc->ir_pool;
    uint8_t *bridges = rc->ir_bridges;
    rc->ir_pool = NULL;
    rc->ir_bridges = NULL;
    rc->wave_depth++;
    exec_content_parallel_wave(rc, bufs, lens, n);
    rc->wave_depth--;
    free_ir_pool(rc);
    rc->ir_pool = pool;
    rc->ir_bridges = bridges;
}

/* Resolves a small byte range of an unresolved pgb_text on demand and executes it serially */
static void exec_text_range(render_ctx *rc, const pgb_text *t, size_t off, size_t len, bool is_text_block) {
    if (len == 0) return;
    if (!t->sym) {
        exec_content_bytes(rc, t->at + off, len, is_text_block);
        return;
    }
    if (len <= 4096u) {
        uint8_t tmp[4096];
        pgb_text_read(t, off, off + len, tmp);
        exec_content_bytes(rc, tmp, len, is_text_block);
        return;
    }
    uint8_t *tmp = (uint8_t *)malloc(len);
    if (!tmp) return;
    pgb_text_read(t, off, off + len, tmp);
    exec_content_bytes(rc, tmp, len, is_text_block);
    free(tmp);
}

typedef struct ahead_fb_job { const pgb_text *t; size_t from, to; uint8_t *dst; } ahead_fb_job;
static void ahead_fb_resolve_task(int idx, int wid, void *v) {
    (void)wid;
    const ahead_fb_job *j = (const ahead_fb_job *)v + idx;
    pgb_text_read(j->t, j->from, j->to, j->dst);
}

/* The items of a wave from the first that no longer fits on, and the end of statement it was to keep. False if it is
 * too little or too scattered to be worth it, and nothing was done */
static bool replan_wave(render_ctx *rc, const ir_wave_item *items, int n, const uint8_t *carry, size_t carry_len) {
    enum { MOST = 64 };
    const uint8_t *seg[MOST];
    const pgb_text *seg_t[MOST];
    size_t seg_off[MOST], len[MOST], total = 0;
    int m = 0;
    if (rc->wave_depth >= 6) return false;
    for (int i = 0; i <= n; i++) {
        const uint8_t *p = i < n ? items[i].ptr : carry;
        const pgb_text *t = i < n ? items[i].text : NULL;
        const size_t toff = i < n ? items[i].text_off : 0;
        const size_t l = i < n ? items[i].len : carry_len;
        if (l == 0) continue;
        total += l;
        if (m > 0) {
            if (!t && !seg_t[m - 1] && seg[m - 1] + len[m - 1] == p) { len[m - 1] += l; continue; }
            if (t && seg_t[m - 1] == t && seg_off[m - 1] + len[m - 1] == toff) { len[m - 1] += l; continue; }
        }
        if (m == MOST) return false;
        seg[m] = p;
        seg_t[m] = t;
        seg_off[m] = toff;
        len[m++] = l;
    }
    if (total < 393216u) return false;
    uint8_t *owned[MOST];
    memset(owned, 0, sizeof(owned));
    ahead_fb_job jobs[MOST];
    int n_jobs = 0;
    for (int i = 0; i < m; i++) {
        if (!seg[i] && seg_t[i]) {
            owned[i] = (uint8_t *)malloc(len[i]);
            if (!owned[i]) {
                for (int j = 0; j < i; j++) free(owned[j]);
                return false;
            }
            seg[i] = owned[i];
            jobs[n_jobs++] = (ahead_fb_job){ seg_t[i], seg_off[i], seg_off[i] + len[i], owned[i] };
        }
    }
    if (n_jobs > 0) pgb_parallel_for(n_jobs, rc->nthreads, ahead_fb_resolve_task, jobs);
    exec_as_new_wave(rc, seg, len, m);
    for (int i = 0; i < m; i++) free(owned[i]);
    return true;
}

/* The rest of a slice that met something only the serial path does, `stop` bytes in: run up to there one by one, and
 * split again among the cores what follows, now with the state it left */
static void replay_slice_rest(render_ctx *rc, const uint8_t *p, size_t len, size_t stop) {
    bool inline_image = rc->bi_len > 0 || (stop >= 2 && stop <= len && p[stop - 2] == 'B' && p[stop - 1] == 'I'); /* binary data */
    if (!inline_image && rc->wave_depth < 6 && rc->tail_len == 0 && stop < len && len - stop >= 393216u) {
        size_t cut = ir_find_stmt_split(p, stop, len);
        if (cut < len) {
            exec_content_bytes(rc, p, cut, false);
            p += cut;
            len -= cut;
            exec_as_new_wave(rc, &p, &len, 1);
            return;
        }
    }
    exec_content_bytes(rc, p, len, false);
}

enum { HALFWAY_MOST = 65536 };

/* Whether slices can be reduced with the state there is, whatever object or token it is in the middle of */
static bool wave_state_is_plain(render_ctx *rc) {
    const gs_state *g = &rc->stk[rc->sp];
    ir_collect_cs(rc);
    return !rc->grp && rc->bi_len == 0 && pgb_clip_lt_takes_disks(rc->lt) && rc->oc_hidden_depth == 0 &&
           !g->smask && g->bm == PGB_BM_NORMAL && g->ca >= 0.999f && !g->fill_is_pat &&
           !g->stroke_is_pat && g->text_render_mode < 4 &&
           ir_lookup_cs_id(rc->ir_cs_names, rc->ir_n_cs, g->fill_cs_name) >= 0 &&
           ir_lookup_cs_id(rc->ir_cs_names, rc->ir_n_cs, g->stroke_cs_name) >= 0;
}

/* The state, for the slices of a wave. `tab` is where to have the shapes of the dots of its line width, or NULL to do without */
static void wave_ctx_of(render_ctx *rc, ir_wave_ctx *w, ir_slice *slices, speck_tab **tab) {
    const gs_state *g0 = &rc->stk[rc->sp];
    double wpx0 = g0->lw * g0->ctm_scale;
    if (wpx0 <= 0.0) wpx0 = PGB_THINNEST_PX;
    /* The names of certified neutral ExtGStates, which the slices leave out */
    collect_neutral_gs_from_resources(rc);
    ir_collect_cs(rc);
    memset(w, 0, sizeof(*w));
    w->slices = slices;
    w->ctm = g0->ctm;
    w->def = def_spaces(rc);
    w->cs_names = rc->ir_cs_names;
    w->cs_objs = rc->ir_cs_objs;
    w->n_cs = rc->ir_n_cs;
    w->init_fcs_id = ir_lookup_cs_id(rc->ir_cs_names, rc->ir_n_cs, g0->fill_cs_name);
    w->init_scs_id = ir_lookup_cs_id(rc->ir_cs_names, rc->ir_n_cs, g0->stroke_cs_name);
    if (w->init_fcs_id < 0) w->init_fcs_id = IR_CS_DEVRGB;
    if (w->init_scs_id < 0) w->init_scs_id = IR_CS_DEVRGB;
    w->keep_tiny = resources_have_type3(rc) || g0->text_render_mode >= 4;
    w->tz = g0->tz;
    w->ctm_scale = g0->ctm_scale;
    w->ctm_scale2 = text_scale2(pgb_mat_ident(), g0->ctm, g0->tz);
    w->flat_tol_u = straight_tol_of(g0);
    w->ma = (float)g0->ctm.a; w->mb = (float)g0->ctm.b;
    w->mc = (float)g0->ctm.c; w->md = (float)g0->ctm.d;
    w->me = (float)g0->ctm.e; w->mf = (float)g0->ctm.f;
    w->W = rc->surf->w; w->H = rc->surf->h;
    w->init_fr = g0->fr; w->init_fg = g0->fg; w->init_fb = g0->fb;
    w->init_lw = g0->lw;
    w->init_sr = g0->sr; w->init_sg = g0->sg; w->init_sb = g0->sb;
    w->stroke_cap = g0->line_cap;
    w->dot_radius = (float)(0.5 * wpx0);
    w->allow_disk_clip = (!rc->surf->clip && rc->lt != NULL &&
                            (!pgb_clip_lt_is_active(rc->lt) || rc->sp <= rc->lt_base_sp) &&
                            (pgb_clip_lt_is_active(rc->lt) || (int64_t)rc->surf->w * (int64_t)rc->surf->h <= 4194304));
    w->allow_full_fill = (!rc->surf->clip);
    w->stroke_dot_ok = (g0->dash_len == 0 && g0->CA >= 0.999f && wpx0 <= 8.0 &&
                          (int64_t)rc->surf->w * (int64_t)rc->surf->h <= PLANE_MOST_PX);
    w->pen_could = pen_is_fine(g0, 1.0 / g0->ctm_scale, rc->surf->w, rc->surf->h);
    const bool fine0 = pen_is_fine(g0, g0->lw, rc->surf->w, rc->surf->h);
    if (tab && fine0 && speck_tab_for(tab, 0.5 * g0->lw * g0->ctm_scale)) {
        if (!(*tab)->whole) pgb_parallel_for(SPECK_AT, rc->nthreads, speck_tab_row, *tab);
        (*tab)->whole = true;
        w->speck_tab = *tab;
    }
    w->has_rect_clip = (rc->surf->clip != NULL && g0->clip_is_rect);
    w->has_mask_clip = (rc->surf->clip != NULL && !g0->clip_is_rect);
    w->clip_x0 = g0->clip_x0; w->clip_y0 = g0->clip_y0;
    w->clip_x1 = g0->clip_x1; w->clip_y1 = g0->clip_y1;
    w->n_neutral_gs = rc->n_neutral_gs;
    for (int gi = 0; gi < rc->n_neutral_gs; gi++) {
        memcpy(w->neutral_gs[gi], rc->neutral_gs[gi], 32);
    }
    w->most_slices = w->stroke_dot_ok && w->stroke_cap == 1 && !fine0 && rc->surf->clip != NULL ? PGB_MIN(rc->nthreads, 16) : IR_MAX_SLICES;
}

static void slice_reset(ir_slice *sl, int H) {
    sl->ops_len = 0; sl->dots_len = 0; sl->pts_len = 0; sl->subs_len = 0;
    sl->has_dots = false; sl->dot_has_own_rgb = false; sl->dot_has_own_lw = false;
    sl->used_stroke_cap = false; sl->dot_y0 = H; sl->dot_y1 = 0;
    sl->has_end_cur = false; sl->ok = false;
    sl->read_inherited_frgb = false; sl->read_inherited_fcs = false; sl->read_inherited_scs = false;
    sl->needs_empty_path_at_entry = false;
    sl->has_cont = false; sl->has_disk_clip = false;
    sl->specks_len = 0; sl->specks_open = sl->asked_pen = sl->asked_first_lw = false;
}

/* Commits the items of a wave, slices and the bits of text between them, in stream order, and keeps `carry`, which is only the
 * start of a statement. False if the state was not the one that the slices were reduced with, and they had to be done again */
static bool wave_commit(render_ctx *rc, const ir_wave_ctx *w, const ir_wave_item *items, int n_items, const uint8_t *carry, size_t carry_len) {
    const int n_slices = w->n_slices;
    int W = rc->surf->w, H = rc->surf->h;
    size_t retained_pool_bytes = 0;
    const size_t k_max_pool_bytes = 6u * 1024u * 1024u;
    ir_owed owed;
    owed.n = owed.n_runs = 0;
    owed.pts = owed.dots = 0;
    /* Room at once for all that these slices may add to the current path: growing copies what is there */
    size_t more_pts = 0, more_subs = 0, most_pts = 0, most_subs = 0;
    for (int k = 0; k < n_slices; k++) {
        const ir_slice *const sl = &w->slices[k];
        for (size_t i = 0; sl->ok && i < sl->ops_len; i++) {
            const ir_op *const op = &sl->ops[i];
            if (op->kind == IR_FILL || op->kind == IR_STROKE) {
                more_pts = more_subs = 0;
            } else if (op->kind == IR_PATH_APPEND || op->kind == IR_PATH_CONT) {
                most_pts = PGB_MAX(most_pts, more_pts += op->u.path.pt_cnt);
                if (op->kind == IR_PATH_APPEND) most_subs = PGB_MAX(most_subs, more_subs += op->u.path.sub_cnt);
            }
        }
    }
    /* A path that comes to this may go on for many waves. What is not used never gets to be memory */
    enum { AMPLE = 8, AMPLE_MOST = 8 * 1024 * 1024 };
    if (most_pts > 65536u && rc->path.pts_len + most_pts > rc->path.pts_cap) {
        const size_t need = rc->path.pts_len + most_pts;
        pgb_path_grow_pts(&rc->path, PGB_MIN(need * AMPLE, need + AMPLE_MOST));
        if (need > rc->path.pts_cap) pgb_path_grow_pts(&rc->path, need);
    }
    if (most_subs > 16384u && rc->path.subs_len + most_subs > rc->path.subs_cap) {
        const size_t need = rc->path.subs_len + most_subs;
        pgb_path_room_subs(&rc->path, PGB_MIN(need * AMPLE, need + AMPLE_MOST / 4));
        pgb_path_room_subs(&rc->path, need);
    }
    for (int ii = 0; ii < n_items; ii++) {
        if (!items[ii].is_slice) {
            ir_owed_pay(rc, &owed);
            if (items[ii].ptr) exec_content_bytes(rc, items[ii].ptr, items[ii].len, false);
            else if (items[ii].text) exec_text_range(rc, items[ii].text, items[ii].text_off, items[ii].len, false);
            continue;
        }
        int k = items[ii].slice_idx;
        ir_slice *sl = &w->slices[k];
        const bool fits = slice_fits(rc, w, sl);
        if (!fits && sl->ok) {
            /* The slices were reduced with a state that is gone: so will be the ones after */
            ir_owed_pay(rc, &owed);
            for (int j = k; j < n_slices; j++) slice_drop_dots(&w->slices[j], W, H);
            if (replan_wave(rc, items + ii, n_items - ii, carry, carry_len)) return false;
        }
        gs_state *g = &rc->stk[rc->sp];
        if (!fits || !sl->ok) {
            ir_owed_pay(rc, &owed);
            slice_drop_dots(sl, W, H);
            const size_t stop = sl->ok ? items[ii].len : sl->stop_off;
            if (items[ii].ptr) {
                replay_slice_rest(rc, items[ii].ptr, items[ii].len, stop);
            } else if (items[ii].text) {
                uint8_t *tmp = (uint8_t *)malloc(items[ii].len);
                if (tmp) {
                    pgb_text_read(items[ii].text, items[ii].text_off, items[ii].text_off + items[ii].len, tmp);
                    replay_slice_rest(rc, tmp, items[ii].len, stop);
                    free(tmp);
                }
            }
        } else {
            const bool goes_on = rc->later_goes_on;
            rc->later_goes_on = true;
            for (size_t oi = 0; oi < sl->ops_len; oi++) {
                const ir_op *op = &sl->ops[oi];
                if (op->kind == IR_FILL || op->kind == IR_STROKE || op->kind == IR_PATH_CONT || op->kind == IR_DISK_CLIP)
                    ir_owed_pay(rc, &owed);
                else if (op->kind != IR_DOT_RUN && op->kind != IR_PATH_APPEND && op->kind != IR_SET_FRGB &&
                         op->kind != IR_SET_SRGB && op->kind != IR_SET_LW && op->kind != IR_SET_FONT && op->kind != IR_SET_TL)
                    ir_dots_pay(rc, &owed);
                if (rc->later_waits && op->kind != IR_TEXT_BLOCK && op->kind != IR_STROKE && op->kind != IR_FILL &&
                    op->kind != IR_PATH_CONT && op->kind != IR_PATH_APPEND && op->kind != IR_SET_FRGB && op->kind != IR_SET_SRGB &&
                    op->kind != IR_SET_LW && op->kind != IR_SET_FONT && op->kind != IR_SET_TL) later_settle(rc);
                switch (op->kind) {
                case IR_DOT_RUN: {
                    if (PGB_UNLIKELY(pgb_clip_lt_is_active(rc->lt))) materialize_lt_if_active(rc, true);
                    if (PGB_UNLIKELY(rc->stroke_len > 0 || rc->dot_active)) flush_stroke_batch(rc);
                    if (PGB_UNLIKELY(rc->bg_pending)) ensure_bg_cleared(rc);
                    if (owed.n_runs == (int)(sizeof(owed.runs) / sizeof(owed.runs[0]))) ir_dots_pay(rc, &owed);
                    owed.runs[owed.n_runs].d = sl->dots ? sl->dots + op->u.run.start : NULL;
                    owed.runs[owed.n_runs++].n = op->u.run.cnt;
                    owed.dots += op->u.run.cnt;
                    rc->surf_is_uniform = false;
                    break;
                }
                case IR_SPECKS: {
                    if (PGB_UNLIKELY(pgb_clip_lt_is_active(rc->lt))) materialize_lt_if_active(rc, true);
                    if (op->flags ? specks_begin(rc, g->fr, g->fg, g->fb) : specks_begin(rc, g->sr, g->sg, g->sb))
                        specks_add(rc, sl->specks + op->u.run.start, op->u.run.cnt);
                    rc->surf_is_uniform = false;
                    break;
                }
                case IR_DISK_CLIP: {
                    if (PGB_UNLIKELY(rc->stroke_len > 0 || rc->dot_active)) flush_stroke_batch(rc);
                    bool was_active = pgb_clip_lt_is_active(rc->lt);
                    bool use_overlay = !rc->surf_is_uniform || rc->sp > 0;
                    const pgb_disk disk = { op->u.disk.cx, op->u.disk.cy, op->u.disk.r, op->u.disk.slack, op->flags != 0 };
                    if (pgb_clip_lt_add_disk(rc->lt, &disk, use_overlay)) {
                        if (!was_active) rc->lt_base_sp = rc->sp;
                        rc->lt_is_box = rc->lt_has_reach = false;
                    }
                    break;
                }
                case IR_FULL_FILL: {
                    if (PGB_LIKELY(pgb_clip_lt_is_active(rc->lt))) {
                        pgb_clip_lt_paint_full(rc->lt, g->fr, g->fg, g->fb, g->ca, g->bm);
                    } else if (PGB_UNLIKELY(rc->surf->clip != NULL)) { /* the clip of the slice was settled halfway through it */
                        flush_stroke_batch(rc);
                        ensure_bg_cleared(rc);
                        pgb_path all;
                        pgb_path_init(&all);
                        pgb_path_rect(&all, 0.0, 0.0, rc->surf->w, rc->surf->h);
                        paint_fill(rc, &all, pgb_mat_ident(), false);
                        pgb_path_free(&all);
                        rc->surf_is_uniform = false;
                    } else {
                        if (rc->stroke_len > 0 || rc->dot_active) flush_stroke_batch(rc);
                        bg_not_needed(rc);
                        pgb_surface_begin_u8_write(rc->surf);
                        uint8_t px[4] = { pgb_f2u8(g->fr), pgb_f2u8(g->fg), pgb_f2u8(g->fb), 255 };
                        uint32_t v; memcpy(&v, px, 4);
                        size_t npx = (size_t)rc->surf->w * (size_t)rc->surf->h;
                        uint32_t *p32 = (uint32_t *)rc->surf->rgba;
                        for (size_t pi = 0; pi < npx; pi++) p32[pi] = v;
                        rc->surf_is_uniform = false;
                    }
                    break;
                }
                case IR_TEXT_BLOCK: {
                    if (PGB_UNLIKELY(pgb_clip_lt_is_active(rc->lt))) materialize_lt_if_active(rc, true);
                    if (PGB_UNLIKELY(rc->stroke_len > 0 || rc->dot_active)) flush_stroke_batch(rc);
                    if (PGB_UNLIKELY(rc->bg_pending)) ensure_bg_cleared(rc);
                    if (items[ii].ptr) exec_content_bytes(rc, items[ii].ptr + op->u.text.off, op->u.text.len, true);
                    else if (items[ii].text) exec_text_range(rc, items[ii].text, items[ii].text_off + op->u.text.off, op->u.text.len, true);
                    rc->surf_is_uniform = false;
                    break;
                }
                case IR_SET_FONT:
                    if (items[ii].ptr) exec_content_bytes(rc, items[ii].ptr + op->u.text.off, op->u.text.len, true);
                    else if (items[ii].text) exec_text_range(rc, items[ii].text, items[ii].text_off + op->u.text.off, op->u.text.len, true);
                    break;
                case IR_SET_TL:
                    g->tl = op->u.num;
                    break;
                case IR_PATH_CONT: {
                    rc->path.raw_overflow = true;
                    uint32_t cnt = op->u.path.pt_cnt;
                    if (cnt > 0) {
                        if (rc->path.pts_len + cnt > rc->path.pts_cap) {
                            pgb_path_grow_pts(&rc->path, rc->path.pts_len + cnt);
                        }
                        memcpy(rc->path.pts + rc->path.pts_len, sl->pts + op->u.path.pt_start,
                               (size_t)cnt * sizeof(pgb_pt));
                        rc->path.pts_len += cnt;
                        rc->path.subs[rc->path.subs_len - 1].count += cnt;
                        pgb_pt last = sl->pts[op->u.path.pt_start + cnt - 1];
                        rc->path.cur_x = last.x; rc->path.cur_y = last.y;
                    }
                    if (op->flags) pgb_path_close(&rc->path);
                    break;
                }
                case IR_PATH_APPEND: {
                    rc->path.raw_overflow = true;
                    uint32_t pcnt = op->u.path.pt_cnt;
                    uint32_t scnt = op->u.path.sub_cnt;
                    if (rc->path.pts_len + pcnt > rc->path.pts_cap) {
                        pgb_path_grow_pts(&rc->path, rc->path.pts_len + pcnt);
                    }
                    while (rc->path.subs_len + scnt > rc->path.subs_cap) {
                        pgb_path_grow_subs(&rc->path);
                    }
                    uint32_t dst_pbase = (uint32_t)rc->path.pts_len;
                    const pgb_pt *src_p = sl->pts + op->u.path.pt_start;
                    if (op->u.path.bends > 0) pgb_path_add_bends(&rc->path, (const pgb_bend *)(const void *)(src_p + pcnt), op->u.path.bends, dst_pbase);
                    if (owed.n == (int)(sizeof(owed.c) / sizeof(owed.c[0]))) ir_owed_pay(rc, &owed);
                    owed.c[owed.n].src = src_p;
                    owed.c[owed.n].dst = dst_pbase;
                    owed.c[owed.n].cnt = pcnt;
                    owed.c[owed.n].subs = sl->subs + op->u.path.sub_start;
                    owed.c[owed.n].dst_subs = rc->path.subs_len;
                    owed.c[owed.n++].cnt_subs = scnt;
                    owed.pts += pcnt;
                    rc->path.pts_len += pcnt;
                    const pgb_subpath *src_s = sl->subs + op->u.path.sub_start;
                    rc->path.subs_len += scnt;
                    if (scnt > 0) {
                        pgb_subpath ls = src_s[scnt - 1];
                        pgb_pt sp0 = src_p[ls.start];
                        pgb_pt sp1 = src_p[ls.start + ls.count - 1];
                        rc->path.start_x = sp0.x; rc->path.start_y = sp0.y;
                        rc->path.cur_x = ls.closed ? sp0.x : sp1.x;
                        rc->path.cur_y = ls.closed ? sp0.y : sp1.y;
                        rc->path.has_cur = true;
                        rc->path.ended = ls.closed;
                    }
                    break;
                }
                case IR_SET_FRGB:
                    g->fr = op->u.f3.a; g->fg = op->u.f3.b; g->fb = op->u.f3.c;
                    g->fill_is_pat = false;
                    ir_apply_cs_name(w, op->flags, g->fill_cs_name, sizeof(g->fill_cs_name));
                    break;
                case IR_SET_SRGB:
                    g->stroke_is_pat = false;
                    g->sr = op->u.f3.a; g->sg = op->u.f3.b; g->sb = op->u.f3.c;
                    ir_apply_cs_name(w, op->flags, g->stroke_cs_name, sizeof(g->stroke_cs_name));
                    break;
                case IR_SET_LW:
                    g->lw = op->u.num;
                    break;
                case IR_FILL: {
                    if (PGB_UNLIKELY(pgb_clip_lt_is_active(rc->lt))) {
                        if (rc->stroke_len == 0 && !rc->dot_active &&
                            pgb_clip_lt_paint(rc->lt, &rc->path, g->ctm, g->fr, g->fg, g->fb, g->ca, g->bm)) {
                            pgb_path_reset(&rc->path);
                            break;
                        }
                        materialize_lt_if_active(rc, true);
                    }
                    if (try_fill_speck(rc, g)) {
                        rc->surf_is_uniform = false;
                        pgb_path_reset(&rc->path);
                        break;
                    }
                    if (rc->stroke_len > 0 || rc->dot_active) {
                        if (PGB_UNLIKELY(rc->stroke_len > 0 && rc->stroke_batch[0].is_micro_dash)) {
                            pgb_path_ensure_flat(&rc->path);
                            flush_stroke_batch_for_path(rc, &rc->path, g->ctm, 2.0);
                        } else {
                            flush_stroke_batch(rc);
                        }
                    }
                    if (!op->flags && try_fast_subpixel_fill(rc, g)) { /* a slice that starts halfway through a path leaves them here */
                        rc->surf_is_uniform = false;
                        pgb_path_reset(&rc->path);
                        break;
                    }
                    if (rc->bg_pending) {
                        if (!rc->surf->clip && path_covers_full_surface_opaque_rect(&rc->path, g->ctm, rc->surf->w, rc->surf->h)) {
                            bg_not_needed(rc);
                        } else {
                            ensure_bg_for_later(rc);
                        }
                    }
                    paint_fill(rc, &rc->path, g->ctm, op->flags != 0);
                    rc->surf_is_uniform = false;
                    pgb_path_reset(&rc->path);
                    break;
                }
                case IR_STROKE: {
                    end_path(rc, PGB_END_S);
                    break;
                }
                }
            }
            rc->later_goes_on = goes_on;
            if (sl->has_dots || !goes_on) later_settle(rc);
            /* Merge per-slice zero-length round-cap dot mask AFTER any preceding IR_SET_SRGB/LW! */
            if (sl->has_dots && sl->dot_mask && sl->dot_y0 < sl->dot_y1) {
                ir_dots_pay(rc, &owed);
                if (rc->stroke_len > 0) flush_stroke_batch(rc);
                uint8_t cr = pgb_f2u8(g->sr), cg = pgb_f2u8(g->sg), cb = pgb_f2u8(g->sb);
                if (rc->dot_active && (rc->dot_specks || rc->dot_r != cr || rc->dot_g != cg || rc->dot_b != cb)) {
                    flush_dot_batch(rc);
                }
                if (!rc->dot_mask) {
                    rc->dot_mask = (uint16_t *)calloc((size_t)W * (size_t)H, sizeof(uint16_t));
                    rc->dot_y0 = H; rc->dot_y1 = 0;
                }
                if (rc->dot_mask) {
                    int cy0 = sl->dot_y0 < 0 ? 0 : sl->dot_y0;
                    int cy1 = sl->dot_y1 > H ? H : sl->dot_y1;
                    if (cy0 < cy1) {
                        rc->dot_active = true;
                        rc->dot_r = cr; rc->dot_g = cg; rc->dot_b = cb;
                        rc->dot_x0 = 0; rc->dot_x1 = W;
                        if (cy0 < rc->dot_y0) rc->dot_y0 = cy0;
                        if (cy1 > rc->dot_y1) rc->dot_y1 = cy1;
                        size_t off = (size_t)cy0 * (size_t)W;
                        size_t cnt = (size_t)(cy1 - cy0) * (size_t)W;
                        uint16_t *dst_m = rc->dot_mask + off;
                        uint16_t *src_m = sl->dot_mask + off;
                        size_t j = 0;
#if PGB_ARM64
                        uint16x8_t vz = vdupq_n_u16(0);
                        for (; j + 8 <= cnt; j += 8) {
                            uint16x8_t sv = vld1q_u16(src_m + j);
                            uint16x8_t dv = vld1q_u16(dst_m + j);
                            vst1q_u16(dst_m + j, vorrq_u16(dv, sv));
                            vst1q_u16(src_m + j, vz);
                        }
#endif
                        for (; j < cnt; j++) { dst_m[j] |= src_m[j]; src_m[j] = 0; }
                    }
                }
            }
            if (sl->done_len < items[ii].len) {
                ir_owed_pay(rc, &owed);
                size_t done = sl->done_len;
                if (items[ii].ptr) {
                    replay_slice_rest(rc, items[ii].ptr + done, items[ii].len - done, sl->stop_off - done);
                } else if (items[ii].text) {
                    size_t rem = items[ii].len - done;
                    uint8_t *tmp = (uint8_t *)malloc(rem);
                    if (tmp) {
                        pgb_text_read(items[ii].text, items[ii].text_off + done, items[ii].text_off + items[ii].len, tmp);
                        replay_slice_rest(rc, tmp, rem, sl->stop_off - done);
                        free(tmp);
                    }
                }
            }
        }
    }
    ir_owed_pay(rc, &owed);
    for (int k = 0; k < n_slices; k++) {
        ir_slice *sl = &w->slices[k];
        /* Reuse wave buffers within a strict <= 12 MB total pool cap (zero per-wave realloc thrashing!) */
        size_t sl_bytes = sl->pts_cap * sizeof(pgb_pt) + sl->subs_cap * sizeof(pgb_subpath) +
                          sl->ops_cap * sizeof(ir_op) + sl->dots_cap * sizeof(ir_dot) + sl->specks_cap * sizeof(speck);
        if (retained_pool_bytes + sl_bytes > k_max_pool_bytes) {
            if (sl->pts_cap > 65536)  { free(sl->pts);  sl->pts  = NULL; sl->pts_cap  = 0; }
            if (sl->subs_cap > 16384) { free(sl->subs); sl->subs = NULL; sl->subs_cap = 0; }
            if (sl->ops_cap > 16384)  { free(sl->ops);  sl->ops  = NULL; sl->ops_cap  = 0; }
            if (sl->specks_cap > 32768) { free(sl->specks); sl->specks = NULL; sl->specks_cap = 0; }
            if (sl->dots_cap > 65536) { free(sl->dots); sl->dots = NULL; sl->dots_cap = 0; }
            sl_bytes = sl->pts_cap * sizeof(pgb_pt) + sl->subs_cap * sizeof(pgb_subpath) +
                       sl->ops_cap * sizeof(ir_op) + sl->dots_cap * sizeof(ir_dot) + sl->specks_cap * sizeof(speck);
        }
        retained_pool_bytes += sl_bytes;
    }

    /* 5. Store final trailing partial statement into rc->tail (or flush if rc->tail already has data) */
    if (carry_len > 0) {
        if (rc->tail_len == 0 && !rc->in_comment && rc->bi_len == 0) {
            tail_put(rc, carry, carry_len);
        } else {
            exec_content_bytes(rc, carry, carry_len, false);
        }
    }
    return true;
}

static void exec_content_parallel_wave(render_ctx *rc, const uint8_t *const *bufs,
                                       const size_t *lens, int n_bufs) {
    size_t total_len = 0;
    for (int i = 0; i < n_bufs; i++) total_len += lens[i];
    if (total_len < 131072 || rc->nthreads <= 1) {
        for (int i = 0; i < n_bufs; i++) {
            if (lens[i] > 0) exec_content_bytes(rc, bufs[i], lens[i], false);
        }
        return;
    }

    const uint8_t *seg_p[64];
    size_t seg_l[64];
    int m = 0;
    for (int i = 0; i < n_bufs && m < 64; i++) {
        if (lens[i] > 0) { seg_p[m] = bufs[i]; seg_l[m] = lens[i]; m++; }
    }
    if (m == 0) return;

    int s0 = 0;
    /* Until a lone rectangular clip is settled, one statement after another: how many threads there are must not show */
    while (rc->lt_is_box && pgb_clip_lt_is_active(rc->lt) && s0 < m && seg_l[s0] > 16384) {
        const size_t take = PGB_MIN(ir_find_stmt_split(seg_p[s0], 4096, 8192), (size_t)8192);
        exec_content_bytes(rc, seg_p[s0], take, false);
        seg_p[s0] += take;
        seg_l[s0] -= take;
    }

    /* 1. What the previous wave left halfway, up to the end of a statement, of a text object or of an array */
    size_t halfway = 0;
    for (int tries = 0; s0 < m; tries++) {
        const bool token = rc->tail_len > 0 || rc->in_comment, object = rc->in_text || rc->in_array || rc->clip_pending;
        if ((!token && !object) || (token && tries >= 16) || halfway >= HALFWAY_MOST) break;
        size_t take;
        if (rc->in_comment) { /* what is kept from before it waits */
            take = comment_rest(rc, seg_p[s0], seg_l[s0]);
        } else {
            const size_t lim = PGB_MIN(seg_l[s0], (size_t)3072);
            take = PGB_MIN(ir_find_stmt_split(seg_p[s0], 0, lim), lim);
            if (take == 0) break; /* an inline image comes first */
            exec_content_bytes(rc, seg_p[s0], take, false);
        }
        halfway += take;
        seg_p[s0] += take;
        seg_l[s0] -= take;
        if (seg_l[s0] == 0) s0++;
    }

    size_t rem_total = 0;
    for (int i = s0; i < m; i++) rem_total += seg_l[i];
    if (rc->tail_len > 0 || rc->in_comment || rem_total < 131072 || rc->in_text || rc->in_array || rc->clip_pending ||
        !wave_state_is_plain(rc)) {
        pgb_async_go(rc->spare);
        for (int i = s0; i < m; i++) {
            if (seg_l[i] > 0) exec_content_bytes(rc, seg_p[i], seg_l[i], false);
        }
        return;
    }

    if (!rc->ir_pool) {
        rc->ir_pool = (ir_slice *)calloc(IR_MAX_SLICES, sizeof(ir_slice));
        if (!rc->ir_pool) {
            for (int i = s0; i < m; i++) exec_content_bytes(rc, seg_p[i], seg_l[i], false);
            return;
        }
    }
    if (!rc->ir_bridges) {
        rc->ir_bridges = (uint8_t *)malloc((size_t)IR_MAX_BRIDGES * IR_BRIDGE_SZ);
        if (!rc->ir_bridges) {
            for (int i = s0; i < m; i++) exec_content_bytes(rc, seg_p[i], seg_l[i], false);
            return;
        }
    }

    /* 2. Partition all wave segments into statement-aligned parallel slices + tiny bridges (ZERO big copy!) */
    ir_wave_ctx wctx;
    wave_ctx_of(rc, &wctx, rc->ir_pool, &rc->speck_tab);

    int all_cpus = pgb_num_all_cpus();
    /* The slow cores help only if there is nothing else to do meanwhile: the slice that ends last holds up the rest */
    bool use_all_cpus = (rem_total >= 524288u && all_cpus > rc->nthreads && !rc->spare);
    int eff_threads = use_all_cpus ? all_cpus : rc->nthreads;
    const int max_sl = PGB_MIN(wctx.most_slices, IR_WAVE_SLICES);
    int K_target = eff_threads * 2;
    if (K_target < 4) K_target = 4;
    if (K_target > IR_WAVE_SLICES) K_target = IR_WAVE_SLICES;
    if (K_target > max_sl) K_target = max_sl;
    size_t target_slice = rem_total / (size_t)K_target;
    if (target_slice < 196608u) target_slice = 196608u;

    ir_wave_item items[192];
    int n_items = 0;
    int n_slices = 0;
    int n_bridges = 0;
    uint8_t carry[4096];
    size_t carry_len = 0;
    bool plan_ok = true;

    for (int i = s0; i < m; i++) {
        const uint8_t *p = seg_p[i];
        size_t l = seg_l[i];
        if (carry_len > 0) {
            size_t lim = l < 3072 ? l : 3072;
            size_t take = ir_find_stmt_split(p, 0, lim);
            if (take > lim) take = lim;
            if (take == 0 && carry_len + l <= sizeof(carry)) {
                memcpy(carry + carry_len, p, l);
                carry_len += l;
                continue;
            }
            if (take > 0 && carry_len + take <= IR_BRIDGE_SZ && n_bridges < IR_MAX_BRIDGES && n_items < 192) {
                uint8_t *b = rc->ir_bridges + (size_t)n_bridges * IR_BRIDGE_SZ;
                n_bridges++;
                memcpy(b, carry, carry_len);
                memcpy(b + carry_len, p, take);
                items[n_items++] = (ir_wave_item){ false, 0, b, carry_len + take, NULL, 0 };
                carry_len = 0;
                p += take;
                l -= take;
                if (l == 0) continue;
            } else if (n_bridges < IR_MAX_BRIDGES && n_items + 2 <= 192) {
                uint8_t *b = rc->ir_bridges + (size_t)n_bridges * IR_BRIDGE_SZ;
                n_bridges++;
                memcpy(b, carry, carry_len);
                items[n_items++] = (ir_wave_item){ false, 0, b, carry_len, NULL, 0 };
                carry_len = 0;
                items[n_items++] = (ir_wave_item){ false, 0, p, l, NULL, 0 };
                continue;
            } else {
                plan_ok = false;
                break;
            }
        }

        if (l < 65536u || n_slices >= max_sl) {
            if (n_items >= 192) { plan_ok = false; break; }
            size_t sbody = (i + 1 < m) ? ir_find_stmt_end(p, l) : 0;
            if (sbody > 0 && (l - sbody) <= sizeof(carry)) {
                items[n_items++] = (ir_wave_item){ false, 0, p, sbody, NULL, 0 };
                if (l > sbody) {
                    memcpy(carry, p + sbody, l - sbody);
                    carry_len = l - sbody;
                }
            } else {
                items[n_items++] = (ir_wave_item){ false, 0, p, l, NULL, 0 };
            }
            continue;
        }

        size_t body_len = ir_find_stmt_end(p, l);
        size_t tail_l = (body_len > 0) ? (l - body_len) : l;
        if (body_len < 32768u || tail_l > sizeof(carry)) {
            if (n_items >= 192) { plan_ok = false; break; }
            items[n_items++] = (ir_wave_item){ false, 0, p, l, NULL, 0 };
            continue;
        }

        /* Subdivide body_len into sub-slices targeting target_slice bytes each */
        int rem_slots = max_sl - n_slices;
        int ns = (int)((body_len + target_slice / 2u) / target_slice);
        if (ns < 1) ns = 1;
        if (ns > rem_slots) ns = rem_slots;
        if ((size_t)ns * 65536u > body_len) ns = (int)(body_len / 65536u);
        if (ns < 1) ns = 1;

        size_t cur_off = 0;
        for (int s = 1; s < ns; s++) {
            size_t pos = (body_len * (size_t)s) / (size_t)ns;
            if (pos <= cur_off) continue;
            pos = ir_find_stmt_split(p, pos, body_len);
            if (pos > cur_off && pos < body_len) {
                if (n_slices >= max_sl || n_items >= 192) { plan_ok = false; break; }
                wctx.s_ptr[n_slices] = p + cur_off;
                wctx.s_len[n_slices] = pos - cur_off;
                items[n_items++] = (ir_wave_item){ true, n_slices, p + cur_off, pos - cur_off, NULL, 0 };
                n_slices++;
                cur_off = pos;
            }
        }
        if (!plan_ok) break;
        if (cur_off < body_len) {
            if (n_slices >= max_sl || n_items >= 192) { plan_ok = false; break; }
            wctx.s_ptr[n_slices] = p + cur_off;
            wctx.s_len[n_slices] = body_len - cur_off;
            items[n_items++] = (ir_wave_item){ true, n_slices, p + cur_off, body_len - cur_off, NULL, 0 };
            n_slices++;
        }

        if (tail_l > 0) {
            memcpy(carry, p + body_len, tail_l);
            carry_len = tail_l;
        }
    }

    if (!plan_ok || n_slices < 1) {
        pgb_async_go(rc->spare);
        for (int i = s0; i < m; i++) {
            if (seg_l[i] > 0) exec_content_bytes(rc, seg_p[i], seg_l[i], false);
        }
        return;
    }

    for (int k = 0; k < n_slices; k++) slice_reset(&wctx.slices[k], wctx.H);

    wctx.n_slices = n_slices;
    wctx.spare = rc->spare;

    /* 3. Parse & pre-reduce ALL slices across the entire wave in ONE parallel barrier! */
    if (n_slices == 1) {
        content_ir_slice_task(0, 0, &wctx);
    } else if (use_all_cpus && n_slices >= 4) {
        pgb_parallel_for_all_cpus(n_slices, content_ir_slice_task, &wctx);
    } else {
        pgb_parallel_for(n_slices, rc->nthreads, content_ir_slice_task, &wctx);
    }

    pgb_async_go(rc->spare); /* from here on it is mostly this thread */

    /* 4. */
    (void)wave_commit(rc, &wctx, items, n_items, carry, carry_len);
}

static int content_stream_cb(const uint8_t *data, size_t len, uint64_t byte_offset, void *v) {
    (void)byte_offset;
    render_ctx *rc = (render_ctx *)v;
    if (len >= 131072 && rc->nthreads > 1) {
        exec_content_parallel_wave(rc, &data, &len, 1);
    } else {
        exec_content_bytes(rc, data, len, false);
    }
    return 0;
}

/* ---- A wave reduced before its turn, while the one before is painted: each chunk of its text as soon as it can be read ---- */
enum { AHEAD_CHUNKS = 32, AHEAD_TEXTS = 2 * AHEAD_CHUNKS /* never more than IR_MAX_SLICES */, AHEAD_SLICE = 1024 * 1024 };

typedef struct ir_ahead_todo { struct ir_ahead *a; int slice; } ir_ahead_todo;

typedef struct ir_ahead {
    ir_wave_ctx w; /* the state when it was started, which is the best guess of what it will find */
    speck_tab *speck_tab;
    int nthreads, n_texts, n_todo, n_chunks;
    struct { pgb_text t; size_t head, body; int first, n; } text[AHEAD_TEXTS]; /* slices from head to body, or none */
    ir_ahead_todo todo[AHEAD_TEXTS + IR_MAX_SLICES];
    pgb_async job[AHEAD_CHUNKS];
} ir_ahead;

static void ahead_task(int idx, int wid, void *v) {
    const ir_ahead_todo *const d = (const ir_ahead_todo *)v + idx;
    content_ir_slice_task(d->slice, wid, &d->a->w);
}

/* Cuts a text into slices at ends of statements, as in exec_content_parallel_wave. Only boundary probes are resolved here */
static void ahead_cut(ir_ahead *a, const pgb_text *from, int texts_left) {
    enum { HEAD = 3072, TAIL = 4096, LOOK = 4096, BACK = 3 };
    uint8_t near[LOOK + 128];
    const int at = a->n_texts++;
    const pgb_text *const t = &a->text[at].t;
    const size_t len = from->len;
    size_t head = 0, body = 0;
    a->text[at].t = *from;
    a->text[at].first = a->w.n_slices;
    a->text[at].n = 0;
    if (len >= 65536u) {
        pgb_text_read(t, 0, HEAD, near);
        head = PGB_MIN(ir_find_stmt_split(near, 0, HEAD), (size_t)HEAD);
        pgb_text_read(t, len - sizeof(near), len, near);
        body = ir_find_stmt_end(near, sizeof(near));
        if (body > 0) body += len - sizeof(near);
    }
    a->text[at].head = head;
    a->text[at].body = body;
    if (body < head + 32768u || len - body > TAIL) return;
    const size_t whole = body - head;
    const int n = PGB_MAX(PGB_MIN((int)((whole + AHEAD_SLICE / 2) / AHEAD_SLICE), IR_MAX_SLICES - a->w.n_slices - texts_left), 1);
    size_t cur = head;
    for (int k = 1; k <= n; k++) {
        size_t cut = body;
        if (k < n) {
            const size_t pos = head + whole / (size_t)n * (size_t)k, look = PGB_MIN((size_t)LOOK, body - pos + BACK);
            pgb_text_read(t, pos - BACK, pos - BACK + look, near);
            const size_t to = ir_find_stmt_split(near, BACK, look);
            if (to >= look) continue;
            cut = pos - BACK + to;
        }
        if (cut <= cur) continue;
        const int sl = a->w.n_slices++;
        slice_reset(&a->w.slices[sl], a->w.H);
        if (t->sym) {
            a->w.s_ptr[sl] = NULL;
            a->w.s_text[sl] = t;
            a->w.s_off[sl] = cur;
        } else {
            a->w.s_ptr[sl] = t->at + cur;
            a->w.s_text[sl] = NULL;
            a->w.s_off[sl] = 0;
        }
        a->w.s_len[sl] = cut - cur;
        a->todo[a->n_todo++] = (ir_ahead_todo){ a, sl };
        a->text[at].n++;
        cur = cut;
    }
}

static void ahead_chunk(void *v, const pgb_text *t, int n, int left) {
    ir_ahead *const a = (ir_ahead *)v;
    const int first = a->n_todo;
    for (int i = 0; i < n; i++) ahead_cut(a, &t[i], 2 * left + n - 1 - i);
    if (a->n_todo == first) return;
    pgb_async *const job = &a->job[a->n_chunks++];
    *job = (pgb_async){ .fn = ahead_task, .ctx = &a->todo[first], .count = a->n_todo - first, .max_threads = a->nthreads };
    pgb_async_go(job);
}

static void ahead_forget(ir_ahead *a) {
    for (int k = 0; k < a->w.n_slices; k++) slice_drop_dots(&a->w.slices[k], a->w.W, a->w.H);
    a->w.n_slices = 0;
}

static void ahead_drop(void *v) {
    ir_ahead *const a = (ir_ahead *)v;
    for (int i = 0; i < a->n_chunks; i++) pgb_async_drop(&a->job[i]);
    a->n_chunks = 0;
    ahead_forget(a);
}

/* A content stream that comes in waves */
typedef struct content_run {
    render_ctx *rc;
    ir_ahead *ahead[2]; /* the wave in use and the next one */
    int turn;           /* whose turn it is to be the next */
    int pause, rest;    /* waves that are not to be read ahead, after some that were for nothing; and those still left */
    bool disk_clips;
} content_run;

static void content_run_end(content_run *run) {
    for (int i = 0; i < 2; i++) {
        ir_ahead *const a = run->ahead[i];
        if (!a) continue;
        free_ir_slices(a->w.slices);
        free(a->speck_tab);
        free(a);
    }
}

/* Has the next wave reduced with the state there is now, if that is likely to be of use */
static void ahead_start(content_run *run, pgb_async *spare) {
    render_ctx *const rc = run->rc;
    if (!spare || rc->nthreads <= 1 || rc->wave_depth > 0 || pgb_in_parallel()) return;
    if (run->rest > 0) { run->rest--; return; }
    if (run->disk_clips || pgb_clip_lt_is_active(rc->lt) || !wave_state_is_plain(rc)) return;
    ir_ahead *a = run->ahead[run->turn];
    if (!a) {
        if (!(a = (ir_ahead *)calloc(1, sizeof(*a)))) return;
        if (!(a->w.slices = (ir_slice *)calloc(IR_MAX_SLICES, sizeof(ir_slice)))) { free(a); return; }
        run->ahead[run->turn] = a;
    }
    wave_ctx_of(rc, &a->w, a->w.slices, &a->speck_tab);
    if (a->w.most_slices < IR_MAX_SLICES) return; /* slices that take a lot of memory */
    a->nthreads = rc->nthreads;
    a->n_texts = a->n_todo = a->n_chunks = 0;
    if (pgb_wave_read_ahead(spare, &(pgb_wave_reader){ ahead_chunk, ahead_drop, a })) run->turn ^= 1;
}

/* Whether the state is still what the slices took for granted. What only some of them do is for slice_fits to see */
static bool ahead_fits(render_ctx *rc, const ir_ahead *a) {
    if (pgb_clip_lt_is_active(rc->lt) || !wave_state_is_plain(rc)) return false;
    ir_wave_ctx now;
    const ir_wave_ctx *const w = &a->w;
    wave_ctx_of(rc, &now, NULL, NULL);
    return memcmp(&now.ctm, &w->ctm, sizeof(now.ctm)) == 0 && now.ctm_scale == w->ctm_scale && now.ctm_scale2 == w->ctm_scale2 &&
           now.flat_tol_u == w->flat_tol_u && now.tz == w->tz && now.keep_tiny == w->keep_tiny && now.W == w->W && now.H == w->H &&
           now.stroke_cap == w->stroke_cap && now.allow_full_fill == w->allow_full_fill && now.allow_disk_clip == w->allow_disk_clip &&
           now.has_rect_clip == w->has_rect_clip && now.has_mask_clip == w->has_mask_clip && now.clip_x0 == w->clip_x0 && now.clip_y0 == w->clip_y0 &&
           now.clip_x1 == w->clip_x1 && now.clip_y1 == w->clip_y1 &&
           now.n_cs == w->n_cs && now.init_fcs_id == w->init_fcs_id && now.init_scs_id == w->init_scs_id &&
           now.n_neutral_gs == w->n_neutral_gs && memcmp(now.neutral_gs, w->neutral_gs, sizeof(now.neutral_gs)) == 0;
}

/* Paints a wave that was reduced before its turn; falls back on demand if state changed. */
static void exec_ahead(content_run *run, ir_ahead *a) {
    render_ctx *const rc = run->rc;
    for (int i = 0; i < a->n_chunks; i++) pgb_async_help(&a->job[i]);
    for (int i = 0; i < a->n_chunks; i++) pgb_async_wait(&a->job[i]);
    for (int k = 0; k < a->w.n_slices; k++) run->disk_clips |= a->w.slices[k].has_disk_clip;
    if (!rc->ir_bridges) rc->ir_bridges = (uint8_t *)malloc((size_t)IR_MAX_BRIDGES * IR_BRIDGE_SZ);
    bool good = rc->ir_bridges && a->w.n_slices > 0 && !run->disk_clips && ahead_fits(rc, a);
    if (!good) {
        ahead_forget(a);
        const uint8_t *segs[AHEAD_TEXTS];
        size_t lens[AHEAD_TEXTS];
        uint8_t *owned[AHEAD_TEXTS];
        memset(owned, 0, sizeof(owned));
        ahead_fb_job jobs[AHEAD_TEXTS];
        int n_jobs = 0;
        for (int i = 0; i < a->n_texts; i++) {
            const pgb_text *const t = &a->text[i].t;
            lens[i] = t->len;
            if (t->sym && t->len > 0) {
                owned[i] = (uint8_t *)malloc(t->len);
                if (!owned[i]) {
                    for (int j = 0; j < i; j++) free(owned[j]);
                    return;
                }
                segs[i] = owned[i];
                jobs[n_jobs++] = (ahead_fb_job){ t, 0, t->len, owned[i] };
            } else {
                segs[i] = t->at;
            }
        }
        if (n_jobs > 0) pgb_parallel_for(n_jobs, rc->nthreads, ahead_fb_resolve_task, jobs);
        exec_content_parallel_wave(rc, segs, lens, a->n_texts);
        for (int i = 0; i < a->n_texts; i++) free(owned[i]);
        run->pause = PGB_MIN(2 * run->pause + 1, 64);
        run->rest = run->pause;
        return;
    }
    ir_wave_item items[IR_MAX_SLICES + 2 * AHEAD_TEXTS];
    int n = 0;
    const pgb_text *carry_t = NULL;
    size_t carry_off = 0, carry_len = 0;
    for (int i = 0; i < a->n_texts; i++) {
        const pgb_text *const t = &a->text[i].t;
        const size_t len = t->len, head = a->text[i].n > 0 ? a->text[i].head : 0;
        if (carry_len > 0) {
            uint8_t *const b = rc->ir_bridges + (size_t)i * IR_BRIDGE_SZ;
            pgb_text_read(carry_t, carry_off, carry_off + carry_len, b);
            if (head > 0) pgb_text_read(t, 0, head, b + carry_len);
            items[n++] = (ir_wave_item){ false, 0, b, carry_len + head, NULL, 0 };
        } else if (head > 0) {
            if (t->sym) {
                uint8_t *const b = rc->ir_bridges + (size_t)i * IR_BRIDGE_SZ;
                pgb_text_read(t, 0, head, b);
                items[n++] = (ir_wave_item){ false, 0, b, head, NULL, 0 };
            } else {
                items[n++] = (ir_wave_item){ false, 0, t->at, head, NULL, 0 };
            }
        }
        for (int k = 0; k < a->text[i].n; k++) {
            const int sl = a->text[i].first + k;
            items[n++] = (ir_wave_item){ true, sl, a->w.s_ptr[sl], a->w.s_len[sl], a->w.s_text[sl], a->w.s_off[sl] };
        }
        if (a->text[i].n == 0) {
            items[n++] = (ir_wave_item){ false, 0, t->sym ? NULL : t->at, len, t->sym ? t : NULL, 0 };
        }
        carry_t = t;
        carry_off = a->text[i].body;
        carry_len = a->text[i].n > 0 ? len - a->text[i].body : 0;
    }
    uint8_t final_carry[4096];
    if (carry_len > 0 && carry_len <= sizeof(final_carry)) {
        pgb_text_read(carry_t, carry_off, carry_off + carry_len, final_carry);
    } else {
        carry_len = 0;
    }
    if (wave_commit(rc, &a->w, items, n, final_carry, carry_len)) {
        run->pause = 0;
        return;
    }
    run->pause = PGB_MIN(2 * run->pause + 1, 64);
    run->rest = run->pause;
}

static int content_wave_cb(const uint8_t *const *bufs, const size_t *lens, int n_bufs, pgb_async *spare, void *ahead, void *v) {
    content_run *const run = (content_run *)v;
    render_ctx *const rc = run->rc;
    enum { HEAD_MIN = 65536, MOST = 64 };
    rc->spare = spare;
    if (rc->at_start && !ahead && n_bufs > 0 && n_bufs <= MOST && lens[0] > HEAD_MIN) {
        /* Process only the opening page setup serially (to a statement boundary near 4 KiB) before fanning out */
        size_t head = ir_find_stmt_split(bufs[0], 4096, 8192);
        if (head > 8192u) head = 8192u;
        const uint8_t *p[MOST];
        size_t l[MOST];
        memcpy(p, bufs, (size_t)n_bufs * sizeof(p[0]));
        memcpy(l, lens, (size_t)n_bufs * sizeof(l[0]));
        exec_content_bytes(rc, p[0], head, false);
        p[0] += head;
        l[0] -= head;
        ahead_start(run, spare);
        exec_content_parallel_wave(rc, p, l, n_bufs);
    } else {
        ahead_start(run, spare);
        if (ahead) exec_ahead(run, (ir_ahead *)ahead);
        else exec_content_parallel_wave(rc, bufs, lens, n_bufs);
    }
    rc->at_start = false;
    rc->spare = NULL;
    return 0;
}

/* A content of middling size: enough to share out, not so much that it has to go through in waves */
static bool content_is_middling(pgb_doc *doc, const pgb_obj *stm) {
    int pred = 1;
    return stm && stm->type == PGB_OBJ_STREAM && doc->fd >= 0 && !(doc->crypt && doc->crypt->active) &&
           stm->u.stm.data_len >= 256u * 1024u && stm->u.stm.data_len < 8u * 1024u * 1024u &&
           pgb_stream_is_flate(doc, stm, &pred, NULL, NULL, NULL) && pred <= 1;
}

/* One of the next contents of the page, inflated while those before it are painted */
typedef struct content_ahead {
    pgb_async job;
    int fd;
    size_t off, len;
    uint8_t *text;
    ptrdiff_t text_len; /* < 0: damaged, or too long to hold for later */
    pgb_inflate_ahead *big; /* of a big one, its first waves */
} content_ahead;

static void content_ahead_task(int idx, int wid, void *v) {
    (void)idx; (void)wid;
    enum { MOST = 64 * 1024 * 1024 };
    content_ahead *a = (content_ahead *)v;
    a->text_len = -1;
    uint8_t *raw = (uint8_t *)malloc(a->len);
    const size_t cap = PGB_MIN(a->len * 32u, (size_t)MOST); /* what is not used never gets to be memory */
    a->text = (uint8_t *)malloc(cap);
    if (raw && a->text && pread(a->fd, raw, a->len, (off_t)a->off) == (ssize_t)a->len)
        a->text_len = pgb_inflate_zlib_into(raw, a->len, a->text, cap);
    free(raw);
}

/* A content that goes through in waves, however big it is */
static bool content_is_big(pgb_doc *doc, const pgb_obj *stm) {
    int pred = 1;
    return stm && stm->type == PGB_OBJ_STREAM && doc->fd >= 0 && !(doc->crypt && doc->crypt->active) &&
           stm->u.stm.data_len >= 8u * 1024u * 1024u &&
           pgb_stream_is_flate(doc, stm, &pred, NULL, NULL, NULL) && pred <= 1;
}

static void content_ahead_start(content_ahead *a, render_ctx *rc, const pgb_obj *stm, bool is_next, bool big_open) {
    if (!is_next && !big_open && rc->nthreads > 1 && content_is_big(rc->doc, stm)) {
        a->big = pgb_inflate_wave_ahead(rc->doc->fd, stm->u.stm.data_off, stm->u.stm.data_len, rc->nthreads);
        return;
    }
    if (rc->nthreads <= 1 || !content_is_middling(rc->doc, stm) || stm->u.stm.data_len > 1536u * 1024u) return;
    if (is_next && pgb_inflate_shares_content(stm->u.stm.data_len, rc->nthreads)) return; /* sooner by all than by one */
    a->fd = rc->doc->fd;
    a->off = stm->u.stm.data_off;
    a->len = stm->u.stm.data_len;
    a->job = (pgb_async){ .fn = content_ahead_task, .ctx = a, .count = 1, .max_threads = rc->nthreads };
    pgb_async_go(&a->job);
}

/* The text, if it could be had. Then it is to be freed */
static uint8_t *content_ahead_take(content_ahead *a, size_t *len) {
    if (a->len == 0) return NULL;
    pgb_async_wait(&a->job);
    uint8_t *text = a->text;
    const ptrdiff_t n = a->text_len;
    memset(a, 0, sizeof(*a));
    if (n > 0) { *len = (size_t)n; return text; }
    free(text);
    return NULL;
}

static bool content_is_long(const pgb_obj *stm) {
    return stm && stm->type == PGB_OBJ_STREAM && stm->u.stm.data_len >= 256u * 1024u;
}

static void run_content_stream_obj(render_ctx *rc, const pgb_obj *stm) {
    if (!stm || stm->type != PGB_OBJ_STREAM) return;
    content_run run = { .rc = rc };
    /* What is long goes through in waves, or a bit at a time with one thread: the whole text may not fit in memory */
    pgb_flate_src f = { .fd = -1 };
    const bool flate = content_is_long(stm) && pgb_flate_open(rc->doc, stm, rc->nthreads, &f);
    if (flate && f.pred <= 1) {
        rc->at_start = true;
        if (rc->nthreads > 1) {
            if (f.fd >= 0) pgb_inflate_zlib_parallel_stream_fd_wave(f.fd, f.off, f.len, rc->nthreads, content_wave_cb, &run);
            else pgb_inflate_zlib_parallel_stream_wave(f.data, f.len, rc->nthreads, content_wave_cb, &run);
        } else {
            if (f.fd >= 0) pgb_inflate_zlib_pipelined_fd(f.fd, f.off, f.len, content_stream_cb, rc);
            else pgb_inflate_zlib_parallel_stream(f.data, f.len, rc->nthreads, content_stream_cb, rc);
        }
    } else {
        uint8_t *dec = NULL; size_t dlen = 0;
        if (pgb_decode_stream(rc->doc, stm, rc->nthreads, &dec, &dlen) == 0) {
            exec_content_bytes(rc, dec, dlen, false);
            free(dec);
        }
    }
    pgb_flate_close(&f);
    content_run_end(&run);
}

/* ============================================================================
 * Annotations without an appearance stream: drawn from their own entries (§12.5.6)
 * ============================================================================ */
typedef struct txt_buf { char *s; size_t len, cap; } txt_buf;

static bool txt_room(txt_buf *b, size_t more) {
    if (b->len + more <= b->cap) return true;
    const size_t cap = PGB_MAX(b->cap * 2, b->len + more + 2048);
    char *const s = (char *)realloc(b->s, cap);
    if (!s) return false;
    b->s = s;
    b->cap = cap;
    return true;
}

/* What is written is read again as content. So a number has a point, whatever the system puts there in its language; and the rest
 * of the text stays as it is, for the name of a font may have commas */
static void __attribute__((format(printf, 2, 3))) txt_add(txt_buf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    while (*fmt) {
        const size_t same = strcspn(fmt, "%");
        char how[16] = "";
        size_t k = 0;
        const char *const from = fmt + same;
        while (from[k] && k + 1 < sizeof(how)) {
            how[k] = from[k];
            how[++k] = '\0';
            if (strchr("fcsX", how[k - 1])) break;
        }
        const char kind = k ? how[k - 1] : '\0';
        const char *const s = kind == 's' ? va_arg(ap, const char *) : NULL;
        const size_t len = s ? strlen(s) : 0;
        if (!txt_room(b, same + len + 512)) break;
        memcpy(b->s + b->len, fmt, same);
        b->len += same;
        fmt = from + k;
        char *const to = b->s + b->len;
        if (s) {
            memcpy(to, s, len);
            b->len += len;
        } else if (kind == 'f') { /* 309 digits at most, and those after the point */
            const double v = va_arg(ap, double);
            const int n = snprintf(to, 512, how, v);
            size_t at = 0;
            for (int i = 0; i < n; i++) {
                const bool point = isfinite(v) && to[i] != '-' && (unsigned)to[i] - '0' >= 10u;
                if (point && at && to[at - 1] == '.') continue; /* it takes several bytes there */
                to[at++] = point ? '.' : to[i];
            }
            b->len += at;
        } else if (kind) {
            const int n = snprintf(to, 512, how, va_arg(ap, int));
            b->len += (size_t)PGB_MAX(n, 0);
        }
    }
    va_end(ap);
}

/* Colour array: its length says the space. An empty or missing one means transparent. */
static bool annot_color(txt_buf *b, pgb_doc *doc, const pgb_obj *ann, const char *key, bool stroke) {
    double c[4];
    int n = pgb_dict_nums(doc, ann, key, c, 4);
    if (n == 1) txt_add(b, "%.5f %s\n", c[0], stroke ? "G" : "g");
    else if (n == 3) txt_add(b, "%.5f %.5f %.5f %s\n", c[0], c[1], c[2], stroke ? "RG" : "rg");
    else if (n == 4) txt_add(b, "%.5f %.5f %.5f %.5f %s\n", c[0], c[1], c[2], c[3], stroke ? "K" : "k");
    return n == 1 || n >= 3;
}

static void annot_polyline(txt_buf *b, const double *v, int n) {
    for (int i = 0; i + 1 < n; i += 2) txt_add(b, "%.4f %.4f %c\n", v[i], v[i + 1], i ? 'l' : 'm');
}

static void draw_bare_annotation(render_ctx *rc, const pgb_obj *ann, const double rect[4]) {
    enum { MAX_NUMS = 4096 };
    pgb_doc *doc = rc->doc;
    pgb_obj *st = pgb_dict_val(doc, ann, "Subtype");
    const char *type = st && st->type == PGB_OBJ_NAME ? st->u.name : "";
    bool markup = !strcmp(type, "Highlight") || !strcmp(type, "Underline") || !strcmp(type, "StrikeOut") || !strcmp(type, "Squiggly");
    bool box = !strcmp(type, "Square") || !strcmp(type, "Circle");
    bool poly = !strcmp(type, "Polygon") || !strcmp(type, "PolyLine");
    bool line = !strcmp(type, "Line"), ink = !strcmp(type, "Ink");
    if (!markup && !box && !poly && !line && !ink) return;

    double *v = (double *)malloc(MAX_NUMS * sizeof(double));
    txt_buf b = { NULL, 0, 0 };
    if (!v) return;
    pgb_blend_mode bm = PGB_BM_NORMAL;
    double width = 1.0, border[3], alpha = 1.0;
    if (pgb_dict_nums(doc, ann, "Border", border, 3) == 3) width = border[2];
    bool own = false;
    pgb_obj *bs = pgb_resolve(doc, pgb_dict_get(ann, "BS"), &own);
    if (bs && bs->type == PGB_OBJ_DICT) {
        pgb_obj_as_num(pgb_dict_val(doc, bs, "W"), &width);
        pgb_obj *style = pgb_dict_val(doc, bs, "S");
        if (style && style->type == PGB_OBJ_NAME && strcmp(style->u.name, "D") == 0) {
            double d[2] = { 3, 3 };
            int n = pgb_dict_nums(doc, bs, "D", d, 2);
            txt_add(&b, "[%.4f %.4f] 0 d\n", d[0], n == 1 ? d[0] : d[1]);
        }
    }
    if (own) pgb_obj_free(bs);
    pgb_obj_as_num(pgb_dict_val(doc, ann, "CA"), &alpha);

    if (markup) {
        bool fill = !strcmp(type, "Highlight");
        int n = pgb_dict_nums(doc, ann, "QuadPoints", v, MAX_NUMS);
        bool paint = annot_color(&b, doc, ann, "C", !fill);
        for (int i = 0; paint && i + 8 <= n; i += 8) {
            /* Corners as every producer writes them: top left, top right, bottom left, bottom right */
            const double *q = v + i;
            double hx = q[0] - q[4], hy = q[1] - q[5], h = hypot(hx, hy);
            if (fill) {
                txt_add(&b, "%.4f %.4f m %.4f %.4f l %.4f %.4f l %.4f %.4f l h f\n", q[0], q[1], q[2], q[3], q[6], q[7], q[4], q[5]);
                continue;
            }
            double up = !strcmp(type, "StrikeOut") ? 0.45 : 0.1;
            double x0 = q[4] + hx * up, y0 = q[5] + hy * up, x1 = q[6] + hx * up, y1 = q[7] + hy * up;
            txt_add(&b, "%.4f w %.4f %.4f m\n", h / 16.0, x0, y0);
            if (!strcmp(type, "Squiggly")) {
                double len = hypot(x1 - x0, y1 - y0), step = fmax(h / 8.0, len / 400.0);
                int k = 1;
                for (double t = step; step > 0 && t < len; t += step, k++) {
                    double lift = (k & 1) ? 0.08 : 0.0;
                    txt_add(&b, "%.4f %.4f l\n", x0 + (x1 - x0) * t / len + hx * lift, y0 + (y1 - y0) * t / len + hy * lift);
                }
            }
            txt_add(&b, "%.4f %.4f l S\n", x1, y1);
        }
        if (fill) bm = PGB_BM_MULTIPLY;
    } else {
        bool stroke = annot_color(&b, doc, ann, "C", true) && width > 0.0;
        bool fill = !line && !ink && strcmp(type, "PolyLine") && annot_color(&b, doc, ann, "IC", false);
        const char *op = fill && stroke ? "B\n" : fill ? "f\n" : stroke ? "S\n" : "n\n";
        txt_add(&b, "%.4f w\n", width);
        if (box) {
            double rd[4] = { 0, 0, 0, 0 };
            pgb_dict_nums(doc, ann, "RD", rd, 4);
            double hw = stroke ? width * 0.5 : 0.0;
            double x0 = rect[0] + rd[0] + hw, y0 = rect[1] + rd[1] + hw, x1 = rect[2] - rd[2] - hw, y1 = rect[3] - rd[3] - hw;
            if (!strcmp(type, "Square")) {
                txt_add(&b, "%.4f %.4f %.4f %.4f re %s", x0, y0, x1 - x0, y1 - y0, op);
            } else {
                double mx = (x0 + x1) * 0.5, my = (y0 + y1) * 0.5, kx = (x1 - x0) * 0.2761424, ky = (y1 - y0) * 0.2761424;
                txt_add(&b, "%.4f %.4f m %.4f %.4f %.4f %.4f %.4f %.4f c\n", x1, my, x1, my + ky, mx + kx, y1, mx, y1);
                txt_add(&b, "%.4f %.4f %.4f %.4f %.4f %.4f c\n", mx - kx, y1, x0, my + ky, x0, my);
                txt_add(&b, "%.4f %.4f %.4f %.4f %.4f %.4f c\n", x0, my - ky, mx - kx, y0, mx, y0);
                txt_add(&b, "%.4f %.4f %.4f %.4f %.4f %.4f c h %s", mx + kx, y0, x1, my - ky, x1, my, op);
            }
        } else if (ink) {
            bool lo = false;
            pgb_obj *list = pgb_resolve(doc, pgb_dict_get(ann, "InkList"), &lo);
            txt_add(&b, "1 J 1 j\n");
            const size_t n_strokes = list && list->type == PGB_OBJ_ARRAY ? list->u.arr.len : 0;
            size_t slots = 16;
            while (slots < 2u * n_strokes) slots *= 2u;
            int *const seen = n_strokes > 1 ? (int *)calloc(slots, sizeof(int)) : NULL; /* numbers of objects */
            for (size_t i = 0; i < n_strokes; i++) {
                const pgb_obj *const raw = list->u.arr.items[i];
                if (seen && raw && raw->type == PGB_OBJ_REF && raw->u.ref.num > 0) { /* the ink of a line twice is that of once */
                    size_t at = (size_t)raw->u.ref.num * 2654435761u & (slots - 1u);
                    while (seen[at] && seen[at] != raw->u.ref.num) at = (at + 1u) & (slots - 1u);
                    if (seen[at]) continue;
                    seen[at] = raw->u.ref.num;
                }
                bool so = false;
                pgb_obj *s = pgb_resolve(doc, list->u.arr.items[i], &so);
                int n = 0;
                for (; s && s->type == PGB_OBJ_ARRAY && n < MAX_NUMS && (size_t)n < s->u.arr.len; n++) {
                    if (!pgb_obj_as_num(pgb_val(doc, s->u.arr.items[n]), &v[n])) break;
                }
                annot_polyline(&b, v, n);
                if (so) pgb_obj_free(s);
            }
            free(seen);
            txt_add(&b, "%s", op);
            if (lo) pgb_obj_free(list);
        } else {
            annot_polyline(&b, v, pgb_dict_nums(doc, ann, line ? "L" : "Vertices", v, line ? 4 : MAX_NUMS));
            txt_add(&b, "%s%s", !strcmp(type, "Polygon") ? "h " : "", op);
        }
    }
    if (b.len) {
        exec_cell(doc, NULL, (const uint8_t *)b.s, b.len, rc->page_to_dev, rc->surf, 0, 0, 0,
                  (float)pgb_clampd(alpha, 0.0, 1.0), bm, NULL, rc->nthreads, 0, false, false, false);
    }
    free(b.s);
    free(v);
}

/* ============================================================================
 * Form fields whose appearance is left to the reader (§12.7.3.3, §12.7.4)
 * ============================================================================ */
typedef struct form_field {
    pgb_doc *doc;
    const pgb_obj *widget;
    pgb_obj *form, *dr, *font; /* AcroForm, its default resources and the font of the text */
    bool dr_own, font_own;
    char *color;               /* what /DA says besides the font, or NULL */
    char font_name[64];
    double size;
} form_field;

/* Entry of the field or, if it is inheritable, of the first ancestor that has it */
static pgb_obj *field_entry(pgb_doc *doc, const pgb_obj *widget, const char *key, bool *owned) {
    *owned = false;
    pgb_obj *own = pgb_dict_get(widget, key);
    if (own) return pgb_resolve(doc, own, owned);
    pgb_obj *up = pgb_dict_get(widget, "Parent"), *node = NULL;
    for (int depth = 0; depth < 32 && up && up->type == PGB_OBJ_REF; depth++) {
        pgb_obj *next = pgb_load_obj(doc, up->u.ref.num);
        pgb_obj_free(node);
        node = next;
        if (!node || node->type != PGB_OBJ_DICT) break;
        for (size_t i = 0; i < node->u.dict.len; i++) {
            pgb_kv *kv = &node->u.dict.items[i];
            if (strcmp(kv->key, key) != 0 || !kv->val) continue;
            pgb_obj *found = kv->val;
            if (found->type == PGB_OBJ_REF) {
                found = pgb_resolve(doc, found, owned);
            } else {
                kv->val = NULL;
                *owned = true;
            }
            pgb_obj_free(node);
            return found;
        }
        up = pgb_dict_get(node, "Parent");
    }
    pgb_obj_free(node);
    return NULL;
}

static int64_t field_int(pgb_doc *doc, const pgb_obj *widget, const char *key, int64_t def) {
    bool o = false;
    pgb_obj *v = field_entry(doc, widget, key, &o);
    int64_t n = def;
    if (!pgb_obj_as_int(v, &n)) n = def;
    if (o) pgb_obj_free(v);
    return n;
}

/* A text string in one byte per character. UTF-16 beyond Latin-1 has no place in the simple fonts of a form */
static char *field_string(const pgb_obj *s, size_t *len) {
    *len = 0;
    if (!s || (s->type != PGB_OBJ_STRING && s->type != PGB_OBJ_NAME)) return NULL;
    const uint8_t *b = s->type == PGB_OBJ_NAME ? (const uint8_t *)s->u.name : s->u.str.bytes;
    size_t n = s->type == PGB_OBJ_NAME ? strlen(s->u.name) : s->u.str.len;
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    if (n >= 2 && b[0] == 0xFE && b[1] == 0xFF) {
        for (size_t i = 2; i + 1 < n; i += 2) out[(*len)++] = b[i] ? '?' : (char)b[i + 1];
    } else {
        memcpy(out, b, n);
        *len = n;
    }
    out[*len] = '\0';
    return out;
}

static double field_text_width(const form_field *f, const char *s, size_t n, double size) {
    if (n == 0) return 0.0;
    double ax = 0.0, ay = 0.0;
    const pgb_mat id = pgb_mat_ident();
    pgb_render_font_text_ex(f->doc, f->font, (const uint8_t *)s, n, size, 0, 0, 100, 0, id, id, NULL, 0, 0, 0, 0,
                            PGB_BM_NORMAL, NULL, 3, NULL, &ax, &ay);
    return ax;
}

/* Splits /DA into the font, its size and the rest */
static void field_default_appearance(form_field *f) {
    bool o = false;
    pgb_obj *da = field_entry(f->doc, f->widget, "DA", &o);
    if (!da && f->form) da = pgb_resolve(f->doc, pgb_dict_get(f->form, "DA"), &o);
    size_t n = 0;
    char *s = field_string(da, &n);
    if (o) pgb_obj_free(da);
    char *tok[8];
    int nt = 0;
    for (char *p = s, *const end = s ? s + n : s; p && p < end;) {
        while (p < end && (unsigned char)*p <= ' ') p++;
        char *const t = p;
        while (p < end && (unsigned char)*p > ' ') p++;
        if (p == t) break;
        *p++ = '\0'; /* there is one more byte at the end */
        tok[nt] = t;
        bool number = strchr("+-.0123456789", t[0]) != NULL;
        if (strcmp(t, "Tf") == 0 && nt >= 2) {
            snprintf(f->font_name, sizeof(f->font_name), "%s", tok[nt - 2] + (tok[nt - 2][0] == '/'));
            pgb_parse_double_slow((const uint8_t *)tok[nt - 1], (const uint8_t *)t - 1, &f->size);
            nt = 0;
        } else if (!strcmp(t, "g") || !strcmp(t, "rg") || !strcmp(t, "k")) {
            txt_buf c = { NULL, 0, 0 };
            for (int i = 0; i <= nt; i++) txt_add(&c, "%s ", tok[i]);
            if (c.s) c.s[c.len] = '\0';
            free(f->color);
            f->color = c.s;
            nt = 0;
        } else if (number || t[0] == '/') {
            if (++nt == 8) nt = 0;
        } else {
            nt = 0;
        }
    }
    free(s);
}

static void field_show(txt_buf *b, const char *s, size_t n, double x, double y) {
    txt_add(b, "1 0 0 1 %.4f %.4f Tm <", x, y);
    for (size_t i = 0; i < n; i++) txt_add(b, "%02X", (unsigned char)s[i]);
    txt_add(b, "> Tj\n");
}

/* Export value or display text (`shown`) of an option */
static char *option_text(pgb_doc *doc, pgb_obj *item, bool shown, size_t *len) {
    bool o = false, so = false;
    pgb_obj *it = pgb_resolve(doc, item, &o);
    char *out = NULL;
    *len = 0;
    if (it && it->type == PGB_OBJ_ARRAY) {
        if (it->u.arr.len > 0) {
            pgb_obj *s = pgb_resolve(doc, it->u.arr.items[shown && it->u.arr.len > 1 ? 1 : 0], &so);
            out = field_string(s, len);
            if (so) pgb_obj_free(s);
        }
    } else {
        out = field_string(it, len);
    }
    if (o) pgb_obj_free(it);
    return out;
}

static bool field_value_is(pgb_doc *doc, const pgb_obj *v, const char *s, size_t n) {
    if (v && v->type == PGB_OBJ_ARRAY) {
        for (size_t i = 0; i < v->u.arr.len; i++) {
            bool o = false;
            pgb_obj *e = pgb_resolve(doc, v->u.arr.items[i], &o);
            bool same = e && e->type != PGB_OBJ_ARRAY && field_value_is(doc, e, s, n);
            if (o) pgb_obj_free(e);
            if (same) return true;
        }
        return false;
    }
    size_t l = 0;
    char *t = field_string(v, &l);
    bool same = t && l == n && memcmp(t, s, n) == 0;
    free(t);
    return same;
}

/* Is option k selected? /I decides if it is there (Table 231), else the first option worth /V */
static bool option_selected(pgb_doc *doc, const pgb_obj *idx, const pgb_obj *v, pgb_obj *opt, size_t k) {
    if (idx && idx->type == PGB_OBJ_ARRAY && idx->u.arr.len > 0) {
        for (size_t i = 0; i < idx->u.arr.len; i++) {
            int64_t n = -1;
            if (pgb_obj_as_int(pgb_val(doc, idx->u.arr.items[i]), &n) && n == (int64_t)k) return true;
        }
        return false;
    }
    if (!v) return false;
    size_t n = 0;
    char *s = option_text(doc, opt->u.arr.items[k], false, &n);
    bool sel = s && field_value_is(doc, v, s, n);
    free(s);
    for (size_t i = 0; sel && i < k; i++) { /* a repeated export value selects only its first option */
        size_t m = 0;
        char *t = option_text(doc, opt->u.arr.items[i], false, &m);
        if (t && m == n && field_value_is(doc, v, t, m)) {
            char *again = option_text(doc, opt->u.arr.items[k], false, &n);
            if (again && memcmp(again, t, m) == 0) sel = false;
            free(again);
        }
        free(t);
    }
    return sel;
}

/* Lines of a multiline text, broken at the ends of line and at the spaces where it no longer fits */
static void field_paragraph(const form_field *f, txt_buf *b, const char *s, size_t n, double x, double y, double wide,
                            double size, double lead, int64_t quad) {
    size_t i = 0;
    while (i <= n) {
        size_t end = i, fit = i;
        while (end < n && s[end] != '\r' && s[end] != '\n') end++;
        if (field_text_width(f, s + i, end - i, size) <= wide) {
            fit = end;
        } else {
            for (size_t k = i + 1; k <= end; k++) {
                if (k < end && s[k] != ' ') continue;
                if (field_text_width(f, s + i, k - i, size) > wide) break;
                fit = k;
            }
            if (fit == i) for (fit = i + 1; fit < end && field_text_width(f, s + i, fit + 1 - i, size) <= wide;) fit++;
        }
        double w = quad ? field_text_width(f, s + i, fit - i, size) : 0.0;
        field_show(b, s + i, fit - i, x + (quad == 1 ? (wide - w) * 0.5 : quad == 2 ? wide - w : 0.0), y);
        y -= lead;
        if (fit < end) {
            i = fit + (s[fit] == ' ');
        } else {
            if (end >= n) break;
            i = end + 1 + (s[end] == '\r' && end + 1 < n && s[end + 1] == '\n');
        }
    }
}

/* Draws the field from its value. False when it has none to draw */
static bool draw_form_field(render_ctx *rc, const pgb_obj *ann, const double rect[4], bool has_ap) {
    pgb_doc *doc = rc->doc;
    pgb_obj *st = pgb_dict_get(ann, "Subtype");
    if (!st || st->type != PGB_OBJ_NAME || strcmp(st->u.name, "Widget") != 0) return false;
    form_field f = { .doc = doc, .widget = ann };
    f.form = pgb_acroform(doc);
    pgb_obj *need = f.form ? pgb_dict_get(f.form, "NeedAppearances") : NULL;
    const bool rebuild = need && need->type == PGB_OBJ_BOOL && need->u.b;
    bool fto = false, vo = false, io = false, oo = false, mo = false, bso = false, fmo = false;
    pgb_obj *ft = field_entry(doc, ann, "FT", &fto);
    pgb_obj *v = field_entry(doc, ann, "V", &vo);
    const char *type = ft && ft->type == PGB_OBJ_NAME ? ft->u.name : "";
    const bool text = strcmp(type, "Tx") == 0, choice = strcmp(type, "Ch") == 0;
    bool done = false;
    const int64_t ff = field_int(doc, ann, "Ff", 0);
    pgb_obj *idx = choice ? field_entry(doc, ann, "I", &io) : NULL;
    pgb_obj *opt = choice ? field_entry(doc, ann, "Opt", &oo) : NULL;
    if (opt && opt->type != PGB_OBJ_ARRAY) { if (oo) pgb_obj_free(opt); opt = NULL; oo = false; }
    size_t n = 0;
    char *s = field_string(v && v->type == PGB_OBJ_ARRAY && v->u.arr.len ? v->u.arr.items[0] : v, &n);
    const bool combo = (ff & (1 << 17)) != 0, list = choice && !combo && opt;
    /* A push button shows its caption, and a check box its mark when it is on; round radio buttons are left */
    const bool push = (ff & (1 << 16)) != 0, button = strcmp(type, "Btn") == 0 && !has_ap && (push || !(ff & (1 << 15)));
    if ((!text && !choice && !button) || (has_ap && (!rebuild || (n == 0 && !list)))) goto out;
    done = true;

    f.dr = f.form ? pgb_resolve(doc, pgb_dict_get(f.form, "DR"), &f.dr_own) : NULL;
    field_default_appearance(&f);
    pgb_obj *fonts = f.dr && f.dr->type == PGB_OBJ_DICT ? pgb_resolve(doc, pgb_dict_get(f.dr, "Font"), &fmo) : NULL;
    if (fonts && f.font_name[0]) f.font = pgb_resolve(doc, pgb_dict_get(fonts, f.font_name), &f.font_own);
    if (f.font && f.font->type != PGB_OBJ_DICT) { if (f.font_own) pgb_obj_free(f.font); f.font = NULL; f.font_own = false; }

    double w = rect[2] - rect[0], h = rect[3] - rect[1], bw = 1.0;
    pgb_obj *mk = pgb_resolve(doc, pgb_dict_get(ann, "MK"), &mo);
    pgb_obj *bs = pgb_resolve(doc, pgb_dict_get(ann, "BS"), &bso);
    if (bs) pgb_obj_as_num(pgb_dict_val(doc, bs, "W"), &bw);
    bool mark = false;
    if (button) {
        bool aso = false;
        pgb_obj *as = pgb_resolve(doc, pgb_dict_get(ann, "AS"), &aso);
        const pgb_obj *state = as ? as : v;
        const bool on = state && state->type == PGB_OBJ_NAME && strcmp(state->u.name, "Off") != 0;
        free(s);
        n = 0;
        s = (push || on) && mk && mk->type == PGB_OBJ_DICT ? field_string(pgb_dict_val(doc, mk, "CA"), &n) : NULL;
        mark = !push && on && (n == 0 || !f.font);
        if (!push && !on) n = 0;
        if (aso) pgb_obj_free(as);
    }
    int64_t turn = 0;
    if (mk) pgb_obj_as_int(pgb_dict_val(doc, mk, "R"), &turn);
    turn = ((turn % 360) + 360) % 360;
    txt_buf b = { NULL, 0, 0 };
    if (mk && mk->type == PGB_OBJ_DICT) {
        if (annot_color(&b, doc, mk, "BG", false)) txt_add(&b, "%.4f %.4f %.4f %.4f re f\n", rect[0], rect[1], w, h);
        if (bw > 0.0 && annot_color(&b, doc, mk, "BC", true)) {
            txt_add(&b, "%.4f w %.4f %.4f %.4f %.4f re S\n", bw, rect[0] + bw * 0.5, rect[1] + bw * 0.5, w - bw, h - bw);
        }
    }
    if (turn == 90) txt_add(&b, "0 1 -1 0 %.4f %.4f cm\n", rect[2], rect[1]);
    else if (turn == 180) txt_add(&b, "-1 0 0 -1 %.4f %.4f cm\n", rect[2], rect[3]);
    else if (turn == 270) txt_add(&b, "0 -1 1 0 %.4f %.4f cm\n", rect[0], rect[3]);
    else txt_add(&b, "1 0 0 1 %.4f %.4f cm\n", rect[0], rect[1]);
    if (turn == 90 || turn == 270) { double t = w; w = h; h = t; }
    txt_add(&b, "%.4f %.4f %.4f %.4f re W n\n", bw, bw, w - 2 * bw, h - 2 * bw);

    const double pad = 2.0 * bw, wide = w - 2.0 * pad;
    const bool multi = text && (ff & (1 << 12)) != 0;
    int64_t quad = field_int(doc, ann, "Q", 0);
    if (quad == 0 && f.form) pgb_obj_as_int(pgb_dict_val(doc, f.form, "Q"), &quad);
    if (button) quad = 1;
    if (mark) {
        const double u = fmin(w, h);
        txt_add(&b, "0 G %.4f w 1 J 1 j %.4f %.4f m %.4f %.4f l %.4f %.4f l S\n", u * 0.1, w * 0.5 - u * 0.25, h * 0.5,
                w * 0.5 - u * 0.07, h * 0.5 - u * 0.2, w * 0.5 + u * 0.27, h * 0.5 + u * 0.25);
    } else if (list) {
        const double size = f.size > 0.0 ? f.size : 12.0, lead = size * 1.15;
        const double top = h - bw;
        int64_t first = field_int(doc, ann, "TI", 0);
        for (size_t k = first > 0 ? (size_t)first : 0, row = 0; k < opt->u.arr.len; k++, row++) {
            double y = top - (double)(row + 1) * lead;
            if (y + lead < 0.0) break;
            if (option_selected(doc, idx, v, opt, k)) {
                txt_add(&b, "0.6 0.757 0.855 rg %.4f %.4f %.4f %.4f re f\n", bw, y, w - 2 * bw, lead);
            }
            size_t m = 0;
            char *t = option_text(doc, opt->u.arr.items[k], true, &m);
            txt_add(&b, "%s BT /%s %.4f Tf ", f.color ? f.color : "0 g ", f.font_name[0] ? f.font_name : "Helv", size);
            if (t) field_show(&b, t, m, pad, y + lead * 0.5 - size * 0.32);
            txt_add(&b, "ET\n");
            free(t);
        }
    } else if (n > 0) {
        if (opt) { /* the value is what gets exported: show the text that goes with it */
            for (size_t k = 0; k < opt->u.arr.len; k++) {
                if (!option_selected(doc, idx, v, opt, k)) continue;
                size_t m = 0;
                char *t = option_text(doc, opt->u.arr.items[k], true, &m);
                if (t) { free(s); s = t; n = m; }
                break;
            }
        }
        if (text && (ff & (1 << 13)) != 0) memset(s, '*', n);
        int64_t cells = text && (ff & (1 << 24)) != 0 && !multi ? field_int(doc, ann, "MaxLen", 0) : 0;
        if (cells > 1000) cells = 0;
        double size = f.size;
        if (size <= 0.0) {
            size = multi ? 12.0 : pgb_clampd((h - 2.0 * bw) / 1.15, 1.0, 1000.0);
            double tw = multi || cells > 0 ? 0.0 : field_text_width(&f, s, n, 1.0);
            if (tw > 0.0 && tw * size > wide && wide > 0.0) size = wide / tw;
        }
        txt_add(&b, "%s BT /%s %.4f Tf ", f.color ? f.color : "0 g ", f.font_name[0] ? f.font_name : "Helv", size);
        if (multi) {
            field_paragraph(&f, &b, s, n, pad, h - pad - size * 0.93, wide, size, size * 1.15, quad);
        } else {
            const double y = h * 0.5 - size * 0.32;
            if (cells > 0) {
                for (size_t k = 0; k < n && k < (size_t)cells; k++) {
                    double cw = w / (double)cells;
                    field_show(&b, s + k, 1, cw * ((double)k + 0.5) - 0.5 * field_text_width(&f, s + k, 1, size), y);
                }
            } else {
                double tw = quad ? field_text_width(&f, s, n, size) : 0.0;
                field_show(&b, s, n, pad + (quad == 1 ? (wide - tw) * 0.5 : quad == 2 ? wide - tw : 0.0), y);
            }
        }
        txt_add(&b, "ET\n");
    }
    if (b.len) {
        exec_cell(doc, f.dr, (const uint8_t *)b.s, b.len, rc->page_to_dev, rc->surf, 0, 0, 0, 1.0f, PGB_BM_NORMAL, NULL,
                  rc->nthreads, 0, false, false, false);
    }
    free(b.s);
    if (bso) pgb_obj_free(bs);
    if (mo) pgb_obj_free(mk);
    if (f.font_own) pgb_obj_free(f.font);
    if (fmo) pgb_obj_free(fonts);
    if (f.dr_own) pgb_obj_free(f.dr);
    free(f.color);
out:
    free(s);
    if (oo) pgb_obj_free(opt);
    if (io) pgb_obj_free(idx);
    if (vo) pgb_obj_free(v);
    if (fto) pgb_obj_free(ft);
    return done;
}

/* ============================================================================
 * Top-level Page Render Entry Point
 * ============================================================================ */
static int render_page_on(pgb_doc *doc, int page_index, int w, int h,
                          uint32_t bg_rgba, int nthreads, uint8_t *out_rgba) {
    pgb_page_resolved pr;
    if (pgb_resolve_page(doc, page_index, &pr) != 0) return -1;

    double x0 = pr.box.x0, y0 = pr.box.y0, x1 = pr.box.x1, y1 = pr.box.y1;
    if (x1 < x0) { double t = x0; x0 = x1; x1 = t; }
    if (y1 < y0) { double t = y0; y0 = y1; y1 = t; }
    double pw = x1 - x0, ph = y1 - y0;
    if (pw <= 0.0 || ph <= 0.0) { pgb_page_resolved_free(&pr); return -1; }

    /* Compute page-to-device CTM respecting /Rotate (0, 90, 180, 270) */
    int rot = ((pr.box.rotate % 360) + 360) % 360;
    pgb_mat page_to_dev;
    const bool turned = rot == 90 || rot == 270;
    double sx = (double)w / (turned ? ph : pw), sy = (double)h / (turned ? pw : ph);
    /* A side that is not a whole number of pixels was rounded: that is no reason to stretch what is drawn */
    if (sx != sy && w >= h && fabs(sx * (turned ? pw : ph) - h) < 1.0) sy = sx;
    else if (sx != sy && w < h && fabs(sy * (turned ? ph : pw) - w) < 1.0) sx = sy;
    const double across = turned ? ph : pw, down = turned ? pw : ph;
    const bool like_x = sx == sy && w >= h, like_y = sx == sy && w < h;
    pgb_pixels pixels = { .num = { like_y ? down : across, like_x ? across : down }, .den = { like_y ? h : w, like_x ? w : h }, .turned = turned };
    pixels.base[0] = rot == 0 ? x0 : rot == 90 ? y0 : rot == 180 ? x1 : y1;
    pixels.base[1] = rot == 0 ? y1 : rot == 90 ? x0 : rot == 180 ? y0 : x1;
    if (rot == 180 || rot == 270) pixels.num[0] = -pixels.num[0];
    if (rot == 0 || rot == 270) pixels.num[1] = -pixels.num[1];
    if (rot == 0) {
        page_to_dev = (pgb_mat){ sx, 0.0, 0.0, -sy, -x0 * sx, y1 * sy };
    } else if (rot == 90) {
        page_to_dev = (pgb_mat){ 0.0, sy, sx, 0.0, -y0 * sx, -x0 * sy };
    } else if (rot == 180) {
        page_to_dev = (pgb_mat){ -sx, 0.0, 0.0, sy, x1 * sx, -y0 * sy };
    } else { /* 270 */
        page_to_dev = (pgb_mat){ 0.0, -sy, -sx, 0.0, y1 * sx, x1 * sy };
    }

    /* Render directly into caller's out_rgba (zero extra 45 MB allocation & memcpy at 4000px zoom!)
     * Defer bg_rgba clear on large surfaces (>= 500k px) so a full-page opaque fill skips redundant 45 MB memset! */
    pgb_surface surf = { .w = w, .h = h, .rgba = out_rgba };
    bool defer_bg = ((size_t)w * (size_t)h >= 500000u);
    if (!defer_bg) {
        uint8_t br = (uint8_t)(bg_rgba >> 24);
        uint8_t bg = (uint8_t)(bg_rgba >> 16);
        uint8_t bb = (uint8_t)(bg_rgba >> 8);
        uint8_t ba = (uint8_t)(bg_rgba);
        size_t npx = (size_t)w * (size_t)h;
        if (br == bg && bg == bb && bb == ba) {
            memset(out_rgba, br, npx * 4u);
        } else {
            uint8_t px[4] = { br, bg, bb, ba };
            uint32_t v;
            memcpy(&v, px, 4);
            uint32_t *p32 = (uint32_t *)out_rgba;
            for (size_t i = 0; i < npx; i++) p32[i] = v;
        }
    }

    const pgb_obj *res = pr.resources ? pr.resources : pgb_dict_get(pr.page_dict, "Resources");

    render_ctx rc;
    memset(&rc, 0, sizeof(rc));
    gs_stack_init(&rc);
    doc->nested_cells = 0;
    doc->nested_area = 0;
    doc->ve_work = 0;
    doc->window_groups = 0;
    doc->n_forms_open = 0;
    doc->inline_work = 0;
    doc->dissolved_work = 0;
    doc->tree_work = 0;
    doc->shape_work = doc->shape_live = 0;
    doc->planes_drawn = 0;
    doc->lattice_work = 0;
    doc->shape_failed = false;
    doc->page_surf = &surf;
    doc->n_slants = 0;
    doc->page_to_dev = page_to_dev;
    doc->page_pixels = pixels;
    doc->page_res = res;
    doc->page_obj_num = pr.page_obj_num;
    doc->page_seq++;
    doc->reach_enabled=true;
    rc.doc = doc;
    rc.surf = &surf;
    rc.resources = res;
    rc.page_to_dev = page_to_dev;
    rc.nthreads = nthreads > 0 ? nthreads : pgb_num_cpus();
    rc.bg_pending = defer_bg;
    rc.bg_rgba = bg_rgba;
    gs_init_default(&rc.stk[0], page_to_dev);
    pgb_path_init(&rc.path);
    pgb_path_init(&rc.text_clip_path);
    rc.lt = pgb_clip_lt_create(w, h, bg_rgba, rc.nthreads);
    rc.lt_run_need = LT_RUN_NEED;
    rc.surf_is_uniform = true;
    pgb_field field={.surface=&surf};
    if (w<=16384 && h<=16384) rc.field=&field;
    if (rc.nthreads > 1) rc.later = pgb_later_new(&surf, rc.nthreads);
    if (defer_bg) rc.paper = pgb_paper_begin(out_rgba, w, h, bg_rgba, rc.nthreads);
    pgb_inside_begin(&surf);

    pgb_obj *contents = pgb_dict_get(pr.page_dict, "Contents");
    bool c_owned = false;
    contents = pgb_resolve(doc, contents, &c_owned);
    if (contents) {
        rc.later_goes_on = true;
        if (contents->type == PGB_OBJ_STREAM) {
            run_content_stream_obj(&rc, contents);
        } else if (contents->type == PGB_OBJ_ARRAY) {
            /* A stream may only end between two tokens (Table 30), so each one is closed on its own */
            enum { AHEAD = 2 };
            content_ahead ahead[AHEAD + 1]; /* that of content i, in i % (AHEAD + 1) */
            memset(ahead, 0, sizeof(ahead));
            const size_t n = contents->u.arr.len;
            size_t asked = 0;
            for (size_t i = 0; i < n; i++) {
                bool big_open = false; /* one is enough: they take memory, and give work to all */
                for (size_t k = 0; k <= AHEAD; k++) big_open |= ahead[k].big != NULL;
                for (; asked < n && asked <= i + AHEAD; asked++) {
                    bool owned = false;
                    pgb_obj *next = n > 1 ? pgb_resolve(doc, contents->u.arr.items[asked], &owned) : NULL;
                    if (next) content_ahead_start(&ahead[asked % (AHEAD + 1)], &rc, next, asked == i, big_open);
                    big_open |= ahead[asked % (AHEAD + 1)].big != NULL;
                    if (owned) pgb_obj_free(next);
                }
                size_t len = 0;
                pgb_inflate_ahead *const big = ahead[i % (AHEAD + 1)].big;
                ahead[i % (AHEAD + 1)].big = NULL;
                uint8_t *text = content_ahead_take(&ahead[i % (AHEAD + 1)], &len);
                if (big) {
                    rc.at_start = true;
                    content_run run = { .rc = &rc };
                    pgb_inflate_ahead_run(big, content_wave_cb, &run);
                    content_run_end(&run);
                } else if (text) {
                    const uint8_t *p = text;
                    rc.at_start = true;
                    content_run run = { .rc = &rc };
                    content_wave_cb(&p, &len, 1, NULL, NULL, &run);
                    content_run_end(&run);
                    free(text);
                } else {
                    bool s_owned = false;
                    pgb_obj *stm = pgb_resolve(doc, contents->u.arr.items[i], &s_owned);
                    if (stm) run_content_stream_obj(&rc, stm);
                    if (s_owned) pgb_obj_free(stm);
                }
                exec_content_bytes(&rc, (const uint8_t *)"\n", 1, true);
            }
        }
        rc.later_goes_on = false;
        /* Flush any remaining tail tokens, lifetime clip engine, & deferred strokes! */
        exec_content_end(&rc);
        materialize_lt_if_active(&rc, false);
        flush_stroke_batch(&rc);
        later_settle(&rc);
    }
    ensure_bg_cleared(&rc);
    rc.field=NULL;
    run_free(field.run);
    free(field.many);
    pgb_surface_free(&rc.period);
    if (c_owned) pgb_obj_free(contents);

    /* Render visible page /Annots Normal Appearance Streams (/AP /N) per ISO 32000-1 §12.5.5 Algorithm 8.1 */
    pgb_obj *annots_raw = pgb_dict_get(pr.page_dict, "Annots");
    if (annots_raw) {
        pgb_clip_state saved_page_clip = pgb_surf_save_clip(&surf);
        pgb_surf_clear_clip(&surf); /* Annotations render in fresh unclipped page state */
        bool an_o = false;
        pgb_obj *annots = pgb_resolve(doc, annots_raw, &an_o);
        if (annots && annots->type == PGB_OBJ_ARRAY) {
            for (size_t ai = 0; ai < annots->u.arr.len; ai++) {
                bool a_o = false;
                pgb_obj *ann = pgb_resolve(doc, annots->u.arr.items[ai], &a_o);
                if (ann && ann->type == PGB_OBJ_DICT) {
                    int64_t aflags = 0;
                    pgb_obj_as_int(pgb_dict_val(doc, ann, "F"), &aflags);
                    /* ISO Table 165: bit 2 (2) = Hidden, bit 6 (32) = NoView */
                    pgb_obj *aoc = pgb_dict_get(ann, "OC");
                    if ((aflags & (2 | 32)) == 0 && (!aoc || !pgb_oc_dict_is_hidden(doc, aoc))) {
                        bool ro = false;
                        pgb_obj *rect = pgb_resolve(doc, pgb_dict_get(ann, "Rect"), &ro);
                        if (rect && rect->type == PGB_OBJ_ARRAY && rect->u.arr.len >= 4) {
                            double rx0 = 0, ry0 = 0, rx1 = 0, ry1 = 0;
                            pgb_obj_as_num(pgb_val(doc, rect->u.arr.items[0]), &rx0);
                            pgb_obj_as_num(pgb_val(doc, rect->u.arr.items[1]), &ry0);
                            pgb_obj_as_num(pgb_val(doc, rect->u.arr.items[2]), &rx1);
                            pgb_obj_as_num(pgb_val(doc, rect->u.arr.items[3]), &ry1);
                            if (rx1 < rx0) { double t = rx0; rx0 = rx1; rx1 = t; }
                            if (ry1 < ry0) { double t = ry0; ry0 = ry1; ry1 = t; }
                            if (rx1 - rx0 > 1e-9 && ry1 - ry0 > 1e-9) {
                                bool apo = false;
                                pgb_obj *ap = pgb_resolve(doc, pgb_dict_get(ann, "AP"), &apo);
                                const double box[4] = { rx0, ry0, rx1, ry1 };
                                const bool has_ap = ap && ap->type == PGB_OBJ_DICT && pgb_dict_get(ap, "N");
                                /* NoRotate: it stays upright where the page is turned, held by its upper left corner */
                                const double turn_s = rot == 90 ? 1.0 : rot == 270 ? -1.0 : 0.0, turn_c = rot == 0 ? 1.0 : rot == 180 ? -1.0 : 0.0;
                                const pgb_mat upright = { turn_c, turn_s, -turn_s, turn_c,
                                                          rx0 - rx0 * turn_c + ry1 * turn_s, ry1 - rx0 * turn_s - ry1 * turn_c };
                                const pgb_obj *const kind = pgb_dict_val(doc, ann, "Subtype");
                                const bool note = kind && kind->type == PGB_OBJ_NAME && strcmp(kind->u.name, "Text") == 0; /* always so (12.5.6.4) */
                                const pgb_mat ann_to_dev = (note || (aflags & 16) != 0) && rot != 0 ? pgb_mat_mul(upright, page_to_dev) : page_to_dev;
                                rc.page_to_dev = ann_to_dev;
                                if (draw_form_field(&rc, ann, box, has_ap)) {
                                    /* done: a field drawn from its value */
                                } else if (!has_ap) {
                                    draw_bare_annotation(&rc, ann, box);
                                } else {
                                    pgb_obj *n_ref = pgb_dict_get(ap, "N");
                                    bool no = false;
                                    pgb_obj *n_obj = pgb_resolve(doc, n_ref, &no);
                                    bool sub_no = false;
                                    pgb_obj *ap_stm = NULL;
                                    int ap_num = 0;
                                    if (n_obj && n_obj->type == PGB_OBJ_STREAM) {
                                        ap_stm = n_obj;
                                        ap_num = (n_ref && n_ref->type == PGB_OBJ_REF) ? n_ref->u.ref.num : 0;
                                    } else if (n_obj && n_obj->type == PGB_OBJ_DICT) {
                                        bool aso = false;
                                        pgb_obj *as_obj = pgb_resolve(doc, pgb_dict_get(ann, "AS"), &aso);
                                        bool vo = false;
                                        pgb_obj *v = as_obj ? NULL : field_entry(doc, ann, "V", &vo); /* without /AS the value says it */
                                        if (!as_obj || as_obj->type == PGB_OBJ_NAME) {
                                            pgb_obj *sref = as_obj ? pgb_dict_get(n_obj, as_obj->u.name)
                                                : v && v->type == PGB_OBJ_NAME ? pgb_dict_get(n_obj, v->u.name) : NULL;
                                            if (!as_obj && !sref) sref = pgb_dict_get(n_obj, "Off");
                                            ap_num = (sref && sref->type == PGB_OBJ_REF) ? sref->u.ref.num : 0;
                                            ap_stm = pgb_resolve(doc, sref, &sub_no);
                                        }
                                        if (vo) pgb_obj_free(v);
                                        if (aso) pgb_obj_free(as_obj);
                                    }
                                    pgb_obj *ap_oc = ap_stm && ap_stm->type == PGB_OBJ_STREAM ? pgb_dict_get(ap_stm, "OC") : NULL;
                                    if (ap_stm && ap_stm->type == PGB_OBJ_STREAM && (!ap_oc || !pgb_oc_dict_is_hidden(doc, ap_oc))) {
                                        double bbox[4];
                                        pgb_mat fmat;
                                        parse_form_bbox_matrix(doc, ap_stm, bbox, &fmat);
                                        double bx0 = 1e30, by0 = 1e30, bx1 = -1e30, by1 = -1e30;
                                        for (int ci = 0; ci < 4; ci++) {
                                            double cx = (ci & 1) ? bbox[2] : bbox[0];
                                            double cy = (ci & 2) ? bbox[3] : bbox[1];
                                            double tx, ty;
                                            pgb_mat_apply(fmat, cx, cy, &tx, &ty);
                                            if (tx < bx0) bx0 = tx;
                                            if (tx > bx1) bx1 = tx;
                                            if (ty < by0) by0 = ty;
                                            if (ty > by1) by1 = ty;
                                        }
                                        double abw = bx1 - bx0, abh = by1 - by0;
                                        if (abw > 1e-9 && abh > 1e-9) {
                                            double sx = (rx1 - rx0) / abw;
                                            double sy = (ry1 - ry0) / abh;
                                            pgb_mat a_mat = { sx, 0.0, 0.0, sy, rx0 - bx0 * sx, ry0 - by0 * sy };
                                            pgb_mat ann_ctm = pgb_mat_mul(a_mat, ann_to_dev);
                                            render_form_xobject_ex(doc, ap_num, ap_stm, ann_ctm, &surf, NULL,
                                                                   1.0, PGB_BM_NORMAL, NULL, rc.nthreads, 0, false, NULL);
                                        }
                                    }
                                    if (sub_no) pgb_obj_free(ap_stm);
                                    if (no) pgb_obj_free(n_obj);
                                }
                                if (apo) pgb_obj_free(ap);
                            }
                        }
                        if (ro) pgb_obj_free(rect);
                    }
                }
                if (a_o) pgb_obj_free(ann);
            }
        }
        if (an_o) pgb_obj_free(annots);
        pgb_surf_restore_clip(&surf, saved_page_clip);
    }

    pgb_later_free(rc.later);
    pgb_paper_free(rc.paper);
    free_ir_pool(&rc);
    pgb_inside_end(&surf);
    kept_planes_free(doc);
    plane_pool_free(doc);
    pgb_pat_layers_free(doc);
    pgb_clip_lt_free(rc.lt);
    free(rc.dot_mask);
    free(rc.hair_room.p);
    free(rc.specks);
    free(rc.specks_in);
    free(rc.speck_tab);
    free(rc.stroke_batch);
    free(rc.str_more);
    free(rc.md_flushed);
    free(rc.ink_fine);
    pgb_surface_free(&rc.t3_obj);
    gs_stack_free(&rc);
    mask_ref_release(rc.clip_ref);
    clear_cached_font(&rc);
    pgb_path_free(&rc.path);
    pgb_path_free(&rc.text_clip_path);
    doc->reach_enabled=false;
    free(doc->reach);
    doc->reach=NULL;
    doc->page_res = NULL;
    pgb_page_resolved_free(&pr);
    return doc->shape_failed || rc.field_error ? -1 : 0;
}

/* ISO 32000-1 §11.4.7: every page is an isolated transparency group initialized transparent and composited over the
 * page backdrop at the end. Direct painting over opaque paper is exact iff every reachable blend mode commutes
 * affinely with that backdrop (Normal/Compatible always, and Multiply over pure white) and no non-isolated knockout
 * group depends on the page backdrop. Pages without such modes pay nothing. */
static bool resources_blend_with_paper(pgb_doc *doc, const pgb_obj *res, bool white_paper,
                                       int *visited, int *n_vis, int depth) {
    if (!res) return false;
    if (depth > 24) return true;
    bool ro = false;
    pgb_obj *r = pgb_resolve(doc, (pgb_obj *)res, &ro);
    if (!r || r->type != PGB_OBJ_DICT) {
        if (ro) pgb_obj_free(r);
        return false;
    }

    bool found = false;
    bool eo = false;
    pgb_obj *egs = pgb_resolve(doc, pgb_dict_get(r, "ExtGState"), &eo);
    if (egs && egs->type == PGB_OBJ_DICT) {
        if (egs->u.dict.len > 256) {
            found = true;
        } else {
            for (size_t i = 0; i < egs->u.dict.len && !found; i++) {
                bool o = false, bo = false;
                pgb_obj *gs = pgb_resolve(doc, egs->u.dict.items[i].val, &o);
                pgb_obj *bm = gs && gs->type == PGB_OBJ_DICT ? pgb_resolve(doc, pgb_dict_get(gs, "BM"), &bo) : NULL;
                const char *const n = blend_mode_name(doc, bm);
                if (n) {
                    pgb_blend_mode m = pgb_parse_blend_mode(n);
                    if (m != PGB_BM_NORMAL && !(white_paper && m == PGB_BM_MULTIPLY)) found = true;
                }
                if (bo) pgb_obj_free(bm);
                if (o) pgb_obj_free(gs);
            }
        }
    }
    if (eo) pgb_obj_free(egs);

    if (!found) {
        bool po = false;
        pgb_obj *pats = pgb_resolve(doc, pgb_dict_get(r, "Pattern"), &po);
        if (pats && pats->type == PGB_OBJ_DICT) {
            if (pats->u.dict.len > 256) {
                found = true;
            } else {
                for (size_t i = 0; i < pats->u.dict.len && !found; i++) {
                    pgb_obj *pref = pats->u.dict.items[i].val;
                    int pnum = (pref && pref->type == PGB_OBJ_REF) ? pref->u.ref.num : 0;
                    if (pnum > 0) {
                        bool seen = false;
                        for (int vi = 0; vi < *n_vis; vi++) {
                            if (visited[vi] == pnum) { seen = true; break; }
                        }
                        if (seen) continue;
                        if (*n_vis >= 64) { found = true; break; }
                        visited[(*n_vis)++] = pnum;
                    }
                    bool pto = false;
                    pgb_obj *pat = pgb_resolve(doc, pref, &pto);
                    if (pat && pat->type == PGB_OBJ_STREAM) {
                        int64_t ptype = 0;
                        pgb_obj_as_int(pgb_dict_val(doc, pat, "PatternType"), &ptype);
                        if (ptype == 1) {
                            pgb_obj *pres = pgb_dict_get(pat, "Resources");
                            if (pres && resources_blend_with_paper(doc, pres, white_paper, visited, n_vis, depth + 1)) {
                                found = true;
                            }
                        }
                    }
                    if (pto) pgb_obj_free(pat);
                }
            }
        }
        if (po) pgb_obj_free(pats);
    }

    if (!found) {
        bool xo_o = false;
        pgb_obj *xod = pgb_resolve(doc, pgb_dict_get(r, "XObject"), &xo_o);
        if (xod && xod->type == PGB_OBJ_DICT) {
            if (xod->u.dict.len > 256) {
                found = true;
            } else {
                for (size_t i = 0; i < xod->u.dict.len && !found; i++) {
                    pgb_obj *xref = xod->u.dict.items[i].val;
                    int xnum = (xref && xref->type == PGB_OBJ_REF) ? xref->u.ref.num : 0;
                    if (xnum > 0) {
                        bool seen = false;
                        for (int vi = 0; vi < *n_vis; vi++) {
                            if (visited[vi] == xnum) { seen = true; break; }
                        }
                        if (seen) continue;
                    }
                    bool co = false;
                    pgb_obj *child = pgb_resolve(doc, xref, &co);
                    if (child && child->type == PGB_OBJ_STREAM) {
                        pgb_obj *st = pgb_dict_val(doc, child, "Subtype");
                        if (st && st->type == PGB_OBJ_NAME && strcmp(st->u.name, "Form") == 0) {
                            bool iso = false, ko = false;
                            bool cgo = false;
                            pgb_obj *cgrp = pgb_resolve(doc, pgb_dict_get(child, "Group"), &cgo);
                            if (cgrp && cgrp->type == PGB_OBJ_DICT) {
                                pgb_obj *io = pgb_dict_val(doc, cgrp, "I");
                                if (io && io->type == PGB_OBJ_BOOL) iso = io->u.b;
                                pgb_obj *kobj = pgb_dict_val(doc, cgrp, "K");
                                if (kobj && kobj->type == PGB_OBJ_BOOL) ko = kobj->u.b;
                            }
                            if (cgo) pgb_obj_free(cgrp);

                            if (!iso) {
                                if (ko) {
                                    found = true;
                                } else {
                                    if (xnum > 0) {
                                        if (*n_vis >= 64) { found = true; }
                                        else visited[(*n_vis)++] = xnum;
                                    }
                                    pgb_obj *cres = !found ? pgb_dict_get(child, "Resources") : NULL;
                                    if (cres && resources_blend_with_paper(doc, cres, white_paper, visited, n_vis, depth + 1)) {
                                        found = true;
                                    }
                                }
                            }
                        }
                    }
                    if (co) pgb_obj_free(child);
                }
            }
        }
        if (xo_o) pgb_obj_free(xod);
    }

    if (ro) pgb_obj_free(r);
    return found;
}

static bool page_blends_with_paper(pgb_doc *doc, int page_index, uint32_t bg_rgba) {
    pgb_page_resolved pr;
    if (pgb_resolve_page(doc, page_index, &pr) != 0) return false;
    bool white_paper = (bg_rgba == 0xFFFFFFFFu);
    bool found = !white_paper && pgb_dict_get(pr.page_dict, "Annots") != NULL;
    if (!found) {
        const pgb_obj *res = pr.resources ? pr.resources : pgb_dict_get(pr.page_dict, "Resources");
        int visited[64];
        int n_vis = 0;
        found = resources_blend_with_paper(doc, res, white_paper, visited, &n_vis, 0);
    }
    pgb_page_resolved_free(&pr);
    return found;
}

typedef struct paper_comp_ctx {
    uint8_t *rgba;
    int w, h;
    uint32_t bg_rgba;
    uint32_t paper[4];
} paper_comp_ctx;

static void paper_comp_row_task(int y, int wid, void *arg) {
    (void)wid;
    const paper_comp_ctx *c = (const paper_comp_ctx *)arg;
    uint8_t *p = c->rgba + (size_t)y * (size_t)c->w * 4u;
    int x = 0, w = c->w;
    if (c->bg_rgba == 0xFFFFFFFFu) {
#if PGB_AVX2
        const __m256i c255 = _mm256_set1_epi32(255);
        for (; x + 8 <= w; x += 8, p += 32) {
            __m256i px = _mm256_loadu_si256((const __m256i *)p);
            __m256i inv = _mm256_sub_epi32(c255, _mm256_srli_epi32(px, 24));
            inv = _mm256_or_si256(inv, _mm256_slli_epi32(inv, 8));
            inv = _mm256_or_si256(inv, _mm256_slli_epi32(inv, 16));
            _mm256_storeu_si256((__m256i *)p, _mm256_adds_epu8(px, inv));
        }
#elif defined(__SSE2__)
        const __m128i c255 = _mm_set1_epi32(255);
        for (; x + 4 <= w; x += 4, p += 16) {
            __m128i px = _mm_loadu_si128((const __m128i *)p);
            __m128i inv = _mm_sub_epi32(c255, _mm_srli_epi32(px, 24));
            inv = _mm_or_si128(inv, _mm_slli_epi32(inv, 8));
            inv = _mm_or_si128(inv, _mm_slli_epi32(inv, 16));
            _mm_storeu_si128((__m128i *)p, _mm_adds_epu8(px, inv));
        }
#elif PGB_ARM64
        static const uint8_t k_idx_a[16] = { 3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15 };
        const uint8x16_t idx_a = vld1q_u8(k_idx_a);
        const uint8x16_t c255 = vdupq_n_u8(255u);
        for (; x + 4 <= w; x += 4, p += 16) {
            uint8x16_t px = vld1q_u8(p);
            uint8x16_t inv = vsubq_u8(c255, vqtbl1q_u8(px, idx_a));
            vst1q_u8(p, vqaddq_u8(px, inv));
        }
#endif
        for (; x < w; x++, p += 4) {
            uint32_t inv = 255u - p[3];
            if (!inv) continue;
            uint32_t r = p[0] + inv, g = p[1] + inv, b = p[2] + inv;
            p[0] = (uint8_t)(r > 255u ? 255u : r);
            p[1] = (uint8_t)(g > 255u ? 255u : g);
            p[2] = (uint8_t)(b > 255u ? 255u : b);
            p[3] = 255u;
        }
        return;
    }
    const uint32_t p0 = c->paper[0], p1 = c->paper[1], p2 = c->paper[2], p3 = c->paper[3];
    for (; x < w; x++, p += 4) {
        uint32_t inv = 255u - p[3];
        if (!inv) continue;
        uint32_t t0 = p0 * inv + 128u, v0 = p[0] + ((t0 + (t0 >> 8)) >> 8);
        uint32_t t1 = p1 * inv + 128u, v1 = p[1] + ((t1 + (t1 >> 8)) >> 8);
        uint32_t t2 = p2 * inv + 128u, v2 = p[2] + ((t2 + (t2 >> 8)) >> 8);
        uint32_t t3 = p3 * inv + 128u, v3 = p[3] + ((t3 + (t3 >> 8)) >> 8);
        p[0] = (uint8_t)(v0 > 255u ? 255u : v0);
        p[1] = (uint8_t)(v1 > 255u ? 255u : v1);
        p[2] = (uint8_t)(v2 > 255u ? 255u : v2);
        p[3] = (uint8_t)(v3 > 255u ? 255u : v3);
    }
}

int pgb_render_page_internal(pgb_doc *doc, int page_index, int w, int h,
                             uint32_t bg_rgba, int nthreads, uint8_t *out_rgba) {
    bool layer = (bg_rgba & 0xFFu) != 0 && page_blends_with_paper(doc, page_index, bg_rgba);
    int rc = render_page_on(doc, page_index, w, h, layer ? 0u : bg_rgba, nthreads, out_rgba);
    if (!layer || w <= 0 || h <= 0) return rc;
    paper_comp_ctx ctx = {
        .rgba = out_rgba, .w = w, .h = h, .bg_rgba = bg_rgba,
        .paper = { bg_rgba >> 24, (bg_rgba >> 16) & 0xFFu, (bg_rgba >> 8) & 0xFFu, bg_rgba & 0xFFu }
    };
    pgb_parallel_for_work(h, nthreads, (uint64_t)w * (uint64_t)h / 4u, paper_comp_row_task, &ctx);
    return rc;
}
