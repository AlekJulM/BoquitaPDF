#include "pgb_internal.h"
#include "pgb_font_tables.h"
#include <sched.h>
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

/* ============================================================================
 * Pure-C11 ISO 32000-1 Embedded & Standard-14 Font Engine:
 *   - Standard-14 Type 1 fonts (exact AFM metrics, WinAnsi/MacRoman/Standard
 *     encodings, /Widths overrides, solid filled vector outlines)
 *   - Type 3 fonts (/CharProcs content streams with recursion guard)
 *   - TrueType fonts (/FontFile2 SFNT: head/maxp/loca/glyf/cmap/hhea/hmtx)
 *   - Type 0 composite fonts (CIDFontType2 & CIDFontType0, embedded CMap
 *     streams, Identity-H/V, WMode 0/1, /W, /DW, /W2, /DW2, CIDToGIDMap)
 *   - CFF / Type1C fonts (/FontFile3 & OpenType CFF: Type2 CharStrings)
 *   - Type 1 fonts (/FontFile: eexec decrypt, CharStrings, Type1 CS)
 *   - Full ISO §9.3.6 Text Rendering Modes 0..7 (fill/stroke/clip_out)
 * Zero third-party dependencies, 100% bounds-checked against hostile inputs.
 * ============================================================================ */

/* Refcounted cache of decoded embedded font programs (read-only across text runs and threads). */
typedef struct pgb_font_buf {
    atomic_int refs;
    uint8_t *data;
    size_t len;
} pgb_font_buf;

enum { KEPT_PROGRAMS = 64, KEPT_ROOM = 32 << 20 };
static struct {
    uint64_t doc;
    uint32_t num;
    pgb_font_buf *buf;
} g_kept[KEPT_PROGRAMS];
static size_t g_kept_room;
static unsigned g_kept_next;
static pthread_mutex_t g_kept_mu = PTHREAD_MUTEX_INITIALIZER;

static inline void kept_buf_put(pgb_font_buf *b) {
    if (!b) return;
    if (atomic_fetch_sub_explicit(&b->refs, 1, memory_order_acq_rel) == 1) {
        free(b->data);
        free(b);
    }
}

static pgb_font_buf *kept_program_get(pgb_doc *doc, const pgb_obj *stm) {
    if (!stm || stm->type != PGB_OBJ_STREAM) return NULL;
    const uint32_t num = stm->u.stm.obj_num > 0 ? (uint32_t)stm->u.stm.obj_num : 0u;
    if (num) {
        pthread_mutex_lock(&g_kept_mu);
        for (int i = 0; i < KEPT_PROGRAMS; i++) {
            pgb_font_buf *b = g_kept[i].buf;
            if (b && g_kept[i].doc == (uint64_t)doc->uid && g_kept[i].num == num) {
                atomic_fetch_add_explicit(&b->refs, 1, memory_order_relaxed);
                pthread_mutex_unlock(&g_kept_mu);
                return b;
            }
        }
        pthread_mutex_unlock(&g_kept_mu);
    }
    uint8_t *raw = NULL;
    size_t len = 0;
    if (pgb_decode_font(doc, stm, &raw, &len) != 0) return NULL;
    pgb_font_buf *b = (pgb_font_buf *)malloc(sizeof(*b));
    if (!b) { free(raw); return NULL; }
    atomic_init(&b->refs, 1);
    b->data = raw;
    b->len = len;
    if (num && raw && len > 0 && len <= KEPT_ROOM / 4) {
        pgb_font_buf *evicted[KEPT_PROGRAMS];
        int n_ev = 0;
        pthread_mutex_lock(&g_kept_mu);
        bool dup = false;
        for (int i = 0; i < KEPT_PROGRAMS; i++) {
            if (g_kept[i].buf && g_kept[i].doc == (uint64_t)doc->uid && g_kept[i].num == num) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            bool stored = false;
            for (int tries = 0; tries < KEPT_PROGRAMS && !stored; tries++) {
                const unsigned idx = g_kept_next++ % KEPT_PROGRAMS;
                if (g_kept[idx].buf) {
                    g_kept_room -= g_kept[idx].buf->len;
                    evicted[n_ev++] = g_kept[idx].buf;
                    g_kept[idx].buf = NULL;
                }
                if (g_kept_room + len <= KEPT_ROOM) {
                    atomic_fetch_add_explicit(&b->refs, 1, memory_order_relaxed);
                    g_kept[idx].doc = (uint64_t)doc->uid;
                    g_kept[idx].num = num;
                    g_kept[idx].buf = b;
                    g_kept_room += len;
                    stored = true;
                }
            }
        }
        pthread_mutex_unlock(&g_kept_mu);
        for (int i = 0; i < n_ev; i++) kept_buf_put(evicted[i]);
    }
    return b;
}

void pgb_font_cache_drop_doc(uint64_t doc_uid) {
    pgb_font_buf *dropped[KEPT_PROGRAMS];
    int n_drop = 0;
    pthread_mutex_lock(&g_kept_mu);
    for (int i = 0; i < KEPT_PROGRAMS; i++) {
        if (g_kept[i].buf && g_kept[i].doc == doc_uid) {
            g_kept_room -= g_kept[i].buf->len;
            dropped[n_drop++] = g_kept[i].buf;
            g_kept[i].buf = NULL;
        }
    }
    pthread_mutex_unlock(&g_kept_mu);
    for (int i = 0; i < n_drop; i++) kept_buf_put(dropped[i]);
}

static inline uint16_t rd_u16be(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
}
static inline int16_t rd_i16be(const uint8_t *p) {
    return (int16_t)rd_u16be(p);
}
static inline uint32_t rd_u32be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  |  (uint32_t)p[3];
}
static inline int32_t rd_i32be(const uint8_t *p) {
    return (int32_t)rd_u32be(p);
}

/* ============================================================================
 * Standard Encodings (ISO 32000-1 Annex D: WinAnsi, MacRoman, Standard)
 * ============================================================================ */
/* Glyph name -> Unicode via the Adobe Glyph List, plus the uniXXXX / uXXXXXX forms and ".suffix" variants. */
static uint32_t glyph_name_to_unicode(const char *gn) {
    if (!gn || !gn[0] || gn[0] == '.') return 0;
    char base[64];
    size_t n = 0;
    while (gn[n] && gn[n] != '.' && n + 1 < sizeof(base)) { base[n] = gn[n]; n++; }
    base[n] = '\0';
    size_t lo = 0, hi = sizeof(k_agl) / sizeof(k_agl[0]);
    while (lo < hi) {
        size_t mid = (lo + hi) / 2u;
        int c = strcmp(base, k_agl[mid].name);
        if (c == 0) return k_agl[mid].cp;
        if (c < 0) hi = mid; else lo = mid + 1u;
    }
    const char *hex = NULL;
    size_t ndig = 0;
    if (n >= 7 && memcmp(base, "uni", 3) == 0) { hex = base + 3; ndig = 4; }
    else if (n >= 5 && n <= 7 && base[0] == 'u') { hex = base + 1; ndig = n - 1; }
    if (!hex) return 0;
    uint32_t cp = 0;
    for (size_t i = 0; i < ndig; i++) {
        char ch = hex[i];
        int v = (ch >= '0' && ch <= '9') ? ch - '0' : (ch >= 'A' && ch <= 'F') ? ch - 'A' + 10 : -1;
        if (v < 0) return 0;
        cp = cp * 16u + (uint32_t)v;
    }
    return cp <= 0x10FFFFu ? cp : 0;
}

/* Names that some producers make up from the number of the glyph (/g5167, /gid12, /glyph7). 0 if it is not one */
static uint16_t glyph_name_number(const char *gn, uint16_t num_glyphs) {
    static const char *const pre[] = { "glyph", "gid", "g" };
    for (size_t i = 0; i < 3; i++) {
        size_t n = strlen(pre[i]);
        if (strncmp(gn, pre[i], n) != 0) continue;
        uint32_t v = 0;
        const char *p = gn + n;
        if (!*p) return 0;
        for (; *p >= '0' && *p <= '9' && v <= 0xFFFFu; p++) v = v * 10u + (uint32_t)(*p - '0');
        return (*p == '\0' && v < num_glyphs) ? (uint16_t)v : 0;
    }
    return 0;
}

static const char *const *named_encoding(const pgb_obj *o) {
    if (!o || o->type != PGB_OBJ_NAME) return NULL;
    if (strcmp(o->u.name, "WinAnsiEncoding") == 0) return k_enc_winansi;
    if (strcmp(o->u.name, "MacRomanEncoding") == 0) return k_enc_macroman;
    if (strcmp(o->u.name, "StandardEncoding") == 0) return k_enc_standard;
    return NULL;
}

/* Resolve a PDF /Encoding (name or dict with /BaseEncoding + /Differences) to the glyph name of `code`.
 * `implicit` is the base used when the PDF names none (ISO 32000-1 Table 114: the font program's own
 * encoding); NULL makes the function return NULL in that case so the caller can ask the font. */
static const char *lookup_encoding_name_base(pgb_doc *doc, pgb_obj *enc_raw, uint8_t code,
                                             const char *const *implicit, char *buf, size_t buf_cap) {
    const char *const *base = implicit;
    buf[0] = '\0';
    if (enc_raw) {
        bool eo = false;
        pgb_obj *enc = pgb_resolve_kept(doc, enc_raw, &eo);
        const char *const *named = NULL;
        if (enc && enc->type == PGB_OBJ_NAME) {
            named = named_encoding(enc);
        } else if (enc && enc->type == PGB_OBJ_DICT) {
            bool bo = false;
            pgb_obj *be = pgb_resolve_kept(doc, pgb_dict_get(enc, "BaseEncoding"), &bo);
            named = named_encoding(be);
            if (bo) pgb_obj_free(be);
            bool do_ = false;
            pgb_obj *diffs = pgb_resolve_kept(doc, pgb_dict_get(enc, "Differences"), &do_);
            if (diffs && diffs->type == PGB_OBJ_ARRAY) {
                int64_t cur_code = -1;
                for (size_t i = 0; i < diffs->u.arr.len; i++) {
                    pgb_obj *it = diffs->u.arr.items[i];
                    int64_t iv;
                    if (pgb_obj_as_int(it, &iv)) {
                        cur_code = iv;
                    } else if (it && it->type == PGB_OBJ_NAME && cur_code >= 0 && cur_code < 256) {
                        if (cur_code == (int64_t)code) snprintf(buf, buf_cap, "%s", it->u.name);
                        cur_code++;
                    }
                }
            }
            if (do_) pgb_obj_free(diffs);
        }
        if (named) base = named;
        if (eo) pgb_obj_free(enc);
    }
    if (buf[0]) return buf;
    return base ? base[code] : NULL;
}

static const char *lookup_encoding_name(pgb_doc *doc, pgb_obj *enc_raw, uint8_t code,
                                        char *buf, size_t buf_cap) {
    return lookup_encoding_name_base(doc, enc_raw, code, k_enc_winansi, buf, buf_cap);
}

/* A number of an array, also when it is a reference */
static bool array_num(pgb_doc *doc, const pgb_obj *arr, size_t i, double *out) {
    bool o = false;
    pgb_obj *v = pgb_resolve(doc, arr->u.arr.items[i], &o);
    bool ok = pgb_obj_as_num(v, out);
    if (o) pgb_obj_free(v);
    return ok;
}

/* Width of the codes that /Widths leaves out (ISO 32000-1 Table 122: 0 unless the descriptor says otherwise) */
static double missing_width(pgb_doc *doc, const pgb_obj *font_dict) {
    double w = 0.0;
    bool fo = false;
    pgb_obj *fd = pgb_resolve_kept(doc, pgb_dict_get(font_dict, "FontDescriptor"), &fo);
    if (fd && fd->type == PGB_OBJ_DICT) pgb_obj_as_num(pgb_dict_val(doc, fd, "MissingWidth"), &w);
    if (fo) pgb_obj_free(fd);
    return w;
}

static bool lookup_pdf_width_opt(pgb_doc *doc, const pgb_obj *font_dict, uint8_t code, double *out_w) {
    int64_t fc = 0;
    if (!pgb_obj_as_int(pgb_dict_val(doc, font_dict, "FirstChar"), &fc)) return false;
    pgb_obj *w_raw = pgb_dict_get(font_dict, "Widths");
    if (!w_raw) return false;
    bool wo = false;
    pgb_obj *warr = pgb_resolve_kept(doc, w_raw, &wo);
    bool found = false;
    if (warr && warr->type == PGB_OBJ_ARRAY) {
        int idx = (int)code - (int)fc;
        found = idx >= 0 && (size_t)idx < warr->u.arr.len && array_num(doc, warr, (size_t)idx, out_w);
        if (!found && warr->u.arr.len > 0) {
            *out_w = missing_width(doc, font_dict);
            found = true;
        }
    }
    if (wo) pgb_obj_free(warr);
    return found;
}

static double lookup_pdf_width(pgb_doc *doc, const pgb_obj *font_dict, uint8_t code, double def_w) {
    double w = def_w;
    if (lookup_pdf_width_opt(doc, font_dict, code, &w)) return w;
    return def_w;
}

/* ============================================================================
 * Shared Text Rendering Mode Output Dispatcher (ISO 32000-1 §9.3.6 Tr 0..7)
 * `dev_path` is in device coordinates (already transformed by glyph_to_dev).
 * ============================================================================ */
static void append_path_subpaths(pgb_path *dst, const pgb_path *src) {
    for (size_t si = 0; si < src->subs_len; si++) {
        const pgb_subpath *sp = &src->subs[si];
        if (sp->count == 0) continue;
        const pgb_pt *pts = src->pts + sp->start;
        pgb_path_moveto(dst, pts[0].x, pts[0].y);
        for (size_t i = 1; i < sp->count; i++) {
            pgb_path_lineto(dst, pts[i].x, pts[i].y);
        }
        if (sp->closed) pgb_path_close(dst);
    }
}

/* Glyph outlines are built in pixels. The chord stays within 0.4 of this, under half a level of ink in 255 */
#define GLYPH_PX_TOL 0.01

enum { GLYPH_PARTS = 64 };

static inline int8_t mat_det_sign(pgb_mat m) {
    double det = m.a * m.d - m.b * m.c;
    return det > 1e-18 ? 1 : (det < -1e-18 ? -1 : 0);
}

static double outline_area(const pgb_path *p, size_t sub) { /* twice, with its sign */
    const pgb_pt *const v = p->pts + p->subs[sub].start;
    double area = 0.0;
    for (uint32_t i = 2; i < p->subs[sub].count; i++) {
        area += ((double)v[i - 1].x - v[0].x) * ((double)v[i].y - v[0].y) - ((double)v[i].x - v[0].x) * ((double)v[i - 1].y - v[0].y);
    }
    return area;
}

static void outline_turn(pgb_path *p, size_t sub) {
    pgb_pt *const v = p->pts + p->subs[sub].start;
    for (uint32_t i = 0, k = p->subs[sub].count; i + 1u < k; i++) {
        const pgb_pt t = v[i];
        v[i] = v[--k];
        v[k] = t;
    }
}

/* Which outlines of a glyph go together: those whose boxes meet. The rest have nothing to do with each other */
static void outlines_part(const pgb_path *p, size_t first_sub, int n, uint8_t *part) {
    float box[GLYPH_PARTS][4];
    for (int i = 0; i < n; i++) {
        const pgb_subpath *const s = &p->subs[first_sub + (size_t)i];
        const pgb_pt *const v = p->pts + s->start;
        float *const b = box[i];
        b[0] = b[1] = INFINITY;
        b[2] = b[3] = -INFINITY;
        for (uint32_t k = 0; k < s->count; k++) {
            b[0] = fminf(b[0], v[k].x); b[1] = fminf(b[1], v[k].y);
            b[2] = fmaxf(b[2], v[k].x); b[3] = fmaxf(b[3], v[k].y);
        }
        part[i] = (uint8_t)i;
        for (int j = 0; j < i; j++) {
            const float *const c = box[j];
            const uint8_t from = part[j], to = part[i];
            if (from == to || !(b[0] < c[2] && c[0] < b[2] && b[1] < c[3] && c[1] < b[3])) continue;
            for (int k = 0; k <= i; k++) if (part[k] == from) part[k] = to;
        }
    }
}

/* A line is filled in one go, and there two glyphs that turn opposite ways would erase each other where they meet: the one just added
 * is turned like those before, each part of it by its own, that does not change its shape. sign: how it turns, or 0 if not known */
static int8_t turn_like_the_line(pgb_path *p, size_t first_sub, int8_t sign) {
    const size_t n = p->subs_len - first_sub;
    const bool still = p->n_bends > 0 || p->n_ctl > 0 || p->has_deferred_cubics;
    uint8_t part[GLYPH_PARTS] = { 0 };
    if (sign == 0 && n > 1 && n <= GLYPH_PARTS) outlines_part(p, first_sub, (int)n, part);
    for (int k = 0; k < (n <= GLYPH_PARTS ? (int)n : 1); k++) {
        double area = sign;
#define OF_PART(i) (n > GLYPH_PARTS || part[i] == k)
        if (sign == 0) for (size_t i = 0; i < n; i++) if (OF_PART(i)) area += outline_area(p, first_sub + i);
        const int8_t turn = area > 0.0 ? 1 : area < 0.0 ? -1 : 0;
        if (p->turn == 0) p->turn = turn;
        if (turn != 0 && turn != p->turn && !still) {
            for (size_t i = 0; i < n; i++) if (OF_PART(i)) outline_turn(p, first_sub + i);
            if (sign != 0) return (int8_t)-sign;
        }
        if (sign != 0) break;
#undef OF_PART
    }
    return sign;
}

static inline void mark_glyph_piece(pgb_path *p, size_t first_sub, uint32_t *piece_id, int8_t dev_sign) {
    if (first_sub >= p->subs_len) return;
    dev_sign = turn_like_the_line(p, first_sub, dev_sign);
    if (dev_sign == 0 || *piece_id >= 65535u) return;
    uint16_t pid = (uint16_t)(*piece_id)++;
    for (size_t si = first_sub; si < p->subs_len; si++) {
        p->subs[si].sign = dev_sign;
        p->subs[si].piece = pid;
    }
}

static inline void text_settle(void);
static inline int text_nthreads(int nthreads);
static bool later_add_glyph_path(pgb_path *dev_path, pgb_surface *surf,
                                 float fr, float fg, float fb, float fa,
                                 pgb_blend_mode bm, const uint8_t *smask);

static void emit_dev_glyph_path(pgb_path *dev_path, pgb_surface *surf,
                                float fr, float fg, float fb, float fa,
                                pgb_blend_mode bm, const uint8_t *smask,
                                int render_mode, pgb_path *clip_out,
                                double stroke_dev_w, int nthreads) {
    pgb_path_ensure_flat(dev_path);
    if (dev_path->subs_len == 0) return;

    if (render_mode == 0 && !clip_out && surf &&
        later_add_glyph_path(dev_path, surf, fr, fg, fb, fa, bm, smask)) {
        return;
    }

    int nt = text_nthreads(nthreads);
    bool do_fill   = (render_mode == 0 || render_mode == 2 || render_mode == 4 || render_mode == 6);
    bool do_stroke = (render_mode == 1 || render_mode == 2 || render_mode == 5 || render_mode == 6);
    if (do_fill || do_stroke) text_settle();
    bool do_clip   = (render_mode >= 4 && render_mode <= 7 && clip_out != NULL);

    if (do_fill && surf) {
        pgb_raster_fill(surf, dev_path, pgb_mat_ident(), false, fr, fg, fb, fa, bm, smask, nt);
    }
    if (do_stroke && surf) {
        double sw = stroke_dev_w > 0.5 ? stroke_dev_w : 1.0;
        pgb_raster_stroke(surf, dev_path, pgb_mat_ident(), sw, 0, 0, 10.0,
                          NULL, 0, 0.0, fr, fg, fb, fa, bm, smask, nt);
    }
    if (do_clip) {
        append_path_subpaths(clip_out, dev_path);
    }
}

/* ============================================================================
 * 0. Standard-14 Built-in Type 1 Font Metrics & Filled Vector Outlines
 *    (ISO 32000-1 §9.6.2.2)
 * ============================================================================ */
typedef enum std14_id {
    STD14_NONE = 0,
    STD14_HELV,
    STD14_HELV_BOLD,
    STD14_HELV_OBL,
    STD14_HELV_BOLDOBL,
    STD14_TIMES,
    STD14_TIMES_BOLD,
    STD14_TIMES_ITAL,
    STD14_TIMES_BOLDITAL,
    STD14_COURIER,
    STD14_COURIER_BOLD,
    STD14_COURIER_OBL,
    STD14_COURIER_BOLDOBL,
    STD14_SYMBOL,
    STD14_ZAPF
} std14_id;

/* Exact Adobe AFM widths for ASCII 32..126 (95 entries each) */
static const uint16_t k_w_helv[95] = {
    278,278,355,556,556,889,667,191,333,333,389,584,278,333,278,278,
    556,556,556,556,556,556,556,556,556,556,278,278,584,584,584,556,
    1015,667,667,722,722,667,611,778,722,278,500,667,556,833,722,778,
    667,778,722,667,611,722,667,944,667,667,611,278,278,278,469,556,
    333,556,556,500,556,556,278,556,556,222,222,500,222,833,556,556,
    556,556,333,500,278,556,500,722,500,500,500,334,260,334,584
};

static const uint16_t k_w_helv_bold[95] = {
    278,333,474,556,556,889,722,238,333,333,389,584,278,333,278,278,
    556,556,556,556,556,556,556,556,556,556,333,333,584,584,584,611,
    975,722,722,722,722,667,611,778,722,278,556,722,611,833,722,778,
    667,778,722,667,611,722,667,944,667,667,611,333,278,333,584,556,
    333,556,611,556,611,556,333,611,611,278,278,556,278,889,611,611,
    611,611,389,556,333,611,556,778,556,556,500,389,280,389,584
};

static const uint16_t k_w_times[95] = {
    250,333,408,500,500,833,778,180,333,333,500,564,250,333,250,278,
    500,500,500,500,500,500,500,500,500,500,278,278,564,564,564,444,
    921,722,667,667,722,611,556,722,722,333,389,722,611,889,722,722,
    556,722,667,556,611,722,722,944,722,722,611,333,278,333,469,500,
    333,444,500,444,500,444,333,500,500,278,278,500,278,778,500,500,
    500,500,333,389,278,500,500,722,500,500,444,480,200,480,541
};

static const uint16_t k_w_times_bold[95] = {
    250,333,555,500,500,1000,833,278,333,333,500,570,250,333,250,278,
    500,500,500,500,500,500,500,500,500,500,333,333,570,570,570,500,
    930,722,667,722,722,667,611,778,778,389,500,778,667,944,722,778,
    611,778,722,556,667,722,722,1000,722,722,667,333,278,333,581,500,
    333,500,556,444,556,444,333,500,556,278,333,556,278,833,556,500,
    556,556,444,389,333,556,500,722,500,500,444,394,220,394,520
};

static const uint16_t k_w_times_ital[95] = {
    250,333,420,500,500,833,778,214,333,333,500,675,250,333,250,278,
    500,500,500,500,500,500,500,500,500,500,333,333,675,675,675,500,
    920,611,611,667,722,611,611,722,722,333,444,667,556,833,667,722,
    611,722,611,500,556,722,611,833,611,556,556,389,278,389,422,500,
    333,500,500,444,500,444,278,500,500,278,278,444,278,722,500,500,
    500,500,389,389,278,500,444,667,444,444,389,400,275,400,541
};

static const uint16_t k_w_times_boldital[95] = {
    250,389,555,500,500,833,778,278,333,333,500,570,250,333,250,278,
    500,500,500,500,500,500,500,500,500,500,333,333,570,570,570,500,
    832,667,667,667,722,667,667,722,778,389,500,667,611,889,722,722,
    611,722,667,556,611,722,667,889,667,611,611,333,278,333,570,500,
    333,500,500,444,500,444,333,500,556,278,278,500,278,778,556,500,
    500,500,389,389,278,556,444,667,500,444,389,348,220,348,570
};

static const char *const k_words_bold[] = { "bold", "black", "heavy", "demi", ",bd", NULL };
static const char *const k_words_italic[] = { "italic", "oblique", "slanted", NULL };
static const char *const k_words_mono[] = { "courier", "mono", "consolas", "typewriter", "fixed", NULL };
static const char *const k_words_sans[] = { "sans", "arial", "helvetica", "verdana", "tahoma", "calibri", "gothic", NULL };
static const char *const k_words_serif[] = { "times", "serif", "roman", "georgia", "garamond", "palatino", "bookman",
                                             "cambria", "century", "schoolbook", "minion", "caslon", "baskerville", "antiqua", NULL };
static const char *const k_words_symbol[] = { "symbolmt", "symbol,", "symbol-", NULL };
static const char *const k_words_dingbats[] = { "dingbats", NULL };

static bool has_any_word(const char *name, const char *const *words) {
    for (; *words; words++) {
        size_t n = strlen(*words);
        for (const char *p = name; *p; p++) {
            size_t k = 0;
            while (k < n && p[k] && (char)(p[k] | ((p[k] >= 'A' && p[k] <= 'Z') ? 0x20 : 0)) == (*words)[k]) k++;
            if (k == n) return true;
        }
    }
    return false;
}

static std14_id match_std14_font(const char *base_name, int64_t flags) {
    if (!base_name || !base_name[0]) return STD14_HELV;
    /* Strip subset prefix ABCDEF+ if any */
    const char *p = base_name;
    if (strlen(p) > 7 && p[6] == '+') p += 7;

    if (strcmp(p, "Helvetica") == 0 || strcmp(p, "Arial") == 0 || strcmp(p, "ArialMT") == 0)
        return STD14_HELV;
    if (strcmp(p, "Helvetica-Bold") == 0 || strcmp(p, "Arial-Bold") == 0 || strcmp(p, "Arial-BoldMT") == 0)
        return STD14_HELV_BOLD;
    if (strcmp(p, "Helvetica-Oblique") == 0 || strcmp(p, "Helvetica-Italic") == 0 || strcmp(p, "Arial-ItalicMT") == 0)
        return STD14_HELV_OBL;
    if (strcmp(p, "Helvetica-BoldOblique") == 0 || strcmp(p, "Helvetica-BoldItalic") == 0 || strcmp(p, "Arial-BoldItalicMT") == 0)
        return STD14_HELV_BOLDOBL;
    if (strcmp(p, "Times-Roman") == 0 || strcmp(p, "TimesNewRoman") == 0 || strcmp(p, "TimesNewRomanPSMT") == 0)
        return STD14_TIMES;
    if (strcmp(p, "Times-Bold") == 0 || strcmp(p, "TimesNewRoman-Bold") == 0 || strcmp(p, "TimesNewRomanPS-BoldMT") == 0)
        return STD14_TIMES_BOLD;
    if (strcmp(p, "Times-Italic") == 0 || strcmp(p, "TimesNewRoman-Italic") == 0 || strcmp(p, "TimesNewRomanPS-ItalicMT") == 0)
        return STD14_TIMES_ITAL;
    if (strcmp(p, "Times-BoldItalic") == 0 || strcmp(p, "TimesNewRoman-BoldItalic") == 0 || strcmp(p, "TimesNewRomanPS-BoldItalicMT") == 0)
        return STD14_TIMES_BOLDITAL;
    if (strcmp(p, "Courier") == 0 || strcmp(p, "CourierNew") == 0 || strcmp(p, "CourierNewPSMT") == 0)
        return STD14_COURIER;
    if (strcmp(p, "Courier-Bold") == 0 || strcmp(p, "CourierNew-Bold") == 0 || strcmp(p, "CourierNewPS-BoldMT") == 0)
        return STD14_COURIER_BOLD;
    if (strcmp(p, "Courier-Oblique") == 0 || strcmp(p, "Courier-Italic") == 0 || strcmp(p, "CourierNew-Italic") == 0)
        return STD14_COURIER_OBL;
    if (strcmp(p, "Courier-BoldOblique") == 0 || strcmp(p, "Courier-BoldItalic") == 0 || strcmp(p, "CourierNew-BoldItalic") == 0)
        return STD14_COURIER_BOLDOBL;
    if (strcmp(p, "Symbol") == 0) return STD14_SYMBOL;
    if (strcmp(p, "ZapfDingbats") == 0) return STD14_ZAPF;

    /* Any other name: style and family from the words in it, helped by /Flags (ISO 32000-1 Table 123) */
    bool bold = has_any_word(p, k_words_bold) || (flags & (1 << 18)) != 0;
    bool ital = has_any_word(p, k_words_italic) || (flags & (1 << 6)) != 0;
    if (has_any_word(p, k_words_symbol)) return STD14_SYMBOL;
    if (has_any_word(p, k_words_dingbats)) return STD14_ZAPF;
    if (has_any_word(p, k_words_mono) || (flags & 1) != 0) {
        if (bold && ital) return STD14_COURIER_BOLDOBL;
        if (bold) return STD14_COURIER_BOLD;
        if (ital) return STD14_COURIER_OBL;
        return STD14_COURIER;
    }
    if (!has_any_word(p, k_words_sans) && (has_any_word(p, k_words_serif) || (flags & 2) != 0)) {
        if (bold && ital) return STD14_TIMES_BOLDITAL;
        if (bold) return STD14_TIMES_BOLD;
        if (ital) return STD14_TIMES_ITAL;
        return STD14_TIMES;
    }
    if (bold && ital) return STD14_HELV_BOLDOBL;
    if (bold) return STD14_HELV_BOLD;
    if (ital) return STD14_HELV_OBL;
    return STD14_HELV;
}

/* Helvetica, Arial, Times and Courier in any style: the substitute has their very widths and shape, so it is never fitted */
static bool is_metric_twin(const char *p) {
    static const char *const family[] = { "Helvetica", "Arial", "TimesNewRoman", "Times", "CourierNew", "Courier" };
    static const char *const style[] = { "BoldOblique", "BoldItalic", "Bold", "Italic", "Oblique", "Roman", "PSMT", "PS", "MT", "-", "," };
    if (strlen(p) > 7 && p[6] == '+') p += 7;
    for (size_t i = 0; i < sizeof(family) / sizeof(family[0]); i++) {
        size_t n = strlen(family[i]);
        if (strncmp(p, family[i], n) != 0) continue;
        const char *q = p + n;
        for (size_t k = 0; *q && k < sizeof(style) / sizeof(style[0]); k++) {
            n = strlen(style[k]);
            if (strncmp(q, style[k], n) == 0) { q += n; k = (size_t)-1; }
        }
        if (!*q) return true;
    }
    return false;
}

static double std14_glyph_width(std14_id id, uint32_t cp) {
    if (id == STD14_COURIER || id == STD14_COURIER_BOLD ||
        id == STD14_COURIER_OBL || id == STD14_COURIER_BOLDOBL) {
        return 600.0;
    }
    if (id == STD14_SYMBOL || id == STD14_ZAPF) {
        return (cp == ' ') ? 250.0 : 600.0;
    }
    if (cp < 32u || cp > 126u) return 556.0;
    uint32_t idx = cp - 32u;
    switch (id) {
    case STD14_HELV:
    case STD14_HELV_OBL:       return (double)k_w_helv[idx];
    case STD14_HELV_BOLD:
    case STD14_HELV_BOLDOBL:   return (double)k_w_helv_bold[idx];
    case STD14_TIMES:          return (double)k_w_times[idx];
    case STD14_TIMES_BOLD:     return (double)k_w_times_bold[idx];
    case STD14_TIMES_ITAL:     return (double)k_w_times_ital[idx];
    case STD14_TIMES_BOLDITAL: return (double)k_w_times_boldital[idx];
    default:                   return (double)k_w_helv[idx];
    }
}


/* TJ adjustments pending for the next text run of this thread */
typedef struct tj_cursor {
    const pgb_tj_adj *adj;
    int n, i;
} tj_cursor;

static _Thread_local tj_cursor g_tj_next;

static _Thread_local struct { bool one; size_t bytes; } g_code;

void pgb_font_set_one_code(bool one) { g_code.one = one; }
size_t pgb_font_code_bytes(void) { return g_code.bytes; }

void pgb_font_set_tj(const pgb_tj_adj *adj, int n) {
    g_tj_next = (tj_cursor){ adj, n, 0 };
}

static tj_cursor tj_begin(void) {
    tj_cursor c = g_tj_next;
    g_tj_next = (tj_cursor){ NULL, 0, 0 };
    return c;
}

/* Pen displacement (text units, before horizontal scaling) due once the first `offset` bytes are shown. */
static inline double tj_take(tj_cursor *c, size_t offset) {
    double v = 0.0;
    while (c->i < c->n && c->adj[c->i].offset <= offset) v += c->adj[c->i++].value;
    return -0.001 * v;
}

/* One glyph of a substitute font: outline in thousandths of an em (owned by the shared cache). */
typedef struct sub_glyph {
    const pgb_path *path;
    double width;
    int8_t sign; /* cached pgb_path_simple_sign(path): -1, 0, +1 */
} sub_glyph;

/* Finds a glyph by name, else by Unicode value, else (code >= 0) through the font's own encoding. */
static bool sub_font_glyph(std14_id sid, const char *name, uint32_t uni, int code, sub_glyph *out);
static void sub_glyph_append(pgb_path *dst, const sub_glyph *gl, std14_id sid, double pdf_w, pgb_mat g2t, pgb_mat t2d, bool fill);
/* The installed font that has the name the PDF asks for, or -1; and one of its glyphs, by Unicode value. */
static int installed_font(const char *base_name);
static bool installed_glyph(int font, uint32_t uni, sub_glyph *out);

/* A word under a pixel high: a band with the ink that Helvetica has on average */
static void tiny_word(pgb_surface *surf, pgb_mat t2d, double u0, double u1, double v, double dev_h,
                      float r, float g, float b, float a, pgb_blend_mode bm, const uint8_t *smask) {
    double x0, y0, x1, y1;
    pgb_mat_apply(t2d, u0, v, &x0, &y0);
    pgb_mat_apply(t2d, u1, v, &x1, &y1);
    if (hypot(x1 - x0, y1 - y0) >= 1e-5) pgb_raster_segment(surf, x0, y0, x1, y1, 0.28 * dev_h, r, g, b, a, bm, smask);
}

/* Thread-local per-font cache for Standard-14 / substitute fonts (kept font_dict only). */
typedef struct std14_cache_slot {
    uint64_t doc_uid;
    const pgb_obj *fdict;
    std14_id sid;
    bool twin;
    int inst;
    const char *const *implicit;
    bool has_warr;
    double pdf_w[256];
    uint8_t pdf_w_ok[256]; /* 0=absent, 1=present from /Widths, 2=missing_width fallback */
    sub_glyph gl[256];
    uint8_t gl_real[256];
    uint8_t gl_have[256];
    uint8_t gl_done[256];
    double width[256];
    bool valid;
    uint64_t stamp;
} std14_cache_slot;

enum { STD14_CACHE_SLOTS = 16 };
static _Thread_local uint64_t g_std14_cache_clock = 0;
static pthread_key_t g_std14_tls_key;
static pthread_once_t g_std14_tls_once = PTHREAD_ONCE_INIT;

static void std14_tls_dtor(void *ptr) { free(ptr); }
static void std14_tls_init_key(void) { pthread_key_create(&g_std14_tls_key, std14_tls_dtor); }

static std14_cache_slot *std14_tls_slots(void) {
    pthread_once(&g_std14_tls_once, std14_tls_init_key);
    std14_cache_slot *slots = (std14_cache_slot *)pthread_getspecific(g_std14_tls_key);
    if (!slots) {
        slots = (std14_cache_slot *)calloc(STD14_CACHE_SLOTS, sizeof(std14_cache_slot));
        if (slots) pthread_setspecific(g_std14_tls_key, slots);
    }
    return slots;
}

static void __attribute__((destructor)) std14_cache_main_cleanup(void) {
    pthread_once(&g_std14_tls_once, std14_tls_init_key);
    std14_cache_slot *slots = (std14_cache_slot *)pthread_getspecific(g_std14_tls_key);
    if (slots) {
        pthread_setspecific(g_std14_tls_key, NULL);
        std14_tls_dtor(slots);
    }
}

static std14_cache_slot *std14_cache_get(pgb_doc *doc, const pgb_obj *font_dict) {
    if (!doc || !font_dict || !pgb_obj_is_kept(doc, font_dict)) return NULL;
    std14_cache_slot *slots = std14_tls_slots();
    if (!slots) return NULL;
    int free_i = -1, lru_i = 0;
    uint64_t lru_t = UINT64_MAX;
    for (int i = 0; i < STD14_CACHE_SLOTS; i++) {
        std14_cache_slot *s = &slots[i];
        if (s->valid && s->doc_uid == doc->uid && s->fdict == font_dict) {
            s->stamp = ++g_std14_cache_clock;
            return s;
        }
        if (!s->valid && free_i < 0) free_i = i;
        if (s->stamp < lru_t) { lru_t = s->stamp; lru_i = i; }
    }
    std14_cache_slot *s = &slots[free_i >= 0 ? free_i : lru_i];
    memset(s, 0, sizeof(*s));
    pgb_obj *bf = pgb_dict_get(font_dict, "BaseFont");
    const char *bname = (bf && bf->type == PGB_OBJ_NAME) ? bf->u.name : "Helvetica";
    int64_t flags = 0;
    bool fo = false;
    pgb_obj *fdsc = pgb_resolve_kept(doc, pgb_dict_get(font_dict, "FontDescriptor"), &fo);
    if (fdsc) pgb_obj_as_int(pgb_dict_val(doc, fdsc, "Flags"), &flags);
    if (fo) pgb_obj_free(fdsc);
    s->doc_uid = doc->uid;
    s->fdict = font_dict;
    s->sid = match_std14_font(bname, flags);
    s->twin = is_metric_twin(bname);
    s->inst = -2;
    pgb_obj *sub_o = pgb_dict_get(font_dict, "Subtype");
    bool is_tt = sub_o && sub_o->type == PGB_OBJ_NAME && strcmp(sub_o->u.name, "TrueType") == 0;
    pgb_obj *enc_raw = pgb_dict_get(font_dict, "Encoding");
    s->implicit = s->sid == STD14_SYMBOL ? k_enc_symbol : s->sid == STD14_ZAPF ? k_enc_dingbats
                  : (is_tt && enc_raw ? k_enc_winansi : k_enc_standard);
    int64_t fc = 0;
    if (pgb_obj_as_int(pgb_dict_val(doc, font_dict, "FirstChar"), &fc)) {
        pgb_obj *w_raw = pgb_dict_get(font_dict, "Widths");
        if (w_raw) {
            bool wo = false;
            pgb_obj *warr = pgb_resolve_kept(doc, w_raw, &wo);
            if (warr && warr->type == PGB_OBJ_ARRAY) {
                s->has_warr = true;
                double miss_w = warr->u.arr.len > 0 ? missing_width(doc, font_dict) : -1.0;
                for (int code = 0; code < 256; code++) {
                    int idx = code - (int)fc;
                    double wv = 0.0;
                    if (idx >= 0 && (size_t)idx < warr->u.arr.len) {
                        if (array_num(doc, warr, (size_t)idx, &wv)) {
                            s->pdf_w[code] = wv;
                            s->pdf_w_ok[code] = 1;
                        }
                    } else if (miss_w >= 0.0) {
                        s->pdf_w[code] = miss_w;
                        s->pdf_w_ok[code] = 2;
                    }
                }
            }
            if (wo) pgb_obj_free(warr);
        }
    }
    s->valid = true;
    s->stamp = ++g_std14_cache_clock;
    return s;
}

static bool render_std14_text(pgb_doc *doc, const pgb_obj *font_dict,
                              const uint8_t *str, size_t len,
                              double font_size, double tc, double tw, double tz, double trise,
                              pgb_mat tm, pgb_mat ctm, pgb_surface *surf,
                              float fr, float fg, float fb, float fa,
                              pgb_blend_mode bm, const uint8_t *smask,
                              int render_mode, pgb_path *clip_out,
                              double *out_adv_x, double *out_adv_y, int nthreads) {
    tj_cursor tj = tj_begin();
    std14_cache_slot *cs = std14_cache_get(doc, font_dict);
    pgb_obj *bf = font_dict ? pgb_dict_get(font_dict, "BaseFont") : NULL;
    const char *bname = (bf && bf->type == PGB_OBJ_NAME) ? bf->u.name : "Helvetica";
    std14_id sid;
    bool twin;
    if (cs) {
        sid = cs->sid;
        twin = cs->twin;
    } else {
        int64_t flags = 0;
        if (font_dict) {
            bool fo = false;
            pgb_obj *fdsc = pgb_resolve_kept(doc, pgb_dict_get(font_dict, "FontDescriptor"), &fo);
            if (fdsc) pgb_obj_as_int(pgb_dict_val(doc, fdsc, "Flags"), &flags);
            if (fo) pgb_obj_free(fdsc);
        }
        sid = match_std14_font(bname, flags);
        twin = is_metric_twin(bname);
    }
    int inst = cs ? cs->inst : -2; /* not looked for yet */
    pgb_obj *enc_raw = font_dict ? pgb_dict_get(font_dict, "Encoding") : NULL;
    double th = tz * 0.01;
    pgb_mat t2d = pgb_mat_mul(tm, ctm);
    double dev_h = fabs(font_size) * pgb_mat_scale(t2d);
    bool need_clip = (render_mode >= 4 && render_mode <= 7 && clip_out != NULL);

    /* Pre-resolve /FirstChar and /Widths once per string (critical for abismo label throughput!) */
    int64_t fc = 0;
    bool has_warr = false;
    bool wo = false;
    pgb_obj *warr = NULL;
    double miss_w = -1.0;
    if (!cs) {
        if (font_dict && pgb_obj_as_int(pgb_dict_val(doc, font_dict, "FirstChar"), &fc)) {
            pgb_obj *w_raw = pgb_dict_get(font_dict, "Widths");
            if (w_raw) {
                warr = pgb_resolve_kept(doc, w_raw, &wo);
                has_warr = (warr && warr->type == PGB_OBJ_ARRAY);
            }
        }
        miss_w = has_warr && warr->u.arr.len > 0 ? missing_width(doc, font_dict) : -1.0;
    }

    /* Ultra-fast microscopic label path (e.g. abismo < 1.2 px labels when not clipping!) */
    if (!need_clip && tj.n == 0 && render_mode == 0 && dev_h < 1.2 && dev_h > 1e-6 && surf) {
        text_settle();
        double pen_x = 0.0, ink0 = 0.0, ink1 = 0.0;
        bool ink = false;
        for (size_t i = 0; i < len; i++) {
            uint8_t code = str[i];
            double w = std14_glyph_width(sid, code);
            if (cs) {
                if (cs->pdf_w_ok[code]) w = cs->pdf_w[code];
            } else if (has_warr) {
                int idx = (int)code - (int)fc;
                if (idx >= 0 && (size_t)idx < warr->u.arr.len) {
                    array_num(doc, warr, (size_t)idx, &w);
                } else if (miss_w >= 0.0) {
                    w = miss_w;
                }
            }
            double tx = (w * 0.001 * font_size + tc + (code == 0x20 ? tw : 0.0)) * th;
            /* Each word is a band from its first letter to its last; the spaces are empty */
            if (code == 0x20 || code == 0xA0) {
                if (ink) tiny_word(surf, t2d, ink0, ink1, trise + 0.35 * font_size, dev_h, fr, fg, fb, fa, bm, smask);
                ink = false;
            } else {
                if (!ink) ink0 = pen_x;
                ink = true;
                ink1 = pen_x + w * 0.001 * font_size * th;
            }
            pen_x += tx;
        }
        if (ink) tiny_word(surf, t2d, ink0, ink1, trise + 0.35 * font_size, dev_h, fr, fg, fb, fa, bm, smask);
        if (wo) pgb_obj_free(warr);
        if (out_adv_x) *out_adv_x = pen_x;
        if (out_adv_y) *out_adv_y = 0.0;
        return true;
    }

    const char *const *implicit;
    if (cs) {
        implicit = cs->implicit;
    } else {
        pgb_obj *sub_o = font_dict ? pgb_dict_get(font_dict, "Subtype") : NULL;
        bool is_tt = sub_o && sub_o->type == PGB_OBJ_NAME && strcmp(sub_o->u.name, "TrueType") == 0;
        implicit = sid == STD14_SYMBOL ? k_enc_symbol : sid == STD14_ZAPF ? k_enc_dingbats
                   : (is_tt && enc_raw ? k_enc_winansi : k_enc_standard);
    }

    pgb_path dev_path;
    pgb_path_init(&dev_path);
    dev_path.px_tol = GLYPH_PX_TOL;
    if (!clip_out) dev_path.raw_overflow = true;
    bool apart = (render_mode != 3 && len > 0);
    int line_sign = 0;
    size_t prev_sub = 0;
    float reach_prev = -1e30f, reach = -1e30f;
    const double ul = hypot(t2d.a, t2d.b);
    const float ux = ul > 0.0 ? (float)(t2d.a / ul) : 1.0f, uy = ul > 0.0 ? (float)(t2d.b / ul) : 0.0f;
    const int8_t dsign = (int8_t)(mat_det_sign((pgb_mat){ 0.001 * font_size * th, 0.0, 0.0, 0.001 * font_size, 0.0, 0.0 }) *
                                  mat_det_sign(t2d));
    uint32_t piece_id = 1u;
    double pen_x = 0.0;
    for (size_t i = 0; i < len; i++) {
        uint8_t code = str[i];
        sub_glyph gl = { NULL, 0.0, 0 };
        bool real = false, have_gl = false, from_pdf = false;
        double w = 0.0;
        if (cs && cs->gl_done[code]) {
            gl = cs->gl[code];
            real = cs->gl_real[code] != 0;
            have_gl = cs->gl_have[code] != 0;
            from_pdf = cs->pdf_w_ok[code] == 1;
            w = cs->width[code];
        } else {
            char gname[64];
            const char *gn = lookup_encoding_name_base(doc, enc_raw, code, implicit, gname, sizeof(gname));
            const bool own_signs = sid == STD14_SYMBOL || sid == STD14_ZAPF;
            if (inst == -2) {
                inst = installed_font(bname);
                if (cs) cs->inst = inst;
            }
            real = gn && installed_glyph(inst, glyph_name_to_unicode(gn), &gl);
            have_gl = real || sub_font_glyph(sid, gn, gn ? glyph_name_to_unicode(gn) : 0u, gn ? -1 : (int)code, &gl);
            if (!have_gl && own_signs && implicit[code]) { /* asked for with an encoding of letters, that it does not have */
                gn = implicit[code];
                have_gl = sub_font_glyph(sid, gn, glyph_name_to_unicode(gn), -1, &gl);
            }
            uint32_t cp = gn ? glyph_name_to_unicode(gn) : (uint32_t)code;
            double own_w = real ? gl.width : (cp >= 32 && cp <= 126 && !own_signs) ? std14_glyph_width(sid, cp)
                                                               : (have_gl ? gl.width : std14_glyph_width(sid, cp));
            if (gn && strcmp(gn, ".notdef") == 0) own_w = std14_glyph_width(sid, ' '); /* blank, as wide as a space */
            w = own_w;
            if (cs) {
                if (cs->pdf_w_ok[code]) {
                    w = cs->pdf_w[code];
                    from_pdf = (cs->pdf_w_ok[code] == 1);
                }
                cs->gl[code] = gl;
                cs->gl_real[code] = real ? 1 : 0;
                cs->gl_have[code] = have_gl ? 1 : 0;
                cs->width[code] = w;
                cs->gl_done[code] = 1;
            } else if (has_warr) {
                int idx = (int)code - (int)fc;
                if (idx >= 0 && (size_t)idx < warr->u.arr.len) {
                    from_pdf = array_num(doc, warr, (size_t)idx, &w);
                } else if (miss_w >= 0.0) {
                    w = miss_w;
                }
            }
        }
        if (render_mode != 3 && have_gl && gl.path) {
            const size_t first_sub = dev_path.subs_len;
            sub_glyph_append(&dev_path, &gl, real ? STD14_HELV : sid, from_pdf && !twin ? w : 0.0,
                             (pgb_mat){ 0.001 * font_size * th, 0.0, 0.0, 0.001 * font_size, pen_x, trise }, t2d, render_mode == 0);
            if (dev_path.subs_len > first_sub) {
                int sign = (int)gl.sign;
                mark_glyph_piece(&dev_path, first_sub, &piece_id, (int8_t)(sign * dsign));
                if (apart) {
                    if (line_sign == 0) line_sign = sign;
                    apart = sign != 0 && sign == line_sign &&
                            pgb_path_piece_apart(&dev_path, prev_sub, first_sub, ux, uy, &reach_prev, &reach);
                    prev_sub = first_sub;
                }
            }
        }
        pen_x += ((w * 0.001 + tj_take(&tj, i + 1u)) * font_size + tc + (code == 0x20 ? tw : 0.0)) * th;
    }
    if (wo) pgb_obj_free(warr);
    if (out_adv_x) *out_adv_x = pen_x;
    if (out_adv_y) *out_adv_y = 0.0;

    if (dev_path.subs_len > 0) {
        dev_path.simple = apart;
        emit_dev_glyph_path(&dev_path, surf, fr, fg, fb, fa, bm, smask,
                            render_mode, clip_out, dev_h * 0.04, nthreads);
    }
    pgb_path_free(&dev_path);
    return true;
}

/* ============================================================================
 * 1. Type 3 Font Renderer (with thread-local recursion guard for type3_anidado)
 * ============================================================================ */
static _Thread_local int g_t3_rec_depth = 0;

static bool render_type3_text(pgb_doc *doc, const pgb_obj *page_res, const pgb_obj *font_dict,
                              const uint8_t *str, size_t len,
                              double font_size, double tc, double tw, double tz, double trise,
                              pgb_mat tm, pgb_mat ctm,
                              pgb_surface *surf, float r, float g, float b, float alpha,
                              pgb_blend_mode bm, const uint8_t *smask,
                              int render_mode, double *out_adv_x, double *out_adv_y,
                              int nthreads, int depth) {
    tj_cursor tj = tj_begin();
    if (depth > 12 || g_t3_rec_depth > 12) return false;
    g_t3_rec_depth++;

    pgb_mat fm = { 0.001, 0.0, 0.0, 0.001, 0.0, 0.0 };
    pgb_obj *fma = pgb_dict_get(font_dict, "FontMatrix");
    bool fma_o = false;
    fma = pgb_resolve_kept(doc, fma, &fma_o);
    if (fma && fma->type == PGB_OBJ_ARRAY && fma->u.arr.len >= 6) {
        pgb_obj_as_num(pgb_val(doc, fma->u.arr.items[0]), &fm.a);
        pgb_obj_as_num(pgb_val(doc, fma->u.arr.items[1]), &fm.b);
        pgb_obj_as_num(pgb_val(doc, fma->u.arr.items[2]), &fm.c);
        pgb_obj_as_num(pgb_val(doc, fma->u.arr.items[3]), &fm.d);
        pgb_obj_as_num(pgb_val(doc, fma->u.arr.items[4]), &fm.e);
        pgb_obj_as_num(pgb_val(doc, fma->u.arr.items[5]), &fm.f);
    }
    if (fma_o) pgb_obj_free(fma);

    pgb_obj *cprocs = pgb_dict_get(font_dict, "CharProcs");
    bool cp_o = false;
    cprocs = pgb_resolve_kept(doc, cprocs, &cp_o);
    if (!cprocs || cprocs->type != PGB_OBJ_DICT) {
        if (cp_o) pgb_obj_free(cprocs);
        g_t3_rec_depth--;
        return false;
    }

    pgb_obj *fres = pgb_dict_get(font_dict, "Resources");
    bool fr_o = false;
    fres = pgb_resolve(doc, fres, &fr_o);
    const pgb_obj *use_res = fres ? fres : page_res;
    pgb_obj *enc_raw = pgb_dict_get(font_dict, "Encoding");

    double th = tz * 0.01;
    pgb_mat t2d = pgb_mat_mul(tm, ctm);
    double pen_x = 0.0;
    for (size_t i = 0; i < len; i++) {
        if (render_mode != 3 && render_mode != 7 && surf) {
            char gname[64];
            const char *gn = lookup_encoding_name(doc, enc_raw, str[i], gname, sizeof(gname));
            if (gn && gn[0]) {
                pgb_obj *gstm = pgb_dict_get(cprocs, gn);
                bool gs_o = false;
                gstm = pgb_resolve(doc, gstm, &gs_o);
                if (gstm && gstm->type == PGB_OBJ_STREAM) {
                    pgb_font_buf *gb = kept_program_get(doc, gstm);
                    if (gb) {
                        pgb_mat sc = { font_size * th, 0.0, 0.0, font_size, pen_x, trise };
                        pgb_mat g2d = pgb_mat_mul(pgb_mat_mul(fm, sc), t2d);
                        pgb_exec_glyph_stream(doc, use_res, gb->data, gb->len, g2d, surf,
                                              r, g, b, alpha, bm, smask, nthreads, depth + 1);
                        kept_buf_put(gb);
                    }
                }
                if (gs_o) pgb_obj_free(gstm);
            }
        }
        double gw = lookup_pdf_width(doc, font_dict, str[i], 0.0);
        pen_x += ((gw * fm.a + tj_take(&tj, i + 1u)) * font_size + tc + (str[i] == 0x20 ? tw : 0.0)) * th;
    }
    if (out_adv_x) *out_adv_x = pen_x;
    if (out_adv_y) *out_adv_y = 0.0;

    if (fr_o) pgb_obj_free(fres);
    if (cp_o) pgb_obj_free(cprocs);
    g_t3_rec_depth--;
    return true;
}

/* ============================================================================
 * 2. TrueType (SFNT) Parser & Outline Builder (FontFile2 & Type0/CIDFontType2)
 *    + Thread-local decoded stream/table & glyph-area cache (100% general ISO:
 *      eliminates re-inflating & re-parsing embedded TTFs across 100k+ Tj calls!)
 * ============================================================================ */
typedef struct ttf_font {
    const uint8_t *data;
    size_t len;
    uint16_t units_per_em;
    int16_t loca_fmt;
    uint16_t num_glyphs;
    uint16_t num_hmetrics;
    uint32_t loca_off, loca_len;
    uint32_t glyf_off, glyf_len;
    uint32_t cmap_off, cmap_len;
    uint32_t cmap_uni_off, cmap_mac_off, cmap_sym_off, cmap_any_off;
    uint32_t hmtx_off, hmtx_len;
    uint32_t post_off, post_len;
    uint32_t fpgm_off, fpgm_len;
    uint32_t prep_off, prep_len;
    uint32_t cvt_off, cvt_len;
    uint32_t maxp_off, maxp_len;
    bool needs_vm;
} ttf_font;

typedef struct ttf_cache_slot {
    uint64_t doc_uid;
    int stm_obj_num;
    pgb_font_buf *buf;
    const uint8_t *data;
    size_t len;
    ttf_font tf;
    pgb_ttvm *vm;
    bool vm_tried;
    bool valid;
    /* Cmap lookup for ASCII */
    uint16_t ascii_gid[128];
    bool ascii_cached[128];
    uint8_t *glyph_sign; /* 0: not looked at yet; 1, 3: pgb_path_simple_sign + 2; 2: not simple */
    float (*glyph_box)[5]; /* of the simple ones: x0, y0, x1, y1 and signed area, in units of the font */
    _Atomic(pgb_outline_at *) fit[PGB_SIZES]; /* outlines by size and glyph, each made by the first thread that needs it (!tf.needs_vm) */
    /* Cached PDF /Widths array if same font_dict pointer */
    const pgb_obj *last_fdict;
    int first_char;
    double pdf_w[256];
    uint8_t pdf_w_ok[256];
    /* Glyph of each code in a font with /Encoding */
    const pgb_obj *gid_fdict;
    uint16_t code_gid[256];
    uint8_t code_gid_ok[256];
    const pgb_obj *tricky_fdict;
    bool tricky_val;
    uint64_t stamp;
} ttf_cache_slot;

static bool ttf_init(ttf_font *tf, const uint8_t *data, size_t len);

enum { TTF_CACHE_SLOTS = 32 };
static _Thread_local uint64_t g_ttf_cache_clock = 0;

static void ttf_fit_free(ttf_cache_slot *s) {
    for (int k = 0; k < PGB_SIZES; k++) {
        pgb_outline_at *const t = atomic_exchange_explicit(&s->fit[k], NULL, memory_order_relaxed);
        for (uint32_t i = 0; t && i < (uint32_t)s->tf.num_glyphs; i++) free(atomic_load_explicit(&t[i], memory_order_relaxed));
        free(t);
    }
}

static void ttf_cache_slot_clear(ttf_cache_slot *s) {
    pgb_ttvm_free(s->vm);
    kept_buf_put(s->buf);
    free(s->glyph_sign);
    free(s->glyph_box);
    ttf_fit_free(s);
    memset(s, 0, sizeof(*s));
}

/* Free thread-local TTF cache cleanly at thread/process exit so LeakSanitizer reports 0 leaks. */
static pthread_key_t g_ttf_tls_key;
static pthread_once_t g_ttf_tls_once = PTHREAD_ONCE_INIT;

static void ttf_tls_dtor(void *ptr) {
    ttf_cache_slot *slots = (ttf_cache_slot *)ptr;
    if (!slots) return;
    for (int i = 0; i < TTF_CACHE_SLOTS; i++) {
        if (slots[i].valid) ttf_cache_slot_clear(&slots[i]);
    }
    free(slots);
}

static void ttf_tls_init_key(void) {
    pthread_key_create(&g_ttf_tls_key, ttf_tls_dtor);
}

static ttf_cache_slot *ttf_tls_slots(void) {
    pthread_once(&g_ttf_tls_once, ttf_tls_init_key);
    ttf_cache_slot *slots = (ttf_cache_slot *)pthread_getspecific(g_ttf_tls_key);
    if (!slots) {
        slots = (ttf_cache_slot *)calloc(TTF_CACHE_SLOTS, sizeof(ttf_cache_slot));
        if (slots) pthread_setspecific(g_ttf_tls_key, slots);
    }
    return slots;
}

static void __attribute__((destructor)) ttf_cache_main_cleanup(void) {
    pthread_once(&g_ttf_tls_once, ttf_tls_init_key);
    ttf_cache_slot *slots = (ttf_cache_slot *)pthread_getspecific(g_ttf_tls_key);
    if (slots) {
        pthread_setspecific(g_ttf_tls_key, NULL);
        ttf_tls_dtor(slots);
    }
}

/* Look up or decode & parse a FontFile2 stream, keyed by (doc, stm->u.stm.obj_num).
 * Returns cached slot (do NOT free slot->data!) or NULL if uncacheable/invalid. */
static ttf_cache_slot *ttf_cache_get(pgb_doc *doc, const pgb_obj *ff2_stm) {
    if (!ff2_stm || ff2_stm->type != PGB_OBJ_STREAM) return NULL;
    int onum = ff2_stm->u.stm.obj_num;
    if (onum <= 0) return NULL;

    ttf_cache_slot *slots = ttf_tls_slots();
    if (!slots) return NULL;

    int free_i = -1, lru_i = 0;
    uint64_t lru_t = UINT64_MAX;
    for (int i = 0; i < TTF_CACHE_SLOTS; i++) {
        ttf_cache_slot *s = &slots[i];
        if (s->valid && s->doc_uid == doc->uid && s->stm_obj_num == onum) {
            s->stamp = ++g_ttf_cache_clock;
            return s;
        }
        if (!s->valid && free_i < 0) free_i = i;
        if (s->stamp < lru_t) { lru_t = s->stamp; lru_i = i; }
    }

    int idx = (free_i >= 0) ? free_i : lru_i;
    ttf_cache_slot *slot = &slots[idx];
    if (slot->valid) {
        text_settle(); /* it may hold the font of some of it */
        ttf_cache_slot_clear(slot);
    }

    pgb_font_buf *fb = kept_program_get(doc, ff2_stm);
    if (!fb) return NULL;
    if (!ttf_init(&slot->tf, fb->data, fb->len)) {
        kept_buf_put(fb);
        return NULL;
    }
    slot->doc_uid = doc->uid;
    slot->stm_obj_num = onum;
    slot->buf = fb;
    slot->data = fb->data;
    slot->len = fb->len;
    slot->valid = true;
    slot->stamp = ++g_ttf_cache_clock;
    return slot;
}

static bool ttf_find_table(const uint8_t *data, size_t len, const char tag[4],
                           uint32_t *off_out, uint32_t *len_out) {
    if (len < 16) return false;
    /* A collection starts with the offsets of its fonts: the first one is used */
    size_t dir = memcmp(data, "ttcf", 4) == 0 ? rd_u32be(data + 12) : 0;
    if (dir > len - 12) return false;
    uint16_t ntab = rd_u16be(data + dir + 4);
    if (ntab > 256 || dir + 12u + (size_t)ntab * 16u > len) return false;
    for (uint16_t i = 0; i < ntab; i++) {
        const uint8_t *rec = data + dir + 12u + (size_t)i * 16u;
        if (memcmp(rec, tag, 4) == 0) {
            uint32_t off = rd_u32be(rec + 8);
            uint32_t tlen = rd_u32be(rec + 12);
            if ((uint64_t)off + (uint64_t)tlen <= len) {
                *off_out = off;
                *len_out = tlen;
                return true;
            }
        }
    }
    return false;
}

static bool ttf_bytes_contain(const uint8_t *hay, size_t hlen, const uint8_t *ndl, size_t nlen) {
    if (nlen == 0 || nlen > hlen) return false;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        if (memcmp(hay + i, ndl, nlen) == 0) return true;
    }
    return false;
}

static bool ttf_ascii_icontain(const char *hay, size_t hlen, const char *ndl) {
    size_t nlen = strlen(ndl);
    if (nlen == 0 || nlen > hlen) return false;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        size_t j = 0;
        for (; j < nlen; j++) {
            unsigned char a = (unsigned char)hay[i + j];
            unsigned char b = (unsigned char)ndl[j];
            if (a >= 'A' && a <= 'Z') a = (unsigned char)(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = (unsigned char)(b - 'A' + 'a');
            if (a != b) break;
        }
        if (j == nlen) return true;
    }
    return false;
}

/* Families whose outlines rely on TrueType instructions to assemble strokes (same list as FreeType). */
static bool ttf_name_is_tricky_ascii(const char *s, size_t n) {
    if (!s || n == 0) return false;
    static const char *const k_tricky[] = {
        "DFKai-SB", "DFKaiSho-SB", "DFKaiShu", "BiauKai",
        "HuaTianKaiTi", "HuaTianSongTi",
        "Ming(for ISO10646)", "MingLiU", "MingLi43",
        "DLCLiShu", "DLCHayBold", "DLCHayMedium", "DLCFongSung",
        "DLCMingBold", "DLCMingMedium", "DLCKaiMedium", "DLCRoundBold", "DLCSong",
    };
    for (size_t i = 0; i < sizeof(k_tricky) / sizeof(k_tricky[0]); i++) {
        if (ttf_ascii_icontain(s, n, k_tricky[i])) return true;
    }
    /* UTF-8 and Big5 names for DFKai-SB and MingLiU / PMingLiU */
    static const uint8_t k_dfkai_utf8[]  = { 0xE6, 0xA8, 0x99, 0xE6, 0xA5, 0xB7, 0xE9, 0xAB, 0x94 };
    static const uint8_t k_dfkai_big5[]  = { 0xBC, 0xD0, 0xB7, 0xA2, 0xC5, 0xE9 };
    static const uint8_t k_ming_utf8[]   = { 0xE7, 0xB4, 0xB0, 0xE6, 0x98, 0x8E, 0xE9, 0xAB, 0x94 };
    static const uint8_t k_ming_big5[]   = { 0xB2, 0xD3, 0xA9, 0xFA, 0xC5, 0xE9 };
    const uint8_t *u = (const uint8_t *)s;
    return ttf_bytes_contain(u, n, k_dfkai_utf8, sizeof(k_dfkai_utf8)) ||
           ttf_bytes_contain(u, n, k_dfkai_big5, sizeof(k_dfkai_big5)) ||
           ttf_bytes_contain(u, n, k_ming_utf8,  sizeof(k_ming_utf8))  ||
           ttf_bytes_contain(u, n, k_ming_big5,  sizeof(k_ming_big5));
}

static bool ttf_name_is_tricky_utf16be(const uint8_t *s, size_t n) {
    if (!s || n < 2) return false;
    static const uint8_t k_dfkai_u16[] = { 0x6A, 0x19, 0x69, 0x77, 0x9A, 0xD4 };
    static const uint8_t k_ming_u16[]  = { 0x7D, 0x30, 0x66, 0x0E, 0x9A, 0xD4 };
    if (ttf_bytes_contain(s, n, k_dfkai_u16, sizeof(k_dfkai_u16)) ||
        ttf_bytes_contain(s, n, k_ming_u16,  sizeof(k_ming_u16))) return true;
    char asc[128];
    size_t len = 0;
    for (size_t i = 0; i + 1 < n && len < sizeof(asc); i += 2) {
        asc[len++] = (s[i] == 0 && s[i + 1] >= 0x20 && s[i + 1] < 0x7F) ? (char)s[i + 1] : '?';
    }
    return ttf_name_is_tricky_ascii(asc, len);
}

static bool ttf_scan_name_tricky(const uint8_t *data, size_t len) {
    uint32_t no = 0, nl = 0;
    if (!ttf_find_table(data, len, "name", &no, &nl) || nl < 6) return false;
    const uint8_t *nt = data + no;
    uint16_t count = rd_u16be(nt + 2);
    uint16_t str_off = rd_u16be(nt + 4);
    if (str_off > nl) return false;
    for (uint16_t i = 0; i < count && 6u + ((size_t)i + 1u) * 12u <= nl; i++) {
        const uint8_t *r = nt + 6u + (size_t)i * 12u;
        uint16_t pid = rd_u16be(r), eid = rd_u16be(r + 2), nid = rd_u16be(r + 6);
        uint16_t slen = rd_u16be(r + 8), soff = rd_u16be(r + 10);
        if (nid != 1 && nid != 4 && nid != 6 && nid != 16) continue;
        if ((size_t)str_off + (size_t)soff + (size_t)slen > nl) continue;
        const uint8_t *sv = nt + str_off + soff;
        bool hit = (pid == 0 || (pid == 3 && (eid == 1 || eid == 10)))
            ? ttf_name_is_tricky_utf16be(sv, slen)
            : ttf_name_is_tricky_ascii((const char *)sv, slen);
        if (hit) return true;
    }
    return false;
}

static bool ttf_obj_name_tricky(const pgb_obj *o) {
    if (!o) return false;
    if (o->type == PGB_OBJ_NAME && o->u.name) return ttf_name_is_tricky_ascii(o->u.name, strlen(o->u.name));
    if (o->type == PGB_OBJ_STRING && o->u.str.bytes) return ttf_name_is_tricky_ascii((const char *)o->u.str.bytes, o->u.str.len);
    return false;
}

static bool ttf_pdf_font_tricky(pgb_doc *doc, const pgb_obj *font, const pgb_obj *cidf, const pgb_obj *fd) {
    if (font && ttf_obj_name_tricky(pgb_dict_val(doc, font, "BaseFont"))) return true;
    if (cidf && ttf_obj_name_tricky(pgb_dict_val(doc, cidf, "BaseFont"))) return true;
    if (fd) {
        if (ttf_obj_name_tricky(pgb_dict_val(doc, fd, "FontName"))) return true;
        if (ttf_obj_name_tricky(pgb_dict_val(doc, fd, "FontFamily"))) return true;
    }
    return false;
}

static bool ttf_init(ttf_font *tf, const uint8_t *data, size_t len) {
    memset(tf, 0, sizeof(*tf));
    tf->data = data; tf->len = len;
    uint32_t head_o, head_l, maxp_o, maxp_l;
    if (!ttf_find_table(data, len, "head", &head_o, &head_l) || head_l < 54) return false;
    if (!ttf_find_table(data, len, "maxp", &maxp_o, &maxp_l) || maxp_l < 6) return false;
    if (!ttf_find_table(data, len, "loca", &tf->loca_off, &tf->loca_len)) return false;
    if (!ttf_find_table(data, len, "glyf", &tf->glyf_off, &tf->glyf_len)) return false;
    tf->glyf_len = (uint32_t)(len - tf->glyf_off); /* some directories give it short; the glyphs are there all the same */
    tf->units_per_em = rd_u16be(data + head_o + 18);
    if (tf->units_per_em == 0) return false;
    tf->loca_fmt = rd_i16be(data + head_o + 50);
    tf->num_glyphs = rd_u16be(data + maxp_o + 4);
    tf->maxp_off = maxp_o; tf->maxp_len = maxp_l;
    ttf_find_table(data, len, "fpgm", &tf->fpgm_off, &tf->fpgm_len);
    ttf_find_table(data, len, "prep", &tf->prep_off, &tf->prep_len);
    ttf_find_table(data, len, "cvt ", &tf->cvt_off, &tf->cvt_len);
    /* A font that assembles its strokes carries a whole library for that: ten times the program of those that only fit to the grid */
    enum { LIBRARY = 16384 };
    tf->needs_vm = tf->fpgm_len >= LIBRARY || ttf_scan_name_tricky(data, len);
    ttf_find_table(data, len, "cmap", &tf->cmap_off, &tf->cmap_len);
    if (tf->cmap_len >= 4) {
        const uint8_t *cm = data + tf->cmap_off;
        size_t clen = tf->cmap_len;
        uint16_t nsub = rd_u16be(cm + 2);
        if (4u + (size_t)nsub * 8u <= clen) {
            int uni_rank = -1;
            for (uint16_t i = 0; i < nsub; i++) {
                uint16_t pid = rd_u16be(cm + 4u + i * 8u);
                uint16_t eid = rd_u16be(cm + 6u + i * 8u);
                uint32_t soff = rd_u32be(cm + 8u + i * 8u);
                if (soff < 4u || soff > clen - 4u) continue;
                if (!tf->cmap_any_off) tf->cmap_any_off = soff;
                int ur = -1;
                if (pid == 3 && eid == 10) ur = 4;
                else if (pid == 0 && eid == 4) ur = 4;
                else if (pid == 3 && eid == 1) ur = 3;
                else if (pid == 0) ur = 2;
                if (ur > uni_rank) { uni_rank = ur; tf->cmap_uni_off = soff; }
                else if (pid == 1 && eid == 0 && !tf->cmap_mac_off) tf->cmap_mac_off = soff;
                else if (pid == 3 && eid == 0 && !tf->cmap_sym_off) tf->cmap_sym_off = soff;
            }
        }
    }
    ttf_find_table(data, len, "post", &tf->post_off, &tf->post_len);
    uint32_t hhea_o, hhea_l;
    if (ttf_find_table(data, len, "hhea", &hhea_o, &hhea_l) && hhea_l >= 36 &&
        ttf_find_table(data, len, "hmtx", &tf->hmtx_off, &tf->hmtx_len)) {
        tf->num_hmetrics = rd_u16be(data + hhea_o + 34);
    }
    return true;
}

static uint16_t ttf_cmap_lookup_sub(const uint8_t *sub, size_t slen, uint32_t cp) {
    if (slen < 4) return 0;
    uint16_t fmt = rd_u16be(sub);
    if (fmt == 4 && slen >= 16 && cp <= 0xFFFFu) {
        uint16_t seg_x2 = rd_u16be(sub + 6);
        uint16_t nseg = seg_x2 / 2u;
        size_t end_off = 14u;
        size_t start_off = end_off + seg_x2 + 2u;
        size_t delta_off = start_off + seg_x2;
        size_t range_off = delta_off + seg_x2;
        if (range_off + seg_x2 > slen) return 0;
        for (uint16_t s = 0; s < nseg; s++) {
            uint16_t ec = rd_u16be(sub + end_off + s * 2u);
            uint16_t sc = rd_u16be(sub + start_off + s * 2u);
            if (cp >= sc && cp <= ec) {
                int16_t delta = rd_i16be(sub + delta_off + s * 2u);
                uint16_t roff = rd_u16be(sub + range_off + s * 2u);
                if (roff == 0) {
                    return (uint16_t)((cp + (uint32_t)(int32_t)delta) & 0xFFFFu);
                }
                size_t gidx_off = range_off + s * 2u + roff + (cp - sc) * 2u;
                if (gidx_off + 2u <= slen) {
                    uint16_t gid = rd_u16be(sub + gidx_off);
                    if (gid != 0) gid = (uint16_t)((gid + (uint32_t)(int32_t)delta) & 0xFFFFu);
                    return gid;
                }
                return 0;
            }
        }
    } else if (fmt == 12 && slen >= 16) {
        uint32_t ng = rd_u32be(sub + 12);
        if (16u + (uint64_t)ng * 12u > slen) ng = (uint32_t)((slen - 16u) / 12u);
        for (uint32_t g = 0; g < ng; g++) {
            uint32_t sc = rd_u32be(sub + 16u + g * 12u);
            uint32_t ec = rd_u32be(sub + 20u + g * 12u);
            uint32_t sg = rd_u32be(sub + 24u + g * 12u);
            if (cp >= sc && cp <= ec) return (uint16_t)(sg + (cp - sc));
        }
    } else if (fmt == 0 && slen >= 262 && cp < 256) {
        return sub[6 + cp];
    } else if (fmt == 2 && slen >= 526 && cp <= 0xFFFFu) {
        /* Mixed 8/16 bit: the high byte picks a subheader, number 0 being the one for single bytes */
        uint32_t hi = cp >> 8, lo = cp & 0xFFu;
        uint32_t key = rd_u16be(sub + 6 + 2u * (cp < 256 ? lo : hi));
        if ((cp < 256) != (key == 0)) return 0;
        size_t sh = 518u + key;
        if (sh + 8 > slen) return 0;
        uint32_t first = rd_u16be(sub + sh), cnt = rd_u16be(sub + sh + 2);
        size_t at = sh + 6 + rd_u16be(sub + sh + 6) + 2u * (lo - first);
        if (lo < first || lo >= first + cnt || at + 2 > slen) return 0;
        uint32_t gid = rd_u16be(sub + at);
        return gid ? (uint16_t)(gid + rd_u16be(sub + sh + 4)) : 0;
    } else if (fmt == 6 && slen >= 10) {
        uint16_t first = rd_u16be(sub + 6), cnt = rd_u16be(sub + 8);
        if (cp >= first && cp < (uint32_t)first + cnt && 10u + (cp - first) * 2u + 2u <= slen) {
            return rd_u16be(sub + 10u + (cp - first) * 2u);
        }
    }
    return 0;
}

static uint16_t ttf_cmap_at(const ttf_font *tf, uint32_t soff, uint32_t cp) {
    if (!soff || tf->cmap_len < 4u || soff > tf->cmap_len - 4u) return 0;
    return ttf_cmap_lookup_sub(tf->data + tf->cmap_off + soff, tf->cmap_len - soff, cp);
}

/* ISO 32000-1 9.6.6.4: (3,0) symbol cmap maps single bytes into 0xF000, 0x0000, 0xF100, or 0xF200. */
static uint16_t ttf_cmap_sym_lookup(const ttf_font *tf, uint32_t code) {
    if (!tf->cmap_sym_off) return 0;
    if (code < 256u) {
        uint16_t gid = ttf_cmap_at(tf, tf->cmap_sym_off, 0xF000u + code);
        if (gid) return gid;
        gid = ttf_cmap_at(tf, tf->cmap_sym_off, code);
        if (gid) return gid;
        gid = ttf_cmap_at(tf, tf->cmap_sym_off, 0xF100u + code);
        if (gid) return gid;
        return ttf_cmap_at(tf, tf->cmap_sym_off, 0xF200u + code);
    }
    return ttf_cmap_at(tf, tf->cmap_sym_off, code);
}

static int macroman_code_for_name(const char *name) {
    if (!name || !name[0]) return -1;
    for (int i = 0; i < 256; i++) {
        if (k_enc_macroman[i] && strcmp(k_enc_macroman[i], name) == 0) return i;
    }
    return -1;
}

static uint16_t ttf_cmap_lookup(const ttf_font *tf, uint32_t cp) {
    if (tf->cmap_uni_off) return ttf_cmap_at(tf, tf->cmap_uni_off, cp);
    if (tf->cmap_mac_off) return ttf_cmap_at(tf, tf->cmap_mac_off, cp);
    if (tf->cmap_sym_off) return ttf_cmap_sym_lookup(tf, cp);
    if (tf->cmap_any_off) return ttf_cmap_at(tf, tf->cmap_any_off, cp);
    return 0;
}

/* Glyph with this name in the post table (formats 1 and 2) */
/* Does it say which character each glyph is? If not, the codes of the text are its own */
static bool ttf_has_unicode_cmap(const ttf_font *tf) {
    return tf->cmap_uni_off != 0;
}

static uint16_t ttf_post_lookup(const ttf_font *tf, const char *name) {
    if (tf->post_len < 32) return 0;
    const uint8_t *p = tf->data + tf->post_off, *end = p + tf->post_len;
    uint32_t fmt = rd_u32be(p);
    if (fmt != 0x00010000u && fmt != 0x00020000u) return 0;
    uint32_t want = 258;
    for (uint32_t i = 0; i < 258 && want == 258; i++) if (strcmp(name, k_mac_glyph_names[i]) == 0) want = i;
    if (fmt == 0x00010000u) return want < tf->num_glyphs && want < 258 ? (uint16_t)want : 0;
    if (tf->post_len < 34) return 0;
    uint32_t n = rd_u16be(p + 32);
    if (34u + 2u * n > tf->post_len) return 0;
    if (want == 258) {
        size_t nl = strlen(name);
        const uint8_t *q = p + 34 + 2u * n;
        uint32_t k = 258;
        for (; q < end; q += 1u + q[0], k++) {
            if (q[0] == nl && (size_t)(end - q) > nl && memcmp(q + 1, name, nl) == 0) break;
        }
        if (q >= end) return 0;
        want = k;
    }
    for (uint32_t g = 0; g < n; g++) if (rd_u16be(p + 34 + 2u * g) == want) return (uint16_t)g;
    return 0;
}

/* The description of a glyph: its box and then its contours or components */
static bool ttf_glyph_data(const ttf_font *tf, uint16_t gid, const uint8_t **g, const uint8_t **gend) {
    if (gid >= tf->num_glyphs) return false;
    uint32_t goff0 = 0, goff1 = 0;
    if (tf->loca_fmt == 0) {
        if ((size_t)(gid + 1) * 2u + 2u > tf->loca_len) return false;
        goff0 = (uint32_t)rd_u16be(tf->data + tf->loca_off + (size_t)gid * 2u) * 2u;
        goff1 = (uint32_t)rd_u16be(tf->data + tf->loca_off + (size_t)(gid + 1) * 2u) * 2u;
    } else {
        if ((size_t)(gid + 1) * 4u + 4u > tf->loca_len) return false;
        goff0 = rd_u32be(tf->data + tf->loca_off + (size_t)gid * 4u);
        goff1 = rd_u32be(tf->data + tf->loca_off + (size_t)(gid + 1) * 4u);
    }
    if (goff1 < goff0) goff1 = tf->glyf_len; /* glyphs out of order: this one may take up to the end */
    if (goff0 >= goff1 || goff1 > tf->glyf_len || goff1 - goff0 < 10) return false;
    *g = tf->data + tf->glyf_off + goff0;
    *gend = tf->data + tf->glyf_off + goff1;
    return true;
}

/* How far the hmtx table moves the left edge of the glyph from where its outline says */
static double ttf_left_shift(const ttf_font *tf, uint16_t gid, int depth) {
    const uint8_t *g, *end;
    if (tf->num_hmetrics == 0 || depth > 8 || !ttf_glyph_data(tf, gid, &g, &end)) return 0.0;
    if (rd_i16be(g) < 0) {
        /* A composite glyph can take the metrics of one of its parts (USE_MY_METRICS) */
        uint16_t fl = 0x0020u;
        for (const uint8_t *p = g + 10; (fl & 0x0020u) && p + 4 <= end;) {
            fl = rd_u16be(p);
            if (fl & 0x0200u) return ttf_left_shift(tf, rd_u16be(p + 2), depth + 1);
            p += 4 + ((fl & 0x0001u) ? 4 : 2) + ((fl & 0x0008u) ? 2 : (fl & 0x0040u) ? 4 : (fl & 0x0080u) ? 8 : 0);
        }
    }
    size_t at = gid < tf->num_hmetrics ? gid * 4u + 2u : tf->num_hmetrics * 4u + (size_t)(gid - tf->num_hmetrics) * 2u;
    return at + 2u <= tf->hmtx_len ? (double)(rd_i16be(tf->data + tf->hmtx_off + at) - rd_i16be(g + 2)) : 0.0;
}

#define GLYPH_WORK (1 << 20) /* points and parts, or bytes of a charstring, that one glyph may take */

/* Exact forward-differenced parabolic flattening of a TrueType quadratic Bezier (P0, Q, P2).
 * Max curve-to-chord deviation on N uniform intervals is exactly |P0 - 2Q + P2| / (4 N^2). */
static inline void ttf_quad_to(pgb_path *path, double qx, double qy, double p2x, double p2y) {
    if (path->keep_curves) {
        pgb_path_mark_curve(path, path->pts_len, true);
        pgb_path_lineto(path, qx, qy);
        pgb_path_lineto(path, p2x, p2y);
        return;
    }
    double x0 = path->cur_x, y0 = path->cur_y;
    if (path->px_tol > 0.0) {
        if ((fabs(x0) > PGB_FAR && fabs(qx) > PGB_FAR && fabs(p2x) > PGB_FAR &&
             ((x0 > 0.0) == (qx > 0.0)) && ((x0 > 0.0) == (p2x > 0.0))) ||
            (fabs(y0) > PGB_FAR && fabs(qy) > PGB_FAR && fabs(p2y) > PGB_FAR &&
             ((y0 > 0.0) == (qy > 0.0)) && ((y0 > 0.0) == (p2y > 0.0)))) {
            pgb_path_lineto(path, p2x, p2y);
            return;
        }
        double ddx = x0 - 2.0 * qx + p2x;
        double ddy = y0 - 2.0 * qy + p2y;
        double err2 = ddx * ddx + ddy * ddy;
        double thr = 1.6 * path->px_tol;
        if (!(err2 > thr * thr)) {
            pgb_path_lineto(path, p2x, p2y);
            return;
        }
        double nf = ceil(sqrt(sqrt(err2) / thr));
        int n = nf >= 64.0 ? 64 : (nf <= 1.0 ? 1 : (int)nf);
        if (n <= 1) {
            pgb_path_lineto(path, p2x, p2y);
            return;
        }
        double dt = 1.0 / (double)n;
        double dt2 = dt * dt;
        double ax = ddx, ay = ddy;
        double bx = 2.0 * (qx - x0), by = 2.0 * (qy - y0);
        double d1x = ax * dt2 + bx * dt, d1y = ay * dt2 + by * dt;
        double d2x = 2.0 * ax * dt2,     d2y = 2.0 * ay * dt2;
        double cx = x0, cy = y0;
        for (int s = 1; s < n; s++) {
            cx += d1x; cy += d1y;
            d1x += d2x; d1y += d2y;
            pgb_path_lineto(path, cx, cy);
        }
        pgb_path_lineto(path, p2x, p2y);
        return;
    }
    pgb_path_curveto(path,
        x0  + (2.0 / 3.0) * (qx - x0),  y0  + (2.0 / 3.0) * (qy - y0),
        p2x + (2.0 / 3.0) * (qx - p2x), p2y + (2.0 / 3.0) * (qy - p2y),
        p2x, p2y);
}

static void ttf_emit_contours(const double *xs, const double *ys, const uint8_t *flags, int npts,
                              const uint16_t *end_pts, int ncontours, pgb_mat m, pgb_path *path) {
    int start = 0;
    for (int c = 0; c < ncontours; c++) {
        int last = end_pts[c];
        if (last < start || last >= npts) break;
        int cnt = last - start + 1;
        if (cnt < 2) { start = last + 1; continue; }

        double sx, sy;
        int first_idx = start;
        if (flags[start] & 1u) {
            pgb_mat_apply(m, xs[start], ys[start], &sx, &sy);
            first_idx = start + 1;
        } else if (flags[last] & 1u) {
            pgb_mat_apply(m, xs[last], ys[last], &sx, &sy);
            first_idx = start;
        } else {
            double mx = 0.5 * (xs[last] + xs[start]), my = 0.5 * (ys[last] + ys[start]);
            pgb_mat_apply(m, mx, my, &sx, &sy);
            first_idx = start;
        }
        pgb_path_moveto(path, sx, sy);

        bool has_off = false;
        double ox = 0.0, oy = 0.0;
        for (int k = 0; k < cnt; k++) {
            int idx = start + ((first_idx - start + k) % cnt);
            double px, py;
            pgb_mat_apply(m, xs[idx], ys[idx], &px, &py);
            bool on = (flags[idx] & 1u) != 0;
            if (on) {
                if (has_off) {
                    ttf_quad_to(path, ox, oy, px, py);
                    has_off = false;
                } else {
                    pgb_path_lineto(path, px, py);
                }
            } else {
                if (has_off) {
                    double mx = 0.5 * (ox + px), my = 0.5 * (oy + py);
                    ttf_quad_to(path, ox, oy, mx, my);
                }
                ox = px; oy = py; has_off = true;
            }
        }
        if (has_off) {
            ttf_quad_to(path, ox, oy, sx, sy);
        }
        pgb_path_close(path);
        start = last + 1;
    }
}

typedef struct ttf_pts_buf {
    double *xs, *ys;
    uint8_t *flags;
    uint16_t *end_pts;
    int npts, cap_pts;
    int ncont, cap_cont;
} ttf_pts_buf;

static double ttf_advance_width(const ttf_font *tf, uint16_t gid);

/* The flags and coordinates of the points of a glyph. False if there are flags for more points, or the data ends before them */
static bool ttf_read_points(const uint8_t *p, const uint8_t *end, int npts, uint8_t *flags, double *xs, double *ys) {
    for (int i = 0; i < npts;) {
        if (p >= end) return false;
        const uint8_t f = *p++;
        int times = 1;
        if (f & 0x08u) {
            if (p >= end) return false;
            times += *p++;
        }
        if (times > npts - i) return false;
        while (times-- > 0) flags[i++] = f;
    }
    for (int axis = 0; axis < 2; axis++) {
        const uint8_t is_byte = axis ? 0x04u : 0x02u, same = axis ? 0x20u : 0x10u; /* or positive, if it is a byte */
        double *const out = axis ? ys : xs;
        int32_t at = 0;
        for (int i = 0; i < npts; i++) {
            const uint8_t f = flags[i];
            if (f & is_byte) {
                if (p >= end) return false;
                const int32_t d = *p++;
                at += (f & same) ? d : -d;
            } else if (!(f & same)) {
                if (end - p < 2) return false;
                at += rd_i16be(p); p += 2;
            }
            out[i] = (double)at;
        }
    }
    return true;
}

/* The size that a glyph program runs for. It puts the strokes together at any size, but at the small ones it moves them to the
 * grid too, and no other glyph is */
static int ttf_program_size(const ttf_font *tf, pgb_mat m) {
    return (int)llround(pgb_clampd(hypot(m.a, m.b) * (double)tf->units_per_em, 1024.0, 2048.0));
}

static bool ttf_pts_append_vm(const ttf_font *tf, pgb_ttvm *vm, int ppem, uint16_t gid,
                              pgb_mat cm, ttf_pts_buf *b, int depth, int *left) {
    const uint8_t *g, *gend;
    if (depth > 8 || (*left -= 32) < 0 || !ttf_glyph_data(tf, gid, &g, &gend)) return false;
    int16_t ncontours = rd_i16be(g);
    const uint8_t *p = g + 10;
    if (ncontours > 0) {
        if (ncontours > 4096 || p + (size_t)ncontours * 2u + 2u > gend) return false;
        int npts = (int)rd_u16be(p + ((size_t)ncontours - 1u) * 2u) + 1;
        if ((*left -= npts) < 0 || b->npts + npts > 16384 || b->ncont + ncontours > 4096) return false;
        if (b->npts + npts > b->cap_pts) {
            int nc = b->cap_pts ? b->cap_pts * 2 : 256;
            while (nc < b->npts + npts) nc *= 2;
            double *nxs = (double *)realloc(b->xs, (size_t)nc * sizeof(double));
            double *nys = (double *)realloc(b->ys, (size_t)nc * sizeof(double));
            uint8_t *nfl = (uint8_t *)realloc(b->flags, (size_t)nc);
            if (!nxs || !nys || !nfl) { if (nxs) b->xs = nxs; if (nys) b->ys = nys; if (nfl) b->flags = nfl; return false; }
            b->xs = nxs; b->ys = nys; b->flags = nfl; b->cap_pts = nc;
        }
        if (b->ncont + ncontours > b->cap_cont) {
            int nc = b->cap_cont ? b->cap_cont * 2 : 64;
            while (nc < b->ncont + ncontours) nc *= 2;
            uint16_t *ne = (uint16_t *)realloc(b->end_pts, (size_t)nc * sizeof(uint16_t));
            if (!ne) return false;
            b->end_pts = ne; b->cap_cont = nc;
        }
        int base_pt = b->npts;
        uint16_t end_stk[64];
        uint16_t *comp_end = ncontours <= 64 ? end_stk : (uint16_t *)malloc((size_t)ncontours * sizeof(uint16_t));
        if (!comp_end) return false;
        bool sound = true;
        for (int i = 0; i < ncontours; i++) {
            uint16_t ep = rd_u16be(p);
            p += 2;
            sound = sound && (i == 0 || ep > comp_end[i - 1]);
            comp_end[i] = ep;
            b->end_pts[b->ncont + i] = (uint16_t)(base_pt + ep);
        }
        uint16_t ilen = rd_u16be(p); p += 2;
        if (!sound || p + ilen > gend) { if (comp_end != end_stk) free(comp_end); return false; }
        const uint8_t *ip = p;
        p += ilen;
        uint8_t *fl = b->flags + base_pt;
        double *xs = b->xs + base_pt, *ys = b->ys + base_pt;
        if (!ttf_read_points(p, gend, npts, fl, xs, ys)) { if (comp_end != end_stk) free(comp_end); return false; }
        /* Run this part's own instructions in its local design space before positioning it in the parent. */
        if (vm && ilen > 0) {
            double sub_lsb = ttf_left_shift(tf, gid, 0);
            double sub_adv = ttf_advance_width(tf, gid);
            pgb_ttvm_run_glyph(vm, ppem, xs, ys, fl, npts, comp_end, ncontours, -sub_lsb, sub_adv, ip, ilen);
        }
        if (comp_end != end_stk) free(comp_end);
        for (int i = 0; i < npts; i++) {
            double tx, ty;
            pgb_mat_apply(cm, xs[i], ys[i], &tx, &ty);
            xs[i] = tx; ys[i] = ty;
        }
        b->npts += npts;
        b->ncont += ncontours;
        return true;
    } else if (ncontours < 0) {
        int start_pt = b->npts, start_cont = b->ncont;
        bool any = false, has_instr = false;
        for (int comp = 0; comp < 64 && p + 4 <= gend; comp++) {
            uint16_t fl = rd_u16be(p); p += 2;
            uint16_t sub_gid = rd_u16be(p); p += 2;
            int32_t arg1 = 0, arg2 = 0;
            if (fl & 0x0001u) { if (p + 4 > gend) break; arg1 = rd_i16be(p); arg2 = rd_i16be(p + 2); p += 4; }
            else { if (p + 2 > gend) break; arg1 = (fl & 0x0002u) ? (int8_t)p[0] : (int32_t)p[0]; arg2 = (fl & 0x0002u) ? (int8_t)p[1] : (int32_t)p[1]; p += 2; }
            double dx = (fl & 0x0002u) ? (double)arg1 : 0.0;
            double dy = (fl & 0x0002u) ? (double)arg2 : 0.0;
            if ((fl & 0x0006u) == 0x0006u && ppem > 0) {
                double sc = (double)ppem / (double)tf->units_per_em;
                dx = round(dx * sc) / sc;
                dy = round(dy * sc) / sc;
            }
            pgb_mat scm = { 1, 0, 0, 1, dx, dy };
            if (fl & 0x0008u) { if (p + 2 > gend) break; scm.a = scm.d = (double)rd_i16be(p) / 16384.0; p += 2; }
            else if (fl & 0x0040u) { if (p + 4 > gend) break; scm.a = (double)rd_i16be(p) / 16384.0; scm.d = (double)rd_i16be(p + 2) / 16384.0; p += 4; }
            else if (fl & 0x0080u) {
                if (p + 8 > gend) break;
                scm.a = (double)rd_i16be(p) / 16384.0; scm.b = (double)rd_i16be(p + 2) / 16384.0;
                scm.c = (double)rd_i16be(p + 4) / 16384.0; scm.d = (double)rd_i16be(p + 6) / 16384.0; p += 8;
            }
            int child_pt = b->npts;
            if (ttf_pts_append_vm(tf, vm, ppem, sub_gid, scm, b, depth + 1, left)) {
                any = true;
                if (!(fl & 0x0002u) && arg1 >= 0 && start_pt + arg1 < child_pt && arg2 >= 0 && child_pt + arg2 < b->npts) {
                    double adx = b->xs[start_pt + arg1] - b->xs[child_pt + arg2];
                    double ady = b->ys[start_pt + arg1] - b->ys[child_pt + arg2];
                    for (int i = child_pt; i < b->npts; i++) { b->xs[i] += adx; b->ys[i] += ady; }
                }
            }
            if (fl & 0x0100u) has_instr = true;
            if (!(fl & 0x0020u)) break;
        }
        if (any && vm && has_instr && p + 2 <= gend) {
            uint16_t ilen = rd_u16be(p); p += 2;
            int npts = b->npts - start_pt, ncont = b->ncont - start_cont;
            if (ilen > 0 && p + ilen <= gend && npts > 0 && ncont > 0) {
                uint16_t end_stk[64];
                uint16_t *comp_end = ncont <= 64 ? end_stk : (uint16_t *)malloc((size_t)ncont * sizeof(uint16_t));
                if (comp_end) {
                    for (int i = 0; i < ncont; i++) comp_end[i] = (uint16_t)(b->end_pts[start_cont + i] - start_pt);
                    pgb_ttvm_run_glyph(vm, ppem, b->xs + start_pt, b->ys + start_pt, b->flags + start_pt, npts,
                                       comp_end, ncont, -ttf_left_shift(tf, gid, 0), ttf_advance_width(tf, gid), p, ilen);
                    if (comp_end != end_stk) free(comp_end);
                }
            }
        }
        if (any && depth > 0) {
            for (int i = start_pt; i < b->npts; i++) {
                double tx, ty;
                pgb_mat_apply(cm, b->xs[i], b->ys[i], &tx, &ty);
                b->xs[i] = tx; b->ys[i] = ty;
            }
        }
        return any;
    }
    return false;
}

static pthread_mutex_t g_ttvm_init_mu = PTHREAD_MUTEX_INITIALIZER;

static pgb_ttvm *ttf_get_vm(ttf_cache_slot *slot, const ttf_font *tf, bool *owned) {
    *owned = false;
    if (!tf->needs_vm) return NULL;
    if (slot) {
        pthread_mutex_lock(&g_ttvm_init_mu);
        if (!slot->vm_tried) {
            slot->vm = pgb_ttvm_create(tf->data, tf->len, tf->units_per_em,
                                       tf->fpgm_off, tf->fpgm_len, tf->prep_off, tf->prep_len,
                                       tf->cvt_off, tf->cvt_len, tf->maxp_off, tf->maxp_len);
            slot->vm_tried = true;
        }
        pgb_ttvm *vm = slot->vm;
        pthread_mutex_unlock(&g_ttvm_init_mu);
        return vm;
    }
    pgb_ttvm *vm = pgb_ttvm_create(tf->data, tf->len, tf->units_per_em,
                                   tf->fpgm_off, tf->fpgm_len, tf->prep_off, tf->prep_len,
                                   tf->cvt_off, tf->cvt_len, tf->maxp_off, tf->maxp_len);
    *owned = (vm != NULL);
    return vm;
}

static bool ttf_glyph_part_vm(ttf_cache_slot *slot, const ttf_font *tf, uint16_t gid, pgb_mat m, pgb_path *path, int depth, int *left) {
    const uint8_t *g, *gend;
    if (depth > 8 || (*left -= 32) < 0 || !ttf_glyph_data(tf, gid, &g, &gend)) return false;
    int16_t ncontours = rd_i16be(g);
    const uint8_t *p = g + 10;
    double lsb_shift = 0.0;
    if (depth == 0) {
        lsb_shift = ttf_left_shift(tf, gid, 0);
        m.e += lsb_shift * m.a;
        m.f += lsb_shift * m.b;
    }

    if (ncontours > 0) {
        if (ncontours > 4096 || p + (size_t)ncontours * 2u + 2u > gend) return false;
        const int npts = (int)rd_u16be(p + ((size_t)ncontours - 1u) * 2u) + 1;
        if ((*left -= npts) < 0) return false;
        /* Coordinates, ends of contours and flags together. Most glyphs do not need the heap */
        enum { FEW_PTS = 256, FEW_CONTOURS = 16 };
        double few[FEW_PTS * 2 + FEW_PTS / 8 + FEW_CONTOURS / 4], *room = few;
        if (npts > FEW_PTS || ncontours > FEW_CONTOURS) {
            room = (double *)malloc(((size_t)npts * 2u + (size_t)npts / 8u + (size_t)ncontours / 4u + 2u) * sizeof(double));
            if (!room) return false;
        }
        double *xs = room, *ys = xs + npts;
        uint16_t *end_pts = (uint16_t *)(ys + npts);
        uint8_t *flags = (uint8_t *)(end_pts + ncontours);
        bool sound = true; /* a glyph with its contours out of order or cut short is damaged: no reader draws it */
        for (int i = 0; i < ncontours; i++) {
            end_pts[i] = rd_u16be(p); p += 2;
            sound = sound && (i == 0 || end_pts[i] > end_pts[i - 1]);
        }
        const uint16_t ilen = rd_u16be(p); p += 2;
        if (!sound || p + ilen > gend) { if (room != few) free(room); return false; }
        const uint8_t *ip = p;
        p += ilen;

        if (!ttf_read_points(p, gend, npts, flags, xs, ys)) { if (room != few) free(room); return false; }

        if (depth == 0 && tf->needs_vm && ilen > 0) {
            bool vm_owned = false;
            pgb_ttvm *vm = ttf_get_vm(slot, tf, &vm_owned);
            if (vm) {
                const int ppem = ttf_program_size(tf, m);
                pgb_ttvm_run_glyph(vm, ppem, xs, ys, flags, npts, end_pts, ncontours,
                                   -lsb_shift, ttf_advance_width(tf, gid), ip, ilen);
                if (vm_owned) pgb_ttvm_free(vm);
            }
        }

        ttf_emit_contours(xs, ys, flags, npts, end_pts, ncontours, m, path);
        if (room != few) free(room);
        return true;
    } else if (ncontours < 0) {
        /* For tricky families, assemble parts with their own instructions before composite instructions. */
        if (depth == 0 && tf->needs_vm) {
            bool vm_owned = false;
            pgb_ttvm *vm = ttf_get_vm(slot, tf, &vm_owned);
            if (vm) {
                const int ppem = ttf_program_size(tf, m);
                ttf_pts_buf b;
                memset(&b, 0, sizeof(b));
                bool ok = ttf_pts_append_vm(tf, vm, ppem, gid, pgb_mat_ident(), &b, 0, left);
                if (ok && b.npts > 0 && b.ncont > 0) {
                    ttf_emit_contours(b.xs, b.ys, b.flags, b.npts, b.end_pts, b.ncont, m, path);
                    free(b.xs); free(b.ys); free(b.flags); free(b.end_pts);
                    if (vm_owned) pgb_ttvm_free(vm);
                    return true;
                }
                free(b.xs); free(b.ys); free(b.flags); free(b.end_pts);
                if (vm_owned) pgb_ttvm_free(vm);
            }
        }
        bool any = false;
        for (int comp = 0; comp < 64 && p + 4 <= gend; comp++) {
            uint16_t fl = rd_u16be(p); p += 2;
            uint16_t sub_gid = rd_u16be(p); p += 2;
            double dx = 0, dy = 0;
            if (fl & 0x0001u) {
                if (p + 4 > gend) break;
                dx = (double)rd_i16be(p); dy = (double)rd_i16be(p + 2); p += 4;
            } else {
                if (p + 2 > gend) break;
                dx = (double)(int8_t)p[0]; dy = (double)(int8_t)p[1]; p += 2;
            }
            pgb_mat cm = { 1, 0, 0, 1, (fl & 0x0002u) ? dx : 0.0, (fl & 0x0002u) ? dy : 0.0 };
            if (fl & 0x0008u) {
                if (p + 2 > gend) break;
                cm.a = cm.d = (double)rd_i16be(p) / 16384.0; p += 2;
            } else if (fl & 0x0040u) {
                if (p + 4 > gend) break;
                cm.a = (double)rd_i16be(p) / 16384.0;
                cm.d = (double)rd_i16be(p + 2) / 16384.0; p += 4;
            } else if (fl & 0x0080u) {
                if (p + 8 > gend) break;
                cm.a = (double)rd_i16be(p) / 16384.0;
                cm.b = (double)rd_i16be(p + 2) / 16384.0;
                cm.c = (double)rd_i16be(p + 4) / 16384.0;
                cm.d = (double)rd_i16be(p + 6) / 16384.0; p += 8;
            }
            if (ttf_glyph_part_vm(slot, tf, sub_gid, pgb_mat_mul(cm, m), path, depth + 1, left)) any = true;
            if (!(fl & 0x0020u)) break;
        }
        return any;
    }
    return false;
}

static bool ttf_build_glyph_path_vm(ttf_cache_slot *slot, const ttf_font *tf, uint16_t gid, pgb_mat m, pgb_path *path) {
    int left = GLYPH_WORK;
    return ttf_glyph_part_vm(slot, tf, gid, m, path, 0, &left);
}

static bool ttf_build_glyph_path(const ttf_font *tf, uint16_t gid, pgb_mat m, pgb_path *path) {
    return ttf_build_glyph_path_vm(NULL, tf, gid, m, path);
}

static double ttf_advance_width(const ttf_font *tf, uint16_t gid) {
    if (tf->num_hmetrics == 0 || tf->hmtx_len < 4) return (double)tf->units_per_em * 0.6;
    uint16_t idx = gid < tf->num_hmetrics ? gid : (uint16_t)(tf->num_hmetrics - 1);
    if ((size_t)idx * 4u + 2u > tf->hmtx_len) return (double)tf->units_per_em * 0.6;
    return (double)rd_u16be(tf->data + tf->hmtx_off + (size_t)idx * 4u);
}

static void glyph_box_of(const pgb_path *p, double k, float box[5]) {
    double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30, area2 = 0.0;
    for (size_t si = 0; si < p->subs_len; si++) {
        const pgb_pt *q = p->pts + p->subs[si].start;
        const uint32_t n = p->subs[si].count;
        for (uint32_t i = 0; i < n; i++) {
            const pgb_pt a = q[i], b = q[i + 1 == n ? 0 : i + 1];
            area2 += (double)a.x * b.y - (double)b.x * a.y;
            x0 = fmin(x0, a.x); x1 = fmax(x1, a.x);
            y0 = fmin(y0, a.y); y1 = fmax(y1, a.y);
        }
    }
    box[0] = (float)(x0 * k); box[1] = (float)(y0 * k); box[2] = (float)(x1 * k); box[3] = (float)(y1 * k);
    box[4] = (float)(0.5 * area2 * k * k);
}

/* Whether a glyph overlaps itself does not depend on its size or place: it is looked at once, large */
static int ttf_glyph_simple_sign(ttf_cache_slot *slot, const ttf_font *tf, uint16_t gid) {
    if (!slot || gid >= tf->num_glyphs) return 0;
    if (!slot->glyph_sign) slot->glyph_sign = (uint8_t *)calloc((size_t)tf->num_glyphs, 1);
    if (!slot->glyph_box) slot->glyph_box = calloc((size_t)tf->num_glyphs, sizeof(*slot->glyph_box));
    if (!slot->glyph_sign || !slot->glyph_box) return 0;
    if (!slot->glyph_sign[gid]) {
        double k = 1000.0 / (double)tf->units_per_em;
        pgb_mat m = { k, 0.0, 0.0, k, 0.0, 0.0 };
        pgb_path p;
        pgb_path_init(&p);
        p.px_tol = GLYPH_PX_TOL * 20.0;
        int sign = 0;
        if (ttf_build_glyph_path_vm(slot, tf, gid, m, &p)) {
            pgb_path_ensure_flat(&p);
            sign = pgb_path_simple_sign(&p);
            if (sign != 0) glyph_box_of(&p, 1.0 / k, slot->glyph_box[gid]);
        }
        pgb_path_free(&p);
        slot->glyph_sign[gid] = (uint8_t)(sign + 2);
    }
    return (int)slot->glyph_sign[gid] - 2;
}

typedef struct glyph_run_item {
    uint16_t gid;
    double off_x, off_y; /* origin shift in text space (non-zero for WMode==1) */
    double adv_x, adv_y; /* exact advance in text space (may be negative for vertical!) */
    bool has_adv;
    uint32_t uni;   /* composite fonts without a font program: what the code means */
    double width;   /* and how wide the PDF says it is, in thousandths */
    bool vertical;
} glyph_run_item;

/* A glyph that falls within one pixel covers of it as much as its area: a rectangle with that area, inside its box, does
 * the same as its whole outline. False if it does not fall so */
static bool glyph_in_pixel(const float box[5], pgb_mat m, pgb_path *path) {
    const double ax = m.a * box[0], bx = m.a * box[2], cx = m.c * box[1], dx = m.c * box[3];
    const double ay = m.b * box[0], by = m.b * box[2], cy = m.d * box[1], dy = m.d * box[3];
    const double x0 = m.e + fmin(ax, bx) + fmin(cx, dx), x1 = m.e + fmax(ax, bx) + fmax(cx, dx);
    const double y0 = m.f + fmin(ay, by) + fmin(cy, dy), y1 = m.f + fmax(ay, by) + fmax(cy, dy);
    if (!(x1 - x0 < 1.0 && y1 - y0 < 1.0) || floor(x0) != floor(x1) || floor(y0) != floor(y1)) return false;
    const double area = box[4] * (m.a * m.d - m.b * m.c), room = (x1 - x0) * (y1 - y0);
    if (!(room > 0.0 && fabs(area) <= room)) return false;
    const double k = 0.5 * sqrt(fabs(area) / room), w = k * (x1 - x0), h = area < 0.0 ? -k * (y1 - y0) : k * (y1 - y0);
    const double x = 0.5 * (x0 + x1), y = 0.5 * (y0 + y1);
    pgb_path_moveto(path, x - w, y - h);
    pgb_path_lineto(path, x + w, y - h);
    pgb_path_lineto(path, x + w, y + h);
    pgb_path_lineto(path, x - w, y + h);
    pgb_path_close(path);
    return true;
}

static void append_points(pgb_path *dst, const pgb_pt *src, size_t n_pts, const pgb_subpath *subs, size_t n_subs, pgb_mat m);

/* The outline of a glyph for one size, or NULL */
static const pgb_outline *ttf_outline_at(ttf_cache_slot *slot, uint16_t gid, int size) {
    if (gid >= slot->tf.num_glyphs) return NULL;
    pgb_outline_at *t = atomic_load_explicit(&slot->fit[size], memory_order_acquire);
    if (!t) {
        pgb_outline_at *mine = (pgb_outline_at *)calloc((size_t)slot->tf.num_glyphs, sizeof(*mine));
        if (!mine) return NULL;
        if (atomic_compare_exchange_strong_explicit(&slot->fit[size], &t, mine, memory_order_acq_rel, memory_order_acquire)) t = mine;
        else free(mine);
    }
    const pgb_outline *o = atomic_load_explicit(&t[gid], memory_order_acquire);
    if (o) return o;
    pgb_path p;
    pgb_path_init(&p);
    p.raw_overflow = p.keep_curves = true;
    if (!ttf_build_glyph_path(&slot->tf, gid, pgb_mat_ident(), &p)) p.subs_len = 0;
    const pgb_outline curves = pgb_outline_of(&p);
    o = pgb_outline_publish(&t[gid], pgb_outline_fit(&curves, size));
    pgb_path_free(&p);
    return o;
}

/* A line of glyphs as an outline of the page, and whether they are known not to overlap. If all that is wanted is to fill it
 * (`fill`), those that fall within a pixel may be less than their outline */
static bool ttf_run_path(ttf_cache_slot *slot, const ttf_font *tf, const glyph_run_item *items, size_t n_glyphs,
                         double scale, double th, double trise, pgb_mat t2d, bool draw, bool fill, pgb_path *dev_path,
                         double *out_adv_x, double *out_adv_y) {
    double pen_x = 0.0, pen_y = 0.0;
    /* Glyphs that do not overlap themselves nor the one before: then the whole line does not */
    bool apart = slot != NULL && draw, less = false;
    const int size = slot && draw && fill && !tf->needs_vm ? pgb_size_of(scale * th * scale * (t2d.a * t2d.d - t2d.b * t2d.c)) : -1;
    fill = fill && apart && scale * tf->units_per_em * (fabs(t2d.a) + fabs(t2d.b) + fabs(t2d.c) + fabs(t2d.d)) < 8.0;
    int line_sign = 0;
    size_t prev_sub = 0;
    float reach_prev = -1e30f, reach = -1e30f;
    const double ul = hypot(t2d.a, t2d.b);
    const float ux = ul > 0.0 ? (float)(t2d.a / ul) : 1.0f, uy = ul > 0.0 ? (float)(t2d.b / ul) : 0.0f;
    uint32_t piece_id = 1u;
    for (size_t i = 0; i < n_glyphs; i++) {
        if (draw) {
            const size_t first_sub = dev_path->subs_len;
            float from = 0.0f, to = 0.0f;
            bool whole = true, touch = false; /* touch: it may meet the one before, that is not whole */
            pgb_mat g2t = { scale * th, 0.0, 0.0, scale,
                            pen_x + items[i].off_x, pen_y + items[i].off_y + trise };
            pgb_mat g2d = pgb_mat_mul(g2t, t2d);
            /* A coordinate of a font has 16 bits; four times that leaves room for composites */
            const double far_x = PGB_FAR + 131072.0 * (fabs(g2d.a) + fabs(g2d.c)), far_y = PGB_FAR + 131072.0 * (fabs(g2d.b) + fabs(g2d.d));
            if (!(fabs(g2d.e) > far_x || fabs(g2d.f) > far_y)) {
                const uint16_t gid = items[i].gid;
                if (fill && ttf_glyph_simple_sign(slot, tf, gid) != 0) {
                    const float *const box = slot->glyph_box[gid];
                    const double vx = g2d.a * ux + g2d.b * uy, vy = g2d.c * ux + g2d.d * uy, at = g2d.e * ux + g2d.f * uy;
                    from = (float)(at + fmin(vx * box[0], vx * box[2]) + fmin(vy * box[1], vy * box[3]));
                    to = (float)(at + fmax(vx * box[0], vx * box[2]) + fmax(vy * box[1], vy * box[3]));
                    if (from > reach) whole = !glyph_in_pixel(box, g2d, dev_path);
                    else touch = less;
                }
                if (whole) {
                    const pgb_outline *o = size >= 0 ? ttf_outline_at(slot, gid, size) : NULL;
                    if (o) append_points(dev_path, o->pts, o->n_pts, o->subs, o->n_subs, g2d);
                    else   ttf_build_glyph_path_vm(slot, tf, gid, g2d, dev_path);
                } else {
                    less = true;
                }
            }
            if (dev_path->subs_len > first_sub) {
                int sign = slot ? ttf_glyph_simple_sign(slot, tf, items[i].gid) : 0;
                if (whole) mark_glyph_piece(dev_path, first_sub, &piece_id, (int8_t)(sign * mat_det_sign(g2d)));
                if (apart) {
                    if (line_sign == 0) line_sign = sign;
                    apart = sign != 0 && sign == line_sign && !touch;
                    if (apart && whole) {
                        apart = pgb_path_piece_apart(dev_path, prev_sub, first_sub, ux, uy, &reach_prev, &reach);
                    } else {
                        reach_prev = reach;
                        reach = to;
                    }
                    prev_sub = first_sub;
                    fill = fill && apart;
                    if (!apart && less) { /* areas do not add up where glyphs overlap */
                        dev_path->pts_len = dev_path->subs_len = 0;
                        dev_path->raw_len = 0;
                        dev_path->n_bends = 0;
                        dev_path->turn = 0;
                        dev_path->has_cur = false;
                        return ttf_run_path(slot, tf, items, n_glyphs, scale, th, trise, t2d, true, false, dev_path, out_adv_x, out_adv_y);
                    }
                }
            }
        }
        if (items[i].has_adv) {
            pen_x += items[i].adv_x;
            pen_y += items[i].adv_y;
        } else {
            pen_x += ttf_advance_width(tf, items[i].gid) * scale * th;
        }
    }
    if (out_adv_x) *out_adv_x = pen_x;
    if (out_adv_y) *out_adv_y = pen_y;
    return apart;
}

/* Unified strip display list for deferred page drawing: collects text, fills, and strokes across
 * clip and soft-mask changes, plans them in parallel, and replays each horizontal strip once in L2. */
typedef enum later_kind { LATER_TEXT, LATER_FILL, LATER_STROKE, LATER_SEGS, LATER_OVER, LATER_FIELD, LATER_LAID } later_kind;

enum {
    LATER_JOBS = 32768,
    LATER_PIECE = 4,
    LATER_PTS = 131072,
    LATER_DASH = 8,
    LATER_SEGS_EACH = 64,                 /* lines in a job: each strip looks at all of them */
    LATER_SEGS_MOST = 16384,
    LATER_ROWS = 32,
    LATER_BATCH = 512,                    /* jobs, or the work of so many small glyphs: enough to hand out */
    LATER_AHEAD = 1 << 18,                /* points that may wait while others are drawn */
    LATER_MEM_CAP = 32 << 20,
    LATER_MASK_CAP = 16 << 20             /* of the masks that are kept for those that wait */
};
#define LATER_WORK_NS 2000.0 /* 1 later_job work unit (~1 small glyph) ~ 2 us of single-core work */

typedef struct later_job {
    later_kind kind;
    ttf_cache_slot *slot;                 /* text: its font, and its glyphs in items */
    size_t items, n_items;                /* lines: in segs. A field: in rects */
    double scale, th, trise;
    size_t pts, subs, bends_off;          /* paths: slices into l->pts, l->subs, l->bends */
    size_t n_pts, n_subs;
    size_t n_bends;
    int y0, y1;                           /* lines and fields: the rows they reach */
    bool simple, piled, even_odd;
    size_t ring_from;
    bool nothing;                         /* turns out to have no outline */
    pgb_mat m;
    double width, miter, dash[LATER_DASH], phase;
    int cap, join, n_dash;
    float r, g, b, alpha;
    pgb_blend_mode bm;
    pgb_clip_state clip;
    pgb_mask_ref *clip_ref;
    const uint8_t *smask;
    pgb_mask_ref *smask_ref;
    float work;                           /* estimated work, one small glyph being 1 */
    pgb_fill_plan *plan;                  /* fill / text plan */
    pgb_stroke_plan *splan;               /* stroke plan */
    pgb_fill_plan *under;                 /* or NULL: drawn before it */
    bool fills;                           /* a stroke that fills its path too */
    pgb_over_map *map;                    /* owned only by LATER_OVER */
    pgb_field_plan *field;                /* owned only by LATER_FIELD, if it has more than one rectangle */
    pgb_laid *laid;                       /* owned only by LATER_LAID */
    pgb_seams *seamed;                    /* or NULL: a fill that shares sides with others, in seams */
    size_t seams, n_seams;
    uint32_t run, shape;
} later_job;

typedef struct later_rows {
    const pgb_later *l;
    const uint32_t *strip_off;
    const uint32_t *strip_ops;
    const int *active_strips;
    bool clear_bg;
    uint32_t px_u32;
    uint8_t mono_byte;
    bool is_mono;
} later_rows;

struct pgb_later {
    pgb_surface *surf;
    int nthreads;
    later_job *jobs;
    size_t n, cap;
    glyph_run_item *items;
    size_t n_items, cap_items;
    pgb_stroke_seg *segs;
    size_t n_segs, cap_segs;
    field_rect *rects;
    size_t n_rects, cap_rects;
    pgb_pt *pts;
    size_t n_pts, cap_pts;
    pgb_subpath *subs;
    size_t n_subs, cap_subs;
    pgb_bend *bends;
    size_t n_bends, cap_bends;
    pgb_seam *seams;
    size_t n_seams, cap_seams;
    double work;
    size_t mask_bytes;
    size_t maps;
    size_t laid_bytes;
    bool clear_bg;
    uint32_t bg_rgba;
    pgb_paper *paper;                     /* has painted part of the background, or will */
    pgb_mask_ref *cur_clip_ref;
    pgb_mask_ref *cur_smask_ref;
    struct later_room { pgb_plan_room plans; pgb_path text; atomic_bool taken; } *rooms; /* one per concurrent worker */
    int n_rooms;
    /* Reusable per-strip CSR buffers (allocated once, grown as needed) */
    int32_t (*span)[2];
    size_t span_cap;
    uint32_t *strip_off;
    uint32_t *strip_cur;
    int *active_strips;
    size_t strip_cap;
    uint32_t *strip_ops;
    size_t strip_ops_cap;
    int n_active;
    /* The list that the other cores draw while this one is filled. Only the thread that fills touches the counts of masks */
    pgb_later *behind;
    bool is_out;
    pgb_surface as_was;                   /* of the list behind: the page, whose clip changes meanwhile */
    pgb_async planning, painting;
    atomic_int to_plan, to_paint;         /* pieces, strips */
    size_t piece;
    bool is_painted;
    later_rows paint;
};

static _Thread_local pgb_later *g_later = NULL;

void pgb_font_set_later(pgb_later *l) { g_later = l; }

void pgb_font_set_later_refs(pgb_later *l, pgb_mask_ref *clip_ref, pgb_mask_ref *smask_ref) {
    if (!l) return;
    l->cur_clip_ref = clip_ref;
    l->cur_smask_ref = smask_ref;
}

void pgb_later_set_clear(pgb_later *l, uint32_t bg_rgba, pgb_paper *paper) {
    if (!l) return;
    l->paper = paper;
    l->clear_bg = true;
    l->bg_rgba = bg_rgba;
}

pgb_later *pgb_later_new(pgb_surface *surf, int nthreads) {
    pgb_later *l = (pgb_later *)calloc(1, sizeof(*l));
    if (l) {
        l->surf = surf;
        l->nthreads = nthreads;
        l->n_rooms = PGB_MAX(nthreads, pgb_num_all_cpus()) + 1;
        l->rooms = (struct later_room *)calloc((size_t)l->n_rooms, sizeof(*l->rooms));
        if (!l->rooms) { free(l); return NULL; }
        for (int i = 0; i < l->n_rooms; i++) pgb_path_init(&l->rooms[i].text);
    }
    return l;
}

static void later_release_jobs(pgb_later *l) {
    for (size_t i = 0; i < l->n; i++) {
        later_job *const j = &l->jobs[i];
        if (j->kind == LATER_OVER) free(j->map);
        if (j->kind == LATER_FIELD) free(j->field);
        if (j->kind == LATER_LAID) pgb_laid_free(j->laid);
        pgb_mask_ref_release(j->clip_ref);
        pgb_mask_ref_release(j->smask_ref);
        j->plan = NULL;
        j->splan = NULL;
        j->under = NULL;
        j->clip_ref = NULL;
        j->smask_ref = NULL;
    }
    for (int i = 0; i < l->n_rooms; i++) pgb_plan_room_empty(&l->rooms[i].plans);
    l->n = l->n_items = l->n_segs = l->n_rects = l->n_pts = l->n_subs = l->n_bends = l->n_seams = 0;
    l->work = 0.0;
    l->mask_bytes = 0;
    l->maps = 0;
    l->laid_bytes = 0;
}

static void later_wait(pgb_later *l);

void pgb_later_free(pgb_later *l) {
    if (!l) return;
    later_wait(l);
    pgb_later_free(l->behind);
    later_release_jobs(l);
    for (int i = 0; i < l->n_rooms; i++) { pgb_plan_room_free(&l->rooms[i].plans); pgb_path_free(&l->rooms[i].text); }
    free(l->rooms);
    free(l->jobs);
    free(l->items);
    free(l->segs);
    free(l->rects);
    free(l->pts);
    free(l->subs);
    free(l->bends);
    free(l->seams);
    free(l->span);
    free(l->strip_off);
    free(l->strip_cur);
    free(l->active_strips);
    free(l->strip_ops);
    free(l);
}

/* The outline of a recorded path job */
static pgb_path later_path(const pgb_later *l, const later_job *j) {
    pgb_path path;
    pgb_path_init(&path);
    path.pts = l->pts + j->pts;
    path.subs = l->subs + j->subs;
    path.pts_len = path.pts_cap = j->n_pts;
    path.subs_len = path.subs_cap = j->n_subs;
    path.simple = j->simple;
    path.piled = j->piled;
    path.ring_from = j->ring_from;
    path.bends = j->n_bends ? l->bends + j->bends_off : NULL;
    path.n_bends = path.cap_bends = j->n_bends;
    return path;
}

/* The outline of a text job. `room` may carry capacity from the previous job */
static void later_text_path(const pgb_later *l, const later_job *j, pgb_path *room) {
    pgb_path_reset(room);
    room->raw_overflow = true; /* only the points are wanted */
    room->px_tol = GLYPH_PX_TOL;
    room->simple = ttf_run_path(j->slot, &j->slot->tf, l->items + j->items, j->n_items, j->scale, j->th, j->trise, j->m, true, true, room, NULL, NULL);
}

static void later_clear_rows(uint8_t *rgba, int w, int y0, int y1, uint32_t px_u32, uint8_t mono_byte, bool is_mono) {
    if (y0 >= y1) return;
    size_t npx = (size_t)(y1 - y0) * (size_t)w;
    uint8_t *dst = rgba + (size_t)y0 * (size_t)w * 4u;
    if (is_mono) {
        memset(dst, mono_byte, npx * 4u);
    } else {
        uint32_t *p32 = (uint32_t *)dst;
        size_t i = 0;
#if PGB_ARM64
        uint32x4_t vc = vdupq_n_u32(px_u32);
        for (; i + 8 <= npx; i += 8) {
            vst1q_u32(p32 + i, vc);
            vst1q_u32(p32 + i + 4, vc);
        }
#elif defined(__SSE2__)
        __m128i vc = _mm_set1_epi32((int)px_u32);
        for (; i + 8 <= npx; i += 8) {
            _mm_storeu_si128((__m128i *)(p32 + i), vc);
            _mm_storeu_si128((__m128i *)(p32 + i + 4), vc);
        }
#endif
        for (; i < npx; i++) p32[i] = px_u32;
    }
}

typedef struct later_clear_ctx {
    uint8_t *rgba;
    int w, h, band_h;
    uint32_t px_u32;
    uint8_t mono_byte;
    bool is_mono;
} later_clear_ctx;

static void later_clear_task(int idx, int wid, void *v) {
    (void)wid;
    const later_clear_ctx *c = (const later_clear_ctx *)v;
    int y0 = idx * c->band_h;
    int y1 = PGB_MIN(y0 + c->band_h, c->h);
    later_clear_rows(c->rgba, c->w, y0, y1, c->px_u32, c->mono_byte, c->is_mono);
}

static void later_clear_params(uint32_t bg_rgba, uint32_t *out_px_u32, uint8_t *out_mono, bool *out_is_mono) {
    uint8_t br = (uint8_t)(bg_rgba >> 24);
    uint8_t bg = (uint8_t)(bg_rgba >> 16);
    uint8_t bb = (uint8_t)(bg_rgba >> 8);
    uint8_t ba = (uint8_t)(bg_rgba);
    uint8_t px[4] = { br, bg, bb, ba };
    memcpy(out_px_u32, px, 4);
    *out_mono = br;
    *out_is_mono = (br == bg && bg == bb && bb == ba);
}

enum { PAPER_BLANK, PAPER_TAKEN, PAPER_READY };

struct pgb_paper {
    uint8_t *rgba;
    int w, h;
    uint32_t px_u32;
    uint8_t mono_byte;
    bool is_mono;
    pgb_async work;
    atomic_int strip[]; /* of LATER_ROWS rows */
};

static void paper_strip_task(int s, int wid, void *v) {
    (void)wid;
    pgb_paper *const p = (pgb_paper *)v;
    int was = PAPER_BLANK;
    if (!atomic_compare_exchange_strong_explicit(&p->strip[s], &was, PAPER_TAKEN, memory_order_acquire, memory_order_acquire)) return;
    later_clear_rows(p->rgba, p->w, s * LATER_ROWS, PGB_MIN((s + 1) * LATER_ROWS, p->h), p->px_u32, p->mono_byte, p->is_mono);
    atomic_store_explicit(&p->strip[s], PAPER_READY, memory_order_release);
}

/* The strip has its background when this returns, whoever painted it */
static void paper_strip_ready(pgb_paper *p, int s) {
    paper_strip_task(s, 0, p);
    while (atomic_load_explicit(&p->strip[s], memory_order_acquire) != PAPER_READY) sched_yield();
}

pgb_paper *pgb_paper_begin(uint8_t *rgba, int w, int h, uint32_t bg_rgba, int nthreads) {
    enum { WORTH = 4000000 }; /* pixels */
    if (nthreads <= 1 || (uint64_t)w * (uint64_t)h < WORTH || pgb_in_parallel()) return NULL;
    const int n = (h + LATER_ROWS - 1) / LATER_ROWS;
    pgb_paper *p = (pgb_paper *)calloc(1, sizeof(*p) + (size_t)n * sizeof(p->strip[0]));
    if (!p) return NULL;
    p->rgba = rgba; p->w = w; p->h = h;
    later_clear_params(bg_rgba, &p->px_u32, &p->mono_byte, &p->is_mono);
    p->work = (pgb_async){ .fn = paper_strip_task, .ctx = p, .count = n, .max_threads = nthreads };
    pgb_async_go(&p->work);
    return p;
}

void pgb_paper_ready_all(pgb_paper *p) { pgb_async_wait(&p->work); }
void pgb_paper_give_up(pgb_paper *p) { pgb_async_drop(&p->work); }

void pgb_paper_free(pgb_paper *p) {
    if (p) pgb_async_drop(&p->work);
    free(p);
}

static void later_clear_surf(pgb_later *l) {
    if (!l->clear_bg) return;
    l->clear_bg = false;
    if (l->paper) { pgb_paper_ready_all(l->paper); return; }
    uint32_t px_u32;
    uint8_t mono;
    bool is_mono;
    later_clear_params(l->bg_rgba, &px_u32, &mono, &is_mono);
    int w = l->surf->w, h = l->surf->h;
    const uint64_t clear_work = ((uint64_t)w * (uint64_t)h) / 4u;
    if (pgb_parallel_worth(clear_work, l->nthreads)) {
        int bh = 128;
        int nb = (h + bh - 1) / bh;
        later_clear_ctx c = { l->surf->rgba, w, h, bh, px_u32, mono, is_mono };
        pgb_parallel_for_work(nb, l->nthreads, clear_work, later_clear_task, &c);
    } else {
        later_clear_rows(l->surf->rgba, w, 0, h, px_u32, mono, is_mono);
    }
}

static inline void later_seams_take(const pgb_later *l, const later_job *j, int y0, int y1) {
    if (!j->seamed) return;
    pgb_surface s = *l->surf;
    pgb_surf_restore_clip(&s, j->clip);
    pgb_seams_take(j->seamed, &s, l->seams + j->seams, j->n_seams, j->run, j->shape, y0, y1);
}
static inline void later_seams_give(const pgb_later *l, const later_job *j, int y0, int y1) {
    const float rgb[3] = { j->r, j->g, j->b };
    if (j->seamed) pgb_seams_give(j->seamed, l->surf, l->seams + j->seams, j->n_seams, j->kind == LATER_FIELD ? NULL : rgb, j->shape, y0, y1);
}

/* It may be mixed with those around before it gets to the page */
static inline bool later_over_candidate(const later_job *j) { return !j->seamed && pgb_over_candidate(j->plan); }

static void later_draw_direct(const pgb_later *l, const later_job *j, pgb_path *room, int nthreads) {
    if (j->kind == LATER_OVER) { pgb_over_apply(j->map, l->surf, j->y0, j->y1); return; }
    if (j->kind == LATER_LAID) { pgb_laid_rows(j->laid, j->y0, j->y1); return; }
    if (j->kind == LATER_FIELD) {
        const field_rect *const r = l->rects + j->items;
        later_seams_take(l, j, 0, l->surf->h);
        if (!pgb_field_draw(l->surf, r, (int)j->n_items, nthreads)) {
            for (size_t i = 0; i < j->n_items; i++) pgb_field_rows(NULL, l->surf, r + i, j->y0, j->y1);
        }
        later_seams_give(l, j, 0, l->surf->h);
        return;
    }
    if (j->kind == LATER_SEGS) { pgb_raster_stroke_segs_rows(l->surf, j->clip, l->segs + j->items, j->n_items, j->y0, j->y1); return; }
    pgb_clip_state saved = pgb_surf_save_clip(l->surf);
    pgb_surf_restore_clip(l->surf, j->clip);
    if (j->kind == LATER_TEXT) {
        later_text_path(l, j, room);
        if (room->subs_len > 0) {
            pgb_raster_fill(l->surf, room, pgb_mat_ident(), false,
                            j->r, j->g, j->b, j->alpha, j->bm, j->smask, nthreads);
        }
    } else if (j->n_subs > 0) {
        pgb_path path = later_path(l, j);
        if (j->fills) {
            pgb_raster_both(l->surf, &path, j->m, j->even_odd, j->width, j->cap, j->join, j->miter, j->r, j->g, j->b, nthreads);
        } else if (j->kind == LATER_STROKE) {
            pgb_raster_stroke(l->surf, &path, j->m, j->width, j->cap, j->join, j->miter,
                              j->n_dash ? j->dash : NULL, j->n_dash, j->phase,
                              j->r, j->g, j->b, j->alpha, j->bm, j->smask, nthreads);
        } else {
            later_seams_take(l, j, 0, l->surf->h);
            pgb_raster_fill(l->surf, &path, j->m, j->even_odd,
                            j->r, j->g, j->b, j->alpha, j->bm, j->smask, nthreads);
            later_seams_give(l, j, 0, l->surf->h);
        }
    }
    pgb_surf_restore_clip(l->surf, saved);
}

static void later_plan(const pgb_later *l, size_t from, size_t to) {
    /* Worker indices are not guaranteed unique across backends: claim a free plan room */
    int k = 0;
    while (atomic_exchange_explicit(&l->rooms[k].taken, true, memory_order_acquire)) k = (k + 1) % l->n_rooms;
    pgb_plan_room *const plans = &l->rooms[k].plans;
    for (size_t i = from; i < to; i++) {
        later_job *const j = &l->jobs[i];
        if (j->kind == LATER_SEGS || j->kind == LATER_OVER || j->kind == LATER_LAID) continue;
        if (j->kind == LATER_FIELD) {
            if (j->n_items > 1) j->field = pgb_field_prepare(l->surf, l->rects + j->items, (int)j->n_items);
            continue;
        }
        if (j->kind == LATER_STROKE) {
            pgb_path path = later_path(l, j);
            if (path.subs_len == 0) { j->nothing = true; continue; }
            if (j->fills) {
                j->splan = pgb_raster_both_plan(l->surf, j->clip, &path, j->m, j->even_odd, j->width, j->cap, j->join, j->miter,
                                                j->r, j->g, j->b, &j->under, plans);
                continue;
            }
            j->splan = pgb_raster_stroke_plan(l->surf, j->clip, &path, j->m, j->width, j->cap, j->join, j->miter,
                                              j->n_dash ? j->dash : NULL, j->n_dash, j->phase,
                                              j->r, j->g, j->b, j->alpha, j->bm, j->smask, plans);
            continue;
        }
        pgb_path path;
        if (j->kind == LATER_TEXT) {
            later_text_path(l, j, &l->rooms[k].text);
            path = l->rooms[k].text;
        } else {
            path = later_path(l, j);
        }
        if (path.subs_len == 0) { j->nothing = true; continue; }
        j->plan = pgb_raster_fill_plan(l->surf, j->clip, &path, j->kind == LATER_TEXT ? pgb_mat_ident() : j->m, j->even_odd,
                                       j->r, j->g, j->b, j->alpha, j->bm, j->smask, plans);
    }
    atomic_store_explicit(&l->rooms[k].taken, false, memory_order_release);
}

static void later_plan_task(int idx, int wid, void *v) {
    (void)wid;
    const pgb_later *const l = (const pgb_later *)v;
    later_plan(l, (size_t)idx * LATER_PIECE, PGB_MIN(((size_t)idx + 1u) * LATER_PIECE, l->n));
}

static void later_rows_task(int idx, int wid, void *v) {
    (void)wid;
    const later_rows *const r = (const later_rows *)v;
    const pgb_later *const l = r->l;
    const int s = r->active_strips[idx];
    const int y0 = s * LATER_ROWS;
    const int y1 = PGB_MIN(y0 + LATER_ROWS, l->surf->h);
    if (r->clear_bg && l->paper) {
        paper_strip_ready(l->paper, s);
    } else if (r->clear_bg) {
        later_clear_rows(l->surf->rgba, l->surf->w, y0, y1, r->px_u32, r->mono_byte, r->is_mono);
    }
    const uint32_t a = r->strip_off[s], b = r->strip_off[s + 1];
    const pgb_fill_plan *run[PGB_OVER_MAX];
    /* A suffix may erase an arbitrary prefix, including text and strokes.
     * Only retired plans are skipped: parsing, resource checks, preparation
     * and mask ownership all happen outside this purely pixel-local loop. */
    uint32_t first = b;
    if (b - a >= 4) {
        while (first > a && b - first < PGB_OVER_MAX &&
               later_over_candidate(&l->jobs[r->strip_ops[first - 1]])) --first;
        if (first > a && first < b) {
            for (uint32_t i = first; i < b; ++i) run[i - first] = l->jobs[r->strip_ops[i]].plan;
            if (pgb_over_strip(run, (int)(b - first), y0, y1, true)) return;
        }
    }
    uint32_t tested = a;
    for (uint32_t k = a; k < b; k++) {
        const later_job *const j = &l->jobs[r->strip_ops[k]];
        if (k >= tested && b - k >= 4 && later_over_candidate(j)) {
            uint32_t end = k;
            while (end < b && end - k < PGB_OVER_MAX) {
                const pgb_fill_plan *f = l->jobs[r->strip_ops[end]].plan;
                if (!later_over_candidate(&l->jobs[r->strip_ops[end]])) break;
                run[end - k] = f;
                ++end;
            }
            tested = end;
            if (end - k >= 4 && pgb_over_strip(run, (int)(end - k), y0, y1, false)) {
                k = end - 1;
                continue;
            }
        }
        if (j->kind == LATER_OVER) pgb_over_apply(j->map, l->surf, y0, y1);
        else if (j->kind == LATER_LAID) pgb_laid_rows(j->laid, y0, y1);
        else if (j->kind == LATER_FIELD) {
            later_seams_take(l, j, y0, y1);
            pgb_field_rows(j->field, l->surf, l->rects + j->items, PGB_MAX(y0, j->y0), PGB_MIN(y1, j->y1));
            later_seams_give(l, j, y0, y1);
        } else if (j->kind == LATER_SEGS)
            pgb_raster_stroke_segs_rows(l->surf, j->clip, l->segs + j->items, j->n_items, PGB_MAX(y0, j->y0), PGB_MIN(y1, j->y1));
        else if (j->kind == LATER_STROKE) {
            if (j->under) pgb_raster_fill_rows(j->under, y0, y1);
            pgb_raster_stroke_rows(j->splan, y0, y1);
        } else {
            later_seams_take(l, j, y0, y1);
            pgb_raster_fill_rows(j->plan, y0, y1);
            later_seams_give(l, j, y0, y1);
        }
    }
}

static bool later_room(void **a, size_t *cap, size_t n, size_t more, size_t size) {
    if (n + more <= *cap) return true;
    const size_t c = PGB_MAX(*cap * 2u, n + more + 64u);
    void *p = realloc(*a, c * size);
    if (!p) return false;
    *a = p;
    *cap = c;
    return true;
}

/* The jobs [from, to) that reach each strip, in the order they came. False if there is no room */
static bool later_deal(pgb_later *l, size_t from, size_t to, bool clear_bg) {
    const int H = l->surf->h, ns = (H + LATER_ROWS - 1) / LATER_ROWS;
    l->n_active = 0;
    if ((size_t)(ns + 1) > l->strip_cap) {
        const size_t nc = (size_t)(ns + 1);
        uint32_t *no = (uint32_t *)realloc(l->strip_off, nc * sizeof(uint32_t));
        if (no) l->strip_off = no;
        uint32_t *ncur = (uint32_t *)realloc(l->strip_cur, nc * sizeof(uint32_t));
        if (ncur) l->strip_cur = ncur;
        int *na = (int *)realloc(l->active_strips, nc * sizeof(int));
        if (na) l->active_strips = na;
        if (!no || !ncur || !na) return false;
        l->strip_cap = nc;
    }

    memset(l->strip_off, 0, (size_t)(ns + 1) * sizeof(uint32_t));
    size_t total_refs = 0;
    for (size_t i = from; i < to; i++) {
        const int y0 = PGB_MAX(l->span[i][0], 0), y1 = PGB_MIN(l->span[i][1], H);
        if (y0 >= y1) continue;
        const int s0 = y0 / LATER_ROWS, s1 = (y1 + LATER_ROWS - 1) / LATER_ROWS;
        for (int s = s0; s < s1; s++) l->strip_off[s + 1]++;
        total_refs += (size_t)(s1 - s0);
    }
    for (int s = 0; s < ns; s++) l->strip_off[s + 1] += l->strip_off[s];

    if (total_refs > l->strip_ops_cap) {
        const size_t nc = PGB_MAX(l->strip_ops_cap * 2u, total_refs + 256u);
        uint32_t *nops = (uint32_t *)realloc(l->strip_ops, nc * sizeof(uint32_t));
        if (!nops) return false;
        l->strip_ops = nops;
        l->strip_ops_cap = nc;
    }

    memcpy(l->strip_cur, l->strip_off, (size_t)ns * sizeof(uint32_t));
    for (size_t i = from; i < to; i++) {
        const int y0 = PGB_MAX(l->span[i][0], 0), y1 = PGB_MIN(l->span[i][1], H);
        if (y0 >= y1) continue;
        const int s0 = y0 / LATER_ROWS, s1 = (y1 + LATER_ROWS - 1) / LATER_ROWS;
        for (int s = s0; s < s1; s++) l->strip_ops[l->strip_cur[s]++] = (uint32_t)i;
    }
    for (int s = 0; s < ns; s++)
        if (clear_bg || l->strip_off[s + 1] > l->strip_off[s]) l->active_strips[l->n_active++] = s;
    l->paint = (later_rows){ l, l->strip_off, l->strip_ops, l->active_strips, clear_bg, 0, 0, false };
    if (clear_bg) later_clear_params(l->bg_rgba, &l->paint.px_u32, &l->paint.mono_byte, &l->paint.is_mono);
    return true;
}

/* Whether it needs no plan, or none that says its rows */
static bool later_has_rows(const later_job *j) {
    return j->kind == LATER_SEGS || j->kind == LATER_OVER || j->kind == LATER_LAID || (j->kind == LATER_FIELD && (j->n_items == 1 || j->field));
}

/* The rows of each job. Says if all are ready to be drawn by strips */
static bool later_spans(pgb_later *l) {
    if (l->n > l->span_cap) {
        const size_t nc = PGB_MAX(l->span_cap * 2u, l->n + 64u);
        int32_t (*ns)[2] = (int32_t (*)[2])realloc(l->span, nc * sizeof(*ns));
        if (!ns) { free(l->span); l->span = NULL; l->span_cap = 0; return false; }
        l->span = ns;
        l->span_cap = nc;
    }
    bool all = true;
    for (size_t i = 0; i < l->n; i++) {
        const later_job *const j = &l->jobs[i];
        int y0 = 0, y1 = 0;
        if (later_has_rows(j)) { y0 = j->y0; y1 = j->y1; }
        else if (j->splan) {
            pgb_raster_stroke_span(j->splan, &y0, &y1);
            if (j->under) {
                int u0, u1;
                pgb_raster_fill_span(j->under, &u0, &u1);
                if (u0 < u1) { y0 = y0 < y1 ? PGB_MIN(y0, u0) : u0; y1 = PGB_MAX(y1, u1); }
            }
        }
        else if (j->plan) pgb_raster_fill_span(j->plan, &y0, &y1);
        else              all = all && j->nothing;
        l->span[i][0] = y0;
        l->span[i][1] = y0 < y1 ? y1 : y0;
    }
    return all;
}

/* Jobs whose plans are made: each strip of the page goes once through all that follow one another */
static void later_draw_planned(pgb_later *l) {
    pgb_path room;
    pgb_path_init(&room);
    for (size_t i = 0; i < l->n;) {
        size_t to = i;
        double work = 0.0;
        for (; l->span && to < l->n; to++) {
            const later_job *const j = &l->jobs[to];
            if (!(j->nothing || j->plan || j->splan || later_has_rows(j))) break;
            if (l->span[to][0] < l->span[to][1]) work += (double)j->work;
        }
        if (to > i && later_deal(l, i, to, l->clear_bg)) {
            const uint64_t est = (uint64_t)(work * LATER_WORK_NS) + (l->clear_bg ? (uint64_t)l->surf->w * (uint64_t)l->surf->h / 4u : 0u);
            l->clear_bg = false;
            pgb_parallel_for_work(l->n_active, l->nthreads, est, later_rows_task, &l->paint);
        } else {
            later_clear_surf(l);
            for (to = PGB_MAX(to, i + 1u); i < to; i++) {
                const later_job *const j = &l->jobs[i];
                const int jnt = pgb_parallel_worth((uint64_t)((double)j->work * LATER_WORK_NS), l->nthreads) ? l->nthreads : 1;
                later_draw_direct(l, j, &room, jnt);
            }
        }
        i = to;
    }
    pgb_path_free(&room);
    later_clear_surf(l);
}

static void behind_paint_task(int idx, int wid, void *v) {
    pgb_later *const l = (pgb_later *)v;
    later_rows_task(idx, wid, &l->paint);
    atomic_fetch_sub_explicit(&l->to_paint, 1, memory_order_release);
}

/* Whoever is done with the last piece has the painting begin */
static void behind_plan_task(int idx, int wid, void *v) {
    (void)wid;
    pgb_later *const l = (pgb_later *)v;
    later_plan(l, (size_t)idx * l->piece, PGB_MIN(((size_t)idx + 1u) * l->piece, l->n));
    if (atomic_fetch_sub_explicit(&l->to_plan, 1, memory_order_acq_rel) != 1) return;
    l->is_painted = later_spans(l) && later_deal(l, 0, l->n, l->clear_bg);
    const int strips = l->is_painted ? l->n_active : 0;
    l->painting = (pgb_async){ .fn = behind_paint_task, .ctx = l, .count = strips, .max_threads = l->nthreads };
    atomic_store_explicit(&l->to_paint, strips, memory_order_release);
    if (strips > 0) pgb_async_go(&l->painting);
}

/* The list behind is on the page when this returns */
static void later_wait(pgb_later *l) {
    if (!l->is_out) return;
    pgb_later *const b = l->behind;
    pgb_async_wait(&b->planning);
    if (!b->is_painted) later_draw_planned(b);
    else if (b->painting.count > 0) pgb_async_wait(&b->painting);
    b->clear_bg = false;
    later_release_jobs(b);
    l->is_out = false;
}

/* Has the other cores draw what there is while the list is filled again */
static bool later_hand_out(pgb_later *l) {
    if (l->is_out || !pgb_parallel_worth((uint64_t)(l->work * LATER_WORK_NS), l->nthreads)) return false;
    if (!l->behind && !(l->behind = pgb_later_new(l->surf, l->nthreads))) return false;
    if (l->surf->track_dirty) pgb_surface_mark_dirty_full(l->surf);
    pgb_later *const b = l->behind;
#define LATER_SWAP(type, f) do { type const was = l->f; l->f = b->f; b->f = was; } while (0)
    LATER_SWAP(later_job *, jobs);       LATER_SWAP(size_t, n);       LATER_SWAP(size_t, cap);
    LATER_SWAP(glyph_run_item *, items); LATER_SWAP(size_t, n_items); LATER_SWAP(size_t, cap_items);
    LATER_SWAP(pgb_stroke_seg *, segs);  LATER_SWAP(size_t, n_segs);  LATER_SWAP(size_t, cap_segs);
    LATER_SWAP(field_rect *, rects);     LATER_SWAP(size_t, n_rects); LATER_SWAP(size_t, cap_rects);
    LATER_SWAP(pgb_pt *, pts);           LATER_SWAP(size_t, n_pts);   LATER_SWAP(size_t, cap_pts);
    LATER_SWAP(pgb_subpath *, subs);     LATER_SWAP(size_t, n_subs);  LATER_SWAP(size_t, cap_subs);
    LATER_SWAP(pgb_bend *, bends);         LATER_SWAP(size_t, n_bends); LATER_SWAP(size_t, cap_bends);
    LATER_SWAP(pgb_seam *, seams);       LATER_SWAP(size_t, n_seams); LATER_SWAP(size_t, cap_seams);
    LATER_SWAP(double, work);            LATER_SWAP(bool, clear_bg);
    LATER_SWAP(size_t, mask_bytes);
    LATER_SWAP(size_t, maps);
    LATER_SWAP(size_t, laid_bytes);
#undef LATER_SWAP
    b->bg_rgba = l->bg_rgba;
    b->paper = l->paper;
    b->as_was = *l->surf;
    b->surf = &b->as_was;
    b->piece = PGB_MIN(b->n / ((size_t)b->nthreads * 8u) + 1u, 16u);
    const int pieces = (int)((b->n + b->piece - 1u) / b->piece);
    b->is_painted = false;
    atomic_store_explicit(&b->to_plan, pieces, memory_order_relaxed);
    atomic_store_explicit(&b->to_paint, INT_MAX, memory_order_relaxed);
    b->planning = (pgb_async){ .fn = behind_plan_task, .ctx = b, .count = pieces, .max_threads = b->nthreads };
    l->is_out = true;
    pgb_async_go(&b->planning);
    return true;
}

static size_t later_mem_used(const pgb_later *l) {
    return l->n * sizeof(later_job) + l->n_items * sizeof(glyph_run_item) + l->n_segs * sizeof(pgb_stroke_seg)
         + l->n_pts * sizeof(pgb_pt) + l->n_subs * sizeof(pgb_subpath) + l->n_rects * sizeof(field_rect)
         + l->n_bends * sizeof(pgb_bend) + l->n_seams * sizeof(pgb_seam) + l->maps * sizeof(pgb_over_map) + l->laid_bytes;
}

/* Room for one more in the list */
static void later_next(pgb_later *l) {
    const bool full = l->n >= LATER_JOBS || later_mem_used(l) >= LATER_MEM_CAP || l->mask_bytes >= LATER_MASK_CAP;
    if (!full && (l->n % 16u != 0 || (l->n < LATER_BATCH && l->work < 2 * LATER_BATCH))) return;
    if (l->is_out && (full || l->n_pts >= LATER_AHEAD || atomic_load_explicit(&l->behind->to_paint, memory_order_acquire) == 0)) later_wait(l);
    if (!later_hand_out(l) && full) pgb_later_settle(l);
}

void pgb_later_settle(pgb_later *l) {
    if (!l || (l->n == 0 && !l->clear_bg && !l->is_out)) return;
    pgb_later *const was = g_later;
    g_later = NULL;
    const uint64_t work = (uint64_t)(l->work * LATER_WORK_NS), px = (uint64_t)l->surf->w * (uint64_t)l->surf->h;
    const bool strips = (l->n >= 4 && pgb_parallel_worth(work + (l->clear_bg ? px / 4u : 0u), l->nthreads)) ||
                        (l->n > 0 && l->clear_bg && px >= 1000000u);
    if (l->n > 0 && l->surf->track_dirty) pgb_surface_mark_dirty_full(l->surf);
    if (strips) {
        const int pieces = (int)((l->n + LATER_PIECE - 1u) / LATER_PIECE);
        if (l->is_out) { /* its plans need not wait for the list behind */
            l->planning = (pgb_async){ .fn = later_plan_task, .ctx = l, .count = pieces, .max_threads = l->nthreads };
            pgb_async_go(&l->planning);
            later_wait(l);
            pgb_async_wait(&l->planning);
        } else {
            pgb_parallel_for_work(pieces, l->nthreads, work / 4u, later_plan_task, l);
        }
        (void)later_spans(l);
        later_draw_planned(l);
    } else {
        later_wait(l);
        later_clear_surf(l);
        pgb_path room;
        pgb_path_init(&room);
        for (size_t i = 0; i < l->n; i++) {
            const int jnt = pgb_parallel_worth((uint64_t)((double)l->jobs[i].work * LATER_WORK_NS), l->nthreads) ? l->nthreads : 1;
            later_draw_direct(l, &l->jobs[i], &room, jnt);
        }
        pgb_path_free(&room);
    }
    later_release_jobs(l);
    g_later = was;
}

/* The job that was put last keeps its masks, which most of the time are those of the one before */
static void later_keep_masks(pgb_later *l, pgb_mask_ref *clip_ref, pgb_mask_ref *smask_ref) {
    later_job *const j = &l->jobs[l->n - 1];
    const later_job *const was = l->n > 1 ? j - 1 : NULL;
    if (!was || was->clip_ref != clip_ref) l->mask_bytes += pgb_mask_ref_bytes(clip_ref);
    if (!was || was->smask_ref != smask_ref) l->mask_bytes += pgb_mask_ref_bytes(smask_ref);
    j->clip_ref = pgb_mask_ref_retain(clip_ref);
    j->smask_ref = pgb_mask_ref_retain(smask_ref);
}

static bool later_add_text(pgb_later *l, const later_job *j, const glyph_run_item *items) {
    later_next(l);
    if (!later_room((void **)&l->jobs, &l->cap, l->n, 1, sizeof(*l->jobs)) ||
        !later_room((void **)&l->items, &l->cap_items, l->n_items, j->n_items, sizeof(*items))) return false;
    memcpy(l->items + l->n_items, items, j->n_items * sizeof(*items));
    later_job nj = *j;
    nj.items = l->n_items;
    nj.clip = pgb_surf_save_clip(l->surf);
    l->jobs[l->n++] = nj;
    later_keep_masks(l, l->cur_clip_ref, l->cur_smask_ref);
    l->n_items += j->n_items;
    l->work += j->work;
    return true;
}

static bool later_add_path(pgb_later *l, later_job *j, const pgb_surface *surf, pgb_mask_ref *clip_ref,
                           pgb_mask_ref *smask_ref, const pgb_path *path) {
    if (surf != l->surf || path->subs_len == 0 || path->subs_len > LATER_PTS || path->pts_len > LATER_PTS ||
        path->has_deferred_cubics || path->px_tol != 0.0) return false;
    double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
    bool known = true;
    for (size_t i = 0; i < path->pts_len; i++) {
        double x, y;
        pgb_mat_apply(j->m, path->pts[i].x, path->pts[i].y, &x, &y);
        known = known && isfinite(x) && isfinite(y);
        x0 = PGB_MIN(x0, x); x1 = PGB_MAX(x1, x);
        y0 = PGB_MIN(y0, y); y1 = PGB_MAX(y1, y);
    }
    later_next(l);
    const size_t nb = j->kind == LATER_STROKE ? path->n_bends : 0;
    if (!known || !later_room((void **)&l->jobs, &l->cap, l->n, 1, sizeof(*l->jobs)) ||
        !later_room((void **)&l->pts, &l->cap_pts, l->n_pts, path->pts_len, sizeof(pgb_pt)) ||
        !later_room((void **)&l->subs, &l->cap_subs, l->n_subs, path->subs_len, sizeof(pgb_subpath)) ||
        (nb > 0 && !later_room((void **)&l->bends, &l->cap_bends, l->n_bends, nb, sizeof(pgb_bend)))) return false;
    const double w = pgb_clampd(x1 - x0, 0.0, surf->w), h = pgb_clampd(y1 - y0, 0.0, surf->h);
    j->work = (float)(1.0 + (double)path->pts_len * (j->kind == LATER_STROKE ? 0.4 : 0.15) + w * h / 8000.0);
    j->pts = l->n_pts;
    j->subs = l->n_subs;
    j->n_pts = path->pts_len;
    j->n_subs = path->subs_len;
    j->simple = path->simple;
    j->piled = path->piled;
    j->ring_from = path->ring_from;
    j->bends_off = l->n_bends;
    j->n_bends = nb;
    j->clip = pgb_surf_save_clip(surf);
    memcpy(l->pts + l->n_pts, path->pts, path->pts_len * sizeof(pgb_pt));
    memcpy(l->subs + l->n_subs, path->subs, path->subs_len * sizeof(pgb_subpath));
    if (nb > 0) memcpy(l->bends + l->n_bends, path->bends, nb * sizeof(pgb_bend));
    l->n_pts += path->pts_len;
    l->n_subs += path->subs_len;
    l->n_bends += nb;
    l->jobs[l->n++] = *j;
    later_keep_masks(l, clip_ref, smask_ref);
    l->work += j->work;
    return true;
}

/* The job that was put last shares sides with others */
static void later_keep_seams(pgb_later *l, const pgb_seamed *seamed) {
    if (!seamed || !later_room((void **)&l->seams, &l->cap_seams, l->n_seams, seamed->n, sizeof(*l->seams))) return;
    later_job *const j = &l->jobs[l->n - 1];
    memcpy(l->seams + l->n_seams, seamed->of, seamed->n * sizeof(*l->seams));
    j->seamed = seamed->m;
    j->seams = l->n_seams;
    j->n_seams = seamed->n;
    j->run = seamed->run;
    j->shape = seamed->shape;
    l->n_seams += seamed->n;
}

bool pgb_later_fill(pgb_later *l, const pgb_surface *surf, pgb_mask_ref *clip_ref, const pgb_path *path, pgb_mat m, bool even_odd,
                    float r, float g, float b, float alpha, pgb_blend_mode bm, const uint8_t *smask, pgb_mask_ref *smask_ref, const pgb_seamed *seamed) {
    /* Only the interpreter's current, unsent tail is mutable. Comparing the
     * actual representation can lose a hit but can never create a false one.
     * Four vertices, one contour: both fill rules take the same rectangle. */
    if (l->n && !seamed && surf == l->surf && !surf->clip && !smask && bm == PGB_BM_NORMAL &&
        path->subs_len == 1 && path->pts_len == 4 && path->subs[0].count == 4 && path->subs[0].start == 0 &&
        !path->has_deferred_cubics && path->px_tol == 0.0 &&
        r >= 0 && r <= 1 && g >= 0 && g <= 1 && b >= 0 && b <= 1 && alpha >= 0 && alpha <= 1) {
        later_job *tail = &l->jobs[l->n - 1];
        if ((tail->kind == LATER_OVER || (tail->kind == LATER_FILL && !tail->seamed)) && tail->n_pts == 4 && tail->n_subs == 1 &&
            !tail->clip.clip && !tail->smask && tail->bm == PGB_BM_NORMAL &&
            l->subs[tail->subs].start == 0 && l->subs[tail->subs].count == 4 &&
            !memcmp(&tail->m, &m, sizeof(m)) && !memcmp(l->pts + tail->pts, path->pts, 4 * sizeof(pgb_pt))) {
            if (tail->kind == LATER_FILL && l->maps < 256) {
                pgb_over_map *map = pgb_over_begin(l->surf, path, m, tail->r, tail->g, tail->b, tail->alpha);
                if (map) {
                    tail->map = map;
                    tail->kind = LATER_OVER;
                    tail->y0 = map->y0; tail->y1 = map->y1;
                    l->maps++;
                }
            }
            if (tail->kind == LATER_OVER) {
                pgb_over_append(tail->map, r, g, b, alpha);
                return true;
            }
        }
    }
    later_job j;
    memset(&j, 0, sizeof(j));
    j.kind = LATER_FILL; j.m = m; j.even_odd = even_odd;
    j.r = r; j.g = g; j.b = b; j.alpha = alpha; j.bm = bm; j.smask = smask;
    if (!later_add_path(l, &j, surf, clip_ref, smask_ref, path)) return false;
    later_keep_seams(l, seamed);
    return true;
}

bool pgb_later_both(pgb_later *l, const pgb_surface *surf, pgb_mask_ref *clip_ref, const pgb_path *path, pgb_mat ctm, bool even_odd,
                    double width, int cap, int join, double miter, float r, float g, float b) {
    later_job j;
    memset(&j, 0, sizeof(j));
    j.kind = LATER_STROKE; j.fills = true; j.even_odd = even_odd;
    j.m = ctm; j.width = width; j.cap = cap; j.join = join; j.miter = miter;
    j.r = r; j.g = g; j.b = b; j.alpha = 1.0f; j.bm = PGB_BM_NORMAL;
    return later_add_path(l, &j, surf, clip_ref, NULL, path);
}

bool pgb_later_stroke(pgb_later *l, const pgb_surface *surf, pgb_mask_ref *clip_ref, const pgb_path *path, pgb_mat ctm,
                      double width, int cap, int join, double miter,
                      const double *dash, int n_dash, double phase,
                      float r, float g, float b, float alpha, pgb_blend_mode bm, const uint8_t *smask, pgb_mask_ref *smask_ref) {
    if (n_dash > LATER_DASH) return false;
    later_job j;
    memset(&j, 0, sizeof(j));
    j.kind = LATER_STROKE; j.m = ctm; j.width = width; j.cap = cap; j.join = join; j.miter = miter; j.n_dash = n_dash; j.phase = phase;
    for (int i = 0; i < n_dash; i++) j.dash[i] = dash[i];
    j.r = r; j.g = g; j.b = b; j.alpha = alpha; j.bm = bm; j.smask = smask;
    return later_add_path(l, &j, surf, clip_ref, smask_ref, path);
}

bool pgb_later_laid(pgb_later *l, const pgb_surface *surf, pgb_mask_ref *clip_ref, const pgb_surface *src, bool owned, pgb_mat m,
                    double alpha, pgb_blend_mode bm, const uint8_t *smask, pgb_mask_ref *smask_ref) {
    if (surf != l->surf) return false;
    later_next(l);
    if (!later_room((void **)&l->jobs, &l->cap, l->n, 1, sizeof(*l->jobs))) return false;
    later_job j;
    memset(&j, 0, sizeof(j));
    j.kind = LATER_LAID;
    int rows[2];
    double ns;
    size_t bytes;
    if (!(j.laid = pgb_laid_new(surf, src, owned, m, alpha, bm, smask, rows, &ns, &bytes))) return false;
    if (rows[0] >= rows[1]) {
        pgb_laid_free(j.laid);
        return true;
    }
    j.y0 = rows[0];
    j.y1 = rows[1];
    j.work = (float)(ns / LATER_WORK_NS);
    l->jobs[l->n++] = j;
    later_keep_masks(l, clip_ref, smask_ref);
    l->laid_bytes += bytes;
    l->work += j.work;
    return true;
}

bool pgb_later_field(pgb_later *l, const pgb_surface *surf, const field_rect *r, int n, const pgb_seamed *seamed) {
    if (surf != l->surf || surf->clip || n <= 0) return false;
    later_next(l);
    if (!later_room((void **)&l->jobs, &l->cap, l->n, 1, sizeof(*l->jobs)) ||
        !later_room((void **)&l->rects, &l->cap_rects, l->n_rects, (size_t)n, sizeof(*r))) return false;
    later_job j;
    memset(&j, 0, sizeof(j));
    j.kind = LATER_FIELD;
    j.items = l->n_rects;
    j.n_items = (size_t)n;
    double top = r[0].t, end = r[0].b, area = 0.0;
    for (int i = 0; i < n; i++) {
        top = fmin(top, r[i].t);
        end = fmax(end, r[i].b);
        area += (r[i].r - r[i].l) * (r[i].b - r[i].t);
    }
    j.y0 = pgb_ifloor(top);
    j.y1 = pgb_iceil(end);
    j.work = (float)(1.0 + 0.1 * n + fmin(area, (double)surf->w * surf->h) / 8000.0);
    memcpy(l->rects + l->n_rects, r, (size_t)n * sizeof(*r));
    l->n_rects += (size_t)n;
    l->jobs[l->n++] = j;
    l->work += j.work;
    later_keep_seams(l, seamed);
    return true;
}

bool pgb_later_segs(pgb_later *l, const pgb_surface *surf, pgb_mask_ref *clip_ref, const pgb_stroke_seg *segs, size_t n) {
    if (surf != l->surf || n > LATER_SEGS_MOST || !pgb_stroke_segs_apart(segs, n)) return false;
    for (size_t at = 0; at < n; at += LATER_SEGS_EACH) {
        later_next(l);
        later_job j;
        memset(&j, 0, sizeof(j));
        j.kind = LATER_SEGS;
        j.n_items = PGB_MIN(n - at, (size_t)LATER_SEGS_EACH);
        float y0 = (float)surf->h, y1 = 0.0f;
        double work = 0.0;
        for (size_t i = at; i < at + j.n_items; i++) {
            const pgb_stroke_seg *const s = &segs[i];
            y0 = PGB_MIN(y0, s->miny); y1 = PGB_MAX(y1, s->maxy);
            work += 0.2 + pgb_clampd((double)s->maxy - s->miny, 0.0, surf->h) * 0.01 +
                    pgb_clampd(fabs((double)s->x1 - s->x0) * s->wpx, 0.0, 1e6) / 8000.0;
        }
        if (!later_room((void **)&l->jobs, &l->cap, l->n, 1, sizeof(*l->jobs)) ||
            !later_room((void **)&l->segs, &l->cap_segs, l->n_segs, j.n_items, sizeof(*segs))) {
            pgb_later_settle(l);
            if (at == 0) return false;
            pgb_raster_stroke_batch(l->surf, segs + at, n - at, l->nthreads);
            return true;
        }
        j.y0 = y0 > 0.0f ? pgb_ifloorf(y0) : 0;
        j.y1 = y1 < (float)surf->h ? pgb_iceilf(y1) : surf->h;
        j.work = (float)work;
        j.clip = pgb_surf_save_clip(surf);
        j.items = l->n_segs;
        memcpy(l->segs + l->n_segs, segs + at, j.n_items * sizeof(*segs));
        l->n_segs += j.n_items;
        l->jobs[l->n++] = j;
        later_keep_masks(l, clip_ref, NULL);
        l->work += work;
    }
    return true;
}

static inline void text_settle(void) { if (g_later) pgb_later_settle(g_later); }
static inline int text_nthreads(int nthreads) {
    return (g_later && g_later->nthreads > nthreads) ? g_later->nthreads : nthreads;
}

static bool later_add_glyph_path(pgb_path *dev_path, pgb_surface *surf,
                                 float fr, float fg, float fb, float fa,
                                 pgb_blend_mode bm, const uint8_t *smask) {
    if (!g_later || !surf || surf != g_later->surf) return false;
    double saved_tol = dev_path->px_tol;
    dev_path->px_tol = 0.0;
    bool ok = pgb_later_fill(g_later, surf, g_later->cur_clip_ref, dev_path, pgb_mat_ident(), false,
                             fr, fg, fb, fa, bm, smask, g_later->cur_smask_ref, NULL);
    dev_path->px_tol = saved_tol;
    return ok;
}

static bool render_truetype_run_cached(ttf_cache_slot *slot, const uint8_t *ttf_data, size_t ttf_len,
                                       bool force_vm,
                                       const glyph_run_item *items, size_t n_glyphs,
                                       double font_size, double tc, double tw, double tz, double trise,
                                       pgb_mat tm, pgb_mat ctm, pgb_surface *surf,
                                       float r, float g, float b, float alpha,
                                       pgb_blend_mode bm, const uint8_t *smask,
                                       int render_mode, pgb_path *clip_out,
                                       double *out_adv_x, double *out_adv_y, int nthreads) {
    (void)tc; (void)tw;
    ttf_font tf_local;
    if (slot) {
        if (force_vm && !slot->tf.needs_vm) {
            text_settle();
            if (slot->glyph_sign) memset(slot->glyph_sign, 0, (size_t)slot->tf.num_glyphs);
            ttf_fit_free(slot);
            slot->tf.needs_vm = true;
        }
    } else {
        if (!ttf_init(&tf_local, ttf_data, ttf_len)) return false;
        if (force_vm) tf_local.needs_vm = true;
    }
    const ttf_font *tf = slot ? &slot->tf : &tf_local;

    double th = tz * 0.01;
    double scale = font_size / (double)tf->units_per_em;
    pgb_mat t2d = pgb_mat_mul(tm, ctm);
    double dev_scale = pgb_mat_scale(t2d);
    double dev_h = fabs(font_size) * dev_scale;

    if (g_later && slot && render_mode == 0 && surf && surf == g_later->surf && n_glyphs > 0) {
        ttf_run_path(slot, tf, items, n_glyphs, scale, th, trise, t2d, false, false, NULL, out_adv_x, out_adv_y);
        for (size_t i = 0; i < n_glyphs; i++) (void)ttf_glyph_simple_sign(slot, tf, items[i].gid); /* the threads only read it */
        later_job j;
        memset(&j, 0, sizeof(j));
        double h_wt = dev_h > 12.0 ? (dev_h * dev_h) / 144.0 : 1.0;
        if (h_wt > 16.0) h_wt = 16.0;
        j.kind = LATER_TEXT; j.work = (float)((double)n_glyphs * h_wt);
        j.slot = slot; j.n_items = n_glyphs; j.scale = scale; j.th = th; j.trise = trise; j.m = t2d;
        j.r = r; j.g = g; j.b = b; j.alpha = alpha; j.bm = bm; j.smask = smask;
        if (later_add_text(g_later, &j, items)) return true;
        text_settle();
    }

    if (slot && render_mode != 3 && n_glyphs > 0) {
        for (size_t i = 0; i < n_glyphs; i++) (void)ttf_glyph_simple_sign(slot, tf, items[i].gid); /* the threads only read it */
    }

    pgb_path dev_path;
    pgb_path_init(&dev_path);
    dev_path.px_tol = GLYPH_PX_TOL;
    if (!clip_out) dev_path.raw_overflow = true;
    const bool apart = ttf_run_path(slot, tf, items, n_glyphs, scale, th, trise, t2d, render_mode != 3, render_mode == 0, &dev_path, out_adv_x, out_adv_y);

    if (dev_path.subs_len > 0) {
        dev_path.simple = apart;
        emit_dev_glyph_path(&dev_path, surf, r, g, b, alpha, bm, smask,
                            render_mode, clip_out, dev_h * 0.04, nthreads);
    }
    pgb_path_free(&dev_path);
    return true;
}

static bool render_truetype_run(const uint8_t *ttf_data, size_t ttf_len, bool force_vm,
                                const glyph_run_item *items, size_t n_glyphs,
                                double font_size, double tc, double tw, double tz, double trise,
                                pgb_mat tm, pgb_mat ctm, pgb_surface *surf,
                                float r, float g, float b, float alpha,
                                pgb_blend_mode bm, const uint8_t *smask,
                                int render_mode, pgb_path *clip_out,
                                double *out_adv_x, double *out_adv_y, int nthreads) {
    return render_truetype_run_cached(NULL, ttf_data, ttf_len, force_vm, items, n_glyphs,
                                      font_size, tc, tw, tz, trise, tm, ctm, surf,
                                      r, g, b, alpha, bm, smask,
                                      render_mode, clip_out, out_adv_x, out_adv_y, nthreads);
}

/* ============================================================================
 * 3. CFF / Type1C Font Parser & Type 2 CharString Interpreter (FontFile3)
 *    Supports both Name-keyed CFF and CID-keyed CFF (CIDFontType0) + OpenType
 * ============================================================================ */
typedef struct cff_index {
    uint16_t count;
    uint8_t off_size;
    const uint8_t *offs;
    const uint8_t *base;
    uint32_t last;  /* offset of the end of the last item: no item may go past it */
    size_t end_off;
} cff_index;

static uint32_t cff_rd_off(const uint8_t *p, uint8_t sz) {
    uint32_t v = 0;
    for (uint8_t i = 0; i < sz; i++) v = (v << 8) | p[i];
    return v;
}

static bool cff_parse_index(const uint8_t *data, size_t len, size_t off, cff_index *ix) {
    memset(ix, 0, sizeof(*ix));
    if (off + 2u > len) return false;
    uint16_t cnt = rd_u16be(data + off);
    ix->count = cnt;
    if (cnt == 0) { ix->end_off = off + 2u; return true; }
    if (off + 3u > len) return false;
    uint8_t osz = data[off + 2u];
    if (osz < 1 || osz > 4) return false;
    size_t offs_pos = off + 3u;
    size_t offs_bytes = (size_t)(cnt + 1u) * (size_t)osz;
    if (offs_pos + offs_bytes > len) return false;
    uint32_t last_off = cff_rd_off(data + offs_pos + (size_t)cnt * (size_t)osz, osz);
    if (last_off < 1u) return false;
    size_t base_pos = offs_pos + offs_bytes - 1u;
    if (base_pos + last_off > len) return false;
    ix->off_size = osz;
    ix->offs = data + offs_pos;
    ix->base = data + base_pos;
    ix->last = last_off;
    ix->end_off = base_pos + last_off;
    return true;
}

static bool cff_index_item(const cff_index *ix, uint16_t idx, const uint8_t **ptr, size_t *sz) {
    if (idx >= ix->count) return false;
    uint32_t o0 = cff_rd_off(ix->offs + (size_t)idx * ix->off_size, ix->off_size);
    uint32_t o1 = cff_rd_off(ix->offs + (size_t)(idx + 1u) * ix->off_size, ix->off_size);
    if (o0 < 1u || o1 < o0 || o1 > ix->last) return false;
    *ptr = ix->base + o0;
    *sz = (size_t)(o1 - o0);
    return true;
}

/* A real number of a dictionary: half a byte for each digit or sign, up to one that is 15. All are read, however many */
static double cff_real(const uint8_t **pp, const uint8_t *end) {
    static const char k_half[16][3] = { "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".", "E", "E-", "", "-", "" };
    const uint8_t *const p = *pp;
    size_t n = 0, len = 0;
    while (p + n < end && (p[n] >> 4) != 15 && (p[n] & 15) != 15) n++;
    if (p + n < end) n++;
    *pp = p + n;
    uint8_t few[64] = "", *const s = 4 * n > sizeof(few) ? (uint8_t *)calloc(n, 4) : few;
    double v = 0.0;
    if (!s) return v;
    for (size_t i = 0; i < 2 * n; i++) {
        const int half = i & 1 ? p[i / 2] & 15 : p[i / 2] >> 4;
        if (half == 15) break;
        for (const char *c = k_half[half]; *c; c++) s[len++] = (uint8_t)*c;
    }
    pgb_parse_double_slow(s, s + len, &v);
    if (s != few) free(s);
    return v;
}

typedef struct cff_dict_vals {
    int32_t encoding_off; /* 0 = Standard, 1 = Expert, else offset */
    int32_t charset_off;
    int32_t charstrings_off;
    int32_t priv_size;
    int32_t priv_off;
    int32_t subrs_off;
    int32_t fdarray_off;
    int32_t fdselect_off;
    bool is_cid;
    double font_mat[6];
    bool has_fm;
    double def_width, nom_width;
} cff_dict_vals;

/* What is no place at all is the same one on every processor */
static inline int32_t cff_place(double v) { return v > -2147483649.0 && v < 2147483648.0 ? (int32_t)v : INT32_MIN; }

static void cff_parse_dict(const uint8_t *p, size_t len, cff_dict_vals *v, bool is_priv) {
    const uint8_t *end = p + len;
    double stk[48];
    int sp = 0;
    while (p < end) {
        uint8_t b0 = *p++;
        if (b0 <= 21) {
            int op = b0;
            if (b0 == 12 && p < end) op = 0x100 | (*p++);
            if (!is_priv) {
                if (op == 15 && sp >= 1) v->charset_off = cff_place(stk[0]);
                else if (op == 16 && sp >= 1) v->encoding_off = cff_place(stk[0]);
                else if (op == 17 && sp >= 1) v->charstrings_off = cff_place(stk[0]);
                else if (op == 18 && sp >= 2) { v->priv_size = cff_place(stk[0]); v->priv_off = cff_place(stk[1]); }
                else if (op == (0x100 | 30)) v->is_cid = true; /* ROS */
                else if (op == (0x100 | 36) && sp >= 1) v->fdarray_off = cff_place(stk[0]);
                else if (op == (0x100 | 37) && sp >= 1) v->fdselect_off = cff_place(stk[0]);
                else if (op == (0x100 | 7) && sp >= 6) {
                    for (int i = 0; i < 6; i++) v->font_mat[i] = stk[i];
                    v->has_fm = true;
                }
            } else {
                if (op == 19 && sp >= 1) v->subrs_off = cff_place(stk[0]);
                else if (op == 20 && sp >= 1) v->def_width = stk[0];
                else if (op == 21 && sp >= 1) v->nom_width = stk[0];
            }
            sp = 0;
        } else if (b0 == 28 && p + 2 <= end) {
            int16_t iv = rd_i16be(p); p += 2;
            if (sp < 48) stk[sp++] = (double)iv;
        } else if (b0 == 29 && p + 4 <= end) {
            int32_t iv = rd_i32be(p); p += 4;
            if (sp < 48) stk[sp++] = (double)iv;
        } else if (b0 == 30) {
            const double v = cff_real(&p, end);
            if (sp < 48) stk[sp++] = v;
        } else if (b0 >= 32 && b0 <= 246) {
            if (sp < 48) stk[sp++] = (double)((int)b0 - 139);
        } else if (b0 >= 247 && b0 <= 250 && p < end) {
            if (sp < 48) stk[sp++] = (double)(((int)b0 - 247) * 256 + (int)(*p++) + 108);
        } else if (b0 >= 251 && b0 <= 254 && p < end) {
            if (sp < 48) stk[sp++] = (double)(-((int)b0 - 251) * 256 - (int)(*p++) - 108);
        }
    }
}

typedef struct cs2_ctx {
    const cff_index *gsubr;
    const cff_index *lsubr;
    pgb_path *path;
    double cx, cy;
    bool open;
    int n_stems;
    bool has_width, past_width; /* the width can only come with the first operator that clears the stack */
    double width_delta;
    double stk[48];
    int sp;
    bool done;          /* endchar seen, also inside a subroutine */
    double trans[32];   /* transient array (put / get) */
    /* Lookup data for the deprecated endchar form that composes two glyphs (seac) */
    const uint8_t *cff;
    size_t cff_len;
    const cff_index *str_ix;
    const cff_index *cs_ix;
    int32_t charset_off;
    int seac_depth;
    size_t work;        /* bytes run so far, subroutines included */
} cs2_ctx;

static int cff_subr_bias(uint16_t cnt) {
    return (cnt < 1240) ? 107 : ((cnt < 33900) ? 1131 : 32768);
}

static uint16_t cff_find_gid_by_name(const uint8_t *data, size_t len, const cff_index *str_ix,
                                     int32_t charset_off, uint16_t n_glyphs, const char *name);

static inline void cs2_curve(cs2_ctx *c, double dx1, double dy1, double dx2, double dy2, double dx3, double dy3) {
    double x1 = c->cx + dx1, y1 = c->cy + dy1;
    double x2 = x1 + dx2,    y2 = y1 + dy2;
    c->cx = x2 + dx3; c->cy = y2 + dy3;
    pgb_path_curveto(c->path, x1, y1, x2, y2, c->cx, c->cy);
}

/* Two-byte operators (Adobe Technical Note #5177, §4.1 flex, §4.4 arithmetic, §4.5 storage, §4.6 conditional). */
static void cs2_escape(cs2_ctx *c, uint8_t op) {
    double *s = c->stk;
    int n = c->sp;
    switch (op) {
    case 35: /* flex */
        if (n >= 12) {
            cs2_curve(c, s[0], s[1], s[2], s[3], s[4], s[5]);
            cs2_curve(c, s[6], s[7], s[8], s[9], s[10], s[11]);
        }
        c->sp = 0; return;
    case 34: /* hflex */
        if (n >= 7) {
            cs2_curve(c, s[0], 0.0, s[1], s[2], s[3], 0.0);
            cs2_curve(c, s[4], 0.0, s[5], -s[2], s[6], 0.0);
        }
        c->sp = 0; return;
    case 36: /* hflex1 */
        if (n >= 9) {
            cs2_curve(c, s[0], s[1], s[2], s[3], s[4], 0.0);
            cs2_curve(c, s[5], 0.0, s[6], s[7], s[8], -(s[1] + s[3] + s[7]));
        }
        c->sp = 0; return;
    case 37: /* flex1 */
        if (n >= 11) {
            double dx = s[0] + s[2] + s[4] + s[6] + s[8];
            double dy = s[1] + s[3] + s[5] + s[7] + s[9];
            bool horiz = fabs(dx) > fabs(dy);
            cs2_curve(c, s[0], s[1], s[2], s[3], s[4], s[5]);
            cs2_curve(c, s[6], s[7], s[8], s[9], horiz ? s[10] : -dx, horiz ? -dy : s[10]);
        }
        c->sp = 0; return;
    case 5:  if (n >= 1) s[n-1] = (s[n-1] == 0.0) ? 1.0 : 0.0; return;                               /* not */
    case 9:  if (n >= 1) s[n-1] = fabs(s[n-1]); return;                                              /* abs */
    case 14: if (n >= 1) s[n-1] = -s[n-1]; return;                                                   /* neg */
    case 26: if (n >= 1) s[n-1] = s[n-1] > 0.0 ? sqrt(s[n-1]) : 0.0; return;                         /* sqrt */
    case 18: if (n >= 1) c->sp--; return;                                                            /* drop */
    case 27: if (n >= 1 && n < 48) { s[n] = s[n-1]; c->sp++; } return;                               /* dup */
    case 23: if (n < 48) { s[n] = 0.5; c->sp++; } return;                                            /* random */
    case 21: if (n >= 1) { double k = s[n-1]; s[n-1] = (k >= 0.0 && k < 32.0) ? c->trans[(int)k] : 0.0; } return; /* get */
    case 20: if (n >= 2) { double k = s[n-1]; if (k >= 0.0 && k < 32.0) c->trans[(int)k] = s[n-2]; c->sp -= 2; } return; /* put */
    case 22: if (n >= 4) { if (s[n-2] > s[n-1]) s[n-4] = s[n-3]; c->sp -= 3; } return;               /* ifelse */
    case 29: /* index */
        if (n >= 2) {
            double k = s[n-1];
            int i = (k > 0.0 && k < 48.0) ? (int)k : 0;
            s[n-1] = (n - 2 - i >= 0) ? s[n-2-i] : 0.0;
        }
        return;
    case 30: /* roll */
        if (n >= 2) {
            double dn = s[n-2], dj = s[n-1];
            c->sp -= 2;
            if (dn >= 1.0 && dn <= (double)c->sp && fabs(dj) < 32768.0) {
                int cnt = (int)dn, j = (int)dj % cnt;
                if (j < 0) j += cnt;
                double tmp[48], *b = s + c->sp - cnt;
                for (int i = 0; i < cnt; i++) tmp[(i + j) % cnt] = b[i];
                memcpy(b, tmp, (size_t)cnt * sizeof(double));
            }
        }
        return;
    default: break;
    }
    if (n >= 2) {
        double a = s[n-2], b = s[n-1], v;
        switch (op) {
        case 3:  v = (a != 0.0 && b != 0.0) ? 1.0 : 0.0; break;  /* and */
        case 4:  v = (a != 0.0 || b != 0.0) ? 1.0 : 0.0; break;  /* or */
        case 10: v = a + b; break;
        case 11: v = a - b; break;
        case 12: v = (b != 0.0) ? a / b : 0.0; break;
        case 15: v = (a == b) ? 1.0 : 0.0; break;
        case 24: v = a * b; break;
        case 28: s[n-2] = b; s[n-1] = a; return;                 /* exch */
        default: c->sp = 0; return;
        }
        s[n-2] = v;
        c->sp--;
        return;
    }
    c->sp = 0;
}

/* An outline of a single point is none: whatever comes next takes its place */
static inline void cs2_close(cs2_ctx *c) {
    const pgb_path *const p = c->path;
    const bool lone = p->defer_flatten ? p->raw_len > 0 && p->raw[p->raw_len - 1].kind == 0 : p->subs_len > 0 && p->subs[p->subs_len - 1].count == 1u;
    if (!lone) pgb_path_close(c->path);
}

static void cs2_exec(cs2_ctx *c, const uint8_t *p, size_t len, int depth);

static void cs2_seac_part(cs2_ctx *c, int code, double x, double y) {
    const char *nm = (code >= 0 && code < 256) ? k_enc_standard[code] : NULL;
    uint16_t gid = cff_find_gid_by_name(c->cff, c->cff_len, c->str_ix, c->charset_off, c->cs_ix->count, nm);
    const uint8_t *d; size_t l;
    if (gid == 0 || !cff_index_item(c->cs_ix, gid, &d, &l)) return;
    c->sp = 0; c->n_stems = 0; c->has_width = c->past_width = false; c->done = false; c->open = false;
    c->cx = x; c->cy = y;
    cs2_exec(c, d, l, 0);
}

static int cs2_take_width(cs2_ctx *c, bool extra_arg) {
    bool take = extra_arg && !c->past_width;
    c->past_width = true;
    if (take) { c->width_delta = c->stk[0]; c->has_width = true; }
    return take;
}

static void cs2_exec(cs2_ctx *c, const uint8_t *p, size_t len, int depth) {
    if (depth > 10 || (c->work += len + 1u) > GLYPH_WORK) return;
    const uint8_t *end = p + len;
    while (p < end && !c->done) {
        uint8_t b0 = *p++;
        if (b0 >= 32) {
            double v = 0.0;
            if (b0 <= 246) v = (double)((int)b0 - 139);
            else if (b0 <= 250 && p < end) v = (double)(((int)b0 - 247) * 256 + (int)(*p++) + 108);
            else if (b0 <= 254 && p < end) v = (double)(-((int)b0 - 251) * 256 - (int)(*p++) - 108);
            else if (b0 == 255 && p + 4 <= end) { v = (double)rd_i32be(p) / 65536.0; p += 4; }
            if (c->sp < 48) c->stk[c->sp++] = v;
            continue;
        }
        if (b0 == 28 && p + 2 <= end) {
            if (c->sp < 48) c->stk[c->sp++] = (double)rd_i16be(p);
            p += 2;
            continue;
        }
        if (b0 == 12) {
            if (p < end) cs2_escape(c, *p++);
            continue;
        }
        if (b0 == 10 || b0 == 29) {
            const cff_index *ix = (b0 == 10) ? c->lsubr : c->gsubr;
            if (c->sp >= 1 && ix && ix->count > 0) {
                int sidx = (int)c->stk[--c->sp] + cff_subr_bias(ix->count);
                if (sidx >= 0 && sidx < (int)ix->count) {
                    const uint8_t *sp_d; size_t sp_l;
                    if (cff_index_item(ix, (uint16_t)sidx, &sp_d, &sp_l)) {
                        cs2_exec(c, sp_d, sp_l, depth + 1);
                    }
                }
            }
            continue;
        }
        if (b0 == 11) return;

        int i0 = 0;
        if (b0 == 1 || b0 == 3 || b0 == 18 || b0 == 23) {
            i0 = cs2_take_width(c, (c->sp & 1) != 0);
            c->n_stems += (c->sp - i0) / 2;
            c->sp = 0;
        } else if (b0 == 19 || b0 == 20) {
            i0 = cs2_take_width(c, (c->sp & 1) != 0);
            c->n_stems += (c->sp - i0) / 2;
            int mbytes = (c->n_stems + 7) / 8;
            if (p + mbytes <= end) p += mbytes; else p = end;
            c->sp = 0;
        } else if (b0 == 21) {
            i0 = cs2_take_width(c, c->sp > 2);
            if (c->sp - i0 >= 2) {
                if (c->open) cs2_close(c);
                c->cx += c->stk[c->sp - 2]; c->cy += c->stk[c->sp - 1];
                pgb_path_moveto(c->path, c->cx, c->cy);
                c->open = true;
            }
            c->sp = 0;
        } else if (b0 == 22 || b0 == 4) {
            i0 = cs2_take_width(c, c->sp > 1);
            if (c->sp - i0 >= 1) {
                if (c->open) cs2_close(c);
                if (b0 == 22) c->cx += c->stk[c->sp - 1]; else c->cy += c->stk[c->sp - 1];
                pgb_path_moveto(c->path, c->cx, c->cy);
                c->open = true;
            }
            c->sp = 0;
        } else if (b0 == 5) {
            for (int i = 0; i + 1 < c->sp; i += 2) {
                c->cx += c->stk[i]; c->cy += c->stk[i + 1];
                pgb_path_lineto(c->path, c->cx, c->cy);
            }
            c->sp = 0;
        } else if (b0 == 6 || b0 == 7) {
            bool horiz = (b0 == 6);
            for (int i = 0; i < c->sp; i++, horiz = !horiz) {
                if (horiz) c->cx += c->stk[i]; else c->cy += c->stk[i];
                pgb_path_lineto(c->path, c->cx, c->cy);
            }
            c->sp = 0;
        } else if (b0 == 24) { /* rcurveline */
            int i = 0;
            for (; i + 7 < c->sp; i += 6) {
                cs2_curve(c, c->stk[i], c->stk[i+1], c->stk[i+2], c->stk[i+3], c->stk[i+4], c->stk[i+5]);
            }
            if (i + 1 < c->sp) {
                c->cx += c->stk[i]; c->cy += c->stk[i+1];
                pgb_path_lineto(c->path, c->cx, c->cy);
            }
            c->sp = 0;
        } else if (b0 == 25) { /* rlinecurve */
            int i = 0;
            for (; i + 7 < c->sp; i += 2) {
                c->cx += c->stk[i]; c->cy += c->stk[i+1];
                pgb_path_lineto(c->path, c->cx, c->cy);
            }
            if (i + 5 < c->sp) {
                cs2_curve(c, c->stk[i], c->stk[i+1], c->stk[i+2], c->stk[i+3], c->stk[i+4], c->stk[i+5]);
            }
            c->sp = 0;
        } else if (b0 == 8) {
            for (int i = 0; i + 5 < c->sp; i += 6) {
                double x1 = c->cx + c->stk[i], y1 = c->cy + c->stk[i+1];
                double x2 = x1 + c->stk[i+2],  y2 = y1 + c->stk[i+3];
                double x3 = x2 + c->stk[i+4],  y3 = y2 + c->stk[i+5];
                pgb_path_curveto(c->path, x1, y1, x2, y2, x3, y3);
                c->cx = x3; c->cy = y3;
            }
            c->sp = 0;
        } else if (b0 == 27) {
            int i = 0;
            double dy1 = 0.0;
            if (c->sp & 1) dy1 = c->stk[i++];
            for (; i + 3 < c->sp; i += 4) {
                double x1 = c->cx + c->stk[i], y1 = c->cy + dy1; dy1 = 0.0;
                double x2 = x1 + c->stk[i+1],  y2 = y1 + c->stk[i+2];
                double x3 = x2 + c->stk[i+3],  y3 = y2;
                pgb_path_curveto(c->path, x1, y1, x2, y2, x3, y3);
                c->cx = x3; c->cy = y3;
            }
            c->sp = 0;
        } else if (b0 == 26) {
            int i = 0;
            double dx1 = 0.0;
            if (c->sp & 1) dx1 = c->stk[i++];
            for (; i + 3 < c->sp; i += 4) {
                double x1 = c->cx + dx1, y1 = c->cy + c->stk[i]; dx1 = 0.0;
                double x2 = x1 + c->stk[i+1], y2 = y1 + c->stk[i+2];
                double x3 = x2, y3 = y2 + c->stk[i+3];
                pgb_path_curveto(c->path, x1, y1, x2, y2, x3, y3);
                c->cx = x3; c->cy = y3;
            }
            c->sp = 0;
        } else if (b0 == 30 || b0 == 31) {
            bool vh = (b0 == 30);
            int i = 0;
            while (i + 3 < c->sp) {
                double last_d = (i + 5 == c->sp) ? c->stk[i + 4] : 0.0;
                double x1, y1, x2, y2, x3, y3;
                if (vh) {
                    x1 = c->cx; y1 = c->cy + c->stk[i];
                    x2 = x1 + c->stk[i+1]; y2 = y1 + c->stk[i+2];
                    x3 = x2 + c->stk[i+3]; y3 = y2 + last_d;
                } else {
                    x1 = c->cx + c->stk[i]; y1 = c->cy;
                    x2 = x1 + c->stk[i+1]; y2 = y1 + c->stk[i+2];
                    x3 = x2 + last_d; y3 = y2 + c->stk[i+3];
                }
                pgb_path_curveto(c->path, x1, y1, x2, y2, x3, y3);
                c->cx = x3; c->cy = y3;
                i += (i + 5 == c->sp) ? 5 : 4;
                vh = !vh;
            }
            c->sp = 0;
        } else if (b0 == 14) {
            cs2_take_width(c, c->sp == 1 || c->sp == 5);
            if (c->open) { cs2_close(c); c->open = false; }
            if (c->sp >= 4 && c->cs_ix && c->seac_depth == 0) {
                double adx = c->stk[c->sp - 4], ady = c->stk[c->sp - 3];
                int bchar = (int)c->stk[c->sp - 2], achar = (int)c->stk[c->sp - 1];
                c->seac_depth++;
                cs2_seac_part(c, bchar, 0.0, 0.0);
                cs2_seac_part(c, achar, adx, ady);
                c->seac_depth--;
            }
            c->sp = 0;
            c->done = true;
            return;
        } else {
            c->sp = 0;
        }
    }
}

static uint16_t cff_find_gid_by_sid_or_cid(const uint8_t *data, size_t len,
                                           int32_t charset_off, uint16_t n_glyphs,
                                           uint32_t target_id) {
    if (charset_off == 0) {
        return (target_id <= 228u && target_id < n_glyphs) ? (uint16_t)target_id : 0;
    }
    if (charset_off == 1) {
        uint16_t lim = n_glyphs < 166u ? n_glyphs : 166u;
        for (uint16_t gid = 1; gid < lim; gid++) {
            if (k_cff_expert_charset[gid] == target_id) return gid;
        }
        return 0;
    }
    if (charset_off == 2) {
        uint16_t lim = n_glyphs < 87u ? n_glyphs : 87u;
        for (uint16_t gid = 1; gid < lim; gid++) {
            if (k_cff_expert_subset_charset[gid] == target_id) return gid;
        }
        return 0;
    }
    if (charset_off < 0 || (size_t)charset_off >= len) {
        return (target_id < n_glyphs) ? (uint16_t)target_id : 0;
    }
    const uint8_t *p = data + charset_off;
    const uint8_t *end = data + len;
    uint8_t fmt = *p++;
    if (fmt == 0) {
        for (uint16_t gid = 1; gid < n_glyphs && p + 2 <= end; gid++, p += 2) {
            if (rd_u16be(p) == target_id) return gid;
        }
    } else if (fmt == 1) {
        uint16_t gid = 1;
        while (gid < n_glyphs && p + 3 <= end) {
            uint16_t first = rd_u16be(p); uint8_t nleft = p[2]; p += 3;
            if (target_id >= first && target_id <= (uint32_t)first + nleft) {
                return (uint16_t)(gid + (target_id - first));
            }
            gid += (uint16_t)(nleft + 1);
        }
    } else if (fmt == 2) {
        uint16_t gid = 1;
        while (gid < n_glyphs && p + 4 <= end) {
            uint16_t first = rd_u16be(p); uint16_t nleft = rd_u16be(p + 2); p += 4;
            if (target_id >= first && target_id <= (uint32_t)first + nleft) {
                return (uint16_t)(gid + (target_id - first));
            }
            gid += (uint16_t)(nleft + 1);
        }
    }
    return 0;
}

static uint16_t cff_find_gid_by_name(const uint8_t *data, size_t len, const cff_index *str_ix,
                                     int32_t charset_off, uint16_t n_glyphs, const char *name) {
    if (!name || !name[0]) return 0;
    int target_sid = -1;
    for (int i = 0; i < 391; i++) {
        if (strcmp(name, k_cff_std_strings[i]) == 0) { target_sid = i; break; }
    }
    if (target_sid < 0) {
        size_t nlen = strlen(name);
        for (uint16_t i = 0; i < str_ix->count; i++) {
            const uint8_t *sp; size_t sl;
            if (cff_index_item(str_ix, i, &sp, &sl) && sl == nlen && memcmp(sp, name, sl) == 0) {
                target_sid = 391 + (int)i;
                break;
            }
        }
    }
    if (target_sid < 0) return 0;
    return cff_find_gid_by_sid_or_cid(data, len, charset_off, n_glyphs, (uint32_t)target_sid);
}

static int cff_fdselect_lookup(const uint8_t *data, size_t len, int32_t fds_off, uint16_t gid) {
    if (fds_off <= 0 || (size_t)fds_off >= len) return 0;
    const uint8_t *p = data + fds_off;
    const uint8_t *end = data + len;
    uint8_t fmt = *p++;
    if (fmt == 0) {
        if (p + gid < end) return p[gid];
    } else if (fmt == 3 && p + 2 <= end) {
        uint16_t nr = rd_u16be(p); p += 2;
        if (p + (size_t)nr * 3u + 2u <= end) {
            for (uint16_t r = 0; r < nr; r++) {
                uint16_t first = rd_u16be(p + (size_t)r * 3u);
                uint8_t fd = p[(size_t)r * 3u + 2u];
                uint16_t next = (r + 1u < nr) ? rd_u16be(p + (size_t)(r + 1u) * 3u)
                                              : rd_u16be(p + (size_t)nr * 3u);
                if (gid >= first && gid < next) return fd;
            }
        }
    }
    return 0;
}

static void append_points(pgb_path *dst, const pgb_pt *src, size_t n_pts, const pgb_subpath *subs, size_t n_subs, pgb_mat m) {
    if (n_subs == 0) return;
    if (!dst->defer_flatten && (dst->raw_overflow || dst->raw_len + n_pts + n_subs > 64)) {
        dst->raw_overflow = true;
        if (dst->pts_len + n_pts > dst->pts_cap) pgb_path_grow_pts(dst, dst->pts_len + n_pts);
        if (dst->subs_len + n_subs > dst->subs_cap) pgb_path_room_subs(dst, dst->subs_len + n_subs);
        if (dst->subs_len + n_subs > dst->subs_cap) return;
#if defined(__SSE2__)
        const __m128d va = _mm_set1_pd(m.a), vb = _mm_set1_pd(m.b);
        const __m128d vc = _mm_set1_pd(m.c), vd = _mm_set1_pd(m.d);
        const __m128d ve = _mm_set1_pd(m.e), vf = _mm_set1_pd(m.f);
#elif PGB_ARM64
        const float64x2_t va = vdupq_n_f64(m.a), vb = vdupq_n_f64(m.b);
        const float64x2_t vc = vdupq_n_f64(m.c), vd = vdupq_n_f64(m.d);
        const float64x2_t ve = vdupq_n_f64(m.e), vf = vdupq_n_f64(m.f);
#endif
        for (size_t si = 0; si < n_subs; si++) {
            const pgb_subpath *sp = &subs[si];
            const uint32_t cnt = sp->count;
            if (cnt == 0) continue;
            if (PGB_UNLIKELY(dst->pts_len + cnt > dst->pts_cap)) {
                pgb_path_grow_pts(dst, dst->pts_len + cnt);
                if (dst->pts_len + cnt > dst->pts_cap) return;
            }
            const pgb_pt *spts = src + sp->start;
            const uint32_t dstart = (uint32_t)dst->pts_len;
            pgb_pt *dpts = dst->pts + dstart;
            uint32_t i = 0;
#if defined(__SSE2__)
            for (; i + 2u <= cnt; i += 2u) {
                __m128 v = _mm_loadu_ps((const float *)(spts + i));
                __m128d p0 = _mm_cvtps_pd(v);
                __m128d p1 = _mm_cvtps_pd(_mm_movehl_ps(v, v));
                __m128d vx = _mm_unpacklo_pd(p0, p1);
                __m128d vy = _mm_unpackhi_pd(p0, p1);
                __m128d rx = _mm_add_pd(_mm_add_pd(_mm_mul_pd(va, vx), _mm_mul_pd(vc, vy)), ve);
                __m128d ry = _mm_add_pd(_mm_add_pd(_mm_mul_pd(vb, vx), _mm_mul_pd(vd, vy)), vf);
                _mm_storeu_ps((float *)(dpts + i), _mm_unpacklo_ps(_mm_cvtpd_ps(rx), _mm_cvtpd_ps(ry)));
            }
#elif PGB_ARM64
            for (; i + 2u <= cnt; i += 2u) {
                float32x4_t v = vld1q_f32((const float *)(spts + i));
                float64x2_t p0 = vcvt_f64_f32(vget_low_f32(v));
                float64x2_t p1 = vcvt_f64_f32(vget_high_f32(v));
                float64x2_t vx = vuzp1q_f64(p0, p1);
                float64x2_t vy = vuzp2q_f64(p0, p1);
                float64x2_t rx = vfmaq_f64(vfmaq_f64(ve, va, vx), vc, vy);
                float64x2_t ry = vfmaq_f64(vfmaq_f64(vf, vb, vx), vd, vy);
                float32x2_t fx = vcvt_f32_f64(rx), fy = vcvt_f32_f64(ry);
                vst1q_f32((float *)(dpts + i), vcombine_f32(vzip1_f32(fx, fy), vzip2_f32(fx, fy)));
            }
#endif
            for (; i < cnt; i++) {
                double x, y;
                pgb_mat_apply(m, spts[i].x, spts[i].y, &x, &y);
                dpts[i] = (pgb_pt){ (float)x, (float)y };
            }
            dst->subs[dst->subs_len++] = (pgb_subpath){ dstart, cnt, sp->closed, 0, 0 };
            dst->pts_len += cnt;
            dst->start_x = dpts[0].x;
            dst->start_y = dpts[0].y;
            dst->cur_x = sp->closed ? dpts[0].x : dpts[cnt - 1u].x;
            dst->cur_y = sp->closed ? dpts[0].y : dpts[cnt - 1u].y;
            dst->has_cur = true;
            dst->ended = sp->closed;
        }
        return;
    }
    for (size_t si = 0; si < n_subs; si++) {
        const pgb_subpath *sp = &subs[si];
        if (sp->count == 0) continue;
        const pgb_pt *pts = src + sp->start;
        double x, y;
        pgb_mat_apply(m, pts[0].x, pts[0].y, &x, &y);
        pgb_path_moveto(dst, x, y);
        for (size_t i = 1; i < sp->count; i++) {
            pgb_mat_apply(m, pts[i].x, pts[i].y, &x, &y);
            pgb_path_lineto(dst, x, y);
        }
        if (sp->closed) pgb_path_close(dst);
    }
}

static void append_transformed_path(pgb_path *dst, const pgb_path *src, pgb_mat m) {
    append_points(dst, src->pts, src->pts_len, src->subs, src->subs_len, m);
}

/* A glyph of the caches. If it is only to be filled, with no more vertices than it needs there */
static void append_glyph(pgb_path *dst, const pgb_path *src, pgb_mat m, bool fill) {
    const int size = fill && src->shape ? pgb_size_of(m.a * m.d - m.b * m.c) : -1;
    const pgb_outline *o = size >= 0 ? pgb_shape_at(src->shape, size) : NULL;
    if (o) append_points(dst, o->pts, o->n_pts, o->subs, o->n_subs, m);
    else   append_transformed_path(dst, src, m);
}

/* Unwrap OpenType SFNT wrapper ("OTTO") if FontFile3 contains an OpenType CFF table */
static void cff_unwrap_otf(const uint8_t **data, size_t *len) {
    if (*len >= 12 && memcmp(*data, "OTTO", 4) == 0) {
        uint32_t off = 0, tlen = 0;
        if (ttf_find_table(*data, *len, "CFF ", &off, &tlen)) {
            *data += off;
            *len = tlen;
        }
    }
}

/* A parsed CFF program */
typedef struct cff_face {
    const uint8_t *cff;
    size_t len;
    cff_index str_ix, gsubr_ix, cs_ix, lsubr_ix, fd_ix;
    cff_dict_vals dv;
} cff_face;

static bool cff_face_open(cff_face *f, const uint8_t *cff, size_t len) {
    memset(f, 0, sizeof(*f));
    cff_unwrap_otf(&cff, &len);
    if (len < 4 || cff[2] < 4 || cff[2] >= len) return false;
    f->cff = cff;
    f->len = len;
    cff_index name_ix, top_ix;
    const uint8_t *td; size_t tl;
    if (!cff_parse_index(cff, len, cff[2], &name_ix) || !cff_parse_index(cff, len, name_ix.end_off, &top_ix) ||
        !cff_parse_index(cff, len, top_ix.end_off, &f->str_ix) || !cff_parse_index(cff, len, f->str_ix.end_off, &f->gsubr_ix) ||
        !cff_index_item(&top_ix, 0, &td, &tl)) return false;
    cff_dict_vals *dv = &f->dv;
    dv->font_mat[0] = dv->font_mat[3] = 0.001;
    cff_parse_dict(td, tl, dv, false);
    if (dv->is_cid && dv->charset_off >= 0 && dv->charset_off <= 2) dv->charset_off = -1; /* those are of names: each glyph is its CID */
    if (dv->charstrings_off <= 0 || (size_t)dv->charstrings_off >= len ||
        !cff_parse_index(cff, len, (size_t)dv->charstrings_off, &f->cs_ix)) return false;
    if (dv->priv_off > 0 && dv->priv_size > 0 && (uint64_t)dv->priv_off + (uint64_t)dv->priv_size <= len) {
        cff_parse_dict(cff + dv->priv_off, (size_t)dv->priv_size, dv, true);
        if (dv->subrs_off > 0 && (size_t)(dv->priv_off + dv->subrs_off) < len) {
            cff_parse_index(cff, len, (size_t)(dv->priv_off + dv->subrs_off), &f->lsubr_ix);
        }
    }
    if (dv->fdarray_off > 0 && (size_t)dv->fdarray_off < len) cff_parse_index(cff, len, (size_t)dv->fdarray_off, &f->fd_ix);
    return true;
}

/* Adds the outline of a glyph, with the matrix it needs. Returns its width in font units */
static double cff_face_glyph(const cff_face *f, uint16_t gid, pgb_path *path, pgb_mat *mat) {
    const cff_dict_vals *dv = &f->dv;
    const double *q = dv->font_mat;
    *mat = (pgb_mat){ q[0], q[1], q[2], q[3], q[4], q[5] };
    const uint8_t *csp, *fdp; size_t csl, fdl;
    if (!cff_index_item(&f->cs_ix, gid, &csp, &csl)) return 0.0;
    cff_index lsubr = f->lsubr_ix;
    double def_w = dv->def_width, nom_w = dv->nom_width;
    int fdi = f->fd_ix.count > 0 ? cff_fdselect_lookup(f->cff, f->len, dv->fdselect_off, gid) : -1;
    if (fdi >= 0 && fdi < f->fd_ix.count && cff_index_item(&f->fd_ix, (uint16_t)fdi, &fdp, &fdl)) {
        cff_dict_vals fdv;
        memset(&fdv, 0, sizeof(fdv));
        cff_parse_dict(fdp, fdl, &fdv, false);
        if (fdv.has_fm) {
            /* Each font of the FDArray may bring its own matrix, on top of the general one */
            const double *o = fdv.font_mat;
            pgb_mat own = { o[0], o[1], o[2], o[3], o[4], o[5] };
            *mat = dv->has_fm ? pgb_mat_mul(own, *mat) : own;
        }
        if (fdv.priv_off > 0 && fdv.priv_size > 0 && (uint64_t)fdv.priv_off + (uint64_t)fdv.priv_size <= f->len) {
            cff_parse_dict(f->cff + fdv.priv_off, (size_t)fdv.priv_size, &fdv, true);
            def_w = fdv.def_width;
            nom_w = fdv.nom_width;
            if (fdv.subrs_off > 0 && (size_t)(fdv.priv_off + fdv.subrs_off) < f->len) {
                cff_parse_index(f->cff, f->len, (size_t)(fdv.priv_off + fdv.subrs_off), &lsubr);
            }
        }
    }
    cs2_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.gsubr = &f->gsubr_ix;
    ctx.lsubr = &lsubr;
    ctx.path = path;
    ctx.cff = f->cff;
    ctx.cff_len = f->len;
    ctx.str_ix = &f->str_ix;
    ctx.cs_ix = dv->is_cid ? NULL : &f->cs_ix;
    ctx.charset_off = dv->charset_off;
    cs2_exec(&ctx, csp, csl, 0);
    return ctx.has_width ? nom_w + ctx.width_delta : def_w;
}

typedef struct cff_fd_cached {
    pgb_mat mat;
    cff_index lsubr;
    double def_w, nom_w;
    bool valid;
} cff_fd_cached;

typedef struct cff_glyph_ent {
    uint16_t gid;
    int8_t sign;
    pgb_mat mat;
    pgb_path path;
} cff_glyph_ent;

typedef struct cff_cid_ent {
    uint32_t cid;
    uint16_t gid;
    uint8_t used;
} cff_cid_ent;

typedef struct cff_cache_slot {
    uint64_t doc_uid;
    int stm_obj_num;
    pgb_font_buf *buf;
    cff_face face;
    cff_fd_cached *fds;
    int n_fd;
    cff_glyph_ent **gtab;
    size_t gcap, glen;
    cff_cid_ent *ctab;
    size_t ccap, clen;
    uint16_t builtin[256];
    bool have_builtin;
    const pgb_obj *last_fdict;
    uint16_t code_gid[256];
    uint8_t code_gid_ok[256];
    double pdf_w[256];
    uint8_t pdf_w_ok[256];
    bool valid;
    uint64_t stamp;
} cff_cache_slot;

enum { CFF_CACHE_SLOTS = 32 };
static _Thread_local uint64_t g_cff_cache_clock = 0;
static pthread_key_t g_cff_tls_key;
static pthread_once_t g_cff_tls_once = PTHREAD_ONCE_INIT;

static void cff_cache_slot_clear(cff_cache_slot *s) {
    if (s->gtab) {
        for (size_t i = 0; i < s->gcap; i++) {
            if (!s->gtab[i]) continue;
            pgb_path_free(&s->gtab[i]->path);
            free(s->gtab[i]);
        }
        free(s->gtab);
    }
    free(s->ctab);
    free(s->fds);
    kept_buf_put(s->buf);
    memset(s, 0, sizeof(*s));
}

static void cff_tls_dtor(void *ptr) {
    cff_cache_slot *slots = (cff_cache_slot *)ptr;
    if (!slots) return;
    for (int i = 0; i < CFF_CACHE_SLOTS; i++) {
        if (slots[i].valid) cff_cache_slot_clear(&slots[i]);
    }
    free(slots);
}

static void cff_tls_init_key(void) { pthread_key_create(&g_cff_tls_key, cff_tls_dtor); }

static cff_cache_slot *cff_tls_slots(void) {
    pthread_once(&g_cff_tls_once, cff_tls_init_key);
    cff_cache_slot *slots = (cff_cache_slot *)pthread_getspecific(g_cff_tls_key);
    if (!slots) {
        slots = (cff_cache_slot *)calloc(CFF_CACHE_SLOTS, sizeof(cff_cache_slot));
        if (slots) pthread_setspecific(g_cff_tls_key, slots);
    }
    return slots;
}

static void __attribute__((destructor)) cff_cache_main_cleanup(void) {
    pthread_once(&g_cff_tls_once, cff_tls_init_key);
    cff_cache_slot *slots = (cff_cache_slot *)pthread_getspecific(g_cff_tls_key);
    if (slots) {
        pthread_setspecific(g_cff_tls_key, NULL);
        cff_tls_dtor(slots);
    }
}

static cff_cache_slot *cff_cache_get(pgb_doc *doc, const pgb_obj *stm) {
    if (!doc || !stm || stm->type != PGB_OBJ_STREAM || stm->u.stm.obj_num <= 0) return NULL;
    int onum = stm->u.stm.obj_num;
    cff_cache_slot *slots = cff_tls_slots();
    if (!slots) return NULL;
    int free_i = -1, lru_i = 0;
    uint64_t lru_t = UINT64_MAX;
    for (int i = 0; i < CFF_CACHE_SLOTS; i++) {
        cff_cache_slot *s = &slots[i];
        if (s->valid && s->doc_uid == doc->uid && s->stm_obj_num == onum) {
            s->stamp = ++g_cff_cache_clock;
            return s;
        }
        if (!s->valid && free_i < 0) free_i = i;
        if (s->stamp < lru_t) { lru_t = s->stamp; lru_i = i; }
    }
    cff_cache_slot *slot = &slots[free_i >= 0 ? free_i : lru_i];
    cff_cache_slot_clear(slot);
    pgb_font_buf *fb = kept_program_get(doc, stm);
    if (!fb) return NULL;
    if (!cff_face_open(&slot->face, fb->data, fb->len)) {
        kept_buf_put(fb);
        return NULL;
    }
    slot->buf = fb;
    slot->doc_uid = doc->uid;
    slot->stm_obj_num = onum;
    const cff_face *f = &slot->face;
    const cff_dict_vals *dv = &f->dv;
    if (f->fd_ix.count > 0 && f->fd_ix.count <= 256) {
        slot->fds = (cff_fd_cached *)calloc(f->fd_ix.count, sizeof(cff_fd_cached));
        if (slot->fds) {
            slot->n_fd = f->fd_ix.count;
            pgb_mat base_m = { dv->font_mat[0], dv->font_mat[1], dv->font_mat[2],
                               dv->font_mat[3], dv->font_mat[4], dv->font_mat[5] };
            for (int fdi = 0; fdi < slot->n_fd; fdi++) {
                const uint8_t *fdp; size_t fdl;
                if (!cff_index_item(&f->fd_ix, (uint16_t)fdi, &fdp, &fdl)) continue;
                cff_dict_vals fdv;
                memset(&fdv, 0, sizeof(fdv));
                cff_parse_dict(fdp, fdl, &fdv, false);
                cff_fd_cached *fc = &slot->fds[fdi];
                fc->mat = base_m;
                fc->lsubr = f->lsubr_ix;
                fc->def_w = dv->def_width;
                fc->nom_w = dv->nom_width;
                if (fdv.has_fm) {
                    const double *o = fdv.font_mat;
                    pgb_mat own = { o[0], o[1], o[2], o[3], o[4], o[5] };
                    fc->mat = dv->has_fm ? pgb_mat_mul(own, base_m) : own;
                    if (hypot(fc->mat.a, fc->mat.b) < 1e-5) fc->mat = own; /* both say thousandths */
                }
                if (fdv.priv_off > 0 && fdv.priv_size > 0 && (uint64_t)fdv.priv_off + (uint64_t)fdv.priv_size <= f->len) {
                    cff_parse_dict(f->cff + fdv.priv_off, (size_t)fdv.priv_size, &fdv, true);
                    fc->def_w = fdv.def_width;
                    fc->nom_w = fdv.nom_width;
                    if (fdv.subrs_off > 0 && (size_t)(fdv.priv_off + fdv.subrs_off) < f->len) {
                        cff_parse_index(f->cff, f->len, (size_t)(fdv.priv_off + fdv.subrs_off), &fc->lsubr);
                    }
                }
                fc->valid = true;
            }
        }
    }
    slot->valid = true;
    slot->stamp = ++g_cff_cache_clock;
    return slot;
}

static double cff_face_glyph_fast(const cff_face *f, const cff_fd_cached *fds, int n_fd,
                                  uint16_t gid, pgb_path *path, pgb_mat *mat) {
    if (!fds || n_fd <= 0) return cff_face_glyph(f, gid, path, mat);
    const cff_dict_vals *dv = &f->dv;
    const double *q = dv->font_mat;
    *mat = (pgb_mat){ q[0], q[1], q[2], q[3], q[4], q[5] };
    const uint8_t *csp; size_t csl;
    if (!cff_index_item(&f->cs_ix, gid, &csp, &csl)) return 0.0;
    cff_index lsubr = f->lsubr_ix;
    double def_w = dv->def_width, nom_w = dv->nom_width;
    int fdi = cff_fdselect_lookup(f->cff, f->len, dv->fdselect_off, gid);
    if (fdi >= 0 && fdi < n_fd && fds[fdi].valid) {
        *mat = fds[fdi].mat;
        lsubr = fds[fdi].lsubr;
        def_w = fds[fdi].def_w;
        nom_w = fds[fdi].nom_w;
    }
    cs2_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.gsubr = &f->gsubr_ix;
    ctx.lsubr = &lsubr;
    ctx.path = path;
    ctx.cff = f->cff;
    ctx.cff_len = f->len;
    ctx.str_ix = &f->str_ix;
    ctx.cs_ix = dv->is_cid ? NULL : &f->cs_ix;
    ctx.charset_off = dv->charset_off;
    cs2_exec(&ctx, csp, csl, 0);
    return ctx.has_width ? nom_w + ctx.width_delta : def_w;
}

static uint16_t cff_cache_cid_gid(cff_cache_slot *slot, uint32_t cid) {
    const cff_face *f = &slot->face;
    if (slot->ctab) {
        size_t mask = slot->ccap - 1u;
        size_t h = ((size_t)cid * 2654435761u) & mask;
        for (size_t step = 0; step < slot->ccap; step++) {
            cff_cid_ent *e = &slot->ctab[(h + step) & mask];
            if (!e->used) break;
            if (e->cid == cid) return e->gid;
        }
    }
    uint16_t gid = cff_find_gid_by_sid_or_cid(f->cff, f->len, f->dv.charset_off, f->cs_ix.count, cid);
    if (slot->clen < 4096u) {
        if (!slot->ctab || (slot->clen + 1u) * 2u >= slot->ccap) {
            size_t ncap = slot->ccap ? slot->ccap * 2u : 128u;
            cff_cid_ent *nt = (cff_cid_ent *)calloc(ncap, sizeof(cff_cid_ent));
            if (nt) {
                size_t nmask = ncap - 1u;
                for (size_t i = 0; i < slot->ccap; i++) {
                    if (!slot->ctab[i].used) continue;
                    size_t nh = ((size_t)slot->ctab[i].cid * 2654435761u) & nmask;
                    while (nt[nh].used) nh = (nh + 1u) & nmask;
                    nt[nh] = slot->ctab[i];
                }
                free(slot->ctab);
                slot->ctab = nt;
                slot->ccap = ncap;
            }
        }
        if (slot->ctab) {
            size_t mask = slot->ccap - 1u;
            size_t h = ((size_t)cid * 2654435761u) & mask;
            while (slot->ctab[h].used) h = (h + 1u) & mask;
            slot->ctab[h] = (cff_cid_ent){ cid, gid, 1 };
            slot->clen++;
        }
    }
    return gid;
}

static const pgb_path *cff_cache_get_glyph(cff_cache_slot *slot, uint16_t gid,
                                           pgb_path *fallback, pgb_mat *out_mat, int *out_sign) {
    if (slot->gtab) {
        size_t mask = slot->gcap - 1u;
        size_t h = ((size_t)gid * 2654435761u) & mask;
        for (size_t step = 0; step < slot->gcap; step++) {
            cff_glyph_ent *e = slot->gtab[(h + step) & mask];
            if (!e) break;
            if (e->gid == gid) { *out_mat = e->mat; *out_sign = (int)e->sign; return &e->path; }
        }
    }
    if (slot->glen < 4096u) {
        if (!slot->gtab || (slot->glen + 1u) * 2u >= slot->gcap) {
            size_t ncap = slot->gcap ? slot->gcap * 2u : 128u;
            cff_glyph_ent **nt = (cff_glyph_ent **)calloc(ncap, sizeof(*nt));
            if (nt) {
                size_t nmask = ncap - 1u;
                for (size_t i = 0; i < slot->gcap; i++) {
                    if (!slot->gtab[i]) continue;
                    size_t nh = ((size_t)slot->gtab[i]->gid * 2654435761u) & nmask;
                    while (nt[nh]) nh = (nh + 1u) & nmask;
                    nt[nh] = slot->gtab[i];
                }
                free(slot->gtab);
                slot->gtab = nt;
                slot->gcap = ncap;
            }
        }
        cff_glyph_ent *e = slot->gtab ? (cff_glyph_ent *)malloc(sizeof(*e)) : NULL;
        if (e) {
            size_t mask = slot->gcap - 1u;
            size_t h = ((size_t)gid * 2654435761u) & mask;
            while (slot->gtab[h]) h = (h + 1u) & mask;
            slot->gtab[h] = e;
            e->gid = gid;
            pgb_path_init(&e->path);
            e->path.raw_overflow = e->path.keep_curves = true;
            cff_face_glyph_fast(&slot->face, slot->fds, slot->n_fd, gid, &e->path, &e->mat);
            pgb_path_take_shape(&e->path);
            e->sign = (int8_t)pgb_path_simple_sign(&e->path);
            slot->glen++;
            *out_mat = e->mat;
            *out_sign = (int)e->sign;
            return &e->path;
        }
    }
    pgb_path_reset(fallback);
    cff_face_glyph_fast(&slot->face, slot->fds, slot->n_fd, gid, fallback, out_mat);
    pgb_path_ensure_flat(fallback);
    *out_sign = 0;
    return fallback;
}

static bool render_cff_run_cached(cff_cache_slot *slot, const uint8_t *cff, size_t cff_len,
                                  const glyph_run_item *items, size_t n_glyphs, bool cid_mode,
                                  double font_size, double tz, double trise,
                                  pgb_mat tm, pgb_mat ctm, pgb_surface *surf,
                                  float r, float g, float b, float alpha,
                                  pgb_blend_mode bm, const uint8_t *smask,
                                  int render_mode, pgb_path *clip_out,
                                  double *out_adv_x, double *out_adv_y, int nthreads) {
    cff_face face_local;
    const cff_face *face = slot ? &slot->face : &face_local;
    if (!slot && !cff_face_open(&face_local, cff, cff_len)) return false;
    const cff_dict_vals *dv = &face->dv;
    double th = tz * 0.01;
    pgb_mat t2d = pgb_mat_mul(tm, ctm);
    double pen_x = 0.0, pen_y = 0.0;

    pgb_path dev_path, fallback_path;
    pgb_path_init(&dev_path);
    pgb_path_init(&fallback_path);
    dev_path.px_tol = GLYPH_PX_TOL;
    if (!clip_out) dev_path.raw_overflow = true;
    bool apart = (slot != NULL && render_mode != 3 && n_glyphs > 0);
    int line_sign = 0;
    size_t prev_sub = 0;
    float reach_prev = -1e30f, reach = -1e30f;
    const double ul = hypot(t2d.a, t2d.b);
    const float ux = ul > 0.0 ? (float)(t2d.a / ul) : 1.0f, uy = ul > 0.0 ? (float)(t2d.b / ul) : 0.0f;
    const int8_t base_dsign = (int8_t)(mat_det_sign((pgb_mat){ font_size * th, 0.0, 0.0, font_size, 0.0, 0.0 }) *
                                       mat_det_sign(t2d));
    uint32_t piece_id = 1u;
    for (size_t i = 0; i < n_glyphs; i++) {
        uint16_t gid = items[i].gid;
        if (cid_mode && dv->is_cid) {
            gid = slot ? cff_cache_cid_gid(slot, items[i].gid)
                       : cff_find_gid_by_sid_or_cid(face->cff, face->len, dv->charset_off, face->cs_ix.count, items[i].gid);
        }
        if (render_mode != 3 && gid < face->cs_ix.count) {
            pgb_mat gfm;
            int gsign = 0;
            const pgb_path *gp = NULL;
            if (slot) {
                gp = cff_cache_get_glyph(slot, gid, &fallback_path, &gfm, &gsign);
            } else {
                pgb_path_reset(&fallback_path);
                cff_face_glyph(face, gid, &fallback_path, &gfm);
                pgb_path_ensure_flat(&fallback_path);
                gp = &fallback_path;
            }
            if (gp && gp->subs_len > 0) {
                const size_t first_sub = dev_path.subs_len;
                pgb_mat sc = { font_size * th, 0.0, 0.0, font_size,
                               pen_x + items[i].off_x, pen_y + items[i].off_y + trise };
                append_glyph(&dev_path, gp, pgb_mat_mul(pgb_mat_mul(gfm, sc), t2d), render_mode == 0);
                if (dev_path.subs_len > first_sub) {
                    int8_t gdet_s = mat_det_sign(gfm);
                    mark_glyph_piece(&dev_path, first_sub, &piece_id, (int8_t)(gsign * gdet_s * base_dsign));
                    if (apart) {
                        if (items[i].vertical || gdet_s == 0) {
                            apart = false;
                        } else {
                            int sign = gdet_s < 0 ? -gsign : gsign;
                            if (line_sign == 0) line_sign = sign;
                            apart = sign != 0 && sign == line_sign &&
                                    pgb_path_piece_apart(&dev_path, prev_sub, first_sub, ux, uy, &reach_prev, &reach);
                            prev_sub = first_sub;
                        }
                    }
                }
            }
        }
        if (items[i].has_adv) {
            pen_x += items[i].adv_x;
            pen_y += items[i].adv_y;
        } else {
            double gw = dv->def_width > 0.0 ? dv->def_width : 600.0;
            pen_x += gw * dv->font_mat[0] * font_size * th;
        }
    }
    pgb_path_free(&fallback_path);
    if (out_adv_x) *out_adv_x = pen_x;
    if (out_adv_y) *out_adv_y = pen_y;

    if (dev_path.subs_len > 0) {
        dev_path.simple = apart;
        double dev_h = fabs(font_size) * pgb_mat_scale(t2d);
        emit_dev_glyph_path(&dev_path, surf, r, g, b, alpha, bm, smask,
                            render_mode, clip_out, dev_h * 0.04, nthreads);
    }
    pgb_path_free(&dev_path);
    return true;
}

static bool render_cff_run(pgb_doc *doc, const pgb_obj *stm, const uint8_t *cff, size_t cff_len,
                           const glyph_run_item *items, size_t n_glyphs, bool cid_mode,
                           double font_size, double tz, double trise,
                           pgb_mat tm, pgb_mat ctm, pgb_surface *surf,
                           float r, float g, float b, float alpha,
                           pgb_blend_mode bm, const uint8_t *smask,
                           int render_mode, pgb_path *clip_out,
                           double *out_adv_x, double *out_adv_y, int nthreads) {
    cff_cache_slot *slot = cff_cache_get(doc, stm);
    return render_cff_run_cached(slot, cff, cff_len, items, n_glyphs, cid_mode,
                                 font_size, tz, trise, tm, ctm, surf,
                                 r, g, b, alpha, bm, smask,
                                 render_mode, clip_out, out_adv_x, out_adv_y, nthreads);
}

/* Glyph index per character code from the font program's own Encoding (Technical Note #5176, §12). */
static void cff_builtin_gids(const uint8_t *data, size_t len, const cff_dict_vals *dv, const cff_index *str_ix,
                             uint16_t n_glyphs, uint16_t gids[256]) {
    memset(gids, 0, 256u * sizeof(gids[0]));
    if (dv->is_cid) {
        for (int i = 0; i < 256 && i < n_glyphs; i++) {
            gids[i] = cff_find_gid_by_sid_or_cid(data, len, dv->charset_off, n_glyphs, (uint32_t)i);
        }
        return;
    }
    if (dv->encoding_off == 1) {
        for (int i = 0; i < 256; i++) {
            uint16_t sid = k_cff_expert_enc_sid[i];
            if (sid) gids[i] = cff_find_gid_by_sid_or_cid(data, len, dv->charset_off, n_glyphs, sid);
        }
        return;
    }
    if (dv->encoding_off <= 0 || (size_t)dv->encoding_off + 2u > len) {
        for (int i = 0; i < 256; i++) {
            gids[i] = cff_find_gid_by_name(data, len, str_ix, dv->charset_off, n_glyphs, k_enc_standard[i]);
        }
        return;
    }
    const uint8_t *p = data + dv->encoding_off, *end = data + len;
    uint8_t fmt = *p++;
    int cnt = *p++;
    uint32_t gid = 1;
    if ((fmt & 0x7F) == 0) {
        for (int i = 0; i < cnt && p < end; i++, gid++) {
            uint8_t code = *p++;
            if (gid < n_glyphs) gids[code] = (uint16_t)gid;
        }
    } else if ((fmt & 0x7F) == 1) {
        for (int i = 0; i < cnt && p + 2 <= end; i++, p += 2) {
            for (int k = 0; k <= p[1]; k++, gid++) {
                if (p[0] + k < 256 && gid < n_glyphs) gids[p[0] + k] = (uint16_t)gid;
            }
        }
    }
    if ((fmt & 0x80) && p < end) {
        int ns = *p++;
        for (int i = 0; i < ns && p + 3 <= end; i++, p += 3) {
            gids[p[0]] = cff_find_gid_by_sid_or_cid(data, len, dv->charset_off, n_glyphs, rd_u16be(p + 1));
        }
    }
}

static bool render_cff_text(pgb_doc *doc, const pgb_obj *font_dict, const pgb_obj *stm,
                            const uint8_t *cff, size_t cff_len,
                            const uint8_t *str, size_t len,
                            double font_size, double tc, double tw, double tz, double trise,
                            pgb_mat tm, pgb_mat ctm, pgb_surface *surf,
                            float r, float g, float b, float alpha,
                            pgb_blend_mode bm, const uint8_t *smask,
                            int render_mode, pgb_path *clip_out,
                            double *out_adv_x, double *out_adv_y, int nthreads) {
    tj_cursor tj = tj_begin();
    cff_cache_slot *slot = cff_cache_get(doc, stm);
    cff_face face_local;
    const cff_face *face = slot ? &slot->face : &face_local;
    if (!slot && !cff_face_open(&face_local, cff, cff_len)) return false;

    const uint8_t *c_ptr = face->cff;
    size_t c_len = face->len;
    const cff_dict_vals *dv = &face->dv;
    const cff_index *str_ix = &face->str_ix;
    const cff_index *cs_ix = &face->cs_ix;

    if (len == 0) return true;
    glyph_run_item stk[256];
    memset(&stk[0], 0, sizeof(stk[0]));
    glyph_run_item *items = (len <= 256) ? stk : (glyph_run_item *)malloc(len * sizeof(glyph_run_item));
    if (!items) return false;

    pgb_obj *enc_raw = pgb_dict_get(font_dict, "Encoding");
    double th = tz * 0.01;
    const bool kept = slot && pgb_obj_is_kept(doc, font_dict);
    if (slot && !kept) slot->last_fdict = NULL;
    if (kept && slot->last_fdict != font_dict) {
        slot->last_fdict = font_dict;
        memset(slot->code_gid_ok, 0, sizeof(slot->code_gid_ok));
        memset(slot->pdf_w_ok, 0, sizeof(slot->pdf_w_ok));
    }

    uint16_t local_builtin[256], local_code_gid[256];
    bool local_have_builtin = false, local_code_done[256];
    if (!kept) memset(local_code_done, 0, sizeof(local_code_done));

    for (size_t i = 0; i < len; i++) {
        uint8_t code = str[i];
        uint16_t gid = 0;
        if (kept && slot->code_gid_ok[code]) {
            gid = slot->code_gid[code];
        } else if (!kept && local_code_done[code]) {
            gid = local_code_gid[code];
        } else {
            char gname[64];
            const char *gn = dv->is_cid ? NULL
                : lookup_encoding_name_base(doc, enc_raw, code, NULL, gname, sizeof(gname));
            if (gn) {
                gid = cff_find_gid_by_name(c_ptr, c_len, str_ix, dv->charset_off, cs_ix->count, gn);
            } else if (slot) {
                if (!slot->have_builtin) {
                    cff_builtin_gids(c_ptr, c_len, dv, str_ix, cs_ix->count, slot->builtin);
                    slot->have_builtin = true;
                }
                gid = slot->builtin[code];
            } else {
                if (!local_have_builtin) {
                    cff_builtin_gids(c_ptr, c_len, dv, str_ix, cs_ix->count, local_builtin);
                    local_have_builtin = true;
                }
                gid = local_builtin[code];
            }
            if (kept) {
                slot->code_gid[code] = gid;
                slot->code_gid_ok[code] = 1;
            } else {
                local_code_gid[code] = gid;
                local_code_done[code] = true;
            }
        }
        if (gid == 0 && cs_ix->count == 2) gid = 1;
        /* /Widths are always in thousandths; only the font program's own width uses its FontMatrix */
        double gw = (dv->def_width > 0.0 ? dv->def_width : 600.0) * dv->font_mat[0];
        double pdf_w = 0.0;
        bool have_w = false;
        if (kept) {
            if (slot->pdf_w_ok[code] == 0) {
                if (lookup_pdf_width_opt(doc, font_dict, code, &pdf_w)) {
                    slot->pdf_w[code] = pdf_w;
                    slot->pdf_w_ok[code] = 1;
                } else {
                    slot->pdf_w_ok[code] = 2;
                }
            }
            if (slot->pdf_w_ok[code] == 1) { pdf_w = slot->pdf_w[code]; have_w = true; }
        } else {
            have_w = lookup_pdf_width_opt(doc, font_dict, code, &pdf_w);
        }
        if (have_w) gw = pdf_w * 0.001;
        items[i].gid = gid;
        items[i].vertical = false;
        items[i].off_x = 0.0;
        items[i].off_y = 0.0;
        items[i].adv_x = ((gw + tj_take(&tj, i + 1u)) * font_size + tc + (code == 0x20 ? tw : 0.0)) * th;
        items[i].adv_y = 0.0;
        items[i].has_adv = true;
    }

    bool ok = render_cff_run_cached(slot, cff, cff_len, items, len, false,
                                    font_size, tz, trise, tm, ctm, surf,
                                    r, g, b, alpha, bm, smask,
                                    render_mode, clip_out, out_adv_x, out_adv_y, nthreads);
    if (items != stk) free(items);
    return ok;
}

/* ============================================================================
 * 3b. Substitute fonts: shared, lazily interpreted glyphs of the built-in CFF programs
 * ============================================================================ */
typedef struct sub_font {
    bool tried, ok;
    cff_index str_ix, gsubr_ix, cs_ix, lsubr_ix;
    cff_dict_vals dv;
    uint16_t code_gid[256];
    uint16_t uni_fast[256];
    uint32_t *uni;         /* Unicode value per glyph */
    pgb_path **paths;      /* flattened outline per glyph, built on first use, never freed */
    double *widths;
    int8_t *signs;         /* cached pgb_path_simple_sign per glyph */
} sub_font;

static sub_font g_sub_fonts[PGB_STD_CFF_COUNT];
static pthread_mutex_t g_sub_mu = PTHREAD_MUTEX_INITIALIZER;

static int sub_font_index(std14_id sid) {
    switch (sid) {
    case STD14_HELV_BOLD:       return PGB_STD_CFF_SANS_BOLD;
    case STD14_HELV_OBL:        return PGB_STD_CFF_SANS_ITALIC;
    case STD14_HELV_BOLDOBL:    return PGB_STD_CFF_SANS_BOLD_ITALIC;
    case STD14_TIMES:           return PGB_STD_CFF_SERIF;
    case STD14_TIMES_BOLD:      return PGB_STD_CFF_SERIF_BOLD;
    case STD14_TIMES_ITAL:      return PGB_STD_CFF_SERIF_ITALIC;
    case STD14_TIMES_BOLDITAL:  return PGB_STD_CFF_SERIF_BOLD_ITALIC;
    case STD14_COURIER:
    case STD14_COURIER_OBL:     return PGB_STD_CFF_FIXED;
    case STD14_COURIER_BOLD:
    case STD14_COURIER_BOLDOBL: return PGB_STD_CFF_FIXED_BOLD;
    case STD14_SYMBOL:          return PGB_STD_CFF_SYMBOL;
    case STD14_ZAPF:            return PGB_STD_CFF_DINGBATS;
    default:                    return PGB_STD_CFF_SANS;
    }
}

/* Glyph index -> name, by walking the charset once. */
static const char *cff_sid_name(const cff_index *str_ix, uint32_t sid, char *buf, size_t cap) {
    if (sid < 391u) return k_cff_std_strings[sid];
    const uint8_t *p; size_t l;
    if (!cff_index_item(str_ix, (uint16_t)(sid - 391u), &p, &l) || l + 1u > cap) return NULL;
    memcpy(buf, p, l);
    buf[l] = '\0';
    return buf;
}

static bool sub_font_load(sub_font *f, const uint8_t *cff, size_t len) {
    cff_index name_ix, top_ix;
    const uint8_t *td; size_t tl;
    if (len < 4 || !cff_parse_index(cff, len, cff[2], &name_ix) ||
        !cff_parse_index(cff, len, name_ix.end_off, &top_ix) ||
        !cff_parse_index(cff, len, top_ix.end_off, &f->str_ix) ||
        !cff_parse_index(cff, len, f->str_ix.end_off, &f->gsubr_ix) ||
        !cff_index_item(&top_ix, 0, &td, &tl)) return false;
    cff_parse_dict(td, tl, &f->dv, false);
    if (f->dv.charstrings_off <= 0 || !cff_parse_index(cff, len, (size_t)f->dv.charstrings_off, &f->cs_ix)) return false;
    if (f->dv.priv_off > 0 && (size_t)f->dv.priv_off + (size_t)f->dv.priv_size <= len) {
        cff_parse_dict(cff + f->dv.priv_off, (size_t)f->dv.priv_size, &f->dv, true);
        if (f->dv.subrs_off > 0) cff_parse_index(cff, len, (size_t)(f->dv.priv_off + f->dv.subrs_off), &f->lsubr_ix);
    }
    uint16_t n = f->cs_ix.count;
    cff_builtin_gids(cff, len, &f->dv, &f->str_ix, n, f->code_gid);
    f->uni = (uint32_t *)calloc(n, sizeof(uint32_t));
    f->paths = (pgb_path **)calloc(n, sizeof(pgb_path *));
    f->widths = (double *)calloc(n, sizeof(double));
    f->signs = (int8_t *)calloc(n, sizeof(int8_t));
    if (!f->uni || !f->paths || !f->widths || !f->signs) return false;
    for (uint32_t sid = 1; sid < 391u + f->str_ix.count; sid++) {
        uint16_t gid = cff_find_gid_by_sid_or_cid(cff, len, f->dv.charset_off, n, sid);
        char nm[64];
        const char *name = gid ? cff_sid_name(&f->str_ix, sid, nm, sizeof(nm)) : NULL;
        if (name && gid < n) f->uni[gid] = glyph_name_to_unicode(name);
    }
    for (uint16_t g = 1; g < n; g++) {
        uint32_t u = f->uni[g];
        if (u > 0 && u < 256u && !f->uni_fast[u]) f->uni_fast[u] = g;
    }
    return true;
}

/* ============================================================================
 * 3c. Installed fonts: for the characters that the built-in substitutes do not draw (Greek, Cyrillic, CJK...)
 * ============================================================================ */
enum { SYS_BOLD = 1, SYS_SERIF = 2 };

typedef struct sys_face {
    const char *file;
    int style;
    bool tried, ok, is_cff;
    uint8_t *data;
    size_t len;
    ttf_font tf; /* with a CFF program, only its cmap */
    cff_face cff;
} sys_face;

/* In order of preference. Those that do not exist here cost one failed open, once */
static sys_face g_sys_faces[] = {
    /* Linux */
    { .file = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf" },
    { .file = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", .style = SYS_BOLD },
    { .file = "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", .style = SYS_SERIF },
    { .file = "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf", .style = SYS_SERIF | SYS_BOLD },
    { .file = "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf" },
    { .file = "/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf", .style = SYS_BOLD },
    { .file = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf" },
    { .file = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", .style = SYS_BOLD },
    { .file = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", .style = SYS_SERIF },
    { .file = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", .style = SYS_SERIF | SYS_BOLD },
    { .file = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf" },
    { .file = "/usr/share/fonts/TTF/DejaVuSans.ttf" },
    { .file = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc" },
    { .file = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", .style = SYS_BOLD },
    { .file = "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc" },
    { .file = "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc" },
    { .file = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf" },
    { .file = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc" },
    { .file = "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf" },
    { .file = "/usr/share/fonts/truetype/freefont/FreeSans.ttf" },
    { .file = "/usr/share/fonts/opentype/unifont/unifont.otf" },
    /* macOS */
    { .file = "/System/Library/Fonts/Supplemental/Arial.ttf" },
    { .file = "/System/Library/Fonts/Supplemental/Arial Bold.ttf", .style = SYS_BOLD },
    { .file = "/System/Library/Fonts/Supplemental/Times New Roman.ttf", .style = SYS_SERIF },
    { .file = "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf", .style = SYS_SERIF | SYS_BOLD },
    { .file = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf" },
    { .file = "/Library/Fonts/Arial Unicode.ttf" },
    { .file = "/System/Library/Fonts/Hiragino Sans GB.ttc" },
    { .file = "/System/Library/Fonts/STHeiti Light.ttc" },
    { .file = "/System/Library/Fonts/AppleSDGothicNeo.ttc" },
    /* Windows */
    { .file = "C:/Windows/Fonts/arial.ttf" },
    { .file = "C:/Windows/Fonts/arialbd.ttf", .style = SYS_BOLD },
    { .file = "C:/Windows/Fonts/times.ttf", .style = SYS_SERIF },
    { .file = "C:/Windows/Fonts/timesbd.ttf", .style = SYS_SERIF | SYS_BOLD },
    { .file = "C:/Windows/Fonts/msgothic.ttc" },
    { .file = "C:/Windows/Fonts/msyh.ttc" },
    { .file = "C:/Windows/Fonts/simsun.ttc" },
    { .file = "C:/Windows/Fonts/malgun.ttf" },
};

static bool sys_face_open(sys_face *f) {
    if (f->tried) return f->ok;
    f->tried = true;
    /* Mapped, not read: a font of tens of megabytes of which a few glyphs are drawn costs only the pages of those */
    const int fd = open(f->file, O_RDONLY);
    if (fd < 0) return false;
    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_size > 0 && st.st_size < (256L << 20)) {
        void *map = mmap(NULL, (size_t)st.st_size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        if (map != MAP_FAILED) {
            f->data = (uint8_t *)map;
            f->len = (size_t)st.st_size;
        }
    }
    close(fd);
    if (!f->data) return false;
    if (ttf_init(&f->tf, f->data, f->len)) {
        f->ok = true;
    } else {
        uint32_t off, tl;
        memset(&f->tf, 0, sizeof(f->tf));
        f->tf.data = f->data;
        f->tf.len = f->len;
        f->is_cff = true;
        f->ok = ttf_find_table(f->data, f->len, "cmap", &f->tf.cmap_off, &f->tf.cmap_len) &&
                ttf_find_table(f->data, f->len, "CFF ", &off, &tl) && cff_face_open(&f->cff, f->data + off, tl);
    }
    if (!f->ok) {
        munmap(f->data, f->len);
        f->data = NULL;
    }
    return f->ok;
}

typedef struct sys_entry {
    uint32_t key; /* style << 24 | character, 0 when free */
    double width;
    pgb_path *path; /* NULL: no installed font has it */
    int8_t sign;
} sys_entry;

static sys_entry *g_sys_map;
static size_t g_sys_cap, g_sys_len;

static sys_entry *sys_slot(sys_entry *map, size_t cap, uint32_t key) {
    size_t i = (key * 2654435761u) & (cap - 1);
    while (map[i].key && map[i].key != key) i = (i + 1) & (cap - 1);
    return &map[i];
}

/* The entry of a key, new if it has no key yet. NULL when out of memory */
static sys_entry *sys_entry_of(uint32_t key) {
    if (g_sys_len * 2 >= g_sys_cap) {
        size_t cap = g_sys_cap ? g_sys_cap * 2 : 512;
        sys_entry *n = (sys_entry *)calloc(cap, sizeof(*n));
        if (!n) return NULL;
        for (size_t i = 0; i < g_sys_cap; i++) if (g_sys_map[i].key) *sys_slot(n, cap, g_sys_map[i].key) = g_sys_map[i];
        free(g_sys_map);
        g_sys_map = n;
        g_sys_cap = cap;
    }
    return sys_slot(g_sys_map, g_sys_cap, key);
}

/* Outlines are in thousandths, like those of the built-in fonts */
static bool sys_entry_fill(sys_entry *e, const sys_face *f, uint32_t uni) {
    uint16_t gid = ttf_cmap_lookup(&f->tf, uni);
    pgb_path *p = gid ? (pgb_path *)malloc(sizeof(pgb_path)) : NULL;
    if (!p) return false;
    pgb_path_init(p);
    p->raw_overflow = p->keep_curves = true;
    if (f->is_cff) {
        pgb_mat m;
        e->width = cff_face_glyph(&f->cff, gid, p, &m) * m.a * 1000.0;
        for (size_t i = 0; i < p->pts_len; i++) {
            double x, y;
            pgb_mat_apply(m, p->pts[i].x, p->pts[i].y, &x, &y);
            p->pts[i] = (pgb_pt){ (float)(x * 1000.0), (float)(y * 1000.0) };
        }
    } else {
        double s = 1000.0 / f->tf.units_per_em;
        e->width = ttf_advance_width(&f->tf, gid) * s;
        ttf_build_glyph_path(&f->tf, gid, (pgb_mat){ s, 0, 0, s, 0, 0 }, p);
    }
    pgb_path_take_shape(p);
    e->sign = (int8_t)pgb_path_simple_sign(p);
    e->path = p;
    return true;
}

/* Called with g_sub_mu held */
static bool sys_font_glyph(uint32_t uni, int style, sub_glyph *out) {
    if (uni < 0x80 || uni > 0x10FFFFu) return false;
    uint32_t key = (uint32_t)(style + 1) << 24 | uni;
    sys_entry *e = sys_entry_of(key);
    if (!e) return false;
    if (!e->key) {
        e->key = key;
        g_sys_len++;
        const size_t nf = sizeof(g_sys_faces) / sizeof(g_sys_faces[0]);
        for (size_t k = 0; k < 2 * nf && !e->path; k++) { /* first the ones of the wanted style, then any */
            sys_face *f = &g_sys_faces[k % nf];
            if ((k < nf) != (f->style == style) || !sys_face_open(f)) continue;
            sys_entry_fill(e, f, uni);
        }
    }
    out->path = e->path;
    out->width = e->width;
    out->sign = e->sign;
    return e->path != NULL;
}

/* ============================================================================
 * 3d. Installed fonts by name: a font that the PDF asks for and does not bring, or brings damaged
 * ============================================================================ */
enum { FONT_KEY = 48, FONT_DEPTH = 4, FONT_FILES = 20000, NAMED_FONTS = 128, NAMED_STYLE = 16 };

typedef struct font_file { char key[FONT_KEY]; char *path; } font_file;

static font_file *g_font_files;
static size_t g_n_font_files, g_cap_font_files;
static bool g_font_files_read;
static struct { char key[FONT_KEY]; sys_face face; bool here; } g_named[NAMED_FONTS];
static int g_n_named;

/* What is left of the name of a font, or of its file, once the many ways to write it are taken away: only small letters
 * and digits, with no "PS", "MT" nor "Regular". False if it does not fit */
static bool font_key(const char *name, size_t len, char key[FONT_KEY]) {
    static const struct { const char *from, *to; } word[] = {
        { "PSMT", "" }, { "PS", "" }, { "MT", "" }, { "Regular", "" }, { "Oblique", "italic" }
    };
    size_t n = 0;
    for (size_t i = 0; i < len;) {
        size_t k = 0, l = 0;
        for (; k < sizeof(word) / sizeof(word[0]); k++) {
            l = strlen(word[k].from);
            if (i > 0 && i + l <= len && memcmp(name + i, word[k].from, l) == 0) break;
        }
        char one[2] = { 0, 0 };
        const char *add = one;
        if (k < sizeof(word) / sizeof(word[0])) {
            add = word[k].to;
            i += l;
        } else {
            const unsigned char c = (unsigned char)name[i++];
            if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || c >= 0x80) one[0] = (char)c;
            else if (c >= 'A' && c <= 'Z') one[0] = (char)(c + 32);
        }
        for (; *add; add++) {
            if (n + 1 >= FONT_KEY) return false;
            key[n++] = *add;
        }
    }
    key[n] = '\0';
    return n > 0;
}

static void read_font_dir(const char *dir, int depth) {
    DIR *d = opendir(dir);
    if (!d) return;
    for (struct dirent *e; (e = readdir(d)) != NULL && g_n_font_files < FONT_FILES;) {
        const char *const name = e->d_name;
        if (name[0] == '.') continue;
        char path[1024];
        if (snprintf(path, sizeof(path), "%s/%s", dir, name) >= (int)sizeof(path)) continue;
        const char *const dot = strrchr(name, '.');
        if (!dot) {
            if (depth > 1) read_font_dir(path, depth - 1); /* fails at once if it is a file */
            continue;
        }
        if (strcmp(dot, ".ttf") != 0 && strcmp(dot, ".otf") != 0 && strcmp(dot, ".TTF") != 0 && strcmp(dot, ".OTF") != 0) continue;
        if (g_n_font_files == g_cap_font_files) {
            const size_t cap = g_cap_font_files ? 2 * g_cap_font_files : 512;
            font_file *const more = (font_file *)realloc(g_font_files, cap * sizeof(*more));
            if (!more) break;
            g_font_files = more;
            g_cap_font_files = cap;
        }
        font_file *const f = &g_font_files[g_n_font_files];
        if (font_key(name, (size_t)(dot - name), f->key) && (f->path = strdup(path)) != NULL) g_n_font_files++;
    }
    closedir(d);
}

static int installed_font(const char *base_name) {
    static const char *const dirs[] = { "/System/Library/Fonts/Supplemental", "/System/Library/Fonts", "/Library/Fonts",
                                        "/usr/share/fonts", "/usr/local/share/fonts", "C:/Windows/Fonts" };
    static const char *const own[] = { "Helvetica", "Times", "Courier", "Symbol", "ZapfDingbats" };
    if (!base_name) return -1;
    const char *p = base_name;
    if (strlen(p) > 7 && p[6] == '+') p += 7;
    /* The 14 standard fonts are built in */
    for (size_t i = 0; i < sizeof(own) / sizeof(own[0]); i++) {
        const size_t n = strlen(own[i]);
        if (strncmp(p, own[i], n) == 0 && (p[n] == '\0' || p[n] == '-' || p[n] == ',')) return -1;
    }
    char key[FONT_KEY];
    if (!font_key(p, strlen(p), key)) return -1;
    pthread_mutex_lock(&g_sub_mu);
    int at = 0;
    while (at < g_n_named && strcmp(g_named[at].key, key) != 0) at++;
    if (at == g_n_named && at < NAMED_FONTS) {
        g_n_named++;
        memcpy(g_named[at].key, key, sizeof(key));
        if (!g_font_files_read) {
            g_font_files_read = true;
            for (size_t i = 0; i < sizeof(dirs) / sizeof(dirs[0]); i++) read_font_dir(dirs[i], FONT_DEPTH);
        }
        for (size_t i = 0; i < g_n_font_files && !g_named[at].here; i++) {
            if (strcmp(g_font_files[i].key, key) != 0) continue;
            memset(&g_named[at].face, 0, sizeof(g_named[at].face));
            g_named[at].face.file = g_font_files[i].path;
            g_named[at].here = sys_face_open(&g_named[at].face);
        }
    }
    const int found = at < g_n_named && g_named[at].here ? at : -1;
    pthread_mutex_unlock(&g_sub_mu);
    return found;
}

static bool installed_glyph(int font, uint32_t uni, sub_glyph *out) {
    if (font < 0 || uni == 0 || uni > 0x10FFFFu) return false;
    const uint32_t key = ((uint32_t)(NAMED_STYLE + font) << 24) | uni;
    pthread_mutex_lock(&g_sub_mu);
    sys_entry *const e = sys_entry_of(key);
    if (e && !e->key) {
        e->key = key;
        g_sys_len++;
        sys_entry_fill(e, &g_named[font].face, uni);
    }
    if (e) {
        out->path = e->path;
        out->width = e->width;
        out->sign = e->sign;
    }
    pthread_mutex_unlock(&g_sub_mu);
    return out->path != NULL;
}

static bool sub_font_glyph(std14_id sid, const char *name, uint32_t uni, int code, sub_glyph *out) {
    int fi = sub_font_index(sid);
    const pgb_std_cff *src = &pgb_std_cff_fonts[fi];
    sub_font *f = &g_sub_fonts[fi];
    bool found = false;
    pthread_mutex_lock(&g_sub_mu);
    if (!f->tried) {
        f->tried = true;
        f->ok = sub_font_load(f, src->data, src->len);
    }
    if (f->ok) {
        uint16_t gid = 0;
        if (name) gid = cff_find_gid_by_name(src->data, src->len, &f->str_ix, f->dv.charset_off, f->cs_ix.count, name);
        if (gid == 0 && uni == 0xA0u) uni = 0x20u;
        if (gid == 0 && uni == 0xADu) uni = 0x2Du;
        if (gid == 0 && uni > 0 && uni < 256u) gid = f->uni_fast[uni];
        for (uint16_t g = 1; gid == 0 && uni != 0 && g < f->cs_ix.count; g++) {
            if (f->uni[g] == uni) gid = g;
        }
        if (gid == 0 && code >= 0 && code < 256) gid = f->code_gid[code];
        const uint8_t *csp; size_t csl;
        if (gid != 0 && gid < f->cs_ix.count && !f->paths[gid] && cff_index_item(&f->cs_ix, gid, &csp, &csl)) {
            pgb_path *gp = (pgb_path *)malloc(sizeof(pgb_path));
            if (gp) {
                pgb_path_init(gp);
                gp->raw_overflow = gp->keep_curves = true;
                cs2_ctx ctx;
                memset(&ctx, 0, sizeof(ctx));
                ctx.gsubr = &f->gsubr_ix;
                ctx.lsubr = &f->lsubr_ix;
                ctx.path = gp;
                ctx.cff = src->data;
                ctx.cff_len = src->len;
                ctx.str_ix = &f->str_ix;
                ctx.cs_ix = &f->cs_ix;
                ctx.charset_off = f->dv.charset_off;
                cs2_exec(&ctx, csp, csl, 0);
                pgb_path_take_shape(gp);
                f->widths[gid] = ctx.has_width ? f->dv.nom_width + ctx.width_delta : f->dv.def_width;
                f->signs[gid] = (int8_t)pgb_path_simple_sign(gp);
                f->paths[gid] = gp;
            }
        }
        if (gid != 0 && gid < f->cs_ix.count && f->paths[gid]) {
            out->path = f->paths[gid];
            out->width = f->widths[gid];
            out->sign = f->signs[gid];
            found = true;
        }
    }
    if (!found && sid != STD14_SYMBOL && sid != STD14_ZAPF) {
        bool bold = sid == STD14_HELV_BOLD || sid == STD14_HELV_BOLDOBL || sid == STD14_TIMES_BOLD ||
                    sid == STD14_TIMES_BOLDITAL || sid == STD14_COURIER_BOLD || sid == STD14_COURIER_BOLDOBL;
        bool serif = sid == STD14_TIMES || sid == STD14_TIMES_BOLD || sid == STD14_TIMES_ITAL || sid == STD14_TIMES_BOLDITAL;
        found = sys_font_glyph(uni, (bold ? SYS_BOLD : 0) | (serif ? SYS_SERIF : 0), out);
    }
    pthread_mutex_unlock(&g_sub_mu);
    return found;
}

static void sub_glyph_append(pgb_path *dst, const sub_glyph *gl, std14_id sid, double pdf_w, pgb_mat g2t, pgb_mat t2d, bool fill) {
    if (gl->path->subs_len == 0) return;
    pgb_mat fit = pgb_mat_ident();
    /* The PDF says how wide the missing font was: squeeze or stretch the substitute to match */
    if (pdf_w > 0.0 && gl->width > 0.0 && fabs(pdf_w - gl->width) > 1.0) fit.a = pdf_w / gl->width;
    if (sid == STD14_COURIER_OBL || sid == STD14_COURIER_BOLDOBL) fit.c = 0.2126;
    append_glyph(dst, gl->path, pgb_mat_mul(pgb_mat_mul(fit, g2t), t2d), fill);
}

/* ============================================================================
 * 4. Type 1 Font Parser & Type 1 CharString Interpreter (FontFile, eexec)
 * ============================================================================ */
static void t1_decrypt(const uint8_t *src, size_t len, uint16_t r, uint8_t *dst) {
    for (size_t i = 0; i < len; i++) {
        uint8_t c = src[i];
        dst[i] = (uint8_t)(c ^ (r >> 8));
        r = (uint16_t)(((uint32_t)c + (uint32_t)r) * 52845u + 22719u);
    }
}

typedef struct t1_subr {
    const uint8_t *data;
    size_t len;
} t1_subr;

typedef struct t1_glyph {
    char name[64];
    const uint8_t *data;
    size_t len;
} t1_glyph;

typedef struct t1_builtin_enc {
    const char *name[256];
    char store[256][64];
} t1_builtin_enc;

typedef struct t1_cs_ctx {
    const t1_subr *subrs;
    int n_subrs;
    const t1_glyph *glyphs;
    size_t nglyphs;
    int len_iv;
    pgb_path *path;
    double cx, cy, wx;
    double ox, oy;          /* origin of the current glyph (moved by seac for the accent) */
    double sbx;
    double stk[64];
    int sp;
    double ps[32];          /* PostScript stack shared by callothersubr and pop */
    int psp;
    const double *weight;   /* of each master, in a font with several */
    int n_master;
    bool in_flex;
    double flex[14];
    int n_flex;
    int seac_depth;
    bool done;
    size_t work;            /* bytes run so far, subroutines included */
} t1_cs_ctx;

static const t1_glyph *t1_find_glyph(const t1_glyph *glyphs, size_t n, const char *name) {
    if (!name || !name[0]) return NULL;
    for (size_t k = 0; k < n; k++) {
        if (strcmp(glyphs[k].name, name) == 0) return &glyphs[k];
    }
    return NULL;
}

/* During a flex the rmovetos only collect reference points (Adobe Type 1 Font Format, §8.3). */
static inline void t1_moveto(t1_cs_ctx *c, double dx, double dy) {
    c->cx += dx; c->cy += dy;
    if (!c->in_flex) pgb_path_moveto(c->path, c->cx, c->cy);
}

static void t1_callothersubr(t1_cs_ctx *c) {
    int num = (int)c->stk[--c->sp];
    int n = (int)c->stk[--c->sp];
    if (n < 0 || n > c->sp) n = c->sp;
    double *a = c->stk + (c->sp - n);
    c->sp -= n;
    if (num == 1) {
        c->in_flex = true;
        c->n_flex = 0;
        return;
    }
    if (num == 2) {
        if (c->in_flex && c->n_flex < 7) {
            c->flex[2 * c->n_flex] = c->cx;
            c->flex[2 * c->n_flex + 1] = c->cy;
            c->n_flex++;
        }
        return;
    }
    c->psp = 0;
    if (num == 0) {
        if (c->in_flex && c->n_flex == 7) {
            const double *f = c->flex; /* f[0..1] is the reference point */
            pgb_path_curveto(c->path, f[2], f[3], f[4], f[5], f[6], f[7]);
            pgb_path_curveto(c->path, f[8], f[9], f[10], f[11], f[12], f[13]);
            c->cx = f[12]; c->cy = f[13];
        }
        c->in_flex = false;
        if (n >= 3) { c->ps[0] = a[2]; c->ps[1] = a[1]; c->psp = 2; }
        return;
    }
    int keep = n;
    if (num >= 14 && num <= 18) {
        /* The values of the first master, and then, for each one, how far those of the others are from it */
        const int k = (num == 18) ? 6 : num - 13, more = c->n_master - 1;
        for (int i = 0; i < k && more > 0 && n >= k * (more + 1); i++) {
            for (int m = 0; m < more; m++) a[i] += c->weight[m + 1] * a[k + i * more + m];
        }
        if (k < keep) keep = k;
    }
    if (keep > 32) keep = 32;
    for (int i = keep - 1; i >= 0; i--) c->ps[c->psp++] = a[i];
}

static void t1_cs_exec(t1_cs_ctx *c, const uint8_t *enc, size_t enc_len, int depth);

static void t1_seac_part(t1_cs_ctx *c, int code, double ox, double oy) {
    const char *nm = (code >= 0 && code < 256) ? k_enc_standard[code] : NULL;
    const t1_glyph *g = t1_find_glyph(c->glyphs, c->nglyphs, nm);
    if (!g) return;
    c->ox = ox; c->oy = oy;
    c->sp = 0; c->psp = 0; c->in_flex = false; c->done = false;
    t1_cs_exec(c, g->data, g->len, 0);
}

static void t1_cs_exec(t1_cs_ctx *c, const uint8_t *enc, size_t enc_len, int depth) {
    if (depth > 10 || enc_len == 0 || enc_len > 65536 || (c->work += enc_len) > GLYPH_WORK) return;
    uint8_t dec_stk[2048];
    uint8_t *dec = (enc_len <= sizeof(dec_stk)) ? dec_stk : (uint8_t *)malloc(enc_len);
    if (!dec) return;
    if (c->len_iv >= 0) {
        if ((size_t)c->len_iv >= enc_len) { if (dec != dec_stk) free(dec); return; }
        t1_decrypt(enc, enc_len, 4330u, dec);
    } else {
        memcpy(dec, enc, enc_len);
    }
    const uint8_t *p = dec + (c->len_iv >= 0 ? c->len_iv : 0);
    const uint8_t *end = dec + enc_len;
    double *s = c->stk;

    while (p < end && !c->done) {
        uint8_t b0 = *p++;
        if (b0 >= 32) {
            double v = 0.0;
            if (b0 <= 246) v = (double)((int)b0 - 139);
            else if (b0 <= 250 && p < end) v = (double)(((int)b0 - 247) * 256 + (int)(*p++) + 108);
            else if (b0 <= 254 && p < end) v = (double)(-((int)b0 - 251) * 256 - (int)(*p++) - 108);
            else if (b0 == 255 && p + 4 <= end) { v = (double)rd_i32be(p); p += 4; }
            if (c->sp < 64) s[c->sp++] = v;
            continue;
        }
        if (b0 == 12) {
            if (p >= end) break;
            uint8_t b1 = *p++;
            if (b1 == 12 && c->sp >= 2) { /* div */
                double d = s[--c->sp];
                s[c->sp - 1] = (fabs(d) > 1e-12) ? (s[c->sp - 1] / d) : 0.0;
            } else if (b1 == 16 && c->sp >= 2) {
                t1_callothersubr(c);
            } else if (b1 == 17) { /* pop */
                if (c->sp < 64) s[c->sp++] = (c->psp > 0) ? c->ps[--c->psp] : 0.0;
            } else if (b1 == 7 && c->sp >= 4) { /* sbw */
                c->sbx = s[0];
                c->cx = c->ox + s[0]; c->cy = c->oy + s[1];
                if (c->seac_depth == 0) c->wx = s[2];
                c->sp = 0;
            } else if (b1 == 6 && c->sp >= 5) { /* seac */
                double asb = s[0], adx = s[1], ady = s[2];
                int bchar = (int)s[3], achar = (int)s[4];
                if (c->seac_depth == 0) {
                    double sbx = c->sbx;
                    c->seac_depth++;
                    t1_seac_part(c, bchar, 0.0, 0.0);
                    t1_seac_part(c, achar, sbx - asb + adx, ady);
                    c->seac_depth--;
                }
                c->sp = 0;
                c->done = true;
            } else {
                /* setcurrentpoint (the flex already left the point there), dotsection, vstem3, hstem3 */
                c->sp = 0;
            }
            continue;
        }
        if (b0 == 10) { /* callsubr */
            if (c->sp >= 1) {
                double k = s[--c->sp];
                if (k >= 0.0 && k < (double)c->n_subrs && c->subrs[(int)k].data) {
                    t1_cs_exec(c, c->subrs[(int)k].data, c->subrs[(int)k].len, depth + 1);
                }
            }
            continue;
        }
        if (b0 == 11) break; /* return */
        if (b0 == 14) { c->done = true; break; } /* endchar */

        /* closepath leaves the pen where it was, not where the outline started */
        if (c->path->ended && ((b0 >= 5 && b0 <= 8) || b0 == 30 || b0 == 31)) pgb_path_moveto(c->path, c->cx, c->cy);
        if (b0 == 13 && c->sp >= 2) { /* hsbw */
            c->sbx = s[0];
            c->cx = c->ox + s[0]; c->cy = c->oy;
            if (c->seac_depth == 0) c->wx = s[1];
        } else if (b0 == 21 && c->sp >= 2) {
            t1_moveto(c, s[c->sp - 2], s[c->sp - 1]);
        } else if (b0 == 22 && c->sp >= 1) {
            t1_moveto(c, s[c->sp - 1], 0.0);
        } else if (b0 == 4 && c->sp >= 1) {
            t1_moveto(c, 0.0, s[c->sp - 1]);
        } else if (b0 == 5 && c->sp >= 2) {
            c->cx += s[0]; c->cy += s[1];
            pgb_path_lineto(c->path, c->cx, c->cy);
        } else if (b0 == 6 && c->sp >= 1) {
            c->cx += s[0];
            pgb_path_lineto(c->path, c->cx, c->cy);
        } else if (b0 == 7 && c->sp >= 1) {
            c->cy += s[0];
            pgb_path_lineto(c->path, c->cx, c->cy);
        } else if ((b0 == 8 && c->sp >= 6) || ((b0 == 30 || b0 == 31) && c->sp >= 4)) {
            double d[6] = { s[0], s[1], s[2], s[3], 0.0, 0.0 };
            if (b0 == 8) { d[4] = s[4]; d[5] = s[5]; }
            else if (b0 == 31) { d[1] = 0.0; d[2] = s[1]; d[3] = s[2]; d[5] = s[3]; }              /* hvcurveto */
            else { d[0] = 0.0; d[1] = s[0]; d[2] = s[1]; d[3] = s[2]; d[4] = s[3]; }               /* vhcurveto */
            double x1 = c->cx + d[0], y1 = c->cy + d[1];
            double x2 = x1 + d[2],    y2 = y1 + d[3];
            c->cx = x2 + d[4]; c->cy = y2 + d[5];
            pgb_path_curveto(c->path, x1, y1, x2, y2, c->cx, c->cy);
        } else if (b0 == 9) {
            pgb_path_close(c->path);
        }
        c->sp = 0;
    }
    if (dec != dec_stk) free(dec);
}

static inline const uint8_t *t1_skip_ws(const uint8_t *p, const uint8_t *end) {
    while (p < end && *p <= ' ') p++;
    return p;
}

static const uint8_t *t1_read_uint(const uint8_t *p, const uint8_t *end, long *out) {
    p = t1_skip_ws(p, end);
    if (p >= end || *p < '0' || *p > '9') return NULL;
    long v = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        v = v * 10 + (*p++ - '0');
        if (v > 65536) return NULL;
    }
    *out = v;
    return p;
}

/* "<len> RD <bytes>": the read operator may have any name; exactly one blank separates it from the data. */
static const uint8_t *t1_read_binary(const uint8_t *p, const uint8_t *end, const uint8_t **data, size_t *len) {
    long n = 0;
    p = t1_read_uint(p, end, &n);
    if (!p) return NULL;
    p = t1_skip_ws(p, end);
    const uint8_t *tok = p;
    while (p < end && *p > ' ' && *p != '/') p++;
    if (p == tok || p >= end || *p > ' ') return NULL;
    p++;
    if ((size_t)(end - p) < (size_t)n) return NULL;
    *data = p;
    *len = (size_t)n;
    return p + n;
}

static t1_subr *t1_parse_subrs(const uint8_t *p, const uint8_t *end, int *n_out) {
    *n_out = 0;
    p = (const uint8_t *)memmem(p, (size_t)(end - p), "/Subrs", 6);
    long cnt = 0;
    if (!p || !(p = t1_read_uint(p + 6, end, &cnt)) || cnt <= 0) return NULL;
    t1_subr *subrs = (t1_subr *)calloc((size_t)cnt, sizeof(t1_subr));
    if (!subrs) return NULL;
    while ((p = t1_skip_ws(p, end)) < end && *p != '/') {
        const uint8_t *tok = p;
        while (p < end && *p > ' ' && (p == tok || *p != '/')) p++;
        if (p - tok != 3 || memcmp(tok, "dup", 3) != 0) continue;
        long idx = 0;
        const uint8_t *data, *q = t1_read_uint(p, end, &idx);
        size_t len;
        if (!q || !(q = t1_read_binary(q, end, &data, &len))) continue;
        if (idx < cnt) { subrs[idx].data = data; subrs[idx].len = len; }
        p = q;
    }
    *n_out = (int)cnt;
    return subrs;
}

/* The font program's own /Encoding; NULL when it is StandardEncoding or missing. */
static t1_builtin_enc *t1_parse_encoding(const uint8_t *t1, size_t len) {
    const uint8_t *end = t1 + len;
    const uint8_t *p = (const uint8_t *)memmem(t1, len, "/Encoding", 9);
    if (!p) return NULL;
    p = t1_skip_ws(p + 9, end);
    if ((size_t)(end - p) >= 16 && memcmp(p, "StandardEncoding", 16) == 0) return NULL;
    t1_builtin_enc *be = (t1_builtin_enc *)calloc(1, sizeof(*be));
    if (!be) return NULL;
    while ((p = t1_skip_ws(p, end)) < end) {
        const uint8_t *tok = p;
        while (p < end && *p > ' ' && (p == tok || *p != '/')) p++;
        size_t tl = (size_t)(p - tok);
        if ((tl == 3 && memcmp(tok, "def", 3) == 0) || (tl == 8 && memcmp(tok, "readonly", 8) == 0)) break;
        if (tl != 3 || memcmp(tok, "dup", 3) != 0) continue;
        long code = 0;
        const uint8_t *q = t1_read_uint(p, end, &code);
        if (!q) continue;
        if (q < end && *q == '#') { /* radix number: 8#101 */
            int radix = (int)code;
            code = 0;
            for (q++; q < end && *q >= '0' && *q <= '9' && code < 256; q++) code = code * radix + (*q - '0');
        }
        q = t1_skip_ws(q, end);
        if (q >= end || *q != '/' || code < 0 || code > 255) continue;
        size_t nl = 0;
        for (q++; q < end && *q > ' ' && *q != '/'; q++) {
            if (nl + 1 < sizeof(be->store[0])) be->store[code][nl++] = (char)*q;
        }
        be->store[code][nl] = '\0';
        be->name[code] = be->store[code];
        p = q;
    }
    return be;
}

/* Strip PFB segment headers (0x80, type, 32-bit little-endian length). Returns NULL if `d` is not a PFB. */
static uint8_t *t1_strip_pfb(const uint8_t *d, size_t len, size_t *out_len) {
    if (len < 6 || d[0] != 0x80 || d[1] != 1) return NULL;
    uint8_t *out = (uint8_t *)malloc(len);
    if (!out) return NULL;
    size_t pos = 0, n = 0;
    while (pos + 6 <= len && d[pos] == 0x80 && (d[pos + 1] == 1 || d[pos + 1] == 2)) {
        size_t seg = (size_t)d[pos + 2] | ((size_t)d[pos + 3] << 8) | ((size_t)d[pos + 4] << 16) | ((size_t)d[pos + 5] << 24);
        pos += 6;
        if (seg > len - pos) seg = len - pos;
        memcpy(out + n, d + pos, seg);
        n += seg; pos += seg;
    }
    *out_len = n;
    return out;
}

typedef struct t1_cache_slot {
    uint64_t doc_uid;
    int stm_obj_num;
    uint8_t *priv;
    int len_iv;
    pgb_mat fm;
    double weight[16];
    int n_master;
    t1_subr *subrs;
    int n_subrs;
    t1_glyph *glyphs;
    size_t nglyphs;
    t1_builtin_enc *benc;
    /* Per-glyph flattened outline, width & simple-sign cache (when nglyphs <= 4096) */
    pgb_path *gpaths;
    double *gwx;
    uint8_t *gdone;
    int8_t *gsign;
    size_t gcap;
    /* Per-kept font_dict code->glyph_idx & /Widths cache */
    const pgb_obj *last_fdict;
    int32_t code_gidx[256]; /* -1=uncached, -2=missing, >=0=index in glyphs[] */
    double pdf_w[256];
    uint8_t pdf_w_ok[256]; /* 0=uncached, 1=present, 2=absent */
    bool valid;
    uint64_t stamp;
} t1_cache_slot;

enum { T1_CACHE_SLOTS = 32 };
static _Thread_local uint64_t g_t1_cache_clock = 0;
static pthread_key_t g_t1_tls_key;
static pthread_once_t g_t1_tls_once = PTHREAD_ONCE_INIT;

static void t1_cache_slot_clear(t1_cache_slot *s) {
    if (s->gpaths && s->gdone) {
        for (size_t i = 0; i < s->gcap; i++) {
            if (s->gdone[i]) pgb_path_free(&s->gpaths[i]);
        }
    }
    free(s->gpaths);
    free(s->gwx);
    free(s->gdone);
    free(s->gsign);
    free(s->benc);
    free(s->glyphs);
    free(s->subrs);
    free(s->priv);
    memset(s, 0, sizeof(*s));
}

static void t1_tls_dtor(void *ptr) {
    t1_cache_slot *slots = (t1_cache_slot *)ptr;
    if (!slots) return;
    for (int i = 0; i < T1_CACHE_SLOTS; i++) {
        if (slots[i].valid) t1_cache_slot_clear(&slots[i]);
    }
    free(slots);
}

static void t1_tls_init_key(void) { pthread_key_create(&g_t1_tls_key, t1_tls_dtor); }

static t1_cache_slot *t1_tls_slots(void) {
    pthread_once(&g_t1_tls_once, t1_tls_init_key);
    t1_cache_slot *slots = (t1_cache_slot *)pthread_getspecific(g_t1_tls_key);
    if (!slots) {
        slots = (t1_cache_slot *)calloc(T1_CACHE_SLOTS, sizeof(t1_cache_slot));
        if (slots) pthread_setspecific(g_t1_tls_key, slots);
    }
    return slots;
}

static void __attribute__((destructor)) t1_cache_main_cleanup(void) {
    pthread_once(&g_t1_tls_once, t1_tls_init_key);
    t1_cache_slot *slots = (t1_cache_slot *)pthread_getspecific(g_t1_tls_key);
    if (slots) {
        pthread_setspecific(g_t1_tls_key, NULL);
        t1_tls_dtor(slots);
    }
}

/* The numbers of the array that follows `key`, up to `most` */
static int t1_numbers(const uint8_t *p, size_t len, const char *key, double *out, int most) {
    const uint8_t *const end = p + len, *q = (const uint8_t *)memmem(p, len, key, strlen(key));
    if (!q) return 0;
    while (q < end && *q != '[' && *q != '{') q++;
    int n = 0;
    for (q += q < end; n < most; n++) {
        while (q < end && *q <= ' ') q++;
        const uint8_t *const after = pgb_fast_parse_double(q, end, &out[n]);
        if (after == q) break;
        q = after;
    }
    return n;
}

static bool t1_parse_into(pgb_doc *doc, const pgb_obj *ff_stm, const uint8_t *t1, size_t t1_len,
                          t1_cache_slot *out) {
    size_t pfb_len = 0;
    uint8_t *pfb = t1_strip_pfb(t1, t1_len, &pfb_len);
    if (pfb) { t1 = pfb; t1_len = pfb_len; }
    if (t1_len < 16) { free(pfb); return false; }

    /* Trust the "eexec" operator over /Length1, which many producers get wrong */
    size_t eexec_off = 0, eexec_len = 0;
    const uint8_t *ee = (const uint8_t *)memmem(t1, t1_len, "eexec", 5);
    if (ee) {
        const uint8_t *q = ee + 5;
        while (q < t1 + t1_len && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
        eexec_off = (size_t)(q - t1);
    } else {
        int64_t l1 = 0;
        if (!pfb) pgb_obj_as_int(pgb_dict_val(doc, ff_stm, "Length1"), &l1);
        if (l1 <= 0 || (uint64_t)l1 >= t1_len) { free(pfb); return false; }
        eexec_off = (size_t)l1;
    }
    eexec_len = t1_len - eexec_off;
    if (eexec_len <= 4 || eexec_off >= t1_len) { free(pfb); return false; }

    const uint8_t *esrc = t1 + eexec_off;
    size_t elen = eexec_len;
    bool is_hex = true;
    int hcnt = 0;
    for (size_t i = 0; i < elen && hcnt < 8; i++) {
        uint8_t ch = esrc[i];
        if (ch <= ' ') continue;
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F'))) {
            is_hex = false; break;
        }
        hcnt++;
    }
    uint8_t *bin_tmp = NULL;
    if (is_hex && hcnt >= 8) {
        bin_tmp = (uint8_t *)malloc(elen / 2u + 4u);
        if (!bin_tmp) { free(pfb); return false; }
        size_t bo = 0; int hi = -1;
        for (size_t i = 0; i < elen; i++) {
            uint8_t ch = esrc[i];
            int hv = (ch >= '0' && ch <= '9') ? (ch - '0') :
                     (ch >= 'a' && ch <= 'f') ? (ch - 'a' + 10) :
                     (ch >= 'A' && ch <= 'F') ? (ch - 'A' + 10) : -1;
            if (hv < 0) continue;
            if (hi < 0) hi = hv;
            else { bin_tmp[bo++] = (uint8_t)((hi << 4) | hv); hi = -1; }
        }
        esrc = bin_tmp; elen = bo;
    }
    if (elen <= 4) { free(bin_tmp); free(pfb); return false; }

    uint8_t *priv = (uint8_t *)malloc(elen + 1u);
    if (!priv) { free(bin_tmp); free(pfb); return false; }
    t1_decrypt(esrc, elen, 55665u, priv);
    free(bin_tmp);
    priv[elen] = 0;
    const uint8_t *pbuf = priv + 4;
    size_t plen = elen - 4;

    int len_iv = 4;
    const uint8_t *liv = (const uint8_t *)memmem(pbuf, plen, "/lenIV", 6);
    if (liv) {
        const uint8_t *q = liv + 6;
        while (q < pbuf + plen && *q <= ' ') q++;
        if (q < pbuf + plen) len_iv = atoi((const char *)q);
    }

    const uint8_t *cs_pos = (const uint8_t *)memmem(pbuf, plen, "/CharStrings", 12);
    if (!cs_pos) { free(priv); free(pfb); return false; }

    pgb_mat fm = { 0.001, 0.0, 0.0, 0.001, 0.0, 0.0 };
    double vals[6];
    if (t1_numbers(t1, eexec_off, "/FontMatrix", vals, 6) == 6) fm = (pgb_mat){ vals[0], vals[1], vals[2], vals[3], vals[4], vals[5] };
    out->n_master = t1_numbers(t1, eexec_off, "/WeightVector", out->weight, 16);

    int n_subrs = 0;
    t1_subr *subrs = t1_parse_subrs(pbuf, pbuf + plen, &n_subrs);
    t1_glyph *glyphs = NULL;
    size_t nglyphs = 0, gcap = 0;
    const uint8_t *p = cs_pos + 12;
    const uint8_t *pend = pbuf + plen;
    while (p < pend) {
        if (*p++ != '/') continue;
        char gname[64]; size_t nl = 0;
        while (p < pend && *p > ' ' && *p != '/') {
            if (nl + 1 < sizeof(gname)) gname[nl++] = (char)*p;
            p++;
        }
        gname[nl] = '\0';
        const uint8_t *data; size_t blen;
        const uint8_t *q = t1_read_binary(p, pend, &data, &blen);
        if (!q || blen == 0) continue;
        if (nglyphs >= gcap) {
            gcap = gcap ? gcap * 2u : 32u;
            t1_glyph *ng = (t1_glyph *)realloc(glyphs, gcap * sizeof(t1_glyph));
            if (!ng) break;
            glyphs = ng;
        }
        memcpy(glyphs[nglyphs].name, gname, nl + 1u);
        glyphs[nglyphs].data = data;
        glyphs[nglyphs].len = blen;
        nglyphs++;
        p = q;
    }

    if (nglyphs == 0) { free(glyphs); free(subrs); free(priv); free(pfb); return false; }
    t1_builtin_enc *benc = t1_parse_encoding(t1, eexec_off);
    free(pfb);

    out->priv = priv;
    out->len_iv = len_iv;
    out->fm = fm;
    out->subrs = subrs;
    out->n_subrs = n_subrs;
    out->glyphs = glyphs;
    out->nglyphs = nglyphs;
    out->benc = benc;
    return true;
}

static t1_cache_slot *t1_cache_get(pgb_doc *doc, const pgb_obj *ff_stm, const uint8_t *t1, size_t t1_len) {
    if (!doc || !ff_stm || ff_stm->type != PGB_OBJ_STREAM || ff_stm->u.stm.obj_num <= 0) return NULL;
    int onum = ff_stm->u.stm.obj_num;
    t1_cache_slot *slots = t1_tls_slots();
    if (!slots) return NULL;
    int free_i = -1, lru_i = 0;
    uint64_t lru_t = UINT64_MAX;
    for (int i = 0; i < T1_CACHE_SLOTS; i++) {
        t1_cache_slot *s = &slots[i];
        if (s->valid && s->doc_uid == doc->uid && s->stm_obj_num == onum) {
            s->stamp = ++g_t1_cache_clock;
            return s;
        }
        if (!s->valid && free_i < 0) free_i = i;
        if (s->stamp < lru_t) { lru_t = s->stamp; lru_i = i; }
    }
    t1_cache_slot *slot = &slots[free_i >= 0 ? free_i : lru_i];
    t1_cache_slot_clear(slot);
    if (!t1_parse_into(doc, ff_stm, t1, t1_len, slot)) return NULL;
    slot->doc_uid = doc->uid;
    slot->stm_obj_num = onum;
    slot->valid = true;
    slot->stamp = ++g_t1_cache_clock;
    return slot;
}

static const pgb_path *t1_cache_get_glyph(t1_cache_slot *slot, size_t gidx, pgb_path *fallback,
                                          double *out_wx, int *out_sign) {
    if (gidx < 4096u && gidx < slot->nglyphs) {
        if (!slot->gpaths && slot->nglyphs <= 4096u) {
            slot->gpaths = (pgb_path *)calloc(slot->nglyphs, sizeof(pgb_path));
            slot->gwx = (double *)calloc(slot->nglyphs, sizeof(double));
            slot->gdone = (uint8_t *)calloc(slot->nglyphs, 1);
            slot->gsign = (int8_t *)calloc(slot->nglyphs, sizeof(int8_t));
            if (slot->gpaths && slot->gwx && slot->gdone && slot->gsign) slot->gcap = slot->nglyphs;
            else {
                free(slot->gpaths); free(slot->gwx); free(slot->gdone); free(slot->gsign);
                slot->gpaths = NULL; slot->gwx = NULL; slot->gdone = NULL; slot->gsign = NULL;
            }
        }
        if (slot->gdone && gidx < slot->gcap) {
            if (!slot->gdone[gidx]) {
                pgb_path_init(&slot->gpaths[gidx]);
                slot->gpaths[gidx].raw_overflow = slot->gpaths[gidx].keep_curves = true;
                t1_cs_ctx ctx;
                memset(&ctx, 0, sizeof(ctx));
                ctx.len_iv = slot->len_iv;
                ctx.path = &slot->gpaths[gidx];
                ctx.subrs = slot->subrs;
                ctx.n_subrs = slot->n_subrs;
                ctx.glyphs = slot->glyphs;
                ctx.nglyphs = slot->nglyphs;
                ctx.weight = slot->weight;
                ctx.n_master = slot->n_master;
                t1_cs_exec(&ctx, slot->glyphs[gidx].data, slot->glyphs[gidx].len, 0);
                pgb_path_take_shape(&slot->gpaths[gidx]);
                slot->gwx[gidx] = ctx.wx;
                slot->gsign[gidx] = (int8_t)pgb_path_simple_sign(&slot->gpaths[gidx]);
                slot->gdone[gidx] = 1;
            }
            *out_wx = slot->gwx[gidx];
            *out_sign = (int)slot->gsign[gidx];
            return &slot->gpaths[gidx];
        }
    }
    pgb_path_reset(fallback);
    t1_cs_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.len_iv = slot->len_iv;
    ctx.path = fallback;
    ctx.subrs = slot->subrs;
    ctx.n_subrs = slot->n_subrs;
    ctx.glyphs = slot->glyphs;
    ctx.nglyphs = slot->nglyphs;
    ctx.weight = slot->weight;
    ctx.n_master = slot->n_master;
    t1_cs_exec(&ctx, slot->glyphs[gidx].data, slot->glyphs[gidx].len, 0);
    pgb_path_ensure_flat(fallback);
    *out_wx = ctx.wx;
    *out_sign = 0;
    return fallback;
}

static bool render_type1_text(pgb_doc *doc, const pgb_obj *font_dict, const pgb_obj *ff_stm,
                              const uint8_t *t1, size_t t1_len,
                              const glyph_run_item *items, /* of a composite font: glyph numbers and advances, `len` of them */
                              const uint8_t *str, size_t len,
                              double font_size, double tc, double tw, double tz, double trise,
                              pgb_mat tm, pgb_mat ctm, pgb_surface *surf,
                              float r, float g, float b, float alpha,
                              pgb_blend_mode bm, const uint8_t *smask,
                              int render_mode, pgb_path *clip_out,
                              double *out_adv_x, double *out_adv_y, int nthreads) {
    tj_cursor tj = tj_begin();
    t1_cache_slot local;
    memset(&local, 0, sizeof(local));
    t1_cache_slot *slot = t1_cache_get(doc, ff_stm, t1, t1_len);
    bool owned_local = false;
    if (!slot) {
        if (!t1_parse_into(doc, ff_stm, t1, t1_len, &local)) return false;
        slot = &local;
        owned_local = true;
    }

    pgb_obj *enc_raw = pgb_dict_get(font_dict, "Encoding");
    double th = tz * 0.01;
    pgb_mat t2d = pgb_mat_mul(tm, ctm);
    double pen_x = 0.0, pen_y = 0.0;
    pgb_path dev_path, fallback_path;
    pgb_path_init(&dev_path);
    pgb_path_init(&fallback_path);
    dev_path.px_tol = GLYPH_PX_TOL;
    if (!clip_out) dev_path.raw_overflow = true;
    double fm_det = slot->fm.a * slot->fm.d - slot->fm.b * slot->fm.c;
    bool apart = (!owned_local && render_mode != 3 && len > 0 && fabs(fm_det) > 1e-18);
    int line_sign = 0;
    size_t prev_sub = 0;
    float reach_prev = -1e30f, reach = -1e30f;
    const double ul = hypot(t2d.a, t2d.b);
    const float ux = ul > 0.0 ? (float)(t2d.a / ul) : 1.0f, uy = ul > 0.0 ? (float)(t2d.b / ul) : 0.0f;
    const int8_t t1_dsign = (int8_t)(mat_det_sign(slot->fm) *
                                     mat_det_sign((pgb_mat){ font_size * th, 0.0, 0.0, font_size, 0.0, 0.0 }) *
                                     mat_det_sign(t2d));
    uint32_t piece_id = 1u;

    const bool kept = !owned_local && !items && pgb_obj_is_kept(doc, font_dict);
    if (!owned_local && !kept && !items) slot->last_fdict = NULL;
    if (kept && slot->last_fdict != font_dict) {
        slot->last_fdict = font_dict;
        for (int k = 0; k < 256; k++) slot->code_gidx[k] = -1;
        memset(slot->pdf_w_ok, 0, sizeof(slot->pdf_w_ok));
    }

    for (size_t i = 0; i < len; i++) {
        int32_t gidx = -2;
        if (items) {
            if (items[i].gid < slot->nglyphs) gidx = (int32_t)items[i].gid;
        } else {
            uint8_t code = str[i];
            if (kept && slot->code_gidx[code] != -1) {
                gidx = slot->code_gidx[code];
            } else {
                char gname[64];
                const char *gn = lookup_encoding_name_base(doc, enc_raw, code, NULL, gname, sizeof(gname));
                if (!gn) gn = slot->benc ? slot->benc->name[code] : k_enc_standard[code];
                const t1_glyph *found = t1_find_glyph(slot->glyphs, slot->nglyphs, gn);
                if (!found && gn && strcmp(gn, "space") != 0) found = t1_find_glyph(slot->glyphs, slot->nglyphs, ".notdef");
                gidx = found ? (int32_t)(found - slot->glyphs) : -2;
                if (kept) slot->code_gidx[code] = gidx;
            }
        }
        double gw_cs = 0.0;
        if (gidx >= 0) {
            const pgb_path *gp = NULL;
            int gsign = 0;
            if (!owned_local) {
                gp = t1_cache_get_glyph(slot, (size_t)gidx, &fallback_path, &gw_cs, &gsign);
            } else {
                pgb_path_reset(&fallback_path);
                t1_cs_ctx ctx;
                memset(&ctx, 0, sizeof(ctx));
                ctx.len_iv = slot->len_iv;
                ctx.path = &fallback_path;
                ctx.subrs = slot->subrs;
                ctx.n_subrs = slot->n_subrs;
                ctx.glyphs = slot->glyphs;
                ctx.nglyphs = slot->nglyphs;
                ctx.weight = slot->weight;
                ctx.n_master = slot->n_master;
                t1_cs_exec(&ctx, slot->glyphs[gidx].data, slot->glyphs[gidx].len, 0);
                gw_cs = ctx.wx;
                if (render_mode != 3) pgb_path_ensure_flat(&fallback_path);
                gp = &fallback_path;
            }
            if (render_mode != 3 && gp && gp->subs_len > 0) {
                const size_t first_sub = dev_path.subs_len;
                pgb_mat sc = { font_size * th, 0.0, 0.0, font_size, pen_x + (items ? items[i].off_x : 0.0),
                               pen_y + (items ? items[i].off_y : 0.0) + trise };
                pgb_mat g2d = pgb_mat_mul(pgb_mat_mul(slot->fm, sc), t2d);
                append_glyph(&dev_path, gp, g2d, render_mode == 0);
                if (dev_path.subs_len > first_sub) {
                    mark_glyph_piece(&dev_path, first_sub, &piece_id, (int8_t)(gsign * t1_dsign));
                    if (apart) {
                        if (items && items[i].vertical) {
                            apart = false;
                        } else {
                            int sign = gsign;
                            if (line_sign == 0) line_sign = sign;
                            apart = sign != 0 && sign == line_sign &&
                                    pgb_path_piece_apart(&dev_path, prev_sub, first_sub, ux, uy, &reach_prev, &reach);
                            prev_sub = first_sub;
                        }
                    }
                }
            }
        }
        if (items) {
            pen_x += items[i].adv_x;
            pen_y += items[i].adv_y;
            continue;
        }
        uint8_t code = str[i];
        double gw = (gw_cs > 0.0 ? gw_cs : 600.0) * slot->fm.a, pdf_w = 0.0;
        bool have_w = false;
        if (kept) {
            if (slot->pdf_w_ok[code] == 0) {
                if (lookup_pdf_width_opt(doc, font_dict, code, &pdf_w)) {
                    slot->pdf_w[code] = pdf_w;
                    slot->pdf_w_ok[code] = 1;
                } else {
                    slot->pdf_w_ok[code] = 2;
                }
            }
            if (slot->pdf_w_ok[code] == 1) { pdf_w = slot->pdf_w[code]; have_w = true; }
        } else {
            have_w = lookup_pdf_width_opt(doc, font_dict, code, &pdf_w);
        }
        if (have_w) gw = pdf_w * 0.001;
        pen_x += ((gw + tj_take(&tj, i + 1u)) * font_size + tc + (code == 0x20 ? tw : 0.0)) * th;
    }
    pgb_path_free(&fallback_path);
    if (out_adv_x) *out_adv_x = pen_x;
    if (out_adv_y) *out_adv_y = pen_y;

    if (dev_path.subs_len > 0) {
        dev_path.simple = apart;
        double dev_h = fabs(font_size) * pgb_mat_scale(t2d);
        emit_dev_glyph_path(&dev_path, surf, r, g, b, alpha, bm, smask,
                            render_mode, clip_out, dev_h * 0.04, nthreads);
    }
    pgb_path_free(&dev_path);
    if (owned_local) t1_cache_slot_clear(&local);
    return true;
}

/* ============================================================================
 * 5. Type 0 CMap Stream Parser & CID Width/Vertical Metric Lookups
 *    (ISO 32000-1 §9.7.4 / §9.7.5 — bounded safely against cmap_enorme!)
 * ============================================================================ */
typedef struct pgb_cs_range {
    uint8_t lo[4], hi[4];
    uint8_t nbytes;
} pgb_cs_range;

typedef struct pgb_cid_range {
    uint32_t lo, hi;
    uint32_t start_cid;
    uint8_t nbytes;          /* | CMAP_NOTDEF: all of them show start_cid, if nothing else is said of them */
} pgb_cid_range;
enum { CMAP_NOTDEF = 0x80 };

/* Character sets of the predefined CMaps, in the order of pgb_cjk_unicode */
enum { CJK_NONE, CJK_SJIS, CJK_GBK, CJK_BIG5, CJK_UHC, CJK_EUC_JP, CJK_JIS };

typedef struct pgb_cmap {
    bool is_identity;
    int charset; /* CJK_*: codes come out as Unicode */
    bool rest_identity; /* what the ranges do not say is as in Identity-H */
    int wmode; /* 0 = horizontal, 1 = vertical */
    pgb_cs_range cs[256];
    int n_cs;
    pgb_cid_range *ranges;
    size_t n_ranges, cap_ranges;
    bool in_order;          /* the ranges, and no two have the same code */
    bool has_wmode;
    const pgb_predef *base; /* or NULL: where the codes that are not in the ranges are */
} pgb_cmap;

static void cmap_free(pgb_cmap *cm) {
    free(cm->ranges);
    memset(cm, 0, sizeof(*cm));
}

static void cmap_add_range(pgb_cmap *cm, uint32_t lo, uint32_t hi, uint32_t start_cid, uint8_t nbytes) {
    if (cm->n_ranges >= 65536u || lo > hi || (nbytes & ~CMAP_NOTDEF) < 1 || (nbytes & ~CMAP_NOTDEF) > 4) return;
    if (cm->n_ranges >= cm->cap_ranges) {
        size_t ncap = cm->cap_ranges ? cm->cap_ranges * 2u : 64u;
        if (ncap > 65536u) ncap = 65536u;
        pgb_cid_range *nr = (pgb_cid_range *)realloc(cm->ranges, ncap * sizeof(pgb_cid_range));
        if (!nr) return;
        cm->ranges = nr;
        cm->cap_ranges = ncap;
    }
    cm->ranges[cm->n_ranges++] = (pgb_cid_range){ lo, hi, start_cid, nbytes };
}

static const uint8_t *cmap_skip_ws(const uint8_t *p, const uint8_t *end) {
    while (p < end) {
        if (*p == '%') {
            while (p < end && *p != '\n' && *p != '\r') p++;
        } else if (*p <= ' ') {
            p++;
        } else {
            break;
        }
    }
    return p;
}

static bool cmap_read_hex(const uint8_t **pp, const uint8_t *end,
                          uint32_t *val_out, uint8_t bytes_out[4], uint8_t *nb_out) {
    const uint8_t *p = cmap_skip_ws(*pp, end);
    if (p >= end || *p != '<') return false;
    if (p + 1 < end && p[1] == '<') return false; /* dict start, not hex string */
    p++;
    uint8_t nibs[8];
    int nn = 0;
    while (p < end && *p != '>') {
        uint8_t ch = *p++;
        int hv = (ch >= '0' && ch <= '9') ? (ch - '0') :
                 (ch >= 'a' && ch <= 'f') ? (ch - 'a' + 10) :
                 (ch >= 'A' && ch <= 'F') ? (ch - 'A' + 10) : -1;
        if (hv >= 0 && nn < 8) nibs[nn++] = (uint8_t)hv;
    }
    if (p < end && *p == '>') p++;
    *pp = p;
    if (nn == 0) return false;
    if (nn & 1) { if (nn < 8) nibs[nn++] = 0; }
    uint8_t nb = (uint8_t)(nn / 2);
    if (nb < 1 || nb > 4) return false;
    uint32_t v = 0;
    for (uint8_t i = 0; i < nb; i++) {
        uint8_t b = (uint8_t)((nibs[i * 2] << 4) | nibs[i * 2 + 1]);
        if (bytes_out) bytes_out[i] = b;
        v = (v << 8) | b;
    }
    if (val_out) *val_out = v;
    if (nb_out) *nb_out = nb;
    return true;
}

/* First Unicode character of a UTF-16BE hex string of any length. */
static bool cmap_read_utf16(const uint8_t **pp, const uint8_t *end, uint32_t *uni) {
    const uint8_t *p = cmap_skip_ws(*pp, end);
    if (p >= end || *p != '<' || (p + 1 < end && p[1] == '<')) return false;
    uint32_t u[2] = {0, 0};
    int nn = 0;
    for (p++; p < end && *p != '>'; p++) {
        uint8_t ch = *p;
        int hv = (ch >= '0' && ch <= '9') ? (ch - '0') :
                 (ch >= 'a' && ch <= 'f') ? (ch - 'a' + 10) :
                 (ch >= 'A' && ch <= 'F') ? (ch - 'A' + 10) : -1;
        if (hv < 0) continue;
        if (nn < 8) u[nn / 4] = (u[nn / 4] << 4) | (uint32_t)hv;
        nn++;
    }
    *pp = p < end ? p + 1 : p;
    bool pair = nn >= 8 && u[0] >= 0xD800u && u[0] < 0xDC00u && u[1] >= 0xDC00u && u[1] < 0xE000u;
    *uni = pair ? 0x10000u + ((u[0] - 0xD800u) << 10) + (u[1] - 0xDC00u) : u[0];
    return true;
}

static int cid_range_cmp(const void *a, const void *b) {
    const pgb_cid_range *const x = (const pgb_cid_range *)a, *const y = (const pgb_cid_range *)b;
    if (x->nbytes != y->nbytes) return x->nbytes < y->nbytes ? -1 : 1;
    return x->lo < y->lo ? -1 : x->lo > y->lo;
}
/* Once read. Those that overlap stay as they came: the first one counts */
static void cmap_put_in_order(pgb_cmap *cm) {
    if (cm->n_ranges < 8) return;
    pgb_cid_range *const by = (pgb_cid_range *)malloc(cm->n_ranges * sizeof(*by));
    if (!by) return;
    memcpy(by, cm->ranges, cm->n_ranges * sizeof(*by));
    qsort(by, cm->n_ranges, sizeof(*by), cid_range_cmp);
    bool apart = true;
    for (size_t i = 1; i < cm->n_ranges && apart; i++) apart = by[i].nbytes != by[i - 1].nbytes || by[i].lo > by[i - 1].hi;
    if (!apart) {
        free(by);
        return;
    }
    free(cm->ranges);
    cm->ranges = by;
    cm->cap_ranges = cm->n_ranges;
    cm->in_order = true;
}

static const pgb_cid_range *cmap_range(const pgb_cmap *cm, uint32_t code, uint8_t nb) {
    if (cm->in_order) {
        size_t a = 0, b = cm->n_ranges;
        while (a < b) {
            const size_t m = (a + b) / 2;
            const pgb_cid_range *const r = &cm->ranges[m];
            if (r->nbytes < nb || (r->nbytes == nb && r->hi < code)) a = m + 1;
            else b = m;
        }
        return a < cm->n_ranges && cm->ranges[a].nbytes == nb && cm->ranges[a].lo <= code ? &cm->ranges[a] : NULL;
    }
    for (size_t i = 0; i < cm->n_ranges; i++) {
        const pgb_cid_range *r = &cm->ranges[i];
        if (r->nbytes == nb && code >= r->lo && code <= r->hi) return r;
    }
    return NULL;
}

static uint32_t cmap_find(const pgb_cmap *cm, uint32_t code, uint8_t nb) {
    const pgb_cid_range *const r = cmap_range(cm, code, nb);
    return r ? r->start_cid + (code - r->lo) : cm->base ? pgb_predef_cid(cm->base, code, nb) : cm->rest_identity && nb == 2 ? code : 0;
}

/* What is shown for a code without a CID (ISO 32000-1 9.7.6.3). 0: the .notdef of the font.
 * The predefined maps give the space to the control codes */
static uint32_t cmap_notdef(const pgb_cmap *cm, uint32_t code, uint8_t nb) {
    const pgb_cid_range *const r = cmap_range(cm, code, nb | CMAP_NOTDEF);
    return r ? r->start_cid : cm->base && code < 0x20u ? pgb_predef_cid(cm->base, 0x20u, nb) : 0;
}

/* What it does not say is as in that one */
static void cmap_start_from(pgb_cmap *cm, const pgb_predef *base) {
    if (!base || cm->base) return;
    const pgb_cmap_entry *const e = pgb_predef_entry(base);
    cm->base = base;
    if (!cm->has_wmode) cm->wmode = e->wmode;
    for (int i = 0; i < e->n_space && cm->n_cs < 256; i++) {
        pgb_cs_range *const r = &cm->cs[cm->n_cs++];
        memcpy(r->lo, e->space[i].lo, 4);
        memcpy(r->hi, e->space[i].hi, 4);
        r->nbytes = e->space[i].n;
    }
}

static void cmap_start_from_named(pgb_cmap *cm, const char *name) {
    if (strcmp(name, "Identity-H") != 0 && strcmp(name, "Identity-V") != 0) { cmap_start_from(cm, pgb_predef_cmap(name)); return; }
    if (cm->base || cm->rest_identity) return;
    cm->rest_identity = true;
    if (!cm->has_wmode) cm->wmode = name[9] == 'V';
    if (cm->n_cs < 256) cm->cs[cm->n_cs++] = (pgb_cs_range){ .hi = { 0xFF, 0xFF }, .nbytes = 2 };
}

static bool cmap_read_uint(const uint8_t **pp, const uint8_t *end, uint32_t *val_out) {
    const uint8_t *p = cmap_skip_ws(*pp, end);
    if (p >= end || *p < '0' || *p > '9') return false;
    uint64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        if (v < 0xFFFFFFFFULL) v = v * 10u + (uint64_t)(*p - '0');
        p++;
    }
    *pp = p;
    *val_out = (uint32_t)v;
    return true;
}

static void cmap_parse_stream(pgb_cmap *cm, const uint8_t *data, size_t len) {
    /* Hard safety cap against hostile cmap_enorme streams */
    const size_t max_scan = 2u * 1024u * 1024u;
    if (len > max_scan) len = max_scan;
    const uint8_t *p = data;
    const uint8_t *end = data + len;
    char named[64] = ""; /* the last name */

    while (p < end) {
        p = cmap_skip_ws(p, end);
        if (p >= end) break;
        if (*p == '/') {
            p++;
            const uint8_t *ns = p;
            while (p < end && *p > ' ' && *p != '/' && *p != '<' && *p != '>' && *p != '[' && *p != ']') p++;
            size_t nlen = (size_t)(p - ns);
            snprintf(named, sizeof(named), "%.*s", (int)PGB_MIN(nlen, sizeof(named) - 1u), (const char *)ns);
            if (nlen == 5 && memcmp(ns, "WMode", 5) == 0) {
                uint32_t wm = 0;
                if (cmap_read_uint(&p, end, &wm) && !cm->has_wmode) {
                    cm->wmode = (wm == 1u) ? 1 : 0;
                    cm->has_wmode = true;
                }
            }
            continue;
        }
        if (*p == '<' || *p == '>' || *p == '[' || *p == ']' || *p == '(') {
            p++;
            continue;
        }
        const uint8_t *ts = p;
        while (p < end && *p > ' ' && *p != '/' && *p != '<' && *p != '>' && *p != '[' && *p != ']') p++;
        size_t tlen = (size_t)(p - ts);

        if (tlen == 7 && memcmp(ts, "usecmap", 7) == 0) {
            cmap_start_from_named(cm, named);
        } else if (tlen == 19 && memcmp(ts, "begincodespacerange", 19) == 0) {
            while (p < end) {
                const uint8_t *q = cmap_skip_ws(p, end);
                if (q >= end || *q != '<') break;
                uint8_t lo_b[4] = {0}, hi_b[4] = {0};
                uint8_t nb1 = 0, nb2 = 0;
                if (!cmap_read_hex(&p, end, NULL, lo_b, &nb1)) break;
                if (!cmap_read_hex(&p, end, NULL, hi_b, &nb2)) break;
                if (nb1 == nb2 && cm->n_cs < 256) {
                    pgb_cs_range r;
                    memcpy(r.lo, lo_b, 4);
                    memcpy(r.hi, hi_b, 4);
                    r.nbytes = nb1;
                    cm->cs[cm->n_cs++] = r;
                }
            }
        } else if ((tlen == 12 && memcmp(ts, "begincidchar", 12) == 0) || (tlen == 15 && memcmp(ts, "beginnotdefchar", 15) == 0)) {
            const uint8_t kind = tlen == 15 ? CMAP_NOTDEF : 0;
            while (p < end && cm->n_ranges < 65536u) {
                const uint8_t *q = cmap_skip_ws(p, end);
                if (q >= end || *q != '<') break;
                uint32_t code = 0, cid = 0;
                uint8_t nb = 0;
                if (!cmap_read_hex(&p, end, &code, NULL, &nb)) break;
                if (!cmap_read_uint(&p, end, &cid)) break;
                cmap_add_range(cm, code, code, cid, nb | kind);
            }
        } else if ((tlen == 13 && memcmp(ts, "begincidrange", 13) == 0) || (tlen == 16 && memcmp(ts, "beginnotdefrange", 16) == 0)) {
            const uint8_t kind = tlen == 16 ? CMAP_NOTDEF : 0;
            while (p < end && cm->n_ranges < 65536u) {
                const uint8_t *q = cmap_skip_ws(p, end);
                if (q >= end || *q != '<') break;
                uint32_t lo = 0, hi = 0, start_cid = 0;
                uint8_t nb1 = 0, nb2 = 0;
                if (!cmap_read_hex(&p, end, &lo, NULL, &nb1)) break;
                if (!cmap_read_hex(&p, end, &hi, NULL, &nb2)) break;
                if (!cmap_read_uint(&p, end, &start_cid)) break;
                if (nb1 == nb2) cmap_add_range(cm, lo, hi, start_cid, nb1 | kind);
            }
        } else if (tlen == 11 && memcmp(ts, "beginbfchar", 11) == 0) {
            /* ToUnicode: destinations are UTF-16BE strings, only the first character matters here */
            while (p < end && cm->n_ranges < 65536u) {
                uint32_t code = 0, uni = 0;
                uint8_t nb = 0;
                if (!cmap_read_hex(&p, end, &code, NULL, &nb) || !cmap_read_utf16(&p, end, &uni)) break;
                cmap_add_range(cm, code, code, uni, nb);
            }
        } else if (tlen == 12 && memcmp(ts, "beginbfrange", 12) == 0) {
            while (p < end && cm->n_ranges < 65536u) {
                uint32_t lo = 0, hi = 0, uni = 0;
                uint8_t nb1 = 0, nb2 = 0;
                if (!cmap_read_hex(&p, end, &lo, NULL, &nb1) || !cmap_read_hex(&p, end, &hi, NULL, &nb2)) break;
                p = cmap_skip_ws(p, end);
                if (p < end && *p == '[') {
                    p++;
                    for (uint32_t c = lo; cmap_read_utf16(&p, end, &uni); c++) {
                        if (c <= hi) cmap_add_range(cm, c, c, uni, nb1);
                    }
                    p = cmap_skip_ws(p, end);
                    if (p < end && *p == ']') p++;
                } else {
                    if (!cmap_read_utf16(&p, end, &uni)) break;
                    if (nb1 == nb2) cmap_add_range(cm, lo, hi, uni, nb1);
                }
            }
        }
    }
}

static int cjk_charset(const char *cmap) {
    static const struct { const char *part; int set; } k[] = {
        { "RKSJ", CJK_SJIS }, { "GB", CJK_GBK }, { "B5", CJK_BIG5 }, { "KSC", CJK_UHC },
    };
    if (strncmp(cmap, "Uni", 3) == 0 || strncmp(cmap, "Identity", 8) == 0) return CJK_NONE;
    if (strcmp(cmap, "EUC-H") == 0 || strcmp(cmap, "EUC-V") == 0) return CJK_EUC_JP;
    if (strcmp(cmap, "H") == 0 || strcmp(cmap, "V") == 0) return CJK_JIS;
    for (size_t i = 0; i < sizeof(k) / sizeof(k[0]); i++) if (strstr(cmap, k[i].part)) return k[i].set;
    return CJK_NONE;
}

/* CID of the space, which printable ASCII follows: 1 for the proportional letters, more for the half width ones */
static uint32_t cjk_ascii_cid(const char *cmap) {
    static const struct { const char *start; uint32_t cid; } k[] = {
        { "90ms-RKSJ", 231 }, { "Add-RKSJ", 231 }, { "Ext-RKSJ", 231 }, { "EUC-", 231 }, { "UniJIS-UCS2-HW", 231 },
        { "GBK-EUC", 814 }, { "GB-EUC", 814 }, { "GBT-EUC", 814 }, { "ETen-B5", 13648 }, { "KSC-EUC", 8094 },
        { "KSCms-UHC-HW", 8094 },
    };
    for (size_t i = 0; i < sizeof(k) / sizeof(k[0]); i++) if (strncmp(cmap, k[i].start, strlen(k[i].start)) == 0) return k[i].cid;
    return 1;
}

/* One character of a multibyte string. Returns the bytes it takes */
static int cjk_next(int set, const uint8_t *s, size_t n, uint32_t *uni) {
    uint32_t a = s[0], b = n > 1 ? s[1] : 0;
    *uni = a < 0x80 ? a : 0;
    if (set == CJK_JIS) {
        a |= 0x80;
        b |= 0x80;
        set = CJK_EUC_JP;
    }
    if (a <= 0x80 || (set == CJK_SJIS && a >= 0xA0 && a <= 0xDF)) {
        if (a > 0xA0) *uni = 0xFF61u + (a - 0xA1u); /* half width katakana */
        return 1;
    }
    if (n < 2) return 1;
    if (set == CJK_EUC_JP) {
        if (a == 0x8E) {
            *uni = b > 0xA0 && b < 0xE0 ? 0xFF61u + (b - 0xA1u) : 0;
            return 2;
        }
        if (a < 0xA1 || b < 0xA1) return 2;
        uint32_t row = a - 0xA1u, col = b - 0xA1u; /* the same 94x94 square, laid out as in Shift-JIS */
        a = row / 2u + (row < 62u ? 0x81u : 0xC1u);
        b = row & 1u ? col + 0x9Fu : col + 0x40u + (col >= 63u);
        set = CJK_SJIS;
    }
    if (a <= 0xFE && b >= 0x40 && b <= 0xFE) *uni = pgb_cjk_unicode[set - 1][(a - 0x81u) * 191u + (b - 0x40u)];
    return 2;
}

static bool cmap_decode_next(const pgb_cmap *cm, const uint8_t *str, size_t len, size_t *pos,
                             uint32_t *out_cid, uint8_t *out_nbytes, uint32_t *out_code) {
    if (*pos >= len) return false;
    if (cm->charset && !cm->base) {
        *out_nbytes = (uint8_t)cjk_next(cm->charset, str + *pos, len - *pos, out_code);
        *pos += *out_nbytes;
        *out_cid = *out_code;
        return true;
    }
    if (cm->is_identity) {
        if (*pos + 2u > len) { *pos = len; return false; }
        uint32_t code = ((uint32_t)str[*pos] << 8) | (uint32_t)str[*pos + 1];
        *pos += 2u;
        *out_cid = code;
        *out_nbytes = 2;
        *out_code = code;
        return true;
    }

    /* ISO 32000-1 §9.7.6.2: byte-wise codespace range match, shortest nbytes first */
    uint8_t matched_nb = 0;
    for (uint8_t nb = 1; nb <= 4 && matched_nb == 0; nb++) {
        if (*pos + nb > len) break;
        for (int i = 0; i < cm->n_cs; i++) {
            if (cm->cs[i].nbytes != nb) continue;
            bool ok = true;
            for (uint8_t k = 0; k < nb; k++) {
                uint8_t b = str[*pos + k];
                if (b < cm->cs[i].lo[k] || b > cm->cs[i].hi[k]) { ok = false; break; }
            }
            if (ok) { matched_nb = nb; break; }
        }
    }

    if (matched_nb == 0) {
        /* No range has this code: skip as many bytes as the range that most of the first bytes fit, or the shortest of those
         * alike, and show .notdef (ISO 32000-1 9.7.6.3) */
        size_t skip = 2, most = 0;
        for (int i = 0; i < cm->n_cs; i++) {
            const pgb_cs_range *const c = &cm->cs[i];
            size_t k = 0;
            while (k < c->nbytes && *pos + k < len && str[*pos + k] >= c->lo[k] && str[*pos + k] <= c->hi[k]) k++;
            if (i > 0 && (k < most || (k == most && c->nbytes >= skip))) continue;
            most = k;
            skip = c->nbytes;
        }
        if (*pos + skip > len) skip = cm->n_cs == 0 ? 1 : len - *pos;
        matched_nb = (uint8_t)skip;
        if (cm->n_cs > 0) {
            *pos += skip;
            *out_nbytes = matched_nb;
            *out_code = *out_cid = 0;
            return true;
        }
    }

    uint32_t code = 0;
    for (uint8_t k = 0; k < matched_nb; k++) {
        code = (code << 8) | (uint32_t)str[*pos + k];
    }
    *out_cid = cmap_find(cm, code, matched_nb);
    if (*out_cid == 0) *out_cid = cmap_notdef(cm, code, matched_nb);
    if (cm->charset) cjk_next(cm->charset, str + *pos, matched_nb, &code); /* these codes, as text */
    else if (cm->base && matched_nb == 4 && code >> 26 == 0x36 && (code & 0xFC00u) == 0xDC00u) code = 0x10000u + (((code >> 16) & 0x3FFu) << 10) + (code & 0x3FFu);
    *pos += matched_nb;
    *out_nbytes = matched_nb;
    *out_code = code;
    return true;
}

static double cid_lookup_w(pgb_doc *doc, const pgb_obj *w_arr, uint32_t cid, double dw) {
    if (!w_arr || w_arr->type != PGB_OBJ_ARRAY) return dw;
    size_t n = w_arr->u.arr.len;
    size_t i = 0;
    while (i + 1 < n) {
        int64_t c1 = 0;
        if (!pgb_obj_as_int(pgb_val(doc, w_arr->u.arr.items[i]), &c1)) { i++; continue; }
        bool o1 = false;
        pgb_obj *next = pgb_resolve(doc, w_arr->u.arr.items[i + 1], &o1);
        if (next && next->type == PGB_OBJ_ARRAY) {
            if (c1 >= 0 && cid >= (uint32_t)c1 && (size_t)(cid - (uint32_t)c1) < next->u.arr.len) {
                double w = dw;
                bool eo = false;
                pgb_obj *e = pgb_resolve(doc, next->u.arr.items[cid - (uint32_t)c1], &eo);
                pgb_obj_as_num(e, &w);
                if (eo) pgb_obj_free(e);
                if (o1) pgb_obj_free(next);
                return w;
            }
            if (o1) pgb_obj_free(next);
            i += 2;
        } else {
            if (o1) pgb_obj_free(next);
            if (i + 2 >= n) break;
            int64_t c2 = 0;
            double w = dw;
            if (pgb_obj_as_int(pgb_val(doc, w_arr->u.arr.items[i + 1]), &c2) &&
                pgb_obj_as_num(pgb_val(doc, w_arr->u.arr.items[i + 2]), &w)) {
                if (c1 >= 0 && c2 >= c1 && cid >= (uint32_t)c1 && cid <= (uint32_t)c2) {
                    return w;
                }
            }
            i += 3;
        }
    }
    return dw;
}

static void cid_lookup_w2(pgb_doc *doc, const pgb_obj *w2_arr, uint32_t cid,
                          double w0, double dw2_vy, double dw2_w1y,
                          double *out_w1y, double *out_vx, double *out_vy) {
    *out_w1y = dw2_w1y;
    *out_vx  = 0.5 * w0;
    *out_vy  = dw2_vy;
    if (!w2_arr || w2_arr->type != PGB_OBJ_ARRAY) return;
    size_t n = w2_arr->u.arr.len;
    size_t i = 0;
    while (i + 1 < n) {
        int64_t c1 = 0;
        if (!pgb_obj_as_int(pgb_val(doc, w2_arr->u.arr.items[i]), &c1)) { i++; continue; }
        bool o1 = false;
        pgb_obj *next = pgb_resolve(doc, w2_arr->u.arr.items[i + 1], &o1);
        if (next && next->type == PGB_OBJ_ARRAY) {
            size_t ntri = next->u.arr.len / 3u;
            if (c1 >= 0 && cid >= (uint32_t)c1 && (size_t)(cid - (uint32_t)c1) < ntri) {
                size_t base = (size_t)(cid - (uint32_t)c1) * 3u;
                pgb_obj_as_num(pgb_val(doc, next->u.arr.items[base + 0]), out_w1y);
                pgb_obj_as_num(pgb_val(doc, next->u.arr.items[base + 1]), out_vx);
                pgb_obj_as_num(pgb_val(doc, next->u.arr.items[base + 2]), out_vy);
                if (o1) pgb_obj_free(next);
                return;
            }
            if (o1) pgb_obj_free(next);
            i += 2;
        } else {
            if (o1) pgb_obj_free(next);
            if (i + 4 >= n) break;
            int64_t c2 = 0;
            double w1y = dw2_w1y, vx = 0.5 * w0, vy = dw2_vy;
            if (pgb_obj_as_int(pgb_val(doc, w2_arr->u.arr.items[i + 1]), &c2) &&
                pgb_obj_as_num(pgb_val(doc, w2_arr->u.arr.items[i + 2]), &w1y) &&
                pgb_obj_as_num(pgb_val(doc, w2_arr->u.arr.items[i + 3]), &vx) &&
                pgb_obj_as_num(pgb_val(doc, w2_arr->u.arr.items[i + 4]), &vy)) {
                if (c1 >= 0 && c2 >= c1 && cid >= (uint32_t)c1 && cid <= (uint32_t)c2) {
                    *out_w1y = w1y; *out_vx = vx; *out_vy = vy;
                    return;
                }
            }
            i += 5;
        }
    }
}

/* Draws a run of a composite font that is not embedded, one substitute glyph per Unicode value. */
/* Signs that lie along the line: in vertical writing they turn with it (UAX #50) */
static bool turns_with_line(uint32_t u) {
    return (u >= 0x2013 && u <= 0x2015) || u == 0x2025 || u == 0x2026 || (u >= 0x3008 && u <= 0x3011) ||
           (u >= 0x3014 && u <= 0x301C) || u == 0x30FC || u == 0xFF08 || u == 0xFF09 || u == 0xFF1D || u == 0xFF3B ||
           u == 0xFF3D || (u >= 0xFF5B && u <= 0xFF5E);
}

typedef struct type0_sub_cache {
    bool init;
    std14_id sid;
    int inst;
    struct {
        uint32_t uni;
        sub_glyph gl;
        uint8_t real;
        uint8_t have;
        uint8_t used;
    } gl[256];
} type0_sub_cache;

/* Kana and wide signs drawn on a square, in a font that gives them less: a parenthesis has its ink in the half next to what it
 * holds, and would fall on it. What is blank at both sides goes down alike, and the ink only when it does not fit by itself */
static pgb_mat narrow_square(const sub_glyph *gl, double w) {
    pgb_mat fit = pgb_mat_ident();
    if (!(w > 0.0) || w > gl->width - 1.0) return fit;
    double x0 = 1e30, x1 = -1e30;
    for (size_t i = 0; i < gl->path->pts_len; i++) {
        x0 = fmin(x0, gl->path->pts[i].x);
        x1 = fmax(x1, gl->path->pts[i].x);
    }
    const double ink = x1 - x0, blank = gl->width - ink;
    if (!(ink > 0.0)) return fit;
    if (w >= ink) {
        fit.e = blank > 0.0 ? x0 * ((w - ink) / blank - 1.0) : 0.0;
    } else {
        fit.a = w / ink;
        fit.e = -x0 * fit.a;
    }
    return fit;
}

static void render_substitute_run(pgb_doc *doc, const pgb_obj *cidf, const pgb_obj *fd,
                                  type0_sub_cache *sc, const glyph_run_item *items, size_t ng,
                                  double font_size, double th, double trise, pgb_mat tm, pgb_mat ctm,
                                  pgb_surface *surf, float r, float g, float b, float alpha,
                                  pgb_blend_mode bm, const uint8_t *smask,
                                  int render_mode, pgb_path *clip_out, int nthreads) {
    std14_id sid;
    int inst;
    if (sc && sc->init) {
        sid = sc->sid;
        inst = sc->inst;
    } else {
        pgb_obj *bf = pgb_dict_val(doc, cidf, "BaseFont");
        int64_t flags = 0;
        if (fd) pgb_obj_as_int(pgb_dict_val(doc, fd, "Flags"), &flags);
        sid = match_std14_font((bf && bf->type == PGB_OBJ_NAME) ? bf->u.name : NULL, flags);
        inst = installed_font((bf && bf->type == PGB_OBJ_NAME) ? bf->u.name : NULL);
        if (sc) { sc->sid = sid; sc->inst = inst; sc->init = true; }
    }
    pgb_mat t2d = pgb_mat_mul(tm, ctm);
    pgb_path dev_path;
    pgb_path_init(&dev_path);
    dev_path.px_tol = GLYPH_PX_TOL;
    if (!clip_out) dev_path.raw_overflow = true;
    bool apart = (render_mode != 3 && ng > 0);
    int line_sign = 0;
    size_t prev_sub = 0;
    float reach_prev = -1e30f, reach = -1e30f;
    const double ul = hypot(t2d.a, t2d.b);
    const float ux = ul > 0.0 ? (float)(t2d.a / ul) : 1.0f, uy = ul > 0.0 ? (float)(t2d.b / ul) : 0.0f;
    const int8_t t2d_dsign = mat_det_sign(t2d);
    uint32_t piece_id = 1u;
    double px = 0.0, py = 0.0;
    for (size_t i = 0; i < ng; i++) {
        const uint32_t u = items[i].uni;
        sub_glyph gl = { NULL, 0.0, 0 };
        bool real = false, have = false;
        if (sc && u != 0u) {
            uint32_t h = (u * 2654435761u) >> 24;
            if (sc->gl[h].used && sc->gl[h].uni == u) {
                gl = sc->gl[h].gl;
                real = sc->gl[h].real != 0;
                have = sc->gl[h].have != 0;
            } else {
                real = installed_glyph(inst, u, &gl);
                have = real || sub_font_glyph(sid, NULL, u, -1, &gl);
                sc->gl[h].uni = u;
                sc->gl[h].gl = gl;
                sc->gl[h].real = real ? 1 : 0;
                sc->gl[h].have = have ? 1 : 0;
                sc->gl[h].used = 1;
            }
        } else {
            real = installed_glyph(inst, u, &gl);
            have = real || (u != 0u && sub_font_glyph(sid, NULL, u, -1, &gl));
        }
        if (have && gl.path) {
            pgb_mat g2t = { 0.001 * font_size * th, 0.0, 0.0, 0.001 * font_size,
                            px + items[i].off_x, py + items[i].off_y + trise };
            /* A quarter turn around the middle of the em box, which goes from -120 to 880 */
            const pgb_mat turn = { 0.0, -1.0, 1.0, 0.0, 120.0, 880.0 };
            const bool turned = items[i].vertical && turns_with_line(u);
            if (turned) g2t = pgb_mat_mul(turn, g2t);
            /* Ideographs and kana are square in every font: other widths only set them apart */
            const bool square = turned || (u >= 0x2E80 && !(u >= 0xFF61 && u <= 0xFFDC));
            const bool kana = square && !items[i].vertical && ((u >= 0x3001 && u <= 0x30FF) || (u >= 0xFF01 && u <= 0xFF60));
            if (kana) g2t = pgb_mat_mul(narrow_square(&gl, items[i].width), g2t);
            const size_t first_sub = dev_path.subs_len;
            sub_glyph_append(&dev_path, &gl, real ? STD14_HELV : sid, square ? 0.0 : items[i].width, g2t, t2d, render_mode == 0);
            if (dev_path.subs_len > first_sub) {
                int sign = (int)gl.sign;
                mark_glyph_piece(&dev_path, first_sub, &piece_id, (int8_t)(sign * mat_det_sign(g2t) * t2d_dsign));
                if (apart) {
                    if (items[i].vertical) {
                        apart = false;
                    } else {
                        if (line_sign == 0) line_sign = sign;
                        apart = sign != 0 && sign == line_sign &&
                                pgb_path_piece_apart(&dev_path, prev_sub, first_sub, ux, uy, &reach_prev, &reach);
                        prev_sub = first_sub;
                    }
                }
            }
        }
        px += items[i].adv_x;
        py += items[i].adv_y;
    }
    if (dev_path.subs_len > 0) {
        dev_path.simple = apart;
        emit_dev_glyph_path(&dev_path, surf, r, g, b, alpha, bm, smask, render_mode, clip_out,
                            fabs(font_size) * pgb_mat_scale(t2d) * 0.04, nthreads);
    }
    pgb_path_free(&dev_path);
}

/* Glyph order shared by the usual system fonts (Arial, Times New Roman, Courier New): first glyph, Unicode, count.
 * It gives a meaning to Identity codes when the font is neither embedded nor described by a ToUnicode map. */
static const uint16_t k_system_glyphs[][3] = {
    {3,32,27}, {30,894,1}, {31,60,67}, {98,196,2}, {100,199,1}, {101,201,1}, {102,209,1}, {103,214,1}, {104,220,1},
    {105,225,1}, {106,224,1}, {107,226,1}, {108,228,1}, {109,227,1}, {110,229,1}, {111,231,1}, {112,233,1},
    {113,232,1}, {114,234,2}, {116,237,1}, {117,236,1}, {118,238,2}, {120,241,1}, {121,243,1}, {122,242,1},
    {123,244,1}, {124,246,1}, {125,245,1}, {126,250,1}, {127,249,1}, {128,251,2}, {130,8224,1}, {131,176,1},
    {132,162,2}, {134,167,1}, {135,8226,1}, {136,182,1}, {137,223,1}, {138,174,1}, {139,169,1}, {140,8482,1},
    {141,180,1}, {142,168,1}, {143,8800,1}, {144,198,1}, {145,216,1}, {146,8734,1}, {147,177,1}, {148,8804,2},
    {150,165,1}, {151,181,1}, {152,8706,1}, {153,8721,1}, {154,8719,1}, {156,8747,1}, {157,170,1}, {158,186,1},
    {159,8486,1}, {160,230,1}, {161,248,1}, {162,191,1}, {163,161,1}, {164,172,1}, {165,8730,1}, {166,402,1},
    {167,8776,1}, {168,8710,1}, {169,171,1}, {170,187,1}, {171,8230,1}, {179,8220,2}, {181,8216,2}, {200,193,1},
    {203,205,1}, {207,211,1}, {210,218,1}, {223,711,1}, {224,321,2}, {226,352,2}, {228,381,2}, {233,221,1},
    {234,253,1}, {252,263,1}, {253,268,2}, {258,258,1}, {260,260,2}, {265,280,4}, {269,313,1}, {275,323,2},
    {278,328,1}, {283,344,4}, {292,367,1}, {295,377,2}, {298,380,1}, {305,963,2}, {307,966,1}, {308,8215,1},
    {309,8252,1}, {310,8319,1}, {311,8359,1}, {312,8592,2}, {337,9552,1}, {493,1039,2}, {570,1040,64},
    {672,1488,27}, {705,1524,1}, {706,8362,1}, {710,64288,1}, {711,64298,1}, {759,1617,1}, {761,1776,1},
    {763,1778,1}, {775,1652,1}, {777,1764,1}, {778,1780,3}, {782,771,1}, {783,64726,1}, {786,8363,1}, {788,8532,1},
    {790,768,2}, {792,768,1}, {795,803,1}, {797,64336,2}, {799,64342,4}, {803,64362,3}, {2424,7821,7},
    {2433,7682,1}, {2678,8045,2}, {2830,1552,1}, {2838,686,1}, {2840,751,1}, {2842,753,3}, {2846,757,1},
    {2856,767,1}, {2857,848,2}, {2862,853,3}, {2865,861,2}, {2906,7460,1}, {2908,7462,3}, {2912,7466,3},
    {2916,7470,3}, {2920,7474,3}, {2924,7478,3}, {2928,7482,3}, {2932,7486,3}, {2936,7490,3}, {2940,7494,3},
    {2944,7498,1}, {2946,7500,1}, {2948,7502,1}, {2950,7504,3}, {2954,7508,3}, {2958,7512,3}, {2962,7516,3},
    {2966,7520,3}, {2970,7524,3}, {2974,7528,3}, {2978,1537,3}, {2982,1549,1}, {2983,1551,2}, {2986,1554,3},
    {2990,1623,2}, {2995,1775,1}, {2999,1791,1}, {3002,64290,3}, {3006,64294,3}, {3011,1900,1}, {3014,8223,1},
    {3015,8244,1}, {3017,7532,3}, {3075,7590,2}, {3079,7594,2}, {3083,7598,2}, {3087,7602,2}, {3091,7606,2},
    {3095,7610,2}, {3099,7614,2}, {3103,7618,2}, {3107,8337,2}, {3116,1884,1}, {3119,1885,1}, {3120,1885,1},
    {3123,1886,1}, {3124,1886,1}, {3127,1887,1}, {3128,1887,1}, {3131,1888,1}, {3132,1888,1}, {3135,1889,1},
    {3136,1889,1}, {3139,1890,1}, {3140,1890,1}, {3143,1891,1}, {3144,1891,1}, {3147,1892,1}, {3148,1892,1},
    {3153,580,2}, {3157,584,2}, {3161,588,2}, {3165,891,2}, {3169,1274,2}, {3173,1278,2}, {3181,7622,2},
    {3282,11799,1}, {3316,578,1}, {3379,42785,1}, {3393,1159,1}, {3416,8377,1},
};

/* The same for Calibri, whose glyphs follow another order */
static const uint16_t k_calibri_glyphs[][3] = {
    {1,32,1}, {4,65,1}, {5,192,2}, {9,196,1}, {17,66,2}, {21,268,1}, {24,68,1}, {28,69,1}, {29,200,2}, {32,282,1},
    {38,70,2}, {44,72,1}, {47,73,1}, {48,204,2}, {58,74,1}, {60,75,1}, {62,76,1}, {68,77,2}, {75,79,1}, {76,210,1},
    {80,214,1}, {87,80,1}, {89,81,2}, {92,344,1}, {94,83,1}, {97,352,1}, {100,84,1}, {104,85,1}, {109,220,1},
    {115,86,2}, {121,88,2}, {124,221,1}, {127,90,1}, {129,381,1}, {258,97,1}, {259,224,2}, {263,228,1}, {268,261,1},
    {271,98,2}, {273,263,1}, {275,269,1}, {282,100,1}, {286,101,1}, {287,232,2}, {290,283,1}, {295,281,1},
    {296,102,1}, {336,103,1}, {346,104,1}, {349,105,1}, {350,236,2}, {361,106,1}, {364,107,1}, {367,108,1},
    {371,322,1}, {373,109,2}, {381,111,1}, {382,242,2}, {386,246,1}, {393,112,1}, {395,113,2}, {398,345,1},
    {400,115,1}, {401,347,1}, {403,353,1}, {410,116,1}, {437,117,1}, {442,252,1}, {448,118,2}, {454,120,2},
    {457,253,1}, {460,122,1}, {462,382,1}, {463,380,1}, {853,44,1}, {855,58,1}, {856,46,1}, {876,47,1}, {878,45,1},
    {882,45,1}, {894,40,2}, {896,91,1}, {897,93,1}, {923,64,1}, {940,163,1}, {1004,48,10}, {1081,37,1}, {1085,43,1},
    {1086,45,1},
};

static uint32_t system_glyph_unicode(const pgb_obj *base_font, uint32_t gid) {
    static const char *const heavy[] = { "arialblack", "arial-black", NULL };
    if (base_font && base_font->type == PGB_OBJ_NAME && gid >= 226 && gid <= 292 && has_any_word(base_font->u.name, heavy)) {
        /* Arial Black drops some signs, which moves the letters of central Europe */
        static const uint16_t own[][2] = { {226,321}, {227,322}, {263,260}, {264,261}, {291,346}, {292,347} };
        for (size_t i = 0; i < sizeof(own) / sizeof(own[0]); i++) if (own[i][0] == gid) return own[i][1];
    }
    static const char *const calibri[] = { "calibri", NULL };
    const bool cal = base_font && base_font->type == PGB_OBJ_NAME && has_any_word(base_font->u.name, calibri);
    const uint16_t (*tab)[3] = cal ? k_calibri_glyphs : k_system_glyphs;
    const size_t n = cal ? sizeof(k_calibri_glyphs) / sizeof(tab[0]) : sizeof(k_system_glyphs) / sizeof(tab[0]);
    for (size_t i = 0; i < n; i++) {
        const uint16_t *r = tab[i];
        if (gid >= r[0] && gid < (uint32_t)r[0] + r[2]) return r[1] + (gid - r[0]);
    }
    return 0;
}

typedef enum { PROGRAM_TRUETYPE, PROGRAM_CFF, PROGRAM_TYPE1, PROGRAM_UNKNOWN } font_program;

/* Producers often store a program under the key of another kind, so the first bytes decide */
static font_program font_program_kind(const uint8_t *d, size_t n) {
    if (n < 4) return PROGRAM_UNKNOWN;
    if (memcmp(d, "OTTO", 4) == 0 || (d[0] == 1 && d[1] == 0 && d[2] >= 4 && d[3] >= 1 && d[3] <= 4)) return PROGRAM_CFF;
    if (rd_u32be(d) == 0x00010000u || memcmp(d, "true", 4) == 0) return PROGRAM_TRUETYPE;
    if ((d[0] == '%' && d[1] == '!') || (d[0] == 0x80 && d[1] == 1)) return PROGRAM_TYPE1;
    return PROGRAM_UNKNOWN;
}

typedef struct cid_w_range {
    uint32_t lo, hi;
    double w;
} cid_w_range;

typedef struct type0_cache_slot {
    uint64_t doc_uid;
    const pgb_obj *fdict;
    pgb_cmap cm;
    pgb_cmap tu;
    pgb_font_buf *c2g_buf;
    bool enc_is_unicode;
    bool codes_are_unicode;
    bool embedded;
    uint32_t ascii_cid;
    double dw;
    bool has_dw;
    double dw2_vy, dw2_w1y;
    bool has_w;
    char ordering[8];       /* of its CIDs, if it is not embedded */
    bool w_fallback;
    double *w_fast;
    uint8_t *w_fast_ok;
    uint32_t w_fast_len;
    cid_w_range *w_ranges;
    size_t n_w_ranges, cap_w_ranges;
    bool tricky;
    type0_sub_cache sub;
    bool valid;
    uint64_t stamp;
} type0_cache_slot;

enum { TYPE0_CACHE_SLOTS = 32, TYPE0_W_FAST_MAX = 4096 };
static _Thread_local uint64_t g_type0_cache_clock = 0;
static pthread_key_t g_type0_tls_key;
static pthread_once_t g_type0_tls_once = PTHREAD_ONCE_INIT;

static void type0_cache_slot_clear(type0_cache_slot *s) {
    cmap_free(&s->cm);
    cmap_free(&s->tu);
    kept_buf_put(s->c2g_buf);
    free(s->w_fast);
    free(s->w_fast_ok);
    free(s->w_ranges);
    memset(s, 0, sizeof(*s));
}

static void type0_tls_dtor(void *ptr) {
    type0_cache_slot *slots = (type0_cache_slot *)ptr;
    if (!slots) return;
    for (int i = 0; i < TYPE0_CACHE_SLOTS; i++) {
        if (slots[i].valid) type0_cache_slot_clear(&slots[i]);
    }
    free(slots);
}

static void type0_tls_init_key(void) { pthread_key_create(&g_type0_tls_key, type0_tls_dtor); }

static type0_cache_slot *type0_tls_slots(void) {
    pthread_once(&g_type0_tls_once, type0_tls_init_key);
    type0_cache_slot *slots = (type0_cache_slot *)pthread_getspecific(g_type0_tls_key);
    if (!slots) {
        slots = (type0_cache_slot *)calloc(TYPE0_CACHE_SLOTS, sizeof(type0_cache_slot));
        if (slots) pthread_setspecific(g_type0_tls_key, slots);
    }
    return slots;
}

static void __attribute__((destructor)) type0_cache_main_cleanup(void) {
    pthread_once(&g_type0_tls_once, type0_tls_init_key);
    type0_cache_slot *slots = (type0_cache_slot *)pthread_getspecific(g_type0_tls_key);
    if (slots) {
        pthread_setspecific(g_type0_tls_key, NULL);
        type0_tls_dtor(slots);
    }
}

static bool type0_w_fast_grow(type0_cache_slot *s, uint32_t need) {
    if (need > TYPE0_W_FAST_MAX) need = TYPE0_W_FAST_MAX;
    if (need <= s->w_fast_len) return true;
    uint32_t nlen = s->w_fast_len ? s->w_fast_len : 256u;
    while (nlen < need && nlen < TYPE0_W_FAST_MAX) nlen *= 2u;
    if (nlen > TYPE0_W_FAST_MAX) nlen = TYPE0_W_FAST_MAX;
    double *nf = (double *)realloc(s->w_fast, (size_t)nlen * sizeof(double));
    if (!nf) return false;
    s->w_fast = nf;
    uint8_t *no = (uint8_t *)realloc(s->w_fast_ok, (size_t)nlen);
    if (!no) return false;
    memset(no + s->w_fast_len, 0, (size_t)(nlen - s->w_fast_len));
    s->w_fast_ok = no;
    s->w_fast_len = nlen;
    return true;
}

static void type0_w_add_range(type0_cache_slot *s, uint32_t lo, uint32_t hi, double w) {
    if (s->w_fallback || lo > hi) return;
    if (lo < TYPE0_W_FAST_MAX) {
        uint32_t end = hi < TYPE0_W_FAST_MAX ? hi : (TYPE0_W_FAST_MAX - 1u);
        if (!type0_w_fast_grow(s, end + 1u)) { s->w_fallback = true; return; }
        for (uint32_t c = lo; c <= end; c++) {
            if (!s->w_fast_ok[c]) { s->w_fast[c] = w; s->w_fast_ok[c] = 1; }
        }
        if (hi < TYPE0_W_FAST_MAX) return;
        lo = TYPE0_W_FAST_MAX;
    }
    if (s->n_w_ranges >= 65536u) { s->w_fallback = true; return; }
    if (s->n_w_ranges >= s->cap_w_ranges) {
        size_t nc = s->cap_w_ranges ? s->cap_w_ranges * 2u : 32u;
        if (nc > 65536u) nc = 65536u;
        cid_w_range *nr = (cid_w_range *)realloc(s->w_ranges, nc * sizeof(cid_w_range));
        if (!nr) { s->w_fallback = true; return; }
        s->w_ranges = nr;
        s->cap_w_ranges = nc;
    }
    s->w_ranges[s->n_w_ranges++] = (cid_w_range){ lo, hi, w };
}

static void type0_build_w_cache(pgb_doc *doc, const pgb_obj *w_arr, type0_cache_slot *s) {
    if (!w_arr || w_arr->type != PGB_OBJ_ARRAY) return;
    s->has_w = true;
    size_t n = w_arr->u.arr.len;
    size_t i = 0;
    while (i + 1 < n && !s->w_fallback) {
        int64_t c1 = 0;
        if (!pgb_obj_as_int(pgb_val(doc, w_arr->u.arr.items[i]), &c1)) { i++; continue; }
        bool o1 = false;
        pgb_obj *next = pgb_resolve(doc, w_arr->u.arr.items[i + 1], &o1);
        if (next && next->type == PGB_OBJ_ARRAY) {
            if (c1 >= 0 && (uint64_t)c1 <= 0xFFFFFFFFULL) {
                for (size_t k = 0; k < next->u.arr.len && !s->w_fallback; k++) {
                    if ((uint64_t)c1 + (uint64_t)k > 0xFFFFFFFFULL) break;
                    double w = s->dw;
                    bool eo = false;
                    pgb_obj *e = pgb_resolve(doc, next->u.arr.items[k], &eo);
                    pgb_obj_as_num(e, &w);
                    if (eo) pgb_obj_free(e);
                    uint32_t cid = (uint32_t)(c1 + (int64_t)k);
                    type0_w_add_range(s, cid, cid, w);
                }
            }
            if (o1) pgb_obj_free(next);
            i += 2;
        } else {
            if (o1) pgb_obj_free(next);
            if (i + 2 >= n) break;
            int64_t c2 = 0;
            double w = s->dw;
            if (pgb_obj_as_int(pgb_val(doc, w_arr->u.arr.items[i + 1]), &c2) &&
                pgb_obj_as_num(pgb_val(doc, w_arr->u.arr.items[i + 2]), &w)) {
                if (c1 >= 0 && c2 >= c1 && (uint64_t)c2 <= 0xFFFFFFFFULL) {
                    type0_w_add_range(s, (uint32_t)c1, (uint32_t)c2, w);
                }
            }
            i += 3;
        }
    }
}

static inline double type0_lookup_w(pgb_doc *doc, const type0_cache_slot *s, const pgb_obj *w_arr, uint32_t cid) {
    if (!s->has_w) return s->dw;
    if (s->w_fallback) return cid_lookup_w(doc, w_arr, cid, s->dw);
    if (cid < s->w_fast_len) return s->w_fast_ok[cid] ? s->w_fast[cid] : s->dw;
    for (size_t i = 0; i < s->n_w_ranges; i++) {
        if (cid >= s->w_ranges[i].lo && cid <= s->w_ranges[i].hi) return s->w_ranges[i].w;
    }
    return s->dw;
}

/* Of a CMap that comes in the file, and of those it starts from: what is read first counts */
static void cmap_of_stream(pgb_doc *doc, pgb_cmap *cm, const pgb_obj *stm, int depth) {
    int64_t wm = 0;
    if (!cm->has_wmode && pgb_obj_as_int(pgb_dict_val(doc, stm, "WMode"), &wm)) {
        cm->wmode = wm == 1;
        cm->has_wmode = wm == 1; /* a 0 may only be there because nobody looked */
    }
    uint8_t *data = NULL;
    size_t len = 0;
    if (pgb_decode_stream(doc, stm, 1, &data, &len) == 0) cmap_parse_stream(cm, data, len);
    free(data);
    bool own = false;
    pgb_obj *const use = pgb_resolve_kept(doc, pgb_dict_get(stm, "UseCMap"), &own);
    if (use && use->type == PGB_OBJ_NAME) cmap_start_from_named(cm, use->u.name);
    else if (use && use->type == PGB_OBJ_STREAM && depth < 8) cmap_of_stream(doc, cm, use, depth + 1);
    if (own) pgb_obj_free(use);
}

/* What characters the codes of the font stand for: needed to draw them with another one */
static void type0_read_text_maps(pgb_doc *doc, const pgb_obj *font_dict, const pgb_obj *cidf, type0_cache_slot *s) {
    bool sio = false;
    pgb_obj *const info = pgb_resolve_kept(doc, pgb_dict_get(cidf, "CIDSystemInfo"), &sio);
    const pgb_obj *const ord = info && info->type == PGB_OBJ_DICT ? pgb_dict_val(doc, info, "Ordering") : NULL;
    if (ord && ord->type == PGB_OBJ_STRING && ord->u.str.len < sizeof(s->ordering)) memcpy(s->ordering, ord->u.str.bytes, ord->u.str.len);
    if (sio) pgb_obj_free(info);
    bool tuo = false;
    pgb_obj *tus = pgb_resolve_kept(doc, pgb_dict_get(font_dict, "ToUnicode"), &tuo);
    uint8_t *td = NULL; size_t tl = 0;
    if (tus && tus->type == PGB_OBJ_STREAM && pgb_decode_stream(doc, tus, 1, &td, &tl) == 0) {
        if (memmem(td, tl, "beginbf", 7)) { /* CIDs are not text */
            cmap_parse_stream(&s->tu, td, tl);
            cmap_put_in_order(&s->tu);
        }
        free(td);
    } else if (tus && tus->type == PGB_OBJ_NAME) {
        s->codes_are_unicode = true; /* /Identity-H used as a ToUnicode map */
    }
    if (tuo) pgb_obj_free(tus);
}

static uint32_t type0_code_unicode(const type0_cache_slot *s, const pgb_obj *cidf, uint32_t code, uint8_t nb, uint32_t cid) {
    uint32_t u = s->codes_are_unicode ? code : cmap_find(&s->tu, code, nb);
    if (!u && s->ordering[0]) u = pgb_cid_unicode(s->ordering, cid);
    if (!u && s->cm.is_identity) u = system_glyph_unicode(pgb_dict_get(cidf, "BaseFont"), cid);
    return u;
}

static bool named_vertical(const char *cmap) {
    const size_t n = strlen(cmap);
    return strcmp(cmap, "V") == 0 || (n >= 2 && strcmp(cmap + n - 2, "-V") == 0);
}

static bool type0_init_slot(pgb_doc *doc, const pgb_obj *font_dict, const pgb_obj *cidf,
                            const pgb_obj *fd, const pgb_obj *w_arr, type0_cache_slot *s) {
    s->cm.is_identity = true;
    s->cm.wmode = 0;
    s->ascii_cid = 1;
    pgb_obj *enc_raw = pgb_dict_get(font_dict, "Encoding");
    bool enc_o = false;
    pgb_obj *enc = pgb_resolve_kept(doc, enc_raw, &enc_o);
    if (enc && enc->type == PGB_OBJ_NAME) {
        s->cm.charset = cjk_charset(enc->u.name);
        s->enc_is_unicode = s->cm.charset || strstr(enc->u.name, "UCS2") != NULL || strstr(enc->u.name, "UTF16") != NULL;
        s->cm.wmode = named_vertical(enc->u.name);
        s->ascii_cid = cjk_ascii_cid(enc->u.name);
        const int wmode = s->cm.wmode;
        cmap_start_from(&s->cm, pgb_predef_cmap(enc->u.name));
        s->cm.wmode = wmode;
        if (s->cm.base) s->cm.is_identity = false;
    } else if (enc && enc->type == PGB_OBJ_STREAM) {
        s->cm.is_identity = false;
        cmap_of_stream(doc, &s->cm, enc, 0);
        cmap_put_in_order(&s->cm);
    }
    if (enc_o) pgb_obj_free(enc);

    s->dw = 1000.0;
    s->has_dw = pgb_obj_as_num(pgb_dict_val(doc, cidf, "DW"), &s->dw);
    s->dw2_vy = 880.0;
    s->dw2_w1y = -1000.0;
    bool dw2o = false;
    pgb_obj *dw2_arr = pgb_resolve_kept(doc, pgb_dict_get(cidf, "DW2"), &dw2o);
    if (dw2_arr && dw2_arr->type == PGB_OBJ_ARRAY && dw2_arr->u.arr.len >= 2) {
        pgb_obj_as_num(pgb_val(doc, dw2_arr->u.arr.items[0]), &s->dw2_vy);
        pgb_obj_as_num(pgb_val(doc, dw2_arr->u.arr.items[1]), &s->dw2_w1y);
    }
    if (dw2o) pgb_obj_free(dw2_arr);

    bool c2go = false;
    pgb_obj *c2g_obj = pgb_resolve_kept(doc, pgb_dict_get(cidf, "CIDToGIDMap"), &c2go);
    if (c2g_obj && c2g_obj->type == PGB_OBJ_STREAM) {
        s->c2g_buf = kept_program_get(doc, c2g_obj);
    }
    if (c2go) pgb_obj_free(c2g_obj);

    s->embedded = fd && fd->type == PGB_OBJ_DICT &&
                  (pgb_dict_get(fd, "FontFile2") || pgb_dict_get(fd, "FontFile3") || pgb_dict_get(fd, "FontFile"));
    s->codes_are_unicode = s->enc_is_unicode;
    if (!s->embedded) type0_read_text_maps(doc, font_dict, cidf, s);
    s->tricky = ttf_pdf_font_tricky(doc, font_dict, cidf, fd);
    type0_build_w_cache(doc, w_arr, s);
    return true;
}

static type0_cache_slot *type0_cache_get(pgb_doc *doc, const pgb_obj *font_dict,
                                         const pgb_obj *cidf, const pgb_obj *fd, const pgb_obj *w_arr) {
    if (!doc || !font_dict || !pgb_obj_is_kept(doc, font_dict)) return NULL;
    type0_cache_slot *slots = type0_tls_slots();
    if (!slots) return NULL;
    int free_i = -1, lru_i = 0;
    uint64_t lru_t = UINT64_MAX;
    for (int i = 0; i < TYPE0_CACHE_SLOTS; i++) {
        type0_cache_slot *s = &slots[i];
        if (s->valid && s->doc_uid == doc->uid && s->fdict == font_dict) {
            s->stamp = ++g_type0_cache_clock;
            return s;
        }
        if (!s->valid && free_i < 0) free_i = i;
        if (s->stamp < lru_t) { lru_t = s->stamp; lru_i = i; }
    }
    type0_cache_slot *slot = &slots[free_i >= 0 ? free_i : lru_i];
    type0_cache_slot_clear(slot);
    type0_init_slot(doc, font_dict, cidf, fd, w_arr, slot);
    slot->doc_uid = doc->uid;
    slot->fdict = font_dict;
    slot->valid = true;
    slot->stamp = ++g_type0_cache_clock;
    return slot;
}

bool pgb_font_is_vertical(pgb_doc *doc, const pgb_obj *font) {
    const pgb_obj *const sub = font && font->type == PGB_OBJ_DICT ? pgb_dict_val(doc, font, "Subtype") : NULL;
    if (!sub || sub->type != PGB_OBJ_NAME || strcmp(sub->u.name, "Type0") != 0) return false;
    bool own_enc = false, own_desc = false, own_cid = false, own_fd = false, own_w = false, vertical = false;
    pgb_obj *const enc = pgb_resolve_kept(doc, pgb_dict_get(font, "Encoding"), &own_enc);
    if (enc && enc->type == PGB_OBJ_NAME) {
        vertical = named_vertical(enc->u.name);
    } else if (enc && enc->type == PGB_OBJ_STREAM) { /* once shown it is known, and it will be */
        pgb_obj *const desc = pgb_resolve_kept(doc, pgb_dict_get(font, "DescendantFonts"), &own_desc);
        pgb_obj *const cidf = desc && desc->type == PGB_OBJ_ARRAY && desc->u.arr.len ? pgb_resolve_kept(doc, desc->u.arr.items[0], &own_cid) : NULL;
        if (cidf && cidf->type == PGB_OBJ_DICT) {
            pgb_obj *const fd = pgb_resolve_kept(doc, pgb_dict_get(cidf, "FontDescriptor"), &own_fd);
            pgb_obj *const w = pgb_resolve_kept(doc, pgb_dict_get(cidf, "W"), &own_w);
            const type0_cache_slot *const slot = type0_cache_get(doc, font, cidf, fd, w);
            vertical = slot && slot->cm.wmode == 1;
            if (own_fd) pgb_obj_free(fd);
            if (own_w) pgb_obj_free(w);
        }
        if (own_cid) pgb_obj_free(cidf);
        if (own_desc) pgb_obj_free(desc);
    }
    if (own_enc) pgb_obj_free(enc);
    return vertical;
}

static bool render_type0_text(pgb_doc *doc, const pgb_obj *font_dict,
                              const uint8_t *str, size_t len,
                              double font_size, double tc, double tw, double tz, double trise,
                              pgb_mat tm, pgb_mat ctm, pgb_surface *surf,
                              float r, float g, float b, float alpha,
                              pgb_blend_mode bm, const uint8_t *smask,
                              int render_mode, pgb_path *clip_out,
                              double *out_adv_x, double *out_adv_y, int nthreads, bool one_code) {
    tj_cursor tj = tj_begin();

    /* 1. Resolve descendant CIDFont dictionary and FontDescriptor */
    pgb_obj *desc = pgb_dict_get(font_dict, "DescendantFonts");
    bool do_ = false;
    desc = pgb_resolve_kept(doc, desc, &do_);
    if (!desc || desc->type != PGB_OBJ_ARRAY || desc->u.arr.len < 1) {
        if (do_) pgb_obj_free(desc);
        return false;
    }
    bool co = false;
    pgb_obj *cidf = pgb_resolve_kept(doc, desc->u.arr.items[0], &co);
    if (!cidf || cidf->type != PGB_OBJ_DICT) {
        if (co) pgb_obj_free(cidf);
        if (do_) pgb_obj_free(desc);
        return false;
    }
    bool fdo = false;
    pgb_obj *fd = pgb_resolve_kept(doc, pgb_dict_get(cidf, "FontDescriptor"), &fdo);
    bool wo = false;
    pgb_obj *w_arr = pgb_resolve_kept(doc, pgb_dict_get(cidf, "W"), &wo);

    /* 2. Lookup or build cached CMap, CIDToGIDMap, ToUnicode, and /W width table */
    type0_cache_slot local;
    memset(&local, 0, sizeof(local));
    type0_cache_slot *slot = type0_cache_get(doc, font_dict, cidf, fd, w_arr);
    bool owned_local = false;
    if (!slot) {
        type0_init_slot(doc, font_dict, cidf, fd, w_arr, &local);
        slot = &local;
        owned_local = true;
    }

    bool w2o = false;
    pgb_obj *w2_arr = slot->cm.wmode == 1 ? pgb_resolve_kept(doc, pgb_dict_get(cidf, "W2"), &w2o) : NULL;
    const uint8_t *c2g = slot->c2g_buf ? slot->c2g_buf->data : NULL;
    size_t c2g_len = slot->c2g_buf ? slot->c2g_buf->len : 0;

    /* 3. Decode input string into dynamic glyph_run_item array (no 2048 cap, bounded at 1M!) */
    size_t max_ng = one_code ? 1u : len < 1048576u ? len : 1048576u;
    glyph_run_item stk[256];
    memset(&stk[0], 0, sizeof(stk[0]));
    glyph_run_item *items = (max_ng <= 256u) ? stk : (glyph_run_item *)malloc(max_ng * sizeof(glyph_run_item));
    size_t ng = 0;
    double th = tz * 0.01;
    if (items) {
        size_t pos = 0;
        while (pos < len && ng < max_ng) {
            uint32_t cid = 0, code = 0;
            uint8_t nb = 0;
            if (!cmap_decode_next(&slot->cm, str, len, &pos, &cid, &nb, &code)) break;
            uint16_t gid = (cid <= 0xFFFFu) ? (uint16_t)cid : 0;
            if (c2g) {
                if ((size_t)cid * 2u + 2u <= c2g_len) gid = rd_u16be(c2g + (size_t)cid * 2u);
                else gid = 0;
            }
            if (slot->enc_is_unicode && !slot->cm.base && code >= 0x20 && code <= 0x7E) cid = slot->ascii_cid + code - 0x20u;
            double w0 = type0_lookup_w(doc, slot, w_arr, cid);
            bool is_sp = (nb == 1 && code == 0x20u); /* ISO §9.3.3: Tw applies ONLY to 1-byte 0x20 */
            double shift = tj_take(&tj, pos);
            items[ng].gid = gid;
            items[ng].has_adv = true;
            items[ng].uni = 0;
            items[ng].vertical = slot->cm.wmode == 1;
            items[ng].width = w0 == slot->dw && !slot->has_dw ? 0.0 : w0; /* a width nobody wrote says nothing about the font */
            if (slot->enc_is_unicode) items[ng].uni = code;
            if (!slot->embedded) items[ng].uni = type0_code_unicode(slot, cidf, code, nb, cid);
            if (slot->cm.wmode == 1) {
                double w1y = slot->dw2_w1y, vx = 0.5 * w0, vy = slot->dw2_vy;
                cid_lookup_w2(doc, w2_arr, cid, w0, slot->dw2_vy, slot->dw2_w1y, &w1y, &vx, &vy);
                items[ng].off_x = -vx * 0.001 * font_size * th;
                items[ng].off_y = -vy * 0.001 * font_size;
                items[ng].adv_x = 0.0;
                items[ng].adv_y = (w1y * 0.001 + shift) * font_size + tc + (is_sp ? tw : 0.0);
            } else {
                items[ng].off_x = 0.0;
                items[ng].off_y = 0.0;
                items[ng].adv_x = ((w0 * 0.001 + shift) * font_size + tc + (is_sp ? tw : 0.0)) * th;
                items[ng].adv_y = 0.0;
            }
            ng++;
        }
        g_code.bytes = pos;
    }

    /* 4. Dispatch to FontFile2 (TrueType) or FontFile3 (CFF / CIDFontType0) */
    bool handled = false;
    const bool force_vm = slot->tricky;
    if (slot->embedded && items && ng > 0) {
        pgb_obj *ff2 = pgb_dict_get(fd, "FontFile2");
        pgb_obj *ff3 = pgb_dict_get(fd, "FontFile3");
        if (ff2) {
            bool ff2o = false; ff2 = pgb_resolve_kept(doc, ff2, &ff2o);
            if (ff2 && ff2->type == PGB_OBJ_STREAM) {
                ttf_cache_slot *cslot = ttf_cache_get(doc, ff2);
                if (cslot) {
                    /* With a CMap that starts from Unicode, the font itself knows the glyph of each character */
                    for (size_t i = 0; slot->enc_is_unicode && !c2g && i < ng; i++) {
                        uint16_t gid = ttf_cmap_lookup(&cslot->tf, items[i].uni);
                        if (gid) items[i].gid = gid;
                    }
                    handled = render_truetype_run_cached(cslot, cslot->data, cslot->len, force_vm, items, ng,
                                                         font_size, tc, tw, tz, trise, tm, ctm, surf,
                                                         r, g, b, alpha, bm, smask,
                                                         render_mode, clip_out, out_adv_x, out_adv_y, nthreads);
                } else {
                    pgb_font_buf *fb = kept_program_get(doc, ff2);
                    if (fb) {
                        handled = render_truetype_run(fb->data, fb->len, force_vm, items, ng,
                                                      font_size, tc, tw, tz, trise, tm, ctm, surf,
                                                      r, g, b, alpha, bm, smask,
                                                      render_mode, clip_out, out_adv_x, out_adv_y, nthreads);
                        if (!handled && fb->len > 4 && memcmp(fb->data, "OTTO", 4) == 0) {
                            handled = render_cff_run(doc, ff2, fb->data, fb->len, items, ng, (c2g == NULL),
                                                     font_size, tz, trise, tm, ctm, surf,
                                                     r, g, b, alpha, bm, smask,
                                                     render_mode, clip_out, out_adv_x, out_adv_y, nthreads);
                        }
                        kept_buf_put(fb);
                    }
                }
            }
            if (ff2o) pgb_obj_free(ff2);
        }
        if (!ff3) ff3 = pgb_dict_get(fd, "FontFile");
        if (!handled && ff3) {
            bool ff3o = false; ff3 = pgb_resolve_kept(doc, ff3, &ff3o);
            if (ff3 && ff3->type == PGB_OBJ_STREAM) {
                pgb_font_buf *fb = kept_program_get(doc, ff3);
                if (fb) {
                    font_program kind = font_program_kind(fb->data, fb->len);
                    if (kind == PROGRAM_TRUETYPE) {
                        handled = render_truetype_run(fb->data, fb->len, force_vm, items, ng,
                                                      font_size, tc, tw, tz, trise, tm, ctm, surf,
                                                      r, g, b, alpha, bm, smask,
                                                      render_mode, clip_out, out_adv_x, out_adv_y, nthreads);
                    } else if (kind == PROGRAM_TYPE1) {
                        handled = render_type1_text(doc, font_dict, ff3, fb->data, fb->len, items, str, ng,
                                                    font_size, tc, tw, tz, trise, tm, ctm, surf,
                                                    r, g, b, alpha, bm, smask,
                                                    render_mode, clip_out, out_adv_x, out_adv_y, nthreads);
                    } else {
                        handled = render_cff_run(doc, ff3, fb->data, fb->len, items, ng, (c2g == NULL),
                                                 font_size, tz, trise, tm, ctm, surf,
                                                 r, g, b, alpha, bm, smask,
                                                 render_mode, clip_out, out_adv_x, out_adv_y, nthreads);
                    }
                    kept_buf_put(fb);
                }
            }
            if (ff3o) pgb_obj_free(ff3);
        }
    }

    /* The font it brings is damaged: another draws the same characters, from now on */
    if (!handled && slot->embedded && items && ng > 0) {
        type0_read_text_maps(doc, font_dict, cidf, slot);
        slot->embedded = false;
        size_t pos = 0;
        for (size_t i = 0; i < ng; i++) {
            uint32_t cid = 0, code = 0;
            uint8_t nb = 0;
            if (!cmap_decode_next(&slot->cm, str, len, &pos, &cid, &nb, &code)) break;
            items[i].uni = type0_code_unicode(slot, cidf, code, nb, cid);
        }
    }

    /* Even if no embedded font stream was present, still report accurate advance */
    if (!handled && items && ng > 0) {
        double px = 0.0, py = 0.0;
        for (size_t i = 0; i < ng; i++) { px += items[i].adv_x; py += items[i].adv_y; }
        if (out_adv_x) *out_adv_x = px;
        if (out_adv_y) *out_adv_y = py;
        if (render_mode != 3) {
            render_substitute_run(doc, cidf, fd, &slot->sub, items, ng, font_size, th, trise, tm, ctm, surf,
                                  r, g, b, alpha, bm, smask, render_mode, clip_out, nthreads);
        }
        handled = true;
    }

    if (owned_local) type0_cache_slot_clear(&local);
    if (fdo) pgb_obj_free(fd);
    if (items != stk) free(items);
    if (w2o) pgb_obj_free(w2_arr);
    if (wo) pgb_obj_free(w_arr);
    if (co) pgb_obj_free(cidf);
    if (do_) pgb_obj_free(desc);
    return handled;
}

/* Old Chinese programs wrote simple fonts whose text is GBK, one or two bytes a character. What gives them away is the name
 * of the font, which is in GBK too: Song, Kai, Hei, Fang, Li or You */
static bool font_is_gbk(const pgb_obj *font) {
    static const char *const names[] = { "\xCB\xCE", "\xBF\xAC", "\xBA\xDA", "\xB7\xC2", "\xC1\xA5", "\xD3\xD7" };
    pgb_obj *bf = pgb_dict_get(font, "BaseFont");
    if (!bf || bf->type != PGB_OBJ_NAME) return false;
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) if (strstr(bf->u.name, names[i])) return true;
    return false;
}

static bool render_gbk_text(pgb_doc *doc, const pgb_obj *font, const pgb_obj *fd, const uint8_t *str, size_t len,
                            double font_size, double tc, double tw, double tz, double trise,
                            pgb_mat tm, pgb_mat ctm, pgb_surface *surf, float r, float g, float b, float alpha,
                            pgb_blend_mode bm, const uint8_t *smask, int render_mode, pgb_path *clip_out,
                            double *out_adv_x, int nthreads) {
    glyph_run_item *items = len <= 1048576u ? (glyph_run_item *)calloc(len, sizeof(glyph_run_item)) : NULL;
    if (!items) return false;
    pgb_cmap cm;
    memset(&cm, 0, sizeof(cm));
    cm.is_identity = true;
    cm.charset = CJK_GBK;
    tj_cursor tj = tj_begin();
    bool wo = false;
    pgb_obj *widths = pgb_resolve_kept(doc, pgb_dict_get(font, "Widths"), &wo);
    int64_t first = 0;
    pgb_obj_as_int(pgb_dict_val(doc, font, "FirstChar"), &first);
    const double th = tz * 0.01;
    size_t ng = 0, pos = 0;
    double total = 0.0;
    while (pos < len) {
        uint32_t cid = 0, code = 0;
        uint8_t nb = 0;
        const uint8_t c0 = str[pos];
        if (!cmap_decode_next(&cm, str, len, &pos, &cid, &nb, &code)) break;
        double w = nb == 1 ? 500.0 : 1000.0;
        if (nb == 1 && widths && widths->type == PGB_OBJ_ARRAY && c0 >= first && (size_t)(c0 - first) < widths->u.arr.len) {
            array_num(doc, widths, (size_t)(c0 - first), &w);
        }
        items[ng].uni = code;
        items[ng].width = w;
        items[ng].adv_x = ((w * 0.001 + tj_take(&tj, pos)) * font_size + tc + (nb == 1 && c0 == 32 ? tw : 0.0)) * th;
        total += items[ng++].adv_x;
    }
    if (wo) pgb_obj_free(widths);
    if (out_adv_x) *out_adv_x = total;
    if (render_mode != 3) {
        render_substitute_run(doc, font, fd, NULL, items, ng, font_size, th, trise, tm, ctm, surf, r, g, b, alpha, bm, smask,
                              render_mode, clip_out, nthreads);
    }
    free(items);
    return true;
}

/* Simple font with a TrueType program. False when the stream holds something else */
static bool render_truetype_text(pgb_doc *doc, const pgb_obj *font, const pgb_obj *fd, const pgb_obj *stm, int64_t fd_flags,
                                 const uint8_t *str, size_t len,
                                 double font_size, double tc, double tw, double tz, double trise,
                                 pgb_mat tm, pgb_mat ctm, pgb_surface *surf,
                                 float fr, float fg, float fb, float fa,
                                 pgb_blend_mode bm, const uint8_t *smask,
                                 int render_mode, pgb_path *clip_out,
                                 double *out_adv_x, double *out_adv_y, int nthreads) {
    if (len == 0 || len > 1048576u) return false;
    bool handled = false;
    ttf_cache_slot *cslot = ttf_cache_get(doc, stm);
    pgb_font_buf *owned_fb = NULL;
    ttf_font tf_local;
    const ttf_font *tf_p = NULL;
    const uint8_t *ttf_data = NULL;
    size_t ttf_len = 0;
    if (cslot) {
        tf_p = &cslot->tf;
        ttf_data = cslot->data;
        ttf_len = cslot->len;
    } else if ((owned_fb = kept_program_get(doc, stm)) != NULL) {
        if (ttf_init(&tf_local, owned_fb->data, owned_fb->len)) {
            tf_p = &tf_local;
            ttf_data = owned_fb->data;
            ttf_len = owned_fb->len;
        }
    }
    if (tf_p) {
        glyph_run_item stk[256];
        memset(&stk[0], 0, sizeof(stk[0]));
        glyph_run_item *items = (len <= 256u)
            ? stk : (glyph_run_item *)malloc(len * sizeof(glyph_run_item));
        if (items) {
            tj_cursor tj = tj_begin();
            pgb_obj *enc_raw = pgb_dict_get(font, "Encoding");
            double th = tz * 0.01;
            const double miss_w = pgb_dict_get(font, "Widths") ? missing_width(doc, font) : -1.0;
            /* Pre-resolve /Widths once per font_dict (massive win on abismo/infinito!) */
            int64_t fc = 0;
            bool has_warr = false, wo = false;
            pgb_obj *warr = NULL;
            /* Only a kept object can be told by its address: that of a freed one comes back as another */
            const bool kept = cslot && pgb_obj_is_kept(doc, font);
            if (kept && cslot->last_fdict == font) {
                /* reuse cached pdf_w[] */
            } else if (pgb_obj_as_int(pgb_dict_val(doc, font, "FirstChar"), &fc)) {
                pgb_obj *w_raw = pgb_dict_get(font, "Widths");
                if (w_raw) {
                    warr = pgb_resolve_kept(doc, w_raw, &wo);
                    has_warr = (warr && warr->type == PGB_OBJ_ARRAY);
                }
                if (cslot) {
                    /* a freed dictionary's address comes back as another's: only a kept one is remembered */
                    cslot->last_fdict = kept ? font : NULL;
                    cslot->first_char = (int)fc;
                    memset(cslot->pdf_w_ok, 0, sizeof(cslot->pdf_w_ok));
                    if (has_warr) {
                        for (size_t wi = 0; wi < warr->u.arr.len; wi++) {
                            int code_i = (int)fc + (int)wi;
                            if (code_i >= 0 && code_i < 256) {
                                double wv = 0.0;
                                if (array_num(doc, warr, (size_t)wi, &wv)) {
                                    cslot->pdf_w[code_i] = wv;
                                    cslot->pdf_w_ok[code_i] = 1;
                                }
                            }
                        }
                    }
                }
            }
            const bool is_symbolic = (fd_flags & 4) != 0;
            const bool has_uni = (tf_p->cmap_uni_off != 0);
            const bool has_mac = (tf_p->cmap_mac_off != 0);
            const bool has_sym = (tf_p->cmap_sym_off != 0);
            const bool raw_symbolic = (is_symbolic && (has_sym || !has_uni || !enc_raw)) ||
                                      (!has_uni && has_sym && !enc_raw);
            bool gid_cache = kept;
            if (gid_cache && cslot->gid_fdict != font) {
                cslot->gid_fdict = font;
                memset(cslot->code_gid_ok, 0, sizeof(cslot->code_gid_ok));
            }
            for (size_t i = 0; i < len; i++) {
                uint8_t ch = str[i];
                uint16_t gid = 0;
                if (gid_cache && cslot->code_gid_ok[ch]) {
                    gid = cslot->code_gid[ch];
                } else if (cslot && !kept && !enc_raw && !raw_symbolic && ch < 128u && cslot->ascii_cached[ch]) {
                    gid = cslot->ascii_gid[ch];
                } else {
                    if (raw_symbolic) {
                        /* ISO 32000-1 9.6.6.4: Symbolic TrueType uses (3,0) or (1,0) by raw code, ignoring /Encoding. */
                        if (has_sym) gid = ttf_cmap_sym_lookup(tf_p, ch);
                        if (gid == 0 && has_mac) gid = ttf_cmap_at(tf_p, tf_p->cmap_mac_off, ch);
                        if (gid == 0 && !has_sym && !has_mac) {
                            char gname[64];
                            const char *gn = lookup_encoding_name(doc, enc_raw, ch, gname, sizeof(gname));
                            uint32_t cp = gn ? glyph_name_to_unicode(gn) : (uint32_t)ch;
                            if (has_uni && cp) gid = ttf_cmap_at(tf_p, tf_p->cmap_uni_off, cp);
                            if (gid == 0 && gn) gid = ttf_post_lookup(tf_p, gn);
                            if (gid == 0 && tf_p->cmap_any_off) gid = ttf_cmap_at(tf_p, tf_p->cmap_any_off, cp ? cp : ch);
                        }
                    } else {
                        /* ISO 32000-1 9.6.6.4: Nonsymbolic TrueType maps /Encoding names to Unicode or MacRoman cmap. */
                        char gname[64];
                        const char *gn = lookup_encoding_name(doc, enc_raw, ch, gname, sizeof(gname));
                        uint32_t cp = gn ? glyph_name_to_unicode(gn) : (uint32_t)ch;
                        if (has_uni) {
                            if (cp) gid = ttf_cmap_at(tf_p, tf_p->cmap_uni_off, cp);
                            if (gid == 0 && gn && enc_raw) gid = ttf_post_lookup(tf_p, gn);
                            if (gid == 0 && gn && cp == 0 && ttf_has_unicode_cmap(tf_p)) gid = glyph_name_number(gn, tf_p->num_glyphs);
                            if (gid == 0 && has_mac && gn) {
                                int mc = macroman_code_for_name(gn);
                                if (mc >= 0) gid = ttf_cmap_at(tf_p, tf_p->cmap_mac_off, (uint32_t)mc);
                            }
                            if (gid == 0 && cp != (uint32_t)ch) gid = ttf_cmap_at(tf_p, tf_p->cmap_uni_off, (uint32_t)ch);
                        } else if (has_sym) {
                            if (gn && enc_raw) gid = ttf_post_lookup(tf_p, gn);
                            if (gid == 0) gid = ttf_cmap_sym_lookup(tf_p, ch);
                            if (gid == 0 && has_mac) gid = ttf_cmap_at(tf_p, tf_p->cmap_mac_off, ch);
                        } else if (has_mac) {
                            int mc = gn ? macroman_code_for_name(gn) : -1;
                            if (mc >= 0) gid = ttf_cmap_at(tf_p, tf_p->cmap_mac_off, (uint32_t)mc);
                            if (gid == 0 && gn && enc_raw) gid = ttf_post_lookup(tf_p, gn);
                            if (gid == 0) gid = ttf_cmap_at(tf_p, tf_p->cmap_mac_off, ch);
                        } else if (tf_p->cmap_any_off) {
                            if (cp) gid = ttf_cmap_at(tf_p, tf_p->cmap_any_off, cp);
                            if (gid == 0 && gn && enc_raw) gid = ttf_post_lookup(tf_p, gn);
                            if (gid == 0 && cp != (uint32_t)ch) gid = ttf_cmap_at(tf_p, tf_p->cmap_any_off, ch);
                        } else if (gn && enc_raw) {
                            gid = ttf_post_lookup(tf_p, gn);
                        }
                    }
                    if (gid_cache) {
                        cslot->code_gid[ch] = gid;
                        cslot->code_gid_ok[ch] = 1;
                    } else if (cslot && !kept && !enc_raw && !raw_symbolic && ch < 128u) {
                        cslot->ascii_gid[ch] = gid;
                        cslot->ascii_cached[ch] = true;
                    }
                }
                items[i].gid = gid;
                items[i].vertical = false;
                items[i].off_x = 0.0;
                items[i].off_y = 0.0;
                double pdf_w = 0.0;
                bool have_w = false;
                if (cslot && cslot->last_fdict == font && cslot->pdf_w_ok[ch]) {
                    pdf_w = cslot->pdf_w[ch];
                    have_w = true;
                } else if (has_warr) {
                    int widx = (int)ch - (int)fc;
                    if (widx >= 0 && (size_t)widx < warr->u.arr.len) {
                        have_w = array_num(doc, warr, (size_t)widx, &pdf_w);
                    }
                }
                if (!have_w && miss_w >= 0.0) { pdf_w = miss_w; have_w = true; }
                double shift = tj_take(&tj, i + 1u) * font_size;
                if (have_w) {
                    items[i].adv_x = (pdf_w * 0.001 * font_size + shift + tc + (ch == 0x20 ? tw : 0.0)) * th;
                } else {
                    double ttf_w = ttf_advance_width(tf_p, gid) * (font_size / (double)tf_p->units_per_em);
                    items[i].adv_x = (ttf_w + shift + tc + (ch == 0x20 ? tw : 0.0)) * th;
                }
                items[i].adv_y = 0.0;
                items[i].has_adv = true;
            }
            if (cslot && !kept) cslot->last_fdict = NULL; /* the next font may come at this same address, and be kept */
            if (wo) pgb_obj_free(warr);
            bool force_vm;
            if (kept && cslot->tricky_fdict == font) {
                force_vm = cslot->tricky_val;
            } else {
                force_vm = ttf_pdf_font_tricky(doc, font, NULL, fd);
                if (kept) {
                    cslot->tricky_fdict = font;
                    cslot->tricky_val = force_vm;
                }
            }
            handled = render_truetype_run_cached(cslot, ttf_data, ttf_len, force_vm, items, len,
                                                 font_size, tc, tw, tz, trise, tm, ctm, surf,
                                                 fr, fg, fb, fa, bm, smask,
                                                 render_mode, clip_out, out_adv_x, out_adv_y, nthreads);
            if (items != stk) free(items);
        }
    }
    kept_buf_put(owned_fb);
    return handled;
}

/* ============================================================================
 * Public Font Dispatch Entry Points
 * ============================================================================ */
static bool render_font_dict_impl(pgb_doc *doc, const pgb_obj *page_res, const pgb_obj *font,
                                  const uint8_t *str, size_t len,
                                  double font_size, double tc, double tw, double tz, double trise,
                                  pgb_mat tm, pgb_mat ctm, pgb_surface *surf,
                                  float fr, float fg, float fb, float fa,
                                  pgb_blend_mode bm, const uint8_t *smask,
                                  int render_mode, pgb_path *clip_out,
                                  double *out_adv_x, double *out_adv_y,
                                  int nthreads, int depth) {
    if (out_adv_x) *out_adv_x = 0.0;
    if (out_adv_y) *out_adv_y = 0.0;
    g_code.bytes = len;
    if (!font || font->type != PGB_OBJ_DICT || len == 0 || depth > 16) return false;

    const tj_cursor tj_saved = g_tj_next;
    const bool one_code = g_code.one;
    g_code.one = false; /* not for the text that a Type 3 glyph may show */
    pgb_obj *sub = pgb_dict_val(doc, font, "Subtype");
    const char *stype = (sub && sub->type == PGB_OBJ_NAME) ? sub->u.name : "";
    bool handled = false;
    if (one_code && strcmp(stype, "Type0") != 0) len = font_is_gbk(font) && len > 1u && str[0] > 0x80u ? 2u : 1u;

    if (strcmp(stype, "Type3") == 0) {
        handled = render_type3_text(doc, page_res, font, str, len,
                                    font_size, tc, tw, tz, trise, tm, ctm, surf,
                                    fr, fg, fb, fa, bm, smask,
                                    render_mode, out_adv_x, out_adv_y, nthreads, depth);
    } else if (strcmp(stype, "Type0") == 0) {
        handled = render_type0_text(doc, font, str, len,
                                    font_size, tc, tw, tz, trise, tm, ctm, surf,
                                    fr, fg, fb, fa, bm, smask,
                                    render_mode, clip_out, out_adv_x, out_adv_y, nthreads, one_code);
    } else if (strcmp(stype, "TrueType") == 0 || strcmp(stype, "Type1") == 0 ||
               strcmp(stype, "MMType1") == 0) {
        pgb_obj *fd = pgb_dict_get(font, "FontDescriptor");
        bool fdo = false;
        fd = pgb_resolve_kept(doc, fd, &fdo);
        if (fd && fd->type == PGB_OBJ_DICT) {
            pgb_obj *ff2 = pgb_dict_get(fd, "FontFile2");
            pgb_obj *ff3 = pgb_dict_get(fd, "FontFile3");
            pgb_obj *ff1 = pgb_dict_get(fd, "FontFile");

            bool so = false;
            pgb_obj *stm = pgb_resolve_kept(doc, ff2 ? ff2 : ff3 ? ff3 : ff1, &so);
            if (!stm && font_is_gbk(font)) {
                handled = render_gbk_text(doc, font, fd, str, len, font_size, tc, tw, tz, trise, tm, ctm, surf,
                                          fr, fg, fb, fa, bm, smask, render_mode, clip_out, out_adv_x, nthreads);
            }
            int64_t fd_flags = 0;
            pgb_obj_as_int(pgb_dict_val(doc, fd, "Flags"), &fd_flags);
            if (stm && stm->type == PGB_OBJ_STREAM) {
                if (ff2) {
                    handled = render_truetype_text(doc, font, fd, stm, fd_flags, str, len,
                                                       font_size, tc, tw, tz, trise, tm, ctm, surf,
                                                       fr, fg, fb, fa, bm, smask,
                                                       render_mode, clip_out, out_adv_x, out_adv_y, nthreads);
                }
                pgb_font_buf *fbuf = !handled ? kept_program_get(doc, stm) : NULL;
                if (fbuf) {
                    font_program kind = font_program_kind(fbuf->data, fbuf->len);
                    if (kind == PROGRAM_UNKNOWN) kind = ff2 ? PROGRAM_TRUETYPE : ff3 ? PROGRAM_CFF : PROGRAM_TYPE1;
                    if (kind == PROGRAM_TRUETYPE && !ff2) {
                        handled = render_truetype_text(doc, font, fd, stm, fd_flags, str, len,
                                                       font_size, tc, tw, tz, trise, tm, ctm, surf,
                                                       fr, fg, fb, fa, bm, smask,
                                                       render_mode, clip_out, out_adv_x, out_adv_y, nthreads);
                    } else if (kind == PROGRAM_CFF) {
                        handled = render_cff_text(doc, font, stm, fbuf->data, fbuf->len, str, len,
                                                       font_size, tc, tw, tz, trise, tm, ctm, surf,
                                                       fr, fg, fb, fa, bm, smask,
                                                       render_mode, clip_out, out_adv_x, out_adv_y, nthreads);
                    } else if (kind == PROGRAM_TYPE1) {
                        handled = render_type1_text(doc, font, stm, fbuf->data, fbuf->len, NULL, str, len,
                                                       font_size, tc, tw, tz, trise, tm, ctm, surf,
                                                       fr, fg, fb, fa, bm, smask,
                                                       render_mode, clip_out, out_adv_x, out_adv_y, nthreads);
                    }
                    kept_buf_put(fbuf);
                }
            }
            if (so) pgb_obj_free(stm);
        }
        if (fdo) pgb_obj_free(fd);

        /* Unembedded Type1 / TrueType / Standard-14 font -> exact Standard-14 metrics & filled outlines! */
        if (!handled) {
            g_tj_next = tj_saved;
            handled = render_std14_text(doc, font, str, len,
                                        font_size, tc, tw, tz, trise, tm, ctm, surf,
                                        fr, fg, fb, fa, bm, smask,
                                        render_mode, clip_out, out_adv_x, out_adv_y, nthreads);
        }
    }

    g_tj_next = (tj_cursor){ NULL, 0, 0 };
    if (strcmp(stype, "Type0") != 0) g_code.bytes = len;
    return handled;
}

bool pgb_render_font_text_ex(pgb_doc *doc, const pgb_obj *font_dict,
                             const uint8_t *str, size_t len,
                             double font_size, double tc, double tw, double tz, double trise,
                             pgb_mat tm, pgb_mat ctm, pgb_surface *surf,
                             float fr, float fg, float fb, float fa,
                             pgb_blend_mode bm, const uint8_t *smask,
                             int render_mode, pgb_path *clip_out,
                             double *out_adv_x, double *out_adv_y) {
    if (!font_dict) {
        return render_std14_text(doc, NULL, str, len,
                                 font_size, tc, tw, tz, trise, tm, ctm, surf,
                                 fr, fg, fb, fa, bm, smask,
                                 render_mode, clip_out, out_adv_x, out_adv_y, 1);
    }
    return render_font_dict_impl(doc, NULL, font_dict, str, len,
                                 font_size, tc, tw, tz, trise, tm, ctm, surf,
                                 fr, fg, fb, fa, bm, smask,
                                 render_mode, clip_out, out_adv_x, out_adv_y, 1, 0);
}

bool pgb_render_font_text(pgb_doc *doc, const pgb_obj *resources, const pgb_obj *font,
                          const uint8_t *str, size_t len,
                          double font_size, double tc, double tw, double tz, double trise,
                          pgb_mat tm, pgb_mat ctm,
                          pgb_surface *surf, float r, float g, float b, float alpha,
                          pgb_blend_mode bm, const uint8_t *smask, int render_mode,
                          double *out_adv_x, double *out_adv_y, int nthreads, int depth) {
    if (!resources) return false;
    return render_font_dict_impl(doc, resources, font, str, len, font_size, tc, tw, tz, trise, tm, ctm, surf,
                                 r, g, b, alpha, bm, smask, render_mode, NULL, out_adv_x, out_adv_y, nthreads, depth);
}
