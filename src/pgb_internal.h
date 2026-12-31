#ifndef PGB_INTERNAL_H
#define PGB_INTERNAL_H

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#if !defined(_POSIX_C_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include "boquitapdf.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#define PGB_ARM64 1
#include <arm_neon.h>
#else
#define PGB_ARM64 0
#endif
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#define PGB_X64 1
#if defined(__AVX2__)
#define PGB_AVX2 1
#include <immintrin.h>
#else
#define PGB_AVX2 0
#endif
#else
#define PGB_X64 0
#define PGB_AVX2 0
#endif

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#define PGB_APPLE 1
#else
#define PGB_APPLE 0
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define PGB_ALWAYS_INLINE inline __attribute__((always_inline))
#define PGB_OPAQUE(v)   __asm__("" : "+r"(v)) /* the compiler knows nothing about v from here on */
#define PGB_LIKELY(x)   __builtin_expect(!!(x), 1)
#define PGB_UNLIKELY(x) __builtin_expect(!!(x), 0)

/* Coordinate to pixel. A file can place things billions of points away, past what an int holds: those stop at
 * a pixel far outside any page. */
#define PGB_FAR_PIXEL 1000000000
static inline int pgb_itrunc(double v) {
    return v > -1e9 ? (v < 1e9 ? (int)v : PGB_FAR_PIXEL) : -PGB_FAR_PIXEL;
}
static inline int pgb_ifloor(double v) {
    if (!(v > -1e9)) return -PGB_FAR_PIXEL;
    if (!(v < 1e9)) return PGB_FAR_PIXEL;
    int i = (int)v;
    return i - ((double)i > v);
}
static inline int pgb_iceil(double v) {
    if (!(v > -1e9)) return -PGB_FAR_PIXEL;
    if (!(v < 1e9)) return PGB_FAR_PIXEL;
    int i = (int)v;
    return i + ((double)i < v);
}
static inline int pgb_ifloorf(float v) {
    if (!(v > -1e9f)) return -PGB_FAR_PIXEL;
    if (!(v < 1e9f)) return PGB_FAR_PIXEL;
    int i = (int)v;
    return i - ((float)i > v);
}
static inline int pgb_iceilf(float v) {
    if (!(v > -1e9f)) return -PGB_FAR_PIXEL;
    if (!(v < 1e9f)) return PGB_FAR_PIXEL;
    int i = (int)v;
    return i + ((float)i < v);
}

/* What is not a number goes to `lo` */
static inline double pgb_clampd(double v, double lo, double hi) {
    return !(v >= lo) ? lo : (v > hi ? hi : v);
}
static inline float pgb_clampf(float v, float lo, float hi) {
    return !(v >= lo) ? lo : (v > hi ? hi : v);
}
static inline uint8_t pgb_f2u8(double v) {
    if (!(v > 0.0)) return 0; /* nor what is not a number */
    if (v >= 1.0) return 255;
    return (uint8_t)(v * 255.0 + 0.5);
}

/* ========================== Thread Pool ========================== */
int pgb_num_cpus(void);
int pgb_num_all_cpus(void);

/* Two tasks may have the same worker_id at once: it is not to pick memory by, unless it is guarded */
typedef void (*pgb_parallel_fn)(int task_idx, int worker_id, void *ctx);
void pgb_parallel_for(int count, int max_threads, pgb_parallel_fn fn, void *ctx);
void pgb_parallel_for_all_cpus(int count, pgb_parallel_fn fn, void *ctx);

/* Minimum estimated serial work (in normalized ~ns work units: 1 unit ~ 1 simple pixel op)
 * needed to justify dispatching worker threads across both GCD (macOS) and pthread pool (Linux). */
#define PGB_PAR_WORK_MIN 400000ULL
bool pgb_parallel_worth(uint64_t work, int max_threads);
void pgb_parallel_for_work(int count, int max_threads, uint64_t work, pgb_parallel_fn fn, void *ctx);
void pgb_parallel_for_all_cpus_work(int count, uint64_t work, pgb_parallel_fn fn, void *ctx);

double pgb_now_s(void); /* clock for lapses of time */

bool pgb_stack_is_short(void); /* what this thread has left of it: too little to go deeper */
bool pgb_in_parallel(void); /* inside a task: what it shares out it does alone */

/* Work for the cores that the caller leaves idle meanwhile. Set the first four and leave the rest at zero;
 * pgb_async_go hands it out, once at most, and pgb_async_wait does what is left of it and waits for the rest.
 * Any pgb_parallel_for goes before it, and so does what was handed out earlier. A task may hand it out for whoever set it up, but not wait for it */
typedef struct pgb_async {
    pgb_parallel_fn fn;
    void *ctx;
    int count;
    int max_threads;
    bool gone;
    void *handle;
    atomic_int next_idx;
} pgb_async;
void pgb_async_go(pgb_async *a);
void pgb_async_wait(pgb_async *a);
void pgb_async_help(pgb_async *a); /* does what nobody has started, and does not wait for the rest */
void pgb_async_drop(pgb_async *a); /* what nobody has started is not done */

#ifdef PGB_DISPATCH_PROF
#define PGB_STR1(x) #x
#define PGB_STR(x) PGB_STR1(x)
void pgb_parallel_for_prof(int count, int max_threads, pgb_parallel_fn fn, void *ctx, const char *tag);
void pgb_parallel_for_all_cpus_prof(int count, pgb_parallel_fn fn, void *ctx, const char *tag);
void pgb_parallel_for_work_prof(int count, int max_threads, uint64_t work, pgb_parallel_fn fn, void *ctx, const char *tag);
void pgb_parallel_for_all_cpus_work_prof(int count, uint64_t work, pgb_parallel_fn fn, void *ctx, const char *tag);
void pgb_async_go_prof(pgb_async *a, const char *tag);
#ifndef PGB_THREADS_IMPL
#define pgb_parallel_for(c, m, f, x) pgb_parallel_for_prof((c), (m), (f), (x), __FILE__ ":" PGB_STR(__LINE__) ":" #f)
#define pgb_parallel_for_all_cpus(c, f, x) pgb_parallel_for_all_cpus_prof((c), (f), (x), __FILE__ ":" PGB_STR(__LINE__) ":" #f)
#define pgb_parallel_for_work(c, m, w, f, x) pgb_parallel_for_work_prof((c), (m), (w), (f), (x), __FILE__ ":" PGB_STR(__LINE__) ":" #f)
#define pgb_parallel_for_all_cpus_work(c, w, f, x) pgb_parallel_for_all_cpus_work_prof((c), (w), (f), (x), __FILE__ ":" PGB_STR(__LINE__) ":" #f)
#define pgb_async_go(a) pgb_async_go_prof((a), __FILE__ ":" PGB_STR(__LINE__) ":async")
#endif
#endif

/* ========================== 2D Affine Matrix ========================== */
/* [a b 0; c d 0; e f 1] -> x' = a*x + c*y + e, y' = b*x + d*y + f */
typedef struct pgb_mat {
    double a, b, c, d, e, f;
} pgb_mat;

static inline pgb_mat pgb_mat_ident(void) {
    return (pgb_mat){1.0, 0.0, 0.0, 1.0, 0.0, 0.0};
}

/* Pre-multiply: result(p) = m2(m1(p)), matching PDF `cm` (CTM' = M * CTM) */
static inline pgb_mat pgb_mat_mul(pgb_mat m1, pgb_mat m2) {
    pgb_mat r;
    r.a = m1.a * m2.a + m1.b * m2.c;
    r.b = m1.a * m2.b + m1.b * m2.d;
    r.c = m1.c * m2.a + m1.d * m2.c;
    r.d = m1.c * m2.b + m1.d * m2.d;
    r.e = m1.e * m2.a + m1.f * m2.c + m2.e;
    r.f = m1.e * m2.b + m1.f * m2.d + m2.f;
    return r;
}

static inline void pgb_mat_apply(pgb_mat m, double x, double y, double *ox, double *oy) {
    *ox = m.a * x + m.c * y + m.e;
    *oy = m.b * x + m.d * y + m.f;
}

/* Where pixels are in the space that something is written in: the middle of column i is at base[0] + (i + 0.5) * num[0] / den[0]
 * along x, or along y if it is turned. That of row i, with [1], along the other. A composed matrix has lost those digits */
typedef struct pgb_pixels {
    double base[2], num[2], den[2];
    bool turned;
} pgb_pixels;

static inline bool pgb_mat_invert(pgb_mat m, pgb_mat *inv) {
    double det = m.a * m.d - m.b * m.c;
    if (det == 0.0 || !isfinite(det)) return false;
    double id = 1.0 / det;
    inv->a =  m.d * id;
    inv->b = -m.b * id;
    inv->c = -m.c * id;
    inv->d =  m.a * id;
    inv->e = -(inv->a * m.e + inv->c * m.f);
    inv->f = -(inv->b * m.e + inv->d * m.f);
    return isfinite(inv->e) && isfinite(inv->f);
}

static inline double pgb_mat_scale(pgb_mat m) {
    double s1 = hypot(m.a, m.b);
    double s2 = hypot(m.c, m.d);
    return s1 > s2 ? s1 : s2;
}

/* ========================== Byte Buffer ========================== */
typedef struct pgb_buf {
    uint8_t *data;
    size_t len;
    size_t cap;
} pgb_buf;

static inline void pgb_buf_free(pgb_buf *b) {
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
}

/* Width on the page of a line of width 0: the thinnest the device can draw, one pixel (ISO 32000 §8.4.3.2) */
#define PGB_THINNEST_PX 1.0
#define PGB_MIN(a, b) ((a) < (b) ? (a) : (b))
#define PGB_MAX(a, b) ((a) > (b) ? (a) : (b))

/* ========================== DEFLATE / ZLIB ========================== */
/* Inflate single zlib or raw deflate stream to newly allocated buffer. */
int pgb_inflate_zlib(const uint8_t *src, size_t src_len,
                     uint8_t **out_data, size_t *out_len, size_t size_hint);

/* Inflate into caller-provided fixed buffer (returns decompressed bytes or -1). */
ptrdiff_t pgb_inflate_zlib_into(const uint8_t *src, size_t src_len,
                                uint8_t *dst, size_t dst_cap);

/* The first bytes of what is inflated, `want` or more if there are that many, and no more than `cap`, which has to be
 * PGB_INFLATE_SPARE more than `want`. Gives how many */
#define PGB_INFLATE_SPARE 66000u
size_t pgb_inflate_first(const uint8_t *src, size_t src_len, uint8_t *dst, size_t cap);

/* Where the data of a stream end, told by its filter, without decoding them. 0 if there are not enough yet: `at` keeps how far
 * it got, to go on from there with more. -1 if they are broken */
typedef struct pgb_data_end { uint64_t at; uint32_t codes; } pgb_data_end;
ptrdiff_t pgb_inflate_end(const uint8_t *src, size_t len, pgb_data_end *st);
/* The same for any filter an inline image may have. -2 if it is not known how to */
ptrdiff_t pgb_filter_end(const char *filter, int early_change, const uint8_t *src, size_t len, pgb_data_end *st);

/* Parallel single-stream DEFLATE with ordered streaming chunk callback.
 * Called in strict byte-offset order with completely resolved bytes!
 * Return 0 to continue, non-zero to abort. */
typedef int (*pgb_inflate_chunk_cb)(const uint8_t *data, size_t len,
                                    uint64_t byte_offset, void *ctx);

/* Thread-safe parallel chunk callback for disjoint [byte_offset, byte_offset + len) slices.
 * Invoked concurrently across workers directly from L1-resident resolved strips! */
typedef int (*pgb_inflate_par_cb)(const uint8_t *data, size_t len,
                                  uint64_t byte_offset, int worker_id, void *ctx);

int pgb_inflate_zlib_parallel_stream(const uint8_t *src, size_t src_len,
                                     int nthreads,
                                     pgb_inflate_chunk_cb cb, void *ctx);

/* Bounded-RAM pread()-backed parallel single-stream DEFLATE (keeps RSS < 120 MB on multi-GB PDFs!). */
int pgb_inflate_zlib_parallel_stream_fd(int fd, size_t file_off, size_t src_len,
                                        int nthreads,
                                        pgb_inflate_chunk_cb cb, void *ctx);

/* Parallel-consumer variants: fuse Phase 3b tainted-prefix resolution directly into L1 strips
 * with zero intermediate resolved[] allocation and zero Phase 3c serial bottleneck! */
int pgb_inflate_zlib_parallel_stream_par(const uint8_t *src, size_t src_len,
                                         int nthreads,
                                         pgb_inflate_par_cb par_cb, void *ctx);

/* Ordered wave-batch callback: delivers ALL resolved/clean segments of one decoded wave
 * at once in exact stream order so content-stream IR parses the entire ~12-17 MB wave
 * in ONE parallel pass (10x fewer thread-pool barriers, zero nested-pool stalls!).
 * `spare`, if there is one, is work for when the callback has no more use for the other cores: pgb_async_go.
 * `ahead` is who was reading this wave before its turn, or NULL. If there is one, there is only the text it has read */
typedef int (*pgb_inflate_wave_cb)(const uint8_t *const *bufs, const size_t *lens,
                                   int n_bufs, pgb_async *spare, void *ahead, void *ctx);

/* Text of a wave: bytes in their place, or, if there are symbols, what these are with the 32 KB that come before */
enum { PGB_TEXT_LUT_SZ = 33024 };
typedef struct pgb_text { uint8_t *at; const uint16_t *sym; const uint8_t *before; size_t len; } pgb_text;
void pgb_text_read(const pgb_text *t, size_t from, size_t to, uint8_t *dst);
void pgb_text_read_lut(const pgb_text *t, size_t from, size_t to, uint8_t *dst, uint8_t *lut, bool *lut_ready);

/* Who reads a wave before its turn, while the one before is being used. `chunk` gets the text chunk by chunk, in order and one
 * call at a time, but in any thread: each as soon as it is known what comes before. `left` is how many chunks come after.
 * In the end the callback of the wave gets `ahead`, or it is not to be and `drop` does */
typedef struct pgb_wave_reader {
    void (*chunk)(void *ahead, const pgb_text *t, int n, int left);
    void (*drop)(void *ahead);
    void *ahead;
} pgb_wave_reader;
/* Hands out the `spare` of a callback, to be read by that one. False if it cannot be, and nothing is done */
bool pgb_wave_read_ahead(pgb_async *spare, const pgb_wave_reader *reader);

int pgb_inflate_zlib_parallel_stream_wave(const uint8_t *src, size_t src_len,
                                          int nthreads,
                                          pgb_inflate_wave_cb wave_cb, void *ctx);

int pgb_inflate_zlib_parallel_stream_fd_wave(int fd, size_t file_off, size_t src_len,
                                             int nthreads,
                                             pgb_inflate_wave_cb wave_cb, void *ctx);

/* Is a content of this length inflated by several cores? */
bool pgb_inflate_shares_content(size_t src_len, int nthreads);

/* The same, started before its turn: its first waves are decoded by cores with nothing else to do. NULL if it cannot
 * be. Then one of these two, once */
typedef struct pgb_inflate_ahead pgb_inflate_ahead;
pgb_inflate_ahead *pgb_inflate_wave_ahead(int fd, size_t file_off, size_t src_len, int nthreads);
int pgb_inflate_ahead_run(pgb_inflate_ahead *a, pgb_inflate_wave_cb wave_cb, void *ctx);
void pgb_inflate_ahead_drop(pgb_inflate_ahead *a);

int pgb_inflate_zlib_parallel_stream_fd_par(int fd, size_t file_off, size_t src_len,
                                            int nthreads,
                                            pgb_inflate_par_cb par_cb, void *ctx);

/* 2-thread producer/consumer pipelined zlib stream (2 MB ring buffer, overlaps inflate with serial parser!). */
int pgb_inflate_zlib_pipelined_fd(int fd, size_t file_off, size_t src_len,
                                  pgb_inflate_chunk_cb cb, void *ctx);

/* Parallel single-stream DEFLATE into a single contiguous buffer (for large XRef / content streams). */
int pgb_inflate_zlib_parallel(const uint8_t *src, size_t src_len,
                              int nthreads,
                              uint8_t **out_data, size_t *out_len);

/* ========================== PDF Object Model ========================== */
typedef enum pgb_obj_type {
    PGB_OBJ_NULL = 0,
    PGB_OBJ_BOOL,
    PGB_OBJ_INT,
    PGB_OBJ_REAL,
    PGB_OBJ_NAME,
    PGB_OBJ_STRING,
    PGB_OBJ_ARRAY,
    PGB_OBJ_DICT,
    PGB_OBJ_REF,
    PGB_OBJ_STREAM
} pgb_obj_type;

typedef struct pgb_obj pgb_obj;

typedef struct pgb_kv {
    char *key;
    pgb_obj *val;
} pgb_kv;

struct pgb_obj {
    pgb_obj_type type;
    union {
        bool b;
        int64_t i;
        double r;
        char *name;
        struct { uint8_t *bytes; size_t len; } str;
        struct { pgb_obj **items; size_t len; size_t cap; } arr;
        struct { pgb_kv *items; size_t len; size_t cap; } dict;
        struct { int num; int gen; } ref;
        struct {
            pgb_obj *dict;
            size_t data_off; /* offset in file mmap */
            size_t data_len; /* raw encoded length */
            const uint8_t *mem; /* inline image data (borrowed, never encrypted); NULL when it lives in the file */
            int obj_num;
            int gen;
        } stm;
    } u;
};

/* Compact XRef storage */
typedef struct pgb_xref_entry {
    uint8_t type;   /* 0=unseen, 1=uncompressed offset, 2=in objstm, 3=explicit free tombstone */
    uint64_t f1;    /* file offset or objstm num */
    uint32_t f2;    /* gen or index in objstm */
} pgb_xref_entry;

/* Cached decompressed ObjStm */
typedef struct pgb_objstm_cache_slot {
    int stm_num;
    int n_objs;
    int first;
    int *obj_nums;
    int *obj_offs;
    uint8_t *data;
    size_t data_len;
    uint64_t last_used;
    bool cut; /* `data` is only the first part of what it holds */
} pgb_objstm_cache_slot;

/* Compact attribute side-table for /Pages nodes that override MediaBox/CropBox/Rotate/Resources */
typedef struct pgb_pnode_attr {
    double mb[4];
    double cb[4];
    int32_t res_ref;
    int16_t rotate;
    uint8_t has_mb;
    uint8_t has_cb;
    uint8_t has_rot;
} pgb_pnode_attr;

/* Compact 20-byte indexed /Pages node stored in zero-copy 64K slabs (eliminates 75% empty sparse array!)
 * attr_idx: 0 = invalid, 1 = valid with no attrs, >= 2 = valid with doc->fast_attrs[attr_idx - 2]. */
typedef struct pgb_pnode_fast {
    int32_t onum;
    int32_t page_kid;     /* direct /Page kid if leaf-like or first kid */
    int32_t next_node;    /* next /Pages kid if binary/chain */
    int32_t count;
    int32_t attr_idx;
} pgb_pnode_fast;

#define PGB_PNODE_SLAB_SHIFT 16
#define PGB_PNODE_SLAB_SIZE  (1u << PGB_PNODE_SLAB_SHIFT)
#define PGB_PNODE_SLAB_MASK  (PGB_PNODE_SLAB_SIZE - 1u)

/* Cached rendered Form XObject or Shading (exact CTM + Decode key, zero hash collisions!) */
typedef struct pgb_tex_cache_entry {
    int obj_num;
    int w, h;
    bool is_mesh;
    bool is_group;
    uint32_t page_seq;
    pgb_mat ctm;
    double decode[10];
    uint64_t look; /* of what a form inherits; 0 if nothing was set */
    uint32_t use_count;
    uint8_t *rgba; /* premultiplied RGBA8 (4 bytes/px, NULL until Theorem 9 reuse threshold reached) */
    uint8_t *drawn; /* see pgb_surface; made when it is first used again */
    bool has_ink;   /* the same */
    int ink[4];
    uint16_t *rgba16; /* optional premultiplied RGBA16 [0..65535] for isolated transparency groups */
} pgb_tex_cache_entry;

/* A form as drawn on a page, for the pages that show it again: a letterhead, a border, a watermark. It is the same
 * drawing if it goes to the same place and all it may inherit is the same */
#define PGB_KEPT_FORMS 3
typedef struct pgb_form_look {
    double lw, miter_limit;
    float fill[3], stroke[3];
    int w, h, line_cap, line_join;
    char fill_cs[64], stroke_cs[64];
} pgb_form_look;
/* An image with its mask and its colours, at the size it was left with to be laid */
enum { PGB_KEPT_IMAGES = 64 };
typedef struct pgb_kept_image {
    int num;               /* 0: there is none */
    uint32_t color, page_seq;
    bool blocks, again;    /* again: with points enough to be seen up to twice as large, for the rest of the page */
    bool all;              /* it has every sample */
    int w, h;
    double seen_w, seen_h;
    uint8_t *rgba;
    uint64_t last;
} pgb_kept_image;

typedef struct pgb_kept_form {
    int obj_num;
    bool never; /* it depends on what is under it, or on the page */
    pgb_mat ctm;
    pgb_form_look look;
    uint8_t *rgba, *drawn; /* as in pgb_surface; NULL until it is seen again */
} pgb_kept_form;

/* Cached rendered SMask (8-bit W*H, keyed by exact CTM, /BC, and /TR!) */
typedef struct pgb_smask_cache_entry {
    int obj_num;
    int w, h;
    bool is_lum;
    pgb_mat ctm;
    double bc[4];
    int bc_len;
    bool has_tr;
    int tr_obj_num;
    uint64_t tr_hash;
    uint8_t *mask;
} pgb_smask_cache_entry;

/* PDF Encryption state (ISO 32000-1 §7.6) */
typedef struct pgb_crypt {
    bool active;
    int v, r, key_bits;
    uint8_t file_key[32];
    int str_cfm, stm_cfm;
    struct { char name[32]; int cfm; } cf[8]; /* the filters of /CF, that a stream may choose by name */
    int n_cf;
    bool encrypt_metadata;
    uint8_t id0[64];
    size_t id0_len;
    int enc_obj_num;
} pgb_crypt;

#define PGB_OBJSTM_CACHE_SIZE 32
#define PGB_TEX_CACHE_MAX 256
#define PGB_SMASK_CACHE_MAX 32

#define PGB_KEPT 4096
struct pgb_doc {
    /* Tiling patterns already known to need the full interpreter, and nested cells run so far: a chain of
     * patterns that use each other several times would otherwise cost exponential time */
    int pat_general[64];
    unsigned pat_general_len;
    int nested_cells;
    uint64_t nested_area; /* pixels of the patterns within patterns */
    size_t ve_work;       /* spent on the visibility expressions of this page */
    int forms_open[1024];         /* forms being drawn, one inside another */
    int n_forms_open;
    int window_groups;            /* groups drawn only in the part that is seen, on this page */
    uint64_t inline_work;         /* what forms drawn in place have cost, on this page */
    uint64_t dissolved_work;      /* what transparency groups drawn in place have cost, on this page */
    uint64_t shape_work, shape_live; /* additional group evaluations needed by knockout ancestors */
    uint64_t lattice_work;          /* bounded extra image decodes, in sample bytes */
    bool shape_failed;
    uint32_t planes_drawn;          /* groups that needed a plane of their own, on this page */
    uint32_t forms_cut;             /* forms not drawn because they reach themselves, or for lack of stack */
    struct pgb_kept_planes *kept_planes; /* or NULL. Some of those, on this page: see kept_plane */
    struct pgb_plane_pool *plane_pool;   /* or NULL. Room of those that are over */
    struct pgb_pat_layers *pat_layers;   /* or NULL. Patterns that fill one thing after another on this page */
    struct pgb_reach *reach;
    bool reach_enabled;
    struct { int num; uint32_t page_seq; uint16_t uses; bool plain; } group_memo[128]; /* see dissolve_group */
    struct { int num; uint32_t page_seq; bool uses; } backdrop_memo[128]; /* see form_may_use_backdrop */
    struct { int num; bool names; } names_memo[64]; /* whether the content of a form names any resource */
    struct { int num; uint32_t page_seq; uint16_t uses; uint64_t place, look; } window_memo[128]; /* see group_in_place */
    int window_nesting;           /* groups being drawn in place, one inside another */
    const pgb_obj *page_res;      /* resources of the page being drawn */
    int page_obj_num;
    uint32_t page_seq;            /* incremented once per page render */
    pgb_obj *acroform;            /* loaded when the first form field is drawn */
    bool acroform_tried;
    uint8_t *map;
    size_t file_size;
    int fd;

    /* Raw XRef stream (zero-copy O(1) lookup!) OR 4-byte compact locators OR classic xref table */
    bool has_raw_xref;
    uint8_t *raw_xref;
    size_t raw_xref_len;
    int xref_w[3];
    int xref_stride;
    int xref_index_start;
    int xref_size;

    uint32_t *compact_xref;      /* 4B/entry: [31:30]=tag (0=free,1=off<1GiB,2=ord<<11|slot,3=esc) */
    uint32_t *xref_objstm_nums;  /* ord -> ObjStm object number */
    int xref_objstm_len;
    pgb_xref_entry *xref_esc;    /* lossless overflow escape table */
    int xref_esc_len;

    /* Classic XRef table fallback (and merged /Prev tables) */
    pgb_xref_entry *xref;
    int xref_cap;

    int root_num;
    int pages_root_num;
    int page_count;

    /* ObjStm LRU cache (mutex-protected) */
    pthread_mutex_t cache_mu;
    pthread_mutex_t word_mu;
    struct { size_t from, at; } words[2]; /* the last search for each word that ends a stream: from where, and where it is + 1 */
    pgb_objstm_cache_slot objstm_cache[PGB_OBJSTM_CACHE_SIZE];
    uint64_t cache_clock;

    /* Fast deep page-tree index: zero-copy 64K-node slabs + 4-byte open-addressing hash table */
    pgb_pnode_fast **fast_slabs;
    int fast_slabs_len;
    int fast_slabs_cap;
    int *fast_slab_used;
    uint32_t *fast_ht;
    uint32_t fast_ht_mask;
    int *fast_count_uniq;
    int fast_count_cap;
    pgb_pnode_attr *fast_attrs;
    int fast_attrs_len;
    int fast_attrs_cap;
    bool fast_index_built;

    /* Texture cache for Form XObjects and Shadings */
    pgb_tex_cache_entry tex_cache[PGB_TEX_CACHE_MAX];
    int tex_cache_len;
    uint64_t uid; /* never repeated: tells documents apart in what outlives them, where an address would come back as another */
    struct { int num; struct pgb_obj *obj; } kept[PGB_KEPT]; /* font objects read once and used by every string: by number, */
    const struct pgb_obj *kept_at[PGB_KEPT];                 /* and by address, each in the first free place from its own */
    int kept_len;                                            /* they stay as long as the document: half full is full */
    struct { int num; int count; double v[8]; } num_cache[128]; /* leading numbers of indirect arrays (BBox, Matrix, etc.) */
    struct { int num; struct pgb_obj *obj; } *vals; /* values behind references, see pgb_val */
    size_t vals_len, vals_cap;
    struct { double *v; int n; } *dashes; /* dash patterns too long for the graphics state */
    size_t dashes_len, dashes_cap;
    int placed_nesting; /* groups being drawn right on the pixels of the page (group_in_place) */
    int tex_nesting; /* group textures being drawn right now, one inside another */
    bool tree_open;  /* the groups being drawn now are those of a tree of layers */
    uint64_t tree_work; /* what those trees have cost, on this page */
    const struct pgb_surface *page_surf; /* the page being drawn, and where its pixels are in the space it is written in */
    pgb_mat page_to_dev;
    pgb_pixels page_pixels;
    struct { const void *on; double x[4], y[4]; } slants[32]; /* the corners of the last stencils, and of the last images drawn at an angle */
    unsigned n_slants;

    /* Masks of images, reduced to about the size they are seen at */
    struct { int num, w, h; uint8_t *data; } small_masks[8];
    int small_masks_len;
    /* Images that come again, ready to be laid: see image_kept */
    pgb_kept_image kept_images[PGB_KEPT_IMAGES];
    size_t kept_images_bytes;
    uint64_t kept_images_now;
    struct { int num; uint32_t page_seq, here; bool before; } image_uses[256];
    pgb_kept_form kept_forms[PGB_KEPT_FORMS];
    int kept_forms_next;

    /* SMask cache (avoids re-rendering identical radial/form soft masks across levels!) */
    pgb_smask_cache_entry smask_cache[PGB_SMASK_CACHE_MAX];
    int smask_cache_len;

    /* Resolved page lookup cache for last queried page */
    int last_page_idx;
    int last_page_num;
    pgb_page_box last_page_box;
    int last_res_ref;
    pgb_obj *last_res_inline;

    /* Recursion guard for cyclic object / ObjStm / indirect /Length references */
    int load_depth;

    /* Optional Content Groups (/OCProperties in Catalog) */
    int *ocg_off;
    int ocg_off_len;
    int *ocg_on;
    int ocg_on_len;
    bool ocg_base_off;

    /* Encryption state (/Encrypt in trailer) */
    pgb_crypt *crypt;

    /* Damaged-file recovery: the xref was rebuilt by scanning the whole file, and
     * page_list holds the page objects when the page tree could not be trusted. */
    bool repaired;
    bool xref_suspect;
    int *page_list;

    /* Compiled functions and colour spaces that live in indirect objects (pgb_color.c) */
    struct pgb_color_cache *color_cache;
};

/* PDF parsing & resolution */
void pgb_obj_free(pgb_obj *o);
pgb_obj *pgb_dict_get(const pgb_obj *dict, const char *key);
bool pgb_obj_as_num(const pgb_obj *o, double *out);
bool pgb_obj_as_int(const pgb_obj *o, int64_t *out);

pgb_xref_entry pgb_xref_lookup(pgb_doc *doc, int obj_num);
pgb_obj *pgb_load_obj(pgb_doc *doc, int obj_num);
pgb_obj *pgb_resolve(pgb_doc *doc, pgb_obj *o, bool *owned);
/* Like pgb_resolve, but the object stays in the document when there is room, and then its address never changes */
pgb_obj *pgb_resolve_kept(pgb_doc *doc, pgb_obj *o, bool *owned);
bool pgb_obj_is_kept(pgb_doc *doc, const pgb_obj *o);
/* A number, name, string or boolean may be written as a reference anywhere (ISO 32000-1 7.3.10). These give the value,
 * which belongs to the document and must not be freed; a reference to anything else comes back as it is */
pgb_obj *pgb_val(pgb_doc *doc, pgb_obj *o);
pgb_obj *pgb_dict_val(pgb_doc *doc, const pgb_obj *dict, const char *key);
/* Keeps a dash pattern for as long as the document is open */
const double *pgb_keep_dash(pgb_doc *doc, const double *v, int n);
/* Numbers of an array entry, direct or not. Returns how many were read; the rest of `out` stays as it was. */
/* CMYK through ICC profiles. NULL stands for the profile of DeviceCMYK */
typedef struct pgb_icc pgb_icc;
pgb_icc *pgb_icc_load_cmyk(const uint8_t *data, size_t len);
/* RGB and gray profiles made of curves and a matrix. NULL also when the result would be that of sRGB */
pgb_icc *pgb_icc_load_matrix(const uint8_t *data, size_t len, int n);
void pgb_icc_matrix(const pgb_icc *f, const double *c, float rgb[3]);
void pgb_icc_free(pgb_icc *f);
void pgb_icc_cmyk(const pgb_icc *f, const double c[4], float rgb[3]);
/* For large images: the same conversion resampled to sRGB. The table belongs to the profile */
#define PGB_CMYK_FAST 16
const float *pgb_icc_fast_table(const pgb_icc *f);
void pgb_icc_fast_cmyk(const float *table, const double c[4], float rgb[3]);

/* The interactive form of the document or NULL. It belongs to the document */
pgb_obj *pgb_acroform(pgb_doc *doc);
int pgb_dict_nums(pgb_doc *doc, const pgb_obj *dict, const char *key, double *out, int max);
bool pgb_dict_mat(pgb_doc *doc, const pgb_obj *dict, const char *key, pgb_mat *out);
pgb_obj *pgb_parse_obj_at(const uint8_t *buf, size_t len, size_t *pos);

/* Decode stream bytes (handles FlateDecode, ASCIIHex, ASCII85, RLE, LZW, CCITT, DCT, PNG Predictors). */
/* What a self-describing image codec (DCT, JPX) says about its own data: 8-bit interleaved samples */
typedef struct pgb_image_info {
    bool raw_index;         /* in: keep sample values unscaled, for Indexed colour spaces */
    int want_w, want_h;     /* in: target device extent (0 = decode full native resolution) */
    bool whole_blocks;      /* in: reduce only by what divides both sides, for no sample to be cut */
    bool want_rgba;         /* in: gray and RGB samples are colours as they are, better as opaque RGBA */
    bool rgba;              /* out: they came so. ncomp still counts those of the image */
    int w, h, ncomp;        /* out: 0 when the last filter does not describe the image */
    uint8_t *alpha;         /* out: opacity channel of the codestream, owned by the caller */
    size_t sample_limit;    /* in: optional hard intermediate limit for raw byte filters */
} pgb_image_info;
int pgb_decode_stream(pgb_doc *doc, const pgb_obj *stm_obj,
                      int nthreads, uint8_t **out_data, size_t *out_len);
int pgb_decode_image(pgb_doc *doc, const pgb_obj *stm_obj, int nthreads, pgb_image_info *info,
                     uint8_t **out_data, size_t *out_len);
bool pgb_image_self_described(pgb_doc *doc, const pgb_obj *stm_obj); /* last filter is DCT or JPX */
int pgb_decode_ascii85(const uint8_t *src, size_t len, int nthreads, uint8_t **out_data, size_t *out_len);
int pgb_decode_asciihex(const uint8_t *src, size_t len, uint8_t **out_data, size_t *out_len);
extern const uint16_t pgb_cjk_unicode[4][126 * 191];

/* Predefined CMaps (ISO 32000-1, Table 118) */
typedef struct pgb_cmap_entry {
    const char *name, *ordering;
    int16_t parent;        /* the one it starts from, or -1 */
    uint8_t wmode, n_space;
    struct { uint8_t lo[4], hi[4], n; } space[6];
    const uint8_t *packed;
    int packed_len, raw_len, n; /* n ranges */
} pgb_cmap_entry;
extern const pgb_cmap_entry pgb_cmap_entries[];
extern const int pgb_cmap_entries_len;
typedef struct pgb_predef pgb_predef;
const pgb_predef *pgb_predef_cmap(const char *name); /* NULL if there is none */
const pgb_cmap_entry *pgb_predef_entry(const pgb_predef *t);
uint32_t pgb_predef_cid(const pgb_predef *t, uint32_t code, int n);
uint32_t pgb_cid_unicode(const char *ordering, uint32_t cid); /* 0 if it is not known */
int pgb_decode_brotli(const uint8_t *src, size_t len, uint8_t **out_data, size_t *out_len);
extern const uint8_t pgb_brotli_utf8_ctx[512], pgb_brotli_affixes[217], pgb_brotli_transforms[363], pgb_brotli_words[122784];
int pgb_decode_lzw(const uint8_t *src, size_t len, int early_change,
                   uint8_t **out_data, size_t *out_len);
#define PGB_FILTER_MAX_OUT (256ULL * 1024ULL * 1024ULL) /* bytes one image or text filter may produce */

typedef struct pgb_ccitt_params {
    int k;                  /* < 0 Group 4, 0 Group 3 1-D, > 0 Group 3 2-D */
    int columns;
    bool byte_align, end_of_block, end_of_line;
} pgb_ccitt_params;
int pgb_ccitt_lines(const uint8_t *src, size_t len, const pgb_ccitt_params *p,
                    uint8_t *out, size_t stride, int rows, size_t *consumed);
int pgb_decode_ccitt(const uint8_t *src, size_t len, const pgb_ccitt_params *params,
                     int rows, bool black_is_1, uint8_t **out_data, size_t *out_len);
int pgb_decode_jbig2(const uint8_t *src, size_t len, const uint8_t *globals, size_t globals_len,
                     int width, int height, uint8_t **out_data, size_t *out_len);
int pgb_decode_dct(const uint8_t *src, size_t len, int color_transform, int nthreads,
                   pgb_image_info *info, uint8_t **out_data, size_t *out_len);
int pgb_decode_jpx(const uint8_t *src, size_t len, bool raw_index, int nthreads, pgb_image_info *info,
                   uint8_t **out_data, size_t *out_len);
bool pgb_ocg_is_hidden(const pgb_doc *doc, int ocg_num);
bool pgb_oc_dict_is_hidden(pgb_doc *doc, const pgb_obj *oc_obj);
/* pgb_decode_stream for a font program: what may come after the last table of a TrueType one is left out */
int pgb_decode_font(pgb_doc *doc, const pgb_obj *stm_obj, uint8_t **out_data, size_t *out_len);
bool pgb_stream_is_flate(pgb_doc *doc, const pgb_obj *stm_obj, int *predictor, int *colors, int *bpc, int *columns);

/* The deflated bytes of a stream whose last filter is Flate, to be inflated a piece at a time however much comes out: in the
 * file, or in memory once decrypted and out of ASCII85 or ASCIIHex */
typedef struct pgb_flate_src {
    int fd;              /* < 0: they are in `data` */
    size_t off, len;
    const uint8_t *data;
    uint8_t *own;
    int pred, colors, bpc, cols;
} pgb_flate_src;
/* False if it has another filter, or is damaged before the last one */
bool pgb_flate_open(pgb_doc *doc, const pgb_obj *stm, int nthreads, pgb_flate_src *s);
void pgb_flate_close(pgb_flate_src *s);
size_t pgb_stream_raw_len(pgb_doc *doc, const pgb_obj *stm_obj);

/* Page lookup with inherited attributes */
typedef struct pgb_page_resolved {
    int page_obj_num;
    pgb_obj *page_dict;      /* owned */
    pgb_obj *resources;      /* owned (may be from ancestor) */
    pgb_page_box box;
} pgb_page_resolved;

int pgb_resolve_page(pgb_doc *doc, int page_index, pgb_page_resolved *out);
bool pgb_repair_document(pgb_doc *doc);
void pgb_page_resolved_free(pgb_page_resolved *pr);

/* ========================== PostScript Type 4 Compiler & JIT ========================== */
typedef struct pgb_ps_func pgb_ps_func;

pgb_ps_func *pgb_ps_compile(const uint8_t *code, size_t len,
                            int n_in, int n_out,
                            const double *domain, const double *range);
void pgb_ps_free(pgb_ps_func *fn);
void pgb_ps_eval_scalar(const pgb_ps_func *fn, const double *in, double *out);
/* Batch-evaluate N points (xs[i], ys[i]) -> rgb_out[i*3 + 0..2] (or out_floats[i*n_out]). */
void pgb_ps_eval_grid_2d_rgb(const pgb_ps_func *fn,
                             const pgb_pixels *pixels, pgb_mat dom_to_there, /* NULL: dom_to_there is to the pixels */
                             int x0, int y0, /* of the first pixel of the output, and inv_mat is still from the pixel 0, 0 */
                             int w, int h, int nthreads,
                             uint8_t *out_rgba, /* premult RGBA8, alpha=255 inside domain */
                             uint16_t *out_rgba16, /* optional premult RGBA16 (NULL if unused) */
                             const uint8_t *clip_mask, /* optional pixel clip mask (NULL = all active) */
                             const double *clip_domain,
                             pgb_mat inv_mat);

/* ========================== Blend Modes & Surface ========================== */
typedef enum pgb_blend_mode {
    PGB_BM_NORMAL = 0,
    PGB_BM_MULTIPLY,
    PGB_BM_SCREEN,
    PGB_BM_DIFFERENCE,
    PGB_BM_LUMINOSITY,
    PGB_BM_HUE,
    PGB_BM_DARKEN,
    PGB_BM_LIGHTEN,
    PGB_BM_OVERLAY,
    PGB_BM_HARD_LIGHT,
    PGB_BM_SOFT_LIGHT,
    PGB_BM_COLOR_DODGE,
    PGB_BM_COLOR_BURN,
    PGB_BM_EXCLUSION,
    PGB_BM_SATURATION,
    PGB_BM_COLOR
} pgb_blend_mode;

/* 1 or -1, the side a closed polygon turns to, if it is convex; 0 if it is not. A star turns always to the same side too, but
 * goes around more than once: it also has to go up and come down only once. Turns up to `eps` count as none */
static inline int pgb_convex_turn(const double *x, const double *y, int n, double eps) {
    int turn = 0, up = 0, first = 0, flips = 0;
    for (int i = 0; i < n; i++) {
        const int j = (i + 1) % n, k = (i + 2) % n;
        const double t = (x[j] - x[i]) * (y[k] - y[j]) - (y[j] - y[i]) * (x[k] - x[j]);
        const int d = (t > eps) - (t < -eps), v = (y[j] > y[i]) - (y[j] < y[i]);
        if (d * turn < 0) return 0;
        if (d) turn = d;
        if (v && up && v != up) flips++;
        if (v) up = v;
        if (!first) first = v;
    }
    return flips + (up != first) <= 2 ? turn : 0;
}

pgb_blend_mode pgb_parse_blend_mode(const char *name);

typedef struct pgb_surface {
    int w, h;
    uint8_t *rgba; /* premultiplied RGBA8 (4 bytes/px) */
    uint8_t *clip; /* optional 1 byte/px clip mask (0..255), NULL = unclipped */
    bool is_image;   /* sampled past its border repeats the last sample. It ends sharp, or by area if it is neither upright nor turned */
    bool by_area;    /* an image that is a stencil: it covers in part the pixels that it takes in part, as a filled shape does */
    uint8_t joins;   /* which sides of it, from the first row on and with the clock, go on in another drawn before: no seam is left there */
    const uint8_t *drawn; /* or NULL. For each row, whether each block of PGB_DRAWN_PX pixels has any drawn */
    const int *ink;       /* or NULL. The box x0, y0, x1, y1 out of which there is nothing drawn */
    uint16_t *rgba16; /* optional premultiplied RGBA16 [0..65535] (8 bytes/px) */
    uint8_t hi_state; /* 0 = no rgba16, 1 = rgba16 authoritative, 2 = rgba8 authoritative */
    bool clip_bounded; /* when true and clip != NULL, clip covers [clip_x0..+clip_w) x [clip_y0..+clip_h) */
    bool clip_flat; /* with clip_bounded: all rows but the first and the last are alike, and clip has three: see pgb_clip_flat_row */
    int clip_x0, clip_y0, clip_w, clip_h;
    bool sharp_enlarge; /* image without /Interpolate: exact flat-texel box filter when enlarged */
    bool track_dirty;   /* when true, rasterizers update dirty_x0..dirty_y1 bounds on main thread */
    int dirty_x0, dirty_y0, dirty_x1, dirty_y1;
    struct pgb_mask_ref *clip_of; /* or NULL. The mask that has `clip` */
    struct pgb_inside *inside;    /* or NULL. What is painted inside the clips, where they end within a pixel: see pgb_inside.inc */
} pgb_surface;

/* For a thread about to blend over its own `n` bytes, which may be fresh from calloc. Linux gives a page that is read first as
 * a view of a common one, and a new one at the first write, for which it stops all the threads: a write that changes nothing
 * gets it at once. Elsewhere there is no need */
static inline void pgb_own_pages(void *p, size_t n) {
#if defined(__linux__)
    uint8_t *q = (uint8_t *)p;
    for (uint8_t *const end = q + n; q < end; q = (uint8_t *)(((uintptr_t)q | 4095u) + 1u)) (void)__atomic_fetch_or(q, 0, __ATOMIC_RELAXED);
#else
    (void)p; (void)n;
#endif
}

static inline void pgb_surface_dirty_reset(pgb_surface *s) {
    if (!s) return;
    s->track_dirty = true;
    s->dirty_x0 = s->w; s->dirty_y0 = s->h;
    s->dirty_x1 = 0;    s->dirty_y1 = 0;
}

static inline void pgb_surface_mark_dirty(pgb_surface *s, int x0, int y0, int x1, int y1) {
    if (PGB_LIKELY(!s || !s->track_dirty)) return;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > s->w) x1 = s->w;
    if (y1 > s->h) y1 = s->h;
    if (x0 >= x1 || y0 >= y1) return;
    if (x0 < s->dirty_x0) s->dirty_x0 = x0;
    if (y0 < s->dirty_y0) s->dirty_y0 = y0;
    if (x1 > s->dirty_x1) s->dirty_x1 = x1;
    if (y1 > s->dirty_y1) s->dirty_y1 = y1;
}

static inline void pgb_surface_mark_dirty_full(pgb_surface *s) {
    if (PGB_LIKELY(!s || !s->track_dirty)) return;
    s->dirty_x0 = 0; s->dirty_y0 = 0;
    s->dirty_x1 = s->w; s->dirty_y1 = s->h;
}

/* Which of the three rows of a flat mask that is h high has its row y */
static inline int pgb_clip_flat_row(int y, int h) { return y <= 0 ? 0 : y >= h - 1 ? 2 : 1; }

typedef struct pgb_clip_state {
    uint8_t *clip;
    bool bounded, flat;
    int x0, y0, w, h;
    struct pgb_mask_ref *of;
} pgb_clip_state;

static inline pgb_clip_state pgb_surf_save_clip(const pgb_surface *s) {
    return (pgb_clip_state){ s->clip, s->clip_bounded, s->clip_flat, s->clip_x0, s->clip_y0, s->clip_w, s->clip_h, s->clip_of };
}

static inline void pgb_surf_restore_clip(pgb_surface *s, pgb_clip_state c) {
    s->clip = c.clip;
    s->clip_bounded = c.bounded;
    s->clip_flat = c.flat;
    s->clip_x0 = c.x0;
    s->clip_y0 = c.y0;
    s->clip_w = c.w;
    s->clip_h = c.h;
    s->clip_of = c.of;
}

static inline void pgb_surf_set_clip_box(pgb_surface *s, uint8_t *data, int x0, int y0, int w, int h, bool flat) {
    s->clip = data;
    s->clip_bounded = (data != NULL);
    s->clip_flat = flat && data != NULL;
    s->clip_x0 = x0;
    s->clip_y0 = y0;
    s->clip_w = w;
    s->clip_h = h;
    s->clip_of = NULL;
}

static inline void pgb_surf_set_clip_full(pgb_surface *s, uint8_t *data) {
    s->clip = data;
    s->clip_bounded = s->clip_flat = false;
    s->clip_x0 = 0;
    s->clip_y0 = 0;
    s->clip_w = data ? s->w : 0;
    s->clip_h = data ? s->h : 0;
    s->clip_of = NULL;
}

static inline void pgb_surf_clear_clip(pgb_surface *s) {
    s->clip = NULL;
    s->clip_of = NULL;
    s->clip_bounded = s->clip_flat = false;
    s->clip_x0 = s->clip_y0 = s->clip_w = s->clip_h = 0;
}

static inline void pgb_surf_clip_bounds(const pgb_surface *s, int *x0, int *y0, int *x1, int *y1) {
    if (!s->clip || !s->clip_bounded) {
        *x0 = 0; *y0 = 0; *x1 = s->w; *y1 = s->h;
        return;
    }
    *x0 = s->clip_x0;
    *y0 = s->clip_y0;
    *x1 = s->clip_x0 + s->clip_w;
    *y1 = s->clip_y0 + s->clip_h;
}

static inline uint8_t pgb_surf_clip_px(const pgb_surface *s, int x, int y) {
    if (!s->clip) return 255u;
    if (!s->clip_bounded) return s->clip[(size_t)y * (size_t)s->w + (size_t)x];
    int rx = x - s->clip_x0, ry = y - s->clip_y0;
    if ((unsigned)rx >= (unsigned)s->clip_w || (unsigned)ry >= (unsigned)s->clip_h) return 0u;
    if (s->clip_flat) ry = pgb_clip_flat_row(ry, s->clip_h);
    return s->clip[(size_t)ry * (size_t)s->clip_w + (size_t)rx];
}

static inline const uint8_t *pgb_surf_clip_row(const pgb_surface *s, int y, int *cx0, int *cx1) {
    if (!s->clip) { *cx0 = 0; *cx1 = s->w; return NULL; }
    if (!s->clip_bounded) { *cx0 = 0; *cx1 = s->w; return s->clip + (size_t)y * (size_t)s->w; }
    int ry = y - s->clip_y0;
    if ((unsigned)ry >= (unsigned)s->clip_h || s->clip_w <= 0) { *cx0 = 0; *cx1 = 0; return NULL; }
    if (s->clip_flat) ry = pgb_clip_flat_row(ry, s->clip_h);
    *cx0 = s->clip_x0;
    *cx1 = s->clip_x0 + s->clip_w;
    return s->clip + (size_t)ry * (size_t)s->clip_w;
}

enum { PGB_DRAWN_PX = 16 };
uint8_t *pgb_surface_drawn_map(const uint8_t *rgba, int w, int h);
uint8_t *pgb_surface_drawn_map16(const uint16_t *rgba16, int w, int h);
void pgb_surface_ink(const uint8_t *rgba, const uint16_t *rgba16, int w, int h, int box[4]);

void *pgb_large_pages(void *p, size_t bytes); /* gives back p */
pgb_surface pgb_surface_create(int w, int h, uint32_t bg_rgba);
void pgb_surface_free(pgb_surface *s);
void pgb_surface_16_to_8(pgb_surface *s);
void pgb_surface_8_to_16(pgb_surface *s);

static inline void pgb_surface_begin_u8_write(pgb_surface *s) {
    if (PGB_UNLIKELY(s && s->rgba16 != NULL)) {
        if (!s->rgba) {
            size_t bytes = (size_t)s->w * (size_t)s->h * 4u;
            s->rgba = s->hi_state == 1 ? (uint8_t *)malloc(bytes) : (uint8_t *)calloc(bytes, 1);
            if (!s->rgba) return;
        }
        if (s->hi_state == 1) pgb_surface_16_to_8(s);
        s->hi_state = 2;
    }
}

void pgb_blend_row(uint8_t *dst, const uint8_t *src, int n, pgb_blend_mode bm); /* premultiplied, as pgb_composite_pixel_premul */
void pgb_composite_pixel_premul(uint8_t *dst, uint8_t sr, uint8_t sg, uint8_t sb, uint8_t sa,
                                pgb_blend_mode bm);
/* Groups that only lay other groups, blended at points: see pgb_points.inc. Matrices go between unit squares, y down */
typedef struct pgb_pt_layer {
    int node;
    int alpha;           /* 32767 is all of it */
    pgb_mat m;           /* from the group to the layer */
    pgb_blend_mode bm;
    const uint8_t *mask; /* or NULL: mw x mh over the group */
} pgb_pt_layer;
typedef struct pgb_pt_node {
    pgb_pt_layer *layers;
    int n;
    uint32_t *tex;       /* or NULL: its points, w x h, already blended */
    int w, h;
    bool smooth;         /* few of those points are at an edge: it is read between them */
} pgb_pt_node;
typedef struct pgb_pt_tree {
    pgb_pt_node *nodes;  /* each after those it lays */
    int n, mw, mh;
} pgb_pt_tree;
bool pgb_points_take(pgb_pt_node *g, uint32_t *rows, int nthreads);
bool pgb_points_keep(const pgb_pt_tree *t, pgb_pt_node *g, int w, int h, int nthreads);
void pgb_points_draw(const pgb_pt_tree *t, const pgb_pt_node *g, pgb_mat m, uint16_t *dst, int w, int h, int side, int nthreads);

void pgb_composite_surface(pgb_surface *dst, const pgb_surface *src,
                           pgb_mat src_to_dst, double alpha,
                           pgb_blend_mode bm, const uint8_t *smask, int nthreads);

/* ========================== Path & Rasterizer ========================== */
typedef struct pgb_pt {
    float x, y;
} pgb_pt;

typedef struct pgb_edge {
    float x0, y0, x1, y1;
    int8_t dir;
} pgb_edge;

typedef struct pgb_subpath {
    uint32_t start;
    uint32_t count;
    bool closed;
    int8_t sign;    /* optional pre-certified pgb_path_simple_sign in path space (-1, +1), 0 if unknown */
    uint16_t piece; /* non-zero glyph/piece id (>0): subpaths sharing piece belong to one certified unit */
} pgb_subpath;

/* Exact raw path segment (preserves unflattened cubics for analytical clip-lifetime engine) */
typedef struct pgb_raw_seg {
    uint8_t kind; /* 0=move, 1=line, 2=cubic, 3=close */
    double x0, y0, x1, y1, x2, y2, x3, y3;
} pgb_raw_seg;

/* What is lost of a curve when it becomes chords. BEND_TURN: at this point it turns, and there is no corner: a stroke is round there.
 * BEND_START, BEND_END: at this point it starts or ends, going (x, y), which is not the way of its chord */
enum { BEND_TURN, BEND_START, BEND_END };
typedef struct pgb_bend { uint32_t at, kind; float x, y; } pgb_bend;
/* Farther than this from the origin, in pixels, there is no page */
#define PGB_FAR 4194304.0

typedef struct pgb_path {
    pgb_pt *pts;
    size_t pts_len, pts_cap;
    pgb_subpath *subs;
    size_t subs_len, subs_cap;
    double cur_x, cur_y;
    double start_x, start_y;
    bool has_cur;
    bool ended; /* the last subpath is closed: what comes next starts another one, at the current point */
    pgb_raw_seg raw[64];
    int raw_len;
    bool raw_overflow;
    bool defer_flatten;
    double straight_tol; /* in units of the points: see pgb_cubic_is_straight. 0: all curves are split alike */
    double px_tol; /* set when the points are already pixels: curves are not split finer than this */
    bool has_deferred_cubics;
    pgb_bend *bends; /* in the order of the points */
    size_t n_bends, cap_bends;
    bool simple; /* known to go in and out only once anywhere: no outline meets itself or another */
    bool piled;  /* known to go around no point clockwise: see pgb_piled.inc */
    int8_t turn; /* 1 or -1: how the glyphs of this line go around. 0: there are none yet */
    size_t ring_from; /* or 0. The outlines from this one on are of a stroke: what any goes around is covered too, whatever the others say */
    bool keep_curves; /* curves are kept as they are: pts has their control points too, that start where ctl says */
    uint32_t *ctl;    /* index << 1, and 1 more if it is only one */
    size_t n_ctl, cap_ctl;
    struct pgb_shape *shape; /* of a glyph that is kept: its outline at every size (see pgb_path_take_shape), and it goes with the path */
} pgb_path;

void pgb_path_init(pgb_path *p);
void pgb_path_free(pgb_path *p);
void pgb_path_grow_pts(pgb_path *p, size_t need);
void pgb_path_room_subs(pgb_path *p, size_t need);
void pgb_path_grow_subs(pgb_path *p);
#define PGB_STRAIGHT_PX 0.004 /* straight_tol of a path, in pixels */
/* Exact collinearity test for straight-line cubics (e.g. Pluma.lado):
 * requires control points inside [0,1] chord span AND perp deviation <= min(0.004 dev px, 0.01 * chord),
 * so NO circular arc of ANY radius is ever flattened while 100% of straight cubics become O(1) lines! */
static inline bool pgb_cubic_is_straight(double x0, double y0, double x1, double y1,
                                        double x2, double y2, double x3, double y3,
                                        double flat_tol_u) {
    double dx = x3 - x0, dy = y3 - y0;
    double len2 = dx * dx + dy * dy;
    double tol2 = flat_tol_u * flat_tol_u;
    double t1 = (x1 - x0) * dx + (y1 - y0) * dy;
    double t2 = (x2 - x0) * dx + (y2 - y0) * dy;
    if (t1 < -tol2 || t1 > len2 + tol2) return false;
    if (t2 < -tol2 || t2 > len2 + tol2) return false;
    if (len2 <= tol2) {
        double r1 = (x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0);
        double r2 = (x2 - x0) * (x2 - x0) + (y2 - y0) * (y2 - y0);
        return r1 <= tol2 && r2 <= tol2;
    }
    double d1 = fabs((x1 - x0) * dy - (y1 - y0) * dx);
    double d2 = fabs((x2 - x0) * dy - (y2 - y0) * dx);
    double dm = d1 > d2 ? d1 : d2;
    double dm2 = dm * dm;
    return dm2 <= tol2 * len2 && dm2 <= 1e-4 * len2 * len2;
}

void pgb_path_curveto(pgb_path *p, double x1, double y1, double x2, double y2, double x3, double y3);
void pgb_path_ensure_flat(pgb_path *p);
void pgb_path_through(const pgb_path *path, pgb_mat m, pgb_path *out);
bool pgb_path_add_bends(pgb_path *p, const pgb_bend *b, size_t n, uint32_t from); /* their points are counted from `from` */
int pgb_path_simple_sign(const pgb_path *p);
bool pgb_path_piece_apart(const pgb_path *p, size_t prev, size_t mid, float ux, float uy, float *hi_prev, float *hi);

static inline void pgb_path_reset(pgb_path *p) {
    p->pts_len = 0; p->subs_len = 0; p->has_cur = p->ended = false;
    p->raw_len = 0; p->raw_overflow = false; p->has_deferred_cubics = false; p->simple = p->piled = false; p->ring_from = 0;
    p->n_bends = 0; p->n_ctl = 0; p->turn = 0;
}

static inline void pgb_path_moveto(pgb_path *p, double x, double y) {
    if (PGB_UNLIKELY(!p->raw_overflow)) {
        if (p->raw_len > 0 && p->raw[p->raw_len - 1].kind == 0) p->raw_len--; /* one takes the place of another right before it */
        if (p->raw_len < 64) p->raw[p->raw_len++] = (pgb_raw_seg){ 0, x, y, 0, 0, 0, 0, 0, 0 };
        else {
            if (p->defer_flatten) { pgb_path_ensure_flat(p); p->defer_flatten = false; }
            p->raw_overflow = true;
        }
    }
    if (!p->defer_flatten) {
        if (p->subs_len > 0 && p->subs[p->subs_len - 1].count == 1u && !p->subs[p->subs_len - 1].closed &&
            p->subs[p->subs_len - 1].start + 1u == p->pts_len) {
            p->subs_len--;
            p->pts_len--;
        }
        if (PGB_UNLIKELY(p->subs_len >= p->subs_cap)) pgb_path_grow_subs(p);
        if (PGB_UNLIKELY(p->pts_len >= p->pts_cap)) pgb_path_grow_pts(p, p->pts_len + 1);
        p->subs[p->subs_len++] = (pgb_subpath){ (uint32_t)p->pts_len, 1u, false, 0, 0 };
        p->pts[p->pts_len++] = (pgb_pt){ (float)x, (float)y };
    } else {
        p->has_deferred_cubics = true;
    }
    p->cur_x = p->start_x = x;
    p->cur_y = p->start_y = y;
    p->has_cur = true;
    p->ended = false;
}

static inline void pgb_path_lineto(pgb_path *p, double x, double y) {
    if (PGB_UNLIKELY(!p->has_cur)) { pgb_path_moveto(p, x, y); return; }
    if (PGB_UNLIKELY(p->ended)) pgb_path_moveto(p, p->cur_x, p->cur_y);
    if (PGB_UNLIKELY(!p->raw_overflow)) {
        if (p->raw_len < 64) p->raw[p->raw_len++] = (pgb_raw_seg){ 1, x, y, 0, 0, 0, 0, 0, 0 };
        else {
            if (p->defer_flatten) { pgb_path_ensure_flat(p); p->defer_flatten = false; }
            p->raw_overflow = true;
        }
    }
    if (!p->defer_flatten) {
        if (PGB_UNLIKELY(p->pts_len >= p->pts_cap)) pgb_path_grow_pts(p, p->pts_len + 1);
        p->pts[p->pts_len++] = (pgb_pt){ (float)x, (float)y };
        p->subs[p->subs_len - 1].count++;
    } else {
        p->has_deferred_cubics = true;
    }
    p->cur_x = x; p->cur_y = y;
}

static inline void pgb_path_close(pgb_path *p) {
    if (PGB_UNLIKELY(!p->has_cur)) return;
    if (PGB_UNLIKELY(!p->raw_overflow)) {
        if (p->raw_len < 64) p->raw[p->raw_len++] = (pgb_raw_seg){ 3, 0, 0, 0, 0, 0, 0, 0, 0 };
        else {
            if (p->defer_flatten) { pgb_path_ensure_flat(p); p->defer_flatten = false; }
            p->raw_overflow = true;
        }
    }
    if (!p->defer_flatten && p->subs_len > 0) {
        p->subs[p->subs_len - 1].closed = true;
    }
    p->cur_x = p->start_x;
    p->cur_y = p->start_y;
    p->ended = true;
}

static inline void pgb_path_rect(pgb_path *p, double x, double y, double w, double h) {
    if (PGB_UNLIKELY(!p->raw_overflow)) {
        if (p->raw_len + 5 <= 64) {
            p->raw[p->raw_len++] = (pgb_raw_seg){ 0, x, y, 0, 0, 0, 0, 0, 0 };
            p->raw[p->raw_len++] = (pgb_raw_seg){ 1, x + w, y, 0, 0, 0, 0, 0, 0 };
            p->raw[p->raw_len++] = (pgb_raw_seg){ 1, x + w, y + h, 0, 0, 0, 0, 0, 0 };
            p->raw[p->raw_len++] = (pgb_raw_seg){ 1, x, y + h, 0, 0, 0, 0, 0, 0 };
            p->raw[p->raw_len++] = (pgb_raw_seg){ 3, 0, 0, 0, 0, 0, 0, 0, 0 };
        } else {
            if (p->defer_flatten) { pgb_path_ensure_flat(p); p->defer_flatten = false; }
            p->raw_overflow = true;
        }
    }
    if (!p->defer_flatten) {
        if (PGB_UNLIKELY(p->subs_len >= p->subs_cap)) pgb_path_grow_subs(p);
        if (PGB_UNLIKELY(p->pts_len + 4 > p->pts_cap)) pgb_path_grow_pts(p, p->pts_len + 4);
        p->subs[p->subs_len++] = (pgb_subpath){ (uint32_t)p->pts_len, 4u, true, 0, 0 };
        pgb_pt *dst = p->pts + p->pts_len;
        float fx = (float)x, fy = (float)y, fx2 = (float)(x + w), fy2 = (float)(y + h);
        dst[0] = (pgb_pt){ fx, fy };
        dst[1] = (pgb_pt){ fx2, fy };
        dst[2] = (pgb_pt){ fx2, fy2 };
        dst[3] = (pgb_pt){ fx, fy2 };
        p->pts_len += 4;
    } else {
        p->has_deferred_cubics = true;
    }
    p->cur_x = p->start_x = x;
    p->cur_y = p->start_y = y;
    p->has_cur = p->ended = true;
}

/* A curve of a path that keeps them: pts[i] is its only control point, or the first of two */
static inline void pgb_path_mark_curve(pgb_path *p, size_t i, bool quadratic) {
    if (p->n_ctl == p->cap_ctl) {
        const size_t cap = p->cap_ctl * 2u + 64u;
        uint32_t *q = (uint32_t *)realloc(p->ctl, cap * sizeof(*q));
        if (!q) return;
        p->ctl = q;
        p->cap_ctl = cap;
    }
    p->ctl[p->n_ctl++] = (uint32_t)(i << 1) | quadratic;
}

/* What a nonzero fill of many shapes that cross each other covers of each pixel, 0 to 1, row by row, *stride apart (pgb_union.c).
 * NULL if it is something else, if it would take too long or without memory */
float *pgb_union_cover(const pgb_path *path, pgb_mat ctm, int W, int H, size_t *stride);

/* The outline of a glyph, as it is or with the vertices that one size needs (pgb_outline.c). In one block */
typedef struct pgb_outline {
    uint32_t n_pts, n_subs, n_ctl;
    pgb_pt *pts;
    pgb_subpath *subs;
    uint32_t *ctl; /* see pgb_path */
} pgb_outline;
typedef _Atomic(pgb_outline *) pgb_outline_at;
enum { PGB_SIZES = 72 };
/* A glyph at every size it is drawn: what is not there yet is made by whoever needs it, always the same */
typedef struct pgb_shape {
    pgb_outline *curves;
    pgb_outline_at at[PGB_SIZES];
} pgb_shape;
int pgb_size_of(double det); /* of the matrix from the outline to pixels; -1: none fits */
pgb_outline pgb_outline_of(const pgb_path *p); /* only a view */
pgb_outline *pgb_outline_keep(const pgb_path *p);
pgb_outline *pgb_outline_fit(const pgb_outline *curves, int size);
const pgb_outline *pgb_outline_publish(pgb_outline_at *at, pgb_outline *mine); /* if another was there before, it stays */
const pgb_outline *pgb_shape_at(pgb_shape *s, int size); /* NULL without memory */
void pgb_shape_free(pgb_shape *s);
void pgb_path_take_shape(pgb_path *p); /* p was made with keep_curves: it gets its shape, and the points of any other path */

/* Streaming lifetime-telescoping clip-paint engine (pgb_clip_lt.c) */
typedef struct pgb_clip_lt pgb_clip_lt;
pgb_clip_lt *pgb_clip_lt_create(int w, int h, uint32_t bg_rgba, int nthreads);
void pgb_clip_lt_free(pgb_clip_lt *lt);
bool pgb_clip_lt_is_active(const pgb_clip_lt *lt);
bool pgb_clip_lt_has_ink(const pgb_clip_lt *lt);
bool pgb_clip_lt_is_disk_mode(const pgb_clip_lt *lt);
bool pgb_clip_lt_takes_disks(const pgb_clip_lt *lt);
bool pgb_clip_lt_color(const pgb_clip_lt *lt, uint8_t color[4]); /* that of all that is inside its clips, premultiplied. False if part of it is what was there */
/* A clip that is a disk. `r` is the radius of the circle with the same area, and the outline is within `slack` of it. `bezier`: it
 * goes around it as four cubics do, each a quarter from an axis to the next: see lt_bezier_radius */
typedef struct pgb_disk { float cx, cy, r, slack; bool bezier; } pgb_disk;
bool pgb_clip_lt_certify_disk_cubics(const double *cubics_8d, int n_cubics, pgb_mat ctm, pgb_disk *disk);
bool pgb_clip_lt_add_disk(pgb_clip_lt *lt, const pgb_disk *disk, bool overlay);
bool pgb_clip_lt_paint_full(pgb_clip_lt *lt, float r, float g, float b, float alpha, pgb_blend_mode bm);
bool pgb_clip_lt_add_clip(pgb_clip_lt *lt, const pgb_path *path, pgb_mat ctm, bool overlay);
bool pgb_clip_lt_paint(pgb_clip_lt *lt, const pgb_path *path, pgb_mat ctm,
                       float r, float g, float b, float alpha, pgb_blend_mode bm);
/* Who takes the clip mask: it is asked for w * h bytes for the box at x0, y0, outside which there is nothing (all of it if
 * empty). NULL if there is no memory */
typedef struct pgb_lt_mask {
    uint8_t *(*room)(void *to, int x0, int y0, int w, int h);
    void *to;
} pgb_lt_mask;
/* Its pixels onto the surface and, if `mask` is not NULL, the clip that is left */
void pgb_clip_lt_materialize(pgb_clip_lt *lt, pgb_surface *surf, const pgb_lt_mask *mask);

/* Rasterize filled path into surface (or into 8-bit clip mask if out_mask != NULL). */
void pgb_raster_fill(pgb_surface *surf, const pgb_path *path, pgb_mat ctm,
                     bool even_odd, float r, float g, float b, float alpha,
                     pgb_blend_mode bm, const uint8_t *smask, int nthreads);
/* Refcounted CoW clip/soft-mask handle owned by pgb_render.c (retained by display-list ops). */
typedef struct pgb_mask_ref pgb_mask_ref;
pgb_mask_ref *pgb_mask_ref_retain(pgb_mask_ref *m);
void pgb_mask_ref_release(pgb_mask_ref *m);
size_t pgb_mask_ref_bytes(const pgb_mask_ref *m);

/* The pixels that a clip mask lets through in part, by rows. Whoever first needs one of the bands of rows looks for them */
enum { PGB_RIM_UP = 16, PGB_RIM_ROWS = 32 };
typedef struct pgb_rim_px { uint32_t x : 24, a : 8; } pgb_rim_px;
typedef struct pgb_rim_band { pgb_rim_px *px; uint32_t row[PGB_RIM_ROWS + 1]; } pgb_rim_band;
typedef struct pgb_rim {
    const uint8_t *of;       /* the bytes of the mask */
    uint32_t id;             /* of the clip: the same outlines cut one after another have the same */
    uint32_t up[PGB_RIM_UP]; /* those it was cut out of, the last ones, or 0 */
    int x0, y0, w, h;
    bool flat;
    pgb_rim_band *_Atomic band[];
} pgb_rim;
pgb_rim *pgb_mask_ref_rim(pgb_mask_ref *m); /* NULL if there is no memory */
/* Where the mask ends, x0 y0 x1 y1 in pixels, if it is a rectangle that covers some of them in part. NULL otherwise */
const float *pgb_mask_ref_edges(const struct pgb_mask_ref *m);
const pgb_rim_band *pgb_rim_find(pgb_rim *rim, int band);

/* Those of the row y, of those of the mask */
static inline const pgb_rim_px *pgb_rim_row(pgb_rim *rim, int y, const pgb_rim_px **end) {
    const pgb_rim_band *b = atomic_load_explicit(&rim->band[y / PGB_RIM_ROWS], memory_order_acquire);
    if (!b) b = pgb_rim_find(rim, y / PGB_RIM_ROWS);
    if (!b) return *end = NULL;
    *end = b->px + b->row[y % PGB_RIM_ROWS + 1];
    return b->px + b->row[y % PGB_RIM_ROWS];
}

void pgb_inside_begin(pgb_surface *s);
void pgb_inside_end(pgb_surface *s);
void pgb_inside_set(pgb_surface *s, const uint8_t color[4]);
struct pgb_inside_box *pgb_inside_open_box(pgb_surface *s, uint32_t id, const float box[4]);
void pgb_inside_close_box(struct pgb_inside_box *b, const uint8_t color[4]);
bool pgb_inside_get(const pgb_surface *s, int x, int y, float q[4]);
/* For a painter that knows nothing of this: between the two, the box has what is inside of the clip. NULL if there is no need */
struct pgb_inside_all *pgb_inside_open(const pgb_surface *s, const int box[4], int nthreads);
void pgb_inside_close(struct pgb_inside_all *a, int nthreads);

/* The same fill in two steps: what it takes to know what to draw, and then drawing it, some rows here and some there, as
 * long as no row is drawn twice. NULL if it is to be drawn at once. The path is not needed for the second one */
typedef struct pgb_fill_plan pgb_fill_plan;
/* Where one thread leaves the plans it makes, one after another. Emptied all at once, it keeps its memory for the next ones */
typedef struct pgb_plan_room { struct plan_block *first, *last; void *edges; size_t cap_edges; } pgb_plan_room;
void pgb_plan_room_empty(pgb_plan_room *room);
void pgb_plan_room_free(pgb_plan_room *room);
pgb_fill_plan *pgb_raster_fill_plan(pgb_surface *surf, pgb_clip_state clip, const pgb_path *path, pgb_mat ctm, bool even_odd,
                                    float r, float g, float b, float alpha, pgb_blend_mode bm, const uint8_t *smask, pgb_plan_room *room);
void pgb_raster_fill_rows(const pgb_fill_plan *f, int y0, int y1);
/* Contiguous, mask-free RGBA8 inputs to the strip compositor. */
enum { PGB_OVER_MAX = 128 };
bool pgb_over_candidate(const pgb_fill_plan *f);
bool pgb_over_strip(const pgb_fill_plan *const *plans, int n, int y0, int y1, bool independent);
#include "pgb_rank.h"
typedef struct pgb_over_map {
    int x0, y0, x1, y1;
    pgb_rank_map channels;
} pgb_over_map;
pgb_over_map *pgb_over_begin(pgb_surface *surf, const pgb_path *path, pgb_mat m,
                              float r, float g, float b, float alpha);
void pgb_over_append(pgb_over_map *t, float r, float g, float b, float alpha);
void pgb_over_apply(const pgb_over_map *t, pgb_surface *s, int y0, int y1);
void pgb_raster_fill_span(const pgb_fill_plan *f, int *y0, int *y1); /* the rows it has, none if y0 >= y1 */

typedef struct pgb_stroke_plan pgb_stroke_plan;
bool pgb_path_grow(const pgb_path *path, pgb_mat ctm, bool even_odd, double width, int cap, int join, double miter, pgb_path *out, int nthreads);
void pgb_raster_both(pgb_surface *surf, const pgb_path *path, pgb_mat ctm, bool even_odd, double width, int cap, int join, double miter,
                     float r, float g, float b, int nthreads);
pgb_stroke_plan *pgb_raster_both_plan(pgb_surface *surf, pgb_clip_state clip, const pgb_path *path, pgb_mat ctm, bool even_odd,
                                      double width, int cap, int join, double miter, float r, float g, float b,
                                      pgb_fill_plan **under, pgb_plan_room *room);
pgb_stroke_plan *pgb_raster_stroke_plan(pgb_surface *surf, pgb_clip_state clip, const pgb_path *path, pgb_mat ctm,
                                        double line_width, int line_cap, int line_join, double miter_limit,
                                        const double *dash, int dash_len, double dash_phase,
                                        float r, float g, float b, float alpha, pgb_blend_mode bm, const uint8_t *smask,
                                        pgb_plan_room *room);
void pgb_raster_stroke_rows(const pgb_stroke_plan *s, int y0, int y1);
void pgb_raster_stroke_span(const pgb_stroke_plan *s, int *y0, int *y1);

void pgb_raster_clip_mask(const pgb_path *path, pgb_mat ctm, bool even_odd,
                          int w, int h, uint8_t *mask, bool intersect);
/* Cuts an upright rectangle out of a mask that is w x h and flat (see pgb_clip_flat_row), or that would be so: false, and
 * nothing done, if it is no such rectangle or the mask would not */
bool pgb_raster_clip_mask_flat(const pgb_path *path, pgb_mat ctm, int w, int h, uint8_t *mask, bool intersect);
void pgb_raster_clip_mask_mt(const pgb_path *path, pgb_mat ctm, bool even_odd,
                             int w, int h, uint8_t *mask, bool intersect, int nthreads);

/* Batched device-space stroke segment for parallel band rasterization (guiones + abismo!) */
typedef struct pgb_stroke_seg {
    float x0, y0, x1, y1;
    float wpx;
    float miny, maxy;
    float alpha_f;      /* exact [0, 1] effective alpha/duty (no premature 8-bit quantization) */
    float fr, fg, fb;   /* exact [0, 255] unrounded RGB source color */
    uint8_t cap;
    uint8_t r, g, b, a;
    uint8_t is_micro_dash;
    uint8_t batch_seq;
} pgb_stroke_seg;

void pgb_raster_stroke_batch(pgb_surface *surf, const pgb_stroke_seg *segs, size_t n_segs, int nthreads);
/* `fine`, or NULL: a plane as large as the surface, made here when it is first of use and freed by the caller. Families of
 * strips that lie on one another round the page once for each one; this keeps what was rounded off, and it counts only
 * where the page still has what was left there */
void pgb_raster_stroke_batch_ex(pgb_surface *surf, const pgb_stroke_seg *segs, size_t n_segs,
                                int bx0, int by0, int bx1, int by1, const uint8_t *flushed,
                                uint16_t **fine, int nthreads);
/* Whether lines [0, n) may be painted a few rows at a time, any part of them after another, and the rows [y0, y1) of it */
bool pgb_stroke_segs_apart(const pgb_stroke_seg *segs, size_t n);
void pgb_raster_stroke_segs_rows(const pgb_surface *surf, pgb_clip_state clip, const pgb_stroke_seg *segs, size_t n, int y0, int y1);
/* Many strokes far thinner than a pixel; false, and nothing painted, when they have to be resolved as outlines */
/* Memory that a caller keeps from one call to the next; whoever uses it may make it grow */
typedef struct pgb_room {
    void *p;
    size_t cap;
} pgb_room;
bool pgb_raster_hairlines(pgb_surface *surf, const pgb_path *path, pgb_mat ctm, double width, bool butt,
                          float r, float g, float b, float alpha, pgb_blend_mode bm, const uint8_t *smask, int nthreads, pgb_room *room);

/* Rasterize stroked path (handles sub-pixel strokes & sub-pixel dash duty-cycle!). */
void pgb_raster_stroke(pgb_surface *surf, const pgb_path *path, pgb_mat ctm,
                       double line_width, int line_cap, int line_join,
                       double miter_limit,
                       const double *dash, int dash_len, double dash_phase,
                       float r, float g, float b, float alpha,
                       pgb_blend_mode bm, const uint8_t *smask, int nthreads);

/* Fast direct drawing for text strings (built-in Helvetica stroke/area glyph renderer). */
/* A straight line with square ends, in pixels */
void pgb_raster_segment(pgb_surface *surf, double x0, double y0, double x1, double y1, double width,
                        float r, float g, float b, float alpha, pgb_blend_mode bm, const uint8_t *smask);
void pgb_raster_text(pgb_surface *surf, const uint8_t *str, size_t len,
                     pgb_mat text_to_dev, double font_size,
                     float r, float g, float b, float alpha,
                     pgb_blend_mode bm, const uint8_t *smask);

/* TrueType bytecode VM (pgb_ttvm.c) */
typedef struct pgb_ttvm pgb_ttvm;
pgb_ttvm *pgb_ttvm_create(const uint8_t *ttf, size_t ttf_len, uint16_t upem,
                          uint32_t fpgm_off, uint32_t fpgm_len,
                          uint32_t prep_off, uint32_t prep_len,
                          uint32_t cvt_off,  uint32_t cvt_len,
                          uint32_t maxp_off, uint32_t maxp_len);
void pgb_ttvm_free(pgb_ttvm *vm);
bool pgb_ttvm_run_glyph(pgb_ttvm *vm, int ppem,
                        double *xs, double *ys, uint8_t *flags, int npts,
                        const uint16_t *end_pts, int ncontours,
                        double lsb_x, double adv_w,
                        const uint8_t *instr, size_t instr_len);

/* Embedded font text renderer (Type 3, TrueType, Type 0/CIDFontType2, CFF/Type1C, Type 1).
 * Returns true if font was handled (embedded/Type3), false to fall back to built-in stroke font. */
/* One numeric element of a TJ array (ISO 32000-1 §9.4.3): it moves the pen by -value/1000 text units once
 * `offset` bytes of the string have been shown. */
typedef struct pgb_tj_adj {
    uint32_t offset;
    double value;
} pgb_tj_adj;

/* Adjustments for the next pgb_render_font_text*() call made by this thread (sorted by offset). The call
 * consumes them, so a Type 3 glyph procedure that shows text of its own never sees them. */
void pgb_font_set_tj(const pgb_tj_adj *adj, int n);
/* The next call shows only the first code of its string. How many bytes it took is told after it */
void pgb_font_set_one_code(bool one);
size_t pgb_font_code_bytes(void);
bool pgb_font_is_vertical(pgb_doc *doc, const pgb_obj *font);
void pgb_font_cache_drop_doc(uint64_t doc_uid);

bool pgb_render_font_text(pgb_doc *doc, const pgb_obj *resources, const pgb_obj *font,
                          const uint8_t *str, size_t len,
                          double font_size, double tc, double tw, double tz, double trise,
                          pgb_mat tm, pgb_mat ctm,
                          pgb_surface *surf, float r, float g, float b, float alpha,
                          pgb_blend_mode bm, const uint8_t *smask, int render_mode,
                          double *out_adv_x, double *out_adv_y, int nthreads, int depth);

bool pgb_render_font_text_ex(pgb_doc *doc, const pgb_obj *font_dict,
                             const uint8_t *str, size_t len,
                             double font_size, double tc, double tw, double tz, double trise,
                             pgb_mat tm, pgb_mat ctm, pgb_surface *surf,
                             float fr, float fg, float fb, float fa,
                             pgb_blend_mode bm, const uint8_t *smask,
                             int render_mode, pgb_path *clip_out,
                             double *out_adv_x, double *out_adv_y);

/* Strip display list for deferred page drawing: collects text, fills, and strokes across
 * clip/soft-mask changes and replays each horizontal strip once in L2 cache. */
typedef struct pgb_later pgb_later;
pgb_later *pgb_later_new(pgb_surface *surf, int nthreads);
void pgb_later_settle(pgb_later *l);
void pgb_later_free(pgb_later *l);
/* `paper`, if there is one, is already painting the background */
typedef struct pgb_paper pgb_paper;
void pgb_later_set_clear(pgb_later *l, uint32_t bg_rgba, pgb_paper *paper);
/* The background of a large page, painted by the idle cores while its content is read. NULL if it is not worth it */
pgb_paper *pgb_paper_begin(uint8_t *rgba, int w, int h, uint32_t bg_rgba, int nthreads);
void pgb_paper_ready_all(pgb_paper *p); /* waits, and paints what is left */
void pgb_paper_give_up(pgb_paper *p); /* all of it is about to be drawn over */
void pgb_paper_free(pgb_paper *p);
void pgb_font_set_later(pgb_later *l);
void pgb_font_set_later_refs(pgb_later *l, pgb_mask_ref *clip_ref, pgb_mask_ref *smask_ref);
/* Sides that shapes painted one after another share: see pgb_seams.c */
typedef struct pgb_seams pgb_seams;
typedef struct pgb_seam {
    float x0, y0, x1, y1; /* y0 <= y1 */
    uint32_t with;        /* which shape */
    bool same;            /* both are on the same side */
    uint8_t half;         /* 1 or 2: the other one has a color on each side, and this one is on that side of it. 1: right, or above */
    bool two;             /* it is this one that has them, and the line is upright or level */
    uint8_t ink[2][4];
} pgb_seam;
typedef struct pgb_seamed { pgb_seams *m; const pgb_seam *of; size_t n; uint32_t run, shape; } pgb_seamed;
pgb_seams *pgb_seams_new(int w, int h);
void pgb_seams_free(pgb_seams *m);
void pgb_seams_take(pgb_seams *m, const pgb_surface *s, const pgb_seam *e, size_t n, uint32_t run, uint32_t shape, int y0, int y1);
void pgb_seams_give(pgb_seams *m, const pgb_surface *s, const pgb_seam *e, size_t n, const float rgb[3], uint32_t shape, int y0, int y1);

bool pgb_later_fill(pgb_later *l, const pgb_surface *surf, pgb_mask_ref *clip_ref, const pgb_path *path, pgb_mat m, bool even_odd,
                    float r, float g, float b, float alpha, pgb_blend_mode bm, const uint8_t *smask, pgb_mask_ref *smask_ref, const pgb_seamed *seamed);
/* Lines of a batch; false if they cannot wait */
/* A stack of rectangles that is composed before it is integrated (pgb_field.inc), l <= r and t <= b in pixels */
typedef struct field_ink { double c[4]; } field_ink; /* premultiplied */
typedef struct field_rect { double l,t,r,b; field_ink ink; } field_rect;
typedef struct pgb_field_plan pgb_field_plan;
pgb_field_plan *pgb_field_prepare(pgb_surface *s, const field_rect *r, int n); /* for free(). Not needed for one */
void pgb_field_rows(const pgb_field_plan *q, pgb_surface *s, const field_rect *r, int y0, int y1);
bool pgb_field_draw(pgb_surface *s, const field_rect *r, int n, int nthreads);
bool pgb_later_field(pgb_later *l, const pgb_surface *surf, const field_rect *r, int n, const pgb_seamed *seamed);
bool pgb_later_segs(pgb_later *l, const pgb_surface *surf, pgb_mask_ref *clip_ref, const pgb_stroke_seg *segs, size_t n);
/* A surface that is ready to be laid on another of 8 bits, by rows; NULL if it cannot be put off. Its pixels are not copied:
 * they go with it if they are `owned`. rows[0] == rows[1]: it falls nowhere */
typedef struct pgb_laid pgb_laid;
pgb_laid *pgb_laid_new(const pgb_surface *dst, const pgb_surface *src, bool owned, pgb_mat m, double alpha, pgb_blend_mode bm,
                       const uint8_t *smask, int rows[2], double *ns, size_t *bytes);
void pgb_laid_rows(const pgb_laid *l, int y0, int y1);
void pgb_laid_free(pgb_laid *l);
/* pgb_composite_surface, put off. False if it cannot be, and then `src` still is of whoever calls */
bool pgb_later_laid(pgb_later *l, const pgb_surface *surf, pgb_mask_ref *clip_ref, const pgb_surface *src, bool owned, pgb_mat m,
                    double alpha, pgb_blend_mode bm, const uint8_t *smask, pgb_mask_ref *smask_ref);
/* Filled and stroked with the same colour, opaque */
bool pgb_later_both(pgb_later *l, const pgb_surface *surf, pgb_mask_ref *clip_ref, const pgb_path *path, pgb_mat ctm, bool even_odd,
                    double width, int cap, int join, double miter, float r, float g, float b);
bool pgb_later_stroke(pgb_later *l, const pgb_surface *surf, pgb_mask_ref *clip_ref, const pgb_path *path, pgb_mat ctm,
                      double width, int cap, int join, double miter,
                      const double *dash, int n_dash, double phase,
                      float r, float g, float b, float alpha, pgb_blend_mode bm, const uint8_t *smask, pgb_mask_ref *smask_ref);

/* Execute a PDF content stream fragment into a surface (used by Type 3 glyph CharProcs). */
void pgb_exec_glyph_stream(pgb_doc *doc, const pgb_obj *resources,
                           const uint8_t *code, size_t clen, pgb_mat glyph_to_dev,
                           pgb_surface *surf, float r, float g, float b, float alpha,
                           pgb_blend_mode bm, const uint8_t *smask, int nthreads, int depth);

/* ========================== Mesh Shadings (Types 4, 5, 6, 7) ========================== */
int pgb_render_shading_mesh(pgb_doc *doc, const pgb_obj *sh_obj, int sh_obj_num,
                            pgb_mat ctm, pgb_surface *dst,
                            double alpha, pgb_blend_mode bm, const uint8_t *smask,
                            int nthreads);
int pgb_render_shading_type4(pgb_doc *doc, const pgb_obj *sh_obj,
                             pgb_mat ctm, pgb_surface *dst,
                             double alpha, pgb_blend_mode bm, const uint8_t *smask,
                             int nthreads);
int pgb_render_shading_type67(pgb_doc *doc, const pgb_obj *sh_obj, int sh_type,
                              pgb_mat ctm, pgb_surface *dst,
                              double alpha, pgb_blend_mode bm, const uint8_t *smask,
                              int nthreads);

/* ========================== Tiling Pattern DAG (Type 1) ========================== */
int pgb_render_tiling_pattern(pgb_doc *doc, int pat_obj_num, const pgb_obj *pat_obj,
                              pgb_mat page_to_dev, pgb_mat ctm,
                              const pgb_path *clip_path, bool even_odd,
                              float uncol_r, float uncol_g, float uncol_b,
                              pgb_surface *dst,
                              double alpha, pgb_blend_mode bm, const uint8_t *smask,
                              int nthreads, const int page[4]); /* page: where dst starts on the page, and how large that is */
void pgb_pat_layers_free(pgb_doc *doc);
/* The pixels that a path may reach, with `pad` around, within W x H. False if none */
bool pgb_path_dev_box(const pgb_path *path, pgb_mat m, double pad, int W, int H, int box[4]);

/* ========================== Giant Image & Content Renderer ========================== */
int pgb_render_page_internal(pgb_doc *doc, int page_index, int w, int h,
                             uint32_t bg_rgba, int nthreads, uint8_t *out_rgba);

int pgb_render_form_xobject(pgb_doc *doc, int form_obj_num, const pgb_obj *form_obj,
                            pgb_mat ctm, pgb_surface *dst,
                            double alpha, pgb_blend_mode bm, const uint8_t *smask,
                            int nthreads, int depth);

/* Any decimal number, with long mantissas and exponents: the uncommon part of pgb_fast_parse_double */
const uint8_t *pgb_parse_double_slow(const uint8_t *p, const uint8_t *end, double *out);

/* The powers of ten that a double holds exactly. Digits that it holds too, divided by one of them, give the double nearest to the
 * number that is written; multiplied by a tenth, which it does not hold, often the one next to it */
static const double k_pow10[23] = {
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22
};

/* Decimal numbers of up to 15 digits, which are nearly all: small, and always inlined in the loops that read them */
/* With vectors where that is faster: the server ARM cores take longer to bring the result back than to go digit by digit */
#ifndef PGB_VECTOR_NUMBERS
#define PGB_VECTOR_NUMBERS (PGB_AVX2 || (PGB_ARM64 && PGB_APPLE))
#endif
#if PGB_VECTOR_NUMBERS && (PGB_AVX2 || PGB_ARM64)
static PGB_ALWAYS_INLINE const uint8_t *pgb_fast_parse_double(const uint8_t *p, const uint8_t *end, double *out) {
    static const uint8_t k_iota[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    const uint8_t *start = p;
    if (PGB_UNLIKELY(end - p < 20)) return pgb_parse_double_slow(start, end, out);
    const bool neg = *p == '-';
    if (PGB_UNLIKELY(neg || *p == '+')) p++;
    /* Where the first two bytes that are no digits are, of 16: the point and the end, or the end and whatever */
#if PGB_ARM64
    const uint8x16_t d = vsubq_u8(vld1q_u8(p), vdupq_n_u8('0'));
    uint64_t other = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(vcgtq_u8(d, vdupq_n_u8(9))), 4)), 0) &
                     0x1111111111111111ULL;
    enum { PER_BYTE = 4 };
#else
    const __m128i d = _mm_sub_epi8(_mm_loadu_si128((const __m128i *)p), _mm_set1_epi8('0'));
    uint32_t other = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(d, _mm_set1_epi8(10)), d));
    enum { PER_BYTE = 1 };
#endif
    if (PGB_UNLIKELY(other == 0)) return pgb_parse_double_slow(start, end, out);
    const int whole = __builtin_ctzll(other) / PER_BYTE;
    int n = whole, frac = 0;
    if (PGB_LIKELY(p[whole] == '.')) {
        other &= other - 1;
        if (PGB_UNLIKELY(other == 0)) return pgb_parse_double_slow(start, end, out);
        n = __builtin_ctzll(other) / PER_BYTE;
        frac = n - whole - 1;
    }
    if (PGB_UNLIKELY(n - (n != whole) <= 0 || (p[n] | 32) == 'e')) return pgb_parse_double_slow(start, end, out);
    /* The digits against the right side, without the point and with zeros before; then each with the one next to it */
#if PGB_ARM64
    const uint8x16_t iota = vld1q_u8(k_iota);
    uint8x16_t from = vaddq_u8(iota, vdupq_n_u8((uint8_t)(n - 16)));
    if (n != whole) from = vaddq_u8(from, vcltq_u8(iota, vdupq_n_u8((uint8_t)(16 - frac))));
    const uint8x16_t t1 = vqtbl1q_u8(d, from);
    const uint16x8_t t2 = vpaddlq_u8(vmulq_u8(t1, vreinterpretq_u8_u16(vdupq_n_u16(0x010A))));
    const uint32x4_t t4 = vpaddlq_u16(vmulq_u16(t2, vreinterpretq_u16_u32(vdupq_n_u32(0x00010064))));
    const uint64x2_t t8 = vpaddlq_u32(vmulq_u32(t4, vreinterpretq_u32_u64(vdupq_n_u64(0x0000000100002710ULL))));
    const uint64_t digits = vgetq_lane_u64(t8, 0) * 100000000u + vgetq_lane_u64(t8, 1);
#else
    const __m128i iota = _mm_loadu_si128((const __m128i *)k_iota);
    __m128i t = _mm_add_epi8(iota, _mm_set1_epi8((char)(n - 16)));
    if (n != whole) t = _mm_add_epi8(t, _mm_cmpgt_epi8(_mm_set1_epi8((char)(16 - frac)), iota));
    t = _mm_maddubs_epi16(_mm_shuffle_epi8(d, t), _mm_set1_epi16(0x010A));
    t = _mm_madd_epi16(t, _mm_set1_epi32(0x00010064));
    t = _mm_madd_epi16(_mm_packus_epi32(t, t), _mm_set1_epi32(0x00012710));
    const uint64_t halves = (uint64_t)_mm_cvtsi128_si64(t);
    const uint64_t digits = (halves & 0xFFFFFFFFu) * 100000000u + (halves >> 32);
#endif
    const double v = (double)(int64_t)digits / k_pow10[frac];
    *out = neg ? -v : v;
    return p + n;
}
#else
static PGB_ALWAYS_INLINE const uint8_t *pgb_fast_parse_double(const uint8_t *p, const uint8_t *end, double *out) {
    const uint8_t *start = p;
    if (PGB_UNLIKELY(end - p < 20)) return pgb_parse_double_slow(start, end, out);
    bool neg = *p == '-';
    p += neg || *p == '+';
    const uint8_t *s0 = p;
    uint64_t mant = 0;
    unsigned d;
    while ((d = (unsigned)*p - '0') < 10u && p - s0 < 15) { mant = mant * 10u + d; p++; }
    int digits = (int)(p - s0), fdig = 0;
    if (*p == '.') {
        const uint8_t *f0 = ++p;
        while ((d = (unsigned)*p - '0') < 10u && digits + (p - f0) < 15) { mant = mant * 10u + d; p++; }
        fdig = (int)(p - f0);
    }
    if (PGB_UNLIKELY(digits + fdig == 0 || (unsigned)*p - '0' < 10u || (*p | 32) == 'e'))
        return pgb_parse_double_slow(start, end, out);
    double v = (double)mant;
    if (fdig) v /= k_pow10[fdig];
    *out = neg ? -v : v;
    return p;
}
#endif

/* A number ends at a sign in its middle, and what goes on from there up to the next word is no other number: some programs
 * write 0.00-16054709 for one that is almost nothing. p is where the number was left */
static inline const uint8_t *pgb_number_rest(const uint8_t *p, const uint8_t *end) {
    if (p < end && *p == '-') while (p < end && (((unsigned)*p - '0') < 10u || *p == '-' || *p == '.')) p++;
    return p;
}

/* Which of the 64 bytes at p are white space or controls (up to ' '): bit i for p[i]. Past the end all are */
static inline uint64_t pgb_blanks64(const uint8_t *p, const uint8_t *end) {
    uint8_t last[64];
    if (PGB_UNLIKELY(end - p < 64)) {
        memset(last, ' ', sizeof(last));
        memcpy(last, p, (size_t)(end - p));
        p = last;
    }
#if defined(__SSE2__)
    const __m128i most = _mm_set1_epi8(' ');
    uint64_t m = 0;
    for (int i = 0; i < 4; i++) {
        const __m128i x = _mm_loadu_si128((const __m128i *)(p + 16 * i));
        m |= (uint64_t)(uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_min_epu8(x, most), x)) << (16 * i);
    }
    return m;
#else
    uint64_t m = 0;
    for (int i = 0; i < 64; i++) m |= (uint64_t)(p[i] <= ' ') << i;
    return m;
#endif
}

/* Compiled functions and colour spaces (pgb_color.c) */
#define PGB_FN_MAX_OUT 32
typedef struct pgb_fn pgb_fn;
typedef struct pgb_cs pgb_cs;
typedef struct pgb_color_cache pgb_color_cache;
typedef enum pgb_cs_kind {
    PGB_CS_GRAY, PGB_CS_RGB, PGB_CS_CMYK, PGB_CS_CALGRAY, PGB_CS_CALRGB, PGB_CS_LAB,
    PGB_CS_INDEXED, PGB_CS_TINT, PGB_CS_PATTERN
} pgb_cs_kind;

pgb_fn *pgb_fn_load(pgb_doc *doc, const pgb_obj *raw);  /* function or array of functions */
void pgb_fn_free(pgb_doc *doc, pgb_fn *f);
int pgb_fn_inputs(const pgb_fn *f);
int pgb_fn_outputs(const pgb_fn *f);
void pgb_fn_eval(const pgb_fn *f, const double *in, int n_in, double *out /* [PGB_FN_MAX_OUT] */);

pgb_cs *pgb_cs_load(pgb_doc *doc, const pgb_obj *res, const pgb_obj *raw);
pgb_cs *pgb_cs_device(int ncomp); /* 1, 3 or 4 components; NULL otherwise */
void pgb_cs_free(pgb_doc *doc, pgb_cs *cs);
const pgb_icc *pgb_cs_profile(const pgb_cs *cs);
int pgb_cs_components(const pgb_cs *cs);
pgb_cs_kind pgb_cs_get_kind(const pgb_cs *cs);
/* The same where /DefaultGray, /DefaultRGB and /DefaultCMYK of the resources stand for the device spaces (8.6.5.6) */
pgb_cs *pgb_cs_load_default(pgb_doc *doc, const pgb_obj *res, const pgb_obj *raw);
/* What stands for the device space of n components, or NULL if it gives the same colours */
pgb_cs *pgb_cs_default_of(pgb_doc *doc, const pgb_obj *res, int n);
bool pgb_cs_is_none(const pgb_cs *cs); /* its colorants are all /None: painting with it leaves no mark */
const pgb_cs *pgb_cs_base(const pgb_cs *cs);
void pgb_cs_to_rgb(const pgb_cs *cs, const double *comps, float rgb[3]);
void pgb_cs_default_decode(const pgb_cs *cs, int bpc, int comp, double *d0, double *d1);
void pgb_color_cache_clear(pgb_doc *doc);

/* Substitute outlines (pgb_std_fonts.c) */
enum { PGB_STD_CFF_SANS, PGB_STD_CFF_SANS_BOLD, PGB_STD_CFF_SANS_ITALIC, PGB_STD_CFF_SANS_BOLD_ITALIC,
       PGB_STD_CFF_SERIF, PGB_STD_CFF_SERIF_BOLD, PGB_STD_CFF_SERIF_ITALIC, PGB_STD_CFF_SERIF_BOLD_ITALIC,
       PGB_STD_CFF_FIXED, PGB_STD_CFF_FIXED_BOLD, PGB_STD_CFF_SYMBOL, PGB_STD_CFF_DINGBATS,
       PGB_STD_CFF_COUNT };
typedef struct pgb_std_cff { const uint8_t *data; size_t len; } pgb_std_cff;
extern const pgb_std_cff pgb_std_cff_fonts[PGB_STD_CFF_COUNT];

#endif /* PGB_INTERNAL_H */
