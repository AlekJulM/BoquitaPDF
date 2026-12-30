#include "pgb_internal.h"

/* Compiled PDF functions (ISO 32000-1 §7.10) and colour spaces (§8.6).
 *
 * Both are read once from their PDF objects into plain structs and then evaluated without touching the
 * document again. Those that live in an indirect object are kept in the document until it is closed. */

#define FN_MAX_OUT PGB_FN_MAX_OUT
#define FN_MAX_IN 16

struct pgb_fn {
    int type;               /* 0, 2, 3, 4 or -1 for an array of functions */
    int n_in, n_out;
    double dom[FN_MAX_IN * 2];
    double rng[FN_MAX_OUT * 2];
    bool has_rng;
    /* Type 0 */
    int size[FN_MAX_IN];
    double enc[FN_MAX_IN * 2];
    double dec[FN_MAX_OUT * 2];
    float *samples;         /* normalised to 0..1 */
    struct fn_seen *seen;    /* of one between so many corners that they are worth keeping */
    /* Type 2 */
    double c0[FN_MAX_OUT], c1[FN_MAX_OUT], N;
    /* Type 3 and arrays */
    pgb_fn **subs;
    int n_subs;
    double *bounds, *sub_enc;
    /* Type 4 */
    pgb_ps_func *ps;
};

struct pgb_cs {
    pgb_cs_kind kind;
    int n;
    pgb_cs *base;           /* Indexed, Separation, DeviceN, Pattern */
    pgb_fn *tint;
    float *palette;         /* Indexed: RGB triples */
    int hival;
    double wp[3], gamma[3], mat[9], range[4];
    double adapt[9];        /* XYZ under wp -> linear sRGB */
    pgb_icc *icc;           /* CMYK: its profile, NULL for that of DeviceCMYK. RGB and gray: only if it is not like sRGB */
    bool icc_owned;
    bool none;              /* Separation and DeviceN: every colorant is /None */
};

typedef struct color_cache_entry { int num; bool is_fn; void *ptr; } color_cache_entry;
struct pgb_color_cache { color_cache_entry *e; int len, cap; };

static void fn_destroy(pgb_doc *doc, pgb_fn *f);
static void cs_destroy(pgb_doc *doc, pgb_cs *cs);

static void *cache_find(pgb_doc *doc, int num, bool is_fn) {
    void *r = NULL;
    pthread_mutex_lock(&doc->cache_mu);
    pgb_color_cache *c = doc->color_cache;
    for (int i = 0; c && i < c->len && !r; i++) {
        if (c->e[i].num == num && c->e[i].is_fn == is_fn) r = c->e[i].ptr;
    }
    pthread_mutex_unlock(&doc->cache_mu);
    return r;
}

static bool cache_owns(pgb_doc *doc, const void *ptr) {
    bool r = false;
    pthread_mutex_lock(&doc->cache_mu);
    pgb_color_cache *c = doc->color_cache;
    for (int i = 0; c && i < c->len && !r; i++) r = c->e[i].ptr == ptr;
    pthread_mutex_unlock(&doc->cache_mu);
    return r;
}

static void cache_add(pgb_doc *doc, int num, bool is_fn, void *ptr) {
    pthread_mutex_lock(&doc->cache_mu);
    if (!doc->color_cache) doc->color_cache = (pgb_color_cache *)calloc(1, sizeof(pgb_color_cache));
    pgb_color_cache *c = doc->color_cache;
    if (c && c->len == c->cap) {
        int nc = c->cap ? c->cap * 2 : 16;
        color_cache_entry *ne = (color_cache_entry *)realloc(c->e, (size_t)nc * sizeof(*ne));
        if (ne) { c->e = ne; c->cap = nc; }
    }
    if (c && c->len < c->cap) c->e[c->len++] = (color_cache_entry){ num, is_fn, ptr };
    pthread_mutex_unlock(&doc->cache_mu);
}

void pgb_color_cache_clear(pgb_doc *doc) {
    pgb_color_cache *c = doc->color_cache;
    if (!c) return;
    /* Nested objects are released by their owner only if they are not entries themselves, so the
     * cache stays in place while everything it holds is destroyed. */
    for (int i = 0; i < c->len; i++) {
        if (c->e[i].is_fn) fn_destroy(doc, (pgb_fn *)c->e[i].ptr);
        else cs_destroy(doc, (pgb_cs *)c->e[i].ptr);
    }
    doc->color_cache = NULL;
    free(c->e);
    free(c);
}

static int read_nums(pgb_doc *doc, const pgb_obj *dict, const char *key, double *out, int cap) {
    bool own = false;
    pgb_obj *a = pgb_resolve_kept(doc, pgb_dict_get(dict, key), &own);
    int n = 0;
    if (a && a->type == PGB_OBJ_ARRAY) {
        for (size_t i = 0; i < a->u.arr.len && n < cap; i++, n++) {
            bool io = false;
            pgb_obj *v = pgb_resolve(doc, a->u.arr.items[i], &io);
            pgb_obj_as_num(v, &out[n]);
            if (io) pgb_obj_free(v);
        }
    }
    if (own) pgb_obj_free(a);
    return n;
}

/* ============================================================================
 * Functions
 * ============================================================================ */
static pgb_fn *fn_load(pgb_doc *doc, const pgb_obj *raw, int depth);

/* What came out for the inputs seen last, for tables with so many inputs that it is worth keeping */
enum { SEEN = 1024 };
struct fn_seen {
    pthread_mutex_t mu;
    struct { bool used; double x[FN_MAX_IN], out[FN_MAX_OUT]; } at[SEEN];
};

static void fn_destroy(pgb_doc *doc, pgb_fn *f) {
    if (!f) return;
    for (int i = 0; i < f->n_subs; i++) pgb_fn_free(doc, f->subs[i]);
    free(f->subs);
    free(f->bounds);
    free(f->sub_enc);
    free(f->samples);
    if (f->seen) {
        pthread_mutex_destroy(&f->seen->mu);
        free(f->seen);
    }
    if (f->ps) pgb_ps_free(f->ps);
    free(f);
}

void pgb_fn_free(pgb_doc *doc, pgb_fn *f) {
    if (f && !cache_owns(doc, f)) fn_destroy(doc, f);
}

static bool fn_load_sampled(pgb_doc *doc, const pgb_obj *o, pgb_fn *f) {
    double sz[FN_MAX_IN], bps_d = 8;
    if (read_nums(doc, o, "Size", sz, f->n_in) < f->n_in || !f->has_rng) return false;
    pgb_obj_as_num(pgb_dict_val(doc, o, "BitsPerSample"), &bps_d);
    int bps = pgb_itrunc(bps_d);
    if (bps < 1 || bps > 32) return false;
    uint64_t total = (uint64_t)f->n_out;
    for (int i = 0; i < f->n_in; i++) {
        if (!(sz[i] >= 1.0) || sz[i] > 1e7) return false;
        f->size[i] = (int)sz[i];
        total *= (uint64_t)f->size[i];
        if (total > (1u << 26)) return false;
        f->enc[i * 2] = 0.0;
        f->enc[i * 2 + 1] = f->size[i] - 1;
    }
    read_nums(doc, o, "Encode", f->enc, f->n_in * 2);
    memcpy(f->dec, f->rng, sizeof(f->dec));
    read_nums(doc, o, "Decode", f->dec, f->n_out * 2);
    uint8_t *data = NULL;
    size_t len = 0;
    if (pgb_decode_stream(doc, o, 1, &data, &len) != 0) return false;
    f->samples = (float *)calloc((size_t)total, sizeof(float));
    if (f->samples) {
        double inv = 1.0 / (double)((1ULL << bps) - 1ULL);
        uint64_t bit = 0;
        for (uint64_t i = 0; i < total; i++, bit += (uint64_t)bps) {
            if ((bit + (uint64_t)bps + 7u) / 8u > len) break;
            uint64_t v = 0;
            size_t b0 = (size_t)(bit >> 3), b1 = (size_t)((bit + (uint64_t)bps - 1u) >> 3);
            for (size_t b = b0; b <= b1; b++) v = (v << 8) | data[b];
            v >>= (b1 + 1u) * 8u - (bit + (uint64_t)bps);
            f->samples[i] = (float)((double)(v & ((1ULL << bps) - 1ULL)) * inv);
        }
    }
    free(data);
    if (f->samples && f->n_in > 8 && (f->seen = (struct fn_seen *)calloc(1, sizeof(struct fn_seen))) != NULL) pthread_mutex_init(&f->seen->mu, NULL);
    return f->samples != NULL;
}

static bool fn_load_body(pgb_doc *doc, const pgb_obj *o, pgb_fn *f, int depth) {
    if (o->type == PGB_OBJ_ARRAY) {
        /* One function per colour component */
        f->type = -1;
        f->n_in = FN_MAX_IN;
        f->subs = (pgb_fn **)calloc(o->u.arr.len + 1u, sizeof(pgb_fn *));
        for (size_t i = 0; f->subs && i < o->u.arr.len && f->n_out < FN_MAX_OUT; i++) {
            pgb_fn *s = fn_load(doc, o->u.arr.items[i], depth + 1);
            if (!s) return false;
            f->subs[f->n_subs++] = s;
            f->n_out += s->n_out;
            if (s->n_in < f->n_in) f->n_in = s->n_in;
        }
        return f->n_subs > 0 && f->n_out <= FN_MAX_OUT;
    }
    int64_t type = -1;
    if (!pgb_obj_as_int(pgb_dict_val(doc, o, "FunctionType"), &type)) return false;
    f->type = (int)type;
    int nd = read_nums(doc, o, "Domain", f->dom, FN_MAX_IN * 2);
    if (nd < 2) { f->dom[0] = 0.0; f->dom[1] = 1.0; nd = 2; }
    f->n_in = nd / 2;
    int nr = read_nums(doc, o, "Range", f->rng, FN_MAX_OUT * 2);
    f->has_rng = nr >= 2;
    f->n_out = nr / 2;

    if (type == 0 && o->type == PGB_OBJ_STREAM) return fn_load_sampled(doc, o, f);
    if (type == 2) {
        f->N = 1.0;
        pgb_obj_as_num(pgb_dict_val(doc, o, "N"), &f->N);
        f->c1[0] = 1.0;
        int n0 = read_nums(doc, o, "C0", f->c0, FN_MAX_OUT);
        int n1 = read_nums(doc, o, "C1", f->c1, FN_MAX_OUT);
        f->n_out = n0 > n1 ? n0 : n1;
        if (f->n_out < 1) f->n_out = 1;
        return true;
    }
    if (type == 3) {
        bool own = false;
        pgb_obj *fa = pgb_resolve_kept(doc, pgb_dict_get(o, "Functions"), &own);
        int k = (fa && fa->type == PGB_OBJ_ARRAY && fa->u.arr.len <= 65536u) ? (int)fa->u.arr.len : 0;
        bool ok = k > 0;
        if (ok) {
            f->subs = (pgb_fn **)calloc((size_t)k, sizeof(pgb_fn *));
            f->bounds = (double *)calloc((size_t)k + 1u, sizeof(double));
            f->sub_enc = (double *)calloc((size_t)k * 2u, sizeof(double));
            ok = f->subs && f->bounds && f->sub_enc;
        }
        for (int i = 0; ok && i < k; i++) {
            pgb_fn *s = fn_load(doc, fa->u.arr.items[i], depth + 1);
            if (!s) { ok = false; break; }
            f->subs[f->n_subs++] = s;
            f->bounds[i] = f->dom[1];
            f->sub_enc[i * 2 + 1] = 1.0;
        }
        if (ok) {
            f->n_out = f->subs[0]->n_out;
            for (int i = 1; i < k; i++) if (f->subs[i]->n_out < f->n_out) f->n_out = f->subs[i]->n_out;
            read_nums(doc, o, "Bounds", f->bounds, k - 1);
            read_nums(doc, o, "Encode", f->sub_enc, k * 2);
        }
        if (own) pgb_obj_free(fa);
        return ok;
    }
    if (type == 4 && o->type == PGB_OBJ_STREAM && f->has_rng && f->n_out <= 16) {
        uint8_t *code = NULL;
        size_t len = 0;
        if (pgb_decode_stream(doc, o, 1, &code, &len) != 0) return false;
        f->ps = pgb_ps_compile(code, len, f->n_in, f->n_out, f->dom, f->rng);
        free(code);
        return f->ps != NULL;
    }
    return false;
}

/* Objects being loaded by this thread: one that reaches itself again is malformed */
static _Thread_local int g_loading[16];

static pgb_fn *fn_load(pgb_doc *doc, const pgb_obj *raw, int depth) {
    if (!raw || depth > 8) return NULL;
    int num = raw->type == PGB_OBJ_REF ? raw->u.ref.num : 0;
    for (int i = 0; num > 0 && i < depth; i++) if (g_loading[i] == num) return NULL;
    g_loading[depth] = num;
    if (num > 0) {
        pgb_fn *hit = (pgb_fn *)cache_find(doc, num, true);
        if (hit) return hit;
    }
    bool own = false;
    pgb_obj *o = pgb_resolve(doc, (pgb_obj *)raw, &own);
    pgb_fn *f = o ? (pgb_fn *)calloc(1, sizeof(pgb_fn)) : NULL;
    if (f && !fn_load_body(doc, o, f, depth)) {
        fn_destroy(doc, f);
        f = NULL;
    }
    if (own) pgb_obj_free(o);
    if (f && num > 0) cache_add(doc, num, true, f);
    return f;
}

pgb_fn *pgb_fn_load(pgb_doc *doc, const pgb_obj *raw) { return fn_load(doc, raw, 0); }

int pgb_fn_inputs(const pgb_fn *f) { return f->n_in; }
int pgb_fn_outputs(const pgb_fn *f) { return f->n_out; }

/* Between 2^n corners, those of half of the inputs for each of the other half: the weights of each are worked out once */
static void many_corners(const pgb_fn *f, size_t base, const size_t *step, const double *fr, const int *live, int n_live, double *acc) {
    double w[2][256];
    size_t at[2][256];
    const int half[3] = { 0, n_live / 2, n_live };
    for (int h = 0; h < 2; h++) {
        w[h][0] = 1.0;
        at[h][0] = 0;
        for (int k = half[h], n = 1; k < half[h + 1]; k++, n *= 2) {
            for (int c = 0; c < n; c++) {
                w[h][n + c] = w[h][c] * fr[live[k]];
                at[h][n + c] = at[h][c] + step[live[k]];
                w[h][c] *= 1.0 - fr[live[k]];
            }
        }
    }
    const int n = f->n_out, lo = 1 << half[1], hi = 1 << (n_live - half[1]);
    for (int a = 0; a < hi; a++) {
        double part[FN_MAX_OUT] = { 0 };
        for (int b = 0; b < lo; b++) {
            const float *const s = f->samples + (base + at[1][a] + at[0][b]) * (size_t)n;
            for (int j = 0; j < n; j++) part[j] += w[0][b] * (double)s[j];
        }
        for (int j = 0; j < n; j++) acc[j] += w[1][a] * part[j];
    }
}

/* Multilinear interpolation in the sample table (§7.10.2) */
static void fn_between_samples(const pgb_fn *f, const double *x, double *out) {
    int m = f->n_in;
    size_t i0[FN_MAX_IN], step[FN_MAX_IN];
    double fr[FN_MAX_IN];
    int live[FN_MAX_IN], n_live = 0;
    size_t stride = 1, base = 0;
    for (int i = 0; i < m; i++) {
        double d0 = f->dom[i * 2], d1 = f->dom[i * 2 + 1];
        double e = d1 > d0 ? f->enc[i * 2] + (x[i] - d0) / (d1 - d0) * (f->enc[i * 2 + 1] - f->enc[i * 2]) : f->enc[i * 2];
        e = pgb_clampd(e, 0.0, (double)(f->size[i] - 1));
        i0[i] = (size_t)e;
        fr[i] = e - (double)i0[i];
        step[i] = stride;
        base += i0[i] * stride;
        stride *= (size_t)f->size[i];
        if (fr[i] > 0.0) live[n_live++] = i;
    }
    int n = f->n_out;
    double acc[FN_MAX_OUT] = {0};
    if (n_live > 8) many_corners(f, base, step, fr, live, n_live, acc);
    else for (uint32_t c = 0; c < (1u << n_live); c++) {
        double w = 1.0;
        size_t at = base;
        for (int k = 0; k < n_live; k++) {
            int i = live[k];
            if (c & (1u << k)) { w *= fr[i]; at += step[i]; }
            else w *= 1.0 - fr[i];
        }
        const float *s = f->samples + at * (size_t)n;
        for (int j = 0; j < n; j++) acc[j] += w * (double)s[j];
    }
    for (int j = 0; j < n; j++) out[j] = f->dec[j * 2] + acc[j] * (f->dec[j * 2 + 1] - f->dec[j * 2]);
}

static void fn_eval_sampled(const pgb_fn *f, const double *x, double *out) {
    struct fn_seen *seen = f->n_in > 8 ? f->seen : NULL;
    if (!seen) {
        fn_between_samples(f, x, out);
        return;
    }
    uint64_t h = 14695981039346656037ull;
    for (int i = 0; i < f->n_in; i++) {
        uint64_t v;
        memcpy(&v, &x[i], 8);
        h = (h ^ v) * 1099511628211ull;
        h ^= h >> 29;
    }
    const size_t k = (size_t)(h % SEEN), nx = (size_t)f->n_in * sizeof(double), no = (size_t)f->n_out * sizeof(double);
    pthread_mutex_lock(&seen->mu);
    const bool hit = seen->at[k].used && memcmp(seen->at[k].x, x, nx) == 0;
    if (hit) memcpy(out, seen->at[k].out, no);
    pthread_mutex_unlock(&seen->mu);
    if (hit) return;
    fn_between_samples(f, x, out);
    pthread_mutex_lock(&seen->mu);
    seen->at[k].used = true;
    memcpy(seen->at[k].x, x, nx);
    memcpy(seen->at[k].out, out, no);
    pthread_mutex_unlock(&seen->mu);
}

void pgb_fn_eval(const pgb_fn *f, const double *in, int n_in, double *out) {
    if (f->type == -1) {
        int o = 0;
        for (int i = 0; i < f->n_subs && o + f->subs[i]->n_out <= FN_MAX_OUT; i++) {
            pgb_fn_eval(f->subs[i], in, n_in, out + o);
            o += f->subs[i]->n_out;
        }
        return;
    }
    double x[FN_MAX_IN];
    for (int i = 0; i < f->n_in; i++) {
        x[i] = pgb_clampd(i < n_in ? in[i] : 0.0, f->dom[i * 2], f->dom[i * 2 + 1]);
    }
    if (f->type == 0) {
        fn_eval_sampled(f, x, out);
    } else if (f->type == 2) {
        double p = f->N == 1.0 ? x[0] : pow(x[0], f->N);
        for (int j = 0; j < f->n_out; j++) out[j] = f->c0[j] + p * (f->c1[j] - f->c0[j]);
    } else if (f->type == 3) {
        int k = 0;
        while (k + 1 < f->n_subs && x[0] >= f->bounds[k]) k++;
        double a = k == 0 ? f->dom[0] : f->bounds[k - 1];
        double b = k + 1 == f->n_subs ? f->dom[1] : f->bounds[k];
        double e0 = f->sub_enc[k * 2], e1 = f->sub_enc[k * 2 + 1];
        double t = b > a ? e0 + (x[0] - a) / (b - a) * (e1 - e0) : e0;
        double tmp[FN_MAX_OUT];
        pgb_fn_eval(f->subs[k], &t, 1, tmp);
        memcpy(out, tmp, (size_t)f->n_out * sizeof(double));
    } else if (f->type == 4) {
        pgb_ps_eval_scalar(f->ps, x, out);
    }
    if (f->has_rng) {
        for (int j = 0; j < f->n_out; j++) out[j] = pgb_clampd(out[j], f->rng[j * 2], f->rng[j * 2 + 1]);
    }
}

/* ============================================================================
 * Colour spaces
 * ============================================================================ */
static void mat3_mul(const double a[9], const double b[9], double out[9]) {
    double r[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
    memcpy(out, r, sizeof(r));
}

/* Bradford adaptation from the space's white point to D65, followed by XYZ -> linear sRGB */
static void cs_build_adapt(pgb_cs *cs) {
    static const double B[9] = { 0.8951, 0.2664, -0.1614, -0.7502, 1.7135, 0.0367, 0.0389, -0.0685, 1.0296 };
    static const double Bi[9] = { 0.9869929, -0.1470543, 0.1599627, 0.4323053, 0.5183603, 0.0492912, -0.0085287, 0.0400428, 0.9684867 };
    static const double M[9] = { 3.2404542, -1.5371385, -0.4985314, -0.9692660, 1.8760108, 0.0415560, 0.0556434, -0.2040259, 1.0572252 };
    static const double D65[3] = { 0.95047, 1.0, 1.08883 };
    double s[3], d[3];
    for (int i = 0; i < 3; i++) {
        s[i] = B[i * 3] * cs->wp[0] + B[i * 3 + 1] * cs->wp[1] + B[i * 3 + 2] * cs->wp[2];
        d[i] = B[i * 3] * D65[0] + B[i * 3 + 1] * D65[1] + B[i * 3 + 2] * D65[2];
    }
    double S[9] = {0}, t[9];
    for (int i = 0; i < 3; i++) S[i * 4] = fabs(s[i]) > 1e-9 ? d[i] / s[i] : 1.0;
    mat3_mul(S, B, t);
    mat3_mul(Bi, t, t);
    mat3_mul(M, t, cs->adapt);
}

static float srgb_encode(double c) {
    if (c <= 0.0) return 0.0f;
    if (c >= 1.0) return 1.0f;
    return (float)(c <= 0.0031308 ? 12.92 * c : 1.055 * pow(c, 1.0 / 2.4) - 0.055);
}

static void xyz_to_rgb(const pgb_cs *cs, double X, double Y, double Z, float rgb[3]) {
    for (int i = 0; i < 3; i++) {
        rgb[i] = srgb_encode(cs->adapt[i * 3] * X + cs->adapt[i * 3 + 1] * Y + cs->adapt[i * 3 + 2] * Z);
    }
}

void pgb_cs_to_rgb(const pgb_cs *cs, const double *c, float rgb[3]) {
    switch (cs->kind) {
    case PGB_CS_GRAY:
        if (cs->icc) { pgb_icc_matrix(cs->icc, c, rgb); break; }
        rgb[0] = rgb[1] = rgb[2] = (float)pgb_clampd(c[0], 0.0, 1.0);
        break;
    case PGB_CS_RGB:
        if (cs->icc) { pgb_icc_matrix(cs->icc, c, rgb); break; }
        for (int i = 0; i < 3; i++) rgb[i] = (float)pgb_clampd(c[i], 0.0, 1.0);
        break;
    case PGB_CS_CMYK:
        pgb_icc_cmyk(cs->icc, c, rgb);
        break;
    case PGB_CS_CALGRAY: {
        double y = pow(pgb_clampd(c[0], 0.0, 1.0), cs->gamma[0]);
        rgb[0] = rgb[1] = rgb[2] = srgb_encode(y);
        break;
    }
    case PGB_CS_CALRGB: {
        double a[3];
        for (int i = 0; i < 3; i++) a[i] = pow(pgb_clampd(c[i], 0.0, 1.0), cs->gamma[i]);
        const double *m = cs->mat;
        xyz_to_rgb(cs, m[0] * a[0] + m[3] * a[1] + m[6] * a[2],
                       m[1] * a[0] + m[4] * a[1] + m[7] * a[2],
                       m[2] * a[0] + m[5] * a[1] + m[8] * a[2], rgb);
        break;
    }
    case PGB_CS_LAB: {
        double M = (pgb_clampd(c[0], 0.0, 100.0) + 16.0) / 116.0;
        double f[3] = { M + pgb_clampd(c[1], cs->range[0], cs->range[1]) / 500.0, M,
                        M - pgb_clampd(c[2], cs->range[2], cs->range[3]) / 200.0 };
        for (int i = 0; i < 3; i++) {
            f[i] = f[i] >= 6.0 / 29.0 ? f[i] * f[i] * f[i] : (108.0 / 841.0) * (f[i] - 4.0 / 29.0);
        }
        xyz_to_rgb(cs, cs->wp[0] * f[0], cs->wp[1] * f[1], cs->wp[2] * f[2], rgb);
        break;
    }
    case PGB_CS_INDEXED: {
        int i = c[0] > 0.0 ? pgb_itrunc(c[0] + 0.5) : 0;
        if (i > cs->hival) i = cs->hival;
        memcpy(rgb, cs->palette + i * 3, 3u * sizeof(float));
        break;
    }
    case PGB_CS_TINT: {
        double alt[FN_MAX_OUT] = {0};
        pgb_fn_eval(cs->tint, c, cs->n, alt);
        pgb_cs_to_rgb(cs->base, alt, rgb);
        break;
    }
    default:
        rgb[0] = rgb[1] = rgb[2] = 0.0f;
    }
}

const pgb_icc *pgb_cs_profile(const pgb_cs *cs) { return cs->icc; }
int pgb_cs_components(const pgb_cs *cs) { return cs->n; }
pgb_cs_kind pgb_cs_get_kind(const pgb_cs *cs) { return cs->kind; }
bool pgb_cs_is_none(const pgb_cs *cs) { return cs->none || (cs->kind == PGB_CS_INDEXED && cs->base && cs->base->none); }
const pgb_cs *pgb_cs_base(const pgb_cs *cs) { return cs->base; }

/* Default /Decode of an image in this space (Table 90) */
void pgb_cs_default_decode(const pgb_cs *cs, int bpc, int comp, double *d0, double *d1) {
    *d0 = 0.0;
    *d1 = 1.0;
    if (cs->kind == PGB_CS_INDEXED) {
        *d1 = (double)((1u << bpc) - 1u);
    } else if (cs->kind == PGB_CS_LAB) {
        if (comp == 0) *d1 = 100.0;
        else { *d0 = cs->range[comp * 2 - 2]; *d1 = cs->range[comp * 2 - 1]; }
    }
}

static pgb_cs *cs_load(pgb_doc *doc, const pgb_obj *res, const pgb_obj *raw, int depth);

static void cs_destroy(pgb_doc *doc, pgb_cs *cs) {
    if (!cs) return;
    pgb_cs_free(doc, cs->base);
    pgb_fn_free(doc, cs->tint);
    free(cs->palette);
    if (cs->icc_owned) pgb_icc_free(cs->icc);
    free(cs);
}

void pgb_cs_free(pgb_doc *doc, pgb_cs *cs) {
    if (cs && !cache_owns(doc, cs)) cs_destroy(doc, cs);
}

enum { CS_DEFAULTS = 256 }; /* added to the depth */

static bool cs_set_device(pgb_cs *cs, const char *nm) {
    if (!strcmp(nm, "DeviceGray") || !strcmp(nm, "G") || !strcmp(nm, "CalGray")) { cs->kind = PGB_CS_GRAY; cs->n = 1; }
    else if (!strcmp(nm, "DeviceRGB") || !strcmp(nm, "RGB") || !strcmp(nm, "CalRGB")) { cs->kind = PGB_CS_RGB; cs->n = 3; }
    else if (!strcmp(nm, "DeviceCMYK") || !strcmp(nm, "CMYK")) { cs->kind = PGB_CS_CMYK; cs->n = 4; }
    else if (!strcmp(nm, "Pattern")) { cs->kind = PGB_CS_PATTERN; cs->n = 0; }
    else return false;
    return true;
}

static bool cs_load_indexed(pgb_doc *doc, const pgb_obj *res, const pgb_obj *a, pgb_cs *cs, int depth) {
    if (a->u.arr.len < 4 || !(cs->base = cs_load(doc, res, a->u.arr.items[1], depth + 1))) return false;
    if (cs->base->kind == PGB_CS_INDEXED || cs->base->n < 1) return false;
    int64_t hi = 0;
    bool ho = false;
    pgb_obj *h = pgb_resolve(doc, a->u.arr.items[2], &ho);
    pgb_obj_as_int(h, &hi);
    if (ho) pgb_obj_free(h);
    cs->n = 1;
    cs->hival = hi < 0 ? 0 : (hi > 255 ? 255 : (int)hi);
    cs->palette = (float *)calloc((size_t)(cs->hival + 1) * 3u, sizeof(float));
    if (!cs->palette) return false;
    bool lo = false;
    pgb_obj *lk = pgb_resolve(doc, a->u.arr.items[3], &lo);
    const uint8_t *b = NULL;
    uint8_t *owned = NULL;
    size_t len = 0;
    if (lk && lk->type == PGB_OBJ_STRING) { b = lk->u.str.bytes; len = lk->u.str.len; }
    else if (lk && lk->type == PGB_OBJ_STREAM && pgb_decode_stream(doc, lk, 1, &owned, &len) == 0) b = owned;
    int bn = cs->base->n;
    for (int i = 0; i <= cs->hival; i++) {
        double v[PGB_FN_MAX_OUT] = {0};
        for (int k = 0; k < bn; k++) {
            double d0, d1;
            size_t at = (size_t)i * (size_t)bn + (size_t)k;
            pgb_cs_default_decode(cs->base, 8, k, &d0, &d1);
            v[k] = d0 + (at < len ? b[at] / 255.0 : 0.0) * (d1 - d0);
        }
        pgb_cs_to_rgb(cs->base, v, cs->palette + i * 3);
    }
    free(owned);
    if (lo) pgb_obj_free(lk);
    return true;
}

/* The profile of an ICCBased space, read once per document. It is kept in the cache inside a space of its own, under the
 * number of its stream with the sign changed */
static pgb_icc *icc_of_stream(pgb_doc *doc, const pgb_obj *raw, pgb_obj *stm, int n) {
    const int num = raw->type == PGB_OBJ_REF ? raw->u.ref.num : 0;
    if (num <= 0 || !doc || !stm || stm->type != PGB_OBJ_STREAM) return NULL;
    pgb_cs *hold = (pgb_cs *)cache_find(doc, -num, false);
    if (hold) return hold->n == n ? hold->icc : NULL;
    hold = (pgb_cs *)calloc(1, sizeof(pgb_cs));
    if (!hold) return NULL;
    uint8_t *data = NULL;
    size_t len = 0;
    if (pgb_decode_stream(doc, stm, 1, &data, &len) == 0) {
        hold->icc = n == 4 ? pgb_icc_load_cmyk(data, len) : pgb_icc_load_matrix(data, len, n);
    }
    free(data);
    hold->icc_owned = true;
    hold->n = n;
    cache_add(doc, -num, false, hold);
    return hold->icc;
}

static bool cs_load_array(pgb_doc *doc, const pgb_obj *res, const pgb_obj *a, pgb_cs *cs, int depth) {
    if (a->u.arr.len < 1 || a->u.arr.items[0]->type != PGB_OBJ_NAME) return false;
    const char *tag = a->u.arr.items[0]->u.name;
    if (!strcmp(tag, "Indexed") || !strcmp(tag, "I")) {
        cs->kind = PGB_CS_INDEXED;
        return cs_load_indexed(doc, res, a, cs, depth);
    }
    if (!strcmp(tag, "Pattern")) {
        cs->kind = PGB_CS_PATTERN;
        if (a->u.arr.len >= 2) cs->base = cs_load(doc, res, a->u.arr.items[1], depth + 1);
        return true;
    }
    if (!strcmp(tag, "Separation") || !strcmp(tag, "DeviceN")) {
        if (a->u.arr.len < 4) return false;
        cs->kind = PGB_CS_TINT;
        cs->n = 1;
        if (tag[0] == 'S') {
            const pgb_obj *name = pgb_val(doc, a->u.arr.items[1]);
            cs->none = name && name->type == PGB_OBJ_NAME && strcmp(name->u.name, "None") == 0;
        } else {
            bool no = false;
            pgb_obj *names = pgb_resolve(doc, a->u.arr.items[1], &no);
            if (names && names->type == PGB_OBJ_ARRAY) cs->n = (int)(names->u.arr.len > 32u ? 32u : names->u.arr.len);
            cs->none = names && names->type == PGB_OBJ_ARRAY && names->u.arr.len > 0;
            for (size_t i = 0; cs->none && i < names->u.arr.len; i++) {
                const pgb_obj *name = pgb_val(doc, names->u.arr.items[i]);
                cs->none = name && name->type == PGB_OBJ_NAME && strcmp(name->u.name, "None") == 0;
            }
            if (no) pgb_obj_free(names);
        }
        cs->base = cs_load(doc, res, a->u.arr.items[2], depth + 1);
        cs->tint = pgb_fn_load(doc, a->u.arr.items[3]);
        return cs->n > 0 && cs->base && cs->base->n > 0 && cs->tint && cs->tint->n_out >= cs->base->n;
    }
    bool own = false;
    pgb_obj *d = a->u.arr.len >= 2 ? pgb_resolve(doc, a->u.arr.items[1], &own) : NULL;
    bool ok = false;
    if (!strcmp(tag, "ICCBased")) {
        int64_t n = 0;
        pgb_obj_as_int(pgb_dict_val(doc, d, "N"), &n);
        pgb_obj *alt = pgb_dict_get(d, "Alternate");
        pgb_cs *ac = alt ? cs_load(doc, res, alt, depth + 1) : NULL;
        if (ac && ac->kind == PGB_CS_LAB && n == 3) {
            /* A profile whose data space is Lab: its alternate says how to read it */
            *cs = *ac;
            ok = true;
        } else {
            if (n != 1 && n != 3 && n != 4 && ac) n = ac->n;
            ok = cs_set_device(cs, n == 1 ? "G" : (n == 4 ? "CMYK" : "RGB"));
            if (ok) cs->icc = icc_of_stream(doc, a->u.arr.items[1], d, cs->n);
        }
        pgb_cs_free(doc, ac);
    } else if (d && (!strcmp(tag, "CalRGB") || !strcmp(tag, "CalGray") || !strcmp(tag, "Lab"))) {
        static const double id[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
        static const double r0[4] = { -100, 100, -100, 100 };
        cs->wp[0] = 0.95047; cs->wp[1] = 1.0; cs->wp[2] = 1.08883;
        for (int i = 0; i < 3; i++) cs->gamma[i] = 1.0;
        memcpy(cs->mat, id, sizeof(id));
        memcpy(cs->range, r0, sizeof(r0));
        read_nums(doc, d, "WhitePoint", cs->wp, 3);
        cs->n = 3;
        if (tag[0] == 'L') {
            cs->kind = PGB_CS_LAB;
            read_nums(doc, d, "Range", cs->range, 4);
        } else if (tag[3] == 'G') {
            cs->kind = PGB_CS_CALGRAY;
            cs->n = 1;
            pgb_obj_as_num(pgb_dict_val(doc, d, "Gamma"), &cs->gamma[0]);
        } else {
            cs->kind = PGB_CS_CALRGB;
            read_nums(doc, d, "Gamma", cs->gamma, 3);
            read_nums(doc, d, "Matrix", cs->mat, 9);
        }
        cs_build_adapt(cs);
        ok = true;
    } else {
        ok = cs_set_device(cs, tag);
    }
    if (own) pgb_obj_free(d);
    return ok;
}

static pgb_cs *cs_load(pgb_doc *doc, const pgb_obj *res, const pgb_obj *raw, int depth) {
    if (!raw || (depth & 255) > 8) return NULL;
    /* With default spaces it depends on the resources too, so it is not kept under its number */
    int num = raw->type == PGB_OBJ_REF && !(depth & CS_DEFAULTS) ? raw->u.ref.num : 0;
    if (num > 0) {
        pgb_cs *hit = (pgb_cs *)cache_find(doc, num, false);
        if (hit) return hit;
    }
    bool own = false;
    pgb_obj *o = pgb_resolve(doc, (pgb_obj *)raw, &own);
    if (!o) return NULL;
    pgb_cs *cs = (pgb_cs *)calloc(1, sizeof(pgb_cs));
    bool ok = false;
    if (cs && o->type == PGB_OBJ_NAME) {
        ok = cs_set_device(cs, o->u.name);
        if (ok && res && (depth & CS_DEFAULTS) && cs->n > 0) {
            pgb_cs *other = pgb_cs_default_of(doc, res, cs->n);
            if (other) { cs_destroy(doc, cs); cs = other; }
        }
        if (!ok && res) {
            bool ro = false;
            pgb_obj *csd = pgb_resolve(doc, pgb_dict_get(res, "ColorSpace"), &ro);
            pgb_obj *hit = csd ? pgb_dict_get(csd, o->u.name) : NULL;
            free(cs);
            cs = hit ? cs_load(doc, res, hit, depth + 1) : NULL;
            if (ro) pgb_obj_free(csd);
            if (!hit && doc && doc->page_res && doc->page_res != res) cs = cs_load(doc, doc->page_res, o, depth); /* a form may leave it to its page */
            if (own) pgb_obj_free(o);
            return cs;
        }
    } else if (cs && o->type == PGB_OBJ_ARRAY) {
        ok = cs_load_array(doc, res, o, cs, depth);
    }
    if (own) pgb_obj_free(o);
    if (!ok) { cs_destroy(doc, cs); return NULL; }
    if (num > 0) cache_add(doc, num, false, cs);
    return cs;
}

pgb_cs *pgb_cs_device(int ncomp) {
    pgb_obj name;
    memset(&name, 0, sizeof(name));
    name.type = PGB_OBJ_NAME;
    name.u.name = ncomp == 1 ? "DeviceGray" : ncomp == 3 ? "DeviceRGB" : "DeviceCMYK";
    return ncomp == 1 || ncomp == 3 || ncomp == 4 ? cs_load(NULL, NULL, &name, 0) : NULL;
}
pgb_cs *pgb_cs_load(pgb_doc *doc, const pgb_obj *res, const pgb_obj *raw) { return cs_load(doc, res, raw, 0); }
pgb_cs *pgb_cs_load_default(pgb_doc *doc, const pgb_obj *res, const pgb_obj *raw) { return cs_load(doc, res, raw, CS_DEFAULTS); }

pgb_cs *pgb_cs_default_of(pgb_doc *doc, const pgb_obj *res, int n) {
    bool own = false;
    pgb_obj *spaces = res ? pgb_resolve(doc, pgb_dict_get(res, "ColorSpace"), &own) : NULL;
    const pgb_obj *o = spaces && spaces->type == PGB_OBJ_DICT
        ? pgb_dict_get(spaces, n == 1 ? "DefaultGray" : n == 3 ? "DefaultRGB" : "DefaultCMYK") : NULL;
    pgb_cs *cs = o ? cs_load(doc, NULL, o, 0) : NULL; /* a device space in there is the device's */
    const bool same = cs && !cs->icc && (cs->kind == PGB_CS_GRAY || cs->kind == PGB_CS_RGB || cs->kind == PGB_CS_CMYK);
    if (cs && (same || cs->n != n || cs->kind == PGB_CS_PATTERN || cs->kind == PGB_CS_INDEXED || cs->kind == PGB_CS_LAB)) {
        pgb_cs_free(doc, cs);
        cs = NULL;
    }
    if (own) pgb_obj_free(spaces);
    return cs;
}
