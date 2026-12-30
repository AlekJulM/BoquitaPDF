#include "pgb_internal.h"
#include "pgb_cmyk_profile.h"

/* Colours to sRGB through ICC profiles (ICC.1:2010). Supports AToB LUT tags (lut8, lut16, lutAToB)
 * for Gray, RGB, and CMYK profiles with Lab or XYZ PCS, plus TRC/matrix profiles for Gray and RGB. */

#define ICC_CURVE 1024

struct pgb_icc {
    int n_in;               /* 1 (Gray), 3 (RGB), or 4 (CMYK) */
    bool is_lut;            /* true: AToB LUT pipeline; false: TRC + optional 3x3 matrix */
    bool pcs_xyz;           /* true: PCS is D50 XYZ (u1Fixed15); false: PCS is D50 Lab */
    int grid[4];            /* points of the table along each input channel */
    float *in[4];           /* ICC_CURVE + 1 samples each */
    float *clut;            /* three values per point, 0..1 */
    float *mid[3];          /* curves before the matrix, or NULL */
    float *out[3];
    bool has_mat;
    double mat[12];         /* 3x3 matrix (+ 3 offsets for mAB); for RGB matrix profiles, device to linear sRGB */
    double l_max, ab_max;   /* what 1.0 means in L*, and in a* and b* (which start at -128) */
    double black;           /* Y of the darkest neutral of the device: it becomes the black of the screen */
    float *fast;            /* PGB_CMYK_FAST^4 sRGB points, built for the first large image */
    pthread_mutex_t mu;
};

static inline uint32_t be16(const uint8_t *p) { return (uint32_t)p[0] << 8 | p[1]; }
static inline uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }
static inline double s15f16(const uint8_t *p) { return (double)(int32_t)be32(p) / 65536.0; }

static inline float curve_at(const float *t, float x) {
    if (!(x > 0.0f)) return t[0];
    if (x >= 1.0f) return t[ICC_CURVE];
    float f = x * ICC_CURVE;
    int i = (int)f;
    return t[i] + (f - (float)i) * (t[i + 1] - t[i]);
}

/* Resamples `n` values of 1 or 2 bytes */
static float *curve_from_table(const uint8_t *p, size_t n, int bytes) {
    float *t = n >= 1 ? (float *)malloc((ICC_CURVE + 1) * sizeof(float)) : NULL;
    for (int i = 0; t && i <= ICC_CURVE; i++) {
        double at = (double)i * (double)(n - 1) / ICC_CURVE;
        size_t k = (size_t)at, k1 = k + 1 < n ? k + 1 : k;
        double a = bytes == 1 ? p[k] / 255.0 : be16(p + 2 * k) / 65535.0;
        double b = bytes == 1 ? p[k1] / 255.0 : be16(p + 2 * k1) / 65535.0;
        t[i] = (float)(a + (at - (double)k) * (b - a));
    }
    return t;
}

/* A 'curv' or 'para' element. Leaves in *used what it takes, padded to four bytes */
static float *curve_element(const uint8_t *p, size_t len, size_t *used) {
    if (len < 12) return NULL;
    if (memcmp(p, "curv", 4) == 0) {
        size_t n = be32(p + 8);
        if (n > (len - 12) / 2) return NULL;
        *used = (12 + 2 * n + 3) & ~(size_t)3;
        if (n >= 2) return curve_from_table(p + 12, n, 2);
        double g = n == 1 ? be16(p + 12) / 256.0 : 1.0;
        float *t = (float *)malloc((ICC_CURVE + 1) * sizeof(float));
        for (int i = 0; t && i <= ICC_CURVE; i++) t[i] = (float)pow((double)i / ICC_CURVE, g);
        return t;
    }
    if (memcmp(p, "para", 4) != 0) return NULL;
    static const int count[5] = { 1, 3, 4, 5, 7 };
    uint32_t kind = be16(p + 8);
    if (kind > 4 || len < 12 + 4u * (size_t)count[kind]) return NULL;
    *used = 12 + 4u * (size_t)count[kind];
    double v[7] = { 1, 1, 0, 0, 0, 0, 0 }; /* g a b c d e f */
    for (int i = 0; i < count[kind]; i++) v[i] = s15f16(p + 12 + 4 * i);
    float *t = (float *)malloc((ICC_CURVE + 1) * sizeof(float));
    for (int i = 0; t && i <= ICC_CURVE; i++) {
        double x = (double)i / ICC_CURVE, y, base = v[1] * x + v[2], pw = pow(base > 0.0 ? base : 0.0, v[0]);
        switch (kind) {
        case 0: y = pow(x, v[0]); break;
        case 1: y = base >= 0.0 ? pw : 0.0; break;
        case 2: y = base >= 0.0 ? pw + v[3] : v[3]; break;
        case 3: y = x >= v[4] ? pw : v[3] * x; break;
        default: y = x >= v[4] ? pw + v[5] : v[3] * x + v[6]; break;
        }
        t[i] = (float)pgb_clampd(y, 0.0, 1.0);
    }
    return t;
}

static bool curve_set(const uint8_t *p, size_t len, size_t at, int n, float **out) {
    for (int i = 0; i < n; i++) {
        size_t used = 0;
        if (at >= len || !(out[i] = curve_element(p + at, len - at, &used))) return false;
        at += used;
    }
    return true;
}

static bool clut_load(pgb_icc *f, const uint8_t *p, size_t len, int bytes, int n_in) {
    size_t n = 3;
    for (int i = 0; i < n_in; i++) {
        if (f->grid[i] < 2) return false;
        n *= (size_t)f->grid[i];
        if (n > (size_t)1 << 26) return false;
    }
    if (n * (size_t)bytes > len) return false;
    f->clut = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; f->clut && i < n; i++) {
        f->clut[i] = bytes == 1 ? (float)p[i] / 255.0f : (float)be16(p + 2 * i) / 65535.0f;
    }
    return f->clut != NULL;
}

/* lut8Type and lut16Type */
static bool lut_load(pgb_icc *f, const uint8_t *p, size_t len, int n_in) {
    const int bytes = p[3] == '1' ? 1 : 2;
    size_t at = bytes == 1 ? 48 : 52, n_in_ent = 256, n_out_ent = 256;
    if (len < at || p[8] != n_in || p[9] != 3 || p[10] < 2) return false;
    if (bytes == 2) {
        n_in_ent = be16(p + 48);
        n_out_ent = be16(p + 50);
        if (n_in_ent < 2 || n_in_ent > 4096 || n_out_ent < 2 || n_out_ent > 4096) return false;
    }
    size_t cells = 3;
    for (int i = 0; i < n_in; i++) {
        f->grid[i] = p[10];
        cells *= (size_t)p[10];
        if (cells > (size_t)1 << 26) return false;
    }
    const size_t b = (size_t)bytes;
    if (at + ((size_t)n_in * n_in_ent + cells + 3u * n_out_ent) * b > len) return false;
    for (int i = 0; i < n_in; i++) {
        if (!(f->in[i] = curve_from_table(p + at + (size_t)i * n_in_ent * b, n_in_ent, bytes))) return false;
    }
    at += (size_t)n_in * n_in_ent * b;
    if (!clut_load(f, p + at, len - at, bytes, n_in)) return false;
    at += cells * b;
    for (int i = 0; i < 3; i++) {
        if (!(f->out[i] = curve_from_table(p + at + (size_t)i * n_out_ent * b, n_out_ent, bytes))) return false;
    }
    /* The 16 bit tables keep the old encoding of Lab, where 100 is FF00 */
    f->l_max = bytes == 1 ? 100.0 : 100.0 * 65535.0 / 65280.0;
    f->ab_max = bytes == 1 ? 255.0 : 65535.0 / 256.0;
    f->n_in = n_in;
    f->is_lut = true;
    return true;
}

/* lutAToBType */
static bool mab_load(pgb_icc *f, const uint8_t *p, size_t len, int n_in) {
    if (len < 32 || p[8] != n_in || p[9] != 3) return false;
    const size_t b = be32(p + 12), mat = be32(p + 16), m = be32(p + 20), clut = be32(p + 24), a = be32(p + 28);
    if (!b) return false;
    if (!curve_set(p, len, b, 3, f->out)) return false;
    if (clut) {
        if (!a || clut > len || len - clut < 20) return false;
        if (!curve_set(p, len, a, n_in, f->in)) return false;
        for (int i = 0; i < n_in; i++) f->grid[i] = p[clut + (size_t)i];
        if (p[clut + 16] != 1 && p[clut + 16] != 2) return false;
        if (!clut_load(f, p + clut + 20, len - clut - 20, p[clut + 16], n_in)) return false;
    } else if (a || (n_in != 1 && n_in != 3)) {
        return false;
    }
    if (m && !curve_set(p, len, m, 3, f->mid)) return false;
    if (mat) {
        if (mat > len || len - mat < 48) return false;
        for (int i = 0; i < 12; i++) f->mat[i] = s15f16(p + mat + 4 * (size_t)i);
        f->has_mat = true;
    }
    f->l_max = 100.0;
    f->ab_max = 255.0;
    f->n_in = n_in;
    f->is_lut = true;
    return true;
}

void pgb_icc_free(pgb_icc *f) {
    if (!f) return;
    for (int i = 0; i < 4; i++) free(f->in[i]);
    for (int i = 0; i < 3; i++) { free(f->mid[i]); free(f->out[i]); }
    free(f->clut);
    free(f->fast);
    pthread_mutex_destroy(&f->mu);
    free(f);
}

static void find_black(pgb_icc *f, const uint8_t *d, size_t len);

static bool load_a2b_lut(pgb_icc *f, const uint8_t *d, size_t len, int n_in) {
    const bool pcs_lab = memcmp(d + 20, "Lab ", 4) == 0;
    const bool pcs_xyz = memcmp(d + 20, "XYZ ", 4) == 0;
    if (!pcs_lab && !pcs_xyz) return false;
    size_t n = be32(d + 128);
    const uint8_t *best = NULL;
    size_t best_len = 0;
    for (size_t i = 0; i < n && 132 + 12 * (i + 1) <= len; i++) {
        const uint8_t *t = d + 132 + 12 * i;
        size_t off = be32(t + 4), sz = be32(t + 8);
        if (memcmp(t, "A2B", 3) != 0 || off > len || sz > len - off || sz < 32) continue;
        /* AToB1 is the relative colorimetric one, the initial intent of a page */
        if (t[3] == '1' || (t[3] == '0' && !best)) { best = d + off; best_len = sz; }
    }
    if (!best) return false;
    f->pcs_xyz = pcs_xyz;
    return memcmp(best, "mAB ", 4) == 0 ? mab_load(f, best, best_len, n_in)
         : (memcmp(best, "mft1", 4) == 0 || memcmp(best, "mft2", 4) == 0) && lut_load(f, best, best_len, n_in);
}

pgb_icc *pgb_icc_load_cmyk(const uint8_t *d, size_t len) {
    if (len < 132 || memcmp(d + 16, "CMYK", 4) != 0) return NULL;
    pgb_icc *f = (pgb_icc *)calloc(1, sizeof(pgb_icc));
    if (!f) return NULL;
    pthread_mutex_init(&f->mu, NULL);
    if (!load_a2b_lut(f, d, len, 4)) { pgb_icc_free(f); return NULL; }
    if (d != k_cmyk_profile) find_black(f, d, len); /* DeviceCMYK says nothing of its black */
    return f;
}

/* Interpolation in a table of 1, 3, or 4 inputs and 3 outputs (linear in 1D, tetrahedral in 3D, linear+tetrahedral in 4D) */
static void clut_eval_1(const float *t, int g0, float x0, float out[3]) {
    float v = (x0 > 0.0f ? (x0 < 1.0f ? x0 : 1.0f) : 0.0f) * (float)(g0 - 1);
    int k = (int)v;
    if (k >= g0 - 1) k = g0 - 2;
    float fr = v - (float)k;
    const float *p = t + (ptrdiff_t)k * 3;
    for (int c = 0; c < 3; c++) out[c] = p[c] + fr * (p[c + 3] - p[c]);
}

static void clut_eval_3(const float *t, const int grid[3], const float x[3], float out[3]) {
    const int step[3] = { grid[1] * grid[2] * 3, grid[2] * 3, 3 };
    float fr[3];
    const float *p = t;
    for (int i = 0; i < 3; i++) {
        float v = (x[i] > 0.0f ? (x[i] < 1.0f ? x[i] : 1.0f) : 0.0f) * (float)(grid[i] - 1);
        int k = (int)v;
        if (k >= grid[i] - 1) k = grid[i] - 2;
        fr[i] = v - (float)k;
        p += (ptrdiff_t)k * step[i];
    }
    int o[3] = { 0, 1, 2 };
    if (fr[o[0]] < fr[o[1]]) { int s = o[0]; o[0] = o[1]; o[1] = s; }
    if (fr[o[1]] < fr[o[2]]) { int s = o[1]; o[1] = o[2]; o[2] = s; }
    if (fr[o[0]] < fr[o[1]]) { int s = o[0]; o[0] = o[1]; o[1] = s; }
    const float w0 = 1.0f - fr[o[0]], w1 = fr[o[0]] - fr[o[1]], w2 = fr[o[1]] - fr[o[2]], w3 = fr[o[2]];
    const int s1 = step[o[0]], s2 = s1 + step[o[1]], s3 = s2 + step[o[2]];
    for (int c = 0; c < 3; c++) out[c] = w0 * p[c] + w1 * p[c + s1] + w2 * p[c + s2] + w3 * p[c + s3];
}

static void clut_eval(const float *t, const int grid[4], const float x[4], float out[3]) {
    const int step[4] = { grid[1] * grid[2] * grid[3] * 3, grid[2] * grid[3] * 3, grid[3] * 3, 3 };
    float fr[4];
    const float *p = t;
    int up[4];
    for (int i = 0; i < 4; i++) {
        float v = (x[i] > 0.0f ? x[i] < 1.0f ? x[i] : 1.0f : 0.0f) * (float)(grid[i] - 1);
        int k = (int)v;
        if (k >= grid[i] - 1) k = grid[i] - 2;
        fr[i] = v - (float)k;
        p += (ptrdiff_t)k * step[i];
        up[i] = step[i];
    }
    /* From the largest fraction to the smallest: each edge of the tetrahedron adds its own share */
    int o[3] = { 1, 2, 3 };
    if (fr[o[0]] < fr[o[1]]) { int s = o[0]; o[0] = o[1]; o[1] = s; }
    if (fr[o[1]] < fr[o[2]]) { int s = o[1]; o[1] = o[2]; o[2] = s; }
    if (fr[o[0]] < fr[o[1]]) { int s = o[0]; o[0] = o[1]; o[1] = s; }
    const float w0 = 1.0f - fr[o[0]], w1 = fr[o[0]] - fr[o[1]], w2 = fr[o[1]] - fr[o[2]], w3 = fr[o[2]];
    const int s1 = up[o[0]], s2 = s1 + up[o[1]], s3 = s2 + up[o[2]];
    const float *q = p + up[0];
    for (int c = 0; c < 3; c++) {
        float a = w0 * p[c] + w1 * p[c + s1] + w2 * p[c + s2] + w3 * p[c + s3];
        float b = w0 * q[c] + w1 * q[c + s1] + w2 * q[c + s2] + w3 * q[c + s3];
        out[c] = a + fr[0] * (b - a);
    }
}

static pgb_icc *g_default;
static pthread_once_t g_default_once = PTHREAD_ONCE_INIT;
static void default_load(void) { g_default = pgb_icc_load_cmyk(k_cmyk_profile, sizeof(k_cmyk_profile)); }

static const double k_d50[3] = { 0.9642, 1.0, 0.8249 };
/* XYZ under D50 to linear sRGB, Bradford adaptation included */
static const double k_d50_to_srgb[9] = { 3.1341864, -1.6172090, -0.4906941, -0.9787485, 1.9161301, 0.0334334, 0.0719639, -0.2289939, 1.4057537 };

static float srgb_curve(double l) {
    return l <= 0.0 ? 0.0f : l >= 1.0 ? 1.0f : (float)(l <= 0.0031308 ? 12.92 * l : 1.055 * pow(l, 1.0 / 2.4) - 0.055);
}

static double lab_inv(double f) { return f > 6.0 / 29.0 ? f * f * f : (108.0 / 841.0) * (f - 4.0 / 29.0); }

/* XYZ under D50 */
static void icc_eval_xyz(const pgb_icc *f, const double *c, double xyz[3]) {
    float v[3];
    if (f->clut) {
        float x[4];
        for (int i = 0; i < f->n_in; i++) x[i] = curve_at(f->in[i], (float)c[i]);
        if (f->n_in == 4)      clut_eval(f->clut, f->grid, x, v);
        else if (f->n_in == 3) clut_eval_3(f->clut, f->grid, x, v);
        else                   clut_eval_1(f->clut, f->grid[0], x[0], v);
    } else if (f->n_in == 3) {
        for (int i = 0; i < 3; i++) v[i] = (float)pgb_clampd(c[i], 0.0, 1.0);
    } else {
        v[0] = v[1] = v[2] = (float)pgb_clampd(c[0], 0.0, 1.0);
    }
    if (f->mid[0]) for (int i = 0; i < 3; i++) v[i] = curve_at(f->mid[i], v[i]);
    if (f->has_mat) {
        const double *m = f->mat;
        float w[3];
        for (int i = 0; i < 3; i++) w[i] = (float)(m[i * 3] * v[0] + m[i * 3 + 1] * v[1] + m[i * 3 + 2] * v[2] + m[9 + i]);
        memcpy(v, w, sizeof(v));
    }
    if (f->pcs_xyz) {
        const double xyz_scale = 65535.0 / 32768.0;
        for (int i = 0; i < 3; i++) xyz[i] = curve_at(f->out[i], v[i]) * xyz_scale;
    } else {
        const double L = curve_at(f->out[0], v[0]) * f->l_max;
        const double a = curve_at(f->out[1], v[1]) * f->ab_max - 128.0;
        const double b = curve_at(f->out[2], v[2]) * f->ab_max - 128.0;
        const double fy = (L + 16.0) / 116.0;
        xyz[0] = k_d50[0] * lab_inv(fy + a / 500.0);
        xyz[1] = lab_inv(fy);
        xyz[2] = k_d50[2] * lab_inv(fy - b / 200.0);
    }
}

/* Black point compensation (ISO 18619): XYZ is stretched for the black of the device to fall on that of the screen, with
 * the white where it was. Without it no ink would ever be black */
static void icc_eval_lut(const pgb_icc *f, const double *c, float rgb[3]) {
    double xyz[3];
    icc_eval_xyz(f, c, xyz);
    const double k = 1.0 / (1.0 - f->black);
    for (int i = 0; i < 3; i++) xyz[i] = (xyz[i] - k_d50[i] * f->black) * k;
    const double *M = k_d50_to_srgb;
    for (int i = 0; i < 3; i++) {
        rgb[i] = srgb_curve(M[i * 3] * xyz[0] + M[i * 3 + 1] * xyz[1] + M[i * 3 + 2] * xyz[2]);
    }
}

static const uint8_t *tag_find(const uint8_t *d, size_t len, const char *name, size_t *size) {
    size_t n = be32(d + 128);
    for (size_t i = 0; i < n && 132 + 12 * (i + 1) <= len; i++) {
        const uint8_t *t = d + 132 + 12 * i;
        const size_t off = be32(t + 4), sz = be32(t + 8);
        if (memcmp(t, name, 4) != 0 || off > len || sz > len - off) continue;
        *size = sz;
        return d + off;
    }
    return NULL;
}

static inline double sample_at(const uint8_t *p, size_t i, int bytes) { return bytes == 1 ? p[i] / 255.0 : be16(p + 2 * i) / 65535.0; }

static double table_at(const uint8_t *p, size_t n, int bytes, double x) {
    const double at = pgb_clampd(x, 0.0, 1.0) * (double)(n - 1);
    const size_t k = PGB_MIN((size_t)at, n - 2);
    const double a = sample_at(p, k, bytes);
    return a + (at - (double)k) * (sample_at(p, k + 1, bytes) - a);
}

/* A table of three inputs and four outputs, at one point */
static bool ink_table(const uint8_t *p, size_t len, const uint8_t grid[3], int bytes, const double v[3], double ink[4]) {
    if (grid[0] < 2 || grid[1] < 2 || grid[2] < 2 || (size_t)grid[0] * grid[1] * grid[2] * 4u * (size_t)bytes > len) return false;
    size_t k[3];
    double f[3];
    for (int i = 0; i < 3; i++) {
        const double at = pgb_clampd(v[i], 0.0, 1.0) * (grid[i] - 1);
        k[i] = PGB_MIN((size_t)at, (size_t)grid[i] - 2u);
        f[i] = at - (double)k[i];
    }
    memset(ink, 0, 4 * sizeof(double));
    for (unsigned c = 0; c < 8; c++) {
        const size_t a = c & 1u, b = c >> 1 & 1u, d = c >> 2;
        const double w = (a ? f[0] : 1.0 - f[0]) * (b ? f[1] : 1.0 - f[1]) * (d ? f[2] : 1.0 - f[2]);
        const size_t at = (((k[0] + a) * grid[1] + k[1] + b) * grid[2] + k[2] + d) * 4u;
        for (size_t i = 0; i < 4; i++) ink[i] += w * sample_at(p, at + i, bytes);
    }
    return true;
}

/* The ink that a profile with PCS Lab gives to black, out of its table for the perceptual intent */
static bool ink_of_black(const uint8_t *p, size_t len, double ink[4]) {
    if (len < 32 || p[8] != 3 || p[9] != 4) return false;
    if (memcmp(p, "mft1", 4) == 0 || memcmp(p, "mft2", 4) == 0) {
        const int bytes = p[3] == '1' ? 1 : 2;
        const size_t b = (size_t)bytes, at = bytes == 1 ? 48 : 52;
        if (len < at) return false;
        const size_t n_in = bytes == 1 ? 256 : be16(p + 48), n_out = bytes == 1 ? 256 : be16(p + 50), cells = (size_t)p[10] * p[10] * p[10] * 4u;
        if (n_in < 2 || n_out < 2 || at + (3u * n_in + cells + 4u * n_out) * b > len) return false;
        const uint8_t grid[3] = { p[10], p[10], p[10] };
        const double zero = bytes == 1 ? 128.0 / 255.0 : 32768.0 / 65535.0;
        double v[3];
        for (size_t i = 0; i < 3; i++) v[i] = table_at(p + at + i * n_in * b, n_in, bytes, i ? zero : 0.0);
        const uint8_t *const table = p + at + 3u * n_in * b;
        if (!ink_table(table, cells * b, grid, bytes, v, ink)) return false;
        for (size_t i = 0; i < 4; i++) ink[i] = table_at(table + (cells + i * n_out) * b, n_out, bytes, ink[i]);
        return true;
    }
    if (memcmp(p, "mBA ", 4) != 0) return false;
    const size_t b = be32(p + 12), mat = be32(p + 16), m = be32(p + 20), clut = be32(p + 24), a = be32(p + 28);
    float *cb[3] = { NULL }, *cm[3] = { NULL }, *ca[4] = { NULL };
    bool ok = b && a && clut && clut <= len && len - clut >= 20 && (p[clut + 16] == 1 || p[clut + 16] == 2) &&
              curve_set(p, len, b, 3, cb) && curve_set(p, len, a, 4, ca) && (!m || curve_set(p, len, m, 3, cm)) &&
              (!mat || (mat <= len && len - mat >= 48));
    if (ok) {
        double v[3];
        for (int i = 0; i < 3; i++) v[i] = curve_at(cb[i], i ? 128.0f / 255.0f : 0.0f);
        if (mat) {
            const double u[3] = { v[0], v[1], v[2] };
            for (size_t i = 0; i < 3; i++) {
                v[i] = s15f16(p + mat + 36 + 4 * i);
                for (size_t k = 0; k < 3; k++) v[i] += s15f16(p + mat + 4 * (i * 3 + k)) * u[k];
            }
        }
        if (m) for (int i = 0; i < 3; i++) v[i] = curve_at(cm[i], (float)v[i]);
        ok = ink_table(p + clut + 20, len - clut - 20, p + clut, p[clut + 16], v, ink);
        for (int i = 0; ok && i < 4; i++) ink[i] = curve_at(ca[i], (float)ink[i]);
    }
    for (int i = 0; i < 3; i++) { free(cb[i]); free(cm[i]); }
    for (int i = 0; i < 4; i++) free(ca[i]);
    return ok;
}

/* The darkest neutral: for a press, what it prints when asked for black, and for the rest the darkest value there is */
static void find_black(pgb_icc *f, const uint8_t *d, size_t len) {
    double ink[4] = { 0.0 }, xyz[3];
    if (f->n_in == 4) {
        size_t sz = 0;
        const uint8_t *const t = memcmp(d + 12, "prtr", 4) == 0 && memcmp(d + 20, "Lab ", 4) == 0 ? tag_find(d, len, "B2A0", &sz) : NULL;
        if (!t || !ink_of_black(t, sz, ink)) for (int i = 0; i < 4; i++) ink[i] = 1.0;
    }
    icc_eval_xyz(f, ink, xyz);
    f->black = pgb_clampd(xyz[1], 0.0, lab_inv((50.0 + 16.0) / 116.0));
}

void pgb_icc_matrix(const pgb_icc *f, const double *c, float rgb[3]) {
    if (f->is_lut) {
        icc_eval_lut(f, c, rgb);
        return;
    }
    if (!f->has_mat) {
        rgb[0] = rgb[1] = rgb[2] = srgb_curve(curve_at(f->in[0], (float)c[0]));
        return;
    }
    const double r = curve_at(f->in[0], (float)c[0]), g = curve_at(f->in[1], (float)c[1]), b = curve_at(f->in[2], (float)c[2]);
    for (int i = 0; i < 3; i++) rgb[i] = srgb_curve(f->mat[i * 3] * r + f->mat[i * 3 + 1] * g + f->mat[i * 3 + 2] * b);
}

pgb_icc *pgb_icc_load_matrix(const uint8_t *d, size_t len, int n) {
    if (len < 132 || (n != 1 && n != 3) || memcmp(d + 16, n == 1 ? "GRAY" : "RGB ", 4) != 0) return NULL;
    pgb_icc *f = (pgb_icc *)calloc(1, sizeof(pgb_icc));
    if (!f) return NULL;
    pthread_mutex_init(&f->mu, NULL);
    bool ok = false;
    size_t sz = 0, used = 0;
    if (tag_find(d, len, "A2B1", &sz) || tag_find(d, len, "A2B0", &sz)) {
        ok = load_a2b_lut(f, d, len, n);
        if (ok) find_black(f, d, len);
        else {
            pgb_icc_free(f);
            f = (pgb_icc *)calloc(1, sizeof(pgb_icc));
            if (!f) return NULL;
            pthread_mutex_init(&f->mu, NULL);
        }
    }
    if (!ok) {
        if (n == 3 && memcmp(d + 20, "XYZ ", 4) != 0) { pgb_icc_free(f); return NULL; }
        static const char *const curve[3] = { "rTRC", "gTRC", "bTRC" }, *const column[3] = { "rXYZ", "gXYZ", "bXYZ" };
        double m[9];
        ok = true;
        for (int i = 0; ok && i < n; i++) {
            const uint8_t *t = tag_find(d, len, n == 1 ? "kTRC" : curve[i], &sz);
            f->in[i] = t ? curve_element(t, sz, &used) : NULL;
            ok = f->in[i] != NULL;
            if (!ok || n == 1) continue;
            t = tag_find(d, len, column[i], &sz);
            ok = t && sz >= 20;
            for (int k = 0; ok && k < 3; k++) m[k * 3 + i] = s15f16(t + 8 + 4 * k);
        }
        if (ok && n == 3) {
            f->has_mat = true;
            for (int i = 0; i < 9; i++) {
                const int r = i / 3, c = i % 3;
                f->mat[i] = k_d50_to_srgb[r * 3] * m[c] + k_d50_to_srgb[r * 3 + 1] * m[3 + c] + k_d50_to_srgb[r * 3 + 2] * m[6 + c];
            }
        }
        f->n_in = n;
    }
    /* Almost every profile is that of sRGB: those are left to the direct path */
    bool same = true;
    for (int i = 0; ok && same && i < (n == 1 ? 9 : 125); i++) {
        const double c[3] = { n == 1 ? i / 8.0 : (i / 25) / 4.0, (i / 5 % 5) / 4.0, (i % 5) / 4.0 };
        float rgb[3];
        pgb_icc_matrix(f, c, rgb);
        for (int k = 0; k < 3; k++) if (fabs(rgb[k] - c[n == 1 ? 0 : k]) > 3.0 / 255.0) same = false;
    }
    if (!ok || same) { pgb_icc_free(f); return NULL; }
    return f;
}

void pgb_icc_cmyk(const pgb_icc *f, const double c[4], float rgb[3]) {
    if (!f) {
        pthread_once(&g_default_once, default_load);
        f = g_default;
    }
    if (!f) {
        for (int i = 0; i < 3; i++) rgb[i] = (float)pgb_clampd((1.0 - c[i]) * (1.0 - c[3]), 0.0, 1.0);
        return;
    }
    icc_eval_lut(f, c, rgb);
}

const float *pgb_icc_fast_table(const pgb_icc *cf) {
    if (!cf) {
        pthread_once(&g_default_once, default_load);
        cf = g_default;
    }
    pgb_icc *f = (pgb_icc *)(uintptr_t)cf;
    if (!f) return NULL;
    pthread_mutex_lock(&f->mu);
    if (!f->fast) {
        enum { N = PGB_CMYK_FAST };
        float *t = (float *)malloc((size_t)N * N * N * N * 3 * sizeof(float));
        for (int i = 0; t && i < N * N * N * N; i++) {
            const double c[4] = { (double)(i / (N * N * N)) / (N - 1), (double)(i / (N * N) % N) / (N - 1),
                                  (double)(i / N % N) / (N - 1), (double)(i % N) / (N - 1) };
            pgb_icc_cmyk(f, c, t + 3 * i);
        }
        f->fast = t;
    }
    const float *t = f->fast;
    pthread_mutex_unlock(&f->mu);
    return t;
}

void pgb_icc_fast_cmyk(const float *table, const double c[4], float rgb[3]) {
    static const int grid[4] = { PGB_CMYK_FAST, PGB_CMYK_FAST, PGB_CMYK_FAST, PGB_CMYK_FAST };
    const float x[4] = { (float)c[0], (float)c[1], (float)c[2], (float)c[3] };
    clut_eval(table, grid, x, rgb);
}
