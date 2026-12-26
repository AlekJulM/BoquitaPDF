#include "pgb_internal.h"

/* ============================================================================
 * ISO 32000-1 Stream Filters:
 *   - ASCII85Decode (§7.4.3)
 *   - LZWDecode (§7.4.4)
 *   - CCITTFaxDecode Group 4 / T.6 + 1D T.4 (§7.4.6)
 *   - DCTDecode Baseline JPEG (§7.4.8)
 * All bounds-checked for adversarial/fuzzed streams (zero UB, capped output).
 * ============================================================================ */


/* ============================================================================
 * 1. ASCII85Decode
 * ============================================================================ */
int pgb_decode_ascii85(const uint8_t *src, size_t len, uint8_t **out_data, size_t *out_len) {
    size_t cap = (len / 5u) * 4u + 64u;
    if (cap > PGB_FILTER_MAX_OUT) cap = PGB_FILTER_MAX_OUT;
    uint8_t *out = (uint8_t *)malloc(cap);
    if (!out) return -1;
    size_t o = 0;

    uint32_t tuple = 0;
    int count = 0;
    static const uint32_t pow85[5] = { 52200625u, 614125u, 7225u, 85u, 1u };

    for (size_t i = 0; i < len; i++) {
        uint8_t c = src[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\0') continue;
        if (c == '~') {
            /* EOD `~>` */
            break;
        }
        if (c == 'z') {
            if (count != 0) { free(out); return -1; }
            if (o + 4 > cap) {
                if (o + 4 > PGB_FILTER_MAX_OUT) { free(out); return -1; }
                cap = (cap * 2u > PGB_FILTER_MAX_OUT) ? PGB_FILTER_MAX_OUT : (cap * 2u);
                uint8_t *nb = (uint8_t *)realloc(out, cap);
                if (!nb) { free(out); return -1; }
                out = nb;
            }
            out[o++] = 0; out[o++] = 0; out[o++] = 0; out[o++] = 0;
            continue;
        }
        if (c < '!' || c > 'u') continue;
        uint64_t next = (uint64_t)tuple + (uint64_t)(c - '!') * (uint64_t)pow85[count];
        if (next > 0xFFFFFFFFULL) { free(out); return -1; }
        tuple = (uint32_t)next;
        count++;
        if (count == 5) {
            if (o + 4 > cap) {
                if (o + 4 > PGB_FILTER_MAX_OUT) { free(out); return -1; }
                cap = (cap * 2u > PGB_FILTER_MAX_OUT) ? PGB_FILTER_MAX_OUT : (cap * 2u);
                uint8_t *nb = (uint8_t *)realloc(out, cap);
                if (!nb) { free(out); return -1; }
                out = nb;
            }
            out[o++] = (uint8_t)(tuple >> 24);
            out[o++] = (uint8_t)(tuple >> 16);
            out[o++] = (uint8_t)(tuple >> 8);
            out[o++] = (uint8_t)(tuple);
            tuple = 0;
            count = 0;
        }
    }

    if (count >= 2) {
        for (int k = count; k < 5; k++) {
            uint64_t next = (uint64_t)tuple + 84ULL * (uint64_t)pow85[k];
            if (next > 0xFFFFFFFFULL) next = 0xFFFFFFFFULL;
            tuple = (uint32_t)next;
        }
        if (o + 4 > cap) {
            uint8_t *nb = (uint8_t *)realloc(out, o + 16u);
            if (!nb) { free(out); return -1; }
            out = nb;
        }
        for (int k = 0; k < count - 1; k++) {
            out[o++] = (uint8_t)(tuple >> (24 - 8 * k));
        }
    }

    *out_data = out;
    *out_len = o;
    return 0;
}

/* ============================================================================
 * 2. LZWDecode (MSB-first 9..12-bit, EarlyChange=1 default)
 * ============================================================================ */
int pgb_decode_lzw(const uint8_t *src, size_t len, int early_change,
                   uint8_t **out_data, size_t *out_len) {
    if (early_change != 0) early_change = 1;
    size_t cap = len * 4u + 256u;
    if (cap < 4096u) cap = 4096u;
    if (cap > PGB_FILTER_MAX_OUT) cap = PGB_FILTER_MAX_OUT;
    uint8_t *out = (uint8_t *)malloc(cap);
    if (!out) return -1;
    size_t o = 0;

    int16_t prefix[4096];
    uint8_t suffix[4096];
    uint8_t stack[4096];
    for (int i = 0; i < 256; i++) {
        prefix[i] = -1;
        suffix[i] = (uint8_t)i;
    }

    int next_code = 258;
    int code_bits = 9;
    int prev_code = -1;
    uint8_t prev_first = 0;

    uint64_t bitbuf = 0;
    int nbits = 0;
    size_t pos = 0;

    for (;;) {
        while (nbits < code_bits && pos < len) {
            bitbuf = (bitbuf << 8) | src[pos++];
            nbits += 8;
        }
        if (nbits < code_bits) break;
        nbits -= code_bits;
        int code = (int)((bitbuf >> nbits) & ((1u << code_bits) - 1u));

        if (code == 257) break; /* EOD */
        if (code == 256) {      /* CLEAR */
            next_code = 258;
            code_bits = 9;
            prev_code = -1;
            continue;
        }
        if (code > next_code || code >= 4096) {
            break; /* corrupted code */
        }

        int sp = 0;
        int cur = code;
        if (cur == next_code) {
            if (prev_code < 0) break;
            stack[sp++] = prev_first;
            cur = prev_code;
        }
        while (cur >= 256 && sp < 4095) {
            stack[sp++] = suffix[cur];
            cur = prefix[cur];
            if (cur < 0) break;
        }
        if (cur >= 0 && cur < 256) {
            prev_first = (uint8_t)cur;
            stack[sp++] = prev_first;
        } else {
            break;
        }

        if (o + (size_t)sp > cap) {
            if (o + (size_t)sp > PGB_FILTER_MAX_OUT) { free(out); return -1; }
            size_t ncap = cap * 2u;
            while (ncap < o + (size_t)sp + 256u) ncap *= 2u;
            if (ncap > PGB_FILTER_MAX_OUT) ncap = PGB_FILTER_MAX_OUT;
            uint8_t *nb = (uint8_t *)realloc(out, ncap);
            if (!nb) { free(out); return -1; }
            out = nb; cap = ncap;
        }
        for (int k = sp - 1; k >= 0; k--) out[o++] = stack[k];

        if (prev_code >= 0 && next_code < 4096) {
            prefix[next_code] = (int16_t)prev_code;
            suffix[next_code] = prev_first;
            next_code++;
            if (next_code + early_change == (1 << code_bits) && code_bits < 12) {
                code_bits++;
            }
        }
        prev_code = code;
    }

    *out_data = out;
    *out_len = o;
    return 0;
}

/* ============================================================================
 * 4. DCTDecode (Pure-C11 Baseline JPEG Decoder: Gray, YCbCr/RGB, 4:4:4/4:2:0/4:2:2)
 * ============================================================================ */
static const uint8_t k_jpeg_zz[64] = {
     0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63
};

typedef struct jpeg_huff {
    int32_t maxcode[18];
    int32_t valoffset[18];
    uint8_t huffval[256];
    int total;
    bool valid;
} jpeg_huff;

typedef struct jpeg_comp {
    int id, hsamp, vsamp, qt_id;
    int dc_id, ac_id;
    int dc_pred;
} jpeg_comp;

typedef struct jpeg_bitr {
    const uint8_t *p;
    const uint8_t *end;
    uint32_t buf;
    int bits;
    bool hit_marker;
} jpeg_bitr;

static void jpeg_refill(jpeg_bitr *br) {
    while (br->bits <= 24 && br->p < br->end && !br->hit_marker) {
        uint8_t b = *br->p++;
        if (b == 0xFF) {
            if (br->p >= br->end) { br->hit_marker = true; break; }
            uint8_t b2 = *br->p++;
            if (b2 == 0x00) {
                /* Byte-stuffed 0xFF literal */
            } else {
                /* Real marker -> rewind so caller sees it */
                br->p -= 2;
                br->hit_marker = true;
                break;
            }
        }
        br->buf = (br->buf << 8) | b;
        br->bits += 8;
    }
}

static int jpeg_get_bits(jpeg_bitr *br, int n) {
    if (n <= 0 || n > 16) return 0;
    jpeg_refill(br);
    if (br->bits < n) return 0;
    br->bits -= n;
    return (int)((br->buf >> br->bits) & ((1u << n) - 1u));
}

static int jpeg_decode_huff(jpeg_bitr *br, const jpeg_huff *h) {
    if (!h->valid) return -1;
    int code = 0;
    for (int l = 1; l <= 16; l++) {
        jpeg_refill(br);
        if (br->bits < 1) return -1;
        br->bits--;
        code = (code << 1) | (int)((br->buf >> br->bits) & 1u);
        if (code <= h->maxcode[l]) {
            int idx = code - h->valoffset[l];
            if (idx >= 0 && idx < h->total) return h->huffval[idx];
            return -1;
        }
    }
    return -1;
}

static inline int jpeg_extend(int v, int bits) {
    if (bits <= 0 || bits > 15) return 0;
    int vt = 1 << (bits - 1);
    if (v < vt) v += -(1 << bits) + 1;
    return v;
}

static double g_jpeg_cos_tab[8][8];
static pthread_once_t g_jpeg_cos_once = PTHREAD_ONCE_INIT;

static void jpeg_init_cos_tab(void) {
    for (int u = 0; u < 8; u++) {
        double cu = (u == 0) ? (1.0 / sqrt(2.0)) : 1.0;
        for (int x = 0; x < 8; x++) {
            g_jpeg_cos_tab[u][x] = cu * cos((double)(2 * x + 1) * (double)u * M_PI / 16.0);
        }
    }
}

/* Whole rows at a time: the same sums in the same order, with a DC-only shortcut */
static void jpeg_idct8x8(const int32_t coef[64], uint8_t out[64]) {
    uint32_t ac_or = 0;
    for (int i = 1; i < 64; i++) ac_or |= (uint32_t)coef[i];
    if (ac_or == 0u) {
        double v = 0.125 * (double)coef[0] + 128.5;
        v = v < 0.0 ? 0.0 : v > 255.0 ? 255.0 : v;
        memset(out, (uint8_t)(int)v, 64);
        return;
    }
    double tmp[64], sum[64];
    unsigned used = 0;
    for (int y = 0; y < 8; y++) {
        double r[8] = { 0 };
        for (int u = 0; u < 8; u++) {
            const double c = (double)coef[y * 8 + u];
            if (c == 0.0) continue;
            used |= 1u << y;
            for (int x = 0; x < 8; x++) r[x] += c * g_jpeg_cos_tab[u][x];
        }
        memcpy(tmp + y * 8, r, sizeof r);
    }
    for (int y = 0; y < 8; y++) {
        double r[8] = { 0 };
        for (int v = 0; v < 8; v++) {
            if (!(used >> v & 1u)) continue;
            const double k = g_jpeg_cos_tab[v][y];
            for (int x = 0; x < 8; x++) r[x] += tmp[v * 8 + x] * k;
        }
        memcpy(sum + y * 8, r, sizeof r);
    }
    for (int i = 0; i < 64; i++) {
        double v = 0.25 * sum[i] + 128.5;
        v = v < 0.0 ? 0.0 : v > 255.0 ? 255.0 : v;
        out[i] = (uint8_t)(int)v;
    }
}

static void jpeg_handle_restart(jpeg_bitr *br, jpeg_comp *comps, int ncomp, int *eobrun) {
    if (!br->hit_marker) {
        while (br->p < br->end) {
            if (br->p[0] == 0xFF) {
                if (br->p + 1 < br->end && br->p[1] == 0x00) { br->p += 2; continue; }
                break;
            }
            br->p++;
        }
    }
    br->bits = 0;
    br->buf = 0;
    br->hit_marker = false;
    while (br->p + 1 < br->end && br->p[0] == 0xFF && br->p[1] == 0xFF) br->p++;
    if (br->p + 2 <= br->end && br->p[0] == 0xFF && br->p[1] >= 0xD0 && br->p[1] <= 0xD7) {
        br->p += 2;
    }
    for (int c = 0; c < ncomp; c++) comps[c].dc_pred = 0;
    *eobrun = 0;
}

static inline int16_t jpeg_clamp_i16(int32_t v) {
    if (v < -32768) return -32768;
    if (v > 32767) return 32767;
    return (int16_t)v;
}

static bool jpeg_prog_dc_first(jpeg_bitr *br, const jpeg_huff *dch,
                               int *dc_pred, int Al, int16_t *blk) {
    int dc_cat = jpeg_decode_huff(br, dch);
    if (dc_cat < 0 || dc_cat > 15) return false;
    int dc_diff = dc_cat ? jpeg_extend(jpeg_get_bits(br, dc_cat), dc_cat) : 0;
    *dc_pred += dc_diff;
    blk[0] = jpeg_clamp_i16((int32_t)(*dc_pred) * (1 << Al));
    return true;
}

static bool jpeg_prog_dc_refine(jpeg_bitr *br, int Al, int16_t *blk) {
    jpeg_refill(br);
    if (br->bits < 1) return false;
    br->bits--;
    uint32_t bit = (br->buf >> br->bits) & 1u;
    if (bit) {
        blk[0] = (int16_t)((uint16_t)blk[0] | (uint16_t)(1u << Al));
    }
    return true;
}

static bool jpeg_prog_ac_first(jpeg_bitr *br, const jpeg_huff *ach,
                               int Ss, int Se, int Al, int *eobrun, int16_t *blk) {
    if (*eobrun > 0) {
        (*eobrun)--;
        return true;
    }
    int32_t p1 = 1 << Al;
    for (int k = Ss; k <= Se; ) {
        int rs = jpeg_decode_huff(br, ach);
        if (rs < 0) return false;
        int r = rs >> 4;
        int s = rs & 15;
        if (s == 0) {
            if (r == 15) {
                k += 16; /* ZRL */
            } else {
                int run = (1 << r) + (r ? jpeg_get_bits(br, r) : 0);
                *eobrun = run - 1;
                break;
            }
        } else {
            k += r;
            if (k > Se) break;
            int v = jpeg_extend(jpeg_get_bits(br, s), s);
            blk[k_jpeg_zz[k]] = jpeg_clamp_i16((int32_t)v * p1);
            k++;
        }
    }
    return true;
}

static bool jpeg_prog_ac_refine(jpeg_bitr *br, const jpeg_huff *ach,
                                int Ss, int Se, int Al, int *eobrun, int16_t *blk) {
    int32_t p1 = 1 << Al;
    int32_t m1 = -p1;
    int k = Ss;
    if (*eobrun == 0) {
        while (k <= Se) {
            int rs = jpeg_decode_huff(br, ach);
            if (rs < 0) return false;
            int r = rs >> 4;
            int s = rs & 15;
            int32_t new_val = 0;
            if (s != 0) {
                int sign_bit = jpeg_get_bits(br, 1);
                new_val = sign_bit ? p1 : m1;
            } else if (r != 15) {
                *eobrun = (1 << r) + (r ? jpeg_get_bits(br, r) : 0);
                break;
            }
            while (k <= Se) {
                int16_t *cp = &blk[k_jpeg_zz[k]];
                if (*cp != 0) {
                    if (jpeg_get_bits(br, 1)) {
                        int32_t mag = (*cp > 0) ? (int32_t)(*cp) : -(int32_t)(*cp);
                        if ((mag & p1) == 0) {
                            *cp = jpeg_clamp_i16((int32_t)(*cp) + ((*cp > 0) ? p1 : m1));
                        }
                    }
                } else {
                    if (r == 0) {
                        if (new_val != 0) *cp = (int16_t)new_val;
                        k++;
                        break;
                    }
                    r--;
                }
                k++;
            }
        }
    }
    if (*eobrun > 0) {
        while (k <= Se) {
            int16_t *cp = &blk[k_jpeg_zz[k]];
            if (*cp != 0) {
                if (jpeg_get_bits(br, 1)) {
                    int32_t mag = (*cp > 0) ? (int32_t)(*cp) : -(int32_t)(*cp);
                    if ((mag & p1) == 0) {
                        *cp = jpeg_clamp_i16((int32_t)(*cp) + ((*cp > 0) ? p1 : m1));
                    }
                }
            }
            k++;
        }
        (*eobrun)--;
    }
    return true;
}

static bool jpeg_seq_block(jpeg_bitr *br, const jpeg_huff *dch, const jpeg_huff *ach,
                           int *dc_pred, int16_t *blk) {
    memset(blk, 0, 64u * sizeof(int16_t));
    int dc_cat = jpeg_decode_huff(br, dch);
    if (dc_cat < 0 || dc_cat > 15) return false;
    int dc_diff = dc_cat ? jpeg_extend(jpeg_get_bits(br, dc_cat), dc_cat) : 0;
    *dc_pred += dc_diff;
    blk[0] = jpeg_clamp_i16((int32_t)(*dc_pred));
    int k = 1;
    while (k < 64) {
        int rs = jpeg_decode_huff(br, ach);
        if (rs < 0) return false;
        if (rs == 0x00) break;
        int run = rs >> 4;
        int sz = rs & 15;
        k += run;
        if (k >= 64) break;
        if (sz > 0) {
            int ac_v = jpeg_extend(jpeg_get_bits(br, sz), sz);
            blk[k_jpeg_zz[k]] = jpeg_clamp_i16((int32_t)ac_v);
        }
        k++;
    }
    return true;
}

static bool jpeg_alloc_coeffs(int w, int h, int ncomp, int max_h, int max_v,
                              int mcus_x, int mcus_y, const jpeg_comp comps[4],
                              int16_t *coeffs[4], int alloc_bx[4], int alloc_by[4],
                              int nonint_bx[4], int nonint_by[4]) {
    uint64_t total_bytes = 0;
    for (int c = 0; c < ncomp; c++) {
        uint64_t comp_w = ((uint64_t)w * (uint64_t)comps[c].hsamp + (uint64_t)max_h - 1u) / (uint64_t)max_h;
        uint64_t comp_h = ((uint64_t)h * (uint64_t)comps[c].vsamp + (uint64_t)max_v - 1u) / (uint64_t)max_v;
        nonint_bx[c] = (int)((comp_w + 7u) / 8u);
        nonint_by[c] = (int)((comp_h + 7u) / 8u);
        alloc_bx[c] = mcus_x * comps[c].hsamp;
        alloc_by[c] = mcus_y * comps[c].vsamp;
        if (nonint_bx[c] > alloc_bx[c]) nonint_bx[c] = alloc_bx[c];
        if (nonint_by[c] > alloc_by[c]) nonint_by[c] = alloc_by[c];
        uint64_t nblocks = (uint64_t)alloc_bx[c] * (uint64_t)alloc_by[c];
        if (nblocks == 0 || nblocks > (PGB_FILTER_MAX_OUT / (64u * sizeof(int16_t)))) return false;
        total_bytes += nblocks * 64u * sizeof(int16_t);
        if (total_bytes > PGB_FILTER_MAX_OUT) return false;
    }
    for (int c = 0; c < ncomp; c++) {
        size_t ncoeffs = (size_t)alloc_bx[c] * (size_t)alloc_by[c] * 64u;
        coeffs[c] = (int16_t *)calloc(ncoeffs, sizeof(int16_t));
        if (!coeffs[c]) return false;
    }
    return true;
}

static int32_t g_jpeg_r[256], g_jpeg_b[256], g_jpeg_gb[256], g_jpeg_gr[256];
static pthread_once_t g_jpeg_ycc_once = PTHREAD_ONCE_INIT;

static void jpeg_init_ycc(void) {
    for (int i = 0; i < 256; i++) {
        g_jpeg_r[i]  = (int32_t)llround(1.402 * (i - 128.0));
        g_jpeg_b[i]  = (int32_t)llround(1.772 * (i - 128.0));
        g_jpeg_gb[i] = (int32_t)llround(0.344136 * (i - 128.0) * 65536.0);
        g_jpeg_gr[i] = (int32_t)llround(0.714136 * (i - 128.0) * 65536.0);
    }
}

static inline uint8_t jpeg_u8(int v) { return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); }

static void jpeg_write_mcu(uint8_t *out, int w, int h, int ncomp,
                           int max_h, int max_v, int mcu_w, int mcu_h,
                           int mx, int my, const jpeg_comp comps[4],
                           const uint8_t comp_mcu[4][32 * 32], int transform_mode) {
    pthread_once(&g_jpeg_ycc_once, jpeg_init_ycc);
    const int nx = PGB_MIN(mcu_w, w - mx * mcu_w), ny = PGB_MIN(mcu_h, h - my * mcu_h);
    for (int py = 0; py < ny; py++) {
        uint8_t wide[4][32];
        const uint8_t *sv[4];
        for (int c = 0; c < ncomp; c++) {
            const uint8_t *row = comp_mcu[c] + (py * comps[c].vsamp / max_v) * (comps[c].hsamp * 8);
            if (comps[c].hsamp == max_h) { sv[c] = row; continue; }
            for (int px = 0; px < nx; px++) wide[c][px] = row[px * comps[c].hsamp / max_h];
            sv[c] = wide[c];
        }
        uint8_t *dst = out + ((size_t)(my * mcu_h + py) * (size_t)w + (size_t)(mx * mcu_w)) * (size_t)ncomp;
        if (transform_mode == 1 || transform_mode == 2) {
            const int inv = transform_mode == 2 ? 255 : 0;
            for (int px = 0; px < nx; px++, dst += ncomp) {
                const int Y = sv[0][px], cb = sv[1][px], cr = sv[2][px];
                const uint32_t gfix = ((uint32_t)(Y + 512) << 16) - (uint32_t)g_jpeg_gb[cb] - (uint32_t)g_jpeg_gr[cr] + 32768u;
                dst[0] = (uint8_t)(jpeg_u8(Y + g_jpeg_r[cr]) ^ inv);
                dst[1] = (uint8_t)(jpeg_u8((int)(gfix >> 16) - 512) ^ inv);
                dst[2] = (uint8_t)(jpeg_u8(Y + g_jpeg_b[cb]) ^ inv);
                if (inv) dst[3] = sv[3][px];
            }
        } else if (ncomp == 1) {
            memcpy(dst, sv[0], (size_t)nx);
        } else {
            for (int px = 0; px < nx; px++, dst += ncomp)
                for (int c = 0; c < ncomp; c++) dst[c] = sv[c][px];
        }
    }
}

int pgb_decode_dct(const uint8_t *src, size_t len, int color_transform, pgb_image_info *info,
                   uint8_t **out_data, size_t *out_len) {
    if (len < 4 || src[0] != 0xFF || src[1] != 0xD8) return -1;
    pthread_once(&g_jpeg_cos_once, jpeg_init_cos_tab);

    uint16_t qt[4][64];
    memset(qt, 0, sizeof(qt));
    bool qt_valid[4] = {false, false, false, false};
    jpeg_huff dc_huff[4], ac_huff[4];
    memset(dc_huff, 0, sizeof(dc_huff));
    memset(ac_huff, 0, sizeof(ac_huff));

    int w = 0, h = 0, ncomp = 0, restart_interval = 0;
    int max_h = 1, max_v = 1, mcu_w = 8, mcu_h = 8, mcus_x = 0, mcus_y = 0;
    jpeg_comp comps[4];
    memset(comps, 0, sizeof(comps));
    int adobe_transform = -1;

    bool got_sof = false;
    bool is_progressive = false;
    bool use_coeff_buf = false;
    bool got_any_scan = false;
    bool baseline_single_scan = false;
    int16_t *coeffs[4] = { NULL, NULL, NULL, NULL };
    int alloc_bx[4] = {0}, alloc_by[4] = {0};
    int nonint_bx[4] = {0}, nonint_by[4] = {0};

    size_t pos = 2;
    while (pos + 2 <= len) {
        while (pos < len && src[pos] != 0xFF) pos++;
        while (pos < len && src[pos] == 0xFF) pos++;
        if (pos >= len) break;
        uint8_t marker = src[pos++];
        if (marker == 0xD9) break; /* EOI */
        if (marker == 0x00 || (marker >= 0xD0 && marker <= 0xD7) || marker == 0x01) continue;
        if (pos + 2 > len) goto fail;
        uint16_t mlen = (uint16_t)((src[pos] << 8) | src[pos + 1]);
        if (mlen < 2 || pos + mlen > len) goto fail;
        const uint8_t *mp = src + pos + 2;
        const uint8_t *mend = src + pos + mlen;
        pos += mlen;

        if (marker == 0xDB) { /* DQT */
            while (mp < mend) {
                uint8_t pq_tq = *mp++;
                int pq = pq_tq >> 4;
                int tq = pq_tq & 15;
                if (tq >= 4) goto fail;
                size_t need = pq ? 128u : 64u;
                if (mp + need > mend) goto fail;
                for (int i = 0; i < 64; i++) {
                    if (pq) { qt[tq][k_jpeg_zz[i]] = (uint16_t)((mp[0] << 8) | mp[1]); mp += 2; }
                    else    { qt[tq][k_jpeg_zz[i]] = *mp++; }
                }
                qt_valid[tq] = true;
            }
        } else if (marker == 0xC0 || marker == 0xC1 || marker == 0xC2) { /* SOF0 / SOF1 / SOF2 */
            if (got_sof) goto fail;
            if (mp + 6 > mend) goto fail;
            int prec = mp[0];
            if (prec != 8) goto fail;
            h = (mp[1] << 8) | mp[2];
            w = (mp[3] << 8) | mp[4];
            ncomp = mp[5];
            mp += 6;
            if (w <= 0 || h <= 0 || (uint64_t)w * (uint64_t)h > 100000000ULL || ncomp < 1 || ncomp > 4) goto fail;
            if (mp + ncomp * 3 > mend) goto fail;
            max_h = 1; max_v = 1;
            for (int i = 0; i < ncomp; i++) {
                comps[i].id = mp[0];
                comps[i].hsamp = mp[1] >> 4;
                comps[i].vsamp = mp[1] & 15;
                comps[i].qt_id = mp[2];
                if (comps[i].hsamp < 1 || comps[i].hsamp > 4 || comps[i].vsamp < 1 || comps[i].vsamp > 4 ||
                    comps[i].qt_id >= 4) goto fail;
                if (comps[i].hsamp > max_h) max_h = comps[i].hsamp;
                if (comps[i].vsamp > max_v) max_v = comps[i].vsamp;
                mp += 3;
            }
            /* ITU-T T.81 A.2.2: a single-component frame is non-interleaved (1x1 block per MCU). */
            if (ncomp == 1) {
                comps[0].hsamp = 1;
                comps[0].vsamp = 1;
                max_h = 1;
                max_v = 1;
            }
            mcu_w = max_h * 8;
            mcu_h = max_v * 8;
            mcus_x = (w + mcu_w - 1) / mcu_w;
            mcus_y = (h + mcu_h - 1) / mcu_h;
            got_sof = true;
            is_progressive = (marker == 0xC2);
            if (is_progressive) {
                if (!jpeg_alloc_coeffs(w, h, ncomp, max_h, max_v, mcus_x, mcus_y, comps,
                                       coeffs, alloc_bx, alloc_by, nonint_bx, nonint_by)) {
                    goto fail;
                }
                use_coeff_buf = true;
            }
        } else if (marker == 0xC4) { /* DHT */
            while (mp + 17 <= mend) {
                uint8_t tc_th = *mp++;
                int tc = tc_th >> 4;
                int th = tc_th & 15;
                if (tc > 1 || th >= 4) goto fail;
                uint8_t bits[17];
                bits[0] = 0;
                int total = 0;
                for (int i = 1; i <= 16; i++) { bits[i] = *mp++; total += bits[i]; }
                if (total > 256 || mp + total > mend) goto fail;
                jpeg_huff *jh = (tc == 0) ? &dc_huff[th] : &ac_huff[th];
                memcpy(jh->huffval, mp, (size_t)total);
                mp += total;
                jh->total = total;
                int code = 0, k = 0;
                for (int l = 1; l <= 16; l++) {
                    if (bits[l] == 0) {
                        jh->maxcode[l] = -1;
                        jh->valoffset[l] = 0;
                    } else {
                        jh->valoffset[l] = code - k;
                        k += bits[l];
                        code += bits[l];
                        jh->maxcode[l] = code - 1;
                    }
                    code <<= 1;
                }
                jh->valid = true;
            }
        } else if (marker == 0xDD) { /* DRI */
            if (mp + 2 <= mend) restart_interval = (mp[0] << 8) | mp[1];
        } else if (marker == 0xEE && mend - mp >= 12 && memcmp(mp, "Adobe", 5) == 0) {
            adobe_transform = mp[11];
        } else if (marker == 0xDA) { /* SOS */
            if (!got_sof || mp + 1 > mend) goto fail;
            int ns = *mp++;
            if (ns < 1 || ns > ncomp || mp + ns * 2 + 3 > mend) goto fail;
            int scan_comp[4] = {-1, -1, -1, -1};
            bool seen_comp[4] = {false, false, false, false};
            for (int i = 0; i < ns; i++) {
                int cid = mp[0];
                int dc = mp[1] >> 4, ac = mp[1] & 15;
                mp += 2;
                if (dc >= 4 || ac >= 4) goto fail;
                int found = -1;
                for (int c = 0; c < ncomp; c++) {
                    if (comps[c].id == cid) { found = c; break; }
                }
                if (found < 0 || seen_comp[found]) goto fail;
                seen_comp[found] = true;
                scan_comp[i] = found;
                comps[found].dc_id = dc;
                comps[found].ac_id = ac;
            }
            int Ss = mp[0];
            int Se = mp[1];
            int Ah = mp[2] >> 4;
            int Al = mp[2] & 15;

            if (!is_progressive && !use_coeff_buf && ns == ncomp) {
                /* Fast single-scan baseline path (zero coefficient buffer allocation) */
                got_any_scan = true;
                baseline_single_scan = true;
                break;
            }

            if (!use_coeff_buf) {
                /* Multi-scan sequential JPEG (SOF0/SOF1 with ns < ncomp) */
                if (!jpeg_alloc_coeffs(w, h, ncomp, max_h, max_v, mcus_x, mcus_y, comps,
                                       coeffs, alloc_bx, alloc_by, nonint_bx, nonint_by)) {
                    goto fail;
                }
                use_coeff_buf = true;
            }

            if (is_progressive) {
                if (Ss > Se || Se > 63 || Al > 13 || Ah > 14) goto fail;
                if (Ss == 0 && Se != 0) goto fail;
                if (Ss > 0 && ns != 1) goto fail;
            }

            for (int i = 0; i < ns; i++) comps[scan_comp[i]].dc_pred = 0;
            int eobrun = 0;
            jpeg_bitr br = { src + pos, src + len, 0, 0, false };
            int mcu_count = 0;
            got_any_scan = true;

            if (ns == 1) {
                int c = scan_comp[0];
                const jpeg_huff *dch = &dc_huff[comps[c].dc_id];
                const jpeg_huff *ach = &ac_huff[comps[c].ac_id];
                int nbx = nonint_bx[c], nby = nonint_by[c];
                int abx = alloc_bx[c];
                bool scan_ok = true;
                for (int by = 0; by < nby && scan_ok; by++) {
                    for (int bx = 0; bx < nbx; bx++) {
                        if (restart_interval > 0 && mcu_count > 0 && (mcu_count % restart_interval) == 0) {
                            jpeg_handle_restart(&br, comps, ncomp, &eobrun);
                        }
                        int16_t *blk = coeffs[c] + ((size_t)by * (size_t)abx + (size_t)bx) * 64u;
                        if (!is_progressive) {
                            scan_ok = jpeg_seq_block(&br, dch, ach, &comps[c].dc_pred, blk);
                        } else if (Ss == 0) {
                            scan_ok = (Ah == 0)
                                ? jpeg_prog_dc_first(&br, dch, &comps[c].dc_pred, Al, blk)
                                : jpeg_prog_dc_refine(&br, Al, blk);
                        } else {
                            scan_ok = (Ah == 0)
                                ? jpeg_prog_ac_first(&br, ach, Ss, Se, Al, &eobrun, blk)
                                : jpeg_prog_ac_refine(&br, ach, Ss, Se, Al, &eobrun, blk);
                        }
                        if (!scan_ok) break;
                        mcu_count++;
                    }
                }
            } else {
                bool scan_ok = true;
                for (int my = 0; my < mcus_y && scan_ok; my++) {
                    for (int mx = 0; mx < mcus_x && scan_ok; mx++) {
                        if (restart_interval > 0 && mcu_count > 0 && (mcu_count % restart_interval) == 0) {
                            jpeg_handle_restart(&br, comps, ncomp, &eobrun);
                        }
                        for (int si = 0; si < ns && scan_ok; si++) {
                            int c = scan_comp[si];
                            int hs = comps[c].hsamp, vs = comps[c].vsamp;
                            int abx = alloc_bx[c];
                            const jpeg_huff *dch = &dc_huff[comps[c].dc_id];
                            const jpeg_huff *ach = &ac_huff[comps[c].ac_id];
                            for (int bv = 0; bv < vs && scan_ok; bv++) {
                                for (int bh = 0; bh < hs; bh++) {
                                    size_t bx = (size_t)mx * (size_t)hs + (size_t)bh;
                                    size_t by = (size_t)my * (size_t)vs + (size_t)bv;
                                    int16_t *blk = coeffs[c] + (by * (size_t)abx + bx) * 64u;
                                    if (!is_progressive) {
                                        scan_ok = jpeg_seq_block(&br, dch, ach, &comps[c].dc_pred, blk);
                                    } else {
                                        scan_ok = (Ah == 0)
                                            ? jpeg_prog_dc_first(&br, dch, &comps[c].dc_pred, Al, blk)
                                            : jpeg_prog_dc_refine(&br, Al, blk);
                                    }
                                    if (!scan_ok) break;
                                }
                            }
                        }
                        mcu_count++;
                    }
                }
            }
            pos = (size_t)(br.p - src);
        }
    }

    if (!got_sof || !got_any_scan || w <= 0 || h <= 0 || ncomp <= 0) goto fail;

    for (int c = 0; c < ncomp; c++) {
        if (!qt_valid[comps[c].qt_id]) goto fail;
    }

    size_t out_sz = (size_t)w * (size_t)h * (size_t)ncomp;
    uint8_t *out = (uint8_t *)calloc(out_sz, 1);
    if (!out) goto fail;

    /* ISO 32000-1 §7.4.8 Table 12 ColorTransform:
     *   0 = none (RGB / CMYK passthrough; never invert — /Decode handles inversion in PDF!)
     *   1 = YCbCr->RGB (3-comp)
     *   2 = YCCK->CMYK' (4-comp, Adobe APP14 transform == 2 or ColorTransform == 1) */
    int transform_mode = 0;
    if (ncomp == 3) {
        /* Without an Adobe marker, components called R, G and B are just that (as libjpeg reads them) */
        bool named_rgb = adobe_transform < 0 && comps[0].id == 'R' && comps[1].id == 'G' && comps[2].id == 'B';
        if (color_transform == 1 || (color_transform < 0 && adobe_transform != 0 && !named_rgb)) transform_mode = 1;
    } else if (ncomp == 4) {
        if (color_transform == 1 || (color_transform < 0 && adobe_transform == 2)) transform_mode = 2;
    }
    uint8_t comp_mcu[4][32 * 32]; /* up to 4x4 blocks of 8x8 */

    if (baseline_single_scan) {
        jpeg_bitr br = { src + pos, src + len, 0, 0, false };
        int mcu_count = 0;
        int dummy_eob = 0;

        for (int my = 0; my < mcus_y; my++) {
            for (int mx = 0; mx < mcus_x; mx++) {
                if (restart_interval > 0 && mcu_count > 0 && (mcu_count % restart_interval) == 0) {
                    jpeg_handle_restart(&br, comps, ncomp, &dummy_eob);
                }
                for (int c = 0; c < ncomp; c++) {
                    int hs = comps[c].hsamp, vs = comps[c].vsamp;
                    const jpeg_huff *dch = &dc_huff[comps[c].dc_id];
                    const jpeg_huff *ach = &ac_huff[comps[c].ac_id];
                    const uint16_t *qtab = qt[comps[c].qt_id];
                    for (int bv = 0; bv < vs; bv++) {
                        for (int bh = 0; bh < hs; bh++) {
                            int32_t coef[64];
                            memset(coef, 0, sizeof(coef));
                            int dc_cat = jpeg_decode_huff(&br, dch);
                            if (dc_cat < 0 || dc_cat > 15) { goto done_decode; }
                            int dc_diff = dc_cat ? jpeg_extend(jpeg_get_bits(&br, dc_cat), dc_cat) : 0;
                            comps[c].dc_pred += dc_diff;
                            coef[0] = comps[c].dc_pred * (int32_t)qtab[0];
                            int k = 1;
                            while (k < 64) {
                                int rs = jpeg_decode_huff(&br, ach);
                                if (rs < 0) goto done_decode;
                                if (rs == 0x00) break; /* EOB */
                                int run = rs >> 4;
                                int sz = rs & 15;
                                k += run;
                                if (k >= 64) break;
                                if (sz > 0) {
                                    int ac_v = jpeg_extend(jpeg_get_bits(&br, sz), sz);
                                    int idx = k_jpeg_zz[k];
                                    coef[idx] = ac_v * (int32_t)qtab[idx];
                                }
                                k++;
                            }
                            uint8_t blk[64];
                            jpeg_idct8x8(coef, blk);
                            int stride = hs * 8;
                            for (int by = 0; by < 8; by++) {
                                memcpy(comp_mcu[c] + (bv * 8 + by) * stride + bh * 8, blk + by * 8, 8);
                            }
                        }
                    }
                }
                jpeg_write_mcu(out, w, h, ncomp, max_h, max_v, mcu_w, mcu_h,
                               mx, my, comps, comp_mcu, transform_mode);
                mcu_count++;
            }
        }
    } else {
        /* Dequantize accumulated progressive / multi-scan DCT coefficients and run IDCT */
        for (int my = 0; my < mcus_y; my++) {
            for (int mx = 0; mx < mcus_x; mx++) {
                for (int c = 0; c < ncomp; c++) {
                    int hs = comps[c].hsamp, vs = comps[c].vsamp;
                    int abx = alloc_bx[c];
                    const uint16_t *qtab = qt[comps[c].qt_id];
                    int stride = hs * 8;
                    for (int bv = 0; bv < vs; bv++) {
                        for (int bh = 0; bh < hs; bh++) {
                            size_t bx = (size_t)mx * (size_t)hs + (size_t)bh;
                            size_t by = (size_t)my * (size_t)vs + (size_t)bv;
                            const int16_t *sc = coeffs[c] + (by * (size_t)abx + bx) * 64u;
                            int32_t coef[64];
                            for (int i = 0; i < 64; i++) {
                                coef[i] = (int32_t)sc[i] * (int32_t)qtab[i];
                            }
                            uint8_t blk[64];
                            jpeg_idct8x8(coef, blk);
                            for (int ry = 0; ry < 8; ry++) {
                                memcpy(comp_mcu[c] + (bv * 8 + ry) * stride + bh * 8, blk + ry * 8, 8);
                            }
                        }
                    }
                }
                jpeg_write_mcu(out, w, h, ncomp, max_h, max_v, mcu_w, mcu_h,
                               mx, my, comps, comp_mcu, transform_mode);
            }
        }
    }

done_decode:
    for (int c = 0; c < 4; c++) free(coeffs[c]);
    if (info) { info->w = w; info->h = h; info->ncomp = ncomp; }
    *out_data = out;
    *out_len = out_sz;
    return 0;

fail:
    for (int c = 0; c < 4; c++) free(coeffs[c]);
    return -1;
}
