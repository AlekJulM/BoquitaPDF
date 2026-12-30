#include "pgb_internal.h"

/* CCITTFaxDecode: ITU-T T.4 Group 3 (one and two dimensional) and T.6 Group 4.
 * Lines are kept as lists of colour change positions, so the cost follows the runs, not the pixels. */

typedef struct ccitt_code {
    uint16_t code;
    uint8_t len;
    int16_t run;
} ccitt_code;

static const ccitt_code k_ccitt_white[] = {
    /* Terminating 0..63 */
    {0x35,8,0},{0x07,6,1},{0x07,4,2},{0x08,4,3},{0x0B,4,4},{0x0C,4,5},{0x0E,4,6},{0x0F,4,7},
    {0x13,5,8},{0x14,5,9},{0x07,5,10},{0x08,5,11},{0x08,6,12},{0x03,6,13},{0x34,6,14},{0x35,6,15},
    {0x2A,6,16},{0x2B,6,17},{0x27,7,18},{0x0C,7,19},{0x08,7,20},{0x17,7,21},{0x03,7,22},{0x04,7,23},
    {0x28,7,24},{0x2B,7,25},{0x13,7,26},{0x24,7,27},{0x18,7,28},{0x02,8,29},{0x03,8,30},{0x1A,8,31},
    {0x1B,8,32},{0x12,8,33},{0x13,8,34},{0x14,8,35},{0x15,8,36},{0x16,8,37},{0x17,8,38},{0x28,8,39},
    {0x29,8,40},{0x2A,8,41},{0x2B,8,42},{0x2C,8,43},{0x2D,8,44},{0x04,8,45},{0x05,8,46},{0x0A,8,47},
    {0x0B,8,48},{0x52,8,49},{0x53,8,50},{0x54,8,51},{0x55,8,52},{0x24,8,53},{0x25,8,54},{0x58,8,55},
    {0x59,8,56},{0x5A,8,57},{0x5B,8,58},{0x4A,8,59},{0x4B,8,60},{0x32,8,61},{0x33,8,62},{0x34,8,63},
    /* Make-up 64..1728 */
    {0x1B,5,64},{0x12,5,128},{0x17,6,192},{0x37,7,256},{0x36,8,320},{0x37,8,384},{0x64,8,448},{0x65,8,512},
    {0x68,8,576},{0x67,8,640},{0xCC,9,704},{0xCD,9,768},{0xD2,9,832},{0xD3,9,896},{0xD4,9,960},{0xD5,9,1024},
    {0xD6,9,1088},{0xD7,9,1152},{0xD8,9,1216},{0xD9,9,1280},{0xDA,9,1344},{0xDB,9,1408},{0x98,9,1472},{0x99,9,1536},
    {0x9A,9,1600},{0x18,6,1664},{0x9B,9,1728},
    /* Common extended make-up 1792..2560 */
    {0x08,11,1792},{0x0C,11,1856},{0x0D,11,1920},{0x12,12,1984},{0x13,12,2048},{0x14,12,2112},
    {0x15,12,2176},{0x16,12,2240},{0x17,12,2304},{0x1C,12,2368},{0x1D,12,2432},{0x1E,12,2496},{0x1F,12,2560}
};

static const ccitt_code k_ccitt_black[] = {
    /* Terminating 0..63 */
    {0x37,10,0},{0x02,3,1},{0x03,2,2},{0x02,2,3},{0x03,3,4},{0x03,4,5},{0x02,4,6},{0x03,5,7},
    {0x05,6,8},{0x04,6,9},{0x04,7,10},{0x05,7,11},{0x07,7,12},{0x04,8,13},{0x07,8,14},{0x18,9,15},
    {0x17,10,16},{0x18,10,17},{0x08,10,18},{0x67,11,19},{0x68,11,20},{0x6C,11,21},{0x37,11,22},{0x28,11,23},
    {0x17,11,24},{0x18,11,25},{0xCA,12,26},{0xCB,12,27},{0xCC,12,28},{0xCD,12,29},{0x68,12,30},{0x69,12,31},
    {0x6A,12,32},{0x6B,12,33},{0xD2,12,34},{0xD3,12,35},{0xD4,12,36},{0xD5,12,37},{0xD6,12,38},{0xD7,12,39},
    {0x6C,12,40},{0x6D,12,41},{0xDA,12,42},{0xDB,12,43},{0x54,12,44},{0x55,12,45},{0x56,12,46},{0x57,12,47},
    {0x64,12,48},{0x65,12,49},{0x52,12,50},{0x53,12,51},{0x24,12,52},{0x37,12,53},{0x38,12,54},{0x27,12,55},
    {0x28,12,56},{0x58,12,57},{0x59,12,58},{0x2B,12,59},{0x2C,12,60},{0x5A,12,61},{0x66,12,62},{0x67,12,63},
    /* Make-up 64..1728 */
    {0x0F,10,64},{0xC8,12,128},{0xC9,12,192},{0x5B,12,256},{0x33,12,320},{0x34,12,384},{0x35,12,448},
    {0x6C,13,512},{0x6D,13,576},{0x4A,13,640},{0x4B,13,704},{0x4C,13,768},{0x4D,13,832},{0x72,13,896},
    {0x73,13,960},{0x74,13,1024},{0x75,13,1088},{0x76,13,1152},{0x77,13,1216},{0x52,13,1280},{0x53,13,1344},
    {0x54,13,1408},{0x55,13,1472},{0x5A,13,1536},{0x5B,13,1600},{0x64,13,1664},{0x65,13,1728},
    /* Common extended make-up 1792..2560 */
    {0x08,11,1792},{0x0C,11,1856},{0x0D,11,1920},{0x12,12,1984},{0x13,12,2048},{0x14,12,2112},
    {0x15,12,2176},{0x16,12,2240},{0x17,12,2304},{0x1C,12,2368},{0x1D,12,2432},{0x1E,12,2496},{0x1F,12,2560}
};

/* Direct lookup by the next 13 bits; len 0 marks an invalid code */
typedef struct ccitt_hit { int16_t run; uint8_t len; } ccitt_hit;
static ccitt_hit g_runs[2][8192];
static pthread_once_t g_runs_once = PTHREAD_ONCE_INIT;

static void ccitt_fill(ccitt_hit *t, const ccitt_code *codes, size_t n) {
    for (size_t i = 0; i < n; i++) {
        int sh = 13 - codes[i].len;
        for (int k = 0; k < (1 << sh); k++) t[(codes[i].code << sh) | k] = (ccitt_hit){ codes[i].run, codes[i].len };
    }
}

static void ccitt_build(void) {
    ccitt_fill(g_runs[0], k_ccitt_white, sizeof(k_ccitt_white) / sizeof(k_ccitt_white[0]));
    ccitt_fill(g_runs[1], k_ccitt_black, sizeof(k_ccitt_black) / sizeof(k_ccitt_black[0]));
}

typedef struct fax_bits { const uint8_t *d; uint64_t pos, end; } fax_bits; /* positions in bits */

static uint32_t fax_peek(const fax_bits *b, int n) {
    uint32_t v = 0;
    uint64_t byte = b->pos >> 3;
    for (int i = 0; i < 4; i++) v = (v << 8) | (byte + (uint64_t)i < (b->end >> 3) ? b->d[byte + (uint64_t)i] : 0u);
    return (v << (b->pos & 7u)) >> (32 - n);
}

static int fax_run(fax_bits *b, int color) {
    int total = 0;
    for (;;) {
        ccitt_hit h = g_runs[color][fax_peek(b, 13)];
        if (h.len == 0 || b->pos >= b->end) return -1;
        b->pos += h.len;
        total += h.run;
        if (h.run < 64) return total;
        if (total > 1000000) return -1;
    }
}

/* Notes a change of colour at `x`. Of three in a row at the same place two cancel out, so that a line of
 * `cols` columns has at most 2 * (cols + 1) changes however many empty runs it codes. */
static inline int fax_change(int *cur, int n, int x) {
    if (n >= 2 && cur[n - 1] == x && cur[n - 2] == x) return n - 1;
    cur[n] = x;
    return n + 1;
}

/* Decodes one line into `cur` from `ref`; both end in at least three entries equal to `cols`. */
static bool fax_line(fax_bits *b, bool two_d, int cols, const int *ref, int *cur) {
    int n = 0, a0 = 0, color = 0, bi = 0;
    bool ok = true, start = true;
    while (a0 < cols) {
        if (!two_d) {
            int run = fax_run(b, color);
            if (run < 0) { ok = false; break; }
            a0 = a0 + run > cols ? cols : a0 + run;
            n = fax_change(cur, n, a0);
            color ^= 1;
            continue;
        }
        /* b1: first change on the reference line right of a0 towards the opposite colour */
        bi = (bi & ~1) | color;
        while (bi >= 2 && ref[bi - 2] > a0) bi -= 2;
        while (ref[bi] < cols && (start ? ref[bi] < a0 : ref[bi] <= a0)) bi += 2;
        int b1 = ref[bi];
        uint32_t v = fax_peek(b, 7);
        int a1;
        if (b->pos >= b->end) { ok = false; break; }
        if (v & 0x40u) { b->pos += 1; a1 = b1; }
        else if ((v >> 4) == 3u) { b->pos += 3; a1 = b1 + 1; }
        else if ((v >> 4) == 2u) { b->pos += 3; a1 = b1 - 1; }
        else if ((v >> 4) == 1u) {
            b->pos += 3;
            int r1 = fax_run(b, color);
            int r2 = r1 < 0 ? -1 : fax_run(b, color ^ 1);
            if (r2 < 0) { ok = false; break; }
            a0 = a0 + r1 > cols ? cols : a0 + r1;
            n = fax_change(cur, n, a0);
            a0 = a0 + r2 > cols ? cols : a0 + r2;
            n = fax_change(cur, n, a0);
            start = false;
            continue;
        }
        else if ((v >> 3) == 1u) { b->pos += 4; a0 = ref[bi] < cols ? ref[bi + 1] : cols; start = false; continue; }
        else if ((v >> 1) == 3u) { b->pos += 6; a1 = b1 + 2; }
        else if ((v >> 1) == 2u) { b->pos += 6; a1 = b1 - 2; }
        else if (v == 3u) { b->pos += 7; a1 = b1 + 3; }
        else if (v == 2u) { b->pos += 7; a1 = b1 - 3; }
        else { ok = false; break; }
        if (a1 < a0) a1 = a0;
        if (a1 > cols) a1 = cols;
        a0 = a1;
        n = fax_change(cur, n, a0);
        color ^= 1;
        start = false;
    }
    cur[n] = cur[n + 1] = cur[n + 2] = cur[n + 3] = cols;
    return ok;
}

static void fax_paint(const int *chg, int cols, uint8_t *row) {
    for (int i = 0; chg[i] < cols; i += 2) {
        int x = chg[i], e = chg[i + 1];
        while (x < e && (x & 7)) { row[x >> 3] |= (uint8_t)(0x80u >> (x & 7)); x++; }
        if (e - x >= 8) { memset(row + (x >> 3), 0xFF, (size_t)((e - x) >> 3)); x += (e - x) & ~7; }
        while (x < e) { row[x >> 3] |= (uint8_t)(0x80u >> (x & 7)); x++; }
    }
}

/* Writes `rows` lines (1 = black, `stride` bytes each) into zeroed `out`. Returns the lines decoded. */
int pgb_ccitt_lines(const uint8_t *src, size_t len, const pgb_ccitt_params *p,
                    uint8_t *out, size_t stride, int rows, size_t *consumed) {
    pthread_once(&g_runs_once, ccitt_build);
    int cols = p->columns;
    int *lines = (int *)malloc(((size_t)cols + 4u) * 4u * sizeof(int));
    if (!lines) return 0;
    int *ref = lines, *cur = lines + 2 * cols + 8;
    ref[0] = ref[1] = ref[2] = ref[3] = cols;
    fax_bits b = { src, 0, (uint64_t)len * 8u };
    int r = 0;
    while (r < rows) {
        bool two_d = p->k < 0;
        /* Fill bits and end-of-line codes in front of the line */
        int eols = 0;
        bool line_here = false;
        if (p->byte_align && !p->end_of_line) {
            /* What fills the byte and the zeros that a code may start with look like the end of a line when they are taken together */
            const int zeros = p->k < 0 ? 5 : 7;
            const fax_bits next = { src, (b.pos + 7u) & ~(uint64_t)7u, b.end };
            line_here = next.pos < b.end && fax_peek(&next, zeros + 1) != 0u;
        }
        while (!line_here) {
            uint64_t save = b.pos;
            while (p->k >= 0 && b.pos < b.end && fax_peek(&b, 12) == 0u) b.pos++;
            if (fax_peek(&b, 12) != 1u || b.pos >= b.end) {
                if (eols == 0 && p->k >= 0) b.pos = save;
                break;
            }
            b.pos += 12;
            eols++;
            if (p->k > 0) { two_d = fax_peek(&b, 1) == 0u; b.pos++; }
            if (eols >= 2) break;
        }
        if (eols >= 2 && (p->end_of_block || p->k < 0)) break;
        if (eols == 0) {
            if (p->byte_align) b.pos = (b.pos + 7u) & ~(uint64_t)7u;
            if (p->k > 0) { two_d = fax_peek(&b, 1) == 0u; b.pos++; }
        }
        if (b.pos >= b.end) break;
        bool ok = fax_line(&b, two_d, cols, ref, cur);
        if (!ok && b.pos >= b.end && cur[0] >= cols) break;
        fax_paint(cur, cols, out + (size_t)r * stride);
        r++;
        int *t = ref; ref = cur; cur = t;
        if (!ok) {
            if (p->k < 0) break;
            /* Resynchronise on the next end-of-line code */
            while (b.pos < b.end && fax_peek(&b, 12) != 1u) b.pos++;
        }
    }
    if (consumed) {
        if (p->k < 0 && fax_peek(&b, 24) == 0x001001u) b.pos += 24;
        uint64_t at = (b.pos + 7u) >> 3;
        *consumed = at > len ? len : (size_t)at;
    }
    free(lines);
    return r;
}

int pgb_decode_ccitt(const uint8_t *src, size_t len, const pgb_ccitt_params *params,
                     int rows, bool black_is_1, uint8_t **out_data, size_t *out_len) {
    pgb_ccitt_params p = *params;
    if (p.columns <= 0) p.columns = 1728;
    if (p.columns > 100000 || rows > 100000) return -1;
    bool know_rows = rows > 0;
    size_t stride = ((size_t)p.columns + 7u) / 8u;
    if (!know_rows) rows = (int)(PGB_FILTER_MAX_OUT / stride < 16384u ? PGB_FILTER_MAX_OUT / stride : 16384u);
    if ((uint64_t)stride * (uint64_t)rows > PGB_FILTER_MAX_OUT) return -1;
    uint8_t *out = (uint8_t *)calloc(stride, (size_t)rows);
    if (!out) return -1;
    int done = pgb_ccitt_lines(src, len, &p, out, stride, rows, NULL);
    if (!know_rows) rows = done;
    if (rows <= 0) { free(out); return -1; }
    *out_len = stride * (size_t)rows;
    if (!black_is_1) {
        for (size_t i = 0; i < *out_len; i++) out[i] = (uint8_t)~out[i];
    }
    *out_data = out;
    return 0;
}
