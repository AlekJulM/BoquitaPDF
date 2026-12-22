/* BrotliDecode: Brotli compressed data (RFC 7932), as added to PDF 2.0. A cut or damaged stream gives what was decoded
 * before the damage. */
#include "pgb_internal.h"

enum { BR_FAST_BITS = 9, BR_MAX_SYMS = 704, BR_NEVER = 1 << 24 };

/* ---------------------------------------------------------------- bits, least significant first */
typedef struct br_in {
    const uint8_t *p, *end;
    uint64_t acc;
    int n;
    int past; /* zero bytes supplied after the end */
} br_in;

static inline void br_fill(br_in *in) {
    while (in->n <= 56) {
        if (in->p < in->end) in->acc |= (uint64_t)*in->p++ << in->n;
        else in->past++;
        in->n += 8;
    }
}

static inline uint32_t br_bits(br_in *in, int k) {
    if (in->n < k) br_fill(in);
    uint32_t v = (uint32_t)(in->acc & ((1ull << k) - 1ull));
    in->acc >>= k;
    in->n -= k;
    return v;
}

/* True once bits that are not in the data have been used */
static inline bool br_ended(const br_in *in) { return in->past * 8 > in->n; }

/* ---------------------------------------------------------------- prefix codes */
typedef struct br_code {
    uint16_t fast[1 << BR_FAST_BITS]; /* symbol << 4 | length, 0xFFFF when the code is longer */
    uint16_t count[16];
    uint16_t sym[BR_MAX_SYMS]; /* by length, then by value */
} br_code;

static void br_build_single(br_code *c, uint32_t sym) {
    for (int i = 0; i < 1 << BR_FAST_BITS; i++) c->fast[i] = (uint16_t)(sym << 4);
}

static void br_build(br_code *c, const uint8_t *len, int n) {
    uint16_t offs[16];
    memset(c->count, 0, sizeof(c->count));
    for (int i = 0; i < n; i++) c->count[len[i]]++;
    c->count[0] = 0;
    offs[1] = 0;
    for (int l = 1; l < 15; l++) offs[l + 1] = (uint16_t)(offs[l] + c->count[l]);
    for (int i = 0; i < n; i++) if (len[i]) c->sym[offs[len[i]]++] = (uint16_t)i;

    memset(c->fast, 0xFF, sizeof(c->fast));
    uint32_t code = 0, idx = 0;
    for (int l = 1; l <= BR_FAST_BITS; l++) {
        for (uint32_t k = 0; k < c->count[l]; k++, code++, idx++) {
            uint32_t rev = 0;
            for (int b = 0; b < l; b++) rev |= ((code >> b) & 1u) << (l - 1 - b);
            for (; rev < 1u << BR_FAST_BITS; rev += 1u << l) c->fast[rev] = (uint16_t)(c->sym[idx] << 4 | l);
        }
        code <<= 1;
    }
}

static inline uint32_t br_symbol(br_in *in, const br_code *c) {
    if (in->n < 15) br_fill(in);
    uint32_t e = c->fast[in->acc & ((1u << BR_FAST_BITS) - 1u)];
    if (PGB_LIKELY(e != 0xFFFFu)) {
        in->acc >>= e & 15u;
        in->n -= (int)(e & 15u);
        return e >> 4;
    }
    int code = 0, first = 0, idx = 0;
    for (int l = 1; l <= 15; l++) {
        code |= (int)br_bits(in, 1);
        int cnt = c->count[l];
        if (code - cnt < first) return c->sym[idx + code - first];
        idx += cnt;
        first = (first + cnt) << 1;
        code <<= 1;
    }
    return 0; /* complete codes never get here */
}

/* Section 3.4 and 3.5 */
static bool br_read_code(br_in *in, br_code *c, int alphabet) {
    uint8_t len[BR_MAX_SYMS] = { 0 };
    uint32_t skip = br_bits(in, 2);
    if (skip == 1) {
        int nsym = (int)br_bits(in, 2) + 1, width = 0;
        uint32_t s[4];
        while ((1 << width) < alphabet) width++;
        for (int i = 0; i < nsym; i++) {
            s[i] = br_bits(in, width);
            if (s[i] >= (uint32_t)alphabet) return false;
            for (int j = 0; j < i; j++) if (s[j] == s[i]) return false;
        }
        if (nsym == 1) {
            br_build_single(c, s[0]);
            return true;
        }
        static const uint8_t shape[4][4] = { { 1, 1 }, { 1, 2, 2 }, { 2, 2, 2, 2 }, { 1, 2, 3, 3 } };
        const uint8_t *l = shape[nsym == 4 && br_bits(in, 1) ? 3 : nsym - 2];
        for (int i = 0; i < nsym; i++) len[s[i]] = l[i];
        br_build(c, len, alphabet);
        return true;
    }

    static const uint8_t order[18] = { 1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    static const uint8_t cl_bits[16] = { 2, 2, 2, 3, 2, 2, 2, 4, 2, 2, 2, 3, 2, 2, 2, 4 };
    static const uint8_t cl_val[16] = { 0, 4, 3, 2, 0, 4, 3, 1, 0, 4, 3, 2, 0, 4, 3, 5 };
    uint8_t cl[18] = { 0 };
    int space = 32, used = 0, only = 0;
    for (int i = (int)skip; i < 18 && space > 0; i++) {
        if (in->n < 4) br_fill(in);
        uint32_t v = (uint32_t)(in->acc & 15u);
        in->acc >>= cl_bits[v];
        in->n -= cl_bits[v];
        cl[order[i]] = cl_val[v];
        if (cl_val[v]) {
            space -= 32 >> cl_val[v];
            used++;
            only = order[i];
        }
    }
    if (used == 0 || (used > 1 && space != 0)) return false;
    br_code lc;
    if (used == 1) br_build_single(&lc, (uint32_t)only);
    else br_build(&lc, cl, 18);

    int sym = 0, prev = 8, rep = 0, rep_len = -1;
    space = 32768;
    while (sym < alphabet && space > 0) {
        if (br_ended(in)) return false;
        int k = (int)br_symbol(in, &lc);
        if (k < 16) {
            rep = 0;
            len[sym++] = (uint8_t)k;
            if (k) {
                prev = k;
                space -= 32768 >> k;
            }
            continue;
        }
        int value = k == 16 ? prev : 0, extra = k - 14, old;
        if (rep_len != value) {
            rep = 0;
            rep_len = value;
        }
        old = rep;
        if (rep > 0) rep = (rep - 2) << extra;
        rep += (int)br_bits(in, extra) + 3;
        if (rep - old > alphabet - sym) return false;
        memset(len + sym, value, (size_t)(rep - old));
        sym += rep - old;
        if (value) space -= (rep - old) * (32768 >> value);
    }
    if (space != 0) return false;
    br_build(c, len, alphabet);
    return true;
}

/* 1..256, section 9.2 */
static int br_varlen(br_in *in) {
    if (!br_bits(in, 1)) return 1;
    int k = (int)br_bits(in, 3);
    return (1 << k) + 1 + (int)br_bits(in, k);
}

/* ---------------------------------------------------------------- block types and context maps */
typedef struct br_blocks {
    int ntypes, cur, prev;
    uint32_t left;
    br_code types, counts;
} br_blocks;

static uint32_t br_block_len(br_in *in, const br_code *c) {
    static const uint16_t base[26] = { 1, 5, 9, 13, 17, 25, 33, 41, 49, 65, 81, 97, 113, 145, 177, 209, 241, 305, 369, 497,
                                       753, 1265, 2289, 4337, 8433, 16625 };
    static const uint8_t extra[26] = { 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 24 };
    uint32_t s = br_symbol(in, c);
    return base[s] + br_bits(in, extra[s]);
}

static bool br_blocks_read(br_in *in, br_blocks *b) {
    b->ntypes = br_varlen(in);
    b->cur = 0;
    b->prev = 1;
    b->left = BR_NEVER;
    if (b->ntypes < 2) return true;
    if (!br_read_code(in, &b->types, b->ntypes + 2) || !br_read_code(in, &b->counts, 26)) return false;
    b->left = br_block_len(in, &b->counts);
    return true;
}

/* Counts one symbol, moving on to the next block when the current one is over */
static inline void br_blocks_step(br_in *in, br_blocks *b) {
    if (PGB_UNLIKELY(b->left == 0)) {
        if (b->ntypes < 2) {
            b->left = BR_NEVER;
        } else {
            int s = (int)br_symbol(in, &b->types);
            int next = s == 0 ? b->prev : s == 1 ? b->cur + 1 : s - 2;
            if (next >= b->ntypes) next -= b->ntypes;
            b->prev = b->cur;
            b->cur = next;
            b->left = br_block_len(in, &b->counts);
        }
    }
    b->left--;
}

static bool br_context_map(br_in *in, uint8_t *map, int size, int *ntrees) {
    memset(map, 0, (size_t)size);
    *ntrees = br_varlen(in);
    if (*ntrees < 2) return true;
    int rle = br_bits(in, 1) ? (int)br_bits(in, 4) + 1 : 0;
    br_code c;
    if (!br_read_code(in, &c, *ntrees + rle)) return false;
    for (int i = 0; i < size;) {
        int s = (int)br_symbol(in, &c);
        if (s == 0) {
            i++;
        } else if (s <= rle) {
            i += (1 << s) + (int)br_bits(in, s);
            if (i > size) return false;
        } else {
            map[i++] = (uint8_t)(s - rle);
        }
        if (br_ended(in)) return false;
    }
    if (br_bits(in, 1)) { /* inverse move to front */
        uint8_t mtf[256];
        for (int i = 0; i < 256; i++) mtf[i] = (uint8_t)i;
        for (int i = 0; i < size; i++) {
            int at = map[i];
            uint8_t v = mtf[at];
            memmove(mtf + 1, mtf, (size_t)at);
            map[i] = mtf[0] = v;
        }
    }
    return true;
}

/* ---------------------------------------------------------------- dictionary words */
static int br_upper(uint8_t *p) {
    if (p[0] < 0xC0) {
        if (p[0] >= 'a' && p[0] <= 'z') p[0] ^= 32;
        return 1;
    }
    if (p[0] < 0xE0) {
        p[1] ^= 32;
        return 2;
    }
    p[2] ^= 5;
    return 3;
}

/* Writes word `id` of `len` letters, transformed. Returns its size, or -1 */
static int br_word(uint8_t out[64], int len, uint32_t id) {
    static const uint8_t bits[25] = { 0, 0, 0, 0, 10, 10, 11, 11, 10, 10, 10, 10, 10, 9, 9, 8, 7, 7, 8, 7, 7, 6, 6, 5, 5 };
    if (len < 4 || len > 24) return -1;
    uint32_t at = 0, t = id >> bits[len];
    for (int l = 4; l < len; l++) at += (uint32_t)l << bits[l];
    if (t >= 121) return -1;
    const uint8_t *word = pgb_brotli_words + at + (id & ((1u << bits[len]) - 1u)) * (uint32_t)len;
    const uint8_t *tr = pgb_brotli_transforms + 3u * t;
    const uint8_t *pre = pgb_brotli_affixes + tr[0], *suf = pgb_brotli_affixes + tr[2];
    int op = tr[1], n = 0;
    if (op >= 12) { /* leave out the first letters */
        int cut = op - 11 < len ? op - 11 : len;
        word += cut;
        len -= cut;
    } else if (op >= 1 && op <= 9) {
        len = op < len ? len - op : 0;
    }
    memcpy(out, pre + 1, pre[0]);
    n = pre[0];
    memcpy(out + n, word, (size_t)len);
    if (op == 10) br_upper(out + n);
    else if (op == 11) for (int i = 0; i < len;) i += br_upper(out + n + i);
    n += len;
    memcpy(out + n, suf + 1, suf[0]);
    return n + suf[0];
}

/* ---------------------------------------------------------------- meta-blocks */
typedef struct br_state {
    br_in in;
    uint8_t *out;
    size_t len, cap;
    size_t window;
    uint32_t ring[4]; /* last distances, newest first */
    br_blocks lit, cmd, dist;
    uint8_t modes[256], lit_map[256 * 64], dist_map[256 * 4];
    br_code *codes;
    size_t codes_cap;
} br_state;

static bool br_reserve(br_state *s, size_t more) {
    size_t need = s->len + more + 64;
    if (need <= s->cap) return true;
    if (need > PGB_FILTER_MAX_OUT) return false;
    size_t cap = s->cap + s->cap / 2;
    if (cap < need) cap = need;
    uint8_t *n = (uint8_t *)realloc(s->out, cap);
    if (!n) return false;
    s->out = n;
    s->cap = cap;
    return true;
}

static uint32_t br_literal_context(int mode, uint32_t p1, uint32_t p2) {
    static const uint8_t mag[16] = { 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 6 };
    if (mode == 0) return p1 & 63u;
    if (mode == 1) return p1 >> 2;
    if (mode == 2) return pgb_brotli_utf8_ctx[p1] | pgb_brotli_utf8_ctx[256u + p2];
    uint32_t a = p1 == 0 ? 0u : p1 == 255u ? 7u : mag[p1 >> 4], b = p2 == 0 ? 0u : p2 == 255u ? 7u : mag[p2 >> 4];
    return a << 3 | b;
}

/* Section 4. False when the distance does not exist */
static bool br_distance(br_state *s, uint32_t code, int postfix, uint32_t direct, uint32_t *out) {
    static const uint8_t from[16] = { 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1 };
    static const int8_t add[16] = { 0, 0, 0, 0, -1, 1, -2, 2, -3, 3, -1, 1, -2, 2, -3, 3 };
    if (code < 16) {
        int64_t d = (int64_t)s->ring[from[code]] + add[code];
        *out = (uint32_t)d;
        return d > 0;
    }
    code -= 16;
    if (code < direct) {
        *out = code + 1;
        return true;
    }
    code -= direct;
    int nbits = 1 + (int)(code >> (postfix + 1));
    uint32_t high = code >> postfix, low = code & ((1u << postfix) - 1u);
    uint32_t base = ((2u + (high & 1u)) << nbits) - 4u;
    *out = ((base + br_bits(&s->in, nbits)) << postfix) + low + direct + 1u;
    return true;
}

static bool br_commands(br_state *s, size_t mlen) {
    static const uint16_t ins_base[24] = { 0, 1, 2, 3, 4, 5, 6, 8, 10, 14, 18, 26, 34, 50, 66, 98, 130, 194, 322, 578, 1090,
                                           2114, 6210, 22594 };
    static const uint8_t ins_extra[24] = { 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 12, 14, 24 };
    static const uint16_t copy_base[24] = { 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 18, 22, 30, 38, 54, 70, 102, 134, 198, 326,
                                            582, 1094, 2118 };
    static const uint8_t copy_extra[24] = { 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 24 };
    static const uint8_t cell_ins[11] = { 0, 0, 0, 0, 8, 8, 0, 16, 8, 16, 16 };
    static const uint8_t cell_copy[11] = { 0, 8, 0, 8, 0, 8, 16, 0, 16, 8, 16 };
    br_in *in = &s->in;
    int nlit, ndist;

    if (!br_blocks_read(in, &s->lit) || !br_blocks_read(in, &s->cmd) || !br_blocks_read(in, &s->dist)) return false;
    int postfix = (int)br_bits(in, 2);
    uint32_t direct = br_bits(in, 4) << postfix;
    for (int i = 0; i < s->lit.ntypes; i++) s->modes[i] = (uint8_t)br_bits(in, 2);
    if (!br_context_map(in, s->lit_map, 64 * s->lit.ntypes, &nlit)) return false;
    if (!br_context_map(in, s->dist_map, 4 * s->dist.ntypes, &ndist)) return false;
    size_t total = (size_t)nlit + (size_t)s->cmd.ntypes + (size_t)ndist;
    if (total > s->codes_cap) {
        br_code *n = (br_code *)realloc(s->codes, total * sizeof(br_code));
        if (!n) return false;
        s->codes = n;
        s->codes_cap = total;
    }
    br_code *lit = s->codes, *cmd = lit + nlit, *dst = cmd + s->cmd.ntypes;
    for (int i = 0; i < nlit; i++) if (!br_read_code(in, &lit[i], 256)) return false;
    for (int i = 0; i < s->cmd.ntypes; i++) if (!br_read_code(in, &cmd[i], 704)) return false;
    for (int i = 0; i < ndist; i++) if (!br_read_code(in, &dst[i], 16 + (int)direct + (48 << postfix))) return false;

    while (mlen > 0) {
        if (br_ended(in)) return false;
        br_blocks_step(in, &s->cmd);
        uint32_t c = br_symbol(in, &cmd[s->cmd.cur]);
        uint32_t ic = cell_ins[c >> 6] + ((c >> 3) & 7u), cc = cell_copy[c >> 6] + (c & 7u);
        size_t ins = ins_base[ic] + br_bits(in, ins_extra[ic]);
        size_t copy = copy_base[cc] + br_bits(in, copy_extra[cc]);
        if (ins > mlen) return false;
        mlen -= ins;
        for (; ins > 0; ins--) {
            /* The room grows with what is really decoded, not with what a broken header promises */
            if (s->len + 64 > s->cap && !br_reserve(s, 1)) return false;
            if (br_ended(in)) return false;
            br_blocks_step(in, &s->lit);
            uint32_t p1 = s->len > 0 ? s->out[s->len - 1] : 0, p2 = s->len > 1 ? s->out[s->len - 2] : 0;
            uint32_t ctx = br_literal_context(s->modes[s->lit.cur], p1, p2);
            s->out[s->len++] = (uint8_t)br_symbol(in, &lit[s->lit_map[64 * s->lit.cur + (int)ctx]]);
        }
        if (mlen == 0) break;

        uint32_t dcode = 0, d;
        if (c >= 128) {
            br_blocks_step(in, &s->dist);
            dcode = br_symbol(in, &dst[s->dist_map[4 * s->dist.cur + (copy > 4 ? 3 : (int)copy - 2)]]);
        }
        if (!br_distance(s, dcode, postfix, direct, &d)) return false;
        size_t reach = s->len < s->window ? s->len : s->window;
        if (d > reach) {
            uint8_t word[64];
            int n = copy <= 24 ? br_word(word, (int)copy, (uint32_t)(d - reach - 1)) : -1;
            if (n < 0 || (size_t)n > mlen || !br_reserve(s, (size_t)n)) return false;
            memcpy(s->out + s->len, word, (size_t)n);
            s->len += (size_t)n;
            mlen -= (size_t)n;
            continue;
        }
        if (dcode != 0) {
            memmove(s->ring + 1, s->ring, 3 * sizeof(s->ring[0]));
            s->ring[0] = d;
        }
        if (copy > mlen || !br_reserve(s, copy)) return false;
        uint8_t *o = s->out + s->len;
        if (d >= copy) memcpy(o, o - d, copy);
        else for (size_t i = 0; i < copy; i++) o[i] = o[(ptrdiff_t)i - (ptrdiff_t)d];
        s->len += copy;
        mlen -= copy;
    }
    return true;
}

static bool br_stream(br_state *s) {
    br_in *in = &s->in;
    int wbits = 16;
    if (br_bits(in, 1)) {
        int k = (int)br_bits(in, 3);
        if (k) {
            wbits = 17 + k;
        } else {
            k = (int)br_bits(in, 3);
            if (k == 1) return false;
            wbits = k ? 8 + k : 17;
        }
    }
    s->window = ((size_t)1 << wbits) - 16;
    for (;;) {
        bool last = br_bits(in, 1);
        if (last && br_bits(in, 1)) return true;
        int nib = 4 + (int)br_bits(in, 2);
        bool raw = false;
        size_t mlen = 0;
        if (nib == 7) { /* metadata, skipped */
            if (last || br_bits(in, 1)) return false;
            int n = (int)br_bits(in, 2);
            for (int i = 0; i < n; i++) mlen |= (size_t)br_bits(in, 8) << (8 * i);
            if (n) mlen++;
            raw = true;
        } else {
            for (int i = 0; i < nib; i++) mlen |= (size_t)br_bits(in, 4) << (4 * i);
            mlen++;
            if (!last) raw = br_bits(in, 1);
        }
        if (br_ended(in)) return false;
        if (raw) {
            br_bits(in, in->n & 7);
            /* Whole bytes that were read ahead go back */
            int back = in->n / 8 - in->past;
            in->p -= back > 0 ? back : 0;
            in->acc = 0;
            in->n = in->past = 0;
            size_t have = (size_t)(in->end - in->p), n = mlen < have ? mlen : have;
            if (nib != 7) {
                if (!br_reserve(s, n)) return false;
                memcpy(s->out + s->len, in->p, n);
                s->len += n;
            }
            in->p += n;
            if (n < mlen) return false;
        } else if (!br_commands(s, mlen)) {
            return false;
        }
        if (last) return true;
    }
}

int pgb_decode_brotli(const uint8_t *src, size_t len, uint8_t **out_data, size_t *out_len) {
    br_state *s = (br_state *)calloc(1, sizeof(*s));
    if (!s) return -1;
    s->in.p = src;
    s->in.end = src + len;
    s->ring[0] = 4; s->ring[1] = 11; s->ring[2] = 15; s->ring[3] = 16;
    s->cap = len < PGB_FILTER_MAX_OUT / 8 ? len * 4 + 1024 : PGB_FILTER_MAX_OUT;
    s->out = (uint8_t *)malloc(s->cap);
    bool ok = s->out && br_stream(s);
    int rc = ok || s->len > 0 ? 0 : -1;
    if (rc == 0) {
        *out_data = s->out;
        *out_len = s->len;
    } else {
        free(s->out);
    }
    free(s->codes);
    free(s);
    return rc;
}
