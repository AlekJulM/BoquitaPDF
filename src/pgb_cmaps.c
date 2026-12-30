#include "pgb_internal.h"
#include <pthread.h>

/* The predefined CMaps, unpacked the first time each one is asked for and kept */
typedef struct cmap_span { uint32_t lo, hi, cid; uint8_t n; } cmap_span; /* in order of n and lo, and apart */
struct pgb_predef {
    const pgb_cmap_entry *e;
    const pgb_predef *base; /* where to look for what is not here */
    cmap_span *span;
    int len;
};
static _Atomic(pgb_predef *) g_loaded[96];
static pthread_mutex_t g_loading = PTHREAD_MUTEX_INITIALIZER;

static bool take(const uint8_t **p, const uint8_t *end, uint64_t *v) {
    *v = 0;
    for (int k = 0; *p < end && k < 42; k += 7) {
        const uint8_t b = *(*p)++;
        *v |= (uint64_t)(b & 127u) << k;
        if (b < 128) return true;
    }
    return false;
}

static pgb_predef *unpack(int i) {
    const pgb_cmap_entry *const e = &pgb_cmap_entries[i];
    pgb_predef *t = (pgb_predef *)calloc(1, sizeof(*t));
    uint8_t *raw = (uint8_t *)malloc((size_t)e->raw_len + 8u);
    cmap_span *span = (cmap_span *)malloc((size_t)(e->n + 1) * sizeof(cmap_span));
    if (!t || !raw || !span || pgb_inflate_zlib_into(e->packed, (size_t)e->packed_len, raw, (size_t)e->raw_len + 8u) != e->raw_len) {
        free(t); free(raw); free(span);
        return NULL;
    }
    const uint8_t *p = raw, *const end = raw + e->raw_len;
    uint32_t code = 0, cid = 0;
    uint64_t n = 0, v, more, leap; /* a code of 4 bytes and one bit more */
    int len = 0;
    while (len < e->n && take(&p, end, &v)) {
        if (v == 0) {
            if (!take(&p, end, &n)) break;
            code = 0;
            continue;
        }
        v--;
        more = 0;
        if (((v & 1u) && !take(&p, end, &more)) || !take(&p, end, &leap)) break;
        const uint32_t lo = code + (uint32_t)(v >> 1), hi = lo + (uint32_t)more;
        cid += (uint32_t)(leap & 1u ? 0u - (leap + 1u) / 2u : leap / 2u);
        span[len++] = (cmap_span){ lo, hi, cid, (uint8_t)n };
        code = hi + 1u;
        cid += (uint32_t)more + 1u;
    }
    free(raw);
    *t = (pgb_predef){ e, NULL, span, len };
    return t;
}

static const pgb_predef *loaded(int i) {
    if (i < 0 || i >= pgb_cmap_entries_len || i >= (int)(sizeof(g_loaded) / sizeof(g_loaded[0]))) return NULL;
    pgb_predef *t = atomic_load_explicit(&g_loaded[i], memory_order_acquire);
    if (t) return t;
    const pgb_predef *const base = loaded(pgb_cmap_entries[i].parent); /* always an earlier one */
    if (pgb_cmap_entries[i].parent >= 0 && !base) return NULL;
    pthread_mutex_lock(&g_loading);
    t = atomic_load_explicit(&g_loaded[i], memory_order_relaxed);
    if (!t && (t = unpack(i)) != NULL) {
        t->base = base;
        atomic_store_explicit(&g_loaded[i], t, memory_order_release);
    }
    pthread_mutex_unlock(&g_loading);
    return t;
}

const pgb_predef *pgb_predef_cmap(const char *name) {
    for (int i = 0; i < pgb_cmap_entries_len; i++) if (!strcmp(pgb_cmap_entries[i].name, name)) return loaded(i);
    return NULL;
}
const pgb_cmap_entry *pgb_predef_entry(const pgb_predef *t) { return t->e; }

uint32_t pgb_predef_cid(const pgb_predef *t, uint32_t code, int n) {
    for (; t; t = t->base) {
        int a = 0, b = t->len;
        while (a < b) {
            const int m = (a + b) / 2;
            if (t->span[m].n < n || (t->span[m].n == n && t->span[m].hi < code)) a = m + 1;
            else b = m;
        }
        if (a < t->len && t->span[a].n == n && t->span[a].lo <= code) return t->span[a].cid ? t->span[a].cid + (code - t->span[a].lo) : 0;
    }
    return 0;
}

static uint32_t from_utf16(uint32_t code, int n) {
    return n == 4 ? 0x10000u + (((code >> 16) - 0xD800u) << 10) + ((code & 0xFFFFu) - 0xDC00u) : code;
}

enum { ORDERINGS = 4, CIDS = 32768, TEXT_MAPS = 5 };
/* The map that says what the CIDs are, and those for what it leaves out: vertical forms, and the letters of half a width,
 * which some collections give only to the codes of one byte */
static const char *const k_ordering[ORDERINGS][1 + TEXT_MAPS] = {
    { "GB1", "UniGB-UTF16-H", "UniGB-UCS2-H", "GBK-EUC-H", "UniGB-UTF16-V" },
    { "CNS1", "UniCNS-UTF16-H", "UniCNS-UCS2-H", "ETen-B5-H", "UniCNS-UTF16-V" },
    { "Japan1", "UniJIS-UTF16-H", "UniJIS-UCS2-HW-H", "UniJIS2004-UTF16-H", "90ms-RKSJ-H", "UniJIS-UTF16-V" },
    { "Korea1", "UniKS-UTF16-H", "UniKS-UCS2-H", "KSCms-UHC-HW-H", "UniKS-UTF16-V" },
};
static uint32_t *g_text[ORDERINGS];
static pthread_once_t g_text_once[ORDERINGS] = { PTHREAD_ONCE_INIT, PTHREAD_ONCE_INIT, PTHREAD_ONCE_INIT, PTHREAD_ONCE_INIT };

/* Of the characters with the same CID, the first that is not a radical, which look like the ideograph */
static void text_of(int k) {
    uint32_t *const text = (uint32_t *)calloc(CIDS, sizeof(uint32_t));
    for (int m = 1; text && m <= TEXT_MAPS && k_ordering[k][m]; m++) {
        const pgb_predef *const t = pgb_predef_cmap(k_ordering[k][m]);
        const bool unicode = strncmp(k_ordering[k][m], "Uni", 3) == 0;
        for (int i = 0; t && i < t->len; i++) {
            const cmap_span *const s = &t->span[i];
            if (!unicode && s->n != 1) continue;
            for (uint32_t j = 0; j <= s->hi - s->lo && s->cid + j < CIDS; j++) {
                uint32_t *const out = &text[s->cid + j], code = s->lo + j;
                if (s->cid + j == 0 || (*out && !(m == 1 && *out >= 0x2E80 && *out <= 0x2FDF))) continue;
                if (unicode) *out = from_utf16(code, s->n);
                else if (code < 0x7F) *out = code;
                else if (code > 0xA0 && code < 0xE0 && k == 2) *out = 0xFF61u + (code - 0xA1u); /* katakana */
            }
        }
    }
    g_text[k] = text;
}
static void text_of_0(void) { text_of(0); }
static void text_of_1(void) { text_of(1); }
static void text_of_2(void) { text_of(2); }
static void text_of_3(void) { text_of(3); }

uint32_t pgb_cid_unicode(const char *ordering, uint32_t cid) {
    static void (*const make[ORDERINGS])(void) = { text_of_0, text_of_1, text_of_2, text_of_3 };
    for (int k = 0; k < ORDERINGS; k++) {
        if (strcmp(ordering, k_ordering[k][0]) != 0) continue;
        pthread_once(&g_text_once[k], make[k]);
        return g_text[k] && cid < CIDS ? g_text[k][cid] : 0;
    }
    return 0;
}
