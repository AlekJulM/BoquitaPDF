#include "pgb_internal.h"

const char *pgb_version(void) {
    return "3.1.1";
}

int pgb_page_count(pgb_doc *doc) {
    return doc ? doc->page_count : 0;
}

int pgb_page_info(pgb_doc *doc, int page_index, pgb_page_box *out_box) {
    if (!doc || !out_box) return -1;
    if (doc->last_page_idx == page_index && doc->last_page_num > 0) {
        *out_box = doc->last_page_box;
        return 0;
    }
    pgb_page_resolved pr;
    if (pgb_resolve_page(doc, page_index, &pr) != 0) return -1;
    *out_box = pr.box;
    pgb_page_resolved_free(&pr);
    return 0;
}

int pgb_render_page_rgba(pgb_doc *doc, int page_index, int w, int h,
                         const pgb_render_opts *opts, uint8_t *out_rgba) {
    if (!doc || !out_rgba || w <= 0 || h <= 0) return -1;
    uint32_t bg = (opts && opts->bg_rgba) ? opts->bg_rgba : 0xFFFFFFFFu;
    int nt = (opts && opts->threads > 0) ? opts->threads : pgb_num_cpus();
    int rc = pgb_render_page_internal(doc, page_index, w, h, bg, nt, out_rgba);
    if (doc->xref_suspect && !doc->repaired && pgb_repair_document(doc) && page_index < doc->page_count) {
        /* An object was not where the xref said: draw again with the rebuilt table */
        rc = pgb_render_page_internal(doc, page_index, w, h, bg, nt, out_rgba);
    }
    return rc;
}

int pgb_render_page_rgb(pgb_doc *doc, int page_index, int w, int h,
                        const pgb_render_opts *opts, uint8_t *out_rgb) {
    if (!doc || !out_rgb || w <= 0 || h <= 0) return -1;
    size_t npx = (size_t)w * (size_t)h;
    uint8_t *rgba = (uint8_t *)malloc(npx * 4u);
    if (!rgba) return -1;
    int rc = pgb_render_page_rgba(doc, page_index, w, h, opts, rgba);
    if (rc == 0) {
        const uint8_t *s = rgba;
        uint8_t *d = out_rgb;
        for (size_t i = 0; i < npx; i++, s += 4, d += 3) {
            d[0] = s[0]; d[1] = s[1]; d[2] = s[2];
        }
    }
    free(rgba);
    return rc;
}
