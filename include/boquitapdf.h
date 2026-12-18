#ifndef BOQUITAPDF_H
#define BOQUITAPDF_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct pgb_doc pgb_doc;

typedef struct pgb_page_box {
    double x0;
    double y0;
    double x1;
    double y1;
    double user_unit;
    int rotate;
} pgb_page_box;

typedef struct pgb_render_opts {
    uint32_t bg_rgba; /* 0xRRGGBBAA, default white 0xFFFFFFFF */
    int threads;      /* 0 = auto */
} pgb_render_opts;

const char *pgb_version(void);

pgb_doc *pgb_open_file(const char *path, char *err, size_t err_cap);
void pgb_close(pgb_doc *doc);

int pgb_page_count(pgb_doc *doc);
int pgb_page_info(pgb_doc *doc, int page_index, pgb_page_box *out_box);

/* Renders page_index (0-based) into RGB24 (w * h * 3 bytes) or RGBA32 (w * h * 4 bytes). */
int pgb_render_page_rgb(pgb_doc *doc, int page_index, int w, int h,
                        const pgb_render_opts *opts, uint8_t *out_rgb);
int pgb_render_page_rgba(pgb_doc *doc, int page_index, int w, int h,
                         const pgb_render_opts *opts, uint8_t *out_rgba);

#ifdef __cplusplus
}
#endif

#endif /* BOQUITAPDF_H */
