#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "boquitapdf.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void json_str(const char *s) {
    putchar('"');
    for (; s && *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { putchar('\\'); putchar(c); }
        else if (c < 0x20) printf("\\u%04x", c);
        else putchar(c);
    }
    putchar('"');
}

static int save_ppm_from_rgba(const char *path, const uint8_t *rgba, int w, int h) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    if (fprintf(f, "P6\n%d %d\n255\n", w, h) <= 0) { fclose(f); return 0; }
    int block_rows = h < 64 ? h : 64;
    size_t block_px = (size_t)w * (size_t)block_rows;
    uint8_t *rgb = (uint8_t *)malloc(block_px * 3u);
    int ok = 1;
    if (!rgb) {
        size_t total = (size_t)w * (size_t)h;
        for (size_t i = 0; i < total; i++) {
            if (fwrite(rgba + i * 4u, 1, 3, f) != 3) { ok = 0; break; }
        }
        return !fclose(f) && ok;
    }
    for (int y = 0; y < h; y += block_rows) {
        int rows = h - y;
        if (rows > block_rows) rows = block_rows;
        size_t npx = (size_t)w * (size_t)rows;
        const uint8_t *s = rgba + (size_t)y * (size_t)w * 4u;
        uint8_t *d = rgb;
        for (size_t i = 0; i < npx; i++, s += 4, d += 3) {
            d[0] = s[0]; d[1] = s[1]; d[2] = s[2];
        }
        if (fwrite(rgb, 1, npx * 3u, f) != npx * 3u) { ok = 0; break; }
    }
    free(rgb);
    return !fclose(f) && ok;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "uso: %s FICHERO LADO_PX PREFIJO PAGINA [PAGINA...]\n", argv[0]);
        return 2;
    }

    const char *path = argv[1];
    long lado = strtol(argv[2], NULL, 10);
    const char *prefix = argv[3];
    if (lado <= 0 || lado > 16384) return 2;

    printf("{\"paso\":\"motor\",\"nombre\":"); json_str("BoquitaPDF");
    printf(",\"version\":"); json_str(pgb_version()); printf("}\n");
    fflush(stdout);

    char err[256] = {0};
    double t0 = now_sec();
    pgb_doc *doc = pgb_open_file(path, err, sizeof(err));
    double dt_open = now_sec() - t0;
    if (!doc) {
        printf("{\"paso\":\"abrir\",\"error\":"); json_str(err[0] ? err : "error"); printf("}\n");
        fflush(stdout);
        return 1;
    }

    int pages = pgb_page_count(doc);
    printf("{\"paso\":\"abrir\",\"s\":%.6f,\"paginas\":%d}\n", dt_open, pages);
    fflush(stdout);

    int errors = 0;
    /* One canvas for all the pages: a new one each time pays for its pages of memory again */
    uint8_t *rgba = NULL;
    size_t rgba_size = 0;
    for (int i = 4; i < argc; i++) {
        long req = strtol(argv[i], NULL, 10);
        int n = (req > 0 && req <= INT_MAX) ? (int)req : 0;
        if (n < 1 || n > pages) {
            printf("{\"paso\":\"pagina\",\"n\":%d,\"error\":\"la pagina no existe\"}\n", n);
            fflush(stdout);
            errors++;
            continue;
        }

        double tp0 = now_sec();
        pgb_page_box box;
        if (pgb_page_info(doc, n - 1, &box) != 0) {
            printf("{\"paso\":\"pagina\",\"n\":%d,\"error\":\"geometria invalida\"}\n", n);
            fflush(stdout);
            errors++;
            continue;
        }
        double uu = (box.user_unit > 0.0 && isfinite(box.user_unit)) ? box.user_unit : 1.0;
        double w = fabs(box.x1 - box.x0) * uu;
        double h = fabs(box.y1 - box.y0) * uu;
        int rot = ((box.rotate % 360) + 360) % 360;
        if (rot == 90 || rot == 270) { double t = w; w = h; h = t; }
        if (!(w > 0.0) || !isfinite(w)) w = 612.0;
        if (!(h > 0.0) || !isfinite(h)) h = 792.0;

        int wpx, hpx;
        if (w >= h) { wpx = (int)lado; hpx = (int)(lado * h / w + 0.5); }
        else        { hpx = (int)lado; wpx = (int)(lado * w / h + 0.5); }
        if (wpx < 1) wpx = 1;
        if (hpx < 1) hpx = 1;

        const size_t need = (size_t)wpx * (size_t)hpx * 4u;
        if (need > rgba_size) {
            free(rgba);
            rgba = (uint8_t *)malloc(need);
            rgba_size = rgba ? need : 0;
        }
        if (!rgba) { errors++; continue; }

        pgb_render_opts opts = { 0xFFFFFFFFu, 0 };
        int rc = pgb_render_page_rgba(doc, n - 1, wpx, hpx, &opts, rgba);
        double dt_pg = now_sec() - tp0;
        if (rc != 0) {
            printf("{\"paso\":\"pagina\",\"n\":%d,\"error\":\"fallo al renderizar\"}\n", n);
            fflush(stdout);
            errors++;
            continue;
        }

        printf("{\"paso\":\"pagina\",\"n\":%d,\"s\":%.6f,\"pt\":[%.3f,%.3f],\"px\":[%d,%d]}\n",
               n, dt_pg, w, h, wpx, hpx);
        fflush(stdout);

        char ppm[4096];
        snprintf(ppm, sizeof(ppm), "%s_p%d.ppm", prefix, n);
        if (!save_ppm_from_rgba(ppm, rgba, wpx, hpx)) errors++;
    }

    free(rgba);
    pgb_close(doc);
    return errors ? 1 : 0;
}
