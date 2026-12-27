// Adaptador de BoquitaPDF para pdf-arena (API en C: boquitapdf.h). Protocolo: ver ../comun.h.
// Se compila con `medir/arena.py compilar` (ver CMakeLists.txt de esta carpeta).
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "boquitapdf.h"
#include "comun.h"

enum { MAX_LADO = 16384 };

static int guardar_ppm_desde_rgba(const char *ruta, const uint8_t *rgba, int w, int h) {
    FILE *f = fopen(ruta, "wb");
    if (!f) return 0;
    if (fprintf(f, "P6\n%d %d\n255\n", w, h) <= 0) {
        fclose(f);
        return 0;
    }
    int filas_bloque = 64;
    if (filas_bloque > h) filas_bloque = h;
    size_t npx_bloque = (size_t)w * (size_t)filas_bloque;
    uint8_t *rgb = (uint8_t *)malloc(npx_bloque * 3u);
    int ok = 1;
    if (!rgb) {
        size_t total = (size_t)w * (size_t)h;
        for (size_t i = 0; i < total; i++) {
            if (fwrite(rgba + i * 4u, 1, 3, f) != 3) {
                ok = 0;
                break;
            }
        }
        return !fclose(f) && ok;
    }
    for (int y = 0; y < h; y += filas_bloque) {
        int filas = h - y;
        if (filas > filas_bloque) filas = filas_bloque;
        size_t npx = (size_t)w * (size_t)filas;
        const uint8_t *s = rgba + (size_t)y * (size_t)w * 4u;
        uint8_t *d = rgb;
        for (size_t i = 0; i < npx; i++) {
            d[0] = s[0];
            d[1] = s[1];
            d[2] = s[2];
            s += 4;
            d += 3;
        }
        if (fwrite(rgb, 1, npx * 3u, f) != npx * 3u) {
            ok = 0;
            break;
        }
    }
    free(rgb);
    return !fclose(f) && ok;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "uso: %s FICHERO LADO_PX PREFIJO PAGINA [PAGINA...]\n", argv[0]);
        return 2;
    }

    const char *ruta = argv[1];
    const char *prefijo = argv[3];
    char *fin = NULL;
    long lado = strtol(argv[2], &fin, 10);
    if (!fin || *fin != '\0' || lado <= 0 || lado > MAX_LADO) {
        fprintf(stderr, "boquitapdf: el lado debe estar entre 1 y %d\n", MAX_LADO);
        return 2;
    }

    evento_motor("BoquitaPDF", pgb_version());

    char err[256] = {0};
    double t = ahora();
    pgb_doc *doc = pgb_open_file(ruta, err, sizeof(err));
    double dt_abrir = ahora() - t;
    if (!doc) {
        evento_error("abrir", 0, err[0] ? err : "no se pudo abrir el PDF");
        return 1;
    }

    int paginas = pgb_page_count(doc);
    evento_abrir(dt_abrir, paginas);

    int errores = 0;
    /* Un solo lienzo para todas las páginas: pedir uno nuevo cada vez cuesta otra vez sus páginas de memoria */
    uint8_t *rgba = NULL;
    size_t tam_rgba = 0;
    for (int i = 4; i < argc; i++) {
        char *pfin = NULL;
        long pedida = strtol(argv[i], &pfin, 10);
        int n = (pfin && *pfin == '\0' && pedida > 0 && pedida <= INT_MAX) ? (int)pedida : 0;
        if (n < 1 || n > paginas) {
            evento_error("pagina", n, "la página no existe");
            errores++;
            continue;
        }

        double tp0 = ahora();
        pgb_page_box box;
        if (pgb_page_info(doc, n - 1, &box) != 0) {
            evento_error("pagina", n, "no se pudo leer la geometría de la página");
            errores++;
            continue;
        }

        double uu = (box.user_unit > 0.0 && isfinite(box.user_unit)) ? box.user_unit : 1.0;
        double w = fabs(box.x1 - box.x0) * uu;
        double h = fabs(box.y1 - box.y0) * uu;
        int rot = ((box.rotate % 360) + 360) % 360;
        if (rot == 90 || rot == 270) {
            double tmp = w;
            w = h;
            h = tmp;
        }
        if (!(w > 0.0) || !isfinite(w)) w = 612.0;
        if (!(h > 0.0) || !isfinite(h)) h = 792.0;

        int wpx = 0, hpx = 0;
        encajar(w, h, (int)lado, &wpx, &hpx);

        const size_t hacen_falta = (size_t)wpx * (size_t)hpx * 4u;
        if (hacen_falta > tam_rgba) {
            free(rgba);
            rgba = (uint8_t *)malloc(hacen_falta);
            tam_rgba = rgba ? hacen_falta : 0;
        }
        if (!rgba) {
            evento_error("pagina", n, "sin memoria");
            errores++;
            continue;
        }

        pgb_render_opts opts = {0};
        opts.bg_rgba = 0xFFFFFFFFu;
        int rc = pgb_render_page_rgba(doc, n - 1, wpx, hpx, &opts, rgba);
        double dt_pag = ahora() - tp0;

        if (rc != 0) {
            evento_error("pagina", n, "error al dibujar la página");
            errores++;
            continue;
        }

        evento_pagina(n, dt_pag, w, h, wpx, hpx);

        char ppm[4096];
        if (strlen(prefijo) + 24 >= sizeof(ppm)) {
            fprintf(stderr, "boquitapdf: ruta de salida demasiado larga\n");
            errores++;
            continue;
        }
        ruta_ppm(ppm, sizeof(ppm), prefijo, n);
        if (!guardar_ppm_desde_rgba(ppm, rgba, wpx, hpx)) {
            fprintf(stderr, "boquitapdf: no se pudo escribir %s\n", ppm);
            errores++;
        }
    }

    free(rgba);
    pgb_close(doc);
    return errores ? 1 : 0;
}
