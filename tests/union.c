/* Drawings made at random, small, whose shapes lie side by side, one on another, with holes or crossing, against how much of each pixel
 * they cover measured line by line, for pgb_union.c.
 *   cc -O2 -std=gnu11 -Iinclude -Isrc -o union tests/union.c src/pgb_union.c src/pgb_threads.c -lm -lpthread && ./union */
#include "pgb_internal.h"

enum { W = 47, H = 33, POINTS = 1 << 18, SUBS = 1 << 16, KINDS = 11 };

static pgb_pt pts[POINTS];
static pgb_path path;
static uint64_t state = 1;

static double any(double lo, double hi) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return lo + (hi - lo) * (double)(state >> 11) * 0x1p-53;
}

static void start(void) {
    path.subs[path.subs_len].start = (uint32_t)path.pts_len;
    path.subs[path.subs_len++].count = 0;
}
static void to(double x, double y) {
    path.pts[path.pts_len++] = (pgb_pt){ (float)x, (float)y };
    path.subs[path.subs_len - 1].count++;
}
static bool room(void) { return path.pts_len + 512 < POINTS && path.subs_len + 64 < SUBS; }

/* Bars side by side, each with pointed ends or not */
static void bars(double x, double y, double angle, double wide, double length, int n, bool pointed) {
    const double c = cos(angle), s = sin(angle);
#define AT(u, v) to(x + (u) * c - (v) * s, y + (u) * s + (v) * c)
    for (int i = 0; i < n; i++) {
        const double v = i * wide;
        start();
        AT(0.0, v);
        if (pointed) AT(-wide * 0.5, v + wide * 0.5);
        AT(0.0, v + wide);
        AT(length, v + wide);
        if (pointed) AT(length + wide * 0.5, v + wide * 0.5);
        AT(length, v);
    }
#undef AT
}

static void ring_of(double x, double y, double r, int n, int step, bool back) {
    start();
    for (int i = 0; i < n; i++) {
        const double t = (back ? -i : i) * step * 2.0 * M_PI / n;
        to(x + r * cos(t), y - r * sin(t));
    }
}

/* So many that they are not all resolved one by one. Only the needles lie at random */
static void draw_many(int kind) {
    if (kind == 7) {
        for (int i = 0; i < 30000; i++) {
            const double t = any(0, 6.28), w = any(0.001, 0.003), u = any(-W, 2 * W), v = any(-H, 2 * H);
            start();
            to(u, v);
            to(u + 60.0 * cos(t), v + 60.0 * sin(t));
            to(u - w * sin(t), v + w * cos(t));
        }
    } else if (kind == 8) { /* a mesh */
        enum { N = 100 };
        static pgb_pt at[N + 1][N + 1];
        const double x = any(-9, 9), y = any(-9, 9), wide = any(20, 60), high = any(10, 40);
        for (int i = 0; i <= N; i++) for (int j = 0; j <= N; j++) at[i][j] = (pgb_pt){ (float)(x + (j + any(0, 0.9)) * wide / N), (float)(y + (i + any(0, 0.9)) * high / N) };
        for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
            const pgb_pt a = at[i][j], b = at[i][j + 1], c = at[i + 1][j + 1], d = at[i + 1][j];
            start(); to(a.x, a.y); to(b.x, b.y); to(c.x, c.y);
            start(); to(a.x, a.y); to(c.x, c.y); to(d.x, d.y);
        }
    } else if (kind == 9) { /* discs in slices */
        for (int k = 0; k < 3; k++) {
            const double x = any(0, W), y = any(0, H), r = any(3, 20);
            for (int i = 0; i < 4000; i++) {
                const double t = i * 2.0 * M_PI / 4000, u = (i + 1) * 2.0 * M_PI / 4000;
                start(); to(x, y); to(x + r * cos(t), y + r * sin(t)); to(x + r * cos(u), y + r * sin(u));
            }
        }
    } else {
        for (int k = 0; k < 24; k++) bars(any(0, W), any(0, H), any(0, 6.28), any(0.004, 0.1), any(5, 40), 400, k & 1);
    }
}

static void draw(int kind) {
    path.pts_len = path.subs_len = 0;
    if (kind >= 7) { draw_many(kind); return; }
    const int parts = 1 + (int)any(0, 6);
    for (int k = 0; k < parts && room(); k++) {
        const double x = any(0, W), y = any(0, H), angle = (int)any(0, 3) ? (int)any(0, 4) * M_PI / 2.0 : any(0, 6.28);
        switch (kind) {
            case 0: bars(x, y, angle, any(0.004, 0.5), any(1, 40), 20 + (int)any(0, 100), true); break;
            case 1: bars(x, y, angle, any(0.004, 3), any(1, 40), 20 + (int)any(0, 60), false); break;
            case 2: /* across each other */
                bars(x, y, angle, any(0.01, 0.4), any(5, 40), 40, any(0, 1) < 0.5);
                bars(x, y, angle + any(0.1, 1.6), any(0.01, 0.4), any(5, 40), 40, any(0, 1) < 0.5);
                break;
            case 3: { /* a disc with a hole, and what goes over it */
                const double r = any(2, 14);
                ring_of(x, y, r, 40, 1, false);
                ring_of(x, y, r * any(0.2, 0.9), 40, 1, true);
                bars(x - r, y, angle, any(0.01, 0.1), 2.0 * r, 200, false);
                break;
            }
            case 4: /* needles */
                for (int i = 0; i < 120; i++) {
                    const double t = any(0, 6.28), l = any(2, 40), w = any(0, 1) < 0.7 ? 0.004 : any(0, 0.6), u = any(0, W), v = any(0, H);
                    start();
                    to(u, v);
                    to(u + l * cos(t), v + l * sin(t));
                    to(u - w * sin(t), v + w * cos(t));
                }
                break;
            case 5: { /* in one outline, with a way there and back to each */
                start();
                to(x, y);
                for (int i = 0; i < 80; i++) {
                    const double u = any(0, W), v = any(0, H), w = any(0.01, 2), h = any(0.01, 9);
                    to(u, v); to(u + w, v); to(u + w, v + h); to(u, v + h); to(u, v);
                    to(x, y);
                }
                break;
            }
            default: /* stars, that go around their middle more than once, and bars that share a side with them */
                for (int i = 0; i < 3; i++) ring_of(any(0, W), any(0, H), any(0.5, 9), 5 + 2 * (int)any(0, 4), 1 + (int)any(0, 3), false);
                bars(x, y, angle, any(0.02, 0.5), any(1, 40), 80, false);
                break;
        }
    }
    for (int k = 0, copies = (int)any(0, 4); k < copies && room(); k++) { /* the same again */
        const pgb_subpath q = path.subs[(size_t)any(0, (double)path.subs_len)];
        if (q.count > 256) continue;
        start();
        for (uint32_t i = 0; i < q.count; i++) to(path.pts[q.start + i].x, path.pts[q.start + i].y);
    }
}

typedef struct cut { double x; int way; } cut;
static int cut_order(const void *a, const void *b) {
    const double p = ((const cut *)a)->x, q = ((const cut *)b)->x;
    return (p > q) - (p < q);
}

/* By the middle of some lines through each row, exact along them */
static void measure(pgb_mat m, double *cover, int lines) {
    static cut cuts[POINTS];
    memset(cover, 0, sizeof(double) * W * H);
    for (int l = 0; l < H * lines; l++) {
        const double y = (l + 0.5) / lines;
        size_t n = 0;
        for (size_t s = 0; s < path.subs_len; s++) {
            const pgb_subpath *const q = &path.subs[s];
            for (uint32_t i = 0; i < q->count; i++) {
                const pgb_pt a = path.pts[q->start + i], b = path.pts[q->start + (i + 1 < q->count ? i + 1 : 0)];
                const double x0 = m.a * a.x + m.c * a.y + m.e, y0 = m.b * a.x + m.d * a.y + m.f, x1 = m.a * b.x + m.c * b.y + m.e, y1 = m.b * b.x + m.d * b.y + m.f;
                if ((y0 <= y) != (y1 <= y)) cuts[n++] = (cut){ x0 + (y - y0) * (x1 - x0) / (y1 - y0), y1 > y0 ? 1 : -1 };
            }
        }
        qsort(cuts, n, sizeof(*cuts), cut_order);
        int around = 0;
        for (size_t i = 0; i + 1 < n; i++) {
            around += cuts[i].way;
            if (!around) continue;
            const double x0 = PGB_MAX(cuts[i].x, 0.0), x1 = PGB_MIN(cuts[i + 1].x, (double)W);
            for (int px = (int)x0; px < x1; px++) cover[(l / lines) * W + px] += (PGB_MIN(x1, px + 1.0) - PGB_MAX(x0, (double)px)) / lines;
        }
    }
}

int main(int argc, char **argv) {
    static const char *const names[KINDS] = { "pointed bars", "bars", "crossed bars", "holes", "needles", "one outline", "stars", "many needles", "mesh", "slices", "many bars" };
    static const double most[KINDS] = { 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.05, 0.02, 0.02, 0.05 };
    static double cover[W * H];
    path.pts = pts;
    path.subs = (pgb_subpath *)calloc(SUBS, sizeof(*path.subs));
    const int first = argc > 1 ? atoi(argv[1]) : 1, rounds = argc > 2 ? atoi(argv[2]) : 20;
    int bad = 0;
    for (int kind = 0; kind < KINDS; kind++) {
        double worst = 0.0;
        int done = 0;
        const int all = kind < 7 ? rounds : (rounds + 9) / 10;
        for (int k = first; k < first + all; k++) {
            state = (uint64_t)(k * 16 + kind + 1) * 0x9e3779b97f4a7c15u;
            draw(kind);
            const double z = k % 3 ? 1.0 : any(0.4, 2.0), t = k % 4 ? 0.0 : any(0, 6.28);
            const pgb_mat m = { z * cos(t), z * sin(t), (k % 5 ? -z : z) * sin(t), (k % 5 ? z : -z) * cos(t), k % 5 ? 0.0 : any(0, 9), k % 5 ? 0.0 : any(0, H) };
            size_t stride;
            float *const got = pgb_union_cover(&path, m, W, H, &stride);
            if (!got) continue; /* left to the other ways */
            done++;
            measure(m, cover, kind < 7 ? 256 : 32);
            double off = 0.0;
            int at = 0;
            for (int i = 0; i < W * H; i++) {
                const double d = fabs(got[(size_t)(i / W) * stride + (size_t)(i % W)] - cover[i]);
                if (d > off) { off = d; at = i; }
            }
            const float was = got[(size_t)(at / W) * stride + (size_t)(at % W)];
            free(got);
            if (off > most[kind]) { printf("%s %d: %.4f instead of %.4f at %d, %d\n", names[kind], k, was, cover[at], at % W, at / W); bad++; }
            worst = PGB_MAX(worst, off);
        }
        printf("%-13s %3d of %d, worst %.4f\n", names[kind], done, all, worst);
        if (!done && kind < 8 && rounds >= 20) { printf("none of them went through\n"); bad++; }
    }
    free(path.subs);
    printf(bad ? "%d are wrong\n" : "all right\n", bad);
    return bad != 0;
}
