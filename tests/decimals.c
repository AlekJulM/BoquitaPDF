/* Reads lines with how many bytes a number takes, the bits it has to give and its text, and gives the text to all that read
 * numbers: see decimals.py */
#include "../src/pgb_font.c"
#include "pgb_words.h"
#include <locale.h>

static long bad;

static void check(const char *who, const char *text, size_t len, uint64_t want, double got) {
    uint64_t bits;
    memcpy(&bits, &got, 8);
    if (bits == want || bad++ >= 20) return;
    memcpy(&got, &want, 8);
    printf("%s, %.60s%s (%zu bytes): %016llx instead of %016llx, %.17g\n", who, text, len > 60 ? "..." : "", len, (unsigned long long)bits,
           (unsigned long long)want, got);
}

/* The same number in the form that fonts have: half a byte for each digit. Gives how many bytes, or 0 if it cannot be written so */
static size_t write_cff(uint8_t *to, const char *text, size_t len) {
    size_t n = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t half;
        if (text[i] >= '0' && text[i] <= '9') half = (uint8_t)(text[i] - '0');
        else if (text[i] == '.') half = 10;
        else if (text[i] == '-') half = 14;
        else if ((text[i] | 32) == 'e') { half = 11; if (text[i + 1] == '-') { half = 12; i++; } else if (text[i + 1] == '+') i++; }
        else return 0;
        to[n / 2] = (uint8_t)(n & 1 ? to[n / 2] | half : half << 4);
        n++;
    }
    to[n / 2] = (uint8_t)(n & 1 ? to[n / 2] | 15 : 255);
    return n / 2 + 1;
}

int main(int argc, char **argv) {
    static char line[1 << 20];
    static uint8_t b[(1 << 20) + 256];
    long lines = 0;
    if (argc > 1 && !setlocale(LC_ALL, argv[1])) { printf("there is no %s here\n", argv[1]); return 2; }
    while (fgets(line, sizeof(line), stdin)) {
        size_t takes = 0;
        unsigned long long want = 0;
        int at = 0;
        if (sscanf(line, "%zu %llx %n", &takes, &want, &at) < 2) return 2;
        const char *const text = strchr(strchr(line, ' ') + 1, ' ') + 1;
        const size_t len = strcspn(text, "\n");
        lines++;
        memset(b, ' ', len + 256);
        memcpy(b, text, len);
        double x = 7.0;
        const uint8_t *p = pgb_parse_double_slow(b, b + len, &x);
        check("slow", text, len, want, x);
        if (p != b + takes && bad++ < 20) printf("slow, %.60s: takes %zu bytes instead of %zu\n", text, (size_t)(p - b), takes);
        x = 7.0;
        p = pgb_fast_parse_double(b, b + len + 64, &x);
        check("quick", text, len, want, x);
        if (p != b + takes && bad++ < 20) printf("quick, %.60s: takes %zu bytes instead of %zu\n", text, (size_t)(p - b), takes);
        if (takes == 0 || takes != len) continue; /* from here on, only numbers that are well written */
#if PGB_WORDS
        if (len < WORDS_SPAN - 256) {
            pgb_words w;
            b[len + 1] = 'm';
            words_init(&w, b);
            words_read(&w, b, b + len + 200);
            for (int i = 0; i < w.n && i < 1; i++) if (w.nums[i] == 1) check("words", text, len, want, w.v[0]);
            b[len + 1] = ' ';
        }
#endif
        size_t pos = 0;
        pgb_obj *const o = pgb_parse_obj_at(b, len + 8, &pos);
        if (!pgb_obj_as_num(o, &x)) x = 7.0;
        if (want << 1 || (o && o->type == PGB_OBJ_REAL)) check("object", text, len, want, x);
        pgb_obj_free(o);
        static uint8_t font[(1 << 19) + 8];
        const size_t n = write_cff(font, text, len);
        if (n) {
            const uint8_t *q = font;
            check("font", text, len, want, cff_real(&q, font + n));
            if (q != font + n && bad++ < 20) printf("font, %.60s: takes %zu bytes instead of %zu\n", text, (size_t)(q - font), n);
        }
    }
    printf("%ld numbers, %ld wrong, where a half is %.1f\n", lines, bad, 0.5);
    return bad != 0;
}
