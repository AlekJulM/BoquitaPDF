#ifndef PGB_MQ_H
#define PGB_MQ_H

/* MQ arithmetic decoder shared by JBIG2 (ITU-T T.88 Annex E) and JPEG 2000 (T.800 Annex C). */

#include <stddef.h>
#include <stdint.h>

typedef struct pgb_mq {
    const uint8_t *p, *end;
    uint32_t c, a;
    int ct;
    size_t over; /* bytes asked for past the end of the data */
} pgb_mq;

/* A context packs its probability state index (<< 1) and its more probable symbol (bit 0). */
typedef uint8_t pgb_mq_cx;

typedef struct pgb_mq_state { uint16_t qe; uint8_t nmps, nlps, sw; } pgb_mq_state;

static const pgb_mq_state k_mq_states[47] = {
    {0x5601,1,1,1},{0x3401,2,6,0},{0x1801,3,9,0},{0x0AC1,4,12,0},{0x0521,5,29,0},{0x0221,38,33,0},
    {0x5601,7,6,1},{0x5401,8,14,0},{0x4801,9,14,0},{0x3801,10,14,0},{0x3001,11,17,0},{0x2401,12,18,0},
    {0x1C01,13,20,0},{0x1601,29,21,0},{0x5601,15,14,1},{0x5401,16,14,0},{0x5101,17,15,0},{0x4801,18,16,0},
    {0x3801,19,17,0},{0x3401,20,18,0},{0x3001,21,19,0},{0x2801,22,19,0},{0x2401,23,20,0},{0x2201,24,21,0},
    {0x1C01,25,22,0},{0x1801,26,23,0},{0x1601,27,24,0},{0x1401,28,25,0},{0x1201,29,26,0},{0x1101,30,27,0},
    {0x0AC1,31,28,0},{0x09C1,32,29,0},{0x08A1,33,30,0},{0x0521,34,31,0},{0x0441,35,32,0},{0x02A1,36,33,0},
    {0x0221,37,34,0},{0x0141,38,35,0},{0x0111,39,36,0},{0x0085,40,37,0},{0x0049,41,38,0},{0x0025,42,39,0},
    {0x0015,43,40,0},{0x0009,44,41,0},{0x0005,45,42,0},{0x0001,45,43,0},{0x5601,46,46,0}
};

static inline void pgb_mq_bytein(pgb_mq *m) {
    uint32_t b = m->p < m->end ? m->p[0] : 0xFFu;
    uint32_t b1 = m->p + 1 < m->end ? m->p[1] : 0xFFu;
    if (m->p >= m->end) m->over++;
    if (b == 0xFFu) {
        if (b1 > 0x8Fu) {
            m->c += 0xFF00u;
            m->ct = 8;
        } else {
            m->p++;
            m->c += b1 << 9;
            m->ct = 7;
        }
    } else {
        m->p++;
        m->c += b1 << 8;
        m->ct = 8;
    }
}

static inline void pgb_mq_init(pgb_mq *m, const uint8_t *data, size_t len) {
    m->p = data;
    m->end = data + len;
    m->over = 0;
    m->c = (uint32_t)(len > 0 ? data[0] : 0xFFu) << 16;
    pgb_mq_bytein(m);
    m->c <<= 7;
    m->ct -= 7;
    m->a = 0x8000u;
}

static inline int pgb_mq_decode(pgb_mq *m, pgb_mq_cx *cx) {
    const pgb_mq_state *s = &k_mq_states[*cx >> 1];
    uint32_t qe = s->qe;
    int d = *cx & 1;
    m->a -= qe;
    if ((m->c >> 16) < qe) {
        /* LPS exchange */
        if (m->a < qe) {
            *cx = (uint8_t)((s->nmps << 1) | d);
        } else {
            int mps = d ^ s->sw;
            d ^= 1;
            *cx = (uint8_t)((s->nlps << 1) | mps);
        }
        m->a = qe;
    } else {
        m->c -= qe << 16;
        if (m->a & 0x8000u) return d;
        /* MPS exchange */
        if (m->a < qe) {
            int mps = d ^ s->sw;
            d ^= 1;
            *cx = (uint8_t)((s->nlps << 1) | mps);
        } else {
            *cx = (uint8_t)((s->nmps << 1) | d);
        }
    }
    do {
        if (m->ct == 0) pgb_mq_bytein(m);
        m->a <<= 1;
        m->c <<= 1;
        m->ct--;
    } while (!(m->a & 0x8000u));
    return d;
}

#endif
