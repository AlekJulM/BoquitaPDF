/* The rounded transfer must agree with the byte compositor. */
#include "pgb_internal.h"
#undef NDEBUG
#include <assert.h>
static uint32_t state = 6215611u;
static uint32_t random_u32(void) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return state;
}
static float uniform(void) { return (float)(random_u32() % 65536u) / 65535.f; }
static void transitions(void) {
    uint64_t count = 0;
    for (unsigned a = 0; a < 256; a++) {
        for (unsigned v = 0; v <= a; v++) {
            pgb_over_map t = {0};
            pgb_rank_init(&t.channels);
            float c = a ? (float)v / a : 0;
            pgb_over_append(&t, c, c, c, (float)a / 255.f);
            uint8_t table[256][4];
            pgb_rank_expand(&t.channels, table);
            unsigned prev = 0;
            for (unsigned d = 0; d < 256; d++) {
                unsigned term = (d * (255u-a) + 127u) / 255u;
                uint8_t *pt = table[d];
                assert(pt[0] == v + term && pt[1] == pt[0] && pt[2] == pt[0]);
                assert(pt[3] == a + term);
                assert(!d || (unsigned)pt[0]-prev <= 1);
                prev = pt[0];
                ++count;
            }
            assert((!memcmp(t.channels.lo,t.channels.hi,4)) == (a == 255u));
        }
    }
    printf("Exhaustive source/alpha/input triples: %llu\n",(unsigned long long)count);
}
static void histories(void) {
    unsigned resolved = 0;
    for (int trial = 0; trial < 1000; ++trial) {
        pgb_over_map t = {0};
        uint8_t oracle[256][4];
        pgb_rank_init(&t.channels);
        for (int x = 0; x < 256; x++) memset(oracle[x], x, 4);
        int depth = 1 + random_u32()%180;
        for (int k = 0; k < depth; k++) {
            unsigned a = random_u32()%((trial%3) ? 255 : 13);
            unsigned color[] = {random_u32()%(a+1u), random_u32()%(a+1u), random_u32()%(a+1u), a};
            float den = (float)(a ? a : 1u);
            pgb_over_append(&t,color[0]/den,color[1]/den,color[2]/den,(float)a/255.f);
            for (int x=0; x<256; ++x) for (int j=0; j<4; ++j)
                oracle[x][j] = (uint8_t)(color[j] + (oracle[x][j]*(255u-a)+127u)/255u);
        }
        uint8_t table[256][4];
        pgb_rank_expand(&t.channels,table);
        const bool constant=!memcmp(t.channels.lo,t.channels.hi,4);
        for (int x=0; x<256; ++x) assert(!memcmp(table[x],oracle[x],4));
        assert(constant == (!memcmp(oracle[0],oracle[255],4)));
        resolved += constant;
    }
    printf("1000 histories, 256 inputs each, %u independent of the backdrop\n",resolved);
}
static void pixels(void) {
    enum { W=527,H=32 };
    uint8_t *bg=malloc(W*H*4), *ref=malloc(W*H*4), *got=malloc(W*H*4);
    assert(bg && ref && got);
    pgb_surface s={.w=W,.h=H};
    unsigned solved=0, independent=0, declined=0;
    for (int trial=0;trial<750;trial++) {
        pgb_plan_room room={0};
        for (int k=0;k<W*H*4;k++) bg[k]=(trial%4 ? (uint8_t)random_u32() : 120);
        memcpy(ref,bg,W*H*4); memcpy(got,bg,W*H*4);
        s.rgba=ref;
        int n = trial%7==0 ? 128 : 4+(int)(random_u32()%34);
        const pgb_fill_plan *f[PGB_OVER_MAX];
        for (int i=0;i<n;i++) {
            double x=0, y=0, w=W, h=H;
            if (trial%3) {
                x=(int)(random_u32()%275)-10+uniform(); y=(int)(random_u32()%17)-3+uniform();
                w=(random_u32()%224)+182+uniform(); h=(random_u32()%18)+10+uniform();
                if (trial%6==2) { y=0; h=H; }
                if (i%9==2) { x=fabs(x); w=.07; }
                if (i%11==7) { y=fabs(y); h=.00009; }
            }
            pgb_path path;
            pgb_path_init(&path); pgb_path_rect(&path,x,y,w,h);
            const float r=uniform(),g=uniform(),b=uniform(),a=trial%5 ? uniform() : .007f;
            f[i]=pgb_raster_fill_plan(&s,(pgb_clip_state){0},&path,pgb_mat_ident(),i%2,r,g,b,a,PGB_BM_NORMAL,NULL,&room);
            assert(pgb_over_candidate(f[i]));
            pgb_raster_fill_rows(f[i],0,H);
            pgb_path_free(&path);
        }
        s.rgba=got;
        bool frozen=pgb_over_strip(f,n,0,H,true);
        if (!frozen) assert(!memcmp(got,bg,W*H*4));
        independent+=frozen;
        bool ok=frozen || pgb_over_strip(f,n,0,H,false);
        if (ok) { solved++; assert(!memcmp(got,ref,W*H*4)); }
        else { declined++; assert(!memcmp(got,bg,W*H*4)); }
        pgb_plan_room_free(&room);
    }
    assert(solved > 100 && independent > 0 && declined > 0);
    printf("750 strips: %u compiled (%u independent), %u clean fallbacks\n",solved,independent,declined);
    free(bg); free(ref); free(got);
}
int main(void) {
    printf("Map bytes: %zu\n",sizeof(pgb_over_map));
    transitions(); histories(); pixels(); return 0;
}
