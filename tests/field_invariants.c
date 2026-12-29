/* White-box comparisons with the ordinary recursive predicate and an
 * independent integer overlap oracle, with no PDF parsing in the latter. */
#include "pgb_render.c"
#undef NDEBUG
#include <assert.h>
static uint32_t seed2=2859927u;
static uint32_t pick2(unsigned bound) { seed2=seed2*1664525u+1013904223u; return (seed2>>6)%bound; }

static void binary_check(void) {
    size_t pixels=0;
    for (int trial=0;trial<128;trial++) {
        int w=15+pick2(74),h=32+pick2(61);
        int sw=2*w+pick2(29*w),sh=2*h+pick2(29*h);
        if(trial%5==0){sw=31*w;sh=31*h;}
        int stride=(sw+7)/8, inv=trial&1;
        size_t bytes=(size_t)stride*sh;
        uint8_t *raw=malloc(bytes),*out=malloc((size_t)w*h*4);
        assert(out && raw);
        for (size_t i=0;i<bytes;i++) raw[i]=(uint8_t)pick2(256);
        pgb_surface dst={.w=w,.h=h,.rgba=out};
        pgb_field fld={.surface=&dst};
        gs_state st={.ca=1.f,.bm=PGB_BM_NORMAL};
        render_ctx rc={.field=&fld,.surf=&dst,.stk=&st,.nthreads=(trial%3)?1:8};
        pgb_mat m={w,0,0,-h,0,h};
        assert(!binary_paint(&rc,m,sw,sh,raw,bytes-1,inv));
        assert(binary_paint(&rc,m,sw,sh,raw,bytes,inv));
        for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
            int64_t sum=0,base=(int64_t)sw*sh;
            for(int j=y*sh/h;j*h<(y+1)*sh;j++){
                int dh=PGB_MIN((j+1)*h,(y+1)*sh)-PGB_MAX(j*h,y*sh);
                for(int i=x*sw/w;i*w<(x+1)*sw;i++){
                    int dx=PGB_MIN((i+1)*w,(x+1)*sw)-PGB_MAX(i*w,x*sw);
                    int bit=(raw[j*stride+i/8]>>(7-(i&7)))&1;
                    if(bit!=inv) sum+=dx*dh;
                }
            }
            int ref=(int)((510*sum+base)/(2*base));
            uint8_t *p=out+4*(y*w+x);
            assert(p[0]==ref && p[1]==ref && p[2]==ref && p[3]==255);
            ++pixels;
        }
        free(raw);free(out);
    }
    printf("Exact binary image area: 128 placements, %zu pixels, 128 truncated buffers declined.\n",pixels);
}
int main(int argc,char **argv) {
    assert(argc==2);
    binary_check();
    char msg[200];
    pgb_doc *doc=pgb_open_file(argv[1],msg,sizeof(msg));
    assert(doc);
    int positive=0,negative=0,miss=0;
    for (int rep=0;rep<4;rep++) {
        doc->reach_enabled=true;
        for(int k=0;k<240;k++) {
            int id=10+(rep%2?239-k:k);
            pgb_obj *v=pgb_load_obj(doc,id);
            assert(v);
            int seen[64],n=0;
            bool baseline=form_may_use_backdrop_rec(doc,v,seen,&n,0,false);
            int got=reach_try(doc,v,id);
            if(got>=0) {
                assert(got==(int)baseline);
                if(got)positive++;else negative++;
            } else miss++;
            pgb_obj_free(v);
        }
        free(doc->reach); doc->reach=NULL;
    }
    assert(positive>0 && negative>0);
    printf("DFS comparisons: %d conservative, %d independent, %d declined. Index bytes: %zu.\n",positive,negative,miss,sizeof(pgb_reach));
    for(int i=250;i<254;i++) {
        pgb_obj *v=pgb_load_obj(doc,i);
        assert(v);
        doc->reach_enabled=true;
        assert(reach_try(doc,v,i)==-1);
        free(doc->reach); doc->reach=NULL;
        pgb_obj_free(v);
    }
    puts("Isolated, knockout, non-Normal, and unknown edges fall back.");
    pgb_close(doc);
    return 0;
}
