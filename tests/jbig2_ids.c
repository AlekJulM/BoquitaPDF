/* Compare the indexed symbol reader and the original line reader, including
 * start bit offsets, incomplete and malformed alphabets, and truncation. */
#include "pgb_jbig2.c"
#undef NDEBUG
#include <assert.h>

static uint32_t r = 492u;
static uint32_t next_u32(void) {
    r ^= r << 13; r ^= r >> 17; r ^= r << 5;
    return r;
}
int main(void) {
    enum { N=300 };
    uint64_t checked=0;
    for (int k=0; k<360; ++k) {
        jb_line lines[N]={0};
        uint32_t order[N]={0};
        uint8_t lengths[N]={0};
        int n=1+(int)(next_u32()%N);
        if (k%3==0) { /* full prefix tree, permuted */
            lengths[0]=1; lengths[1]=1;
            if (n<2) n=2;
            for (int i=2; i<n; ++i) {
                int j=next_u32()%i;
                if (lengths[j]<31) lengths[i]=++lengths[j];
            }
        } else if(k%3==1) {
            for(int i=0;i<n;i++) lengths[i]=next_u32()%34u;
        } else {
            for(int i=0;i<n;i++) lengths[i]=(i%7==0)?0:9+next_u32()%24u;
        }
        for(int i=0;i<n;i++) lines[i].pre=lengths[i];
        jb_table original={n,lines};
        huff_assign(&original);
        jb_ids index={.order=order};
        jb_ids_build(&index,lengths,n);
        for (int j=0; j<200; ++j) {
            uint8_t data[6];
            for (int p=0;p<6;p++) data[p]=(uint8_t)next_u32();
            int shift=(int)(next_u32()%8);
            if(j%2==0) {
                int id=next_u32()%n;
                unsigned len=lengths[id];
                if(len && len<=32) {
                    uint64_t v=(uint64_t)lines[id].code<<(48-len-shift);
                    for (int p=0;p<6;p++) data[p]=(uint8_t)(v>>((5-p)*8));
                }
            }
            jb_bits a={data, (j%5==0)?next_u32()%5:6, (unsigned)shift, false},b=a;
            int x=huff_line(&a,&original);
            uint32_t y=jb_ids_read(&b,&index);
            assert((x<0 ? UINT32_MAX:(uint32_t)x)==y);
            assert(a.pos==b.pos && a.over==b.over);
            ++checked;
        }
    }
    printf("%llu symbol probes matched the line reader, including consumed bits and end-of-input status\n",(unsigned long long)checked);
    return 0;
}
