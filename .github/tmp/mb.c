#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e3+t.tv_nsec/1e6;}
static uint8_t win[32768],lut[65536],rev[32768];
static void tab(void){for(int i=0;i<256;i++)lut[i]=i;for(int i=0;i<32768;i++)rev[i]=lut[0x8000+i]=win[32767-i];}
#if defined(__aarch64__)
static inline int dirty(uint16x8_t a,uint16x8_t b){return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vorrq_u16(a,b),8)),0)!=0;}
#define LOAD uint16x8_t a=vld1q_u16(p+k),b=vld1q_u16(p+k+8);
#define NARROW vst1q_u8(d+k,vcombine_u8(vmovn_u16(a),vmovn_u16(b)));
#else
static inline int dirty(__m128i a,__m128i b){return _mm_movemask_epi8(_mm_or_si128(a,b))&0xAAAA;}
#define LOAD __m128i a=_mm_loadu_si128((void*)(p+k)),b=_mm_loadu_si128((void*)(p+k+8));
#define NARROW _mm_storeu_si128((void*)(d+k),_mm_packus_epi16(_mm_and_si128(a,_mm_set1_epi16(255)),_mm_and_si128(b,_mm_set1_epi16(255))));
#endif
__attribute__((noinline)) static void v_now(const uint16_t*p,size_t n,uint8_t*d){size_t k=0;for(;k+16<=n;k+=16){LOAD if(!dirty(a,b)){NARROW}else for(int j=0;j<16;j++)d[k+j]=lut[p[k+j]];}for(;k<n;k++)d[k]=lut[p[k]];}
__attribute__((noinline)) static void v_lut(const uint16_t*p,size_t n,uint8_t*d){size_t k=0;for(;k+8<=n;k+=8){uint64_t x;memcpy(&x,p+k,8);uint64_t y;memcpy(&y,p+k+4,8);
 uint64_t r=(uint64_t)lut[x&0xffff]|(uint64_t)lut[(x>>16)&0xffff]<<8|(uint64_t)lut[(x>>32)&0xffff]<<16|(uint64_t)lut[x>>48]<<24|(uint64_t)lut[y&0xffff]<<32|(uint64_t)lut[(y>>16)&0xffff]<<40|(uint64_t)lut[(y>>32)&0xffff]<<48|(uint64_t)lut[y>>48]<<56;memcpy(d+k,&r,8);}for(;k<n;k++)d[k]=lut[p[k]];}
__attribute__((noinline)) static void v_mask(const uint16_t*p,size_t n,uint8_t*d){size_t k=0;for(;k+16<=n;k+=16){LOAD NARROW
#if defined(__aarch64__)
 uint8x16_t h=vcombine_u8(vshrn_n_u16(a,8),vshrn_n_u16(b,8));uint64_t m=vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(vcltzq_s8(vreinterpretq_s8_u8(h))),4)),0)&0x1111111111111111ull;while(m){int j=__builtin_ctzll(m)>>2;m&=m-1;d[k+j]=rev[p[k+j]&0x7fff];}
#else
 unsigned m=_mm_movemask_epi8(_mm_packs_epi16(a,b));while(m){int j=__builtin_ctz(m);m&=m-1;d[k+j]=rev[p[k+j]&0x7fff];}
#endif
 }for(;k<n;k++)d[k]=lut[p[k]];}
#if defined(__aarch64__)
__attribute__((noinline)) static void v_tbl(uint8_t*d,size_t n){uint8x16x4_t t0=vld1q_u8_x4(lut),t1=vld1q_u8_x4(lut+64),t2=vld1q_u8_x4(lut+128),t3=vld1q_u8_x4(lut+192);
 for(size_t k=0;k+16<=n;k+=16){uint8x16_t x=vld1q_u8(d+k),r=vqtbl4q_u8(t0,x);r=vorrq_u8(r,vqtbl4q_u8(t1,vsubq_u8(x,vdupq_n_u8(64))));r=vorrq_u8(r,vqtbl4q_u8(t2,vsubq_u8(x,vdupq_n_u8(128))));r=vorrq_u8(r,vqtbl4q_u8(t3,vsubq_u8(x,vdupq_n_u8(192))));vst1q_u8(d+k,r);}}
#endif
int main(int c,char**v){for(int i=0;i<32768;i++)win[i]="0123456789 .lmhfc\n"[rand()%18];void(*f[])(const uint16_t*,size_t,uint8_t*)={v_now,v_lut,v_mask};const char*nm[]={"now","lut always","mask + 32 KB"};double t[3]={0},mb=0;int bad=0;
 for(int i=1;i<c;i++){FILE*o=fopen(v[i],"rb");fseek(o,0,2);size_t n=ftell(o)/2;rewind(o);uint16_t*p=malloc(2*n);if(fread(p,2,n,o)!=n)return 1;fclose(o);uint8_t*d=malloc(n+16),*r=malloc(n+16);mb+=n/1e6;double b[3]={1e9,1e9,1e9};
  for(int k=0;k<40;k++)for(int j=0;j<3;j++){double t0=now();tab();f[j](p,n,d);double e=now()-t0;if(e<b[j])b[j]=e;if(!k){if(!j)memcpy(r,d,n);else bad+=memcmp(r,d,n)!=0;}}
  for(int j=0;j<3;j++)t[j]+=b[j];free(p);free(d);free(r);}
 for(int j=0;j<3;j++)printf("RESULT %-14s %.2f GB/s  (535 MB: %.0f ms of CPU)\n",nm[j],mb/t[j],535*t[j]/mb);
#if defined(__aarch64__)
 {size_t n=2000000;uint8_t*d=malloc(n);memset(d,'7',n);double b=1e9;for(int k=0;k<60;k++){double t0=now();v_tbl(d,n);double e=now()-t0;if(e<b)b=e;}printf("RESULT bytes by vqtbl4  %.2f GB/s\n",n/1e6/b);}
#endif
 printf("RESULT different %d\n",bad);}
