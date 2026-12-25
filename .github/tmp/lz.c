#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <zlib.h>
/* The largest Flate stream of a file, in one go with the system zlib */
int main(int c,char**v){FILE*f=fopen(v[1],"rb");fseek(f,0,2);size_t n=ftell(f);rewind(f);unsigned char*b=malloc(n);if(fread(b,1,n,f)!=n)return 1;
 unsigned char*out=malloc(1<<20);double best=1e9;size_t got=0;
 for(int k=0;k<4;k++){size_t p=0;struct timespec a,z;double mb=0,t=0;
  for(;p+8<n;p++){if(memcmp(b+p,"stream\n",7)||(p>2&&!memcmp(b+p-3,"end",3)))continue;z_stream s;memset(&s,0,sizeof s);inflateInit(&s);s.next_in=b+p+7;s.avail_in=(unsigned)(n-p-7);size_t m=0;int r;
   clock_gettime(CLOCK_THREAD_CPUTIME_ID,&a);do{s.next_out=out;s.avail_out=1<<20;r=inflate(&s,0);m+=(1<<20)-s.avail_out;}while(r==Z_OK);clock_gettime(CLOCK_THREAD_CPUTIME_ID,&z);inflateEnd(&s);
   if(m>10000000){mb+=m/1e6;t+=(z.tv_sec-a.tv_sec)+(z.tv_nsec-a.tv_nsec)/1e9;}}
  if(t<best&&mb>0){best=t;got=(size_t)mb;}}
 printf("RESULT system zlib %zu MB at %.0f MB/s\n",got,got/best);}
