import sys
f=sys.argv[1]+'/src/pgb_deflate.c';s=open(f).read()
def r(a,b):
    global s
    assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
r('    w->secs[idx] = thread_cpu_s() - t0;\n',"""    w->secs[idx] = thread_cpu_s() - t0;
    if (!known && w->results[idx].ok) fprintf(stderr, "SPEC %zu %.6f\\n", w->results[idx].pre_len + w->results[idx].clean_len, w->secs[idx]);
""")
if len(sys.argv)>2:
    r('    out->pre_len = pre_len;\n','    out->pre_len = pre_len;\n    { static int q; int n = __sync_fetch_and_add(&q, 1); if (!has_known_window && n % 40 == 7 && pre_len > 1000000) { char b[40]; snprintf(b, 40, "/tmp/pre_%d.bin", n); FILE *o = fopen(b, "wb"); fwrite(out->pre, 2, pre_len, o); fclose(o); } }\n')
open(f,'w').write(s)
