#!/usr/bin/env python3
"""costuras.py EXE...: bands of dashes far finer than a pixel, side by side, in shuffled order. Every pixel must be the same half
tone whatever surrounds them. Prints the error in levels; fails above 1."""
import math,os,random,re,subprocess,sys,tempfile
import numpy as np
T=tempfile.mkdtemp();a,w=.35,2.3;ux,uy=math.cos(a),math.sin(a);tri='0 0 1 rg 90 90 m 110 90 l 100 112 l f\n'
def pdf(c):
    b=c.encode();o=[b'<</Type/Catalog/Pages 2 0 R>>',b'<</Type/Pages/Kids[3 0 R]/Count 1>>',b'<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Contents 4 0 R>>',b'<</Length %d>>stream\n'%len(b)+b+b'\nendstream']
    d=b'%PDF-1.7\n';x=[]
    for i,q in enumerate(o):x.append(len(d));d+=b'%d 0 obj'%(i+1)+q+b'endobj\n'
    s=len(d);d+=b'xref\n0 5\n0000000000 65535 f \n'+b''.join(b'%010d 00000 n \n'%k for k in x)+b'trailer<</Size 5/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF'%s;open(T+'/f.pdf','wb').write(d)
random.seed(3);K=list(range(-80,81));random.shuffle(K);L=[]
for k in K:
    ox,oy=100-uy*w*k,100+ux*w*k;L.append('[0.000001 0.000001] 0 d %.6f %.6f m %.6f %.6f l S\n'%(ox-300*ux,oy-300*uy,ox+300*ux,oy+300*uy))
h='1 0 0 RG %g w\n'%w;b=h+''.join(L);bad=0
for name,c in(('alone',b),('rectangular clip','q 5 5 190 190 re W n\n'+b+'Q'),('clip with a hole','q 0 0 200 200 re 90 90 m 110 90 l 100 112 l h W* n\n'+b+'Q'),('figure under them',tri+b),('figure half way',h+''.join(L[:80])+tri+''.join(L[80:])),('q Q round each',h+''.join('q '+l[:-1]+' Q\n' for l in L))):
    pdf(c)
    for e in sys.argv[1:]:
        subprocess.run([e,T+'/f.pdf','200',T+'/s','1'],stdout=-3);r=open(T+'/s_p1.ppm','rb').read();m=re.match(rb'P6\s+(\d+)\s+(\d+)\s+255\s',r)
        g=np.frombuffer(r,np.uint8,-1,m.end()).reshape(200,200,3)[20:180,20:180,1].astype(float);g=abs(np.r_[g[:50],g[110:]]-127.5);bad+=int(g.max()>1.5)
        print('%-18s %-12s mean %.2f  worst %.0f'%(name,os.path.basename(e),g.mean(),g.max()))
sys.exit(1 if bad else 0)
