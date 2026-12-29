"""Resource graphs exercise fanout, cycles, dependency order, duplicate names and depth."""
from pathlib import Path
import tempfile,random,subprocess,sys
def graph(dest):
    r=random.Random(3032525)
    bodies=['<< /Type /Catalog /Pages 2 0 R >>','<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
            '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 64 64] /Resources << >> >>',
            '<< /BM /Normal >>','<< /BM /Screen >>','<< /S /Transparency /I false /K false >>',
            '<< /S /Transparency /I true >>','<< /S /Transparency /K true >>','<< /PatternType 2 >>']
    for i in range(10,254):
        if i==10:children=[11,12,13,14]
        elif i<55:children=[i+1] if i<54 else [15]
        elif i<125:children=[r.randrange(55,i+1) for _ in range(r.randrange(6))]
        elif i<165:children=[r.randrange(55,125) for _ in range(10)]
        else:children=list(range(55,55+(i-165)%77))+[55,55,62,76]
        if i==253:children+=[5]
        gs=5 if i==252 else 4
        group=7 if i==250 else 8 if i==251 else 6
        refs=' '.join(f'/X{j} {v} 0 R' for j,v in enumerate(children))
        bodies.append(f'<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Resources << /XObject << {refs} >> /ExtGState << /A {gs} 0 R >> /Pattern << /P 9 0 R >> >> /Group {group} 0 R /Length 3 >>\nstream\nq Q\nendstream')
    s='%PDF-1.7\n'
    offsets=[]
    for i,v in enumerate(bodies,1):
        offsets.append(len(s))
        s+=f'{i} 0 obj\n{v}\nendobj\n'
    off=len(s)
    s+=f'xref\n0 {1+len(offsets)}\n0000000000 65535 f \n'+''.join(f'{k:010d} 00000 n \n' for k in offsets)
    s+=f'trailer\n<< /Root 1 0 R /Size {1+len(offsets)} >>\nstartxref\n{off}\n%%EOF\n'
    dest.write_bytes(s.encode('ascii'))
with tempfile.TemporaryDirectory(dir='.') as t:
    f=Path(t)/'graph.pdf'
    graph(f)
    subprocess.run([sys.argv[1],str(f)],check=True,timeout=180)
