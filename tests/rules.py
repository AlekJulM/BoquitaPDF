#!/usr/bin/env python3
"""Rules of ISO 32000 that few files use, each in a PDF of one page and with the colour that must come out.

    python3 tests/rules.py EXE
"""
import hashlib, os, struct, subprocess, sys, tempfile, zlib

EXE = os.path.abspath(sys.argv[1])
TMP = tempfile.TemporaryDirectory()
D = TMP.name

def pdf(name,objs,trail=b'',xref=None):
    o=b'%PDF-1.7\n';off={}
    for k,v in objs.items():off[k]=len(o);o+=b'%d 0 obj\n'%k+v+b'\nendobj\n'
    x=len(o);n=max(objs)+1
    o+=(xref or b'xref\n0 %d\n0000000000 65535 f \n'%n+b''.join(b'%010d 00000 n \n'%off.get(i,0) for i in range(1,n)))+b'trailer\n<</Size %d/Root 1 0 R%s>>\nstartxref\n%d\n%%%%EOF\n'%(n,trail,x)
    open(os.path.join(D,name+'.pdf'),'wb').write(o)
S=lambda d,x=b'':b'<<'+x+b'/Length %d>>\nstream\n'%len(d)+d+b'\nendstream'
def page(name,content,res=b'',more={},**k):
    d={1:b'<</Type/Catalog/Pages 2 0 R>>',2:b'<</Type/Pages/Kids[3 0 R]/Count 1>>',3:b'<</Type/Page/Parent 2 0 R/MediaBox[0 0 500 500]/Contents 4 0 R/Resources<<'+res+b'>>>>',4:S(content)};d.update(more);pdf(name,d,**k)
E={}
def t(name,exp,content,res=b'',more={},**k):
    page(name,content,res,more,**k);E[name]=exp
F=b'0 0 500 500 re f';K=b'/FunctionType 2/Domain[0 1]/N 1'
def fn(n,a,b):return b'<</FunctionType 4/Domain[%s]/Range[%s]'%(b'0 1 '*n,b'0 1 '*3)
sep=lambda ps,n:S(ps,b'/FunctionType 4/Domain[%s]/Range[0 1 0 1 0 1]'%(b'0 1 '*n))
# Default spaces: to a DeviceN that swaps channels
dn=lambda n:b'[/DeviceN[%s]/DeviceRGB 9 0 R]'%b''.join(b'/C%d'%i for i in range(n))
t('def_rgb',[(250,250,(0,0,255))],b'1 0 0 rg '+F,b'/ColorSpace<</DefaultRGB[/CalRGB<</WhitePoint[0.9505 1 1.089]/Matrix[0.1805 0.0722 0.9505 0.3576 0.7152 0.1192 0.4124 0.2126 0.0193]/Gamma[2.2 2.2 2.2]>>]>>')
t('def_gray',[(250,250,(255,0,0))],b'0.3 g '+F,b'/ColorSpace<</DefaultGray 8 0 R>>',{8:dn(1),9:sep(b'{pop 1 0 0}',1)})
t('def_cmyk',[(250,250,(0,255,0))],b'0 1 1 0 k '+F,b'/ColorSpace<</DefaultCMYK 8 0 R>>',{8:dn(4),9:sep(b'{pop pop pop pop 0 1 0}',4)})
t('def_cs',[(250,250,(0,255,0))],b'/DeviceCMYK cs 0 1 1 0 sc '+F,b'/ColorSpace<</DefaultCMYK 8 0 R>>',{8:dn(4),9:sep(b'{pop pop pop pop 0 1 0}',4)})
t('def_img',[(250,250,(255,0,0))],b'q 500 0 0 500 0 0 cm /I Do Q',b'/ColorSpace<</DefaultGray 8 0 R>>/XObject<</I 5 0 R>>',{5:S(bytes([90]*4),b'/Subtype/Image/Width 2/Height 2/BitsPerComponent 8/ColorSpace/DeviceGray'),8:dn(1),9:sep(b'{pop 1 0 0}',1)})
# PS
for n,ps,c in(('ps_not',b'{pop 5 not -6 eq {0 1 0}{1 0 0} ifelse}',(0,255,0)),('ps_not_bool',b'{pop 1 2 lt not {1 0 0}{0 1 0} ifelse}',(0,255,0)),('ps_shift',b'{pop -1 -1 bitshift 2147483647 eq {0 1 0}{1 0 0} ifelse}',(0,255,0)),('ps_shl',b'{pop 1 31 bitshift 0 lt {0 1 0}{1 0 0} ifelse}',(0,255,0)),('ps_not_mix',b'{pop 7 3 and not -4 eq true false xor and {0 1 0}{1 0 0} ifelse}',(0,255,0))):
    t(n,[(250,250,c)],b'/CS cs .5 scn '+F,b'/ColorSpace<</CS[/Separation/X/DeviceRGB 9 0 R]>>',{9:sep(ps,1)})
# Type 3
def t3(name,exp,proc,fm,txt,extra={}):
    t(name,exp,txt,b'/Font<</F 5 0 R>>',{5:b'<</Type/Font/Subtype/Type3/FontBBox[0 0 1000 1000]/FontMatrix[%s]/FirstChar 97/LastChar 97/Widths[1000]/Encoding<</Differences[97/a]>>/CharProcs<</a 6 0 R>>/Resources<<>>>>'%fm,6:S(proc)})
W3=(255,255,255)
t3('t3_d1',[(150,350,(0,0,255))],b'1000 0 0 0 1000 1000 d1 1 0 0 rg 0 0 1000 1000 re f',b'.001 0 0 .001 0 0',b'0 0 1 rg BT /F 100 Tf 100 100 Td (a) Tj ET')
t3('t3_rot',[(50,450,(0,0,255)),(150,450,W3),(50,350,(0,0,255)),(150,350,W3)],b'1000 0 d0 0 0 500 1000 re f',b'0 .001 -.001 0 0 0',b'0 0 1 rg BT /F 100 Tf 100 0 Td 0 1 -1 0 100 25 Tm (a) Tj ET'.replace(b'0 1 -1 0 100 25 Tm',b'1 0 0 1 100 25 Tm')+b' 0 0 1 rg 25 100 50 100 re f')
t3('t3_tr3',[(150,350,W3)],b'1000 0 d0 0 0 1000 1000 re f',b'.001 0 0 .001 0 0',b'0 0 1 rg BT 3 Tr /F 100 Tf 100 100 Td (a) Tj ET')
# nested forms, 28 levels
o={5+i:S(b'/X Do' if i<27 else b'0 1 0 rg '+F,b'/Type/XObject/Subtype/Form/BBox[0 0 500 500]/Resources<<%s>>'%(b'/XObject<</X %d 0 R>>'%(6+i) if i<27 else b'')) for i in range(28)}
t('form28',[(250,250,(0,255,0))],b'/X Do',b'/XObject<</X 5 0 R>>',o)
o2={k:v.replace(b'/Resources',b'/Group<</S/Transparency/I true>>/Resources') for k,v in o.items()}
t('group28',[(250,250,(0,255,0))],b'/X Do',b'/XObject<</X 5 0 R>>',o2)
# mesh: named space, BBox
v=b''.join(bytes([0])+struct.pack('>HH',x,y)+b'\x80' for x,y in((0,0),(65535,0),(0,65535),(65535,0),(0,65535),(65535,65535)))
t('mesh_cs',[(250,250,(255,0,0)),(20,250,W3)],b'/S sh',b'/ColorSpace<</C1 8 0 R>>/Shading<</S 5 0 R>>',{5:S(v,b'/ShadingType 4/ColorSpace 8 0 R/BBox[100 0 400 500]/BitsPerCoordinate 16/BitsPerComponent 8/BitsPerFlag 8/Decode[0 500 0 500 0 1]'),8:dn(1),9:sep(b'{pop 1 0 0}',1)})
t('sh_bg',[(20,20,(0,255,0))],b'/Pattern cs /P scn '+F,b'/Pattern<</P<</PatternType 2/Shading<</ShadingType 2/ColorSpace/DeviceRGB/Background[0 1 0]/Coords[200 0 300 0]/Function<</FunctionType 2/Domain[0 1]/N 1/C0[1 0 0]/C1[1 0 0]>>>>>>>>')
# pattern with a string in marked content, uncoloured with two colours
t('pat_str',[(250,250,(255,0,0))],b'/Pattern cs /P scn '+F,b'/Pattern<</P 5 0 R>>',{5:S(b'1 0 0 rg (q) pop /A <</B (0 1 0 rg)>> BDC 0 0 50 50 re f EMC',b'/PatternType 1/PaintType 1/TilingType 1/BBox[0 0 50 50]/XStep 50/YStep 50/Resources<<>>')})
t('dict_str',[(100,250,(255,255,255)),(300,250,(0,0,255)),(450,250,(0,255,0))],b'/A <</B (>> 1 0 0 rg 0 0 200 500 re f )/C<FEFF00A0>>> BDC 0 0 1 rg 200 0 200 500 re f EMC /A <</B<3E3E>/D<</E(\\)>>)>>>> BDC 0 1 0 rg 400 0 100 500 re f EMC')
t('pat_unc',[(100,250,(255,0,0)),(400,250,(0,0,255))],b'/PC cs 1 0 0 /P scn 0 0 250 500 re f 0 0 1 /P scn 250 0 250 500 re f',b'/ColorSpace<</PC[/Pattern/DeviceRGB]>>/Pattern<</P 5 0 R>>',{5:S(b'0 0 50 50 re f',b'/PatternType 1/PaintType 2/TilingType 1/BBox[0 0 50 50]/XStep 50/YStep 50/Resources<<>>')})
# What follows h starts another subpath, at the point where the closed one did
B0=(0,0,0)
t('after_h',[(250,150,W3),(100,200,B0),(250,250,B0)],b'20 w 100 100 m 400 100 l 400 400 l h 100 450 l S')
t('after_h_c',[(100,200,B0),(250,150,W3),(250,250,B0)],b'20 w 100 100 m 400 100 l 400 400 l h 100 200 100 300 100 450 c S')
t('after_h_f',[(350,300,B0),(200,150,W3),(60,200,B0)],b'100 100 m 400 100 l 400 400 l h 100 450 l 20 300 l f')
t('after_re',[(100,300,B0),(60,125,B0),(60,300,W3)],b'20 w 100 100 300 200 re 100 450 l 20 300 l S')
# CCITT
def g4(name,align,eob,rows=64):
    H='001'+'00011011'+'000001101010';bits='';out=b''
    L=[H]+['11']*(rows-1)
    if align:s=''.join(r+'0'*(-len(r)%8) for r in L)
    else:s=''.join(L)
    if eob:s+='000000000001'*2
    s+='0'*(-len(s)%8);d=int(s,2).to_bytes(len(s)//8,'big')
    t(name,[(100,250,(0,0,0)),(400,250,W3),(100,490,(0,0,0))][:3],b'q 500 0 0 500 0 0 cm /I Do Q',b'/XObject<</I 5 0 R>>',{5:S(d,b'/Subtype/Image/Width 64/Height %d/BitsPerComponent 1/ColorSpace/DeviceGray/Filter/CCITTFaxDecode/DecodeParms<</K -1/Columns 64/Rows %d/BlackIs1 true/EncodedByteAlign %s/EndOfBlock %s>>'%(rows,rows,b'true' if align else b'false',b'true' if eob else b'false'))})
g4('g4',0,1);g4('g4_noeob',0,0);g4('g4_align',1,1);g4('g4_align_noeob',1,0)
# forms
def acro(name,exp,widget,more={},af=b''):
    d={3:b'<</Type/Page/Parent 2 0 R/MediaBox[0 0 500 500]/Contents 4 0 R/Resources<<>>/Annots[6 0 R]>>',1:b'<</Type/Catalog/Pages 2 0 R/AcroForm<</Fields[6 0 R]%s>>>>'%af,6:widget};d.update(more);t(name,exp,b'',b'',d)
G=S(b'0 1 0 rg 0 0 300 300 re f',b'/Subtype/Form/BBox[0 0 300 300]');Rr=S(b'1 0 0 rg 0 0 300 300 re f',b'/Subtype/Form/BBox[0 0 300 300]')
acro('btn_as',[(250,250,(0,255,0))],b'<</Subtype/Widget/FT/Btn/T(a)/Rect[100 100 400 400]/F 4/V/On/AS/On/AP<</N<</On 7 0 R/Off 8 0 R>>>>>>',{7:G,8:Rr})
acro('btn_noas',[(250,250,(0,255,0))],b'<</Subtype/Widget/FT/Btn/T(a)/Rect[100 100 400 400]/F 4/V/On/AP<</N<</On 7 0 R/Off 8 0 R>>>>>>',{7:G,8:Rr})
acro('btn_mk',[(250,250,(0,255,0))],b'<</Subtype/Widget/FT/Btn/Ff 65536/T(a)/Rect[100 100 400 400]/F 4/MK<</BG[0 1 0]>>>>',{},b'/NeedAppearances true')
acro('annot_ca',[(250,250,(127,255,127))],b'<</Subtype/Square/Rect[100 100 400 400]/F 4/CA .5/IC[0 1 0]/C[0 1 0]/BS<</W 0>>>>')
# xref stream, LZW / none; object stream with /Extends
def lzw(d):
    bits=[];o='';
    for i,b in enumerate(d):
        if i%200==0:o+='100000000'
        o+=format(b,'09b')
    o+=format(257,'09b');o+='0'*(-len(o)%8);return int(o,2).to_bytes(len(o)//8,'big')
def xs(name,filt,enc):
    base=[(1,b'<</Type/Catalog/Pages 2 0 R>>'),(2,b'<</Type/Pages/Kids[3 0 R]/Count 1>>'),(3,b'<</Type/Page/Parent 2 0 R/MediaBox[0 0 500 500]/Contents 4 0 R/Resources<<>>>>')]
    def objstm(L,x=b''):
        h=b'';b=b''
        for n,v in L:h+=b'%d %d '%(n,len(b));b+=v+b' '
        return S(enc(h+b),b'/Type/ObjStm/N %d/First %d%s%s'%(len(L),len(h),filt,x))
    o=b'%PDF-1.7\n';off={}
    for n,v in((4,S(b'0 1 0 rg '+F)),(5,objstm(base[:1])),(6,objstm(base[1:],b'/Extends 5 0 R'))):off[n]=len(o);o+=b'%d 0 obj\n'%n+v+b'\nendobj\n'
    x=len(o);rows=[(0,0,255),(2,5,0),(2,6,0),(2,6,1),(1,off[4],0),(1,off[5],0),(1,off[6],0),(1,x,0)]
    o+=b'7 0 obj\n'+S(enc(b''.join(bytes([a])+struct.pack('>I',b_)+bytes([c]) for a,b_,c in rows)),b'/Type/XRef/Size 8/W[1 4 1]/Root 1 0 R'+filt)+b'\nendobj\nstartxref\n%d\n%%%%EOF\n'%x
    open(os.path.join(D,name+'.pdf'),'wb').write(o);E[name]=[(250,250,(0,255,0))]
xs('xs_lzw',b'/Filter/LZWDecode',lzw);xs('xs_hex',b'/Filter/ASCIIHexDecode',lambda d:d.hex().encode()+b'>');xs('xs_chain',b'/Filter[/ASCIIHexDecode/FlateDecode]',lambda d:zlib.compress(d).hex().encode()+b'>');xs('xs_raw',b'',lambda d:d)
# named crypt filter
def rc4(k,d):
    s=list(range(256));j=0
    for i in range(256):j=(j+s[i]+k[i%len(k)])&255;s[i],s[j]=s[j],s[i]
    i=j=0;o=bytearray()
    for b in d:i=(i+1)&255;j=(j+s[i])&255;s[i],s[j]=s[j],s[i];o.append(b^s[(s[i]+s[j])&255])
    return bytes(o)
PAD=bytes.fromhex('28BF4E5E4E758A4164004E56FFFA01082E2E00B6D0683E802F0CA9FE6453697A');ID=b'0123456789abcdef'
md=lambda x:hashlib.md5(x).digest()
k=md(PAD)
for _ in range(50):k=md(k)
O=PAD
for i in range(20):O=rc4(bytes(b^i for b in k),O)
key=md(PAD+O+struct.pack('<i',-4)+ID)
for _ in range(50):key=md(key)
U=md(PAD+ID)
for i in range(20):U=rc4(bytes(b^i for b in key),U)
U+=bytes(16);ok=lambda n:md(key+struct.pack('<I',n)[:3]+b'\0\0')
def cr(name,stmf,data,x):
    t(name,[(250,250,(0,255,0))],b'',b'',{4:S(data,x),9:b'<</Filter/Standard/V 4/R 4/Length 128/P -4/O<%s>/U<%s>/CF<</StdCF<</CFM/V2/Length 16/AuthEvent/DocOpen>>>>/StmF/%s/StrF/%s>>'%(O.hex().encode(),U.hex().encode(),stmf,stmf)},trail=b'/Encrypt 9 0 R/ID[<%s><%s>]'%(ID.hex().encode(),ID.hex().encode()))
c=b'0 1 0 rg '+F
cr('cr_std',b'StdCF',rc4(ok(4),c),b'');cr('cr_named',b'Identity',rc4(ok(4),c),b'/Filter[/Crypt]/DecodeParms[<</Name/StdCF>>]');cr('cr_ident',b'StdCF',c,b'/Filter/Crypt/DecodeParms<</Name/Identity>>');cr('cr_named_fl',b'Identity',rc4(ok(4),zlib.compress(c)),b'/Filter[/Crypt/FlateDecode]/DecodeParms[<</Name/StdCF>> null]')
# Page isolated backdrop (ISO 32000-1 11.4.7): paper does not enter blends, even without /Group or inside a non-isolated Form
t('page_bm_diff',[(100,250,(153,77,153)),(400,250,(102,204,51))],
  b'1 .5 .8 rg 0 0 250 500 re f /D gs .4 .8 .2 rg '+F,b'/ExtGState<</D<</BM/Difference>>>>')
t('page_bm_screen',[(250,250,(51,153,77))],b'/S gs .2 .6 .3 rg '+F,b'/ExtGState<</S<</BM/Screen>>>>')
t('page_bm_darken',[(250,250,(96,96,96))],
  b'/A gs .2 .2 .2 rg '+F+b' /K gs .55 .55 .55 rg '+F,b'/ExtGState<</A<</ca .5>>/K<</ca 1/BM/Darken>>>>')
t('page_bm_hue',[(250,250,(204,51,102))],b'/H gs .8 .2 .4 rg '+F,b'/ExtGState<</H<</BM/Hue>>>>')
t('page_bm_form',[(100,250,(153,77,153)),(400,250,(102,204,51))],
  b'1 .5 .8 rg 0 0 250 500 re f /X Do',b'/XObject<</X 5 0 R>>',
  {5:S(b'/D gs .4 .8 .2 rg '+F,b'/Type/XObject/Subtype/Form/BBox[0 0 500 500]/Resources<</ExtGState<</D<</BM/Difference>>>>>>')})
# Alternating nested isolated, knockout, and non-isolated transparency groups (ISO 32000-1 11.4.5 / 11.4.6)
# Outer /I true (16-bit surface) -> child /K true /I false -> grandchild /I true; must preserve backdrop and shapes
t('grp_iso_ko_nest',[(100,250,(255,102,102)),(250,250,(102,102,255)),(400,250,(102,102,255))],
  b'/G0 Do',b'/XObject<</G0 5 0 R>>',
  {5:S(b'/A gs /G1 Do',b'/Type/XObject/Subtype/Form/BBox[0 0 500 500]/Group<</S/Transparency/I true/CS/DeviceRGB>>/Resources<</ExtGState<</A<</ca .6>>>>/XObject<</G1 6 0 R>>>>'),
   6:S(b'1 0 0 rg 0 0 350 500 re f /G2 Do',b'/Type/XObject/Subtype/Form/BBox[0 0 500 500]/Group<</S/Transparency/I false/K true/CS/DeviceRGB>>/Resources<</XObject<</G2 7 0 R>>>>'),
   7:S(b'0 0 1 rg 150 0 350 500 re f',b'/Type/XObject/Subtype/Form/BBox[0 0 500 500]/Group<</S/Transparency/I true/CS/DeviceRGB>>/Resources<<>>')})
t('grp_iso_noniso_nest',[(250,250,(128,128,0))],
  b'/G0 Do',b'/XObject<</G0 5 0 R>>',
  {5:S(b'1 1 0 rg '+F+b' /G1 Do',b'/Type/XObject/Subtype/Form/BBox[0 0 500 500]/Group<</S/Transparency/I true/CS/DeviceRGB>>/Resources<</XObject<</G1 6 0 R>>>>'),
   6:S(b'/M gs .5 .5 1 rg '+F,b'/Type/XObject/Subtype/Form/BBox[0 0 500 500]/Group<</S/Transparency/I false/CS/DeviceRGB>>/Resources<</ExtGState<</M<</BM/Multiply>>>>>>')})
# Repeated axis-aligned rectangular clip cache + CoW isolation under nested clips + near-full-page clip
t('clip_rect_repeat',[(150,250,(0,0,255)),(80,80,(0,255,0)),(400,250,(255,0,0))],
  b'0.0005 0.0005 499.999 499.999 re W n 1 0 0 rg '+F+
  b' q 50 50 200 400 re W n 0 1 0 rg '+F+b' Q'+
  b' q 50 50 200 400 re W n 0 1 0 rg '+F+b' Q'+
  b' q 50 50 200 400 re W n q 100 100 100 200 re W n 0 0 1 rg '+F+b' Q Q'+
  b' q 50 50 200 400 re W n 0 1 0 rg 50 50 60 60 re f Q')
# ITU-T T.81 A.2.2: single-component JPEG with H=2,V=2 in SOF0 must still decode 1x1 raster MCUs
_jpg_hv22 = (
    b'\xff\xd8'
    b'\xff\xdb\x00\x43\x00' + bytes([16] * 64) +
    b'\xff\xc0\x00\x0b\x08\x00\x10\x00\x20\x01\x01\x22\x00'
    b'\xff\xc4\x00\x15\x00\x01\x01' + bytes(14) + b'\x00\x07'
    b'\xff\xc4\x00\x14\x10\x01' + bytes(15) + b'\x00'
    b'\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00'
    b'\x9f\x80\xbf\x80\xff\xd9'
)
t('dct_gray_hv22',[(100,100,(0,0,0)),(400,100,(0,0,0)),(100,400,W3),(400,400,W3)],
  b'q 500 0 0 500 0 0 cm /I Do Q',b'/XObject<</I 5 0 R>>',
  {5:S(_jpg_hv22,b'/Subtype/Image/Width 32/Height 16/BitsPerComponent 8/ColorSpace/DeviceGray/Filter/DCTDecode')})
# ISO 32000-1 9.6.6.4: Symbolic TrueType ignores /Encoding; nonsymbolic (1,0) maps names via MacRoman
def _mini_ttf(cmaps):
    sq = struct.pack('>hhhhhHHBBBBhhhhhhhh', 1, 0, 0, 800, 800, 3, 0, 1, 1, 1, 1, 0, 800, 0, -800, 0, 0, 800, 0) + b'\x00\x00'
    glyf = sq + sq
    loca = struct.pack('>5I', 0, 0, 0, len(sq), len(glyf))
    head = bytearray(54); struct.pack_into('>H', head, 18, 1000); struct.pack_into('>h', head, 50, 1)
    hhea = bytearray(36); struct.pack_into('>H', hhea, 34, 4)
    hmtx = struct.pack('>Hh', 1000, 0) * 4
    maxp = struct.pack('>IH', 0x00010000, 4)
    post = struct.pack('>I', 0x00030000) + bytes(28)
    hdr = struct.pack('>HH', 0, len(cmaps))
    offs, body = [], b''
    base = 4 + 8 * len(cmaps)
    for pid, eid, sub in cmaps:
        offs.append(struct.pack('>HHI', pid, eid, base + len(body)))
        body += sub
    cmap = hdr + b''.join(offs) + body
    tabs = sorted([('cmap', cmap), ('glyf', glyf), ('head', bytes(head)), ('hhea', bytes(hhea)),
                   ('hmtx', hmtx), ('loca', loca), ('maxp', maxp), ('post', post)])
    out = bytearray(struct.pack('>IHHHH', 0x00010000, len(tabs), 128, 3, 0))
    dir_end = len(out) + 16 * len(tabs)
    dat = bytearray()
    for tag, b in tabs:
        out += tag.encode() + struct.pack('>III', 0, dir_end + len(dat), len(b))
        dat += b + bytes((-len(b)) & 3)
    return bytes(out + dat)
def _cmap0(mp):
    arr = bytearray(256)
    for k, v in mp.items(): arr[k] = v
    return struct.pack('>HHH', 0, 262, 0) + bytes(arr)
def _cmap4(pairs):
    segs = sorted(pairs) + [(0xFFFF, 0)]
    n = len(segs); s2 = n * 2
    end = b''.join(struct.pack('>H', c) for c, _ in segs)
    start = end
    delta = b''.join(struct.pack('>H', (g - c) & 0xFFFF) for c, g in segs)
    return struct.pack('>HHHHHHH', 4, 16 + 8 * n, 0, s2, 8, 2, 0) + end + b'\x00\x00' + start + delta + bytes(s2)
_ttf_sym = _mini_ttf([(1, 0, _cmap0({1: 1, 2: 2, 32: 3})), (3, 0, _cmap4([(0xF001, 1), (0xF002, 2), (0xF020, 3)]))])
t('tt_sym_enc',[(120,250,W3),(280,250,(0,0,0))],
  b'0 g BT /F 200 Tf 50 170 Td (\x01\x02) Tj ET',b'/Font<</F 5 0 R>>',
  {5:b'<</Type/Font/Subtype/TrueType/BaseFont/TestSym/FirstChar 1/LastChar 32/Widths['+b' '.join([b'1000']*32)+b']/Encoding<</Type/Encoding/BaseEncoding/WinAnsiEncoding/Differences[1/space/A 32/g]>>/FontDescriptor 6 0 R>>',
   6:b'<</Type/FontDescriptor/FontName/TestSym/Flags 4/FontBBox[0 0 800 800]/FontFile2 7 0 R>>',
   7:S(_ttf_sym)})
_ttf_mac = _mini_ttf([(1, 0, _cmap0({0xD0: 2}))])
t('tt_mac_enc',[(230,250,(0,0,0))],
  b'0 g BT /F 200 Tf 150 170 Td (\x96) Tj ET',b'/Font<</F 5 0 R>>',
  {5:b'<</Type/Font/Subtype/TrueType/BaseFont/TestMac/FirstChar 150/LastChar 150/Widths[1000]/Encoding/WinAnsiEncoding/FontDescriptor 6 0 R>>',
   6:b'<</Type/FontDescriptor/FontName/TestMac/Flags 32/FontBBox[0 0 800 800]/FontFile2 7 0 R>>',
   7:S(_ttf_mac)})
# Composite accent in a normal font (Arial "u" + ring = U+016F): must render identically with and without instructions
def _ttf_name_table(family):
    mac = family.encode('ascii')
    win = family.encode('utf-16-be')
    recs = [(1, 0, 0, 1, mac), (1, 0, 0, 6, mac), (3, 1, 0x0409, 1, win), (3, 1, 0x0409, 6, win)]
    stroff = 6 + 12 * len(recs)
    hdr = struct.pack('>HHH', 0, len(recs), stroff)
    tbl, body = bytearray(), bytearray()
    for pid, eid, lid, nid, val in recs:
        tbl += struct.pack('>HHHHHH', pid, eid, lid, nid, len(val), len(body))
        body += val
    return hdr + bytes(tbl) + bytes(body)
# OpenType/TrueType composite glyph bytecode on tricky families: part instructions run before composite instructions
def _mini_ttf_vm():
    thin = struct.pack('>hhhhhHH3sBBBBhhhhhhhh', 1, 0, 0, 100, 800, 3, 3, b'\xb0\x00\x2b', 1, 1, 1, 1, 0, 100, 0, -100, 0, 0, 800, 0) + b'\x00\x00\x00'
    comp = struct.pack('>hhhhhHHhhH', -1, 0, 0, 800, 800, 0x0103, 1, 0, 0, 3) + b'\xb0\x01\x2b' + b'\x00'
    glyf = thin + comp
    loca = struct.pack('>4I', 0, 0, len(thin), len(glyf))
    head = bytearray(54); struct.pack_into('>H', head, 18, 1000); struct.pack_into('>h', head, 50, 1)
    hhea = bytearray(36); struct.pack_into('>H', hhea, 34, 3)
    hmtx = struct.pack('>Hh', 1000, 0) * 3
    maxp = struct.pack('>I14H', 0x00010000, 3, 4, 1, 4, 1, 1, 0, 4, 4, 0, 32, 32, 1, 1)
    cvt = struct.pack('>hh', 400, 400)
    fpgm = bytes([
        0xB0, 0x00, 0x2C, 0x01, 0xB1, 0x01, 0x00, 0x45, 0x48, 0xB1, 0x02, 0x00, 0x45, 0x48, 0x2D,
        0xB0, 0x01, 0x2C, 0x01,
        0xB1, 0x01, 0x01, 0x46, 0xB0, 0x01, 0x45, 0x60, 0x48,
        0xB1, 0x02, 0x02, 0x46, 0xB0, 0x01, 0x45, 0x60, 0x48, 0x2D,
    ])
    sub = _cmap4([(0x41, 2)])
    cmap = struct.pack('>HHHHI', 0, 1, 3, 1, 12) + sub
    name = _ttf_name_table('DFKai-SB')
    tabs = sorted([('cmap', cmap), ('cvt ', cvt), ('fpgm', fpgm), ('glyf', glyf), ('head', bytes(head)),
                   ('hhea', bytes(hhea)), ('hmtx', hmtx), ('loca', loca), ('maxp', maxp), ('name', name)])
    out = bytearray(struct.pack('>IHHHH', 0x00010000, len(tabs), 128, 3, 0))
    dir_end = len(out) + 16 * len(tabs)
    dat = bytearray()
    for tag, b in tabs:
        out += tag.encode() + struct.pack('>III', 0, dir_end + len(dat), len(b))
        dat += b + bytes((-len(b)) & 3)
    return bytes(out + dat)
t('tt_comp_vm',[(220,250,(0,0,0))],
  b'0 g BT /F 200 Tf 100 170 Td (A) Tj ET',b'/Font<</F 5 0 R>>',
  {5:b'<</Type/Font/Subtype/TrueType/BaseFont/DFKai-SB/FirstChar 65/LastChar 65/Widths[1000]/Encoding/WinAnsiEncoding/FontDescriptor 6 0 R>>',
   6:b'<</Type/FontDescriptor/FontName/DFKai-SB/Flags 32/FontBBox[0 0 800 800]/FontFile2 7 0 R>>',
   7:S(_mini_ttf_vm())})
def _mini_ttf_arial_uring(with_instr):
    u_base = struct.pack('>hhhhhHHBBBBhhhhhhhh', 1, 0, 0, 600, 450, 3, 0, 1, 1, 1, 1, 0, 600, 0, -600, 0, 0, 450, 0) + b'\x00\x00'
    ring = struct.pack('>hhhhhHHBBBBhhhhhhhh', 1, 200, 600, 400, 800, 3, 0, 1, 1, 1, 1, 200, 200, 0, -200, 600, 0, 200, 0) + b'\x00\x00'
    if with_instr:
        comp = struct.pack('>hhhhhHHhhHHhhH', -1, 0, 0, 600, 800, 0x0023, 1, 0, 0, 0x0103, 2, 0, 0, 3) + b'\xb0\x00\x2b' + b'\x00'
    else:
        comp = struct.pack('>hhhhhHHhhHHhh', -1, 0, 0, 600, 800, 0x0023, 1, 0, 0, 0x0003, 2, 0, 0) + b'\x00\x00'
    glyf = u_base + ring + comp
    o2 = len(u_base)
    o3 = o2 + len(ring)
    loca = struct.pack('>5I', 0, 0, o2, o3, len(glyf))
    head = bytearray(54); struct.pack_into('>H', head, 18, 1000); struct.pack_into('>h', head, 50, 1)
    hhea = bytearray(36); struct.pack_into('>H', hhea, 34, 4)
    hmtx = struct.pack('>Hh', 1000, 0) * 4
    maxp = struct.pack('>I14H', 0x00010000, 4, 8, 2, 8, 2, 1, 0, 4, 4, 0, 32, 32, 2, 1)
    cvt = struct.pack('>hh', 600, 800)
    fpgm = bytes([0xB0, 0x00, 0x2C, 0x01,
                  0xB1, 0x04, 0x00, 0x45, 0x48, 0xB1, 0x07, 0x00, 0x45, 0x48,
                  0xB1, 0x05, 0x01, 0x45, 0x48, 0xB1, 0x06, 0x01, 0x45, 0x48, 0x2D])
    cmap = struct.pack('>HHHHI', 0, 1, 3, 1, 12) + _cmap4([(0x016F, 3)])
    name = _ttf_name_table('Arial')
    tabs = sorted([('cmap', cmap), ('cvt ', cvt), ('fpgm', fpgm), ('glyf', glyf), ('head', bytes(head)),
                   ('hhea', bytes(hhea)), ('hmtx', hmtx), ('loca', loca), ('maxp', maxp), ('name', name)])
    out = bytearray(struct.pack('>IHHHH', 0x00010000, len(tabs), 128, 3, 0))
    dir_end = len(out) + 16 * len(tabs)
    dat = bytearray()
    for tag, b in tabs:
        out += tag.encode() + struct.pack('>III', 0, dir_end + len(dat), len(b))
        dat += b + bytes((-len(b)) & 3)
    return bytes(out + dat)
t('tt_comp_arial_uring',
  [(100, 305, (0, 0, 0)), (100, 210, (0, 0, 0)), (180, 210, W3),
   (340, 305, (0, 0, 0)), (340, 210, (0, 0, 0)), (420, 210, W3)],
  b'0 g BT /F0 200 Tf 40 150 Td (A) Tj /F1 200 Tf 240 0 Td (A) Tj ET',
  b'/Font<</F0 5 0 R/F1 8 0 R>>',
  {5:b'<</Type/Font/Subtype/TrueType/BaseFont/Arial/FirstChar 65/LastChar 65/Widths[1000]/Encoding<</Type/Encoding/BaseEncoding/WinAnsiEncoding/Differences[65/uni016F]>>/FontDescriptor 6 0 R>>',
   6:b'<</Type/FontDescriptor/FontName/Arial/Flags 32/FontBBox[0 0 600 800]/FontFile2 7 0 R>>',
   7:S(_mini_ttf_arial_uring(False)),
   8:b'<</Type/Font/Subtype/TrueType/BaseFont/Arial/FirstChar 65/LastChar 65/Widths[1000]/Encoding<</Type/Encoding/BaseEncoding/WinAnsiEncoding/Differences[65/uni016F]>>/FontDescriptor 9 0 R>>',
   9:b'<</Type/FontDescriptor/FontName/Arial/Flags 32/FontBBox[0 0 600 800]/FontFile2 10 0 R>>',
   10:S(_mini_ttf_arial_uring(True))})
# 512x512 4:2:0 baseline JPEG drawn at 1x, 1/2x (4x4 IDCT), and 1/4x (2x2 IDCT) under 1 and 4 threads
def _jpeg_420_512():
    bw, bits_buf, bits_n = bytearray(), 0, 0
    def put(v, n):
        nonlocal bits_buf, bits_n
        bits_buf = (bits_buf << n) | (v & ((1 << n) - 1))
        bits_n += n
        while bits_n >= 8:
            bits_n -= 8
            b = (bits_buf >> bits_n) & 0xFF
            bw.append(b)
            if b == 0xFF: bw.append(0x00)
    def put_dc(d):
        if d == 0: put(0, 1)
        elif -127 <= d <= 127: put(0b10, 2); put(d if d > 0 else d + 127, 7)
        else: put(0b110, 3); put(d if d > 0 else d + 255, 8)
    py, pcb, pcr = 0, 0, 0
    for _my in range(32):
        for mx in range(32):
            ty, tcb, tcr = (72, -64, 92) if mx < 16 else (72, 72, -64)
            for _ in range(4):
                put_dc(ty - py); py = ty; put(0, 1)
            put_dc(tcb - pcb); pcb = tcb; put(0, 1)
            put_dc(tcr - pcr); pcr = tcr; put(0, 1)
    if bits_n: put((1 << (8 - bits_n)) - 1, 8 - bits_n)
    dqt = b'\xff\xdb\x00\x43\x00' + bytes([8] * 64)
    sof = b'\xff\xc0\x00\x11\x08\x02\x00\x02\x00\x03\x01\x22\x00\x02\x11\x00\x03\x11\x00'
    dht_dc = b'\xff\xc4\x00\x16\x00' + bytes([1, 1, 1] + [0] * 13) + bytes([0, 7, 8])
    dht_ac = b'\xff\xc4\x00\x14\x10' + bytes([1] + [0] * 15) + bytes([0])
    sos = b'\xff\xda\x00\x0c\x03\x01\x00\x02\x00\x03\x00\x00\x3f\x00'
    return b'\xff\xd8' + dqt + sof + dht_dc + dht_ac + sos + bytes(bw) + b'\xff\xd9'
_j512 = _jpeg_420_512()
t('dct_downscale_par',
  [(100,120,(255,156,87)),(400,120,(110,221,255)),
   (50,400,(255,156,87)),(150,400,(110,221,255)),
   (320,460,(255,156,87)),(360,460,(110,221,255))],
  b'q 500 0 0 250 0 250 cm /I Do Q q 200 0 0 200 0 0 cm /I Do Q q 80 0 0 80 300 0 cm /I Do Q',
  b'/XObject<</I 5 0 R>>',
  {5:S(_j512, b'/Type/XObject/Subtype/Image/Width 512/Height 512/ColorSpace/DeviceRGB/BitsPerComponent 8/Filter/DCTDecode')})

# Tight bounded non-rectangular clip mask: diamond clip, nested intersection, disjoint empty clip, Q restore, stroke & image
t('clip_bounded_tight',
  [(150,350,(0,0,255)),(125,350,(0,0,255)),(160,335,(0,255,0)),(130,335,(255,0,0)),
   (50,350,(255,255,255)),(105,395,(255,255,255)),(325,175,(255,255,255)),
   (370,130,(255,156,87)),(408,130,(110,221,255)),(430,130,(255,255,255))],
  b'q 150 100 m 200 150 l 150 200 l 100 150 l h W n '
  b'1 0 0 rg 0 0 500 500 re f '
  b'q 140 120 80 60 re W n 0 1 0 rg 0 0 500 500 re f '
  b'q 300 300 50 50 re W n 1 1 0 rg 0 0 500 500 re f Q Q '
  b'0 0 1 RG 10 w 50 150 m 250 150 l S Q '
  b'q 370 320 m 420 370 l 370 420 l 320 370 l h W n 160 0 0 160 320 300 cm /I Do Q',
  b'/XObject<</I 5 0 R>>',
  {5:S(_j512, b'/Type/XObject/Subtype/Image/Width 512/Height 512/ColorSpace/DeviceRGB/BitsPerComponent 8/Filter/DCTDecode')})

# Non-interpolated enlarged image must stay crisp to the texel edge (direct box sampling without big temp surface)
_img4x4 = bytes([255,0,0, 0,255,0, 0,0,255, 255,255,0] * 4)
t('sharp_enlarge_box',
  [(145,100,(255,0,0)),(155,100,(0,255,0)),(245,250,(0,255,0)),(255,250,(0,0,255)),(355,400,(255,255,0)),(25,250,(255,255,255))],
  b'q 400 0 0 400 50 50 cm /I Do Q',
  b'/XObject<</I 5 0 R>>',
  {5:S(_img4x4, b'/Type/XObject/Subtype/Image/Width 4/Height 4/ColorSpace/DeviceRGB/BitsPerComponent 8')})

# Type 3 Tr 4 must not clip away later content (ISO 32000-1 9.3.6), and Type 3 inherits stroke state (9.6.5)
t3('t3_tr4_noclip',[(150,350,(0,0,255)),(400,250,(0,255,0))],
   b'1000 0 d0 0 0 1000 1000 re f',b'.001 0 0 .001 0 0',
   b'0 0 1 rg BT 4 Tr /F 100 Tf 100 100 Td (a) Tj ET 0 1 0 rg 300 0 200 500 re f')
t3('t3_inherit_lw',[(150,350,(0,255,0))],
   b'1000 0 d0 0 500 m 1000 500 l S',b'.001 0 0 .001 0 0',
   b'0 1 0 RG 500 w BT /F 100 Tf 100 100 Td (a) Tj ET')

# ICC LUT profiles (lut8 Lab for RGB & Gray, lutAToB XYZ for RGB)
def icc_wrap(cs_sig, pcs_sig, tag_sig, tag_data):
    off = 128 + 4 + 12
    pad = (-len(tag_data)) & 3
    total = off + len(tag_data) + pad
    hdr = bytearray(128)
    struct.pack_into('>I', hdr, 0, total)
    hdr[16:20] = cs_sig
    hdr[20:24] = pcs_sig
    hdr[36:40] = b'acsp'
    return bytes(hdr) + struct.pack('>I4sII', 1, tag_sig, off, len(tag_data)) + tag_data + b'\0' * pad

def icc_mft1(n_in, clut_pts):
    # Identity 3x3 matrix + 256-entry identity input/output curves + 2^n_in CLUT
    mat = struct.pack('>9i', 0x10000,0,0, 0,0x10000,0, 0,0,0x10000)
    id256 = bytes(range(256))
    return b'mft1\0\0\0\0' + bytes([n_in, 3, 2, 0]) + mat + id256 * n_in + bytes(clut_pts) + id256 * 3

# D50 PCS Lab8: green=(224, 48, 209), red=(138, 209, 198), blue=(75, 196, 16), black=(0, 128, 128)
LAB_G, LAB_R, LAB_B, LAB_K = (224, 48, 209), (138, 209, 198), (75, 196, 16), (0, 128, 128)
clut_rgb_swap = []
for ir in (0, 1):
    for ig in (0, 1):
        for ib in (0, 1):
            clut_rgb_swap.extend(LAB_G if (ir == 1 and ig == 0 and ib == 0) else LAB_K)
prof_rgb_lut8 = icc_wrap(b'RGB ', b'Lab ', b'A2B0', icc_mft1(3, clut_rgb_swap))
t('icc_rgb_lut8',[(250,250,(0,255,0))],b'/C cs 1 0 0 scn '+F,b'/ColorSpace<</C[/ICCBased 5 0 R]>>',
  {5:S(prof_rgb_lut8,b'/N 3')})

prof_gray_lut8 = icc_wrap(b'GRAY', b'Lab ', b'A2B0', icc_mft1(1, list(LAB_R) + list(LAB_B)))
t('icc_gray_lut8',[(100,250,(255,0,0)),(400,250,(0,0,255))],
  b'/C cs 0 scn 0 0 250 500 re f 1 scn 250 0 250 500 re f',b'/ColorSpace<</C[/ICCBased 5 0 R]>>',
  {5:S(prof_gray_lut8,b'/N 1')})

# ICC v4 mAB with XYZ PCS (u1Fixed15): D50 XYZ of pure sRGB blue ~(0.1431, 0.0606, 0.7141) -> (4688, 1986, 23400)
def icc_mab_rgb_xyz():
    curv_id = b'curv\0\0\0\0\0\0\0\0' # 12 bytes (gamma 1.0)
    b_off = 32
    a_off = b_off + 36
    clut_off = a_off + 36
    clut_hdr = bytes([2, 2, 2]) + b'\0' * 13 + bytes([2, 0, 0, 0])
    pts = bytearray()
    for ir in (0, 1):
        for ig in (0, 1):
            for ib in (0, 1):
                xyz = (4688, 1986, 23400) if (ir == 1 and ig == 0 and ib == 0) else (0, 0, 0)
                pts += struct.pack('>HHH', *xyz)
    return b'mAB \0\0\0\0' + bytes([3, 3, 0, 0]) + struct.pack('>5I', b_off, 0, 0, clut_off, a_off) + curv_id * 3 + curv_id * 3 + clut_hdr + bytes(pts)
prof_rgb_mab = icc_wrap(b'RGB ', b'XYZ ', b'A2B0', icc_mab_rgb_xyz())
t('icc_rgb_mab_xyz',[(250,250,(0,0,255))],b'/C cs 1 0 0 scn '+F,b'/ColorSpace<</C[/ICCBased 5 0 R]>>',
  {5:S(prof_rgb_mab,b'/N 3')})

# CFF with predefined Expert charset (1) and predefined Expert encoding (1): code 33 ('!') -> SID 229 -> GID 2
def cff_idx(items):
    if not items: return b'\0\0'
    offs, pos = [1], 1
    for it in items: pos += len(it); offs.append(pos)
    return struct.pack('>HB', len(items), 2) + b''.join(struct.pack('>H', o) for o in offs) + b''.join(items)
def cff_int(v):
    if -107 <= v <= 107: return bytes([v + 139])
    return struct.pack('>Bh', 28, v)
def make_expert_cff():
    # GID 0=.notdef (empty), GID 1=space (empty), GID 2=exclamsmall (filled 1000x1000 square!)
    sq = cff_int(0) + cff_int(0) + b'\x15' + cff_int(1000) + b'\x06' + cff_int(1000) + b'\x07' + cff_int(-1000) + b'\x06' + b'\x0e'
    cs_idx = cff_idx([b'\x0e', b'\x0e', sq])
    hdr = bytes([1, 0, 4, 1])
    name_idx = cff_idx([b'ExpTest'])
    str_idx = cff_idx([])
    gsubr_idx = cff_idx([])
    # Build top dict with fixed-size 3-byte integer placeholders for charstrings_off
    def build_td(cs_off):
        return (cff_int(1) + b'\x0f' + # charset = 1 (Expert)
                cff_int(1) + b'\x10' + # encoding = 1 (Expert)
                struct.pack('>Bh', 28, cs_off) + b'\x11') # CharStrings offset
    td_probe = cff_idx([build_td(0)])
    cs_off = len(hdr) + len(name_idx) + len(td_probe) + len(str_idx) + len(gsubr_idx)
    return hdr + name_idx + cff_idx([build_td(cs_off)]) + str_idx + gsubr_idx + cs_idx
cff_bin = make_expert_cff()
t('cff_expert_cs',[(250,250,(0,255,0))],b'0 1 0 rg BT /F 500 Tf 0 0 Td (!) Tj ET',b'/Font<</F 5 0 R>>',
  {5:b'<</Type/Font/Subtype/Type1/BaseFont/ExpTest/FirstChar 33/LastChar 33/Widths[1000]/FontDescriptor 6 0 R>>',
   6:b'<</Type/FontDescriptor/FontName/ExpTest/Flags 4/FontBBox[0 0 1000 1000]/FontFile3 7 0 R>>',
   7:S(cff_bin,b'/Subtype/Type1C')})


def pixels(path):
    data = open(path, 'rb').read()
    head = data.split(None, 4)
    w, h = int(head[1]), int(head[2])
    return w, data[len(data) - 3 * w * h:]


bad = 0
for name, wanted in E.items():
    for threads in ('1', '4'):
        out = os.path.join(D, 'o')
        if os.path.exists(out + '_p1.ppm'):
            os.unlink(out + '_p1.ppm')
        r = subprocess.run([EXE, os.path.join(D, name + '.pdf'), '500', out, '1'], env=dict(os.environ, PGB_THREADS=threads),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        try:
            w, px = pixels(out + '_p1.ppm')
        except (OSError, IndexError, ValueError):
            print(name, threads, 'threads: no picture, exit', r.returncode)
            bad += 1
            continue
        for x, y, rgb in wanted:
            got = px[3 * (y * w + x):3 * (y * w + x) + 3]
            if max(abs(a - b) for a, b in zip(got, rgb)) > 24:
                print(name, threads, 'threads:', (x, y), 'wanted', rgb, 'got', tuple(got))
                bad += 1
print(len(E), 'rules,', bad, 'failed')
sys.exit(bad != 0)
