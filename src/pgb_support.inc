/* A deliberately incomplete, fail-closed proof language. Accept only
 * whitespace-separated decimal operands and a small set of path operators.
 * Unknown tokens, streams with unsupported filters or exhausted proof budgets
 * leave execution to the existing interpreter. */
typedef struct support_op { double v[6]; int count; char op[8],name[64]; } support_op;
static bool support_next(const uint8_t **src,const uint8_t *end,support_op *op) {
    const uint8_t *p=*src;
    op->count=0; op->name[0]='\0';
    for (;;) {
        while (p<end && *p<=32) ++p;
        if (p==end) return false;
        const uint8_t *s=p;
        while (p<end && *p>32) ++p;
        size_t n=(size_t)(p-s);
        if (s[0]=='/') {
            if (op->count || op->name[0] || n<2 || n>sizeof(op->name)) return false;
            for (size_t i=1;i<n;i++)
                if (s[i]<33 || s[i]>126 || strchr("()<>[]{}/%#",s[i])) return false;
            memcpy(op->name,s+1,n-1); op->name[n-1]=0;
            continue;
        }
        if (*s=='-' || *s=='+' || *s=='.' || (*s>='0' && *s<='9')) {
            if (op->name[0] || op->count>=6 || n>32) return false;
            double x=0;
            if (pgb_fast_parse_double(s,p,&x)!=p || !isfinite(x) || fabs(x)>1e8) return false;
            op->v[op->count++]=x;
            continue;
        }
        if (n>=sizeof(op->op)) return false;
        memcpy(op->op,s,n); op->op[n]=0;
        *src=p;
        return true;
    }
}
static inline bool support_is(const support_op *q,const char *op,int n) {
    return q->count==n && !strcmp(q->op,op);
}
static int support_points(const support_op *q) {
    if (support_is(q,"m",2) || support_is(q,"l",2)) return 1;
    if (support_is(q,"v",4) || support_is(q,"y",4) || support_is(q,"re",4)) return 2;
    if (support_is(q,"c",6)) return 3;
    if (support_is(q,"h",0) || support_is(q,"f",0) || support_is(q,"F",0) || support_is(q,"f*",0) ||
        support_is(q,"n",0)) return 0;
    return -1;
}

/* A filled path lies in the convex hull of its vertices and controls.
 * Use its conservative support only for choosing lattice translations.
 * Keep the actual cell BBox and sampling origin unchanged. */
static bool support_bounds(const uint8_t *p,size_t n,double box[4]) {
    if (!p || !n || n>65536) return false;
    const uint8_t *end=p+n;
    support_op q;
    double ax=1e20,ay=1e20,bx=-1e20,by=-1e20;
    while (p<end) {
        while (p<end && *p<=32) ++p;
        if (p==end) break;
        if (!support_next(&p,end,&q) || q.name[0]) return false;
        if (support_is(&q,"g",1) || support_is(&q,"rg",3) || support_is(&q,"k",4)) continue;
        int count=support_points(&q);
        if (count<0) return false;
        if (support_is(&q,"re",4)) { q.v[2]+=q.v[0]; q.v[3]+=q.v[1]; }
        for (int i=0;i<count;++i) {
            ax=fmin(ax,q.v[i*2]); bx=fmax(bx,q.v[i*2]);
            ay=fmin(ay,q.v[i*2+1]); by=fmax(by,q.v[i*2+1]);
        }
    }
    if (!(ax<bx && ay<by)) return false;
    box[0]=ax; box[1]=ay; box[2]=bx; box[3]=by;
    return true;
}

/* A Form made solely of fills, transforms and such Forms is pointwise
 * opaque on a color-independent support if entered with opaque Normal ink.
 * The proof has a depth limit and a global node budget per attempt. */
static bool support_form(pgb_doc *doc,const pgb_obj *f,int depth,int *fuel,double rect[4],bool *stamp) {
    if (!f || f->type!=PGB_OBJ_STREAM || depth>8 || --*fuel<0 || f->u.stm.data_len>65536 ||
        pgb_dict_get(f,"OC") || pgb_dict_get(f,"Ref")) return false;
    const pgb_obj *type=pgb_dict_val(doc,f,"Subtype");
    if (!type || type->type!=PGB_OBJ_NAME || strcmp(type->u.name,"Form")) return false;
    if (pgb_dict_get(f,"Group")) {
        const pgb_obj *g=pgb_dict_val(doc,f,"Group");
        if (!g || g->type!=PGB_OBJ_DICT || pgb_dict_get(g,"K")) return false;
        const pgb_obj *cs=pgb_dict_val(doc,g,"CS"), *s=pgb_dict_val(doc,g,"S");
        if (!s || s->type!=PGB_OBJ_NAME || strcmp(s->u.name,"Transparency") ||
            (cs && (cs->type!=PGB_OBJ_NAME || strcmp(cs->u.name,"DeviceRGB")))) return false;
    }
    uint8_t *code=NULL; size_t len=0;
    pgb_image_info info={.sample_limit=65536};
    if (pgb_decode_image(doc,f,1,&info,&code,&len) || !code) return false;
    const uint8_t *p=code,*end=code+len;
    int saved=0,ops=0;
    bool ok=true,mark=false,single=!pgb_dict_get(f,"Group");
    support_op q;
    while (p<end && ok) {
        while (p<end && *p<=32) ++p;
        if (p==end) break;
        if (!support_next(&p,end,&q)) { ok=false; break; }
        ++ops;
        if (ops==1 && support_is(&q,"re",4)) memcpy(rect,q.v,4*sizeof(double));
        else if (ops!=2 || !(support_is(&q,"f",0) || support_is(&q,"f*",0))) single=false;
        if (q.name[0]) {
            if (!support_is(&q,"Do",0)) { ok=false; break; }
            bool own_r=false,own_d=false,own_c=false;
            pgb_obj *res=pgb_resolve(doc,pgb_dict_get(f,"Resources"),&own_r);
            pgb_obj *dict=res?pgb_resolve(doc,pgb_dict_get(res,"XObject"),&own_d):NULL;
            pgb_obj *child=dict?pgb_resolve(doc,pgb_dict_get(dict,q.name),&own_c):NULL;
            double unused[4]; bool stamp_child=false;
            ok=support_form(doc,child,depth+1,fuel,unused,&stamp_child);
            if (own_c) pgb_obj_free(child);
            if (own_d) pgb_obj_free(dict);
            if (own_r) pgb_obj_free(res);
            mark=true;
        } else if (support_is(&q,"q",0)) ok=++saved<=16;
        else if (support_is(&q,"Q",0)) ok=--saved>=0;
        else if (support_is(&q,"cm",6)) continue;
        else if (support_points(&q)<0) ok=false;
        else if (support_is(&q,"f",0) || support_is(&q,"f*",0) || support_is(&q,"F",0)) mark=true;
    }
    free(code);
    *stamp=ok && single && ops==2;
    return ok && mark && !saved;
}

/* Look ahead only within the tokens already available to this interpreter.
 * Neither the recoloring nor the next Do is consumed by this predicate. */
static bool support_repeats(const uint8_t *p,const uint8_t *end,const char *name) {
    if (p>=end || *p>32 || !name[0]) return false;
    if (end-p>256) end=p+256;
    support_op q;
    if (!support_next(&p,end,&q)) return false;
    if (!q.name[0] && (support_is(&q,"rg",3) || support_is(&q,"g",1) || support_is(&q,"k",4))) {
        if (!support_next(&p,end,&q)) return false;
    }
    return p<end && *p<=32 && support_is(&q,"Do",0) && !strcmp(name,q.name);
}
