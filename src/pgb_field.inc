/* Ordered rectangle fields. The incoming four bytes of a pixel are constant
 * over its footprint. Compose at points BEFORE integrating over that pixel.
 * A field is the action x -> b + (1 - b.a) x, in normalized premultiplied
 * coordinates. No intermediate byte canvas for the individual paints. */
enum { FIELD_LIMIT=256, FIELD_BANDS=8, FIELD_LONG=65536, FIELD_FLAT=1<<20 };
typedef struct pgb_field {
    pgb_surface *surface;
    field_rect single, *many;
    int n, capacity;
    int nb, bands[FIELD_BANDS];
    struct fill_run *run; /* or NULL. Fills that are not rectangles: only one of the two has any */
    bool flat; /* all of one opaque colour: they are their union, no matter how many */
} pgb_field;
typedef struct field_event { double x; int id; bool end; } field_event;
typedef struct field_plan {
    pgb_surface *s;
    const field_rect *r;
    int n;
    field_event *x;
    double *y;
    field_ink *rows;
    field_ink *large_tree;
    bool lattice,sparse;
    int w, first, last, workers;
} field_plan;

static inline field_ink field_over(field_ink below, field_ink above) {
    const double q = 1.0 - above.c[3];
    for (int i=0; i<4; ++i) above.c[i] += q * below.c[i];
    return above;
}
static inline field_ink field_scale(field_ink a, double f) {
    for (int i=0; i<4; ++i) a.c[i] *= f;
    return a;
}
static inline void field_add(field_ink *dst, field_ink a, double f) {
    for (int i=0; i<4; ++i) dst->c[i] += f * a.c[i];
}
static inline unsigned field_byte(double x) {
    return x <= 0 ? 0u : x >= 255 ? 255u : (unsigned)(x+0.5);
}

/* The endpoints certify the final rounded raster on a materialization
 * boundary only. A still-live function is never rounded by this test. */
static void field_span(uint8_t *dst, int stride, int width, int height, field_ink a) {
    if (width<=0 || height<=0 || !(a.c[3]>0)) return;
    const double q = PGB_MAX(0.,1.-a.c[3]);
    uint8_t lo[4], hi[4];
    for (int k=0;k<4;k++) {
        a.c[k] = PGB_MIN(255.,PGB_MAX(0.,255.*a.c[k]));
        lo[k]=(uint8_t)field_byte(a.c[k]);
        hi[k]=(uint8_t)field_byte(a.c[k]+255.*q);
    }
    if (!memcmp(lo,hi,4)) {
        uint32_t color;
        memcpy(&color,lo,4);
        for (int y=0;y<height;++y) {
            uint8_t *p=dst+(size_t)y*stride;
            for (int x=0;x<width;x++) memcpy(p+4*x,&color,4);
        }
        return;
    }
    /* Fixed byte-domain maps are made only for large nonconstant pieces.
     * Their population requires 256 input values, independent of depth. */
    if ((size_t)width*height >= 4096u) {
        uint8_t tab[4][256];
        for (int k=0;k<4;k++) for (int x=0;x<256;x++)
            tab[k][x]=(uint8_t)field_byte(a.c[k]+q*x);
        for (int y=0;y<height;y++) {
            uint8_t *p=dst+(size_t)y*stride;
            for (int x=0;x<width;x++,p+=4) {
                p[0]=tab[0][p[0]]; p[1]=tab[1][p[1]];
                p[2]=tab[2][p[2]]; p[3]=tab[3][p[3]];
            }
        }
    } else {
        for (int y=0;y<height;y++) {
            uint8_t *p=dst+(size_t)y*stride;
            for (int x=0;x<width;x++,p+=4)
                for (int k=0;k<4;k++) p[k]=(uint8_t)field_byte(a.c[k]+q*p[k]);
        }
    }
}

/* Up to three positive lengths. Corner and subpixel pieces are kept. */
typedef struct field_piece { int x,n; double weight; } field_piece;
static int field_split(double l,double r,field_piece p[3]) {
    int n=0, i=(int)l, j=(int)r;
    if (!(l<r)) return 0;
    if (i==j) { p[0]=(field_piece){i,1,r-l}; return 1; }
    if (l>i) { p[n++]=(field_piece){i,1,i+1-l}; ++i; }
    if (j>i) p[n++]=(field_piece){i,j-i,1};
    if (r>j) p[n++]=(field_piece){j,1,r-j};
    return n;
}
static void field_one(const field_rect *r,pgb_surface *s,int first,int last) {
    field_piece xs[3],ys[3];
    int nx=field_split(r->l,r->r,xs),ny=field_split(PGB_MAX(r->t,first),PGB_MIN(r->b,last),ys);
    for (int j=0;j<ny;++j) for (int i=0;i<nx;++i) {
        uint8_t *p=s->rgba+4u*((size_t)ys[j].x*s->w+xs[i].x);
        field_span(p,4*s->w,xs[i].n,ys[j].n,field_scale(r->ink,xs[i].weight*ys[j].weight));
    }
}
static int field_xorder(const void *a,const void *b) {
    const field_event *u=(const field_event *)a,*v=(const field_event *)b;
    return u->x<v->x?-1:u->x>v->x?1:u->id-v->id;
}
static int field_yorder(const void *a,const void *b) {
    double u=*(const double *)a,v=*(const double *)b;
    return (u>v)-(u<v);
}

/* Each jump at x=k+f contributes (1-f) of its integral at column k,
 * and f more at k+1, in a difference array. Splitting at all horizontal
 * boundaries then summing weighted jumps is exact in real arithmetic. */
static void field_slab(const field_plan *p,field_ink *d,double top,double dy,int height) {
    const int n=p->n;
    int base=1;
    while (base<n) base*=2;
    field_ink small[2*FIELD_LIMIT];
    field_ink *tree=p->large_tree?p->large_tree:small;
    memset(tree,0,(size_t)(2*base)*sizeof(field_ink));
    const field_rect *r=p->r;
    int from=0;
    for (int i=0;i<2*n;) {
        const double x=p->x[i].x;
        field_ink prev=tree[1];
        do {
            field_event evt=p->x[i++];
            int k=evt.id;
            if (r[k].t>top || r[k].b<=top) continue;
            int j=base+k;
            tree[j]=evt.end?(field_ink){{0}}:r[k].ink;
            for (j>>=1;j;j>>=1) {
                field_ink a=field_over(tree[2*j],tree[2*j+1]);
                if (!memcmp(&tree[j],&a,sizeof(a))) break;
                tree[j]=a;
            }
        } while (i<2*n && p->x[i].x==x);
        const int k=(int)x;
        if (p->lattice) {
            if (memcmp(&prev,&tree[1],sizeof(prev))) {
                pgb_surface *s=p->s;
                if (prev.c[3]>0 && k>from)
                    field_span(s->rgba+4u*((size_t)(int)top*s->w+from),4*s->w,k-from,height,prev);
                from=k;
            }
            continue;
        }
        if (k>=p->w) continue;
        field_ink delta=tree[1];
        for (int c=0;c<4;c++) delta.c[c]-=prev.c[c];
        double f=x-k;
        field_add(&d[k],delta,(1.-f)*dy);
        if (f>0 && k+1<p->w) field_add(&d[k+1],delta,f*dy);
    }
}
/* The rows [start,end). d has room for one of them if the plan is not on
 * the lattice */
static void field_draw_rows(const field_plan *p,pgb_surface *s,field_ink *d,int start,int end) {
    if (p->n==1) { field_one(p->r,s,start,end); return; }
    if (p->sparse) {
        for (int k=0;k<p->n;++k) {
            const field_rect *r=p->r+k;
            if (r->t<end && r->b>start) field_one(r,s,start,end);
        }
        return;
    }
    int j=0;
    for (int y=start;y<end;) {
        if (d) memset(d,0,(size_t)p->w*sizeof(field_ink));
        while (j<2*p->n && p->y[j]<=y) ++j;
        int stop=j<2*p->n?PGB_MIN(end,(int)p->y[j]):end;
        if (stop>y) {
            field_slab(p,d,y,1.,stop-y);
            if (p->lattice) { y=stop; continue; }
        } else {
            stop=y+1;
            double t=y;
            while (t<stop) {
                while (j<2*p->n && p->y[j]<=t) ++j;
                double b=j<2*p->n?PGB_MIN((double)stop,p->y[j]):stop;
                field_slab(p,d,t,b-t,1);
                t=b;
            }
        }
        field_ink sum={{0}};
        int x=0;
        while (x<p->w) {
            field_add(&sum,d[x],1.);
            int a=x++;
            while (x<p->w && d[x].c[0]==0 && d[x].c[1]==0 && d[x].c[2]==0 && d[x].c[3]==0) ++x;
            field_span(s->rgba+4u*((size_t)y*s->w+a),4*s->w,x-a,stop-y,sum);
        }
        y=stop;
    }
}
static void field_task(int id,int wid,void *ctx) {
    (void)wid;
    const field_plan *p=(const field_plan *)ctx;
    int start=p->first+(int)((int64_t)(p->last-p->first)*id/p->workers);
    int end=p->first+(int)((int64_t)(p->last-p->first)*(id+1)/p->workers);
    field_draw_rows(p,p->s,p->rows?p->rows+(size_t)p->w*id:NULL,start,end);
}

/* Sorts what the sweep visits, into xs and ys of 2n each. Returns the area */
static double field_sort(field_plan *p,field_event *xs,double *ys) {
    const int n=p->n;
    p->lattice=true;
    bool opaque=true;
    double area=0;
    for (int i=0;i<n;i++) {
        field_rect a=p->r[i];
        p->lattice=p->lattice && a.l==(int)a.l && a.t==(int)a.t && a.r==(int)a.r && a.b==(int)a.b;
        opaque=opaque && a.ink.c[3]==1.;
        area+=(a.r-a.l)*(a.b-a.t);
        xs[2*i]=(field_event){a.l,i,false}; xs[2*i+1]=(field_event){a.r,i,true};
        ys[2*i]=a.t; ys[2*i+1]=a.b;
    }
    /* Lattice-aligned opaque marks commute with final quantization.
     * When there is little overdraw a list costs less than an arrangement. */
    p->sparse=p->lattice && opaque && area<=(double)p->s->w*p->s->h;
    if (!p->sparse) {
        qsort(xs,2*n,sizeof(*xs),field_xorder);
        qsort(ys,2*n,sizeof(*ys),field_yorder);
    }
    p->x=xs; p->y=ys;
    p->first=p->sparse?0:(int)ys[0]; p->last=p->sparse?p->s->h:(int)ceil(ys[2*n-1]);
    return area;
}

/* The same field as one more job of a page drawn by strips: its rows go
 * between those of the text and the lines around it, and nothing has to be
 * finished before. Each strip runs its own sweep, whose events are shared */
struct pgb_field_plan {
    field_plan p;
    field_event x[2*FIELD_LIMIT];
    double y[2*FIELD_LIMIT];
};
pgb_field_plan *pgb_field_prepare(pgb_surface *s,const field_rect *r,int n) {
    pgb_field_plan *q=n<=FIELD_LIMIT?(pgb_field_plan *)malloc(sizeof(*q)):NULL;
    if (!q) return NULL;
    q->p=(field_plan){.s=s,.r=r,.n=n,.w=s->w};
    field_sort(&q->p,q->x,q->y);
    return q;
}
void pgb_field_rows(const pgb_field_plan *q,pgb_surface *s,const field_rect *r,int y0,int y1) {
    if (!q) { field_one(r,s,y0,y1); return; }
    const int start=PGB_MAX(y0,q->p.first),end=PGB_MIN(y1,q->p.last);
    if (start>=end) return;
    field_ink *d=q->p.lattice?NULL:(field_ink *)malloc((size_t)q->p.w*sizeof(*d));
    if (d || q->p.lattice) field_draw_rows(&q->p,s,d,start,end);
    else for (int k=0;k<q->p.n;k++) field_one(r+k,s,start,end);
    free(d);
}
bool pgb_field_draw(pgb_surface *s,const field_rect *r,int n,int nt) {
    field_plan p={.s=s,.r=r,.n=n,.w=s->w};
    field_event short_x[2*FIELD_LIMIT], *xs=short_x;
    double short_y[2*FIELD_LIMIT], *ys=short_y;
    /* For long histories the slab count is bounded by FIELD_BANDS.
     * Use a single tree, even when parallel workers are available. */
    if (n>FIELD_LIMIT) {
        int base=1;
        while (base<n) base*=2;
        xs=(field_event *)malloc(2u*(size_t)n*sizeof(*xs));
        ys=(double *)malloc(2u*(size_t)n*sizeof(*ys));
        p.large_tree=(field_ink *)malloc(2u*(size_t)base*sizeof(field_ink));
        if (!xs || !ys || !p.large_tree) {
            free(xs); free(ys); free(p.large_tree);
            return false;
        }
        nt=1;
    }
    uint64_t work;
    if (n==1) {
        p.first=(int)r->t; p.last=(int)ceil(r->b);
        work=(uint64_t)(p.last-p.first)*((int)ceil(r->r)-(int)r->l);
        /* A constant, opaque interior is a write-only clear. Use the same
         * cost as the page clear, retaining full cost on fractional edges. */
        if (r->ink.c[3]==1.) {
            int w=(int)r->r-(int)ceil(r->l);
            int h=(int)r->b-(int)ceil(r->t);
            if (w>0 && h>0) work-=3u*(uint64_t)w*h/4u;
        }
    } else {
        const double area=field_sort(&p,xs,ys);
        /* One pass over the union, even for a deep stack. Each extra
         * worker also needs its own row and repeats the event sweep. */
        work=PGB_MIN((uint64_t)ceil(area),(uint64_t)p.w*(p.last-p.first));
        if (p.sparse) work/=4u;
        else if (nt>1 && work<PGB_PAR_WORK_MIN) {
            /* Even with little ink, each distinct Y slab must reset the
             * tree, visit both events per rectangle and, off the lattice,
             * integrate a row. Count this work before choosing serial. */
            unsigned slabs=0;
            for (int i=1;i<2*n;i++) slabs+=ys[i]!=ys[i-1];
            work+=(uint64_t)slabs*(4u*n+(p.lattice?0u:(unsigned)p.w));
        }
    }
    if (!pgb_parallel_worth(work,nt)) nt=1;
    p.workers=PGB_MAX(1,PGB_MIN(16,PGB_MIN(nt,(p.last-p.first+31)/32)));
    if (n>1 && !p.lattice) {
        while (!(p.rows=(field_ink *)malloc((size_t)p.workers*p.w*sizeof(field_ink)))) {
            if (p.workers==1) {
                if (p.large_tree) { free(xs); free(ys); free(p.large_tree); }
                return false;
            }
            p.workers=1;
        }
    }
    if (p.workers>1) pgb_parallel_for(p.workers,p.workers,field_task,&p);
    else field_task(0,0,&p);
    free(p.rows);
    if (p.large_tree) { free(xs); free(ys); free(p.large_tree); }
    return true;
}
static const field_rect *field_rects(const pgb_field *f) { return f->n==1?&f->single:f->many; }
/* The union of rectangles of one colour, as a path of the surface */
static bool field_union(const pgb_field *f,pgb_path *out) {
    const field_rect *const r=field_rects(f);
    for (int i=0;i<f->n;i++) pgb_path_rect(out,r[i].l,r[i].t,r[i].r-r[i].l,r[i].b-r[i].t);
    return out->subs_len==(size_t)f->n;
}
static bool field_render(pgb_field *f,int nt) {
    if (f->flat && f->n>FIELD_LIMIT) {
        const field_ink ink=f->many[0].ink;
        const pgb_clip_state clip=pgb_surf_save_clip(f->surface); /* set after them: they were written without any */
        pgb_path all;
        pgb_path_init(&all);
        const bool ok=field_union(f,&all);
        pgb_surf_clear_clip(f->surface);
        if (ok) pgb_raster_fill(f->surface,&all,pgb_mat_ident(),false,(float)ink.c[0],(float)ink.c[1],(float)ink.c[2],1.f,PGB_BM_NORMAL,NULL,nt);
        pgb_surf_restore_clip(f->surface,clip);
        pgb_path_free(&all);
        f->n=0;
        return ok;
    }
    if (f->n && !pgb_field_draw(f->surface,field_rects(f),f->n,nt)) return false;
    f->n=0;
    return true;
}

/* An ordered stack with only a few distinct Y intervals has an inexpensive
 * sweep even if it has many distinct X endpoints. Store a representative
 * index per interval. Never borrow pointers into a reallocatable array. */
static bool field_band(pgb_field *f,field_rect q,int id) {
    for (int k=0;k<f->nb;k++) {
        const field_rect *u=f->many+f->bands[k];
        if (u->t==q.t && u->b==q.b) return true;
    }
    if (f->nb>=FIELD_BANDS) return false;
    f->bands[f->nb++]=id;
    return true;
}

static bool field_rectangle(const pgb_path *path,pgb_mat mat,double x[4],double y[4]) {
    if (path->subs_len!=1 || path->subs[0].count!=4 || path->pts_len!=4 ||
        path->subs[0].start || path->has_deferred_cubics || path->px_tol!=0) return false;
    for (int i=0;i<4;i++) {
        pgb_mat_apply(mat,path->pts[i].x,path->pts[i].y,&x[i],&y[i]);
        if (!isfinite(x[i]) || !isfinite(y[i])) return false;
    }
    return (x[0]==x[1] && x[2]==x[3] && y[1]==y[2] && y[3]==y[0]) ||
           (y[0]==y[1] && y[2]==y[3] && x[1]==x[2] && x[3]==x[0]);
}

static bool field_record(pgb_field *f,const pgb_path *path,pgb_mat mat,
                         double r,double g,double b,double a) {
    double x[4],y[4];
    if (!(r>=0 && r<=1 && g>=0 && g<=1 && b>=0 && b<=1 && a>=0 && a<=1) ||
        !field_rectangle(path,mat,x,y)) return false;
    field_rect q={PGB_MAX(0.,PGB_MIN(x[0],x[2])),PGB_MAX(0.,PGB_MIN(y[0],y[2])),
                  PGB_MIN(f->surface->w,PGB_MAX(x[0],x[2])),PGB_MIN(f->surface->h,PGB_MAX(y[0],y[2])),
                  {{r*a,g*a,b*a,a}}};
    if (q.l>=q.r || q.t>=q.b || a==0) return true;
    if (!f->n) { f->single=q; f->n=1; f->flat=a==1; return true; }
    field_rect *last=f->n==1?&f->single:&f->many[f->n-1];
    const bool flat=f->flat && !memcmp(&q.ink,&last->ink,sizeof(q.ink));
    if (f->flat && !flat && f->n>FIELD_LIMIT) return false;
    if (q.l==last->l && q.t==last->t && q.r==last->r && q.b==last->b) {
        last->ink=field_over(last->ink,q.ink);
        f->flat=flat || (f->n==1 && a==1);
        return true;
    }
    if (flat) {
        if (f->n>=FIELD_FLAT) return false;
    } else if (f->n>=FIELD_LIMIT) {
        if (f->n>=FIELD_LONG) return false;
        if (f->n==FIELD_LIMIT) {
            f->nb=0;
            for (int i=0;i<f->n;i++) if (!field_band(f,f->many[i],i)) return false;
        }
        if (!field_band(f,q,f->n)) return false;
    }
    if (f->n>=f->capacity) {
        int cap=f->capacity?2*f->capacity:8;
        void *ptr=realloc(f->many,(size_t)cap*sizeof(field_rect));
        if (!ptr) return false;
        f->many=(field_rect *)ptr; f->capacity=cap;
    }
    if (f->n==1) f->many[0]=f->single;
    f->many[f->n++]=q;
    f->flat=flat;
    return true;
}
