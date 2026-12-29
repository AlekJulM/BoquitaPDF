/* Integrate an opaque, two-level gray image directly from its bits.
 * In X, coordinates are in units of 1/source_width device pixels. An
 * image sample is dx units wide and one output pixel is sw units wide.
 * Thus an integer placement needs only exact integer sums, including
 * edges, even when source_width / destination_width is not dyadic. */
typedef struct binary_span { int lo,hi; double first,last; } binary_span;
typedef struct binary_image {
    int sw,sh,stride,x0,y0,nx,ny,workers;
    bool invert;
    double dx,dy;
    const uint8_t *src;
    pgb_surface *dst;
    binary_span *xs,*ys;
    double *tmp;
    uint64_t lanes[256];
} binary_image;
static bool binary_axis(binary_span *out,int n,int from,double origin,double step,int size) {
    for (int i=0;i<n;i++) {
        double a=(from+i-origin)*size, b=(from+i+1-origin)*size;
        int l=(int)floor(a/step),r=(int)ceil(b/step)-1;
        /* Division can round to the neighbouring integer. The sign of
         * an FMA residual resolves the side without a geometric epsilon. */
        if (l>0 && fma((double)l,step,-a)>0) --l;
        if (r+1<size && fma((double)(r+1),step,-b)<0) ++r;
        if (l<0 || r>=size || r<=l || r-l>32) return false;
        double u=fma((double)(l+1),step,-a),v=fma(-(double)r,step,b);
        if (!(u>0 && u<=step && v>0 && v<=step)) return false;
        out[i]=(binary_span){l,r,u,v};
    }
    return true;
}
static void binary_task(int id,int wid,void *arg) {
    (void)wid;
    const binary_image *b=(const binary_image *)arg;
    double *row=b->tmp+(size_t)id*b->stride*8;
    double area=(double)b->sw*b->sh;
    for (int y=b->ny*id/b->workers;y<b->ny*(id+1)/b->workers;y++) {
        binary_span span=b->ys[y];
        int m=span.hi-span.lo-1;
        double val[128];
        for (int ends=0;ends<4;ends++) {
            double extra=(ends&1?span.first:0)+(ends&2?span.last:0);
            for (int k=0;k<=m;k++) val[ends*32+k]=extra+k*b->dy;
        }
        /* Each byte lane contains a count (0..31), first bit and last bit.
         * Every sum is <= 127, so there are no carries into other lanes. */
        const uint8_t *p=b->src+(size_t)span.lo*b->stride;
        for (int i=0;i<b->stride;i++,p++) {
            uint64_t q=(b->lanes[*p]<<5)+(b->lanes[p[(m+1)*b->stride]]<<6);
            for (int j=1;j<=m;j++) q+=b->lanes[p[j*b->stride]];
            for (int j=0;j<8;j++,q>>=8) row[i*8+j]=val[q&127u];
        }
        uint8_t *dst=b->dst->rgba+4u*((size_t)(b->y0+y)*b->dst->w+b->x0);
        for (int x=0;x<b->nx;x++,dst+=4) {
            binary_span a=b->xs[x];
            double sum=0;
            for (int j=a.lo+1;j<a.hi;j++) sum+=row[j];
            sum=sum*b->dx+a.first*row[a.lo]+a.last*row[a.hi];
            if (b->invert) sum=area-sum;
            dst[0]=dst[1]=dst[2]=(uint8_t)field_byte((sum*255.)/area);
            dst[3]=255;
        }
    }
}
static bool binary_paint(render_ctx *rc,pgb_mat ctm,int sw,int sh,
                         const uint8_t *data,size_t len,bool invert) {
    const gs_state *g=&rc->stk[rc->sp];
    pgb_surface *dst=rc->surf;
    if (!data || !rc->field || rc->field->surface!=dst || dst->rgba16 || dst->clip ||
        rc->grp || rc->clip_pending || g->smask || g->bm!=PGB_BM_NORMAL || g->ca!=1.f ||
        ctm.b!=0 || ctm.c!=0 || !(ctm.a>0 && ctm.d<0) ||
        !(sw>=2*ctm.a && sh>=2*-ctm.d && sw<=31*ctm.a && sh<=31*-ctm.d) ||
        !(fabs(ctm.e)<=100000 && fabs(ctm.f)<=100000)) return false;
    binary_image b={.sw=sw,.sh=sh,.stride=(sw+7)/8,.dx=ctm.a,.dy=-ctm.d,
                    .src=data,.dst=dst,.invert=invert};
    if (len!=(size_t)b.stride*sh) return false;
    double left=ctm.e,top=ctm.f+ctm.d;
    double l=fmax(0,left),t=fmax(0,top),r=fmin(dst->w,left+b.dx),bottom=fmin(dst->h,ctm.f);
    if (!(l<r && t<bottom && l==floor(l) && t==floor(t) && r==floor(r) && bottom==floor(bottom))) return false;
    b.x0=(int)l; b.y0=(int)t; b.nx=(int)(r-l); b.ny=(int)(bottom-t);
    if ((int64_t)b.nx*32<sw) return false;
    b.xs=(binary_span *)malloc((size_t)(b.nx+b.ny)*sizeof(binary_span));
    if (!b.xs) return false;
    b.ys=b.xs+b.nx;
    bool ok=binary_axis(b.xs,b.nx,b.x0,left,b.dx,sw) && binary_axis(b.ys,b.ny,b.y0,top,b.dy,sh);
    b.workers=PGB_MAX(1,PGB_MIN(16,PGB_MIN(rc->nthreads,(b.ny+31)/32)));
    if (!pgb_parallel_worth((uint64_t)sw*sh,b.workers)) b.workers=1;
    if (ok) b.tmp=(double *)malloc((size_t)b.workers*b.stride*8*sizeof(double));
    if (!b.tmp) { free(b.xs); return false; }
    for (unsigned k=0;k<256;k++) for (int i=0;i<8;i++) b.lanes[k]|=(uint64_t)((k>>(7-i))&1u)<<(8*i);
    pgb_surface_mark_dirty(dst,b.x0,b.y0,b.x0+b.nx,b.y0+b.ny);
    pgb_parallel_for(b.workers,b.workers,binary_task,&b);
    free(b.tmp); free(b.xs);
    return true;
}
