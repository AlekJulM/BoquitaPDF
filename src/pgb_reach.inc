/* A bounded partial evaluation of form_may_use_backdrop_rec(deep=false).
 * The decision at a child is a function of the incoming visited SET and
 * depth, not a property of that child alone. Compile only the ordered edges,
 * re-evaluate the two limits in each traversal. No borrowed PDF pointers.
 * A miss at any level returns UNKNOWN and restarts the ordinary DFS. */
enum { REACH_N=1024, REACH_EDGES=32768 };
typedef struct reach_node {
    int num;
    unsigned mark;
    uint16_t first,count;
} reach_node;
typedef struct pgb_reach {
    reach_node node[REACH_N];
    int neutral[REACH_N],shading[REACH_N];
    int child[REACH_EDGES];
    unsigned used,serial,seen;
} pgb_reach;

/* Direct resource dictionaries and indirect, file-local entries only.
 * A dictionary pattern does not recurse in the shallow backdrop query. */
static bool reach_local(pgb_doc *doc,const pgb_obj *res,bool gs) {
    const pgb_obj *list=pgb_dict_get(res,gs?"ExtGState":"Pattern");
    if (!list) return true;
    if (list->type!=PGB_OBJ_DICT || list->u.dict.len>256) return false;
    int *known=gs?doc->reach->neutral:doc->reach->shading;
    for (size_t i=0;i<list->u.dict.len;i++) {
        const pgb_obj *v=list->u.dict.items[i].val;
        if (!v || v->type!=PGB_OBJ_REF || v->u.ref.num<=0) return false;
        int id=v->u.ref.num,slot=id%REACH_N;
        if (known[slot]==id) continue;
        pgb_obj *x=pgb_load_obj(doc,id);
        bool ok=x && x->type==PGB_OBJ_DICT;
        if (ok && gs) {
            const pgb_obj *bm=pgb_dict_get(x,"BM");
            ok=!bm || (bm->type==PGB_OBJ_NAME && (!strcmp(bm->u.name,"Normal") || !strcmp(bm->u.name,"Compatible")));
        }
        pgb_obj_free(x);
        if (!ok) return false;
        known[slot]=id;
    }
    return true;
}
static bool reach_copy(pgb_doc *doc,const pgb_obj *f,int id,reach_node *node) {
    pgb_reach *graph=doc->reach;
    if (!f || f->type!=PGB_OBJ_STREAM || f->u.stm.obj_num!=id || f->u.stm.mem) return false;
    const pgb_obj *sub=pgb_dict_get(f,"Subtype"), *res=pgb_dict_get(f,"Resources");
    if (!sub || sub->type!=PGB_OBJ_NAME || strcmp(sub->u.name,"Form") || !res || res->type!=PGB_OBJ_DICT) return false;
    const pgb_obj *x=pgb_dict_get(res,"XObject");
    if (x && x->type!=PGB_OBJ_DICT) return false;
    size_t n=x?x->u.dict.len:0;
    if (n>256 || graph->used+n>REACH_EDGES) return false;
    pgb_obj *raw=pgb_dict_get(f,"Group");
    if (raw) {
        bool own=false;
        pgb_obj *g=pgb_resolve(doc,raw,&own);
        bool ok=g && g->type==PGB_OBJ_DICT;
        if (ok) {
            const pgb_obj *iso=pgb_dict_get(g,"I"), *ko=pgb_dict_get(g,"K");
            ok=(!iso || (iso->type==PGB_OBJ_BOOL && !iso->u.b)) &&
               (!ko || (ko->type==PGB_OBJ_BOOL && !ko->u.b));
        }
        if (own) pgb_obj_free(g);
        if (!ok) return false;
    }
    if (!reach_local(doc,res,true) || !reach_local(doc,res,false)) return false;
    for (size_t i=0;i<n;i++) {
        const pgb_obj *v=x->u.dict.items[i].val;
        if (!v || v->type!=PGB_OBJ_REF || v->u.ref.num<=0) return false;
        graph->child[graph->used+i]=v->u.ref.num;
    }
    node->first=(uint16_t)graph->used;
    node->count=(uint16_t)n;
    graph->used+=(unsigned)n;
    node->num=id;
    return true;
}
/* All children on the fast path are non-isolated Forms without knockout.
 * The caller's root is not marked until reached as a child, as in the DFS. */
static int reach_eval(pgb_doc *doc,int id,const pgb_obj *root,unsigned depth) {
    pgb_reach *g=doc->reach;
    reach_node *v=&g->node[id%REACH_N];
    if (v->num && v->num!=id) return -1;
    if (!root && v->mark==g->serial) return 0;
    if (!v->num) {
        pgb_obj *tmp=root?NULL:pgb_load_obj(doc,id);
        bool ok=reach_copy(doc,root?root:tmp,id,v);
        pgb_obj_free(tmp);
        if (!ok) return -1;
    }
    if (!root) {
        if (g->seen==64 || depth>24) return 1;
        v->mark=g->serial;
        ++g->seen;
    }
    for (unsigned j=0;j<v->count;++j) {
        int result=reach_eval(doc,g->child[v->first+j],NULL,depth+1);
        if (result) return result;
    }
    return 0;
}
static int reach_try(pgb_doc *doc,const pgb_obj *root,int id) {
    if (!doc->reach_enabled || id<=0 || root->u.stm.mem) return -1;
    if (!doc->reach) {
        const pgb_obj *res=pgb_dict_get(root,"Resources");
        const pgb_obj *x=res && res->type==PGB_OBJ_DICT?pgb_dict_get(res,"XObject"):NULL;
        if (!x || x->type!=PGB_OBJ_DICT || x->u.dict.len<4) return -1;
        doc->reach=(pgb_reach *)calloc(1,sizeof(pgb_reach));
        if (!doc->reach) { doc->reach_enabled=false; return -1; }
    }
    pgb_reach *g=doc->reach;
    if (++g->serial==0) { doc->reach_enabled=false; return -1; }
    g->seen=0;
    int r=reach_eval(doc,id,root,0);
    if (r<0) doc->reach_enabled=false; /* bound the cost of an unsuccessful specialization */
    return r;
}
