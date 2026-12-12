"""Paired scale extension; full-source Brandes in float64, no source sampling."""
import argparse,csv,math,platform,random,statistics as st,time,json
from pathlib import Path
import networkx as nx
import numpy as np
import numba as nb
from ebc_experiments import peel
REGIMES=('concentrated','diffuse','bypass','feedback','localized')
METHODS=('BC','EBC','degree','PageRank')
@nb.njit(cache=True)
def brandes(ptr,adj):
    n=len(ptr)-1; score=np.zeros(n); d=np.full(n,-1,np.int32); sig=np.zeros(n); dep=np.zeros(n); q=np.empty(n,np.int32)
    for s in range(n):
        if ptr[s]==ptr[s+1]:continue
        q[0]=s;end=1;head=0;d[s]=0;sig[s]=1.;dep[s]=0.
        while head<end:
            v=q[head];head+=1
            for j in range(ptr[v],ptr[v+1]):
                w=adj[j]
                if d[w]<0:
                    d[w]=d[v]+1;sig[w]=0.;dep[w]=0.;q[end]=w;end+=1
                if d[w]==d[v]+1:sig[w]+=sig[v]
        for i in range(end-1,-1,-1):
            v=q[i]; a=0.
            for j in range(ptr[v],ptr[v+1]):
                w=adj[j]
                if d[w]==d[v]+1:a+=sig[v]/sig[w]*(1.+dep[w])
            dep[v]=a
            if v!=s:score[v]+=a
        for i in range(end):d[q[i]]=-1
    return score
@nb.njit(cache=True)
def loss(ptr,adj,base_n,blocked):
    n=len(ptr)-1; L=base_n//4; anchors=np.zeros(n,np.bool_); sizes=np.zeros(4,np.int64)
    for v in range(base_n):
        if v%L!=0 and not blocked[v]:anchors[v]=True;sizes[v//L]+=1
    q=np.empty(n,np.int32); seen=np.zeros(n,np.int32); stamp=0;total=0;reached=0
    for s in range(base_n):
        if not anchors[s]:continue
        stamp+=1;head=0;end=1;q[0]=s;seen[s]=stamp;block=s//L;total+=sizes.sum()-sizes[block]
        while head<end:
            v=q[head];head+=1
            if anchors[v] and v//L!=block:reached+=1
            for j in range(ptr[v],ptr[v+1]):
                w=adj[j]
                if not blocked[w] and seen[w]!=stamp:seen[w]=stamp;q[end]=w;end+=1
    return 1.-reached/total if total else np.nan

def csr(g,vs):
    mat=nx.to_scipy_sparse_array(g,nodelist=vs,format='csr',dtype=np.int8)
    return np.asarray(mat.indptr,dtype=np.int64),np.asarray(mat.indices,dtype=np.int32)
def bc(g):
    vs=sorted(g);p,a=csr(g,vs);s=brandes(p,a);return dict(zip(vs,s))
def base(n,seed,degree,bypass):
    L=n//4;R=set(range(0,n,L));r=random.Random(410000+seed);g=nx.DiGraph();g.add_nodes_from(range(n));hubs=[]
    for b in range(4):
        vs=list(range(b*L,(b+1)*L));r.shuffle(vs);g.add_edges_from(zip(vs,vs[1:]+vs[:1]));g.add_edges_from((u,v) for u in vs for v in vs if u!=v and r.random()<degree/(L-1));hubs.append(r.choice([v for v in vs if v not in R]))
    g.add_edges_from((b*L,((b+1)%4)*L) for b in range(4))
    r=random.Random(420000+seed)
    for b in range(4):
        g.add_edges_from(r.sample([(u,v) for u in range(b*L+1,(b+1)*L) for v in range(((b+1)%4)*L+1,((b+1)%4+1)*L)],bypass))
    return g,hubs,R

def augment(g,hubs,seed,regime,p):
    n=len(g);g=g.copy();r=random.Random(430000+seed)
    for i in range(0,p,2):
        u=r.randrange(n) if regime=='diffuse' else hubs[0] if regime=='localized' else hubs[r.randrange(4)];x,y=n+i,n+i+1
        g.add_edges_from([(u,x),(x,y),(y,u)] if regime=='feedback' else [(x,u),(u,y)])
    return g

def score_pair(g,flip):
    def B():
        t=time.perf_counter();b=bc(g);return b,time.perf_counter()-t
    def E():
        t=time.perf_counter();h,rr=peel(g);f=time.perf_counter()-t;e=bc(h) if h else {};e={v:e.get(v,0.) for v in g};return h,rr,e,f,time.perf_counter()-t
    if flip:h,rr,e,f,et=E();b,bt=B()
    else:b,bt=B();h,rr,e,f,et=E()
    assert all(e[v]<=b[v]+1e-7*max(1.,b[v]) for v in g)
    return b,e,h,rr,bt,f,et

def run(g0,hubs,R,seed,regime,p,degree,bypass,study,ref):
    g=augment(g0,hubs,seed,regime,p);n0=len(g0);b,e,h,rr,bt,f,et=score_pair(g,(seed+p//n0)%2)
    ref_h,ref_b,ref_e=ref
    if regime!='feedback':
        assert set(h)==set(ref_h) and all(abs(e[v]-ref_e.get(v,0.))<1e-7*max(1.,ref_e.get(v,0.)) for v in g0)
    rng=random.Random(440000+seed);tie={v:rng.random() for v in g};pr=nx.pagerank(g,alpha=.85,tol=1e-10,max_iter=1000)
    methods={'BC':b,'EBC':e,'degree':dict(g.degree()),'PageRank':pr}
    row=dict(study=study,seed=seed,regime=regime,base_n=n0,added=p,n=len(g),m=g.number_of_edges(),degree=degree,bypass=bypass,core_n=len(h),core_m=h.number_of_edges(),rounds=len(rr),bc_s=bt,filter_s=f,ebc_s=et,speed_ratio=bt/et,representatives_retained=len(R&set(h))/4)
    ptr,adj=csr(g,list(range(len(g))))
    for method,s in methods.items():
        chosen=set(sorted(s,key=lambda v:(-s[v],tie[v]))[:4]);row[method+'_recall']=len(chosen&R)/4;blocked=np.zeros(len(g),np.bool_);blocked[list(chosen)]=True;row[method+'_crossloss']=loss(ptr,adj,n0,blocked)
    for method,s,r0 in [('BC',b,ref_b),('EBC',e,ref_e)]:
        a=sum(s[v] for v in g0);c=sum(r0.get(v,0.) for v in g0);row[method+'_profile_shift']=.5*sum(abs(s[v]/a-r0.get(v,0.)/c) for v in g0)
    return row

def write(path,rows):
    with open(path,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def summarize(rows):
    groups={}
    for r in rows:groups.setdefault(tuple(r[k] for k in ('study','regime','base_n','added','n','degree','bypass')),[]).append(r)
    out=[]
    for key,rs in sorted(groups.items()):
        a=dict(zip(('study','regime','base_n','added','n','degree','bypass'),key));a['reps']=len(rs)
        for m in METHODS:
            for k in ('recall','crossloss'):a[m+'_'+k+'_mean']=st.mean(r[m+'_'+k] for r in rs)
        for k in ('recall','crossloss'):
            d=[r['EBC_'+k]-r['BC_'+k] for r in rs];a['delta_'+k]=st.mean(d);a['delta_'+k+'_mcse']=st.stdev(d)/math.sqrt(len(d)) if len(d)>1 else float('nan')
        for k in ('BC_profile_shift','EBC_profile_shift','representatives_retained','core_n'):a[k+'_mean']=st.mean(r[k] for r in rs)
        for k in ('bc_s','ebc_s','speed_ratio'):a[k+'_median']=st.median(r[k] for r in rs)
        out.append(a)
    return out

def verify():
    for seed in range(20):
        g=nx.gnp_random_graph(10,.25,seed=seed,directed=True);s=bc(g);r=nx.betweenness_centrality(g,normalized=False);assert max(abs(s[v]-r[v]) for v in g)<1e-9
        h,_=peel(g)
        if h:
            s=bc(h);r=nx.betweenness_centrality(h,normalized=False);assert max(abs(s[v]-r[v]) for v in h)<1e-9
    g,_,R=base(24,0,2,1);ptr,adj=csr(g,list(range(24)));blocked=np.zeros(24,np.bool_);blocked[[0,7]]=True;h=g.copy();h.remove_nodes_from([0,7]);anchors=set(h)-R;tot=lost=0
    for u in anchors:
        ts={v for v in anchors if v//6!=u//6};tot+=len(ts);lost+=len(ts-nx.descendants(h,u))
    assert abs(loss(ptr,adj,24,blocked)-lost/tot)<1e-12

def main():
    p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=30);p.add_argument('--out',default='scale_results');a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=True,parents=True);verify();print('Independent checks: 20 random graphs + reachability passed',flush=True)
    rows=[];t0=time.perf_counter()
    # Main: final n=500,1000,2000, 80% attached endpoints. Sensitivity: 50% attached at n=1000,
    # two additional within-block degrees and stronger bypasses with new seed indices.
    for seed in range(a.reps):
        for n0 in (100,200,400):
            refs={}
            for regime in REGIMES:
                bp=int(regime=='bypass')
                if bp not in refs:
                    g,hubs,R=base(n0,seed,3.,bp);h,_=peel(g);refs[bp]=(g,hubs,R,(h,bc(g),bc(h)))
                g,hubs,R,ref=refs[bp]
                rows.append(run(g,hubs,R,seed,regime,4*n0,3.,bp,'scale',ref))
        for deg,bp,regime,n0,padd in [(1.5,0,'localized',200,800),(6.,0,'localized',200,800),(1.5,1,'bypass',200,800),(6.,1,'bypass',200,800),(3.,3,'bypass',200,800),(3.,0,'localized',500,500),(3.,1,'bypass',500,500)]:
            ss=1000+seed;g,hubs,R=base(n0,ss,deg,bp);h,_=peel(g);rows.append(run(g,hubs,R,ss,regime,padd,deg,bp,'sensitivity',(h,bc(g),bc(h))))
        if (seed+1)%2==0 or seed+1==a.reps:
            write(out/'scale_raw.csv',rows);write(out/'scale_summary.csv',summarize(rows));print(f'completed {seed+1}/{a.reps}, {len(rows)} settings, {time.perf_counter()-t0:.1f} s',flush=True)
    (out/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),networkx=nx.__version__,numba=nb.__version__,numpy=np.__version__,platform=platform.platform(),cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown') if Path('/proc/cpuinfo').exists() else 'unknown',timing='one timed single-thread run per method per setting; alternated order; JIT warmup excluded; CSR construction included in both; input generation excluded',validation='20 random graphs against NetworkX and one reachability oracle passed'),indent=2))
if __name__=='__main__':main()
