"""Paired Monte Carlo experiments. Exact unnormalized Brandes; no source sampling."""
import argparse,csv,random,statistics as st,math,time,platform
from pathlib import Path
import networkx as nx
from ebc_experiments import peel,bc
N=48; L=12; R=set(range(0,N,L)); K=4
REGIMES=('concentrated','diffuse','bypass','feedback','localized'); BUDGETS=(0,48,96,192)
METHODS=('BC','EBC','degree','PageRank')
def base(seed,bypass):
    r=random.Random(10000+seed);g=nx.DiGraph();g.add_nodes_from(range(N));hubs=[]
    for b in range(4):
        vs=list(range(b*L,(b+1)*L));r.shuffle(vs);g.add_edges_from(zip(vs,vs[1:]+vs[:1]));g.add_edges_from((u,v) for u in vs for v in vs if u!=v and r.random()<.12);hubs.append(r.choice([v for v in vs if v not in R]))
    g.add_edges_from((b*L,((b+1)%4)*L) for b in range(4))
    if bypass:g.add_edges_from((r.randrange(b*L+1,(b+1)*L),r.randrange(((b+1)%4)*L+1,((b+1)%4+1)*L)) for b in range(4))
    return g,hubs
def augment(g,hubs,seed,regime,p):
    g=g.copy();r=random.Random(20000+seed)
    for i in range(0,p,2):
        u=r.randrange(N) if regime=='diffuse' else (hubs[0] if regime=='localized' else hubs[r.randrange(4)]);x,y=N+i,N+i+1
        g.add_edges_from([(u,x),(x,y),(y,u)] if regime=='feedback' else [(x,u),(u,y)])
    return g
def scores(g,flip):
    def E():
        t=time.perf_counter();h,rr=peel(g);f=time.perf_counter()-t;t=time.perf_counter();e=bc(h);et=time.perf_counter()-t;return h,rr,{v:e.get(v,0.) for v in g},f,et
    def B():
        t=time.perf_counter();b=bc(g);return b,time.perf_counter()-t
    if flip:h,rr,e,f,et=E();b,bt=B()
    else:b,bt=B();h,rr,e,f,et=E()
    assert all(e[v]<=b[v]+1e-7 for v in g);return b,e,h,rr,bt,f,et
def crossloss(g,selected):
    h=g.copy();h.remove_nodes_from(selected);anchors=set(range(N))-R-selected;lost=total=0
    for u in anchors:
        targets={v for v in anchors if v//L!=u//L};total+=len(targets);lost+=len(targets-nx.descendants(h,u))
    return lost/total
def run(seed,regime,p,g0,hubs,ref_h,ref_e,ref_b):
    g=augment(g0,hubs,seed,regime,p);b,e,h,rr,bt,f,et=scores(g,(seed+p//48)%2)
    if regime!='feedback':
        assert set(h)==set(ref_h) and max(abs(e[v]-ref_e[v]) for v in g0)<1e-7
    rng=random.Random(30000+seed);tie={v:rng.random() for v in g}
    methods={'BC':b,'EBC':e,'degree':dict(g.degree()),'PageRank':nx.pagerank(g,alpha=.85,tol=1e-10,max_iter=1000)}
    row=dict(seed=seed,regime=regime,added=p,n=len(g),m=g.number_of_edges(),core_n=len(h),core_m=h.number_of_edges(),rounds=len(rr),bc_s=bt,filter_s=f,core_bc_s=et,ebc_s=f+et,speed_ratio=bt/(f+et),representatives_retained=len(R&set(h))/K)
    for method,s in methods.items():
        chosen=set(sorted(s,key=lambda v:(-s[v],tie[v]))[:K]);row[method+'_recall']=len(chosen&R)/K;row[method+'_crossloss']=crossloss(g,chosen)
    for method,s,ref in [('BC',b,ref_b),('EBC',e,ref_e)]:
        a=sum(s[v] for v in g0);c=sum(ref[v] for v in g0);row[method+'_profile_shift']=.5*sum(abs(s[v]/a-ref[v]/c) for v in g0)
    return row
def save(path,rows):
    with open(path,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def summarize(rows):
    out=[]
    for regime in REGIMES:
        for p in BUDGETS:
            rs=[r for r in rows if r['regime']==regime and r['added']==p];a=dict(regime=regime,added=p,replicates=len(rs))
            for m in METHODS:
                for k in ('recall','crossloss'):a[m+'_'+k+'_mean']=st.mean(r[m+'_'+k] for r in rs)
            for k in ('recall','crossloss'):
                d=[r['EBC_'+k]-r['BC_'+k] for r in rs];a['delta_'+k]=st.mean(d);a['delta_'+k+'_mcse']=st.stdev(d)/math.sqrt(len(d))
            for k in ('BC_profile_shift','EBC_profile_shift','representatives_retained','core_n'):a[k+'_mean']=st.mean(r[k] for r in rs)
            for k in ('bc_s','ebc_s','speed_ratio'):a[k+'_median']=st.median(r[k] for r in rs)
            out.append(a)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=30);p.add_argument('--out',default='results');a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=True,parents=True);rows=[]
    for seed in range(a.reps):
        for regime in REGIMES:
            g,hubs=base(seed,regime=='bypass');h,_=peel(g);e={v:0. for v in g};e.update(bc(h));b=bc(g)
            for n in BUDGETS:rows.append(run(seed,regime,n,g,hubs,h,e,b))
        if (seed+1)%5==0:print('completed',seed+1,flush=True)
    save(out/'simulation.csv',rows);save(out/'summary.csv',summarize(rows));(out/'environment.txt').write_text(f'Python {platform.python_version()}\nNetworkX {nx.__version__}\n{platform.platform()}\nSingle process; one timing per graph; order alternates.\n')
