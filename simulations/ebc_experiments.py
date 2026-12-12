"""EBC reproduction: Python 3 + networkx. No external datasets needed for --verify/--synthetic."""
import argparse, csv, gzip, itertools, random, statistics, time, platform, math, json
from pathlib import Path
import networkx as nx

def positive(g,v):
    return any(u != w and not g.has_edge(u,w) for u in g.predecessors(v) for w in g.successors(v))

def peel(g, degree_only=False):
    h=g.copy(); rounds=[]
    while h:
        dead = ([v for v in h if h.in_degree(v) == 0 or h.out_degree(v) == 0]
                if degree_only else [v for v in h if not positive(h,v)])
        if not dead: break
        rounds.append(len(dead)); h.remove_nodes_from(dead)
    return h, rounds

def bc(g): return nx.betweenness_centrality(g, normalized=False, weight=None)

def verify():
    count=0; n=4; edges=list(itertools.permutations(range(n),2))
    for mask in range(1<<len(edges)):
        g=nx.DiGraph(); g.add_nodes_from(range(n)); g.add_edges_from(e for i,e in enumerate(edges) if mask>>i&1)
        b=bc(g); assert all(positive(g,v)==(b[v]>0) for v in g)
        h,_=peel(g); oracle=g.copy()
        while oracle:
            d=[v for v,bv in bc(oracle).items() if bv==0]
            if not d: break
            oracle.remove_nodes_from(d)
        assert set(h)==set(oracle)
        for rev in (False,True):
            seq=g.copy()
            while seq:
                dead=sorted((v for v in seq if not positive(seq,v)),reverse=rev)
                if not dead: break
                seq.remove_node(dead[0])
            assert set(h)==set(seq)
        for s,t in itertools.permutations(h,2):
            def paths(G):
                try: return set(map(tuple,nx.all_shortest_paths(G,s,t)))
                except nx.NetworkXNoPath: return set()
            assert paths(g)==paths(h)
        assert all(x<=b[v]+1e-9 for v,x in bc(h).items())
        count+=1
    return {'graphs':count,'vertices_per_graph':n,'local_predicate_oracle':'pass','fixed_point_oracle':'pass','two_sequential_orders':'pass','retained_shortest_path_sets':'pass','score_upper_bound':'pass'}

def model(kind,seed,n=240):
    r=random.Random(seed); g=nx.DiGraph(); g.add_nodes_from(range(n))
    if kind=='ER':
        g.add_edges_from((u,v) for u in g for v in g if u!=v and r.random()<3/(n-1))
    elif kind=='DAG':
        g.add_edges_from((u,v) for u in g for v in range(u+1,n) if r.random()<6/(n-1))
    else:
        c=n//3; g.add_edges_from((u,(u+1)%c) for u in range(c))
        if kind=='Shortcut':
            for v in range(c,n):
                u=r.randrange(c); g.add_edges_from([(u,v),(v,(u+1)%c)])
        elif kind=='Chains':
            # One outward chain per pair of new vertices.
            for v in range(c,n,2):
                u=r.randrange(c); g.add_edges_from([(u,v),(v,v+1)])
        else: raise ValueError(kind)
    return g

def rank(scores): return sorted(scores,key=lambda v:(-scores[v],v))

def measure(g,full=True):
    t=time.perf_counter(); h,rounds=peel(g); tf=time.perf_counter()-t
    d,_=peel(g,True)
    row={'n':len(g),'m':g.number_of_edges(),'core_n':len(h),'core_m':h.number_of_edges(),'degree_core_n':len(d),'rounds':len(rounds),'removed_fraction':1-len(h)/len(g) if g else 0,'filter_s':tf}
    if full:
        t=time.perf_counter(); b=bc(g); tb=time.perf_counter()-t
        t=time.perf_counter(); e=bc(h); te=time.perf_counter()-t
        e={v:e.get(v,0.) for v in g}; assert all(e[v]<=b[v]+1e-8 for v in g)
        k=min(20,len(g)); pos=sum(x>0 for x in e.values())
        # No meaningful top-k ranking if fewer than k positive EBC scores.
        overlap=len(set(rank(b)[:k]) & set(rank(e)[:k]))/k if k and pos>=k else None
        row.update(bc_s=tb,core_bc_s=te,ebc_s=tf+te,speedup=tb/(tf+te),top20_overlap=overlap)
    return row

def writecsv(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def read_graph(path):
    g=nx.DiGraph(); op=gzip.open if str(path).endswith('.gz') else open
    with op(path,'rt') as f:
        for line in f:
            if not line.strip() or line.lstrip().startswith(('#','%')): continue
            a,b,*_=line.split(); g.add_nodes_from((a,b))
            if a!=b: g.add_edge(a,b)
    return g

def main():
    p=argparse.ArgumentParser(); p.add_argument('--verify',action='store_true'); p.add_argument('--synthetic',action='store_true'); p.add_argument('--edge-list',nargs='+'); p.add_argument('--full-bc',action='store_true'); p.add_argument('--out',default='.'); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if a.verify:
        v=verify(); print(v); (out/'verification.json').write_text(json.dumps(v,indent=2)+'\n')
    if a.synthetic:
        rows=[]
        for kind in ('ER','DAG','Shortcut','Chains'):
            for seed in range(5):
                g=model(kind,seed); rows.append({'model':kind,'seed':seed,**measure(g)})
        writecsv(out/'synthetic_results.csv',rows)
        for kind in ('ER','DAG','Shortcut','Chains'):
            rr=[x for x in rows if x['model']==kind]; print(kind,{k:round(statistics.median(x[k] for x in rr if x[k] is not None),5) if any(x[k] is not None for x in rr) else None for k in rr[0] if k not in ('model','seed')})
        (out/'environment.txt').write_text(f'Python {platform.python_version()}\nNetworkX {nx.__version__}\n{platform.platform()}\nSingle process; one timed run per graph; five seeds per model.\n')
    if a.edge_list:
        rows=[{'dataset':Path(f).name,**measure(read_graph(f),a.full_bc)} for f in a.edge_list]; writecsv(out/'real_results.csv',rows); print(rows)
if __name__=='__main__': main()
