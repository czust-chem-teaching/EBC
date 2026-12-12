"""Supplementary test: four planted gateways supported by two overlapping directed cycles.
All BC/EBC scores are exact all-source NetworkX scores; no source sampling.
"""
import csv, math, random, statistics, time
from pathlib import Path
import networkx as nx
from ebc_experiments import peel, bc

N=48; L=12; GATEWAYS={0,12,24,36}; BUDGETS=(0,48,96,192); REPS=30

def base(seed):
    rng=random.Random(510000+seed)
    g=nx.DiGraph(); g.add_nodes_from(range(N)); hubs=[]
    # Four locally reachable communities.
    for b in range(4):
        vs=list(range(b*L,(b+1)*L)); rng.shuffle(vs)
        g.add_edges_from(zip(vs,vs[1:]+vs[:1]))
        g.add_edges_from((u,v) for u in vs for v in vs if u!=v and rng.random()<0.12)
        hubs.append(rng.choice([v for v in vs if v not in GATEWAYS]))
    # Two overlapping directed cycles; the gateway vertices are not arranged
    # as a single 4-cycle. Six support vertices create the internal witnesses.
    a0,a1,a2,a3,a4,a5 = 1,13,25,2,26,37
    edges=[(0,a0),(a0,12),(12,a1),(a1,24),(24,a2),(a2,0),
           (0,a3),(a3,24),(24,a4),(a4,36),(36,a5),(a5,0)]
    g.add_edges_from(edges)
    return g,hubs

def augment(g,hubs,seed,p):
    h=g.copy(); rng=random.Random(520000+seed)
    u=hubs[0]
    for i in range(0,p,2):
        x,y=N+i,N+i+1
        h.add_edges_from([(x,u),(u,y)])
    return h

def top_recall(score):
    order=sorted(score,key=lambda v:(-score[v],v))[:4]
    return len(GATEWAYS.intersection(order))/4

def run():
    rows=[]
    for seed in range(REPS):
        g,hubs=base(seed)
        core0,_=peel(g)
        bc0=bc(g); e0=bc(core0); e0={v:e0.get(v,0.) for v in g}
        for p in BUDGETS:
            h=augment(g,hubs,seed,p)
            core,rounds=peel(h)
            b=bc(h); ec=bc(core); e={v:ec.get(v,0.) for v in h}
            retained=len(GATEWAYS.intersection(core))
            # The added source/sink pairs must be fully removable, preserving the original EBC scores.
            max_diff=max(abs(e[v]-e0[v]) for v in g)
            if retained != 4 or max_diff > 1e-8:
                raise AssertionError((seed,p,retained,max_diff))
            rows.append(dict(seed=seed,added=p,n=len(h),core_n=len(core),rounds=len(rounds),
                             gateways_retained=retained,BC_recall=top_recall(b),EBC_recall=top_recall(e),
                             EBC_max_abs_shift=max_diff))
    out=Path(__file__).resolve().parent/'overlapping_cycle_results'
    out.mkdir(exist_ok=True)
    with (out/'overlapping_cycle_raw.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for p in BUDGETS:
        rr=[r for r in rows if r['added']==p]
        d=[r['EBC_recall']-r['BC_recall'] for r in rr]
        mcse=statistics.stdev(d)/math.sqrt(len(d)) if len(d)>1 else 0
        summary.append(dict(added=p,n=rr[0]['n'],replicates=len(rr),
            retained_gateways_min=min(r['gateways_retained'] for r in rr),
            BC_recall_mean=statistics.mean(r['BC_recall'] for r in rr),
            EBC_recall_mean=statistics.mean(r['EBC_recall'] for r in rr),
            paired_difference_mean=statistics.mean(d),paired_difference_MCSE=mcse,
            EBC_max_abs_shift=max(r['EBC_max_abs_shift'] for r in rr),
            core_n_mean=statistics.mean(r['core_n'] for r in rr)))
    with (out/'overlapping_cycle_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    (out/'README.txt').write_text(
      'Supplementary overlapping-cycle experiment. Four gateways (0,12,24,36) are supported by two overlapping directed cycles sharing gateways 0 and 24, with six auxiliary support vertices. This is not a single directed 4-cycle. Thirty independent seed indices; four peripheral-addition budgets; exact all-source NetworkX BC/EBC; deterministic node-ID tie-break. Source-sink pairs are attached to one local hub. The result tests structural retention and EBC invariance, not a universal ranking advantage.\n')
    print('SUMMARY')
    for r in summary: print(r)
    print('total runs',len(rows),'all gateways retained and EBC invariant')
if __name__=='__main__': run()
