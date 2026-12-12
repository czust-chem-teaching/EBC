#!/usr/bin/env python3
"""Small-graph exact validation of Numba peeling and compressed Brandes."""
import math, random, tempfile
from pathlib import Path
import networkx as nx
import numpy as np
from numba import set_num_threads, config as numba_config
from run_local import load_graph, peel_exact, induced_graph, choose_plan, brandes_exact

def check_one(g, threads):
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'g.txt'
        edge_lines=''.join(f'{u} {v}\n' for u,v in g.edges())
        if g.number_of_edges():
            u0,v0=next(iter(g.edges()))
            edge_lines += f'{u0} {v0}\n'  # duplicate row must be removed
            edge_lines += f'{u0} {u0}\n'  # self-loop must be removed
        f.write_text(edge_lines,encoding='utf-8')
        ids,src,dst,op,out,ip,inn,rows,loops,dups=load_graph(f)
        n=len(ids)
        alive,rounds,cn,cm=peel_exact(n,op,out,ip,inn)
        h=g.copy()
        while True:
            bc0=nx.betweenness_centrality(h,normalized=False)
            dead=[v for v in h if bc0[v]==0.0]
            if not dead: break
            h.remove_nodes_from(dead)
        core_ids=set(int(x) for x in ids[np.flatnonzero(alive)])
        assert core_ids==set(h.nodes()),(core_ids,set(h.nodes()))
        assert cn==h.number_of_nodes() and cm==h.number_of_edges()
        plan,rev=choose_plan(op,out,ip,inn,n)
        assert len(plan.sources)+plan.sinks+plan.merged_single+plan.merged_equal==n
        set_num_threads(threads)
        b,searches,elapsed=brandes_exact(n,plan,threads,'TEST-BC')
        assert searches==len(plan.sources)
        b_ref=nx.betweenness_centrality(g,normalized=False)
        for i,node in enumerate(ids):
            assert math.isclose(b[i],b_ref[int(node)],rel_tol=1e-10,abs_tol=1e-10),(int(node),b[i],b_ref[int(node)])
        old,hop,ho,hip,hi,cs,cd=induced_graph(src,dst,alive,cn)
        eplan,erev=choose_plan(hop,ho,hip,hi,cn)
        e,searches,elapsed=brandes_exact(cn,eplan,threads,'TEST-EBC')
        assert searches==len(eplan.sources)
        e_ref=nx.betweenness_centrality(h,normalized=False)
        for j,oi in enumerate(old):
            node=int(ids[oi])
            assert math.isclose(e[j],e_ref[node],rel_tol=1e-10,abs_tol=1e-10),(node,e[j],e_ref[node])
        return len(plan.sources),rev

def main():
    rng=random.Random(20261210)
    graphs=[]
    for n in (3,5,8,12,20,30):
        for prob in (.03,.1,.25,.5,.8):
            for _ in range(3):
                graphs.append(nx.gnp_random_graph(n,prob,seed=rng.randrange(2**32),directed=True))
    graphs += [nx.DiGraph([(i,(i+1)%8) for i in range(8)]),
               nx.DiGraph([(0,1),(2,1),(3,1),(1,4),(1,5)]),
               nx.DiGraph([(0,1),(0,2),(3,1),(3,2),(1,4),(2,4)])]
    checked=0
    graphs=[g for g in graphs if g.number_of_edges()>0]
    thread_cases=sorted(set((1,min(6,int(numba_config.NUMBA_NUM_THREADS)))))
    for g in graphs:
        for nt in thread_cases:
            check_one(g,nt); checked+=1
    print(f'PASS: {len(graphs)} directed graphs; {checked} runs (thread counts {thread_cases}); peeling, BC and EBC match NetworkX.')
if __name__=='__main__': main()
