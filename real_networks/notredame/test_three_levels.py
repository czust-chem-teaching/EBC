#!/usr/bin/env python3
"""Independent NetworkX checks; run beside compare_three_levels.py."""
import tempfile
from pathlib import Path
from itertools import permutations
import unittest
import contextlib
import io
import numba
import numpy as np
import networkx as nx
from compare_three_levels import degree_core, check_scores, summarize, peel_exact, score_graph, induced_graph, load_graph


def arrays(g):
    n=len(g); edges=sorted(g.edges()); src=np.array([u for u,v in edges],dtype=np.int32); dst=np.array([v for u,v in edges],dtype=np.int32)
    op=np.r_[0,np.cumsum(np.bincount(src,minlength=n))].astype(np.int64)
    ip=np.r_[0,np.cumsum(np.bincount(dst,minlength=n))].astype(np.int64)
    inn=src[np.lexsort((src,dst))]
    return src,dst,op,dst,ip,inn


def nx_core(g):
    h=g.copy()
    while True:
        dead=[v for v in h if h.in_degree(v)==0 or h.out_degree(v)==0]
        if not dead:return h
        h.remove_nodes_from(dead)


def nx_backbone(g):
    h=g.copy()
    while True:
        dead=[v for v,x in nx.betweenness_centrality(h,normalized=False).items() if x==0]
        if not dead:return h
        h.remove_nodes_from(dead)


def bc(g,n):
    x=np.zeros(n)
    for v,s in nx.betweenness_centrality(g,normalized=False).items(): x[v]=s
    return x

class TestThreeLevels(unittest.TestCase):
    def test_exhaustive_four_vertices(self):
        possible=list(permutations(range(4),2))
        for bits in range(1<<len(possible)):
            g=nx.DiGraph();g.add_nodes_from(range(4));g.add_edges_from(e for j,e in enumerate(possible) if bits>>j&1)
            src,dst,*a=arrays(g); core=degree_core(4,*a).astype(bool)
            h=nx_core(g); z=nx_backbone(g); backbone=np.array([v in z for v in range(4)])
            self.assertEqual(set(np.flatnonzero(core)),set(h),bits)
            actual,_,bn,bm=peel_exact(4,*a)
            np.testing.assert_array_equal(actual.astype(bool),backbone)
            self.assertEqual((bn,bm),(len(z),z.number_of_edges()))
            check_scores(bc(g,4),bc(h,4),bc(z,4),core,backbone)
    def test_strict_difference_and_outputs(self):
        # Directed triangle, reciprocal peripheral leaf, external source and sink.
        g=nx.DiGraph([(0,1),(1,2),(2,0),(0,3),(3,0),(4,1),(2,5)])
        h=nx_core(g); z=nx_backbone(g); n=len(g); src,dst,*a=arrays(g)
        core=degree_core(n,*a).astype(bool); backbone=np.array([i in z for i in range(n)])
        b,c,e=bc(g,n),bc(h,n),bc(z,n)
        self.assertTrue(np.any(b>c));self.assertTrue(np.any(c>e))
        self.assertTrue(core[3] and not backbone[3])
        with tempfile.TemporaryDirectory() as d:
            out=Path(d); audit,st,top=summarize(out,np.arange(n),src,dst,core,backbone,b,c,e,True)
            self.assertEqual([r['n'] for r in st],[6,4,3]); self.assertTrue((out/'scc_removal.csv').exists())
            self.assertAlmostEqual(sum(audit['total_contribution'][k] for k in ('share_removed_by_degree_core','share_additional_removed_by_EBC','retained_EBC_share')),1)
    def test_standalone_engine(self):
        numba.set_num_threads(2)
        for seed in range(32):
            g=nx.gnp_random_graph(12, (seed%8+1)/10,seed=seed,directed=True)
            src,dst,*a=arrays(g); core=degree_core(12,*a).astype(bool)
            backbone=peel_exact(12,*a)[0].astype(bool)
            for mask in (np.ones(12,dtype=bool),core,backbone):
                old,*other=induced_graph(src,dst,mask,int(mask.sum()))
                with contextlib.redirect_stdout(io.StringIO()):
                    actual,_=score_graph(len(old),tuple(other[:4]),2,'test')
                expected=bc(g.subgraph(old),12)[old]
                np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)
    def test_parser(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'edges.txt'; p.write_text('# test\n10 20\n20 30\n30 10\n10 20\n99 99\n')
            ids,src,dst,*a,rows,loops,dups=load_graph(p)
            np.testing.assert_array_equal(ids,[10,20,30,99])
            self.assertEqual((len(src),rows,loops,dups),(3,5,1,1))
    def test_empty_core(self):
        g=nx.DiGraph([(0,1),(1,2)]);src,dst,*a=arrays(g)
        self.assertFalse(degree_core(3,*a).any())

if __name__=='__main__':unittest.main(verbosity=2)
