#!/usr/bin/env python3
"""Postprocess exact scores; independently evaluate mutual reachability loss via SCCs."""
import argparse, csv, json, hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr

def read_scores(path):
    with path.open(newline='') as f: rows=list(csv.DictReader(f))
    ids=[r['node'] for r in rows]; b=np.array([float(r['BC']) for r in rows]);e=np.array([float(r['EBC']) for r in rows]);core=np.array([int(r['in_backbone']) for r in rows],dtype=bool)
    assert len(set(ids))==len(ids) and np.isfinite(b).all() and np.isfinite(e).all()
    assert (b>=0).all() and (e>=0).all() and (e[~core]==0).all() and (e<=b+1e-7*np.maximum(1,b)).all()
    return ids,b,e,core

def write(path,rows):
    if rows:
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def scc(A):return connected_components(A,directed=True,connection='strong',return_labels=True)
def pairs(labels,mask,n):
    c=np.bincount(labels[mask],minlength=n).astype(np.int64)
    return int(np.sum(c*(c-1))),int(c.max(initial=0))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--edges',type=Path,help='default: original input recorded in environment.json');p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('notredame_analysis'));a=p.parse_args()
    env=json.loads((a.results/'environment.json').read_text(encoding='utf-8'))
    assert len(env['datasets'])==1 and len(env['completed_runs'])==1, 'Expected one completed exact experiment'
    info=next(iter(env['datasets'].values())); a.edges=a.edges or Path(info['file']); h=hashlib.sha256()
    with a.edges.open('rb') as f:
        for buf in iter(lambda:f.read(1<<20),b''):h.update(buf)
    assert h.hexdigest()==info['sha256'], 'Input SHA256 differs from the exact run'
    assert not info.get('skip_header'), 'This analysis expects a standard edge list without a non-comment header'
    files=list(a.results.glob('*_scores.csv')); assert len(files)==1,'Expected one score CSV' 
    prefix=str(files[0])[:-len('_scores.csv')]; meta=next(csv.DictReader(open(prefix+'_ranking.csv'))); assert meta['exact_both']=='1','Exact scores required'
    structure=Path(prefix+'_structure.csv')
    if not structure.exists():
        structure=a.results/'structure_reference_from_cpp.csv'
        if not structure.exists(): raise FileNotFoundError('Missing same-run structure CSV and historical reference')
        print('Using separately archived C++ structural reference; raw input hash and graph counts will be checked.',flush=True)
    st=next(csv.DictReader(structure.open()));ids,b,e,core=read_scores(files[0]);n=len(ids)
    assert n==int(st['n']) and int(core.sum())==int(st['core_n']) and int(meta['bc_sources'])==n and int(meta['ebc_sources'])==core.sum()
    if a.out.exists() and any(a.out.iterdir()):raise ValueError('Analysis output directory not empty; choose a new --out')
    a.out.mkdir(parents=True,exist_ok=True)
    ix={k:i for i,k in enumerate(ids)};src=[];dst=[]
    for lineno,line in enumerate(a.edges.open(encoding='utf-8-sig'),1):
        line=line.split('#',1)[0].split('%',1)[0].split()
        if not line:continue
        if len(line)!=2:raise ValueError(f'Invalid edge row {lineno}')
        u,v=(ix[str(int(x))] for x in line)
        if u!=v:src.append(u);dst.append(v)
    A=csr_matrix((np.ones(len(src),dtype=np.int32),(src,dst)),shape=(n,n));A.sum_duplicates();A.data[:]=1;del src,dst,ix
    assert A.nnz==int(st['m']),'Edge counts differ from exact run'
    assert A[core][:,core].nnz==int(st['core_m']),'Backbone edge counts differ'
    def order(x):return np.asarray(sorted(range(n),key=lambda i:(-x[i],len(ids[i]),ids[i])),dtype=np.int64)
    bo,eo=order(b),order(e);br=np.empty(n,dtype=np.int64);er=br.copy();br[bo]=np.arange(1,n+1);er[eo]=np.arange(1,n+1)
    ks=[k for k in (1,5,10,20,50,100) if k<=min(np.count_nonzero(b),np.count_nonzero(e))];
    top=[]
    for k in ks:
        x,y=set(bo[:k]),set(eo[:k]);top.append(dict(k=k,overlap=len(x&y),overlap_fraction=len(x&y)/k,bc_cutoff_ties=int(np.count_nonzero(b==b[bo[k-1]])),ebc_cutoff_ties=int(np.count_nonzero(e==e[eo[k-1]]))))
    write(a.out/'top_overlap.csv',top)
    candidates=sorted(set(bo[:50])|set(eo[:50]),key=lambda i:min(br[i],er[i]));crows=[]
    for v in candidates:
        crows.append(dict(node=ids[v],BC=b[v],EBC=e[v],BC_rank=br[v],EBC_rank=er[v],backbone=int(core[v]),backbone_share=e[v]/b[v] if b[v]>0 else '',outside_contribution=b[v]-e[v]))
    write(a.out/'candidate_nodes.csv',crows)
    c0,l0=scc(A);populations={'all':np.ones(n,dtype=bool),'backbone':core};out=[]
    def eval_set(name,k,removed):
        keep=np.ones(n,dtype=bool);keep[list(removed)]=False
        c1,l1=scc(A[keep][:,keep]);
        for pop,mask in populations.items():
            base_all,largest_all=pairs(l0,mask,c0);base_survive,largest_survive=pairs(l0,mask&keep,c0);after,largest_after=pairs(l1,mask[keep],c1)
            assert after<=base_survive
            out.append(dict(method=name,k=k,population=pop,removed_nodes=';'.join(ids[v] for v in removed),baseline_pairs=base_all,baseline_pairs_surviving_endpoints=base_survive,after_pairs=after,loss_excluding_removed_endpoints=base_survive-after,loss_fraction_surviving=(base_survive-after)/base_survive if base_survive else '',largest_scc_before=largest_all,largest_scc_surviving_baseline=largest_survive,largest_scc_after=largest_after))
    for k in ks:
        if k>50:continue
        for name,o in [('BC',bo),('EBC',eo)]:
            print(f'SCC test {name} top-{k}',flush=True);eval_set(name,k,o[:k])
    write(a.out/'scc_removal.csv',out)
    # Separate individual candidates omitted by one top-20 ranking. Not a ground-truth label.
    if 20 in ks:
        groups={'BC_only':set(bo[:20])-set(eo[:20]),'EBC_only':set(eo[:20])-set(bo[:20])}
        out.clear()
        for name,vs in groups.items():
            for v in sorted(vs):eval_set(name,1,[v])
        write(a.out/'scc_individual.csv',out)
    summary={'input_sha256':h.hexdigest(),'n':n,'m':A.nnz,'core_n':int(core.sum()),'core_m':int(st['core_m']),'positive_BC':int(np.count_nonzero(b)),'positive_EBC':int(np.count_nonzero(e)),'positive_BC_outside_backbone':int(np.count_nonzero((b>0)&~core)),'spearman_backbone':float(spearmanr(b[core],e[core]).statistic) if core.sum()>1 else None,'BC_total':float(b.sum()),'EBC_total':float(e.sum()),'EBC_share_total':float(e.sum()/b.sum()) if b.sum()>0 else None,'timing':meta,'ranking_tie_break':'descending score, then ascending decimal node ID; exact floating point ties reported; near ties may be affected by rounding','SCC_endpoint_definition':'Paths use entire remaining graph; loss excludes endpoint pairs directly removed by intervention.'}
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print('Analysis:',a.out)
if __name__=='__main__':main()
