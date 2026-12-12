#!/usr/bin/env python3
"""Exact BC, directed (1,1)-core BC and EBC; standalone Numba implementation."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from itertools import combinations

import numpy as np
import numba
from numba import njit
from scipy import __version__ as scipy_version
from scipy.stats import spearmanr
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

METHODS = ('BC', 'Core_BC', 'EBC')
KS = (1, 5, 10, 20, 50, 100)
TOL = 1e-7  # same score-bound tolerance as the existing runner


@njit(cache=True)
def degree_core(n, op, out, ip, inn):
    """Queue peeling of zero in/out degree vertices, O(n+m)."""
    din = np.diff(ip).copy()
    dout = np.diff(op).copy()
    alive = np.ones(n, dtype=np.uint8)
    q = np.empty(n, dtype=np.int32)
    head = tail = 0
    for v in range(n):
        if din[v] == 0 or dout[v] == 0:
            alive[v] = 0
            q[tail] = v
            tail += 1
    while head < tail:
        v = q[head]
        head += 1
        for j in range(op[v], op[v+1]):
            w = out[j]
            if alive[w]:
                din[w] -= 1
                if din[w] == 0:
                    alive[w] = 0
                    q[tail] = w
                    tail += 1
        for j in range(ip[v], ip[v+1]):
            u = inn[j]
            if alive[u]:
                dout[u] -= 1
                if dout[u] == 0:
                    alive[u] = 0
                    q[tail] = u
                    tail += 1
    return alive


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_csv(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def ratio(a, b):
    return float(a / b) if b > 0 else None


def load_previous(folder, digest, ids, backbone, graph_counts):
    """Read only completed, exact BC/EBC runs with matching input and node set."""
    env = json.loads((folder/'environment.json').read_text(encoding='utf-8'))
    require(len(env['datasets']) == len(env['completed_runs']) == 1,
            'Expected exactly one completed original run.')
    info = env['datasets'].get('web-NotreDame')
    require(info is not None and info['sha256'] == digest and not info.get('skip_header'),
            'Previous run input SHA256/header does not match.')
    files = list(folder.glob('*_scores.csv'))
    require(len(files) == 1, 'Expected one original *_scores.csv.')
    scorefile = files[0]
    prefix = scorefile.name[:-len('_scores.csv')]
    with (folder/(prefix+'_ranking.csv')).open(newline='', encoding='utf-8-sig') as f:
        meta = list(csv.DictReader(f))
    require(len(meta) == 1 and meta[0]['exact_both'] == '1', 'Prior scores are not marked exact.')
    require(int(meta[0]['bc_sources']) == len(ids) and
            int(meta[0]['ebc_sources']) == int(backbone.sum()), 'Prior all-source counts differ.')
    structure = folder/(prefix+'_structure.csv')
    if structure.exists():
        with structure.open(newline='', encoding='utf-8-sig') as f:
            st = next(csv.DictReader(f))
        require(tuple(int(st[k]) for k in ('n','m','core_n','core_m')) == graph_counts,
                'Prior graph counts differ.')
    # Match by numeric node ID rather than assuming CSV row order.
    b = np.empty(len(ids)); e = np.empty(len(ids)); seen = np.zeros(len(ids), dtype=bool)
    with scorefile.open(newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            node = int(r['node']); i = int(np.searchsorted(ids, node))
            require(i < len(ids) and int(ids[i]) == node and not seen[i], f'Unknown or duplicate node: {node}')
            require(int(r['in_backbone']) == int(backbone[i]), f'Backbone mismatch at node {node}')
            b[i], e[i] = float(r['BC']), float(r['EBC']); seen[i] = True
    require(seen.all(), 'Previous scores are incomplete.')
    return b, e, {'folder': str(folder.resolve()), 'score_file_sha256': sha256(scorefile),
                   'original_ranking_metadata': meta[0], 'original_environment': env}


def check_scores(b, c, e, core, backbone):
    require(not np.any(backbone & ~core), 'EBC backbone is not contained in degree core.')
    for x in (b,c,e):
        require(np.isfinite(x).all() and (x >= 0).all(), 'Nonfinite or negative score.')
    require((c[~core] == 0).all() and (e[~backbone] == 0).all(), 'Nonzero score outside support.')
    require((e[backbone] > 0).all(), 'Nonpositive score in EBC backbone.')
    report = {}
    for label, upper, lower in [('BC_minus_Core_BC',b,c),('Core_BC_minus_EBC',c,e)]:
        d = upper - lower
        require(not np.any(d < -TOL*np.maximum(1.,upper)), f'Score inequality failed: {label}')
        report[label] = {'negative_roundoff_count': int(np.count_nonzero(d<0)),
                         'minimum_gap': float(d.min(initial=0)), 'maximum_gap': float(d.max(initial=0))}
    return report


# Self-contained graph preparation and exact numerical engine.
def csr_arrays(n, src, dst):
    order = np.lexsort((dst, src))
    s, d = src[order], dst[order]
    op = np.r_[0, np.cumsum(np.bincount(s, minlength=n), dtype=np.int64)]
    order = np.lexsort((src, dst))
    ip = np.r_[0, np.cumsum(np.bincount(dst, minlength=n), dtype=np.int64)]
    return op, d.astype(np.int32), ip, src[order].astype(np.int32)


def load_graph(path):
    # Keep IDs appearing only in loops, remove loops and duplicate arcs.
    pairs = []
    with Path(path).open(encoding='utf-8-sig') as f:
        for lineno, line in enumerate(f, 1):
            fields = line.split('#', 1)[0].split('%', 1)[0].split()
            if not fields: continue
            if len(fields) != 2: raise ValueError(f'{path}:{lineno}: expected two integer IDs')
            u, v = map(int, fields)
            if min(u,v) < 0: raise ValueError(f'{path}:{lineno}: negative node ID')
            pairs.append((u,v))
    if not pairs: raise ValueError('Empty edge list')
    raw = np.asarray(pairs,dtype=np.int64); del pairs
    ids, inv = np.unique(raw.ravel(),return_inverse=True)
    if len(ids) > np.iinfo(np.int32).max: raise ValueError('Too many nodes for int32 indices')
    inv = inv.reshape(-1,2).astype(np.int32); rows=len(raw); del raw
    keep = inv[:,0]!=inv[:,1]; loops=rows-int(keep.sum()); inv=inv[keep]
    edges = np.unique(inv,axis=0); dups=len(inv)-len(edges)
    src,dst=edges[:,0].copy(),edges[:,1].copy()
    return ids,src,dst,*csr_arrays(len(ids),src,dst),rows,loops,dups


@njit(cache=True)
def has_arc(u,w,op,out):
    lo,hi=op[u],op[u+1]
    while lo<hi:
        mid=(lo+hi)//2
        if out[mid]<w: lo=mid+1
        else: hi=mid
    return lo<op[u+1] and out[lo]==w


@njit(cache=True)
def peel_exact(n,op,out,ip,inn):
    # A vertex has positive BC iff a distinct predecessor/successor pair
    # is not connected by the corresponding direct arc. Synchronous rounds.
    alive=np.ones(n,np.uint8); dead=np.empty(n,np.int32)
    rounds=[]; remaining=n
    while True:
        k=0
        for v in range(n):
            if not alive[v]: continue
            positive=False
            for i in range(ip[v],ip[v+1]):
                u=inn[i]
                if not alive[u]: continue
                for j in range(op[v],op[v+1]):
                    w=out[j]
                    if alive[w] and u!=w and not has_arc(u,w,op,out):
                        positive=True; break
                if positive: break
            if not positive:
                dead[k]=v; k+=1
        if k==0: break
        rounds.append(k); remaining-=k
        for j in range(k): alive[dead[j]]=0
    m=0
    for u in range(n):
        if alive[u]:
            for j in range(op[u],op[u+1]):
                if alive[out[j]]: m+=1
    return alive,rounds,remaining,m


def induced_graph(src,dst,mask,count):
    old=np.flatnonzero(mask); n=len(mask)
    if len(old)!=count: raise ValueError('Induced node count mismatch')
    ix=np.full(n,-1,np.int32); ix[old]=np.arange(count,dtype=np.int32)
    keep=mask[src]&mask[dst]; s,d=ix[src[keep]],ix[dst[keep]]
    return old,*csr_arrays(count,s,d),s,d


@njit(cache=True,parallel=True)
def brandes_batch(op,out,sources,start,end,lanes,dist,sigma,delta,queue,partial):
    # Each logical lane owns its arrays and accumulator. Only reached nodes
    # are reset. Reverse dependency accumulation scans successor arcs.
    for lane in numba.prange(lanes):
        for si in range(start+lane,end,lanes):
            s=sources[si]; q=queue[lane]; dd=dist[lane]; ss=sigma[lane]; dep=delta[lane]
            dd[s]=0; ss[s]=1.; dep[s]=0.; q[0]=s; head=0; tail=1
            while head<tail:
                v=q[head]; head+=1; nd=dd[v]+1
                for j in range(op[v],op[v+1]):
                    w=out[j]
                    if dd[w]<0:
                        dd[w]=nd; ss[w]=0.; dep[w]=0.; q[tail]=w; tail+=1
                    if dd[w]==nd: ss[w]+=ss[v]
            for i in range(tail-1,-1,-1):
                v=q[i]; nd=dd[v]+1; acc=0.
                for j in range(op[v],op[v+1]):
                    w=out[j]
                    if dd[w]==nd: acc+=(ss[v]/ss[w])*(1.+dep[w])
                dep[v]=acc
                if v!=s: partial[lane,v]+=acc
            for i in range(tail): dd[q[i]]=-1


def score_graph(n,arrays,threads,label):
    if n==0: return np.zeros(0),dict(searches=0,planning_and_scoring_s=0.,scoring_s=0.,direction='original')
    t=time.perf_counter(); op,out,ip,inn=arrays
    # Reversal preserves directed all-source BC; use direction with fewer
    # nontrivial sources, skipping only sources of zero out-degree.
    forward=np.flatnonzero(np.diff(op)>0).astype(np.int32)
    reverse=np.flatnonzero(np.diff(ip)>0).astype(np.int32)
    rev=len(reverse)<len(forward)
    if rev: op,out,sources=ip,inn,reverse
    else: sources=forward
    lanes=min(threads,max(1,len(sources)))
    dist=np.full((lanes,n),-1,np.int32); queue=np.empty((lanes,n),np.int32)
    sigma=np.empty((lanes,n)); delta=np.empty((lanes,n)); partial=np.zeros((lanes,n))
    ts=time.perf_counter(); batch=max(1,lanes*128); last=ts
    for start in range(0,len(sources),batch):
        end=min(start+batch,len(sources))
        brandes_batch(op,out,sources,start,end,lanes,dist,sigma,delta,queue,partial)
        now=time.perf_counter()
        if now-last>=5 or end==len(sources):
            print(f'{label}: {end:,}/{len(sources):,} searches',flush=True); last=now
    score=partial.sum(axis=0)
    seconds=time.perf_counter()-ts
    return score,dict(searches=len(sources),planning_and_scoring_s=time.perf_counter()-t,scoring_s=seconds,direction='reversed' if rev else 'original')


def pair_count(labels, mask, n):
    counts = np.bincount(labels[mask], minlength=n).astype(np.int64)
    return int(np.sum(counts*(counts-1)))


def scc_rows(src,dst,n,orders,scores,core,backbone,ks):
    A = csr_matrix((np.ones(len(src),dtype=np.int8),(src,dst)),shape=(n,n))
    n0, l0 = connected_components(A,directed=True,connection='strong')
    populations = {'all': np.ones(n,dtype=bool), 'degree_core':core, 'backbone':backbone}
    cache = {}
    for k in ks:
        if k>50 or any(np.count_nonzero(x>0)<k for x in scores.values()): continue
        for method,o in orders.items():
            chosen = tuple(sorted(int(i) for i in o[:k]))
            if chosen not in cache:
                keep = np.ones(n,dtype=bool); keep[list(chosen)] = False
                n1,l1 = connected_components(A[keep][:,keep],directed=True,connection='strong')
                stats = []
                for name,mask in populations.items():
                    before = pair_count(l0,mask&keep,n0)
                    after = pair_count(l1,mask[keep],n1)
                    require(after<=before,'SCC loss arithmetic violated.')
                    stats.append((name,before,after))
                cache[chosen] = stats
            for name,before,after in cache[chosen]:
                yield dict(method=method,k=k,population=name,baseline_pairs_surviving=before,
                           after_pairs=after,loss_pairs=before-after,loss_fraction=ratio(before-after,before))


def summarize(outdir,ids,src,dst,core,backbone,b,c,e,do_scc):
    n=len(ids); scores=dict(zip(METHODS,(b,c,e)))
    orders={k:np.lexsort((ids,-x)) for k,x in scores.items()}
    ranks={}
    for k,o in orders.items():
        r=np.empty(n,dtype=np.int64); r[o]=np.arange(1,n+1); ranks[k]=r
    masks={'all':np.ones(n,dtype=bool),'degree_core':core,'backbone':backbone}
    audit=check_scores(b,c,e,core,backbone)
    structure=[]
    for (name,x),mask in zip(scores.items(),masks.values()):
        m=int(np.count_nonzero(mask[src]&mask[dst])); total=float(x.sum())
        structure.append(dict(method=name,n=int(mask.sum()),m=m,positive_nodes=int(np.count_nonzero(x>0)),
                              zero_nodes_inside=int(np.count_nonzero(mask&(x==0))),
                              node_retention=ratio(mask.sum(),n),edge_retention=ratio(m,len(src)),
                              total_score=total,share_of_original_BC=ratio(total,b.sum())))
    write_csv(outdir/'three_level_summary.csv',list(structure[0]),structure)
    fields=['node','in_degree_core','in_backbone',*METHODS,*[k+'_rank' for k in METHODS],
            'BC_minus_Core_BC','Core_BC_minus_EBC','Core_BC_over_BC','EBC_over_BC']
    def row(i):
        return dict(node=int(ids[i]),in_degree_core=int(core[i]),in_backbone=int(backbone[i]),
                    **{k:float(x[i]) for k,x in scores.items()},**{k+'_rank':int(r[i]) for k,r in ranks.items()},
                    BC_minus_Core_BC=float(b[i]-c[i]),Core_BC_minus_EBC=float(c[i]-e[i]),
                    Core_BC_over_BC=ratio(c[i],b[i]),EBC_over_BC=ratio(e[i],b[i]))
    write_csv(outdir/'three_level_scores.csv',fields,(row(i) for i in range(n)))
    top=[]; corr=[]
    for a,d in combinations(METHODS,2):
        x,y=scores[a],scores[d]; oa,od=orders[a],orders[d]
        for k in KS:
            if min(np.count_nonzero(x>0),np.count_nonzero(y>0))<k: continue
            common=len(set(oa[:k])&set(od[:k]))
            top.append(dict(method_a=a,method_b=d,k=k,overlap=common,overlap_fraction=common/k,
                            a_cutoff_ties=int(np.count_nonzero(x==x[oa[k-1]])),
                            b_cutoff_ties=int(np.count_nonzero(y==y[od[k-1]]))))
        for name,mask in masks.items():
            xx,yy=x[mask],y[mask]
            rho=None
            if len(xx)>1 and np.ptp(xx)>0 and np.ptp(yy)>0:
                rho=float(spearmanr(xx,yy).statistic)
            corr.append(dict(method_a=a,method_b=d,population=name,n=int(mask.sum()),spearman=rho))
    write_csv(outdir/'top_overlap.csv',['method_a','method_b','k','overlap','overlap_fraction','a_cutoff_ties','b_cutoff_ties'],top)
    write_csv(outdir/'spearman.csv',list(corr[0]),corr)
    candidates=set()
    for k,o in orders.items(): candidates.update(o[:min(50,np.count_nonzero(scores[k]>0))])
    candidates=sorted(candidates,key=lambda i:(min(r[i] for r in ranks.values()),ids[i]))
    write_csv(outdir/'candidate_nodes.csv',fields,(row(i) for i in candidates))
    groups=[]
    for name,mask in [('outside_degree_core',~core),('core_only',core&~backbone),('backbone',backbone)]:
        groups.append(dict(group=name,n=int(mask.sum()),positive_BC=int(np.count_nonzero(mask&(b>0))),
                           positive_Core_BC=int(np.count_nonzero(mask&(c>0))),
                           positive_EBC=int(np.count_nonzero(mask&(e>0))),
                           BC_total=float(b[mask].sum()),Core_BC_total=float(c[mask].sum()),EBC_total=float(e[mask].sum())))
    write_csv(outdir/'node_groups.csv',list(groups[0]),groups)
    if do_scc:
        write_csv(outdir/'scc_removal.csv',['method','k','population','baseline_pairs_surviving','after_pairs','loss_pairs','loss_fraction'],
                  scc_rows(src,dst,n,orders,scores,core,backbone,KS))
    B,C,E=map(lambda x:float(x.sum()),(b,c,e))
    audit['total_contribution']={'BC':B,'Core_BC':C,'EBC':E,'removed_by_degree_core':B-C,
                                 'additional_removed_by_EBC':C-E,'share_removed_by_degree_core':ratio(B-C,B),
                                 'share_additional_removed_by_EBC':ratio(C-E,B),'retained_EBC_share':ratio(E,B)}
    return audit,structure,top


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--edges',type=Path,required=True)
    p.add_argument('--previous',type=Path,help='Completed original exact run; omit to compute all three scores.')
    p.add_argument('--threads',type=int,default=24)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--skip-scc',action='store_true')
    a=p.parse_args()
    if not 1<=a.threads<=numba.config.NUMBA_NUM_THREADS: p.error('Invalid thread count for this Numba environment.')
    if not a.edges.is_file(): p.error('Edge list not found; use original uncompressed file.')
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())): p.error('Choose a new or empty output directory.')
    numba.set_num_threads(a.threads)
    print(f"Standalone exact engine; threads={a.threads}. JIT warm-up...",flush=True)
    # Warm up all JIT kernels.
    tiny=np.array([0,1,2,3],dtype=np.int64); cycle=np.array([1,2,0],dtype=np.int32); rev=np.array([2,0,1],dtype=np.int32)
    degree_core(3,tiny,cycle,tiny,rev); peel_exact(3,tiny,cycle,tiny,rev)
    score_graph(3,(tiny,cycle,tiny,rev),a.threads,'JIT warm-up')
    print(f"Reading {a.edges} ...",flush=True)
    digest=sha256(a.edges)
    ids,src,dst,op,out,ip,inn,rows,loops,dups=load_graph(a.edges)
    n,m=len(ids),len(src); arrays=(op,out,ip,inn)
    require(n>0,'Empty node set.')
    print(f"Computing the two fixed points on {n:,} nodes, {m:,} cleaned arcs ...",flush=True)
    timings={}
    t=time.perf_counter(); core=degree_core(n,*arrays).astype(bool); timings['degree_peel_s']=time.perf_counter()-t
    t=time.perf_counter(); alive,rounds,bn,bm=peel_exact(n,*arrays); timings['backbone_peel_s']=time.perf_counter()-t
    backbone=alive.astype(bool); cn=int(core.sum()); cm=int(np.count_nonzero(core[src]&core[dst]))
    require(not np.any(backbone&~core),'Backbone outside ordinary degree core.')
    require(int(backbone.sum())==bn and int(np.count_nonzero(backbone[src]&backbone[dst]))==bm,'Backbone counts disagree.')
    print(f'G: {n} nodes, {m} edges; degree core: {cn}, {cm}; EBC backbone: {bn}, {bm}',flush=True)
    if n==325729 and rows==1497134 and (bn,bm,len(rounds))!=(93350,1002141,45):
        print('WARNING: EBC backbone differs from published repository reference; check input version.',flush=True)
    previous=None
    if a.previous:
        b,e,previous=load_previous(a.previous,digest,ids,backbone,(n,m,bn,bm))
        print('Reusing hash-matched exact BC and EBC; computing Core-BC only.',flush=True)
    else:
        b,timings['BC']=score_graph(n,arrays,a.threads,'BC')
    def induced_score(mask,count,label):
        t=time.perf_counter(); old,cop,co,cip,ci,cs,cd=induced_graph(src,dst,mask,count)
        build=time.perf_counter()-t
        small,timing=score_graph(count,(cop,co,cip,ci),a.threads,label)
        timing['build_s']=build; timings[label]=timing
        full=np.zeros(n); full[old]=small
        return full
    c=induced_score(core,cn,'Core_BC')
    if previous is None: e=induced_score(backbone,bn,'EBC')
    check_scores(b,c,e,core,backbone)
    require(sha256(a.edges)==digest,'Input changed during computation.')
    a.out.mkdir(parents=True,exist_ok=True)
    audit,structure,top=summarize(a.out,ids,src,dst,core,backbone,b,c,e,not a.skip_scc)
    audit.update(dict(input_sha256=digest,input_path=str(a.edges.resolve()),input_rows=int(rows),self_loops=int(loops),
                      duplicate_edges=int(dups),backbone_rounds=len(rounds),threads=a.threads,timing=timings,
                      mode='reuse_exact_BC_EBC' if previous else 'compute_all',previous=previous,
                      standalone_runner_sha256=sha256(Path(__file__)),python=sys.version,platform=platform.platform(),
                      numpy=np.__version__,numba=numba.__version__,scipy=scipy_version,
                      rank_rule='descending score, ascending numeric ID; Spearman uses average ties',
                      score_definition='all-source unnormalized directed Brandes; float64; no sampling',
                      scc_definition='mutually reachable ordered pairs, surviving endpoints; paths through all remaining vertices',
                      timing_note='JIT and input excluded. Reused BC/EBC timing is historical, not a controlled timing comparison.',
                      scc_completed=not a.skip_scc))
    dump(a.out/'audit.json',audit)
    print('Summary:',json.dumps(structure,indent=2),flush=True)
    print(f'Completed: {a.out.resolve()}',flush=True)

if __name__=='__main__': main()
