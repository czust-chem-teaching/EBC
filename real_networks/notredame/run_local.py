#!/usr/bin/env python3
"""Exact BC/EBC for SNAP directed networks using Numba; no C++ compiler required."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, platform, sys, time
from pathlib import Path
import numpy as np
from numba import njit, prange, set_num_threads, config as numba_config

DATA = {
    'web-NotreDame': (325729, 1497134, ['notredame.txt','web-notredame.txt','notre-dame.txt','web-notredame.edges']),
}

@njit(cache=True)
def _has_edge(outptr, out, u, v):
    lo = outptr[u]; hi = outptr[u+1]
    while lo < hi:
        mid = (lo+hi)//2
        x = out[mid]
        if x < v: lo = mid+1
        else: hi = mid
    return lo < outptr[u+1] and out[lo] == v

@njit(cache=True)
def _is_zero_vertex(v, alive, din, dout, outptr, out, inptr, inn):
    if din[v] == 0 or dout[v] == 0:
        return True
    for ii in range(inptr[v], inptr[v+1]):
        u = inn[ii]
        if alive[u] != 0:
            for jj in range(outptr[v], outptr[v+1]):
                w = out[jj]
                if alive[w] != 0 and u != w:
                    if not _has_edge(outptr, out, u, w):
                        return False
    return True

@njit(cache=True)
def peel_exact(n, outptr, out, inptr, inn):
    alive = np.ones(n, dtype=np.uint8)
    din = np.empty(n, dtype=np.int64)
    dout = np.empty(n, dtype=np.int64)
    for v in range(n):
        din[v] = inptr[v+1] - inptr[v]
        dout[v] = outptr[v+1] - outptr[v]
    cand = np.arange(n, dtype=np.int32)
    next_cand = np.empty(n, dtype=np.int32)
    dead = np.empty(n, dtype=np.int32)
    marked = np.zeros(n, dtype=np.uint8)
    rounds = np.empty(n, dtype=np.int64)
    nround = 0
    ncand = n
    while ncand > 0:
        ndead = 0
        for ci in range(ncand):
            v = cand[ci]
            if alive[v] != 0 and _is_zero_vertex(v, alive, din, dout, outptr, out, inptr, inn):
                dead[ndead] = v
                ndead += 1
        if ndead == 0:
            break
        rounds[nround] = ndead
        nround += 1
        for i in range(ndead):
            alive[dead[i]] = 0
        nnext = 0
        for i in range(ndead):
            v = dead[i]
            for z in range(inptr[v], inptr[v+1]):
                u = inn[z]
                if alive[u] != 0:
                    dout[u] -= 1
                    if marked[u] == 0:
                        marked[u] = 1
                        next_cand[nnext] = u
                        nnext += 1
            for z in range(outptr[v], outptr[v+1]):
                w = out[z]
                if alive[w] != 0:
                    din[w] -= 1
                    if marked[w] == 0:
                        marked[w] = 1
                        next_cand[nnext] = w
                        nnext += 1
        for i in range(nnext):
            marked[next_cand[i]] = 0
        tmp = cand
        cand = next_cand
        next_cand = tmp
        ncand = nnext
    core_n = 0
    core_m = 0
    for v in range(n):
        if alive[v] != 0:
            core_n += 1
            core_m += dout[v]
    return alive, rounds[:nround].copy(), core_n, core_m

class Plan:
    def __init__(self, outptr, out, inptr, inn, sources, weight, single, sinks, merged_single, merged_equal):
        self.outptr=outptr; self.out=out; self.inptr=inptr; self.inn=inn
        self.sources=sources; self.weight=weight; self.single=single
        self.sinks=sinks; self.merged_single=merged_single; self.merged_equal=merged_equal


def make_plan(outptr, out, inptr, inn, n):
    weight = np.ones(n, dtype=np.int64)
    single = np.zeros(n, dtype=np.int64)
    groups = {}
    sinks = merged_single = merged_equal = 0
    for u in range(n):
        od = int(outptr[u+1] - outptr[u])
        idg = int(inptr[u+1] - inptr[u])
        if od == 0:
            weight[u] = 0
            sinks += 1
        elif idg == 0:
            if od == 1:
                v = int(out[outptr[u]])
                weight[u] = 0
                single[v] += 1
                merged_single += 1
            else:
                # Exact tuple equality: only zero-indegree sources can be merged.
                key = tuple(int(x) for x in out[outptr[u]:outptr[u+1]])
                rep = groups.get(key)
                if rep is None:
                    groups[key] = u
                else:
                    weight[u] = 0
                    weight[rep] += 1
                    merged_equal += 1
    sources = np.flatnonzero(weight > 0).astype(np.int32)
    return Plan(outptr,out,inptr,inn,sources,weight,single,sinks,merged_single,merged_equal)

@njit(parallel=True, cache=True)
def _brandes_batch(n, outptr, out, inptr, inn, sources, weight, single,
                  nthreads, dist, sigma, delta, queue, partial, overflow_by_thread):
    # One independent source residue class per prange iteration. Workspaces and
    # score accumulators persist across batches, so progress can be reported.
    ns = sources.shape[0]
    for tid in prange(nthreads):
        d = dist[tid]
        sig = sigma[tid]
        de = delta[tid]
        q = queue[tid]
        score = partial[tid]
        for si in range(tid, ns, nthreads):
            s = sources[si]
            tail = 1
            q[0] = s
            d[s] = 0
            sig[s] = 1.0
            de[s] = 0.0
            head = 0
            while head < tail:
                v = q[head]
                head += 1
                dv = d[v]
                for j in range(outptr[v], outptr[v+1]):
                    w = out[j]
                    if d[w] < 0:
                        d[w] = dv + 1
                        sig[w] = 0.0
                        de[w] = 0.0
                        q[tail] = w
                        tail += 1
                    if d[w] == dv + 1:
                        sig[w] += sig[v]
            factor = float(weight[s] + single[s])
            if single[s] > 0:
                score[s] += float(single[s]) * float(tail - 1)
            for qi in range(tail-1, -1, -1):
                w = q[qi]
                if w != s:
                    sw = sig[w]
                    if not math.isfinite(sw) or sw <= 0.0:
                        overflow_by_thread[tid] = 1
                    else:
                        coeff = (1.0 + de[w]) / sw
                        for z in range(inptr[w], inptr[w+1]):
                            v = inn[z]
                            if d[v] == d[w] - 1:
                                de[v] += sig[v] * coeff
                        score[w] += factor * de[w]
            for qi in range(tail):
                d[q[qi]] = -1


def brandes_exact(n, plan, nthreads, label, batch_per_thread=64):
    """Run every compressed-equivalent source exactly, reporting progress."""
    sources=plan.sources
    ns=len(sources)
    if ns==0:
        return np.zeros(n,dtype=np.float64),0,0.0
    # Approx. 32 bytes per node per worker: dist, sigma, delta, queue, score.
    dist=np.full((nthreads,n),-1,dtype=np.int32)
    sigma=np.zeros((nthreads,n),dtype=np.float64)
    delta=np.zeros((nthreads,n),dtype=np.float64)
    queue=np.empty((nthreads,n),dtype=np.int32)
    partial=np.zeros((nthreads,n),dtype=np.float64)
    overflow=np.zeros(nthreads,dtype=np.uint8)
    batch_size=max(nthreads*batch_per_thread,nthreads)
    t0=time.time(); last=t0; done=0
    for start in range(0,ns,batch_size):
        batch=sources[start:min(start+batch_size,ns)]
        overflow[:] = 0
        _brandes_batch(n,plan.outptr,plan.out,plan.inptr,plan.inn,batch,
                       plan.weight,plan.single,nthreads,dist,sigma,delta,queue,partial,overflow)
        done += len(batch)
        if np.any(overflow):
            raise OverflowError(f'Shortest-path count overflowed float64 during {label}')
        now=time.time()
        if now-last>=5.0 or done==ns:
            print(f'{label}: {done}/{ns} searches ({100.0*done/ns:.2f}%), elapsed {now-t0:.2f} s',flush=True)
            last=now
    total=np.sum(partial,axis=0)
    return total,done,time.time()-t0


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()


def load_graph(path):
    print(f'Reading edge list: {path}', flush=True)
    raw=np.loadtxt(path, dtype=np.int64, comments=('#','%'), usecols=(0,1), ndmin=2)
    rows=int(raw.shape[0])
    if rows == 0: raise ValueError('No edge rows found')
    ids=np.unique(raw.reshape(-1))
    loop_mask=raw[:,0] == raw[:,1]
    loops=int(np.count_nonzero(loop_mask))
    clean=raw[~loop_mask]
    del raw, loop_mask
    unique=np.unique(clean, axis=0)
    duplicates=rows-loops-int(unique.shape[0])
    src=np.searchsorted(ids, unique[:,0]).astype(np.int32)
    dst=np.searchsorted(ids, unique[:,1]).astype(np.int32)
    n=int(ids.size); m=int(src.size)
    outdeg=np.bincount(src, minlength=n).astype(np.int64)
    outptr=np.empty(n+1,dtype=np.int64); outptr[0]=0; np.cumsum(outdeg,out=outptr[1:])
    out=dst.copy()  # unique is lexicographically sorted by source then destination
    order=np.lexsort((src,dst))
    indeg=np.bincount(dst,minlength=n).astype(np.int64)
    inptr=np.empty(n+1,dtype=np.int64); inptr[0]=0; np.cumsum(indeg,out=inptr[1:])
    inn=src[order].copy()
    del unique, clean, order, outdeg, indeg
    print(f'rows={rows} self_loops={loops} duplicates={duplicates} n={n} m={m}', flush=True)
    return ids, src, dst, outptr, out, inptr, inn, rows, loops, duplicates


def induced_graph(src,dst,alive,core_n):
    old=np.flatnonzero(alive).astype(np.int32)
    mapping=np.full(alive.size,-1,dtype=np.int32)
    mapping[old]=np.arange(core_n,dtype=np.int32)
    mask=(alive[src] != 0) & (alive[dst] != 0)
    cs=mapping[src[mask]].astype(np.int32,copy=False)
    cd=mapping[dst[mask]].astype(np.int32,copy=False)
    del mask
    od=np.bincount(cs,minlength=core_n).astype(np.int64)
    op=np.empty(core_n+1,dtype=np.int64); op[0]=0; np.cumsum(od,out=op[1:])
    oo=cd.copy()
    order=np.lexsort((cs,cd))
    ind=np.bincount(cd,minlength=core_n).astype(np.int64)
    ip=np.empty(core_n+1,dtype=np.int64); ip[0]=0; np.cumsum(ind,out=ip[1:])
    ii=cs[order].copy()
    del od, order, ind
    return old,op,oo,ip,ii,cs,cd


def choose_plan(outptr,out,inptr,inn,n):
    p1=make_plan(outptr,out,inptr,inn,n)
    p2=make_plan(inptr,inn,outptr,out,n)
    if len(p2.sources)<len(p1.sources):
        return p2, True
    return p1, False


def rank_order(scores, ids):
    # Scores descending; tie-break by ascending numeric node ID.
    return np.lexsort((ids, -scores))


def spearman_average(a,b):
    from scipy.stats import spearmanr
    return float(spearmanr(a,b).statistic)


def write_csv(path, rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--edges',type=Path,default=None,help='full path to the uncompressed NotreDame edge-list file')
    ap.add_argument('--data',type=Path,default=None,help='folder containing an uncompressed NotreDame edge list; used if --edges is omitted')
    ap.add_argument('--file',type=str,default=None,help='filename inside --data; optional if --edges is supplied')
    ap.add_argument('--threads',type=int,default=24)
    ap.add_argument('--out',type=Path,default=Path('results_notredame_numba'))
    args=ap.parse_args()
    if args.threads<1: ap.error('--threads must be positive')
    if args.edges is not None:
        path=args.edges.expanduser().resolve()
    else:
        if args.data is None: ap.error('Provide --edges FULL_PATH or --data FOLDER')
        data_dir=args.data.resolve()
        if not data_dir.is_dir(): ap.error(f'data folder not found: {data_dir}')
        if args.file:
            name=args.file.split('=',1)[-1]
            path=data_dir/name
        else:
            candidates=[p for p in data_dir.iterdir() if p.is_file() and p.name.casefold() in DATA['web-NotreDame'][2]]
            if len(candidates)!=1: ap.error(f'Expected one NotreDame file in {data_dir}; found {[x.name for x in candidates]}. Use --file filename.txt')
            path=candidates[0]
    if not path.is_file(): ap.error(f'Input file not found: {path}')
    if path.suffix.lower() not in ('.txt','.edges','.edgelist'): ap.error('Please provide an uncompressed text edge list')
    outdir=args.out.resolve()
    if outdir.exists() and any(outdir.iterdir()): ap.error(f'Output folder is not empty: {outdir}; choose a new --out')
    outdir.mkdir(parents=True,exist_ok=True)
    max_threads=int(numba_config.NUMBA_NUM_THREADS)
    if args.threads>max_threads:
        ap.error(f'Numba supports at most {max_threads} threads in this environment. Request --threads {max_threads} or lower.')
    set_num_threads(args.threads)
    print(f'Python={sys.version.split()[0]} NumPy={np.__version__}; Numba threads={args.threads}; visible CPUs={os.cpu_count()}',flush=True)
    print(f'Estimated BC workspaces: about {args.threads*32*DATA["web-NotreDame"][0]/(1024**2):.0f} MiB, plus graph arrays and Python memory.',flush=True)
    # Warm up the Numba kernels on tiny arrays so compilation errors appear before the large run.
    t0=time.time()
    _=peel_exact(2,np.array([0,1,1],np.int64),np.array([1],np.int32),np.array([0,0,1],np.int64),np.array([0],np.int32))
    warm_plan=Plan(np.array([0,1,1],np.int64),np.array([1],np.int32),np.array([0,0,1],np.int64),np.array([0],np.int32),np.array([0],np.int32),np.array([1,1],np.int64),np.array([0,0],np.int64),0,0,0)
    _=brandes_exact(2,warm_plan,args.threads,'JIT warm-up')
    print(f'Numba first-time JIT warm-up: {time.time()-t0:.2f} s (later runs reuse cache)',flush=True)
    ids,src,dst,outptr,out,inptr,inn,rows,loops,dups=load_graph(path)
    n=len(ids); m=len(src)
    h=sha256(path)
    t0=time.time(); alive,rounds,core_n,core_m=peel_exact(n,outptr,out,inptr,inn); peel_s=time.time()-t0
    print(f'core_n={core_n} core_m={core_m} rounds={len(rounds)} filter_s={peel_s:.3f}',flush=True)
    if n==DATA['web-NotreDame'][0] and rows==DATA['web-NotreDame'][1]:
        if (core_n,core_m,len(rounds))!=(93350,1002141,45):
            print('WARNING: cleaned structure differs from the previously recorded NotreDame result; check data version.',flush=True)
    old,hop,ho,hip,hi,cs,cd=induced_graph(src,dst,alive,core_n)
    core_build_s=time.time()-t0-peel_s
    # BC: choose the direction with fewer exact BFS searches.
    t0=time.time(); bc_plan,bc_rev=choose_plan(outptr,out,inptr,inn,n)
    bc,bc_searches,bc_compute_s=brandes_exact(n,bc_plan,args.threads,'BC')
    bc_s=time.time()-t0
    print(f'BC: searches={len(bc_plan.sources)} direction={"reversed" if bc_rev else "original"} elapsed={bc_s:.2f}s',flush=True)
    # EBC on the induced backbone, same exact plan and algorithm.
    t0=time.time(); e_plan,e_rev=choose_plan(hop,ho,hip,hi,core_n)
    ec,ec_searches,ec_compute_s=brandes_exact(core_n,e_plan,args.threads,'EBC')
    ebc_s=time.time()-t0
    print(f'EBC: searches={len(e_plan.sources)} direction={"reversed" if e_rev else "original"} elapsed={ebc_s:.2f}s',flush=True)
    ebc=np.zeros(n,dtype=np.float64); ebc[old]=ec
    if np.any(ebc > bc + 1e-7*np.maximum(1.0,bc)):
        raise RuntimeError('EBC score exceeds BC beyond numerical tolerance')
    bo=rank_order(bc,ids); eo=rank_order(ebc,ids)
    positive_b=int(np.count_nonzero(bc>0)); positive_e=int(np.count_nonzero(ebc>0))
    valid=positive_b>=20 and positive_e>=20
    overlap=float(len(set(bo[:20])&set(eo[:20]))/20) if valid else ''
    rho=spearman_average(bc[old],ec) if core_n>1 else float('nan')
    prefix=outdir/'web-NotreDame_2026'
    # Structural files
    write_csv(Path(str(prefix)+'_structure.csv'),[dict(n=n,m=m,core_n=core_n,core_m=core_m,degree_core_n='',degree_core_m='',rounds=len(rounds),node_removed_fraction=1-core_n/n,edge_removed_fraction=1-core_m/m,filter_s=peel_s,degree_filter_s='',input_rows=rows,self_loops=loops,duplicate_edges=dups,extra_removed_nodes='',extra_removed_edges='')])
    write_csv(Path(str(prefix)+'_rounds.csv'),[dict(round=i+1,removed=int(x)) for i,x in enumerate(rounds)])
    write_csv(Path(str(prefix)+'_searches.csv'),[
        dict(metric='BC',direction='reversed' if bc_rev else 'original',original_sources=n,searches=len(bc_plan.sources),zero_outdegree=bc_plan.sinks,merged_single=bc_plan.merged_single,merged_equal=bc_plan.merged_equal),
        dict(metric='EBC',direction='reversed' if e_rev else 'original',original_sources=core_n,searches=len(e_plan.sources),zero_outdegree=e_plan.sinks,merged_single=e_plan.merged_single,merged_equal=e_plan.merged_equal)])
    write_csv(Path(str(prefix)+'_ranking.csv'),[dict(seed=2026,bc_sources=n,ebc_sources=core_n,bc_s=bc_s,core_build_s=core_build_s,core_bc_s=ebc_s,ebc_total_s=peel_s+core_build_s+ebc_s,timing_ratio=bc_s/(peel_s+core_build_s+ebc_s),top20_overlap=overlap,spearman_backbone=rho,exact_both=1,threads_requested=args.threads)])
    write_csv(Path(str(prefix)+'_top20.csv'),[dict(rank=i+1,BC_node=int(ids[bo[i]]),BC_score=float(bc[bo[i]]),EBC_node=int(ids[eo[i]]),EBC_score=float(ebc[eo[i]])) for i in range(min(20,n))])
    score_path=Path(str(prefix)+'_scores.csv')
    with score_path.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['node','BC','EBC','in_backbone'])
        for i in range(n): w.writerow([int(ids[i]),format(float(bc[i]),'.17g'),format(float(ebc[i]),'.17g'),int(alive[i])])
    # Environment metadata for the existing analyzer.
    meta={'platform':platform.platform(),'python':sys.version,'engine':'Numba/LLVM JIT; no C++ compiler','numba_version':__import__('numba').__version__,'numpy_version':np.__version__,'threads':args.threads,'sources':'all exact, compressed only by proven source equivalences','save_scores':True,'datasets':{'web-NotreDame':{'file':str(path),'bytes':path.stat().st_size,'sha256':h,'official_n':n,'official_m':rows,'skip_header':False}},'completed_runs':[{'dataset':'web-NotreDame','seed':2026}]}
    (outdir/'environment.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    # Aggregate filenames expected by the previous analysis scripts.
    for suffix in ('structure','rounds','ranking','top20','searches'):
        pth=Path(str(prefix)+f'_{suffix}.csv')
        if pth.exists():
            import shutil
            shutil.copyfile(pth,outdir/f'all_{suffix}.csv')
    print(f'BC time={bc_s:.2f}s; EBC time={ebc_s:.2f}s; EBC total incl. pruning/build={peel_s+core_build_s+ebc_s:.2f}s',flush=True)
    print(f'Saved exact per-node scores: {score_path}',flush=True)
    print(f'Results: {outdir}',flush=True)

if __name__=='__main__':
    main()
