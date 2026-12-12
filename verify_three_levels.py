#!/usr/bin/env python3
"""Regenerate Table 5 and SI Tables S6-S10 from a fresh NotreDame run.
Only manuscript reference cells are embedded, not archived results.
Timing values are regenerated, never compared for equality.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

METHODS=['BC','Core_BC','EBC']
KS=[1,5,10,20,50,100]
PAIRS=[(0,1),(0,2),(1,2)]

def verify(results, out):
    results,out=Path(results),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(results/'three_level_scores.csv',float_precision='round_trip')
    summary=pd.read_csv(results/'three_level_summary.csv').set_index('method').loc[METHODS]
    audit=json.loads((results/'audit.json').read_text())
    scc=pd.read_csv(results/'scc_removal.csv')
    ids=df.node.to_numpy(); n=len(ids); scores=df[METHODS].to_numpy()
    b,c,e=scores.T
    core=df.in_degree_core.to_numpy()==1; backbone=df.in_backbone.to_numpy()==1
    masks=[np.ones(n,bool),core,backbone]
    checks=[]
    def check(name,ok,detail=''):
        checks.append(dict(check=name,passed=bool(ok),detail=str(detail)))
    def close(name,actual,expected,atol=1e-8,rtol=0):
        check(name,np.allclose(actual,expected,atol=atol,rtol=rtol),str(np.asarray(actual)))
    def emit(name,rows,columns):
        pd.DataFrame(rows,columns=columns).to_csv(out/name,index=False)
    check('input SHA-256',audit['input_sha256']=='091551c5d927ec63bff1fd453c0a5e781dca660e1f10b204bdb1689af35bef11')
    check('all-source fresh run and SCC completed',audit['mode']=='compute_all' and audit['scc_completed'])
    check('cleaning and deletion rounds',[audit[k] for k in ['input_rows','self_loops','duplicate_edges','backbone_rounds']]==[1497134,27455,0,45])
    check('unique vertex IDs and finite nonnegative scores',n==325729 and len(np.unique(ids))==n and np.isfinite(scores).all() and (scores>=0).all())
    check('nested vertex flags',np.isin(df.in_degree_core,[0,1]).all() and np.isin(df.in_backbone,[0,1]).all() and np.all(~backbone|core))
    check('score nesting and zero extension',np.all(c<=b+1e-9*np.maximum(1,b)) and np.all(e<=c+1e-9*np.maximum(1,c)) and np.all(c[~core]==0) and np.all(e[~backbone]==0) and np.all(e[backbone]>0))
    orders=[np.lexsort((ids,-x)) for x in scores.T]; ranks=np.empty_like(scores,dtype=np.int64)
    for j,o in enumerate(orders):ranks[o,j]=np.arange(1,n+1)
    check('recomputed ranks match saved ranks',np.array_equal(ranks,df[[m+'_rank' for m in METHODS]].to_numpy()))
    check('BC top 100 in backbone',backbone[orders[0][:100]].all())
    ns=[int(m.sum()) for m in masks]; ms=summary.m.astype(int).tolist(); pos=[int((scores[m,j]>0).sum()) for j,m in enumerate(masks)]; zeros=[a-b for a,b in zip(ns,pos)]; totals=scores.sum(axis=0); shares=100*totals/totals[0]
    close('vertex counts',ns,[325729,124867,93350]);close('edge counts (from structural output)',ms,[1469679,1157129,1002141]);close('positive counts',pos,[119840,100609,93350]);close('zero counts',zeros,[205889,24258,0])
    close('summary vertex count consistency',summary.n,ns);close('summary positive count consistency',summary.positive_nodes,pos);close('summary score totals',summary.total_score,totals,atol=1e-3,rtol=1e-12)
    close('aggregate BC retained (%)',np.round(shares,2),[100,38.11,18.94])
    rho=np.array([[float(spearmanr(scores[m,i],scores[m,j]).statistic) for i,j in PAIRS] for m in masks]); hits=np.array([[len(np.intersect1d(orders[i][:k],orders[j][:k])) for i,j in PAIRS] for k in KS]); overlaps=100*hits/np.array(KS)[:,None]
    close('Table S8 Spearman',np.round(rho,4),[[.8650,.8148,.9446],[.8043,.6771,.8627],[.8877,.8490,.9641]])
    close('Table S8 overlap (%)',overlaps,[[100,100,100],[80,80,100],[80,80,90],[90,90,95],[58,50,86],[69,67,91]])
    check('top-K cutoff scores untied',all(scores[o[k-1],j]>scores[o[k],j] for j,o in enumerate(orders) for k in KS))
    emit('Table_S8.csv',[[label,*np.round(x,4)] for label,x in zip(['Spearman_all','Spearman_degree_core','Spearman_backbone'],rho)]+[[f'Top_{k}_percent',*x] for k,x in zip(KS,overlaps)],['statistic','BC_vs_Core_BC','BC_vs_EBC','Core_BC_vs_EBC'])
    t=audit['timing']; peel=[0,t['degree_peel_s'],t['backbone_peel_s']]; build=[0,t['Core_BC']['build_s'],t['EBC']['build_s']]; scoring=[t[m]['planning_and_scoring_s'] for m in METHODS]; times=np.array(peel)+build+scoring; searches=[t[m]['searches'] for m in METHODS]
    close('Table S10 search counts',searches,[136934,124867,93350]);check('timing values finite/nonnegative',np.isfinite(times).all() and np.all(times>=0))
    emit('Table5.csv',[[label,*row] for label,row in [('Vertices',ns),('Edges',ms),('Zero-BC vertices',zeros),('Total BC retained (%)',np.round(shares,2)),('Spearman with BC',np.round([1,rho[2,0],rho[2,1]],3)),('Top-50 overlap with BC (%)',[100,overlaps[4,0],overlaps[4,1]]),('Computation time (s)',np.round(times,2))]],['statistic',*METHODS])
    emit('Table_S10.csv',[[label,*row] for label,row in [('Actual BFS searches',searches),('Structural peeling',peel),('Induced-graph construction',build),('Source planning and scoring',scoring),('Total',times)]],['statistic',*METHODS])
    nodes=[146,1270,76011,250132,1963,10334,32833,32840]; index={v:i for i,v in enumerate(ids)}; rows6=[]
    for node in nodes:
        i=index[node]; rows6.append([node,*ranks[i],round(100*e[i]/b[i],2),round(100*e[i]/c[i],2)])
    close('Table S6',np.array(rows6),[[146,29,27,116,8.35,21.04],[1270,41,39,135,7.84,22.15],[76011,18,56,61,10.58,54.25],[250132,15,52,40,12.32,69.79],[1963,19,9,8,65.09,65.65],[10334,20,10,9,65.48,65.66],[32833,156,63,46,70.73,70.80],[32840,152,62,47,69.66,69.72]])
    emit('Table_S6.csv',rows6,['node','BC_rank','Core_BC_rank','EBC_rank','100_EBC_over_BC','100_EBC_over_Core_BC'])
    rows7=[]; loss=[]; same=True
    for k in KS[:-1]:
        r=[]
        for pop in ['all','degree_core','backbone']:
            for method in METHODS:
                rows=scc[(scc.k==k)&(scc.population==pop)&(scc.method==method)]; assert len(rows)==1,(k,pop,method)
                x=rows.iloc[0]; a=int(x.baseline_pairs_surviving); z=int(x.after_pairs); frac=(a-z)/a; loss.append(a>0 and 0<=z<=a and int(x.loss_pairs)==a-z and abs(frac-x.loss_fraction)<1e-12); r.append(round(100*frac,2))
        same &= r[:3]==r[3:6]
        for method in METHODS:
            a=scc[(scc.k==k)&(scc.population=='all')&(scc.method==method)].iloc[0]
            c0=scc[(scc.k==k)&(scc.population=='degree_core')&(scc.method==method)].iloc[0]
            same &= all(a[col]==c0[col] for col in ['baseline_pairs_surviving','after_pairs','loss_pairs'])
        rows7.append([k,*r[:3],*r[6:]])
    check('SCC count arithmetic',all(loss));check('core and original SCC endpoint loss agree',same)
    close('Table S7',rows7,[[1,17.19,17.19,17.19,16.24,16.24,16.24],[5,28.74,25.55,25.55,26.72,23.92,23.92],[10,39.91,33.10,44.22,41.66,34.92,49.79],[20,54.59,51.47,51.51,60.40,56.52,56.56],[50,62.47,63.27,56.65,63.88,64.70,62.12]])
    emit('Table_S7.csv',rows7,['K',*[p+'_'+m for p in ['all','backbone'] for m in METHODS]])
    groups=[~core,core&~backbone,backbone]; group_scores=np.array([scores[m].sum(axis=0) for m in groups]); counts=[int(m.sum()) for m in groups]
    close('Table S9 group sizes',counts,[200862,31517,93350]); close('Table S9 group betweenness (billions)',np.round(group_scores/1e9,3),[[3.469,0,0],[8.025,1.240,0],[171.324,68.425,34.627]]);close('Table S9 total betweenness (billions)',np.round(totals/1e9,3),[182.817,69.664,34.627]);close('core-only positive vertices',[(c[groups[1]]>0).sum()],[7259]);
    add=totals[1]-totals[2]; extra=100*add/totals[1]; surviving=100*(group_scores[2,1]-group_scores[2,2])/add
    close('additional core mass reduction and surviving share (%)',np.round([extra,surviving],2),[50.29,96.46]);close('three-part original shares (%)',np.round(100*np.array([totals[0]-totals[1],add,totals[2]])/totals[0],2),[61.89,19.17,18.94]);
    emit('Table_S9.csv',[[label,ct,*np.round(sc/1e9,3)] for label,ct,sc in zip(['outside_degree_core','core_only','backbone','total'],counts+[n],list(group_scores)+[totals])],['group','n',*METHODS])
    ratio=e[backbone]/c[backbone]; qs=np.percentile(ratio,[5,25,50,75,95]); low=[int((ratio<x-1e-12).sum()) for x in [.10,.25,.50,.75,.90]]
    close('retained ratio percentiles',np.round(qs,4),[.1020,.6528,.7083,1,1]);close('retained ratio counts',low,[4633,7877,16049,55776,61392]);
    (out/'NotreDame_three_level_summary.json').write_text(json.dumps(dict(extra_removed_core_percent=extra,surviving_vertex_share_percent=surviving,ratio_percentiles=qs.tolist(),ratio_threshold_counts=low,ratio_max=float(ratio.max()),time_seconds=times.tolist(),threads=audit['threads']),indent=2)+'\n')
    report=dict(passed=sum(x['passed'] for x in checks),failed=sum(not x['passed'] for x in checks),checks=checks,scope='Arithmetic and displayed non-timing cells from generated outputs; no raw-graph recomputation. Times regenerated, not equality-tested.')
    (out/'verification_three_levels.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):p.error('choose a new or empty output directory')
    r=verify(a.results,a.out);print('Checks passed:',r['passed'],'failed:',r['failed']);
    if r['failed']:
        print('\n'.join(x['check']+': '+x['detail'] for x in r['checks'] if not x['passed']));raise SystemExit(1)
if __name__=='__main__':main()
