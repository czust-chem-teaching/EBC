"""Reproduce in-degree/out-degree/total-degree gateway recall for selected exact designs."""
import csv, random, statistics
from pathlib import Path
from simulate import base as base_small, augment as augment_small, REGIMES as SMALL_REGIMES, R as R_SMALL
from scale_study import base as base_scale, augment as augment_scale, REGIMES as SCALE_REGIMES

rows=[]
# Initial 48-vertex design at the largest attachment budget (240 vertices).
for seed in range(30):
    for regime in SMALL_REGIMES:
        g,hubs=base_small(seed,regime=='bypass')
        g=augment_small(g,hubs,seed,regime,192)
        rng=random.Random(30000+seed); tie={v:rng.random() for v in g}
        for method,scores in [('in_degree',dict(g.in_degree())),('out_degree',dict(g.out_degree())),('total_degree',dict(g.degree()))]:
            chosen=sorted(scores,key=lambda v:(-scores[v],tie[v]))[:4]
            rows.append(dict(study='initial_p192',seed=seed,regime=regime,method=method,recall=len(R_SMALL.intersection(chosen))/4))
# 2,000-vertex main scale design.
for seed in range(30):
    for regime in SCALE_REGIMES:
        g,hubs,R=base_scale(400,seed,3.,int(regime=='bypass'))
        g=augment_scale(g,hubs,seed,regime,1600)
        rng=random.Random(440000+seed); tie={v:rng.random() for v in g}
        for method,scores in [('in_degree',dict(g.in_degree())),('out_degree',dict(g.out_degree())),('total_degree',dict(g.degree()))]:
            chosen=sorted(scores,key=lambda v:(-scores[v],tie[v]))[:4]
            rows.append(dict(study='scale_n2000',seed=seed,regime=regime,method=method,recall=len(R.intersection(chosen))/4))
out=Path(__file__).resolve().parent/'overlapping_cycle_results'
out.mkdir(exist_ok=True)
with (out/'directional_degree_raw.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=[]
for study in ('initial_p192','scale_n2000'):
    for regime in (SMALL_REGIMES if study=='initial_p192' else SCALE_REGIMES):
        rr=[x for x in rows if x['study']==study and x['regime']==regime]
        summary.append(dict(study=study,regime=regime,replicates=30,**{m:statistics.mean(x['recall'] for x in rr if x['method']==m) for m in ('in_degree','out_degree','total_degree')}))
with (out/'directional_degree_summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
for x in summary: print(x)
