"""Create the scale table and a combined supplementary summary from completed runs."""
import csv
from pathlib import Path
import statistics as st
from collections import defaultdict
root=Path(__file__).resolve().parent;p=root/'scale_results'
def read(f):
    with f.open(newline='') as x:return list(csv.DictReader(x))
a=read(p/'scale_summary.csv')+read(p/'controls_summary.csv')
with (p/'combined_summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
main={(r['regime'],int(r['n'])):r for r in a if r['study']=='scale'}
labels={'concentrated':'Four local hubs','diffuse':'Diffuse','bypass':'Bypass','feedback':'Feedback','localized':'Single local hub'}
rows=[]
for k,label in labels.items():
    v=[main[k,n] for n in (500,1000,2000)]
    cells=[f"{float(r['BC_recall_mean']):.3f}/{float(r['EBC_recall_mean']):.3f}" for r in v]+[f"{float(r['speed_ratio_median']):.2f}" for r in v]
    rows.append(' & '.join([label]+cells)+r' \\')
(root/'scale_table.tex').write_text('\n'.join(rows)+'\n')
t=read(p/'timing_audit.csv');by=defaultdict(list)
for r in t:by[(r['n'],r['regime'],r['seed'])].append(float(r['speed_ratio']))
b=defaultdict(list)
for (n,r,s),vals in by.items():b[n,r].append(st.median(vals))
with (p/'timing_summary.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['n','regime','seed_count','repetitions_per_seed','median_of_seed_median_ratios']);w.writerows((n,r,len(v),3,st.median(v)) for (n,r),v in sorted(b.items()))
