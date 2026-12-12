"""Regenerate manuscript tables from user-generated output and compare manuscript and Supporting Information non-timing cells.
No historical run outputs required. This script does not itself rerun experiments.
"""
from pathlib import Path
import json, argparse, csv, statistics as st
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t
ROOT=Path(__file__).resolve().parent
OUT=None
# Manuscript/SI non-timing reference assertions, not archived experiment outputs.
EXPECTED={'sim': [['Four local hubs', '1.000', '1.000', '0.000', '0.000', '0.000', '0.000', '0.000'],
         ['Diffuse', '1.000', '1.000', '0.183', '0.158', '0.167', '0.225', '0.000'],
         ['Bypass', '0.833', '1.000', '0.000', '0.000', '0.000', '0.000', '0.035'],
         ['Feedback', '1.000', '1.000', '0.000', '0.000', '0.000', '0.000', '0.000'],
         ['Single local hub', '0.700', '1.000', '0.158', '0.175', '0.200', '0.117', '0.022']],
 'fun': [['Four local hubs', '1.000', '1.000'],
         ['Diffuse', '1.000', '1.000'],
         ['Bypass', '0.347', '0.233'],
         ['Feedback', '1.000', '1.000'],
         ['Single local hub', '0.981', '1.000']],
 'scale': [['Four local hubs', '1.000/1.000', '1.000/1.000', '1.000/1.000'],
           ['Diffuse', '1.000/1.000', '1.000/1.000', '1.000/1.000'],
           ['Bypass', '0.975/1.000', '0.992/1.000', '1.000/1.000'],
           ['Feedback', '1.000/1.000', '1.000/1.000', '1.000/1.000'],
           ['Single local hub', '0.742/1.000', '0.742/1.000', '0.742/1.000']],
 'real': [['ego-Twitter', '81,306', '1,768,135', '58,734', '1,637,634', '27.8', '13.3'],
          ['ego-Gplus', '107,614', '13,673,453', '64,164', '9,136,894', '40.4', '5.4'],
          ['web-Stanford', '281,903', '2,312,497', '140,766', '1,147,923', '50.1', '41.3'],
          ['web-NotreDame', '325,729', '1,469,679', '93,350', '1,002,141', '71.3', '9.7'],
          ['web-Google', '875,713', '5,105,039', '287,022', '2,105,421', '67.2', '27.1'],
          ['soc-Pokec', '1,632,803', '30,622,564', '1,259,177', '29,071,133', '22.9', '3.1'],
          ['wiki-Talk', '2,394,385', '5,021,410', '88,248', '1,424,103', '96.3', '1.0'],
          ['soc-LiveJournal1', '4,847,571', '68,475,391', '2,981,565', '62,834,109', '38.5', '19.0']],
 'ndrank': [['1', '1/1 (100)', '17.19', '17.19'],
            ['5', '4/5 (80)', '28.74', '25.55'],
            ['10', '8/10 (80)', '39.91', '44.22'],
            ['20', '18/20 (90)', '54.59', '51.51'],
            ['50', '25/50 (50)', '62.47', '56.65'],
            ['100', '67/100 (67)', '--', '--']],
 'S1': [['Four local hubs', '1.000', '1.000', '0.000', '0.000', '[0.000, 0.000]'],
        ['Diffuse', '1.000', '1.000', '0.000', '0.000', '[0.000, 0.000]'],
        ['Bypass', '0.833', '1.000', '0.167', '0.035', '[0.096, 0.237]'],
        ['Feedback', '1.000', '1.000', '0.000', '0.000', '[0.000, 0.000]'],
        ['Single local hub', '0.700', '1.000', '0.300', '0.022', '[0.255, 0.345]']],
 'S2a': [['All three', 'Four local hubs', '1.000', '1.000', '0.000', '0.000', '[0.000, 0.000]'],
         ['All three', 'Diffuse', '1.000', '1.000', '0.000', '0.000', '[0.000, 0.000]'],
         ['500', 'Bypass', '0.975', '1.000', '0.025', '0.014', '[-0.003, 0.053]'],
         ['1,000', 'Bypass', '0.992', '1.000', '0.008', '0.008', '[-0.009, 0.025]'],
         ['2,000', 'Bypass', '1.000', '1.000', '0.000', '0.000', '[0.000, 0.000]'],
         ['All three', 'Feedback', '1.000', '1.000', '0.000', '0.000', '[0.000, 0.000]'],
         ['All three', 'Single local hub', '0.742', '1.000', '0.258', '0.008', '[0.241, 0.275]']],
 'S2b': [['Bypass', '200', '200', '3', '1', '1.000', '1.000', '0.000', '0.000', '[0.000, 0.000]'],
         ['Bypass', '200', '800', '1.5', '1', '0.942', '0.992', '0.050', '0.022', '[0.005, 0.095]'],
         ['Bypass', '200', '800', '3', '1', '0.975', '1.000', '0.025', '0.014', '[-0.003, 0.053]'],
         ['Bypass', '200', '800', '3', '3', '0.600', '1.000', '0.400', '0.061', '[0.276, 0.524]'],
         ['Bypass', '200', '800', '6', '1', '0.992', '1.000', '0.008', '0.008', '[-0.009, 0.025]'],
         ['Bypass', '500', '500', '3', '1', '1.000', '1.000', '0.000', '0.000', '[0.000, 0.000]'],
         ['Single hub', '200', '200', '3', '0', '0.750', '1.000', '0.250', '0.000', '[0.250, 0.250]'],
         ['Single hub', '200', '800', '1.5', '0', '0.742', '1.000', '0.258', '0.008', '[0.241, 0.275]'],
         ['Single hub', '200', '800', '3', '0', '0.742', '1.000', '0.258', '0.008', '[0.241, 0.275]'],
         ['Single hub', '200', '800', '6', '0', '0.750', '1.000', '0.250', '0.000', '[0.250, 0.250]'],
         ['Single hub', '500', '500', '3', '0', '0.750', '1.000', '0.250', '0.000', '[0.250, 0.250]']],
 'S3': [['0', '0.667', '0.675', '0.008', '0.008', '[-0.009, 0.025]'],
        ['48', '0.500', '0.675', '0.175', '0.027', '[0.119, 0.231]'],
        ['96', '0.500', '0.675', '0.175', '0.027', '[0.119, 0.231]'],
        ['192', '0.442', '0.675', '0.233', '0.032', '[0.169, 0.298]']],
 'S4': [['Four local hubs', '0.000', '0.000', '0.000', '0.000', '0.000', '0.000'],
        ['Diffuse', '0.183', '0.158', '0.167', '0.033', '0.025', '0.033'],
        ['Bypass', '0.000', '0.000', '0.000', '0.000', '0.000', '0.000'],
        ['Feedback', '0.000', '0.000', '0.000', '0.000', '0.000', '0.000'],
        ['Single local hub', '0.158', '0.175', '0.200', '0.025', '0.050', '0.042']],
 'S5': [['ego-Twitter', '2,420,766', '22', '652,609', '69,568', '1,696,348', '6', '1.49'],
        ['ego-Gplus', '30,494,866', '0', '16,821,413', '70,027', '9,185,938', '4', '2.51'],
        ['web-Stanford', '2,312,497', '0', '0', '257,098', '2,125,375', '538', '4.03'],
        ['web-NotreDame', '1,497,134', '27,455', '0', '124,867', '1,157,129', '45', '5.12'],
        ['web-Google', '5,105,039', '0', '0', '524,307', '3,909,886', '20', '7.40'],
        ['soc-Pokec', '30,622,564', '0', '0', '1,309,287', '29,208,867', '7', '1.37'],
        ['wiki-Talk', '5,021,410', '0', '0', '113,128', '1,481,088', '5', '95.67'],
        ['soc-LiveJournal1', '68,993,773', '518,382', '0', '3,900,897', '65,755,365', '8', '1.77']],
 'S6': [['76011', '18', '61', '10.58', '89.42'],
        ['250132', '15', '40', '12.32', '87.68'],
        ['1963', '19', '8', '65.09', '34.91'],
        ['10334', '20', '9', '65.48', '34.52']],
 'S7': [['1', '16.24', '16.24'],
        ['5', '26.72', '23.92'],
        ['10', '41.66', '49.79'],
        ['20', '60.40', '56.56'],
        ['50', '63.88', '62.12']]}
LABELS={'concentrated':'Four local hubs','diffuse':'Diffuse','bypass':'Bypass','feedback':'Feedback','localized':'Single local hub'}

def read(p):return pd.read_csv(p)
def fmt(v,d):return f'{v:.{d}f}'
def count(v):return f'{int(v):,}'
def interval(g):
    d=g.EBC_recall-g.BC_recall; n=len(d); se=d.std(ddof=1)/np.sqrt(n); mu=d.mean(); q=t.ppf(.975,n-1)*se
    return dict(replicates=n,BC_recall=g.BC_recall.mean(),EBC_recall=g.EBC_recall.mean(),difference=mu,MCSE=se,CI_lower=mu-q,CI_upper=mu+q)
def interval_cells(ci):
    return [fmt(ci[k],3) for k in ('BC_recall','EBC_recall','difference','MCSE')] + [f"[{fmt(ci['CI_lower'],3)}, {fmt(ci['CI_upper'],3)}]"]
CI_HEADER=['BC_recall','EBC_recall','difference','MCSE','95_percent_interval']
def emit(name,header,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
def main():
    global OUT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--simulations',type=Path,help='output of run_simulations.py')
    p.add_argument('--structure',type=Path,help='output of structure/run_local.py')
    p.add_argument('--notredame',type=Path,help='output of notredame/run_local.py')
    p.add_argument('--analysis',type=Path,help='legacy output of analyze_notredame.py')
    p.add_argument('--three-level',type=Path,help='output of compare_three_levels.py (current Table 5 and S6-S10)')
    p.add_argument('--out',type=Path,required=True,help='new or empty directory for regenerated tables and report')
    args=p.parse_args()
    if bool(args.notredame)!=bool(args.analysis):p.error('--notredame and --analysis must be used together')
    if args.notredame and args.three_level:p.error('use separate output directories for current and legacy NotreDame tables')
    if not (args.simulations or args.structure or args.notredame or args.three_level):p.error('provide at least one input group')
    OUT=args.out.resolve()
    if OUT.exists() and any(OUT.iterdir()):p.error('choose a new or empty output directory')
    OUT.mkdir(parents=True,exist_ok=True)
    checks=[]; mismatch=[]
    def check(name,ok,detail=''):
        checks.append(dict(check=name,passed=bool(ok),detail=str(detail)))
        if not ok:mismatch.append(name)
    def table(label,name,header,rows):
        emit(name,header,rows)
        actual=rows
        if label=='fun':actual=[r[:-1] for r in rows]
        if label=='scale':actual=[r[:4] for r in rows]
        check(name,actual==EXPECTED[label],f'{len(rows)} rows; non-timing cells compared with manuscript/SI reference values')
        if actual!=EXPECTED[label]:print('TABLE DIFF',name,[(a,b) for a,b in zip(actual,EXPECTED[label]) if a!=b])
    if args.simulations:
        S=args.simulations
        initial=read(S/'results/simulation.csv');scale=read(S/'scale_results/scale_raw.csv');controls=read(S/'scale_results/controls_raw.csv');overlap=read(S/'overlapping_cycle_results/overlapping_cycle_raw.csv');degree=read(S/'overlapping_cycle_results/directional_degree_raw.csv');timing=read(S/'scale_results/timing_audit.csv')
        for name,df,n in [('initial',initial,600),('scale and 7 sensitivity cells',scale,660),('4 matched sensitivity cells',controls,120),('overlapping cycles',overlap,120),('directional degree',degree,900),('repeated timing settings',timing,225)]:
            check(name,len(df)==n,f'{len(df)} rows')
        j=json.loads((S/'verification/verification.json').read_text());check('exhaustive 4096 graphs',j['graphs']==4096 and all(x=='pass' for k,x in j.items() if k not in ('graphs','vertices_per_graph')),j)
        one=initial[initial.added==192]; rows1=[]; rows2=[]; s1=[]
        for reg,label in LABELS.items():
            g=one[one.regime==reg];d=degree[(degree.study=='initial_p192')&(degree.regime==reg)].groupby('method').recall.mean();ci=interval(g);s1.append(dict(regime=reg,**ci));
            rows1.append([label]+[fmt(v,3) for v in [g.BC_recall.mean(),g.EBC_recall.mean(),d.in_degree,d.out_degree,g.degree_recall.mean(),g.PageRank_recall.mean(),ci['MCSE']]])
            check('degree baseline '+reg,abs(d.total_degree-g.degree_recall.mean())<1e-12)
            rows2.append([label,fmt(g.BC_crossloss.mean(),3),fmt(g.EBC_crossloss.mean(),3),fmt(g.speed_ratio.median(),2)])
        table('sim','Table1.csv',['regime','BC','EBC','in_degree','out_degree','total_degree','PageRank','MCSE'],rows1)
        table('fun','Table2.csv',['regime','BC_loss','EBC_loss','BC_EBC_time_ratio'],rows2)
        table('S1','Table_S1.csv',['regime']+CI_HEADER,[[LABELS[x['regime']]]+interval_cells(x) for x in s1])
        main=scale[scale.study=='scale'];rows3=[];s2a=[]
        for reg,label in LABELS.items():
            rec=[];times=[]
            for n in (500,1000,2000):
                g=main[(main.regime==reg)&(main.n==n)];ci=interval(g);rec.append(fmt(ci['BC_recall'],3)+'/'+fmt(ci['EBC_recall'],3));times.append(fmt(g.speed_ratio.median(),2));s2a.append(dict(n=n,regime=reg,**ci))
            rows3.append([label]+rec+times)
        table('scale','Table3.csv',['regime','recall_500','recall_1000','recall_2000','time_ratio_500','time_ratio_1000','time_ratio_2000'],rows3)
        s2rows=[]
        for reg,label in LABELS.items():
            group=[x for x in s2a if x['regime']==reg]
            cells=[interval_cells(x) for x in group]
            if all(c==cells[0] for c in cells):
                s2rows.append(['All three',label]+cells[0])
            else:
                s2rows.extend([[count(x['n']),label]+c for x,c in zip(group,cells)])
        table('S2a','Table_S2a.csv',['final_n','regime']+CI_HEADER,s2rows)
        pd.DataFrame(s2a).to_csv(OUT/'Scale_intervals_unrounded.csv',index=False)
        sens=pd.concat([scale[scale.study=='sensitivity'],controls]);s2b=[]
        for key,g in sens.groupby(['regime','base_n','added','degree','bypass']):s2b.append(dict(zip(['regime','base_n','added','degree','bypass'],key),**interval(g)))
        check('11 sensitivity cells',len(s2b)==11 and all(x['replicates']==30 for x in s2b))
        table('S2b','Table_S2b.csv',['regime','n0','p','d','b']+CI_HEADER,[[('Single hub' if x['regime']=='localized' else LABELS[x['regime']]),str(int(x['base_n'])),str(int(x['added'])),f"{x['degree']:g}",str(int(x['bypass']))]+interval_cells(x) for x in s2b])
        table('S3','Table_S3.csv',['p']+CI_HEADER,[[str(p)]+interval_cells(interval(g)) for p,g in overlap.groupby('added')])
        check('overlapping-cycle retention and invariance',(overlap.gateways_retained==4).all() and (overlap.EBC_max_abs_shift==0).all())
        dg=degree.groupby(['study','regime','method']).recall.mean()
        studies=['initial_p192','scale_n2000']
        table('S4','Table_S4.csv',['regime']+[f'{study}_{method}' for study in studies for method in ('in_degree','out_degree','total_degree')],[[label]+[fmt(dg.loc[study,reg,method],3) for study in studies for method in ('in_degree','out_degree','total_degree')] for reg,label in LABELS.items()])
        timing.groupby(['n','regime','seed']).speed_ratio.median().groupby(['n','regime']).median().rename('median_of_seed_medians').to_csv(OUT/'Timing_audit.csv')
        # Figure 1 plotted means and t intervals (from newly generated 30-seed records).
        frows=[]
        for (reg,p),g in initial.groupby(['regime','added']):
            for metric in ('BC_profile_shift','EBC_profile_shift','BC_recall','EBC_recall'):
                v=g[metric];m=v.mean();q=t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v));frows.append(dict(regime=reg,added=p,metric=metric,mean=m,lower=m-q,upper=m+q))
        pd.DataFrame(frows).to_csv(OUT/'Figure1_data.csv',index=False)
    if args.structure:
        # Structure: arithmetic audit of newly generated C++ outputs.
        structure=read(args.structure/'all_structure.csv'); rounds=read(args.structure/'all_rounds.csv'); rows4=[];rowsS5=[]
        for v in structure.itertuples():
            rr=rounds[rounds.dataset==v.dataset];check('structure '+v.dataset,len(rr)==v.rounds and rr.removed.sum()==v.n-v.core_n and v.input_rows-v.self_loops-v.duplicate_edges==v.m and v.core_n<=v.degree_core_n<=v.n)
            rows4.append([v.dataset,*[count(a) for a in (v.n,v.m,v.core_n,v.core_m)],fmt(100*(1-v.core_n/v.n),1),fmt(100*(v.degree_core_n-v.core_n)/v.n,1)])
            rowsS5.append([v.dataset,*[count(a) for a in (v.input_rows,v.self_loops,v.duplicate_edges,v.degree_core_n,v.degree_core_m,v.rounds)],fmt(v.n*v.m/(v.core_n*v.core_m),2)])
        table('real','Table4.csv',['network','n','m','n_star','m_star','r_percent','delta_r_percentage_points'],rows4)
        table('S5','Table_S5.csv',['network','input_rows','loops','duplicates','c','m_c','L','W'],rowsS5)
    if args.notredame:
        # Independent rank and contribution arithmetic from stored exact node-level output.
        nd=read(args.notredame/'web-NotreDame_2026_scores.csv'); b=nd.BC.to_numpy();e=nd.EBC.to_numpy();ids=nd.node.to_numpy();core=nd.in_backbone.to_numpy().astype(bool);n=len(nd)
        check('ND node scores valid',n==325729 and len(np.unique(ids))==n and np.isfinite(b).all() and np.isfinite(e).all() and (b>=0).all() and (e>=0).all() and (e<=b+1e-7*np.maximum(1,b)).all() and (e[~core]==0).all() and (e[core]>0).all())
        bo=np.lexsort((ids,-b));eo=np.lexsort((ids,-e));br=np.empty(n,int);er=np.empty(n,int);br[bo]=np.arange(1,n+1);er[eo]=np.arange(1,n+1)
        check('ND counts',int(core.sum())==93350 and (b>0).sum()==119840 and ((b>0)&~core).sum()==26490)
        rho=float(spearmanr(b[core],e[core]).statistic);share=float(e.sum()/b.sum());median=float(np.median(e[core]/b[core]));check('ND contribution and correlation',fmt(100*share,2)=='18.94' and fmt(100*(1-share),2)=='81.06' and fmt(rho,3)=='0.849' and fmt(median,3)=='0.655')
        scc=read(args.analysis/'scc_removal.csv');rows5=[]
        for k in (1,5,10,20,50,100):
            hits=len(set(bo[:k])&set(eo[:k]));loss=[]
            for method,order in [('BC',bo),('EBC',eo)]:
                if k==100:loss.append('--');continue
                row=scc[(scc.population=='all')&(scc.k==k)&(scc.method==method)].iloc[0];frac=(row.baseline_pairs_surviving_endpoints-row.after_pairs)/row.baseline_pairs_surviving_endpoints
                check(f'SCC saved counts {method} K={k}',abs(frac-row.loss_fraction_surviving)<1e-12 and set(map(int,str(row.removed_nodes).split(';')))==set(ids[order[:k]]))
                loss.append(fmt(100*frac,2))
            rows5.append([str(k),f'{hits}/{k} ({100*hits//k})']+loss)
        table('ndrank','Table5.csv',['K','overlap','BC_loss_percent','EBC_loss_percent'],rows5)
        rows6=[]
        for node in (76011,250132,1963,10334):
            i=np.flatnonzero(ids==node)[0];r=e[i]/b[i];rows6.append([str(node),str(br[i]),str(er[i]),fmt(100*r,2),fmt(100*(1-r),2)])
        table('S6','Table_S6.csv',['node','BC_rank','EBC_rank','backbone_share_percent','outside_share_percent'],rows6)
        rowsS7=[]
        for k in (1,5,10,20,50):
            losses=[]
            for method,order in [('BC',bo),('EBC',eo)]:
                row=scc[(scc.population=='backbone')&(scc.k==k)&(scc.method==method)].iloc[0]
                frac=(row.baseline_pairs_surviving_endpoints-row.after_pairs)/row.baseline_pairs_surviving_endpoints
                check(f'SCC backbone counts {method} K={k}',abs(frac-row.loss_fraction_surviving)<1e-12 and row.loss_excluding_removed_endpoints==row.baseline_pairs_surviving_endpoints-row.after_pairs and set(map(int,str(row.removed_nodes).split(';')))==set(ids[order[:k]]))
                losses.append(fmt(100*frac,2))
            rowsS7.append([str(k)]+losses)
        table('S7','Table_S7.csv',['K','BC_loss_percent','EBC_loss_percent'],rowsS7)
        meta=read(args.notredame/'web-NotreDame_2026_ranking.csv').iloc[0];search=read(args.notredame/'web-NotreDame_2026_searches.csv');check('ND exact sources',list(search.original_sources)==[325729,93350] and list(search.searches)==[136934,93350])
        ndsummary=dict(n=n,core_n=int(core.sum()),positive_BC=int((b>0).sum()),positive_BC_outside=int(((b>0)&~core).sum()),BC_sum=float(b.sum()),EBC_sum=float(e.sum()),EBC_share=share,median_backbone_share=median,spearman_backbone=rho,measured_time_ratio=float(meta.bc_s/meta.ebc_total_s))
        print('NotreDame',ndsummary)
        (OUT/'NotreDame_summary.json').write_text(json.dumps(ndsummary,indent=2)+'\n');check('BC top 100 in backbone',core[bo[:100]].all())
    if args.three_level:
        from verify_three_levels import verify
        report=verify(args.three_level,OUT)
        for item in report['checks']:
            check('three-level: '+item['check'],item['passed'],item['detail'])
    result=dict(passed=len(checks)-len(mismatch),failed=len(mismatch),checks=checks,scope='Checks on supplied generated output; no raw-edge computation by this verifier. Current Tables 1–5 and SI Tables S1–S10 (including S2a/S2b) when --three-level is used; --notredame/--analysis are legacy. Timing cells regenerated but not equality-tested.')
    (OUT/'verification_report.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Checks passed:',result['passed'],'failed:',result['failed'])
    if mismatch:raise SystemExit('Failed: '+', '.join(mismatch))
if __name__=='__main__':main()
