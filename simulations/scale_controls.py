"""Matched sensitivity controls and repeated single-thread timing audit."""
import argparse, time, statistics as st
from pathlib import Path
from scale_study import base,augment,bc,peel,run,score_pair,write,summarize,verify,REGIMES

def main():
    a=argparse.ArgumentParser();a.add_argument('--reps',type=int,default=30);a.add_argument('--out',default='scale_results');args=a.parse_args();out=Path(args.out);out.mkdir(exist_ok=True);verify();rows=[]
    for seed in range(1000,1000+args.reps):
        for regime,bp in [('localized',0),('bypass',1)]:
            g,hubs,R=base(200,seed,3.,bp);h,_=peel(g);ref=h,bc(g),bc(h)
            for p in (200,800):rows.append(run(g,hubs,R,seed,regime,p,3.,bp,'sensitivity',ref))
    write(out/'controls_raw.csv',rows);write(out/'controls_summary.csv',summarize(rows));print('Matched controls:',len(rows),flush=True)
    rows=[]
    for seed in range(5):
        for n0 in (100,200,400):
            for regime in REGIMES:
                g,hubs,R=base(n0,seed,3.,int(regime=='bypass'));g=augment(g,hubs,seed,regime,4*n0)
                for rep in range(3):
                    b,e,h,rr,bt,f,et=score_pair(g,(seed+rep)%2);rows.append(dict(seed=seed,n=len(g),regime=regime,rep=rep,bc_s=bt,ebc_s=et,filter_s=f,speed_ratio=bt/et))
        print('Timing seed',seed,flush=True)
    write(out/'timing_audit.csv',rows)
if __name__=='__main__':main()
