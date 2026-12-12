#!/usr/bin/env python3
"""Run exact EBC peeling and optional centrality experiments on local SNAP .txt files."""
import argparse, csv, hashlib, json, platform, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATA={
 'ego-Twitter': (81306,1768149,['twitter.txt','twitter_combined.txt','ego-twitter.txt']),
 'ego-Gplus': (107614,13673453,['gplus.txt','gplus_combined.txt','ego-gplus.txt']),
 'web-Stanford': (281903,2312497,['stanford.txt','web-stanford.txt']),
 'web-NotreDame': (325729,1497134,['notredame.txt','web-notredame.txt','notre-dame.txt']),
 'web-Google': (875713,5105039,['google.txt','web-google.txt']),
 'soc-Pokec': (1632803,30622564,['pokec.txt','soc-pokec.txt','soc-pokec-relationships.txt']),
 'wiki-Talk': (2394385,5021410,['wiki-talk.txt','wikitalk.txt','wiki_talk.txt']),
 'soc-LiveJournal1': (4847571,68993773,['livejournal.txt','livejournal1.txt','soc-livejournal1.txt','soc-livejournal.txt']),
}
SUFFIXES=('structure','rounds','ranking','top20','attack')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def write_csv(path, rows):
    if not rows:return
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT,help='directory with uncompressed local .txt files (default: script directory)')
    p.add_argument('--out',type=Path,default=ROOT/'results_structure')
    p.add_argument('--datasets',nargs='+',choices=DATA,default=list(DATA))
    p.add_argument('--file',action='append',default=[],metavar='DATASET=PATH',help='override a filename; relative to --data; repeatable')
    p.add_argument('--skip-first-row',nargs='+',choices=DATA,default=[],help='skip first non-comment row only for named datasets with a header')
    p.add_argument('--sources',type=int,default=-1,help='-1 exact structure only; 0 exact all-source BC/EBC; positive sampled BC/EBC')
    p.add_argument('--repeat',type=int,default=1);p.add_argument('--seed',type=int,default=2026);p.add_argument('--attack-sources',type=int,default=0);p.add_argument('--compiler',default='g++')
    a=p.parse_args()
    if a.sources < -1 or a.repeat<1 or a.attack_sources<0 or not 0<=a.seed<2**63: p.error('invalid numeric argument')
    if a.attack_sources and a.sources==-1:p.error('--attack-sources requires --sources >= 0')
    if len(set(a.datasets))!=len(a.datasets):p.error('duplicate datasets')
    if not a.data.is_dir():p.error(f'data directory does not exist: {a.data}')
    a.data=a.data.resolve();a.out=a.out.resolve()
    overrides={}
    for item in a.file:
        name,sep,path=item.partition('=')
        if not sep or name not in DATA or not path or name in overrides:p.error(f'invalid --file: {item}')
        overrides[name]=a.data/Path(path)
    paths={}; local=[f for f in a.data.iterdir() if f.is_file()]
    for name in a.datasets:
        if name in overrides: matches=[overrides[name]]
        else: matches=[f for f in local if f.name.casefold() in DATA[name][2]]
        if len(matches)!=1 or not matches[0].is_file():p.error(f'{name}: expected one existing file; found {matches}. Use --file "{name}=your_filename.txt"')
        paths[name]=matches[0].resolve()
        if paths[name].suffix.lower()!='.txt':p.error(f'{name}: please provide uncompressed .txt: {paths[name]}')
    if len(set(paths.values()))!=len(paths):p.error('same input assigned to multiple datasets')
    print('Local files (no downloading):',flush=True)
    for name,path in paths.items():print(f'  {name}: {path}',flush=True)
    if a.out.exists() and any(a.out.iterdir()):p.error(f'output directory not empty: {a.out}; select a new --out to preserve previous results')
    a.out.mkdir(parents=True,exist_ok=True)
    binary=ROOT/('ebc_local.exe' if sys.platform=='win32' else 'ebc_local')
    subprocess.run([a.compiler,'-O3','-std=c++17',str(ROOT/'ebc_local.cpp'),'-o',str(binary)],check=True)
    meta={'platform':platform.platform(),'python':sys.version,'compiler':subprocess.check_output([a.compiler,'--version'],text=True).splitlines()[0],'sources':a.sources,'repeat':a.repeat,'seed':a.seed,'attack_sources':a.attack_sources,'datasets':{},'completed_runs':[]}
    def save_meta(): (a.out/'environment.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    save_meta(); allrows={s:[] for s in SUFFIXES}
    for name,path in paths.items():
        n,m,_=DATA[name]
        meta['datasets'][name]={'file':str(path),'bytes':path.stat().st_size,'sha256':digest(path),'official_n':n,'official_m':m,'skip_header':name in a.skip_first_row};save_meta()
        for i in range(a.repeat if a.sources>0 else 1):
            seed=a.seed+i;prefix=a.out/f'{name}_{seed}'; print(f'Running {name}, seed={seed}',flush=True)
            cmd=[str(binary),str(path),str(prefix),str(a.sources),str(seed),str(a.attack_sources),str(int(name in a.skip_first_row))]
            with Path(str(prefix)+'.log').open('w',encoding='utf-8') as log:
                proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                for line in proc.stdout: print(line,end='',flush=True);log.write(line);log.flush()
                if proc.wait():raise subprocess.CalledProcessError(proc.returncode,cmd)
            for suffix in SUFFIXES:
                f=Path(str(prefix)+'_'+suffix+'.csv')
                if not f.exists():continue
                with f.open(newline='') as stream:
                    for row in csv.DictReader(stream):
                        if suffix=='structure':
                            if int(row['n'])!=n or int(row['m'])!=m:print(f'WARNING: {name}: cleaned n,m differ from SNAP reference; verify input and cleaning counts.',flush=True)
                            row={'official_n':n,'official_m':m,**row}
                        allrows[suffix].append({'dataset':name,'run_seed':seed,**row})
                write_csv(a.out/f'all_{suffix}.csv',allrows[suffix])
            meta['completed_runs'].append({'dataset':name,'seed':seed});save_meta();print('Completed',name,seed,flush=True)
    print('Results:',a.out,flush=True)
if __name__=='__main__':main()
