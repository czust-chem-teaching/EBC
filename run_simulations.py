"""Re-run all synthetic experiments in a fresh output folder, then regenerate tables and check manuscript values."""
import argparse, shutil, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--figure',action='store_true',help='also generate PDF and TIFF Figure 1');a=p.parse_args();out=a.out.resolve()
if out.exists() and any(out.iterdir()):p.error('choose a new or empty output directory')
out.mkdir(parents=True,exist_ok=True)
for f in (ROOT/'simulations').glob('*.py'):shutil.copy2(f,out/f.name)
def run(*args):subprocess.run([sys.executable,*args],cwd=out,check=True)
run('ebc_experiments.py','--verify','--out','verification')
run('simulate.py','--reps','30','--out','results')
run('scale_study.py','--reps','30','--out','scale_results')
run('scale_controls.py','--reps','30','--out','scale_results')
run('scale_outputs.py');run('overlapping_cycle_experiment.py');run('directional_degree_audit.py')
if a.figure:run('make_figure1.py')
subprocess.run([sys.executable,str(ROOT/'verify_results.py'),'--simulations',str(out),'--out',str(out/'tables')],check=True)
print('Rerun outputs:',out)
