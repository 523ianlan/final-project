"""Single entry point: source audit, staged experiments, analysis and reporting."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'.deps'))
from src.config import load_config
from src.utils import setup,code_hash,write_json

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['smoke','quick','final'],default='quick')
    parser.add_argument('--stage',choices=['all','audit','baseline','entropic','matched','robustness','evaluation','analysis','report'],default='all')
    parser.add_argument('--resume',action='store_true');parser.add_argument('--seed',type=int);parser.add_argument('--budget',choices=['E1','E2','E3']);parser.add_argument('--method')
    args=parser.parse_args();c=load_config(args.mode);c['code_hash']=code_hash()
    if args.seed is not None:c['runtime']['seeds']=[args.seed]
    c['selected_budget']=args.budget;c['selected_method']=args.method
    if args.method and args.method not in c['matched']['methods']:parser.error('Unknown method')
    if args.stage=='audit':
        from src.audit import source_audit,final_audit
        source_audit();final_audit(c);return
    if args.stage in ('all','baseline','entropic','matched','robustness','evaluation'):
        from src.audit import source_audit
        from src.data import prepare
        from src.pipeline import Runner
        source_audit();environment=setup(c);data=prepare(c)
        write_json(Path('results')/c['profile']/'locked_protocol.json',c)
        Runner(c,data,environment,args.resume).run(args.stage)
    if args.stage in ('all','analysis','report'):
        from src.analysis import analyze
        from src.audit import final_audit
        from src.reporting import report
        analyze(c);final_audit(c);report(c)

if __name__=='__main__':main()
