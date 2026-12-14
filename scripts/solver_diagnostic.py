"""Calibration-only convergence diagnostic; never reads any test metrics."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from src.config import load_config
from src.pruning.entropic import solve
from src.utils import setup,write_json
if __name__=='__main__':
    c=load_config('quick');setup(c);c['entropic']['max_iterations']=501
    z=torch.load('results/formal/seed_42/dense_activations.pt',map_location='cuda',weights_only=True)
    for g in ['E2','E3']:
        h=c['entropic']['configurations'][g]
        r=solve(z['X'][2],z['Y'][2],h['epsilon_w'],h['epsilon_l2'],c['entropic'],Path('results/solver_diagnostics')/g)
        print(g,r['metadata'],flush=True)
