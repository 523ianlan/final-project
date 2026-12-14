"""Raw predictions, physical complexity, paired noise and synchronized timing."""
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from src.data import noisy
from src.training import evaluate
from src.utils import file_hash,write_json

def complexity(model) -> dict:
    params=sum(p.numel() for p in model.parameters());macs=sum(l.in_features*l.out_features for l in model.layers)
    return {'parameters':params,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'macs':macs,'linear_flops':2*macs,'architecture':'-'.join(map(str,model.architecture))}

@torch.inference_mode()
def latency(model,c: dict,out: Path) -> list:
    """Wall time synchronized on CUDA, input resident, gather included."""
    rows=[];old_threads=torch.get_num_threads();torch.set_num_threads(c['cpu_threads'])
    try:
        for device in c['devices']:
            if device=='cuda' and not torch.cuda.is_available():continue
            m=deepcopy(model).to(device).eval()
            for bs in c['batch_sizes']:
                x=torch.zeros(bs,784,device=device)
                for _ in range(c['warmup']):m(x)
                if device=='cuda':torch.cuda.synchronize()
                times=[]
                for _ in range(c['repetitions']):
                    t=perf_counter();m(x)
                    if device=='cuda':torch.cuda.synchronize()
                    times.append((perf_counter()-t)*1000)
                np.save(out/f'latency_{device}_{bs}.npy',times)
                rows.append({'device':device,'batch_size':bs,'mean_ms':float(np.mean(times)),'median_ms':float(np.median(times)),'std_ms':float(np.std(times,ddof=1)),'p95_ms':float(np.percentile(times,95)),'throughput':bs*1000/float(np.median(times)),'warmup':c['warmup'],'repetitions':c['repetitions'],'includes_input_selection':True,'includes_transfer':False,'cpu_threads':c['cpu_threads']})
    finally:torch.set_num_threads(old_threads)
    pd.DataFrame(rows).to_csv(out/'latency.csv',index=False)
    return rows

def assess(model,data: dict,c: dict,out: Path,checkpoint: Path) -> dict:
    """Evaluate a frozen checkpoint; no results flow back to training."""
    out.mkdir(parents=True,exist_ok=True);r=evaluate(model,data['test'],c['evaluation']['batch_size']);pred=r.pop('predictions')
    labels=data['test'][1].cpu().numpy();np.savez_compressed(out/'predictions.npz',sample_ids=data['test_ids'],labels=labels,predicted_classes=pred)
    r.update(complexity(model));r.update(checkpoint=str(checkpoint),checkpoint_hash=file_hash(checkpoint),predictions_hash=file_hash(out/'predictions.npz'),source_type='Measured result')
    write_json(out/'metrics.json',r);latency(model,c['evaluation']['latency'],out)
    return r

def robustness(model,data: dict,c: dict,out: Path) -> list:
    rows=[]
    for sigma in c['robustness']['sigmas']:
        for seed in ([0] if sigma==0 else c['robustness']['noise_seeds']):
            x=noisy(data['test'][0],sigma,seed)
            r=evaluate(model,(x,data['test'][1]),c['evaluation']['batch_size']);pred=r.pop('predictions')
            path=out/f'noise_{sigma:g}_{seed}.npz'
            np.savez_compressed(path,sample_ids=data['test_ids'],labels=data['test'][1].cpu().numpy(),predicted_classes=pred)
            rows.append({'sigma':sigma,'noise_seed':seed,**r,'predictions_file':str(path),'predictions_hash':file_hash(path)})
    clean=rows[0]['accuracy']
    for r in rows:r['accuracy_drop_pp']=100*(clean-r['accuracy'])
    pd.DataFrame(rows).to_csv(out/'robustness.csv',index=False)
    return rows
