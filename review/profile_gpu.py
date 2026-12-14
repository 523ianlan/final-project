"""Synchronized inference only. Run from the project root."""
import os,sys,time
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
sys.path.insert(0,'.')
import numpy as np,pandas as pd,torch
from pathlib import Path
from src.utils import load_model,file_hash
from torch.nn.functional import linear
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
torch.set_num_threads(1)
out=Path('submission_v2/06_review')
out.mkdir(parents=True,exist_ok=True)
x=torch.from_numpy(np.fromfile('data/MNIST/raw/t10k-images-idx3-ubyte',offset=16,dtype='uint8')[:128*784].reshape(128,784)).float().cuda()/255
rows=[]
raw={}
with torch.inference_mode():
 for r in pd.read_csv('results/formal/analysis/cost_breakdown.csv').query("role in ['baseline','original_ft_assumed']").itertuples():
    assert file_hash(r.checkpoint)==r.checkpoint_hash
    m=load_model(r.checkpoint,'cuda').eval()
    def core(z):
        for i,l in enumerate(m.layers):
            z=l(z)
            if i<2:z=z.relu()
        return z
    for bs in (1,128):
        a=x[:bs]
        gather=lambda:a.index_select(1,m.ids_0)
        b=gather()
        assert torch.equal(core(b),m(a))
        ops={'dense':lambda:m(a)} if r.name=='dense' else {'compact':lambda:m(a),'preselected':lambda:core(b),'gather':gather}
        for component,fn in ops.items():
            for _ in range(30):fn()
            torch.cuda.synchronize()
            times=[]
            for _ in range(200):
                t=time.perf_counter_ns()
                fn()
                torch.cuda.synchronize()
                times.append((time.perf_counter_ns()-t)/1000)
            key=f'{r.seed}_{r.name}_{bs}_{component}'
            raw[key]=times
            rows.append(dict(seed=r.seed,model=r.name,component=component,batch=bs,device=torch.cuda.get_device_name(),dtype='float32',warmup=30,repetitions=200,median_us=np.median(times),p95_us=np.percentile(times,95),mean_us=np.mean(times),sd_us=np.std(times,ddof=1),checkpoint_hash=r.checkpoint_hash,key=key))
df=pd.DataFrame(rows)
df['dense_ratio']=df.set_index(['seed','batch']).index.map(df.query("component=='dense'").set_index(['seed','batch']).median_us)/df.median_us
df.to_csv(out/'latency_component_breakdown.csv',index=False)
np.savez_compressed(out/'latency_samples.npz',**raw)
print(df.groupby(['batch','component']).median_us.mean())
