"""Independent replay from raw IDX labels, source images and final checkpoints."""
import sys, os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import pandas as pd
import torch
from src.utils import read_json, write_json, file_hash
from src.config import load_config

def verify(mode: str) -> None:
    """Replay all clean/noisy predictions using functional linear operators."""
    c=load_config(mode)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    base=Path("results/formal")
    raw=Path("data/MNIST/raw")
    y=np.fromfile(raw/"t10k-labels-idx1-ubyte",dtype=np.uint8,offset=8)
    x=torch.from_numpy(np.fromfile(raw/"t10k-images-idx3-ubyte",dtype=np.uint8,offset=16).reshape(-1,784)).cuda().float()/255
    assert len(y)==len(x)==10000
    labels=torch.tensor(y,dtype=torch.long,device="cuda")
    replay=[]
    for seed in c["runtime"]["seeds"]:
        sd=base/f"seed_{seed}"
        split=Path("data/splits/formal")
        tr,va,cal=[np.load(split/(k+"_indices.npy")) for k in ("train","validation","calibration")]
        assert np.array_equal(np.sort(np.r_[tr,va]),np.arange(60000))
        assert len(np.unique(cal))==3000 and np.isin(cal,tr).all()
        folders=sorted((sd/"evaluation").glob("*/metrics.json"))
        assert len(folders)==17
        for path in folders:
            d=path.parent
            record=read_json(path)
            checkpoint=record["checkpoint"]
            assert file_hash(checkpoint)==record["checkpoint_hash"]
            model=torch.load(checkpoint,map_location="cuda",weights_only=True)
            s=model["state_dict"]
            for j,ids in enumerate(model["ids"]):
                assert ids==sorted(set(ids))==s[f"ids_{j}"].tolist()
            assert model["ids"][-1]==list(range(10))
            stats=pd.read_csv(d/"robustness.csv")
            assert set(zip(stats.sigma,stats.noise_seed))=={(0.,0)}|{(sig,n) for sig in [.1,.2,.3] for n in [1001,1002,1003]}
            for row in stats.itertuples():
                if row.sigma:
                    generator=torch.Generator().manual_seed(row.noise_seed)
                    z=torch.randn(x.shape,generator=generator)
                    a=(x+row.sigma*z.cuda()).clamp(0,1)
                else:
                    a=x
                result=[]
                for batch in a.split(1000):
                    v=batch[:,s["ids_0"]]
                    for j in range(3):
                        v=torch.nn.functional.linear(v,s[f"layers.{j}.weight"],s[f"layers.{j}.bias"])
                        if j!=2:v=v.relu()
                    result.append(v)
                logits=torch.cat(result)
                pred=logits.argmax(1).cpu().numpy()
                ce=float(torch.nn.functional.cross_entropy(logits,labels))
                with np.load(row.predictions_file) as arr:
                    assert np.array_equal(arr["labels"],y)
                    assert np.array_equal(arr["sample_ids"],np.arange(len(y)))
                    assert np.array_equal(arr["predicted_classes"],pred)
                assert (pred==y).sum()==row.correct_count
                assert abs(ce-row.cross_entropy)<1e-5
                if row.sigma==0:
                    assert np.array_equal(pred,np.load(d/"predictions.npz")["predicted_classes"])
                replay.append(dict(seed=seed,model=d.name,sigma=row.sigma,noise_seed=row.noise_seed,correct=int((pred==y).sum()),ce_error=abs(ce-row.cross_entropy)))
            for r in pd.read_csv(d/"latency.csv").itertuples():
                times=np.load(d/f"latency_{r.device}_{r.batch_size}.npy")
                assert len(times)==200 and (times>0).all()
                np.testing.assert_allclose([np.mean(times),np.median(times),np.percentile(times,95),np.std(times,ddof=1)],[r.mean_ms,r.median_ms,r.p95_ms,r.std_ms])
        print("replayed",seed,flush=True)
    df=pd.DataFrame(replay)
    df.to_csv("results/audit/replayed_predictions.csv",index=False)
    report=dict(status="PASS",profile=mode,model_seeds=c["runtime"]["seeds"],test_images=len(y),replayed_conditions=len(df),classification_decisions=len(df)*len(y),mismatched_classes=0,max_cross_entropy_error=float(df.ce_error.max()),source="Raw IDX and independent PyTorch functional forward. Same CUDA device.")
    write_json("results/audit/numerical_validation.json",report)
    print(report)

if __name__=="__main__":
    verify(sys.argv[1] if len(sys.argv)>1 else "final")
