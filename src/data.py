"""Official MNIST with persisted disjoint splits and training-only calibration."""
from pathlib import Path
import numpy as np
import torch
from torchvision.datasets import MNIST
from src.utils import file_hash,write_json,digest

def prepare(c: dict,download: bool=False) -> dict:
    """Load raw [0,1] tensors; fixed IDs shared across all model seeds."""
    root=c['dataset']['root'];train=MNIST(root,train=True,download=download);test=MNIST(root,train=False,download=download)
    rng=np.random.default_rng(c['dataset']['split_seed']);order=rng.permutation(60000)
    ti=order[:50000];vi=order[50000:]
    ci=np.random.default_rng(c['calibration']['seed']).choice(ti,c['calibration']['num_samples'],replace=False)
    assert len(np.intersect1d(ti,vi))==0 and np.isin(ci,ti).all()
    p=Path(root)/'splits'/c['profile'];p.mkdir(parents=True,exist_ok=True)
    for name,ids in [('train',ti),('validation',vi),('calibration',ci)]:
        dest=p/f'{name}_indices.npy'
        if dest.exists(): assert np.array_equal(np.load(dest),ids),f'Split changed: {dest}'
        else: np.save(dest,ids)
    hashes={n:file_hash(p/f'{n}_indices.npy') for n in ('train','validation','calibration')}
    write_json(p/'split_manifest.json',{'hashes':hashes,'train':50000,'validation':10000,'test':10000,'calibration':len(ci),'calibration_source':'train','split_seed':c['dataset']['split_seed']})
    dev=c['runtime']['device'];x=train.data.flatten(1).to(device=dev,dtype=torch.float32)/255;y=train.targets.to(dev)
    return {'train':(x[ti],y[ti]),'validation':(x[vi],y[vi]),'calibration':x[ci],
            'test':(test.data.flatten(1).to(device=dev,dtype=torch.float32)/255,test.targets.to(dev)),
            'hashes':hashes,'split_hash':digest(hashes),'test_ids':np.arange(10000)}

def noisy(x: torch.Tensor,sigma: float,noise_seed: int) -> torch.Tensor:
    """CPU-generated noise keyed by seed and fixed full-test order, identical across models."""
    if sigma==0:return x
    g=torch.Generator(device='cpu').manual_seed(noise_seed)
    z=torch.randn(x.shape,generator=g,dtype=torch.float32).to(x.device)
    return (x+sigma*z).clamp(0,1)
