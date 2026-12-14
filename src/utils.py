"""Persistence, hashes, environment provenance and deterministic randomness."""
import hashlib, json, os, platform, random, subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch

def now() -> str:
    """UTC timestamp with explicit offset, independent of host local clock."""
    return datetime.now(timezone.utc).isoformat()

def digest(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj,sort_keys=True,default=str).encode()).hexdigest()

def file_hash(path: str | Path) -> str:
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def write_json(path: str | Path, obj: object) -> None:
    """Atomic JSON; disallow non-standard NaN values."""
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=str),encoding='utf-8')
    tmp.replace(p)

def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))

def code_hash() -> str:
    """Experiment-affecting source only; rendering/audit changes do not invalidate training."""
    paths=[Path('main.py')]+[p for p in Path('src').rglob('*.py') if p.name not in ('reporting.py','analysis.py','audit.py')]
    return digest({str(p):file_hash(p) for p in sorted(paths)})

def seed_all(seed: int) -> None:
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def setup(c: dict) -> dict:
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(c['runtime']['cpu_threads'])
    torch.use_deterministic_algorithms(c['runtime']['deterministic'])
    torch.backends.cuda.matmul.allow_tf32=False
    seed_all(0)
    device=c['runtime']['device']
    a=torch.randn(16,16,device=device); witness=float((a@a).sum())
    try: sha=subprocess.check_output(['git','rev-parse','HEAD'],stderr=subprocess.DEVNULL,text=True).strip()
    except Exception: sha='uncommitted; source SHA256 recorded'
    result={'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,
            'device':torch.cuda.get_device_name() if device=='cuda' else 'CPU','capability':list(torch.cuda.get_device_capability()) if device=='cuda' else None,
            'witness':witness,'git_commit':sha,'code_hash':code_hash(),'timestamp':now()}
    write_json('results/audit/environment.json',result)
    return result

def save_model(path: Path, model: torch.nn.Module, metadata: dict | None=None) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'architecture':model.architecture,'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                'ids':[i.tolist() for i in model.ids], 'metadata':metadata or {}},path)

def load_model(path: Path,device: str='cpu') -> torch.nn.Module:
    from src.models import MLP
    d=torch.load(path,map_location='cpu',weights_only=True)
    model=MLP(d['architecture'],d['ids']);model.load_state_dict(d['state_dict'])
    return model.to(device)
