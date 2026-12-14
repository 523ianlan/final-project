"""Resolved configurations and scientific (mode-independent) fingerprints."""
from copy import deepcopy
from pathlib import Path
import yaml
from src.utils import digest

def merge(base: dict, override: dict) -> dict:
    """Recursively merge YAML settings without mutating inputs."""
    result = deepcopy(base)
    for k,v in override.items():
        result[k] = merge(result[k],v) if isinstance(v,dict) and isinstance(result.get(k),dict) else v
    return result

def load_config(mode: str) -> dict:
    """Load a fully numeric protocol; fail on unresolved verification tokens."""
    c=merge(yaml.safe_load(Path('configs/base.yaml').read_text()),yaml.safe_load(Path(f'configs/{mode}.yaml').read_text()))
    assert 'paper_verified' not in str(c)
    c['mode']=mode
    c['profile']='smoke' if mode=='smoke' else 'formal'
    c['config_hash']=scientific_hash(c)
    return c

def scientific_hash(c: dict) -> str:
    """Hash settings common to Quick/Final, excluding execution routing only."""
    x=deepcopy(c)
    for k in ('mode','profile','config_hash','code_hash','selected_budget','selected_method'):
        x.pop(k,None)
    x['runtime'].pop('seeds',None)
    return digest(x)
