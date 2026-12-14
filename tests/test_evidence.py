"""Integration tests using the locked dataset and a repeated-feature toy fit."""
from pathlib import Path
import numpy as np
import torch
import pytest
from src.config import load_config
from src.pruning.entropic import solve
from src.pruning.dynamic import scores
from src.models import MLP

def test_duplicate_feature_objective_replay(tmp_path):
    rng=np.random.default_rng(111)
    X=rng.normal(size=(128,5))
    X[:,3]=X[:,0]
    Y=(X[:,0]+X[:,2])[:,None]
    c=load_config("quick")["entropic"]
    results=[]
    for trial in range(2):
        d=tmp_path/str(trial)
        result=solve(torch.tensor(X),torch.tensor(Y),-.01,.01,c,d)
        w=result["w"].numpy()
        L=result["Lambda"].numpy()
        assert w.min()>=0 and np.isclose(w.sum(),1)
        nz=w[w>0]
        loss=np.mean((Y-(X*w)@L[:,1:].T-L[:,0])**2)+.01*(L**2).sum()/5-.01*(nz*np.log(nz)).sum()
        assert loss==pytest.approx(result["metadata"]["objective"])
        results.append(w)
    np.testing.assert_allclose(*results,atol=1e-12)

def test_l1_mean_excludes_bias():
    m=MLP([784,6,4,10])
    with torch.no_grad():
        m.layers[0].bias.fill_(222.)
    sc=scores(m,torch.rand(12,784),load_config("quick")["dynamic"])
    np.testing.assert_allclose(sc[0]["l1"],np.abs(m.layers[0].weight.detach().numpy()).astype(float).mean(1))

@pytest.mark.skipif(not Path("data/splits/formal/split_manifest.json").exists(), reason="requires generated split")
def test_actual_mnist_split():
    p=Path("data/splits/formal")
    idx=np.random.default_rng(2026).permutation(60000)
    for key,expected in [("train",idx[:50000]),("validation",idx[50000:]),("calibration",np.random.default_rng(2026).choice(idx[:50000],3000,replace=False))]:
        np.testing.assert_array_equal(np.load(p/(key+"_indices.npy")),expected)
    test=Path("data/MNIST/raw/t10k-labels-idx1-ubyte")
    assert test.stat().st_size==10008
