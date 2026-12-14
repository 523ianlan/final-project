"""Numerical checks against independent formulas, not mocked solver behavior."""
import numpy as np
import pytest
import torch
from src.config import load_config,scientific_hash
from src.models import MLP,compact,masked_forward
from src.evaluation import complexity
from src.pruning.entropic import simplex,ridge,terms,solve,probability_update
from src.pruning.dynamic import normalize,correlation,weights,feedback,targets,topk,layer_rates
from src.pruning.fallback import fallback
from src.data import noisy

def test_dense_dimensions():
    m=MLP([784,500,300,10]);r=complexity(m)
    assert r['parameters']==545810 and r['macs']==545000

@pytest.mark.parametrize('effective',[False,True])
def test_compact_mask_equivalence(effective):
    torch.manual_seed(12);m=MLP([784,20,11,10]);x=torch.randn(15,784)
    keeps=[torch.tensor([3,9,40,52,700]),torch.tensor([1,4,6,9]),torch.tensor([0,3,7]),torch.arange(10)]
    eff=[(torch.randn_like(l.weight),torch.randn_like(l.bias)) for l in m.layers] if effective else None
    small=compact(m,keeps,eff)
    torch.testing.assert_close(small(x),masked_forward(m,x,keeps,eff),atol=1e-4,rtol=1e-5)
    assert small.architecture==[5,4,3,10] and small.ids[0].tolist()==[3,9,40,52,700]

def test_simplex_projection():
    for v in (torch.tensor([-8.,3.,1.],dtype=torch.float64),torch.randn(45,dtype=torch.float64)):
        w=simplex(v);assert w.min()>=0 and abs(float(w.sum())-1)<1e-12
        active=w>0;lam=(v-w)[active];assert float(lam.max()-lam.min())<1e-12
        assert torch.all((v-w)[~active]<=lam[0]+1e-12)

def test_entropy_sign_and_zero():
    w=torch.tensor([0.,.5,.5],dtype=torch.float64)
    assert torch.isfinite(torch.special.xlogy(w,w)).all()
    assert float(-.01*torch.special.xlogy(w,w).sum())==pytest.approx(.01*np.log(2))

def test_ridge_gradient_and_numpy():
    torch.manual_seed(1);X=torch.randn(30,4,dtype=torch.float64);Y=torch.randn(30,3,dtype=torch.float64);w=torch.tensor([.1,.2,.3,.4],dtype=torch.float64)
    L=ridge(X,Y,w,.01).requires_grad_();loss=terms(X,Y,L,w,-.01,.01)['total_objective'];loss.backward()
    assert float(L.grad.abs().max())<1e-12
    Z=np.column_stack([np.ones(30),X.numpy()*w.numpy()]);ref=np.linalg.solve(Z.T@Z+.01*30/4*np.eye(5),Z.T@Y.numpy()).T
    np.testing.assert_allclose(L.detach(),ref,atol=1e-12)

def test_probability_quadratic_gradient():
    torch.manual_seed(5);X=torch.randn(25,6,dtype=torch.float64);Y=torch.randn(25,3,dtype=torch.float64);w=torch.ones(6,dtype=torch.float64)/6;L=ridge(X,Y,w,.01);lw=L[:,1:]
    Q=(lw.T@lw)*(X.T@X/25)/3;b=-2*(lw*((X.T@Y/25).T-L[:,0,None]*X.mean(0))).sum(0)/3
    v=w.clone().requires_grad_();loss=terms(X,Y,L,v,-.01,.01)['total_objective'];loss.backward()
    torch.testing.assert_close(v.grad,2*Q@w+b-.01*(w.log()+1),atol=1e-12,rtol=1e-10)

def test_solver_sparse_monotone(tmp_path):
    torch.manual_seed(6);X=torch.randn(150,8,dtype=torch.float64);Y=(3*X[:,0]+.5)[:,None]
    cfg=load_config('quick')['entropic'];s=solve(X,Y,-.1,.001,{**cfg,'max_iterations':51},tmp_path)
    assert (s['w']>1e-8).sum()<8
    assert s['metadata']['solver_status']=='CONVERGED_OBJECTIVE'
    import pandas as pd
    trace=pd.read_csv(tmp_path/'objective_trace.csv');assert np.all(np.diff(trace.total_objective)<1e-9)

def test_pearson_numpy_signed_and_constants():
    rng=np.random.default_rng(33);a=rng.normal(size=(70,4));a[:,1]=-a[:,0];a=np.column_stack([a,np.zeros(70)])
    R,s,z=correlation(torch.tensor(a));ref=np.corrcoef(a[:,:4],rowvar=False);np.fill_diagonal(ref,0)
    np.testing.assert_allclose(R[:4,:4],ref,atol=1e-12);assert R[0,1]==pytest.approx(-1) and z==1
    assert torch.all(R[-1]==0)
    _,ab,_=correlation(torch.tensor(a),absolute=True);assert torch.all(ab>=0)
    _,one,_=correlation(torch.ones(4,1));assert one.item()==0

def test_normalization_score_direction():
    assert torch.all(normalize(torch.ones(4))==.5)
    l1=torch.tensor([.5,.5]);pc=torch.tensor([0.,1.]);score=.5*l1+.5*(1-normalize(pc));assert score[1]<score[0]

def test_schedule_feedback():
    c=load_config('quick')['dynamic'];assert weights('dynamic_schedule',0,c)[:2]==pytest.approx((.8,.3));assert weights('dynamic_schedule',3,c)[:2]==pytest.approx((.2,.7))
    f,delta=feedback(.8,.88,(1.,1.),.05);assert delta==pytest.approx(.1);assert f==pytest.approx((1.005,.995))
    assert weights('dynamic_feedback',1,c,(1.,1.))==weights('dynamic_schedule',1,c)

@pytest.mark.parametrize('a,b',[(500,1),(500,261),(300,122),(300,300)])
def test_targets(a,b):
    v=targets(a,b,4);assert v[-1]==b and min(v)>=b and all(x>=y for x,y in zip([a]+v,v))

def test_stable_ties_and_fallback():
    assert topk(torch.ones(5),2).tolist()==[0,1]
    m=MLP([784,3,2,10]);r=fallback(m,m,.98,.90,(1.,1.),.05,True);assert not r['triggered'] and r['blocked_by_budget']
    r=fallback(m,m,.98,.90,(1.,1.),.05,False);assert r['triggered'] and r['gamma']==.025

def test_noise_order_clipping():
    x=torch.ones(32,784)*.5;a=noisy(x,.3,1001);b=noisy(x,.3,1001);assert torch.equal(a,b) and a.min()>=0 and a.max()<=1
    assert torch.equal(noisy(x,0,1),x)

def test_quick_final_fingerprints():
    assert load_config('quick')['config_hash']==load_config('final')['config_hash']
    assert load_config('quick')['config_hash']!=load_config('smoke')['config_hash']
