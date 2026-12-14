"""Actual tiny optimization validates rollback; no mocked accuracy claims."""
import torch
from scripts.fallback_reference import fallback_reference

def test_reference_fallback_restore_actual_parameters():
    model=torch.nn.Linear(2,2);x=torch.tensor([[1.,0.],[0.,1.]]);y=torch.tensor([0,1]);old={k:v.clone() for k,v in model.state_dict().items()}
    def train(m):
        opt=torch.optim.SGD(m.parameters(),lr=.01);opt.zero_grad();torch.nn.functional.cross_entropy(m(x),y).backward();opt.step()
    def val(m):return float((m(x).argmax(1)==y).float().mean())
    # Give an already perfectly accurate model; strict improvement is impossible.
    with torch.no_grad():model.weight.copy_(torch.eye(2));model.bias.zero_()
    old={k:v.clone() for k,v in model.state_dict().items()}
    r=fallback_reference(model,train,val,2,torch.tensor([.1,.2]),torch.tensor([.3,.4]),.05,False)
    assert not r['recovered'] and r['extra_epochs']==2
    torch.testing.assert_close(r['rates'],torch.tensor([.2,.3]))
    for k,v in model.state_dict().items():torch.testing.assert_close(v,old[k])

def test_reference_fixed_budget_no_training():
    m=torch.nn.Linear(2,2)
    def forbidden(_):raise AssertionError('No extra epochs allowed')
    r=fallback_reference(m,forbidden,forbidden,2,torch.tensor([0.]),torch.tensor([.5]),.05,True)
    assert not r['triggered'] and r['extra_epochs']==0
