"""Compact linear networks with original feature identities and physical surgery."""
import torch
from torch import nn

class MLP(nn.Module):
    """Accept [N,784] raw flattened images; selected pixels stay in original order."""
    def __init__(self,architecture: list[int],ids: list | None=None):
        super().__init__()
        self.architecture=list(architecture)
        ids=ids or [list(range(n)) for n in architecture]
        for j,idx in enumerate(ids): self.register_buffer(f'ids_{j}',torch.as_tensor(idx,dtype=torch.long))
        self.layers=nn.ModuleList([nn.Linear(a,b) for a,b in zip(architecture[:-1],architecture[1:])])

    @property
    def ids(self) -> list[torch.Tensor]:
        return [getattr(self,f'ids_{j}') for j in range(len(self.architecture))]

    def forward(self,x: torch.Tensor) -> torch.Tensor:
        x=x.flatten(1)
        if self.architecture[0]!=784:
            x=x.index_select(1,self.ids_0)
        for i,layer in enumerate(self.layers):
            x=layer(x)
            if i<len(self.layers)-1: x=torch.relu(x)
        return x

    @torch.no_grad()
    def activations(self,x: torch.Tensor) -> tuple[list,list]:
        """Return each linear input and preactivation target from this teacher."""
        inputs=[];targets=[];x=x.flatten(1).index_select(1,self.ids_0)
        for i,layer in enumerate(self.layers):
            inputs.append(x);x=layer(x);targets.append(x)
            if i<len(self.layers)-1: x=torch.relu(x)
        return inputs,targets

@torch.no_grad()
def compact(model: MLP,keeps: list[torch.Tensor],effective: list | None=None) -> MLP:
    """Slice local feature positions, preserving original IDs; effective=(W,b) optional."""
    dev=next(model.parameters()).device
    keeps=[torch.as_tensor(k,device=dev,dtype=torch.long) for k in keeps]
    assert len(keeps)==4 and len(keeps[-1])==10
    if any(len(k)==0 or len(torch.unique(k))!=len(k) for k in keeps): raise ValueError('Invalid feature selection')
    ids=[old[k].tolist() for old,k in zip(model.ids,keeps)]
    out=MLP([len(k) for k in keeps],ids).to(dev)
    for i,(a,b) in enumerate(zip(model.layers,out.layers)):
        w,bias=effective[i] if effective is not None else (a.weight,a.bias)
        b.weight.copy_(w[keeps[i+1]][:,keeps[i]].to(b.weight));b.bias.copy_(bias[keeps[i+1]].to(b.bias))
    return out

@torch.no_grad()
def masked_forward(model: MLP,x: torch.Tensor,keeps: list,effective: list | None=None) -> torch.Tensor:
    """Independent dense masked representation to validate surgery outputs."""
    x=x.flatten(1).index_select(1,model.ids_0)
    for i,layer in enumerate(model.layers):
        mask=torch.zeros(x.shape[1],device=x.device);mask[keeps[i]]=1
        w,b=effective[i] if effective is not None else (layer.weight,layer.bias)
        x=torch.nn.functional.linear(x*mask,w.to(x),b.to(x))
        if i<2:x=x.relu()
    return x
