"""DIR-MLP scoring and geometric matched architecture controls."""
import torch

def normalize(s: torch.Tensor) -> torch.Tensor:
    """Layer min-max; constant vectors receive neutral .5."""
    span=s.max()-s.min()
    return (s-s.min())/span if float(span)>0 else torch.full_like(s,.5)

def correlation(A: torch.Tensor,absolute: bool=False,eps: float=1e-12) -> tuple:
    """Signed mean off-diagonal Pearson across samples, zero constant columns."""
    a=A.double()-A.double().mean(0);norm=a.norm(dim=0);zero=norm<=eps
    z=a/norm.clamp_min(eps);z[:,zero]=0;R=(z.T@z).clamp(-1,1)
    if absolute:R=R.abs()
    R.fill_diagonal_(0)
    return R,R.sum(1)/max(A.shape[1]-1,1),int(zero.sum())

def scores(model,calibration: torch.Tensor,c: dict) -> list[dict]:
    """Compute both criteria on the current model in original neuron order."""
    with torch.no_grad():inputs,_=model.activations(calibration)
    result=[]
    for i in range(2):
        l1=model.layers[i].weight.detach().double().abs().mean(1)
        _,pc,zeros=correlation(inputs[i+1],c['absolute_correlation'],c['epsilon'])
        result.append({'l1':l1,'pc':pc,'l1_norm':normalize(l1),'uniqueness':1-normalize(pc),'zero_variance':zeros,'constant_l1':bool(l1.max()==l1.min()),'constant_pc':bool(pc.max()==pc.min())})
    return result

def weights(method: str,t: int,c: dict,factors: tuple=(1.,1.)) -> tuple:
    q=t/max(c['rounds']-1,1)
    a=c['alpha_start']+(c['alpha_end']-c['alpha_start'])*q;b=c['beta_start']+(c['beta_end']-c['beta_start'])*q
    if method=='l1_only':return 1.,0.,a,b
    if method=='pearson_only':return 0.,1.,a,b
    if method=='static_fusion':return c.get('static_alpha',.5),c.get('static_beta',.5),a,b
    if method=='dynamic_schedule':return a,b,a,b
    return a*factors[0],b*factors[1],a,b

def feedback(previous: float,current: float,factors: tuple,gamma: float,eps: float=1e-12) -> tuple:
    """Eq17 relative performance; cumulative multiplier combination is assumed."""
    delta=(current-previous)/max(previous,eps)
    return (factors[0]*(1+gamma*delta),factors[1]*(1-gamma*delta)),delta

def targets(initial: int,target: int,rounds: int) -> list[int]:
    if not 1<=target<=initial:raise ValueError('Invalid target')
    values=[max(target,min(initial,round(initial*(target/initial)**((t+1)/rounds)))) for t in range(rounds)]
    values[-1]=target
    return values

def topk(score: torch.Tensor,k: int) -> torch.Tensor:
    """Stable descending score with original order tie-break; return sorted positions."""
    return torch.sort(torch.argsort(score,descending=True,stable=True)[:k]).values

def layer_rates(importance: torch.Tensor,global_rate: float) -> torch.Tensor:
    """Paper Eq18; diagnostic only, not used for fixed-width matched runs."""
    depth=torch.arange(1,len(importance)+1,device=importance.device)
    return global_rate*(1-importance/importance.max().clamp_min(1e-12))*(1-depth/(2*len(importance)))
