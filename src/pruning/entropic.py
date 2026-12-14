"""Alternative simplex solver for the verified SPARTAn scalar objective.

X: [samples,features], Y: [samples,outputs], Lambda: [outputs,features+1].
L = mean((Y-Yhat)^2) + eps_l2*sum(Lambda^2)/(D*M) + eps_w*sum(w log w).
The simplex subproblem is nonconvex for negative eps_w. No global claim.
"""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from src.utils import write_json

def simplex(v: torch.Tensor) -> torch.Tensor:
    """Euclidean projection onto sum(w)=1,w>=0, including exact zeros."""
    u=torch.sort(v,descending=True).values
    css=u.cumsum(0)-1
    indices=torch.arange(1,len(v)+1,device=v.device,dtype=v.dtype)
    rho=(u-css/indices>0).sum()-1
    theta=css[rho]/indices[rho]
    return (v-theta).clamp_min(0)

def terms(X: torch.Tensor,Y: torch.Tensor,L: torch.Tensor,w: torch.Tensor,ew: float,el2: float) -> dict:
    """Direct residual objective, used as independent numerical reference."""
    mse=((X*w)@L[:,1:].T+L[:,0]-Y).square().mean()
    l2=el2*L.square().sum()/(X.shape[1]*Y.shape[1])
    entropy=ew*torch.special.xlogy(w,w).sum()
    return {'mse':mse,'l2':l2,'entropy_term':entropy,'total_objective':mse+l2+entropy}

def ridge(X: torch.Tensor,Y: torch.Tensor,w: torch.Tensor,el2: float) -> torch.Tensor:
    """Solve all output ridge regressions jointly; bias is regularized too."""
    n,d=X.shape
    z=torch.cat([torch.ones(n,1,device=X.device,dtype=X.dtype),X*w],1)
    return torch.linalg.solve(z.T@z+el2*n/d*torch.eye(d+1,device=X.device,dtype=X.dtype),z.T@Y).T

def probability_update(Q: torch.Tensor,b: torch.Tensor,w: torch.Tensor,ew: float,c: dict) -> tuple:
    """MM entropy tangent + monotone-accepted FISTA quadratic solve on simplex.

The entropy term is concave when ew<0, so its tangent majorizes it. Gradient
at zeros uses upstream log floor; each candidate is checked on exact xlogy.
"""
    lin=b+ew*(w.clamp_min(c['log_floor']).log()+1)
    # Gershgorin bound >= spectral norm for this symmetric PSD quadratic.
    lip=(2*Q.abs().sum(1).max()).clamp_min(1e-12)
    z=w.clone();a=w.clone();momentum=1.;iterations=0
    for j in range(c['inner_iterations']):
        new=simplex(z-(2*(Q@z)+lin)/lip)
        t=(1+(1+4*momentum**2)**.5)/2
        z=new+(momentum-1)/t*(new-a)
        delta=float((new-a).abs().max());a=new;momentum=t;iterations=j+1
        if delta<c['inner_tolerance']:break
    def f(v): return v@(Q@v)+b@v+ew*torch.special.xlogy(v,v).sum()
    accepted=bool(f(a)<=f(w)+1e-12)
    return (a if accepted else w),iterations,accepted

def solve(X: torch.Tensor,Y: torch.Tensor,ew: float,el2: float,c: dict,out: Path) -> dict:
    """Fit one dense teacher layer, preserving full probability/Lambda traces."""
    out.mkdir(parents=True,exist_ok=True);X=X.double();Y=Y.double();n,d=X.shape;m=Y.shape[1];start=perf_counter()
    w=torch.full((d,),1/d,dtype=X.dtype,device=X.device)
    # Sufficient statistics avoid repeated N-by-D-by-M tensor construction.
    G=X.T@X/n;C=X.T@Y/n;mu=X.mean(0);ymu=Y.mean(0)
    aug=torch.empty(d+1,d+1,device=X.device,dtype=X.dtype);aug[0,0]=1;aug[0,1:]=mu;aug[1:,0]=mu;aug[1:,1:]=G
    cross=torch.cat([ymu[None],C],0)
    eye=torch.eye(d+1,device=X.device,dtype=X.dtype)
    L=None;prev=None;rows=[];status='MAX_ITERATIONS';weights=[]
    for iteration in range(c['max_iterations']):
        step=perf_counter();v=torch.cat([w.new_ones(1),w]);system=aug*v[:,None]*v[None,:]+el2/d*eye
        L=torch.linalg.solve(system,cross*v[:,None]).T
        lw=L[:,1:];Q=(lw.T@lw)*G/m
        b=-2*(lw*(C.T-L[:,0,None]*mu)).sum(0)/m
        w,inner,accepted=probability_update(Q,b,w,ew,c)
        values={k:float(v) for k,v in terms(X,Y,L,w,ew,el2).items()}
        total=values['total_objective'];minimum=float(w.min());simplex_error=abs(float(w.sum())-1)
        if not np.isfinite(total) or minimum < -1e-12 or simplex_error>1e-8:raise ArithmeticError('Nonfinite or infeasible entropic iterate')
        if prev is not None and total>prev+1e-9:raise ArithmeticError('Alternating objective increased')
        row={'iteration':iteration,**values,'shannon_entropy':float(-torch.special.xlogy(w,w).sum()),'simplex_error':simplex_error,'minimum_probability':minimum,'maximum_probability':float(w.max()),'active_features':int((w>c['threshold']).sum()),'iteration_time':perf_counter()-step,'inner_iterations':inner,'candidate_accepted':accepted,'solver_status':'RUNNING'}
        rows.append(row);weights.append(w.detach().cpu().numpy().copy())
        if prev is not None and abs(prev-total)<=c['tolerance']:
            status='CONVERGED_OBJECTIVE';break
        prev=total
        if perf_counter()-start>c['per_layer_budget_seconds']:status='TIME_BUDGET';break
    rows[-1]['solver_status']=status
    pd.DataFrame(rows).to_csv(out/'objective_trace.csv',index=False)
    np.savez_compressed(out/'solution.npz',w=w.cpu().numpy(),Lambda=L.cpu().numpy(),effective_weight=(L[:,1:]*w).cpu().numpy(),probability_trace=np.stack(weights))
    result={'solver_backend':'Entropic-AlternativeSolver','solver_status':status,'seconds':perf_counter()-start,'iterations':len(rows),'active_features':int((w>c['threshold']).sum()),'objective':rows[-1]['total_objective'],'convergence_meaning':'absolute objective change; not global optimality or KKT proof'}
    write_json(out/'solver.json',result)
    return {'w':w,'Lambda':L,'effective':(L[:,1:]*w,L[:,0]),'metadata':result}
