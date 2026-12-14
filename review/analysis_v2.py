"""No training. Rebuild supplementary evidence from the archived runs."""
from pathlib import Path
import hashlib,json,itertools,shutil
import pandas as pd,numpy as np,torch
from scipy.special import xlogy
from matplotlib import pyplot as plt
torch.set_num_threads(3)
root=Path('results/formal')
v=Path('submission_v2')
out=v/'06_review'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf8'))
def save(df,name):df.to_csv(out/(name+'.csv'),index=False)
def chart(fig,name):
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(out/(name+'.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig)
for k in ['02_code','04_results','05_reproducibility','03_presentation/figures','03_presentation/tables']:
    shutil.copytree(Path('submission')/k,v/k,dirs_exist_ok=True)
(v/'01_report').mkdir(exist_ok=True)
df=pd.read_csv(root/'analysis/cost_breakdown.csv')
runs=df.query("role!='before_ft'").copy()
assert len(runs)==48 and runs.checkpoint_hash.nunique()==42
math=[]; sensitivity=[]
for seed in [42,123,2026]:
    sd=root/f'seed_{seed}'
    cache=torch.load(sd/'dense_activations.pt',map_location='cpu',weights_only=True)
    for r in runs[runs.seed==seed].itertuples():
        d=sd/r.name
        m=read(d/'manifest.json')
        assert m['status']=='COMPLETED' and m['valid_for_formal']
        assert all(sha(p)==h for p,h in m['artifacts'].items())
        assert sha(r.checkpoint)==r.checkpoint_hash
        cfg=read(d/'resolved_config.json')
        assert cfg['matched']['epochs_per_round']*cfg['dynamic']['rounds']==cfg['entropic']['original_finetuning_epochs']==8
        hist=[d/'training_history.csv'] if r.name=='dense' else [d/'finetune/training_history.csv'] if r.method=='Entropic' else sorted(d.glob('round_*/training_history.csv'))
        h=pd.concat([pd.read_csv(p) for p in hist])
        assert len(h)*1000==r.optimizer_updates
        if r.name!='dense':assert len(h)==8 and (h.learning_rate==.001).all()
        if r.method=='Entropic' and r.name!='E3':assert m['matched_checkpoint_shared']
        runs.loc[r.Index,'run_status']=m['status']
        runs.loc[r.Index,'run_id']=m['run_id']
    for g in ['E1','E2','E3']:
        cfg=read(sd/g/'resolved_config.json')['entropic']
        e=cfg['configurations'][g]
        model=torch.load(f'checkpoints/formal/seed_{seed}/{g}_before.pt',map_location='cpu',weights_only=True)
        for j in range(3):
            d=sd/g/f'layer_{j}'
            z=np.load(d/'solution.npz')
            w,L,P=z['w'],z['Lambda'],z['probability_trace']
            t=pd.read_csv(d/'objective_trace.csv')
            X,Y=cache['X'][j].double(),cache['Y'][j].double()
            n,D=X.shape; M=Y.shape[1]
            loss=float((((X*torch.tensor(w))@torch.tensor(L[:,1:]).T+torch.tensor(L[:,0])-Y)**2).mean())
            l2=e['epsilon_l2']*(L**2).sum()/(D*M)
            ent=e['epsilon_w']*xlogy(w,w).sum()
            err=max(abs(t.iloc[-1][k]-val) for k,val in zip(['mse','l2','entropy_term','total_objective'],[loss,l2,ent,loss+l2+ent]))
            delta=abs(t.total_objective.diff().iloc[-1])
            assert err<1e-9 and delta<=.001 and (t.total_objective.diff().dropna()<=1e-9).all()
            assert np.all(P>=0) and np.allclose(P.sum(1),1,atol=1e-10,rtol=0) and np.array_equal(P[-1],w)
            assert np.flatnonzero(w>1e-8).tolist()==model['ids'][j]
            Z=torch.cat([torch.ones(n,1,dtype=X.dtype),X*torch.tensor(P[-2])],1)
            res=(Z.T@Z+e['epsilon_l2']*n/D*torch.eye(D+1,dtype=X.dtype))@torch.tensor(L.T)-Z.T@Y
            assert res.abs().max()<1e-6 and t.solver_status.iloc[-1]=='CONVERGED_OBJECTIVE'
            math.append(dict(seed=seed,budget=g,layer=j+1,iterations=len(t),mse=loss,l2=l2,entropy=ent,error=err,delta=delta,simplex_error=max(abs(P.sum(1)-1)),ridge_residual=float(res.abs().max()),kept=sum(w>1e-8),status=t.solver_status.iloc[-1]))
        if g=='E3':continue
        for t in range(4):
            for j in range(2):
                def decision(method,base=False):
                    p=sd/f'{g}_dynamic_{method}'
                    z=np.load(p/f'round_{t}_scores.npz')
                    h=pd.read_csv(p/'round_history.csv',float_precision='round_trip').iloc[t]
                    get=lambda k:z[f'layer{j}_{k}']
                    a,b=(h.alpha_base,h.beta_base) if base else (h.alpha,h.beta)
                    ids=get('ids');kept=set(get('keep_ids'));k=len(kept)
                    scores=a*get('l1_norm')+b*get('uniqueness')
                    order=np.argsort(-scores,kind='stable')
                    keep=set(ids[order[:k]])
                    if not base:assert keep==kept
                    ranked=dict(zip(ids,np.argsort(order)+1))
                    return a,b,ranked,keep,scores[order[k-1]],scores[order[k-1]]-scores[order[k]],dict(zip(ids,scores))
                a,b,r,F,cut,margin,score=decision('feedback')
                A,B,u,S,scut,smargin,s0=decision('schedule')
                _,_,q,C,ccut,cmargin,c0=decision('feedback',True)
                rel=a/(a+b);ref=A/(A+B)
                common=r.keys()&u.keys()
                sensitivity.append(dict(seed=seed,budget=g,round=t+1,layer=j+1,alpha=a,beta=b,alpha_base=A,beta_base=B,relative_alpha=rel,relative_alpha_change=rel-ref,relative_change_pct=100*(rel/ref-1),cutoff=cut,margin=margin,schedule_cutoff=scut,schedule_margin=smargin,common_candidates=len(common),changed_ranks=sum(r[i]!=u[i] for i in common),crossing_common=len((F^S)&common),changed_ids=len(F^S),mask_jaccard=len(F&S)/len(F|S),same_input_base_margin=cmargin,direct_score_changes=sum(abs(score[i]-c0[i])>1e-12 for i in r),direct_rank_changes=sum(r[i]!=q[i] for i in r),direct_crossings=len(F^C),direct_jaccard=len(F&C)/len(F|C)))
runs['training_epochs']=runs.ft_epochs.astype(int)
runs.loc[runs.name=='dense','ft_epochs']=0
runs['ft_optimizer_updates']=runs.ft_epochs.astype(int)*1000
save(runs,'run_inventory')
save(pd.DataFrame(math),'solver_verification')
s=pd.DataFrame(sensitivity)
save(s,'feedback_decision_sensitivity')
print(s.groupby('budget')[['direct_score_changes','direct_rank_changes','direct_crossings','changed_ids']].sum())
print(s[s.changed_ids>0][['seed','round','layer','margin','direct_crossings','changed_ids']])
d=pd.read_csv(root/'analysis/noise_all_diagnostics.csv')
truth=np.fromfile('data/MNIST/raw/t10k-labels-idx1-ubyte',dtype='uint8',offset=8)
for r in d.itertuples():
    p=np.load(r.predictions_file)
    assert sha(r.predictions_file)==r.predictions_hash and np.array_equal(p['labels'],truth)
    assert np.array_equal(p['sample_ids'],np.arange(10000)) and np.isclose((p['predicted_classes']==truth).mean(),r.accuracy)
assert len(d)==510
z=d.groupby(['name','seed','sigma']).accuracy.mean().mul(100).rename('accuracy_pct').reset_index()
z['drop_pp']=z.groupby(['name','seed']).accuracy_pct.transform('first')-z.accuracy_pct
z['gap_pp']=z.drop_pp-z.set_index(['seed','sigma']).index.map(z.query("name=='dense'").set_index(['seed','sigma']).drop_pp)
save(z,'robustness_gap_all_methods')
z=z[(z.name.str.startswith('E2'))&(z.name!='E2_before')].copy()
z['method']=z.name.str.replace('E2_','',regex=False).replace({'E2':'Entropic'})
def stats(z,keys,cols):
    a=z.groupby(keys)[cols].agg(['mean','std'])
    a.columns=['_'.join(k) for k in a.columns]
    return a.reset_index()
cols=['accuracy_pct','drop_pp','gap_pp']
save(z.merge(stats(z,['method','sigma'],cols)),'noise_all_methods_e2')
pairs=[]
for i,j in itertools.permutations(z.method.unique(),2):
    diff=z[z.method==i].set_index(['seed','sigma'])[cols]-z[z.method==j].set_index(['seed','sigma'])[cols]
    diff.columns=['accuracy_difference_pp','drop_difference_pp','gap_difference_pp']
    pairs.append(diff.reset_index().assign(left=i,right=j))
pairs=pd.concat(pairs)
save(pairs.merge(stats(pairs,['left','right','sigma'],list(pairs.columns[2:5]))),'noise_paired_differences')
print(pairs.query("left=='dynamic_feedback' and sigma==.3").pivot(index='right',columns='seed',values='accuracy_difference_pp'))
print(z.groupby(['method','sigma']).accuracy_pct.mean().unstack())
