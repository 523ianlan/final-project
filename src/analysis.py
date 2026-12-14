"""Measured-only tabulation, paired statistics and neuron-aligned agreement."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr,kendalltau
from src.utils import read_json,write_json,load_model,file_hash,digest

def verified_run(rec: dict,c: dict) -> bool:
    """Fail closed on stale training metadata or changed checkpoints."""
    fp=rec.get('fingerprint',{})
    if rec.get('status')!='COMPLETED' or fp.get('config_hash')!=c['config_hash'] or fp.get('code_hash')!=c['code_hash']:return False
    return bool(rec.get('artifacts')) and all(Path(p).exists() and file_hash(p)==h for p,h in rec['artifacts'].items())

def verified_evaluation(folder: Path,rec: dict,c: dict) -> bool:
    """Only formalize artifacts from the matching frozen checkpoint evaluation."""
    marker=folder/'evaluation_manifest.json'
    if not marker.exists() or not verified_run(rec,c):return False
    ev=read_json(marker);fp=ev.get('fingerprint',{});r=read_json(folder/'metrics.json')
    key='before_checkpoint' if folder.name.endswith('_before') else 'checkpoint'
    if r.get('checkpoint')!=rec.get(key) or not ev.get('frozen_before_test'):return False
    if not ev.get('noise_complete'):return False
    if folder.parent.parent.name!=f"seed_{rec['model_seed']}":return False
    split_root=Path('data/splits')/c['profile']
    current=digest({n:file_hash(split_root/f'{n}_indices.npy') for n in ('train','validation','calibration')})
    if rec['fingerprint']['split_hash']!=current:return False
    seed_dir=folder.parent.parent
    for name,h in rec['fingerprint']['dependencies'].items():
        source=seed_dir/('dense' if name=='dense' else rec['name'].split('_')[0])/'manifest.json'
        if not source.is_file():return False
        parent=read_json(source)
        if parent.get('status')!='COMPLETED':return False
        file=Path(parent['checkpoint' if name=='dense' else 'before_checkpoint'])
        if not file.exists() or file_hash(file)!=h:return False
    expected={'checkpoint_hash':file_hash(r['checkpoint']),'config_hash':c['config_hash'],'code_hash':c['code_hash'],'split_hash':rec['fingerprint']['split_hash']}
    return fp==expected and bool(ev.get('artifacts')) and all(Path(p).exists() and file_hash(p)==h for p,h in ev['artifacts'].items())
from src.pruning.dynamic import scores,topk

def table(df: pd.DataFrame,path: Path) -> None:
    path.parent.mkdir(parents=True,exist_ok=True);df.to_csv(path.with_suffix('.csv'),index=False)
    path.with_suffix('.md').write_text(df.to_markdown(index=False,floatfmt='.5g') if len(df) else 'No completed valid runs.\n',encoding='utf-8')

def summary(df: pd.DataFrame,keys: list,values: list) -> pd.DataFrame:
    """One row per model seed before aggregation; sample SD, singleton N/A."""
    rows=[]
    if not len(df):return pd.DataFrame()
    for key,g in df.groupby(keys,dropna=False):
        key=key if isinstance(key,tuple) else (key,);r=dict(zip(keys,key));r['seed_count']=g.seed.nunique()
        for v in values:r[v+'_mean']=g[v].mean();r[v+'_sd']=g[v].std(ddof=1)
        rows.append(r)
    return pd.DataFrame(rows)

def agreement(c: dict,root: Path,out: Path) -> pd.DataFrame:
    """Dense initial scores compared in original hidden-neuron coordinates."""
    from src.data import prepare
    paths=list(root.glob('seed_*/E*/layer_1/solution.npz'))
    if not paths:return pd.DataFrame()
    data=prepare(c);rows=[]
    for seed_dir in sorted(root.glob('seed_*')):
        dm=seed_dir/'dense/manifest.json'
        if not dm.exists() or not verified_run(read_json(dm),c):continue
        seed=int(seed_dir.name.split('_')[1]);m=load_model(Path(read_json(dm)['checkpoint']),c['runtime']['device']);sc=scores(m,data['calibration'],c['dynamic'])
        for group in ('E1','E2','E3'):
            mp=seed_dir/group/'manifest.json'
            if not mp.exists() or not verified_run(read_json(mp),c):continue
            for j in (0,1):
                f=seed_dir/group/f'layer_{j+1}/solution.npz'
                if not f.exists():continue
                p=np.load(f)['w'];k=int((p>c['entropic']['threshold']).sum())
                vals={'entropy':p,'l1':sc[j]['l1_norm'].cpu().numpy(),'pearson_uniqueness':sc[j]['uniqueness'].cpu().numpy()}
                for a,b in itertools.combinations(vals,2):
                    x,y=vals[a],vals[b];constant=np.ptp(x)==0 or np.ptp(y)==0
                    A=set(np.argsort(-x,kind='stable')[:k]);B=set(np.argsort(-y,kind='stable')[:k])
                    rows.append({'seed':seed,'layer':j+1,'group':group,'score_pair':a+' vs '+b,'spearman':np.nan if constant else spearmanr(x,y).statistic,'kendall_tau_b':np.nan if constant else kendalltau(x,y,variant='b').statistic,'topk_overlap':len(A&B)/k if k else np.nan,'jaccard':len(A&B)/len(A|B) if A|B else np.nan,'k':k,'tie_proportion_a':1-len(np.unique(x))/len(x),'tie_proportion_b':1-len(np.unique(y))/len(y),'zero_probabilities':int((p==0).sum()),'valid_for_formal':read_json(mp).get('valid_for_formal',False)})
    df=pd.DataFrame(rows);table(df,out/'importance_agreement');return df

def analyze(c: dict) -> dict:
    root=Path('results')/c['profile'];out=root/'analysis';out.mkdir(parents=True,exist_ok=True)
    rows=[];noise=[];timing=[];runs=[];overlaps=[];rejected=[]
    for seed_dir in sorted(root.glob('seed_*')):
        seed=int(seed_dir.name.split('_')[1])
        for mp in seed_dir.glob('*/manifest.json'):
            rec=read_json(mp);runs.append({'seed':seed,'name':mp.parent.name,'status':rec.get('status'),'valid_for_formal':rec.get('valid_for_formal',False),'error':rec.get('error',''),'solver_status':';'.join(s['solver_status'] for s in rec.get('solvers',[]))})
        for p in (seed_dir/'evaluation').glob('*/metrics.json'):
            name=p.parent.name;parent_name=name.removesuffix('_before');mp=seed_dir/parent_name/'manifest.json'
            if not mp.exists():continue
            rec=read_json(mp)
            if not verified_evaluation(p.parent,rec,c):
                rejected.append({'path':str(p),'reason':'stale/incomplete run, fingerprint mismatch, or missing/changed artifact'});continue
            r=read_json(p);budget=name.split('_')[0] if name.startswith('E') else 'Dense'
            if name=='dense':method='Dense';role='baseline'
            elif '_' not in name:method='Entropic';role='original_ft_assumed'
            elif name.endswith('_before'):method='Entropic';role='before_ft'
            else:method=name[len(budget)+1:];role='matched'
            row={'seed':seed,'name':name,'budget':budget,'method':method,'role':role,'valid_for_formal':rec.get('valid_for_formal',False),**{k:v for k,v in r.items() if k!='source_type'},'source_type':'Measured result',
                 'solver_seconds':rec.get('solver_seconds',0),'activation_seconds':rec.get('activation_seconds',0),'scoring_seconds':rec.get('scoring_seconds',0),'reconstruction_seconds':rec.get('reconstruction_seconds',0),'ft_seconds':0 if role=='before_ft' else rec.get('training',{}).get('ft_seconds',0),'ft_epochs':0 if role=='before_ft' else rec.get('training',{}).get('epochs',0),'shared_preprocessing_seconds':rec.get('shared_preprocessing_seconds',0)}
            row['conditional_cost_seconds']=row['scoring_seconds']+row['solver_seconds']+row['activation_seconds']+row['reconstruction_seconds']+row['ft_seconds'];rows.append(row)
            if role=='original_ft_assumed' and budget in c['matched']['budgets'] and rec.get('matched_checkpoint_shared'):
                rows.append({**row,'role':'matched','method':'Entropic','checkpoint_shared_with':'original_ft_assumed'})
            nf=p.parent/'robustness.csv'
            if nf.exists():
                for nr in pd.read_csv(nf).to_dict('records'):noise.append({'seed':seed,'name':name,'budget':budget,'method':method,'role':role,'valid_for_formal':rec.get('valid_for_formal',False),**nr})
            lf=p.parent/'latency.csv'
            if lf.exists():
                for lr in pd.read_csv(lf).to_dict('records'):timing.append({'seed':seed,'name':name,'budget':budget,'method':method,'role':role,'valid_for_formal':rec.get('valid_for_formal',False),**lr})
        for group in c['matched']['budgets']:
            for t in range(c['dynamic']['rounds']):
                a=seed_dir/(group+'_dynamic_schedule')/f'round_{t}_scores.npz';b=seed_dir/(group+'_dynamic_feedback')/f'round_{t}_scores.npz'
                if a.exists() and b.exists():
                    ma=a.parent/'manifest.json';mb=b.parent/'manifest.json'
                    if not ma.exists() or not mb.exists():continue
                    ra,rb=read_json(ma),read_json(mb)
                    if not verified_run(ra,c) or not verified_run(rb,c):continue
                    if c['profile']=='formal' and not (ra.get('valid_for_formal') and rb.get('valid_for_formal')):continue
                    A=np.load(a);B=np.load(b)
                    for j in (0,1):
                        x=set(A[f'layer{j}_keep_ids']);y=set(B[f'layer{j}_keep_ids']);overlaps.append({'seed':seed,'budget':group,'round':t,'layer':j+1,'jaccard':len(x&y)/len(x|y),'identical':x==y,'changed_ids':len(x^y)})
    table(pd.DataFrame(rejected),out/'rejected_evaluations')
    df=pd.DataFrame(rows);run_df=pd.DataFrame(runs);table(run_df,out/'research_audit');table(pd.DataFrame(overlaps),out/'feedback_mask_overlap')
    if not len(df) or not set(df.seed).issubset(set(df[df.method=='Dense'].seed)):
        write_json(out/'analysis_manifest.json',{'status':'INVALID','reason':'No verified evaluations or missing dense reference','valid_formal_rows':0})
        raise RuntimeError('No verified evaluations or missing dense reference. Prior reports are historical only.')
    dense=df[df.method=='Dense'].set_index('seed')
    for i,r in df.iterrows():
        d=dense.loc[r.seed];df.loc[i,'parameter_reduction_pct']=100*(1-r.parameters/d.parameters);df.loc[i,'mac_reduction_pct']=100*(1-r.macs/d.macs);df.loc[i,'accuracy_drop_pp']=100*(d.accuracy-r.accuracy)
    table(df,out/'all_measured_diagnostics');valid=df[df.valid_for_formal] if c['profile']=='formal' else df.iloc[0:0]
    table(valid,out/'measured_results');rep=valid[valid.role.isin(['baseline','before_ft','original_ft_assumed'])];table(rep,out/'table1_replication')
    lit=pd.read_csv('references/paper1/reference_results.csv');comparison=[]
    for r in rep[rep.role.isin(['baseline','original_ft_assumed'])].to_dict('records'):
        lr=lit[lit.method==r['budget']].iloc[0]
        comparison.append({'seed':r['seed'],'method':r['budget'],'paper_architecture':lr.architecture,'measured_architecture':r['architecture'],'paper_parameters':lr.parameters,'measured_parameters':r['parameters'],'paper_accuracy':lr.accuracy_after,'measured_accuracy':r['accuracy'],'difference_pp':100*(r['accuracy']-lr.accuracy_after),'reproduction_status':'Alternative solver + assumptions; not exact replication'})
    table(pd.DataFrame(comparison),out/'table2_literature_comparison')
    matched=valid[valid.role=='matched']
    for n,b in ((3,'E1'),(4,'E2')):
        sub=matched[matched.budget==b];table(sub,out/f'table{n}_matched_{b}_per_seed')
        table(summary(sub,['budget','method'],['accuracy','parameters','macs','accuracy_drop_pp','conditional_cost_seconds','shared_preprocessing_seconds']),out/f'table{n}_matched_{b}')
    pairs=[('static_fusion','l1_only'),('static_fusion','pearson_only'),('dynamic_schedule','static_fusion'),('dynamic_feedback','dynamic_schedule'),('dynamic_feedback','Entropic')];pair_rows=[]
    for budget in c['matched']['budgets']:
        sub=matched[matched.budget==budget]
        for a,b in pairs:
            for seed in sub.seed.unique():
                A=sub[(sub.seed==seed)&(sub.method==a)];B=sub[(sub.seed==seed)&(sub.method==b)]
                if len(A)==1 and len(B)==1:pair_rows.append({'seed':seed,'budget':budget,'comparison':a+' - '+b,'difference_pp':100*(A.iloc[0].accuracy-B.iloc[0].accuracy),'additional_seconds':A.iloc[0].conditional_cost_seconds-B.iloc[0].conditional_cost_seconds})
    paired=pd.DataFrame(pair_rows);table(paired,out/'paired_differences')
    table(summary(paired,['budget','comparison'],['difference_pp','additional_seconds']) if len(paired) else pd.DataFrame(),out/'table5_ablation')
    nd=pd.DataFrame(noise)
    if len(nd):
        dense_noise=nd[nd.method=='Dense'].set_index(['seed','sigma','noise_seed'])
        nd['robustness_gap_pp']=[r.accuracy_drop_pp-dense_noise.loc[(r.seed,r.sigma,r.noise_seed)].accuracy_drop_pp for r in nd.itertuples()]
        table(nd,out/'noise_all_diagnostics');nv=nd[nd.valid_for_formal] if c['profile']=='formal' else nd.iloc[0:0]
        # First average repeated noises within a model seed, THEN aggregate model seeds.
        per=nv.groupby(['seed','name','budget','method','role','sigma'],as_index=False)[['accuracy','accuracy_drop_pp','robustness_gap_pp','cross_entropy']].mean()
        table(per,out/'noise_per_model_seed');table(summary(per,['name','budget','method','role','sigma'],['accuracy','accuracy_drop_pp','robustness_gap_pp']),out/'table6_robustness')
    td=pd.DataFrame(timing)
    if len(td):
        dt=td[td.method=='Dense'].set_index(['seed','device','batch_size']);td['speedup']=[dt.loc[(r.seed,r.device,r.batch_size)].median_ms/r.median_ms for r in td.itertuples()]
        table(td,out/'latency_all_diagnostics');table(td[td.valid_for_formal] if c['profile']=='formal' else td.iloc[0:0],out/'table8_efficiency')
    ag=agreement(c,root,out);table(ag[ag.valid_for_formal] if len(ag) and c['profile']=='formal' else pd.DataFrame(),out/'table7_importance_agreement')
    table(run_df,out/'table9_research_audit')
    if len(valid) and len(td):
        from scripts.evidence_tables import enrich
        enrich(root,valid,td[td.valid_for_formal],paired,c)
    sources={str(p):file_hash(p) for p in root.glob('seed_*/evaluation/*/metrics.json')}
    write_json(out/'analysis_manifest.json',{'source_type':'Measured result','sources':sources,'raw_rows':len(df),'valid_formal_rows':len(valid),'seed_count':valid.seed.nunique(),'aggregation':'sample SD ddof=1; noises averaged within model seed; no significance claims'})
    return {'models':len(df),'valid':len(valid)}
