"""Independent artifact reconstruction; no handwritten measured metrics."""
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import torch
from src.utils import file_hash,write_json,read_json,load_model,now

def source_audit() -> None:
    root=Path('third_party/entropic_upstream')
    sha=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    files={str(p):file_hash(p) for p in root.rglob('*') if p.is_file() and '.git' not in p.parts and p.suffix in ('.m','.md')}
    write_json('docs/source_manifest.json',{'timestamp':now(),'repository':'https://github.com/tibaris/EntropicSparsificationNN','commit':sha,'files':files,'license':'top-level MIT; individual SPARTAn headers ASL','paper1_doi':'10.1016/j.patrec.2025.04.025','paper2_doi':'10.1016/j.ins.2025.122845','downloads':read_json('references/download_manifest.json')})

def final_audit(c: dict) -> dict:
    """Reconstruct labels, tensor dimensions, metrics and shared identities from disk."""
    root=Path('results')/c['profile'];out=Path('results/audit')/c['profile'];out.mkdir(parents=True,exist_ok=True);checks=[]
    def check(name,ok,detail):checks.append({'check':name,'pass':bool(ok),'detail':str(detail)})
    splits=Path('data/splits')/c['profile']
    if splits.exists():
        t=np.load(splits/'train_indices.npy');v=np.load(splits/'validation_indices.npy');a=np.load(splits/'calibration_indices.npy')
        check('split_disjoint',not np.intersect1d(t,v).size and np.isin(a,t).all(),f'{len(t)}/{len(v)}/{len(a)}')
    valid=0;models=0;failed=[];incomplete=[]
    for mp in root.glob('seed_*/*/manifest.json'):
        rec=read_json(mp)
        if rec.get('status')!='COMPLETED':failed.append(str(mp));continue
        check('current_config_fingerprint',rec.get('fingerprint',{}).get('config_hash')==c['config_hash'],str(mp))
        check('current_code_fingerprint',rec.get('fingerprint',{}).get('code_hash')==c.get('code_hash'),str(mp))
        for path,h in rec.get('artifacts',{}).items():check('artifact_hash',Path(path).exists() and file_hash(path)==h,path)
        if 'solvers' in rec:
            for j,s in enumerate(rec['solvers']):
                trace=pd.read_csv(mp.parent/f'layer_{j}/objective_trace.csv')
                sol=np.load(mp.parent/f'layer_{j}/solution.npz')
                check('simplex',abs(sol['w'].sum()-1)<1e-8 and sol['w'].min()>=-1e-12,str(mp))
                check('monotone_objective',np.all(np.diff(trace.total_objective)<=1e-9),str(mp))
                check('finite_solver_trace',np.isfinite(trace.select_dtypes('number')).all().all(),str(mp))
                if s['solver_status']!='CONVERGED_OBJECTIVE':incomplete.append(f'{mp}/layer_{j}: {s["solver_status"]}')
        if rec['name'].startswith(('E1_','E2_')):
            group=rec['name'].split('_')[0];em=read_json(mp.parent.parent/group/'manifest.json')
            m=load_model(Path(rec['checkpoint']));e=load_model(Path(em['checkpoint']))
            check('matched_architecture',m.architecture==e.architecture,str(mp));check('shared_pixel_ids',torch.equal(m.ids[0],e.ids[0]),str(mp))
            check('matched_ft_epochs',rec['training']['epochs']==em['training']['epochs'],str(mp))
            check('final_checkpoint_selection',rec['training']['selection']=='final_epoch',str(mp))
        paths=[mp.parent.parent/'evaluation'/rec['name']/'metrics.json']
        if 'before_checkpoint' in rec:paths.append(mp.parent.parent/'evaluation'/(rec['name']+'_before')/'metrics.json')
        for metrics_path in paths:
            if not metrics_path.exists():continue
            from src.analysis import verified_evaluation
            check('verified_evaluation_chain',verified_evaluation(metrics_path.parent,rec,c),str(metrics_path))
            r=read_json(metrics_path);model=load_model(Path(r['checkpoint']));z=np.load(metrics_path.parent/'predictions.npz')
            is_main=metrics_path.parent.name==rec['name']
            if is_main:models+=1
            check('accuracy_from_predictions',abs(np.mean(z['labels']==z['predicted_classes'])-r['accuracy'])<1e-12,str(metrics_path))
            check('correct_sample_ids',np.array_equal(z['sample_ids'],np.arange(10000)),str(metrics_path))
            # Official labels loaded independently from raw dataset, never from predictions.
            from torchvision.datasets import MNIST
            truth=MNIST(c['dataset']['root'],train=False,download=False).targets.numpy()
            check('official_ground_truth',np.array_equal(z['labels'],truth),str(metrics_path))
            params=sum(p.numel() for p in model.parameters());macs=sum(l.weight.shape[0]*l.weight.shape[1] for l in model.layers)
            check('physical_parameters',params==r['parameters'],str(metrics_path));check('macs_flops',macs==r['macs'] and 2*macs==r['linear_flops'],str(metrics_path))
            check('checkpoint_hash',file_hash(r['checkpoint'])==r['checkpoint_hash'],str(metrics_path));check('prediction_hash',file_hash(metrics_path.parent/'predictions.npz')==r['predictions_hash'],str(metrics_path))
            check('finite_metrics',all(np.isfinite(r[k]) for k in ('accuracy','cross_entropy','parameters','macs')),str(metrics_path))
            if rec.get('valid_for_formal') and is_main:valid+=1
            noise=metrics_path.parent/'robustness.csv'
            if noise.exists():
                df=pd.read_csv(noise)
                for row in df.to_dict('records'):
                    z=np.load(row['predictions_file']);acc=np.mean(z['labels']==z['predicted_classes'])
                    check('noise_raw_accuracy',abs(acc-row['accuracy'])<1e-12,row['predictions_file'])
                    check('noise_labels',np.array_equal(z['labels'],truth),row['predictions_file'])
                    check('noise_drop',abs(row['accuracy_drop_pp']-100*(r['accuracy']-row['accuracy']))<1e-8,row['predictions_file'])
                    check('noise_file_hash',file_hash(row['predictions_file'])==row['predictions_hash'],row['predictions_file'])
    expected_per_seed=1+len(c['entropic'].get('groups',c['entropic']['configurations']))+len(c['matched']['budgets'])*len(c['matched']['methods'])
    expected=expected_per_seed*len(c['runtime']['seeds']);missing=max(0,expected-models)
    analysis=root/'analysis'
    def csv(name):
        try:return pd.read_csv(analysis/name)
        except (FileNotFoundError,pd.errors.EmptyDataError):return pd.DataFrame()
    measured=csv('measured_results.csv')
    if len(measured):
        dense=measured[measured.method=='Dense'].set_index('seed')
        for r in measured.itertuples():
            check('literature_measured_separation',r.source_type=='Measured result',r.name)
            d=dense.loc[r.seed]
            check('parameter_reduction',abs(r.parameter_reduction_pct-100*(1-r.parameters/d.parameters))<1e-8,r.name)
            check('mac_reduction',abs(r.mac_reduction_pct-100*(1-r.macs/d.macs))<1e-8,r.name)
            check('accuracy_drop_pp',abs(r.accuracy_drop_pp-100*(d.accuracy-r.accuracy))<1e-8,r.name)
    lat=csv('table8_efficiency.csv')
    if len(lat):
        d=lat[lat.method=='Dense'].set_index(['seed','device','batch_size'])
        for r in lat.itertuples():check('speedup',abs(r.speedup-d.loc[(r.seed,r.device,r.batch_size)].median_ms/r.median_ms)<1e-8,r.name)
    noise=csv('noise_all_diagnostics.csv')
    if len(noise):
        d=noise[noise.method=='Dense'].set_index(['seed','sigma','noise_seed'])
        for r in noise.itertuples():check('robustness_gap',abs(r.robustness_gap_pp-(r.accuracy_drop_pp-d.loc[(r.seed,r.sigma,r.noise_seed)].accuracy_drop_pp))<1e-8,r.name)
    for budget in ('E1','E2'):
        agg=csv(f'table{3 if budget=="E1" else 4}_matched_{budget}.csv')
        if len(agg) and len(measured):
            for r in agg.itertuples():
                vals=measured[(measured.budget==budget)&(measured.role=='matched')&(measured.method==r.method)].accuracy
                check('mean_aggregation',abs(vals.mean()-r.accuracy_mean)<1e-12,r.method)
                check('sample_sd',pd.isna(r.accuracy_sd) if len(vals)==1 else abs(vals.std(ddof=1)-r.accuracy_sd)<1e-12,r.method)
    failures=[x for x in checks if not x['pass']]
    status='FAIL' if failures or not models else 'PASS_WITH_LIMITATIONS'
    result={'status':status,'timestamp':now(),'checks':len(checks),'failed_checks':len(failures),'evaluated_trained_runs':models,'expected_trained_runs':expected,'valid_formal_runs':valid,'missing_runs':missing,'failed_runs':failed,'incomplete_solvers':incomplete,'limitations':['Alternative solver; not paper-exact SPARTAn','ReLU/preprocessing/original FT assumptions','DIR is conditional MLP adaptation','Model-seed sample size limited','Semantic fresh-agent review reported separately'],'details':checks}
    write_json(out/'final_audit.json',result);pd.DataFrame(failures,columns=['check','pass','detail']).to_csv(out/'failed_checks.csv',index=False)
    (out/'final_audit.md').write_text(f'# Final audit: {status}\n\nChecks: {len(checks)}; failed: {len(failures)}; evaluated runs: {models}/{expected}; valid formal: {valid}.\n\nIncomplete solvers: {incomplete}\n\nFailed runs: {failed}\n\n'+ '\n'.join('- '+x for x in result['limitations']),encoding='utf-8')
    # Required stable locations point to the latest audited profile, with explicit profile.
    write_json('results/audit/final_audit.json',{'profile':c['profile'],**result})
    Path('results/audit/final_audit.md').write_text((out/'final_audit.md').read_text(encoding='utf-8'),encoding='utf-8')
    pd.DataFrame(failures,columns=['check','pass','detail']).to_csv('results/audit/failed_checks.csv',index=False)
    print(f'AUDIT {status}: {models}/{expected} trained runs, {len(failures)} failed checks',flush=True)
    return result
