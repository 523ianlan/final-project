"""Auditable staged execution with dependency-aware reuse and failure records."""
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import traceback
import numpy as np
import pandas as pd
import torch
from src.utils import seed_all,write_json,read_json,now,file_hash,save_model,load_model,digest
from src.models import MLP,compact,masked_forward
from src.training import train,evaluate
from src.pruning.entropic import solve
from src.pruning.dynamic import scores,weights,feedback,targets,topk
from src.evaluation import assess,robustness

class Runner:
    def __init__(self,c: dict,data: dict,environment: dict,resume: bool):
        self.c=c;self.data=data;self.environment=environment;self.resume=resume
        self.root=Path(c['project']['output_dir'])/c['profile'];self.start=perf_counter()

    def execute(self,seed: int,name: str,deps: dict,fn) -> dict | None:
        """Only reuse a run with matching protocol, source, dependencies and artifacts."""
        c=self.c;out=self.root/f'seed_{seed}'/name;out.mkdir(parents=True,exist_ok=True)
        stamp={'config_hash':c['config_hash'],'code_hash':c['code_hash'],'split_hash':self.data['split_hash'],'dependencies':deps}
        mp=out/'manifest.json'
        if self.resume and mp.exists():
            old=read_json(mp)
            if old.get('status')=='COMPLETED' and old.get('fingerprint')==stamp and all(Path(p).exists() and file_hash(p)==h for p,h in old.get('artifacts',{}).items()):
                print(f'REUSE {seed} {name}',flush=True);return old
        if perf_counter()-self.start>c['runtime']['total_budget_minutes']*60:
            write_json(mp,{'status':'INCOMPLETE','reason':'overall wall-time budget','fingerprint':stamp,'run_id':f'{seed}/{name}'});return None
        record={'run_id':f'{seed}/{name}','model_seed':seed,'name':name,'status':'RUNNING','start_time':now(),'fingerprint':stamp,'environment':self.environment,'solver_backend':c['entropic']['backend'],'calibration_indices_hash':self.data['hashes']['calibration']}
        write_json(mp,record);write_json(out/'resolved_config.json',c)
        try:
            result=fn(out)
            record.update(result);record['status']=result.get('status','COMPLETED');record['end_time']=now()
            record['artifacts']={str(p):file_hash(p) for p in out.rglob('*') if p.is_file() and p.name!='manifest.json'}
            if record.get('checkpoint'):record['artifacts'][record['checkpoint']]=file_hash(record['checkpoint'])
            if record.get('before_checkpoint'):record['artifacts'][record['before_checkpoint']]=file_hash(record['before_checkpoint'])
            write_json(mp,record);return record
        except Exception as e:
            record.update(status='FAILED',error=str(e),traceback=traceback.format_exc(),end_time=now(),last_successful_stage='see saved intermediate files')
            write_json(mp,record);print(record['traceback'],flush=True);return None

    def ckpt(self,seed: int,name: str) -> Path:
        return Path(self.c['project']['checkpoint_dir'])/self.c['profile']/f'seed_{seed}'/(name+'.pt')

    def baseline(self,seed: int) -> dict | None:
        def work(out):
            c=self.c;seed_all(seed);m=MLP(c['model']['architecture']).to(c['runtime']['device']);cfg=c['baseline']
            m,meta=train(m,self.data,cfg['epochs'],cfg['learning_rate'],cfg['batch_size'],seed,out,baseline=True,step_size=cfg['step_size'],gamma=cfg['gamma'])
            p=self.ckpt(seed,'dense_best');save_model(p,m,meta);save_model(self.ckpt(seed,'dense_last'),load_model(out/'last.pt'),meta)
            val=evaluate(m,self.data['validation'])['accuracy']
            return {'checkpoint':str(p),'validation_accuracy':val,'training':meta,'valid_for_formal':self.c['profile']=='formal' and val>=.97,'baseline_warning':val<.97}
        return self.execute(seed,'dense',{},work)

    def entropic(self,seed: int,dense_record: dict,group: str) -> dict | None:
        c=self.c;dense_path=Path(dense_record['checkpoint'])
        def work(out):
            seed_all(seed);m=load_model(dense_path,c['runtime']['device']);t=perf_counter()
            cache=out.parent/'dense_activations.pt'
            cache_key=digest({'dense':file_hash(dense_path),'calibration':self.data['hashes']['calibration']})
            if cache.exists():
                cached=torch.load(cache,map_location=c['runtime']['device'],weights_only=True)
            else:cached={}
            if cached.get('key')==cache_key:X,Y=cached['X'],cached['Y']
            else:
                with torch.no_grad():X,Y=m.activations(self.data['calibration'])
                torch.save({'key':cache_key,'X':[x.cpu() for x in X],'Y':[y.cpu() for y in Y]},cache)
            activation_seconds=perf_counter()-t
            # Independent dense teacher activations shared across all layers.
            solutions=[]
            for j,(x,y) in enumerate(zip(X,Y)):
                sol=solve(x,y,**{'ew':c['entropic']['configurations'][group]['epsilon_w'],'el2':c['entropic']['configurations'][group]['epsilon_l2']},c=c['entropic'],out=out/f'layer_{j}')
                solutions.append(sol);print(f'{seed} {group} layer{j} {sol["metadata"]}',flush=True)
            keeps=[torch.where(s['w']>c['entropic']['threshold'])[0] for s in solutions]+[torch.arange(10,device=X[0].device)]
            effective=[s['effective'] for s in solutions];t=perf_counter();pruned=compact(m,keeps,effective)
            with torch.no_grad():
                error=float((pruned(self.data['calibration'][:32])-masked_forward(m,self.data['calibration'][:32],keeps,effective)).abs().max())
            if error>1e-4:raise ArithmeticError(f'Compact equivalence failure {error}')
            reconstruction_seconds=perf_counter()-t
            before=self.ckpt(seed,group+'_before');save_model(before,pruned)
            val_before=evaluate(pruned,self.data['validation'])['accuracy']
            fitted,ft=train(pruned,self.data,c['entropic']['original_finetuning_epochs'],c['matched']['learning_rate'],c['matched']['batch_size'],seed+700,out/'finetune',reset_every=c['matched']['optimizer_reset_every_epochs'])
            after=self.ckpt(seed,group+'_original');save_model(after,fitted,ft)
            converged=all(s['metadata']['solver_status']=='CONVERGED_OBJECTIVE' for s in solutions)
            return {'checkpoint':str(after),'before_checkpoint':str(before),'before_checkpoint_hash':file_hash(before),'architecture':fitted.architecture,'validation_before':val_before,'validation_after':evaluate(fitted,self.data['validation'])['accuracy'],
                    'solvers':[s['metadata'] for s in solutions],'solver_seconds':sum(s['metadata']['seconds'] for s in solutions),'activation_seconds':activation_seconds,'reconstruction_seconds':reconstruction_seconds,'equivalence_max_error':error,'training':ft,
                    'solver_converged':converged,'valid_for_formal':converged and self.c['profile']=='formal','original_ft_fidelity':'ASSUMED 8 epochs','matched_checkpoint_shared':c['entropic']['original_finetuning_epochs']==c['dynamic']['rounds']*c['matched']['epochs_per_round']}
        return self.execute(seed,group,{'dense':file_hash(dense_path)},work)

    def matched(self,seed: int,dense_record: dict,entropy_record: dict,group: str,method: str) -> dict | None:
        c=self.c;dense_path=Path(dense_record['checkpoint']);ep=Path(entropy_record['before_checkpoint'])
        def work(out):
            seed_all(seed);dense=load_model(dense_path,c['runtime']['device']);ent=load_model(ep,c['runtime']['device']);dev=c['runtime']['device']
            val_dense=evaluate(dense,self.data['validation'])['accuracy']
            keeps=[ent.ids[0],torch.arange(500,device=dev),torch.arange(300,device=dev),torch.arange(10,device=dev)]
            m=compact(dense,keeps);input_val=evaluate(m,self.data['validation'])['accuracy'];prev=input_val
            widths=[targets(a,b,c['dynamic']['rounds']) for a,b in zip(dense.architecture[1:3],ent.architecture[1:3])]
            factors=(1.,1.);history=[];ft_seconds=0.;score_seconds=0.;reconstruction_seconds=0.
            for t in range(c['dynamic']['rounds']):
                start=perf_counter();sc=scores(m,self.data['calibration'],c['dynamic']);a,b,base_a,base_b=weights(method,t,{**c['dynamic'],'static_alpha':c['matched']['static_alpha'],'static_beta':c['matched']['static_beta']},factors)
                keep_hidden=[topk(a*s['l1_norm']+b*s['uniqueness'],widths[j][t]) for j,s in enumerate(sc)]
                score_seconds+=perf_counter()-start
                arrays={}
                for j,s in enumerate(sc):
                    arrays.update({f'layer{j}_{k}':v.cpu().numpy() for k,v in s.items() if isinstance(v,torch.Tensor)})
                    arrays[f'layer{j}_ids']=m.ids[j+1].cpu().numpy();arrays[f'layer{j}_keep_ids']=m.ids[j+1][keep_hidden[j]].cpu().numpy()
                np.savez_compressed(out/f'round_{t}_scores.npz',**arrays)
                start=perf_counter();m=compact(m,[torch.arange(m.architecture[0],device=dev),*keep_hidden,torch.arange(10,device=dev)]);reconstruction_seconds+=perf_counter()-start
                pruned_val=evaluate(m,self.data['validation'])['accuracy']
                m,ft=train(m,self.data,c['matched']['epochs_per_round'],c['matched']['learning_rate'],c['matched']['batch_size'],seed+700+t,out/f'round_{t}',reset_every=c['matched']['optimizer_reset_every_epochs']);ft_seconds+=ft['ft_seconds']
                current=evaluate(m,self.data['validation'])['accuracy'];next_factors,delta=feedback(prev,current,factors,c['dynamic']['gamma'])
                history.append({'round':t,'alpha_base':base_a,'beta_base':base_b,'alpha':a,'beta':b,'alpha_relative':a/(a+b),'beta_relative':b/(a+b),'factor_alpha':factors[0],'factor_beta':factors[1],'delta':delta,'validation_previous':prev,'validation_after_pruning':pruned_val,'validation_after_ft':current,'width1':m.architecture[1],'width2':m.architecture[2],'zero_variance1':sc[0]['zero_variance'],'zero_variance2':sc[1]['zero_variance'],'constant_l1_1':sc[0]['constant_l1'],'constant_pc_1':sc[0]['constant_pc'],'constant_l1_2':sc[1]['constant_l1'],'constant_pc_2':sc[1]['constant_pc']})
                if method=='dynamic_feedback':factors=next_factors
                prev=current;pd.DataFrame(history).to_csv(out/'round_history.csv',index=False)
            assert m.architecture==ent.architecture and torch.equal(m.ids[0],ent.ids[0])
            path=self.ckpt(seed,group+'_'+method);save_model(path,m)
            return {'checkpoint':str(path),'architecture':m.architecture,'validation_dense':val_dense,'validation_input_restricted':input_val,'training':{'epochs':c['dynamic']['rounds']*c['matched']['epochs_per_round'],'ft_seconds':ft_seconds,'selection':'final_epoch'},'scoring_seconds':score_seconds,'reconstruction_seconds':reconstruction_seconds,'shared_preprocessing_seconds':entropy_record['solver_seconds']+entropy_record['activation_seconds']+entropy_record['reconstruction_seconds'],'valid_for_formal':entropy_record['valid_for_formal'],'conditional_comparison':True,'fallback_enabled':False}
        return self.execute(seed,group+'_'+method,{'dense':file_hash(dense_path),'entropic':file_hash(ep)},work)

    def records(self,seed: int) -> list:
        records=[]
        for p in (self.root/f'seed_{seed}').glob('*/manifest.json'):
            r=read_json(p);f=r.get('fingerprint',{})
            if r.get('status')!='COMPLETED':continue
            if f.get('config_hash')!=self.c['config_hash'] or f.get('code_hash')!=self.c['code_hash'] or f.get('split_hash')!=self.data['split_hash']:continue
            if not all(Path(q).exists() and file_hash(q)==h for q,h in r.get('artifacts',{}).items()):continue
            records.append(r)
        return records

    def evaluate_all(self,seed: int,noise: bool=True) -> None:
        """Training is complete before opening test outputs; never feeds decisions back."""
        c=self.c
        for record in self.records(seed):
            items=[(record['name'],Path(record['checkpoint']))]
            if 'before_checkpoint' in record:items.append((record['name']+'_before',Path(record['before_checkpoint'])))
            for name,path in items:
                out=self.root/f'seed_{seed}'/'evaluation'/name;out.mkdir(parents=True,exist_ok=True)
                marker=out/'evaluation_manifest.json';stamp={'checkpoint_hash':file_hash(path),'config_hash':c['config_hash'],'code_hash':c['code_hash'],'split_hash':self.data['split_hash']}
                if self.resume and marker.exists():
                    old=read_json(marker)
                    if old.get('fingerprint')==stamp and old.get('noise_complete')==noise and all(Path(p).exists() and file_hash(p)==h for p,h in old.get('artifacts',{}).items()):continue
                model=load_model(path,c['runtime']['device']);assess(model,self.data,c,out,path)
                if noise:robustness(model,self.data,c,out)
                write_json(marker,{'fingerprint':stamp,'noise_complete':noise,'valid_for_formal':record['valid_for_formal'],'frozen_before_test':True,'artifacts':{str(p):file_hash(p) for p in out.iterdir() if p.is_file() and p!=marker}})

    def run(self,stage: str) -> None:
        for seed in self.c['runtime']['seeds']:
            if stage in ('robustness','evaluation'):
                self.evaluate_all(seed,noise=True);continue
            dense=self.baseline(seed)
            if dense is None:continue
            if stage=='baseline':continue
            if self.c['profile']=='formal' and dense.get('baseline_warning'):raise RuntimeError('Dense validation below .97; investigate before pruning')
            for group in self.c['entropic'].get('groups',list(self.c['entropic']['configurations'])):
                if self.c.get('selected_budget') and group!=self.c['selected_budget']:continue
                e=self.entropic(seed,dense,group)
                if e is None or stage=='entropic':continue
                if group in self.c['matched']['budgets']:
                    for method in self.c['matched']['methods']:
                        if self.c.get('selected_method') and method!=self.c['selected_method']:continue
                        self.matched(seed,dense,e,group,method)
            if stage=='all':self.evaluate_all(seed)
