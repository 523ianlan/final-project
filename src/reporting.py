"""Figures, Traditional-Chinese report and editable slides from saved evidence."""
from pathlib import Path
import json, shutil, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.utils import read_json,write_json,file_hash

def read_csv(path: Path) -> pd.DataFrame:
    try:return pd.read_csv(path)
    except (FileNotFoundError,pd.errors.EmptyDataError):return pd.DataFrame()

def figures(c: dict) -> list:
    """Plot saved tables/NPZ only; register source hashes per figure."""
    root=Path('results')/c['profile'];a=root/'analysis';out=a/'figures';out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
    entries=[]
    def save(fig,num,title,sources,caption):
        stem=f'figure_{num:02d}';fig.suptitle(title,fontsize=15);fig.tight_layout(rect=[0,0,1,.95])
        for ext in c['report']['formats']:fig.savefig(out/(stem+'.'+ext),dpi=c['report']['dpi'],bbox_inches='tight')
        plt.close(fig);entries.append({'number':num,'title':title,'path':str(out/(stem+'.png')),'caption_zh':caption,'sources':{str(p):file_hash(p) for p in sources if Path(p).exists()}})
    histories=list(root.glob('seed_*/dense/training_history.csv'))
    if histories:
        fig,ax=plt.subplots(1,2,figsize=(11,4))
        for p in histories:
            h=read_csv(p);label=p.parent.parent.name
            ax[0].plot(h.epoch,h.train_loss,label=label+' train');ax[0].plot(h.epoch,h.validation_loss,'--',label=label+' val')
            ax[1].plot(h.epoch,100*h.train_accuracy,label=label+' train');ax[1].plot(h.epoch,100*h.validation_accuracy,'--',label=label+' val')
        for x in ax:x.set_xlabel('Epoch');x.legend(fontsize=7)
        ax[0].set_ylabel('Cross entropy');ax[1].set_ylabel('Accuracy (%)');save(fig,1,'Dense baseline learning curves',histories,'各 seed 的 training/validation 曲線；模型只依 validation 選擇。')
    traces=list(root.glob('seed_*/E*/layer_*/objective_trace.csv'))
    for num,col,title in [(2,'total_objective','Entropic objective convergence'),(3,'shannon_entropy','Shannon entropy evolution')]:
        if traces:
            fig,axs=plt.subplots(1,3,figsize=(13,4))
            for p in traces:
                h=read_csv(p);j=int(p.parent.name.split('_')[1]);label=p.parent.parent.parent.name+'/'+p.parent.parent.name
                status=h.solver_status.iloc[-1];axs[j].plot(h.iteration,h[col],label=label+(' [incomplete]' if status!='CONVERGED_OBJECTIVE' else ''))
            for j,x in enumerate(axs):x.set_title(f'Linear {j+1}');x.set_xlabel('Alternating iteration');x.set_ylabel(col);x.legend(fontsize=5)
            save(fig,num,title,traces,'完整 trace，未收斂曲線明示 incomplete。Objective 下降不表示 entropy 每步必降。')
    solutions=list(root.glob('seed_*/E*/layer_*/solution.npz'))
    if solutions:
        fig,axs=plt.subplots(1,3,figsize=(13,4))
        for p in solutions:
            w=np.load(p)['w'];j=int(p.parent.name.split('_')[1]);axs[j].plot(np.sort(w)[::-1],label=p.parent.parent.parent.name+'/'+p.parent.parent.name+f' ({(w>1e-8).sum()})')
        for j,x in enumerate(axs):x.set_title(f'Linear {j+1} inputs');x.set_yscale('symlog',linthresh=1e-8);x.set_xlabel('Sorted feature rank');x.set_ylabel('Probability');x.legend(fontsize=5)
        save(fig,4,'Learned feature probabilities (retained count in legend)',solutions,'只以 w>1e-8 決定保留；圖中的排序不改變 original neuron IDs。')
    df=read_csv(a/'measured_results.csv')
    if len(df):
        rep=df[df.role.isin(['baseline','original_ft_assumed'])]
        fig,ax=plt.subplots(figsize=(9,4))
        for r in rep.itertuples():ax.plot(range(4),list(map(int,r.architecture.split('-'))),marker='o',label=f'{r.seed}/{r.budget}')
        ax.set_xticks(range(4),['Pixels','Hidden 1','Hidden 2','Classes']);ax.set_ylabel('Width');ax.legend(fontsize=7);save(fig,5,'Measured compact architectures',[a/'measured_results.csv'],'每個 seed 保留自己的整數架構，不將平均寬度當實際模型。')
        fig,ax=plt.subplots(figsize=(8,5))
        for (method,role),g in df[df.role!='before_ft'].groupby(['method','role']):ax.scatter(g.parameter_reduction_pct,100*g.accuracy,label=method+'/'+role,s=30)
        lit=read_csv(Path('references/paper1/reference_results.csv'));ax.scatter(100*(1-lit.parameters/545810),100*lit.accuracy_after,marker='x',c='black',s=70,label='Literature reference')
        ax.set_xlabel('Physical parameter reduction (%)');ax.set_ylabel('Test accuracy (%)');ax.legend(fontsize=6,loc='best');save(fig,6,'Accuracy and structured compression',[a/'measured_results.csv',Path('references/paper1/reference_results.csv')],'文獻只以不同 marker 參考；替代 solver 與假設設定限制精確重現主張。')
    rounds=list(root.glob('seed_*/E*_dynamic_feedback/round_history.csv'))
    if rounds:
        fig,axs=plt.subplots(1,2,figsize=(11,4))
        for p in rounds:
            h=read_csv(p);lab=p.parent.parent.name+'/'+p.parent.name
            axs[0].plot(h['round'],h.alpha,label=lab+' alpha');axs[0].plot(h['round'],h.beta,'--',label=lab+' beta')
            axs[1].plot(h['round'],h.alpha-h.alpha_base,label=lab+' alpha delta');axs[1].plot(h['round'],h.beta-h.beta_base,'--',label=lab+' beta delta')
        axs[0].plot(h['round'],h.alpha_base,':k',label='Base alpha')
        axs[0].plot(h['round'],h.beta_base,'-.k',label='Base beta')
        for x in axs:x.set_xlabel('Round (zero based)');x.legend(fontsize=5)
        axs[0].set_ylabel('Actual coefficient');axs[1].set_ylabel('Actual - base coefficient');save(fig,7,'Dynamic feedback and base schedule difference',rounds,'右圖直接顯示 feedback 與 base schedule 差異；係數改變不等於 mask 改變。')
    rh=list(root.glob('seed_*/E*_*/round_history.csv'))
    if rh:
        fig,axs=plt.subplots(1,2,figsize=(12,4))
        for p in rh:
            h=read_csv(p);j=0 if p.parent.name.startswith('E1_') else 1
            seq=np.column_stack([h.validation_previous,h.validation_after_pruning,h.validation_after_ft]).ravel()*100
            axs[j].plot(np.arange(len(seq)),seq,label=p.parent.parent.name+'/'+p.parent.name)
        for j,x in enumerate(axs):
            x.set_title(f'E{j+1}');x.set_xlabel('Round stages: pre / pruned / recovered');x.set_ylabel('Validation accuracy (%)')
            if x.lines:x.legend(fontsize=5)
        save(fig,8,'Pruning and fixed-budget recovery',rh,'每輪呈現剪枝前、剪枝後、微調後 validation accuracy；主 checkpoint 為最終架構最後 epoch。')
    matched=df[df.role=='matched'] if len(df) else pd.DataFrame()
    if len(matched):
        fig,axs=plt.subplots(1,2,figsize=(12,4))
        for j,b in enumerate(['E1','E2']):
            sub=matched[matched.budget==b];labels=sorted(sub.method.unique())
            for k,m in enumerate(labels):
                y=100*sub[sub.method==m].accuracy;axs[j].scatter(np.repeat(k,len(y)),y,s=20);axs[j].plot([k-.15,k+.15],[y.mean()]*2,color='black')
                if len(y)>1:axs[j].errorbar(k,y.mean(),yerr=y.std(ddof=1),color='black',capsize=3)
            axs[j].set_xticks(range(len(labels)),labels,rotation=35,ha='right',fontsize=7);axs[j].set_title(b);axs[j].set_ylabel('Test accuracy (%)')
        save(fig,9,'Conditional matched architecture comparison',[a/'measured_results.csv'],'點為各模型 seed，橫線為平均；n>1 時才畫 sample SD，所有方法共享 Entropic pixel mask。')
    lat=read_csv(a/'table8_efficiency.csv')
    if len(lat):
        lat=lat[lat.role!='before_ft'];fig,axs=plt.subplots(2,2,figsize=(13,7))
        for i,dev in enumerate(['cpu','cuda']):
            for j,bs in enumerate([1,128]):
                sub=lat[(lat.device==dev)&(lat.batch_size==bs)];g=sub.groupby('name').median_ms.mean();axs[i,j].bar(range(len(g)),g.values);axs[i,j].set_xticks(range(len(g)),g.index,rotation=65,ha='right',fontsize=5);axs[i,j].set_title(f'{dev.upper()}, batch {bs}');axs[i,j].set_ylabel('Median latency (ms), seed mean')
                ax2=axs[i,j].twinx()
                ax2.plot(range(len(g)),sub.groupby('name').speedup.mean().reindex(g.index),'o',color='#a74612',ms=4)
                ax2.axhline(1,color='#a74612',lw=.6,ls=':')
                ax2.set_ylabel('Speedup (x)',color='#a74612')
        save(fig,10,'Measured inference latency (input selection included)',[a/'table8_efficiency.csv'],'藍柱為延遲，棕點為相對 Dense 的加速比。CPU 單執行緒，GPU 同步計時。')
    # Example images are actual fixed dataset sample IDs, not illustrative generated digits.
    if (Path('data/MNIST/raw/t10k-images-idx3-ubyte')).exists():
        from torchvision.datasets import MNIST
        from src.data import noisy
        import torch
        ds=MNIST('data',train=False);raw=ds.data[:100].flatten(1).float()/255
        sample_ids=[0,1,2,3];fig,axs=plt.subplots(4,4,figsize=(6,6));sample_arrays={}
        for j,sigma in enumerate([0,.1,.2,.3]):
            nx=noisy(raw,sigma,1001);sample_arrays[f'sigma_{sigma}']=nx[sample_ids].numpy()
            for i,sid in enumerate(sample_ids):axs[i,j].imshow(nx[sid].reshape(28,28),cmap='gray',vmin=0,vmax=1);axs[i,j].axis('off');axs[i,j].set_title(f'ID {sid}, sigma {sigma}',fontsize=7)
        ex=a/'noise_examples.npz';np.savez_compressed(ex,sample_ids=sample_ids,**sample_arrays);save(fig,11,'Gaussian noise on actual MNIST test images',[ex],'固定 test sample IDs 0–3、noise seed1001；先加 noise 再 clip [0,1]。')
    nr=read_csv(a/'noise_per_model_seed.csv')
    for num,col,title,ylabel in [(12,'accuracy','Gaussian noise robustness','Accuracy (%)'),(13,'robustness_gap_pp','Additional degradation relative to Dense','Robustness gap (pp)')]:
        if len(nr):
            sub=nr[nr.role!='before_ft'];fig,ax=plt.subplots(figsize=(10,5))
            for name,g in sub.groupby('name'):
                v=g.groupby('sigma')[col].mean();sd=g.groupby('sigma')[col].std(ddof=1);scale=100 if col=='accuracy' else 1
                ax.plot(v.index,v*scale,marker='.',label=name)
                if g.seed.nunique()>1:ax.fill_between(v.index,(v-sd)*scale,(v+sd)*scale,alpha=.08)
            ax.set_xlabel('Gaussian sigma');ax.set_ylabel(ylabel);ax.legend(fontsize=6,ncol=2);save(fig,num,title,[a/'noise_per_model_seed.csv'],'先平均同模型 noise seeds，再平均 model seeds；帶狀範圍僅 n>1 時表示 sample SD。')
    ag=read_csv(a/'table7_importance_agreement.csv')
    if len(ag):
        heat=ag.groupby(['group','layer','score_pair']).spearman.mean().unstack('score_pair');fig,ax=plt.subplots(figsize=(9,5));im=ax.imshow(heat.values,vmin=-1,vmax=1,cmap='coolwarm');fig.colorbar(im,ax=ax,label='Spearman rho (model-seed mean)')
        ax.set_xticks(range(len(heat.columns)),heat.columns,rotation=20,ha='right');ax.set_yticks(range(len(heat)),[f'{g}, hidden {l}' for g,l in heat.index])
        for i in range(len(heat)):
            for j in range(len(heat.columns)):ax.text(j,i,'N/A' if pd.isna(heat.iloc[i,j]) else f'{heat.iloc[i,j]:.2f}',ha='center',va='center')
        save(fig,14,'Dense-teacher importance agreement',[a/'table7_importance_agreement.csv'],'原 neuron IDs 對齊；average ranks；常數向量 N/A，不將相關性當因果重要性。')
    if len(df):
        cost=df[df.role.isin(['original_ft_assumed','matched'])].drop_duplicates(['seed','name']);g=cost.groupby('name')[['activation_seconds','solver_seconds','scoring_seconds','reconstruction_seconds','ft_seconds']].mean();fig,ax=plt.subplots(figsize=(11,5));bottom=np.zeros(len(g))
        for col in g.columns:ax.bar(range(len(g)),g[col],bottom=bottom,label=col);bottom+=g[col].values
        ax.set_xticks(range(len(g)),g.index,rotation=35,ha='right',fontsize=7);ax.set_ylabel('Wall time (s), model-seed mean');ax.legend(fontsize=7);save(fig,15,'Measured pruning and recovery costs',[a/'measured_results.csv'],'DIR shared preprocessing 成本另見表格，不重複堆疊；相同 epochs 不等於相同計算成本。')
    pixels=list(root.glob('seed_*/E*/layer_0/solution.npz'))
    if pixels:
        n=len(pixels)+1
        fig,axs=plt.subplots(1,n,figsize=(max(7,2.5*n),3))
        raw=Path('data/MNIST/raw/train-images-idx3-ubyte')
        idx=Path('data/splits')/c['profile']/'train_indices.npy'
        mean=np.memmap(raw,dtype='uint8',mode='r',offset=16,shape=(60000,28,28))[np.load(idx)].mean(0)
        axs[0].imshow(mean,cmap='gray')
        axs[0].set_title('Training mean',fontsize=9)
        axs[0].axis('off')
        for ax,p in zip(axs[1:],sorted(pixels)):
            w=np.load(p)['w'];ax.imshow((w>c['entropic']['threshold']).reshape(28,28),cmap='gray',vmin=0,vmax=1);ax.set_title(p.parent.parent.parent.name+'\n'+p.parent.parent.name,fontsize=8);ax.axis('off')
        save(fig,16,'Actual retained input pixel masks',pixels+[idx,raw],'左欄為訓練集平均影像。其餘各欄顯示實際保留像素，白色保留，黑色移除。')
    write_json(out/'figure_manifest.json',entries)
    return entries

def report(c: dict) -> None:
    root=Path('results')/c['profile'];a=root/'analysis'
    audit=read_json(Path('results/audit')/c['profile']/'final_audit.json')
    if audit['status']=='FAIL' or read_json(a/'analysis_manifest.json').get('status')=='INVALID':
        raise RuntimeError('Failed artifact checks. No new release generated.')
    entries=figures(c)
    # Smoke cannot overwrite formal deliverables.
    dest=Path('submission') if c['profile']=='formal' else Path('submission/smoke')
    report_dir=dest/'01_report';slides_dir=dest/'03_presentation'
    for d in [report_dir,slides_dir/'figures',slides_dir/'tables',dest/'02_code',dest/'04_results',dest/'05_reproducibility']:d.mkdir(parents=True,exist_ok=True)
    audit=read_json(Path('results/audit')/c['profile']/'final_audit.json')
    df=read_csv(a/'measured_results.csv');diag=read_csv(a/'all_measured_diagnostics.csv');pair=read_csv(a/'table5_ablation.csv');overlap=read_csv(a/'feedback_mask_overlap.csv');nr=read_csv(a/'table6_robustness.csv')
    seed_count=df.seed.nunique() if len(df) else 0
    explanations={}
    if c['profile']=='formal' and audit['valid_formal_runs']==audit['expected_trained_runs'] and audit['status']!='FAIL':
        from scripts.classroom import explain
        explanations=explain(a)
        for item in entries:
            label,axes,observation,limit=explanations[item['number']]
            item['caption_zh']=f'{axes} {observation} {limit}'
        write_json(a/'figures/figure_manifest.json',entries)
    title='熵式稀疏化與動態重要性冗餘融合之神經網路剪枝比較及強韌性分析'
    english='Comparative Evaluation of Entropic Sparsification and Dynamic Importance–Redundancy Pruning with Robustness Analysis'
    caveat='本專案使用 Entropic-AlternativeSolver；MNIST 原始 activation、前處理及原始 FT 設定無法完整確認，採明示假設。Paper 2 為 DIR-MLP adaptation，非完整 CNN 重現。'
    numeric=[]
    if len(df):
        for (budget,role),g in df[df.role.isin(['baseline','original_ft_assumed'])].groupby(['budget','role']):
            numeric.append(f'{budget}：test accuracy 平均 {100*g.accuracy.mean():.3f}%，sample SD '+(f'{100*g.accuracy.std(ddof=1):.3f} pp' if len(g)>1 else 'N/A')+f'，n={len(g)}；實際架構 '+', '.join(f'seed {r.seed}: {r.architecture}' for r in g.itertuples())+'。')
    if len(overlap):mask_text=f'在 {len(overlap)} 個 seed/budget/round/layer 比較中，feedback 與 schedule 有 {int((~overlap.identical.astype(bool)).sum())} 個保留集合不同。係數變動與實際選擇變動分開檢驗。'
    else:mask_text='尚無可配對的 feedback mask 結果。'
    findings='\n'.join('- '+x for x in numeric) if numeric else '目前無通過正式條件的結果；不得據此宣稱方法有效。'
    ablation_findings=[]
    if len(pair):
        for r in pair.itertuples():
            ablation_findings.append(f'{r.budget}，{r.comparison}：平均 paired difference {r.difference_pp_mean:+.3f} pp，n={r.seed_count}；'+(f'sample SD {r.difference_pp_sd:.3f} pp。' if pd.notna(r.difference_pp_sd) else 'SD=N/A。'))
    robustness_findings=[]
    if len(nr):
        for r in nr[(nr.sigma==.3)&nr.role.isin(['baseline','original_ft_assumed'])].itertuples():
            robustness_findings.append(f'{r.name}，sigma=.3：accuracy {100*r.accuracy_mean:.3f}%，相對 Dense 額外退化 {r.robustness_gap_pp_mean:+.3f} pp。')
    ag_summary=read_csv(a/'table7_importance_agreement.csv');agreement_findings=[]
    if len(ag_summary):
        for key,g in ag_summary.groupby(['group','layer','score_pair']):
            agreement_findings.append(f'{key[0]} hidden{key[1]} {key[2]}：Spearman 平均 {g.spearman.mean():.3f}，Jaccard 平均 {g.jaccard.mean():.3f}。')
    def md_table(name):
        p=a/(name+'.csv');t=read_csv(p)
        choices={
          'table1_replication':['seed','budget','role','architecture','parameters','accuracy','accuracy_drop_pp'],
          'table2_literature_comparison':['seed','method','paper_architecture','measured_architecture','paper_accuracy','measured_accuracy','difference_pp'],
          'table3_matched_E1':['method','seed_count','accuracy_mean','accuracy_sd','parameters_mean','conditional_cost_seconds_mean'],
          'table4_matched_E2':['method','seed_count','accuracy_mean','accuracy_sd','parameters_mean','conditional_cost_seconds_mean'],
          'table5_ablation':['budget','comparison','seed_count','difference_pp_mean','difference_pp_sd','additional_seconds_mean'],
          'table6_robustness':['name','sigma','seed_count','accuracy_mean','accuracy_sd','robustness_gap_pp_mean'],
          'table7_importance_agreement':['seed','layer','group','score_pair','spearman','kendall_tau_b','jaccard'],
          'table8_efficiency':['seed','name','device','batch_size','median_ms','p95_ms','speedup']}
        if not len(t):return 'Not completed / unavailable.'
        if name in choices:t=t[[k for k in choices[name] if k in t]]
        t=t.rename(columns={'seed_count':'n','accuracy_mean':'Acc','accuracy_sd':'SD','accuracy_drop_pp':'Drop pp','parameters_mean':'Params','conditional_cost_seconds_mean':'Cost s','paper_architecture':'Paper shape','measured_architecture':'Shape','paper_accuracy':'Paper acc','measured_accuracy':'Acc','difference_pp_mean':'Δ pp','difference_pp_sd':'SD pp','additional_seconds_mean':'Δ s','robustness_gap_pp_mean':'Gap pp','valid_for_formal':'Valid'})
        return t.to_markdown(index=False,floatfmt='.5g').replace(' nan ',' N/A ')+'\n\n完整欄位與逐 seed 數值見 04_results/'+name+'.csv。Accuracy 為 0–1，差值為 pp，單 seed SD 為 N/A。'
    sections=[
      ('摘要',f'本研究以 MNIST 的 784–500–300–10 MLP，檢驗熵式重建與重要性／冗餘融合剪枝。有效正式 model seeds={seed_count}。Audit={audit["status"]}。\n\n{caveat}\n\n{findings}'),
      ('研究動機','壓縮網路需同時觀察實體參數、準確率與執行延遲。單一重要性代理可能與另一代理選取不同神經元，故比較重建式熵目標與動態融合準則。'),
      ('研究問題','RQ1：替代熵求解器的壓縮／準確率結果？RQ2：共同架構下 scoring 差異？RQ3：schedule/feedback 是否改變 mask 與 recovery？RQ4：高斯擾動如何改變準確率？RQ5：不同重要性排序是否一致？'),
      ('Paper 1 方法','以每層 dense teacher 的線性輸入與 preactivation 為 regression 問題。目標是 MSE + epsilon_l2 ||Lambda||²/(D M) + epsilon_w sum(w log w)。w 在 simplex；negative epsilon_w 懲罰 Shannon entropy。固定 w 的 ridge 解包含 bias 正則化。w 替代數值步採 majorization 與 simplex projection，接受前檢查目標下降。'),
      ('Paper 2 方法與兩篇論文關係','Paper 2 將平均權重絕對值與 signed Pearson 冗餘度分層 min-max 後融合：alpha L1 + beta (1-PC)。Paper 1 的 w 是下游線性重建目標的特徵選擇；DIR 的代理是 incoming weight magnitude 與 activation uniqueness。兩者並非同一種重要性定義，相關係數不能證明因果重要性。'),
      ('DIR-MLP adaptation','MLP scalar activation 無空間維度，所以 Pearson 沿 calibration samples 計算。四輪 alpha .8→.2、beta .3→.7；relative accuracy feedback gamma .05。累積倍率如何結合 schedule 是實作假設；主實驗關閉額外 fallback。'),
      ('共同架構實驗設計','E1/E2 實測 pixels 與 hidden widths 定義每 seed 的條件比較。DIR 從同一 dense 權重開始，先限制 pixels，四輪幾何寬度逐步達到目標；不得使用 Entropic 的 Lambda 重建權重。每輪 2 FT epochs，共 8。Entropic 同樣 8 epochs、每兩 epochs 重設 Adam；主要模型為最終 checkpoint。'),
      ('資料與前處理','官方 MNIST 60k training 分成 50k training、10k validation；test 10k。固定 split seed2026；calibration3000 僅來自 training。raw pixels/255、ReLU 為明示假設。所有 test 在模型凍結後評估，不用於超參數或 checkpoint 選擇。'),
      ('Dense baseline','Adam .001，batch50，20 epochs，每7 epochs將lr減半；validation best checkpoint。\n\n'+md_table('table1_replication')),
      ('Entropic E1/E2/E3','epsilon_w 分別 -.0005、-.001、-.01，對應正 epsilon_l2。threshold1e-8；不硬編碼保留寬度。每層完整 objective trace 與終止原因保存。original FT unavailable，採 8 epochs 並標示 ASSUMED。與 matched FT 設定相同時明確共用 checkpoint。\n\n'+md_table('table2_literature_comparison')),
      ('Matched E1 比較',md_table('table3_matched_E1')),
      ('Matched E2 比較',md_table('table4_matched_E2')),
      ('消融與 feedback 實際決策',mask_text+'\n\n'+'\n'.join(ablation_findings)+'\n\n'+md_table('table5_ablation')+'\n\n'+md_table('feedback_mask_overlap')),
      ('Gaussian noise robustness','先在 [0,1] 原始 pixels 加 sigma×Gaussian，再 clip；sigma 0/.1/.2/.3，noise seeds1001/1002/1003。同 seed/sample/sigma 共用擾動。先在 model seed 內平均 noise seeds，再計 model seeds 的 mean/sample SD。RobustnessGap 是相對 Dense 的額外退化 pp；負值代表退化較小，不自動表示絕對 accuracy 較高。\n\n'+md_table('table6_robustness')),
      ('重要性一致性','Hidden1 entropy 分數取 Linear2 input w；Hidden2 取 Linear3 input w。Spearman average ranks，Kendall tau-b；tie proportion 與 zero probabilities 同時報告，常數相關 N/A。\n\n'+md_table('table7_importance_agreement')),
      ('計算成本與推論效率','參數直接數 tensor；Linear MACs=sum(in×out)，FLOPs=2×MACs，未含 activation/bias/gather。延遲包含 gather，GPU 同步、輸入預先在裝置；CPU1 thread，warmup30/repeat200、batch1/128。同 epochs 不等於相同計算成本。\n\n'+md_table('table8_efficiency')),
      ('文獻重現差異',caveat+' 官方 MATLAB 目標的 L2 縮放已核對，但 fmincon 與本專案替代求解步並不相同；不能把架構差異歸因於論文錯誤。文獻值只在 reference CSV，不寫入 measured results。'),
      ('失敗、缺漏與結果稽核',f'Audit={audit["status"]}；{audit["checks"]} checks；failed checks={audit["failed_checks"]}；trained runs={audit["evaluated_trained_runs"]}/{audit["expected_trained_runs"]}。\n\nIncomplete solvers: '+str(audit['incomplete_solvers'])+'\n\n'+md_table('table9_research_audit')),
      ('研究限制','只測 MNIST 與一個 MLP。模型 seeds 數有限，不宣稱統計顯著；noise seeds 與 timing repetitions 不是獨立模型。Shared pixel mask 使比較有條件性。Objective stopping 不等於全域最優，也不證明 KKT residual 小；w 替代 solver 的解可能不同於原 fmincon。未執行 optional fallback demonstration；其 rollback 規則是明示改編。'),
      ('結論與 RQ 回答',findings+'\n\nRQ1：以上為替代求解器的實測結果，不能稱精確重現。\n\nRQ2：'+'\n'.join(ablation_findings)+'\n\nRQ3：'+mask_text+'\n\nRQ4：'+'\n'.join(robustness_findings)+'\n\nRQ5：'+'\n'.join(agreement_findings)+'\n\nAgreement 衡量代理一致性，不存在已知因果真值。研究假設若未獲支持，仍如實保留，不將動態融合預設為勝者。'),
      ('References','1. T. Barisin and I. Horenko. On entropic sparsification of neural networks. Pattern Recognition Letters, 2025. https://doi.org/10.1016/j.patrec.2025.04.025\n2. A. M. Shaikh et al. Dynamic filter pruning via unified importance and redundancy. Information Sciences, 2026. https://doi.org/10.1016/j.ins.2025.122845\n3. Official implementation: https://github.com/tibaris/EntropicSparsificationNN (commit 7fe660b87fd64e5bc9a3c303fc769f20cf6047f7).'),
      ('重現附錄','使用 README 的 pytorch5090 Python。依序 pytest、smoke、quick --resume、final --resume。config、split、checkpoint、code 均有 hash；只有相符的 completed run 可重用。資料原始 labels 及 predictions 可獨立重算 accuracy，實體 checkpoint 可重算 params/MACs。詳見 docs/experiment_protocol.md、results/audit/final_audit.json。')]
    if c['profile']=='formal':
        sections[3]=(sections[3][0],sections[3][1]+'\n\n先導實驗的 E2、E3 最後一層在 51 次迭代仍持續下降。使用 seed 42 的訓練校準資料延長求解，兩者分別在第 114、126 次達到原停止條件。正式替代求解器因此將上限由 51 提高為 501，保留原來的 0.001 容許差、係數和保留門檻。先導實驗與修訂後結果分開封存。')
        sections[5]=(sections[5][0],sections[5][1]+'\n\n原文 Algorithm 1 使用驗證準確率差，式 17 的排版則可解讀為相對差。本研究使用後者，以前一輪驗證準確率為分母。四輪基礎權重以 t/3 內插，使起點與終點都實際參與剪枝。')
        sections[15]=(sections[15][0],sections[15][1]+'\n\n逐模型的求解次數、更新步數、分項加總、共享前處理與工作起訖秒數見 cost_breakdown.csv。DIR 的計分計時包含當輪收集 activation，輸入限制和驗證開銷只計入工作起訖時間。')
    if c['profile']=='smoke':
        replacements={'四輪':'兩輪','每輪 2 FT epochs，共 8':'每輪 1 FT epoch，共 2','同樣 8 epochs、每兩 epochs':'同樣 2 epochs、每個 epoch','8 epochs':'2 epochs','3000':'128','20 epochs':'1 epoch','1001/1002/1003':'1001','warmup30/repeat200':'warmup3/repeat10','每輪 2 epochs':'每輪 1 epoch'}
        sections=[(h,body) for h,body in sections]
        for i,(h,body) in enumerate(sections):
            for old,new in replacements.items():body=body.replace(old,new)
            sections[i]=(h,body)
    protocol='執行 profile='+c['profile']+'；resolved config: '+json.dumps({'baseline_epochs':c['baseline']['epochs'],'calibration_samples':c['calibration']['num_samples'],'rounds':c['dynamic']['rounds'],'matched_ft_epochs':c['dynamic']['rounds']*c['matched']['epochs_per_round'],'original_ft_epochs':c['entropic']['original_finetuning_epochs'],'noise_seeds':c['robustness']['noise_seeds'],'latency':c['evaluation']['latency']},ensure_ascii=False)
    if c['profile']=='smoke':protocol+='。Smoke 僅流程診斷，不可用作正式研究結果。'
    text='# '+title+'\n\n'+english+'\n\n'+protocol+'\n\n'+'\n\n'.join(f'## {i+1}. {h}\n\n{body}' for i,(h,body) in enumerate(sections))
    text+='\n\n## 實測圖表\n\n'
    for e in entries:
        target=slides_dir/'figures'/Path(e['path']).name;shutil.copy2(e['path'],target)
        svg=Path(e['path']).with_suffix('.svg')
        if svg.exists():shutil.copy2(svg,target.with_suffix('.svg'))
        text+=f'### Figure {e["number"]}: {e["title"]}\n\n![{e["title"]}](../03_presentation/figures/{target.name})\n\n{e["caption_zh"]}\n\n'
    (report_dir/'Final_Research_Report.md').write_text(text,encoding='utf-8')
    from docx import Document
    from docx.shared import Inches,Pt
    doc=Document();doc.add_heading(title,0);doc.add_paragraph(english);doc.add_paragraph(protocol)
    style=doc.styles['Normal'];style.font.name='Microsoft JhengHei';style.font.size=Pt(10)
    for i,(h,body) in enumerate(sections):
        doc.add_heading(f'{i+1}. {h}',level=1)
        for para in body.split('\n\n'):
            if para.startswith('|'):
                lines=para.splitlines();cells=[[s.strip() for s in line.strip('|').split('|')] for line in lines if line.startswith('|') and not set(line.replace('|','').replace(':','').replace(' ',''))<=set('-')]
                if cells:
                    t=doc.add_table(rows=0,cols=len(cells[0]));t.style='Light Shading Accent 1'
                    for idx,row in enumerate(cells):
                        tr=t.add_row()
                        if idx==0:
                            from docx.oxml import OxmlElement
                            tr._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
                        for cell,value in zip(tr.cells,row):
                            cell.text=value.replace('_',' ')
                            for par in cell.paragraphs:
                                par.paragraph_format.space_after=Pt(2)
                                for run in par.runs:run.font.size=Pt(8)
            else:doc.add_paragraph(para)
    doc.add_heading('實測圖表',level=1)
    for e in entries:doc.add_heading(f'Figure {e["number"]}. {e["title"]}',level=2);doc.add_picture(e['path'],width=Inches(6.2));doc.add_paragraph(e['caption_zh'])
    doc.save(report_dir/'Final_Research_Report.docx')
    # Editable white 16:9 classroom slides, measured figures, meaningful speaker notes.
    from pptx import Presentation
    from pptx.util import Inches as PI,Pt as PP
    from pptx.dml.color import RGBColor
    prs=Presentation();prs.slide_width=PI(13.333);prs.slide_height=PI(7.5)
    def slide(title,body,fig=None):
        s=prs.slides.add_slide(prs.slide_layouts[6]);tb=s.shapes.add_textbox(PI(.45),PI(.25),PI(12.4),PI(.65)).text_frame;tb.text=title
        for p in tb.paragraphs:p.font.size=PP(26);p.font.name='Microsoft JhengHei';p.font.color.rgb=RGBColor(25,45,65)
        if fig:
            from PIL import Image
            iw,ih=Image.open(fig).size;scale=min(11.9/iw,5.25/ih);w,h=iw*scale,ih*scale
            s.shapes.add_picture(fig,PI((13.333-w)/2),PI(1.05),width=PI(w),height=PI(h));y=6.4;height=.7;font=14
        else:y=1.5;height=5.3;font=22
        tf=s.shapes.add_textbox(PI(.65),PI(y),PI(12),PI(height)).text_frame;tf.word_wrap=True;tf.text=body
        for p in tf.paragraphs:p.font.size=PP(font);p.font.name='Microsoft JhengHei'
        footer=s.shapes.add_textbox(PI(12.4),PI(7.05),PI(.6),PI(.2)).text_frame;footer.text=str(len(prs.slides))
        s.notes_slide.notes_text_frame.text=body+'\n\n講解時先指出資料與比較條件，再說明觀察；勿將單一差異稱統計顯著。'+(' 圖表來源：'+fig if fig else '')
    slide('熵式稀疏化與 DIR-MLP 比較','MNIST MLP · 條件式共同架構比較\n'+f'{seed_count} 個有效模型 seeds · Audit: {audit["status"]}\nEntropic-AlternativeSolver；Paper 2 MLP adaptation')
    slide('研究問題與比較條件','RQ1 壓縮與準確率　RQ2 scoring 差異\nRQ3 動態係數是否改變選擇　RQ4 高斯擾動\nRQ5 重要性排序一致性\n\n所有方法從同 seed Dense 開始；test 不參與模型選擇。')
    slide('方法與重現界線','Paper 1：線性重建 + simplex 特徵機率 + entropy\nPaper 2：L1 magnitude + Pearson uniqueness + feedback\n\nL2 依官方程式除以 D×M，含 bias。\n替代數值求解器、ReLU／前處理／FT 假設均明確列出。')
    bynum={e['number']:e for e in entries}
    for num in range(1,17):
        if num in bynum:
            e=bynum[num]
            if num in explanations:
                label,axes,observation,limit=explanations[num]
                slide(f'{num:02d}   {label}',observation,e['path'])
                prs.slides[-1].notes_slide.notes_text_frame.text=f'{axes}\n{observation}\n{limit}\n模型種子數 n = {seed_count}。'
            else:slide(e['title'],e['caption_zh'],e['path'])
        else:slide(f'Figure {num}: 尚無有效資料','Not completed / unavailable。未以文獻值或虛構數字補圖。')
    slide('限制與實測結論','\n'.join(x.split('；實際架構')[0] for x in numeric[:4])+'\n'+mask_text+'\n僅 MNIST MLP；同 epochs 不等於同成本；不宣稱統計顯著。')
    slide('References 與重現入口','Barisin & Horenko, PRL 2025\ndoi:10.1016/j.patrec.2025.04.025\nShaikh et al., Information Sciences 2026\ndoi:10.1016/j.ins.2025.122845\n\nREADME → pytest → smoke → quick --resume → final --resume')
    prs.save(slides_dir/'Entropic_and_Dynamic_Pruning_Experiments.pptx')
    (slides_dir/'key_findings.md').write_text(findings+'\n\n'+mask_text+'\n\n'+'\n'.join(ablation_findings+robustness_findings+agreement_findings)+'\n\n'+caveat,encoding='utf-8')
    outline=['- 第 1 頁　題目與重現範圍','- 第 2 頁　研究問題與比較條件','- 第 3 頁　兩篇論文的方法']
    notes=['## 第 1 至 3 頁\n\n我們把兩種剪枝方法放到相同的手寫數字辨識問題上。第一種方法用下游重建誤差決定特徵機率，第二種方法看神經元的權重和輸出相關性。後面的比較固定輸入像素、最終寬度與微調輪數，讓我們能觀察這些選擇在固定條件下帶來多少差異。']
    caps=[]
    for e in entries:
        if e['number'] in explanations:
            label,axes,observation,limit=explanations[e['number']]
            page=e['number']+3
            outline.append(f'- 第 {page} 頁　{label}')
            notes.append(f'## 第 {page} 頁　{label}\n\n{axes} {observation} {limit}\n\n本頁使用 {seed_count} 個模型種子，實際數值可由表格與圖表來源檔核對。')
            caps.append(f'### 圖 {e["number"]}　{label}\n\n{axes}\n\n{observation}\n\n{limit}\n\n建議放在第 {page} 頁。來源檔案為 '+', '.join(e['sources']))
            continue
        outline.append(f'- Figure {e["number"]}: {e["title"]}')
        notes.append(f'## Figure {e["number"]}: {e["title"]}\n\n{e["caption_zh"]}\n\n講稿：這張圖使用本次實驗保存的資料。先看橫軸與比較條件，再看各方法或各 seed 的變化。請注意圖中單次測量與平均的區分，以及不能跨越共同架構條件推論端到端優勢。若出現未收斂或 N/A，它代表資訊限制，不應改成零。')
        caps.append(f'### {e["title"]}\n\n{e["caption_zh"]}\n\n來源：'+', '.join(e['sources']))
    outline.extend(['- 第 20 頁　限制與觀察','- 第 21 頁　文獻與重現入口'])
    notes.append('## 第 20 至 21 頁\n\n'+findings+'\n\n'+mask_text+'\n\n'+caveat)
    for name,content in [('slide_outline.md','\n'.join(outline)),('speaker_notes_zh.md','\n\n'.join(notes)),('figure_captions_zh.md','\n\n'.join(caps))]:(slides_dir/name).write_text(content,encoding='utf-8')
    for p in a.glob('*.csv'):shutil.copy2(p,dest/'04_results'/p.name);shutil.copy2(p,slides_dir/'tables'/p.name)
    for p in a.glob('*.md'):shutil.copy2(p,dest/'04_results'/p.name)
    for p in Path('docs').glob('*'):
        if p.is_file():shutil.copy2(p,dest/'05_reproducibility'/p.name)
    for p in (Path('results/audit')/c['profile']).glob('*'):
        if p.is_file():shutil.copy2(p,dest/'05_reproducibility'/p.name)
    for p in [Path('README.md'),Path('env-spec.yaml'),Path('pyproject.toml')]:shutil.copy2(p,dest/'05_reproducibility'/p.name)
    with zipfile.ZipFile(dest/'02_code'/'reproducible_source.zip','w',zipfile.ZIP_DEFLATED) as z:
        paths=[Path(p) for p in ('main.py','sitecustomize.py','README.md','pyproject.toml','env-spec.yaml','requirements.txt','environment.yml')]
        for dirname in ('src','configs','tests','scripts','docs','references'):
            paths.extend(p for p in Path(dirname).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pdf','.txt','.png'))
        for p in paths:z.write(p,p.as_posix())
    write_json(dest/'05_reproducibility'/'deliverables_manifest.json',{'profile':c['profile'],'audit_status':audit['status'],'files':{str(p):file_hash(p) for p in dest.rglob('*') if p.is_file() and p.name!='deliverables_manifest.json' and 'smoke' not in p.relative_to(dest).parts}})
    print(f'REPORT {report_dir}; {len(entries)} measured figures; {len(prs.slides)} slides',flush=True)
