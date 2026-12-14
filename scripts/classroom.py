"""Generate classroom commentary directly from the saved formal tables."""
from pathlib import Path
import pandas as pd
import numpy as np
from src.utils import read_json

def explain(a: Path) -> dict:
    """Return figure-specific observations, units and interpretation limits."""
    def csv(stem):
        return pd.read_csv(a/(stem+".csv"))
    df=csv("measured_results")
    seeds=sorted(df.seed.unique())
    root=a.parent
    dense=df[df.method=="Dense"]
    h=[csv_path for csv_path in root.glob("seed_*/dense/training_history.csv")]
    val=np.array([pd.read_csv(p).validation_accuracy.max() for p in h])
    tr=[pd.read_csv(p) for p in root.glob("seed_*/E*/layer_*/objective_trace.csv")]
    ent=df[df.role=="original_ft_assumed"].groupby("budget")
    def vector(field,scale=1,digits=2):
        return "、".join(f"{v*scale:.{digits}f}" for v in ent[field].mean())
    paired=csv("table5_ablation")
    def delta(pair):
        return "、".join(f"{d:+.3f}" for d in paired[paired.comparison==pair].sort_values("budget").difference_pp_mean)
    masks=csv("feedback_mask_overlap")
    changes=(~masks.identical).sum()
    timing=csv("table8_efficiency")
    eff=timing[timing.role=="original_ft_assumed"].groupby(["device","batch_size"]).speedup.mean()
    noise=csv("table6_robustness")
    n=noise[(noise.sigma==.3)&(noise.role.isin(["baseline","original_ft_assumed"]))].sort_values("budget")
    gap=n[n.method!="Dense"]
    agreement=csv("table7_importance_agreement")
    ag=agreement.groupby("score_pair").spearman.mean()
    costs=df[df.role=="matched"].groupby("method").conditional_cost_seconds.mean()
    rounds=[pd.read_csv(p) for p in root.glob("seed_*/E*_dynamic_feedback/round_history.csv")]
    recovery=np.mean([(h.validation_after_ft-h.validation_after_pruning).mean()*100 for h in rounds])
    entropy=[(h.shannon_entropy.iloc[0],h.shannon_entropy.iloc[-1]) for h in tr]
    return {
      1:("訓練與驗證曲線","橫軸為訓練輪數，左圖為交叉熵，右圖為準確率。",f"各次最佳驗證準確率平均 {val.mean()*100:.2f}%，鎖定模型後的測試平均為 {100*dense.accuracy.mean():.2f}%。","模型依驗證集選擇，兩組資料的差距不能用來回頭調參。"),
      2:("逐層重建的停止條件","橫軸為交替迭代，縱軸為含正則項的總目標。",f"{len(tr)} 次逐層求解共使用 {min(map(len,tr))} 至 {max(map(len,tr))} 次迭代。","相鄰目標差小於等於 0.001 只代表達到停止條件，無法證明全域最優。"),
      3:("特徵機率的集中程度","橫軸為交替迭代，縱軸為 Shannon entropy，單位為 nat。",f"在 {len(tr)} 條軌跡中，{sum(b<a for a,b in entropy)} 條末次熵低於首次。","熵與重建誤差共同決定總目標，單步熵上升也可能伴隨總目標下降。"),
      4:("特徵機率與保留門檻","橫軸依機率由大到小排序，縱軸為特徵機率。",f"E1、E2、E3 的平均參數減幅依序為 {vector('parameter_reduction_pct')}%。","各層以同一個門檻決定保留數，排序後的位置無法直接對應影像座標。"),
      5:("實際縮小的網路","橫軸由像素到輸出類別，縱軸為實體寬度。",f"三組重建後的參數平均依序為 {vector('parameters',1,0)}。","每條線各代表一個實際模型，平均參數量只用來描述規模。"),
      6:("壓縮帶來的準確率變化","橫軸為實體參數減幅，縱軸為測試準確率。",f"E1、E2、E3 微調後的測試準確率依序為 {vector('accuracy',100)}%。","叉號來自文獻。重建求解器及微調設定有差異，無法直接把差距歸因於剪枝準則。"),
      7:("回饋是否改變選擇","橫軸為剪枝輪次，右圖顯示實際係數與基礎排程的差。",f"{len(masks)} 組同種子、預算、輪次及層別的比較中，有 {changes} 組保留集合改變。","權重微調必須改變分數的相對次序，才有機會改變保留集合。"),
      8:("剪枝後的恢復幅度","每輪依序比較剪枝前、剪枝後和兩個微調 epoch 後的驗證準確率。",f"動態回饋組在各輪微調後，驗證準確率相對剛剪枝時平均變化 {recovery:+.3f} 個百分點。","這是同一輪的恢復量，不能直接當成相對其他方法的優勢。"),
      9:("共同架構下的成對比較","橫軸為方法，縱軸為測試準確率。每個點代表一個模型種子。",f"動態回饋減去熵式重建，在 E1、E2 分別為 {delta('dynamic_feedback - Entropic')} 個百分點。","共享輸入像素與最終寬度，仍保留重建方式和逐輪微調路徑的差異。"),
      10:("硬體與批次大小","藍柱以毫秒表示推論延遲，棕點以倍數表示相對 Dense 的速度。",f"三組熵式模型平均加速比為 CPU 單張 {eff['cpu',1]:.2f} 倍、GPU 單張 {eff['cuda',1]:.2f} 倍。","不同 batch 需要分開看。特徵索引、核心啟動及同步都會影響小網路的延遲。"),
      11:("同一張影像的四種噪聲強度","每列固定同一測試影像，每欄改變高斯噪聲標準差。","各模型使用相同影像與擾動。先加噪再裁切至零與一之間，最後才擷取像素。","這四張影像只幫助理解擾動尺度，準確率來自完整測試集。"),
      12:("高斯噪聲下的辨識率","橫軸為噪聲標準差，縱軸為測試準確率。","σ = 0.3 時，"+ "、".join(f"{r.name} {100*r.accuracy_mean:.2f}%" for r in n.itertuples())+"。","每個模型先平均三組噪聲，再跨模型彙整。不同噪聲無法增加獨立訓練次數。"),
      13:("相對 Dense 的額外退化","橫軸為噪聲標準差。縱軸是模型退化量減去 Dense 退化量，單位為百分點。","σ = 0.3 時，E1 至 E3 的額外退化依序為 "+"、".join(f"{v:+.2f}" for v in gap.robustness_gap_pp_mean)+" 個百分點。","負值代表相對自身乾淨準確率的降幅較小，仍須對照加噪後的絕對準確率。"),
      14:("兩篇論文如何判斷重要性","列為設定及隱藏層，欄為分數配對。色階表示 Spearman 相關。",f"跨設定與隱藏層平均，熵機率和 L1 的相關為 {ag['entropy vs l1']:.3f}，和 Pearson 獨特性為 {ag['entropy vs pearson_uniqueness']:.3f}。","同分使用平均名次，因果重要性仍需另做介入實驗。"),
      15:("取得壓縮模型的成本","橫軸為模型，堆疊高度為各步驟實測秒數。",f"熵式重建與動態回饋的平均分項時間總和各為 {costs['Entropic']:.2f} 和 {costs['dynamic_feedback']:.2f} 秒。","動態方法另需取得共享的像素與寬度。分項加總不涵蓋全部檔案操作與驗證時間。"),
      16:("哪些像素被保留","每個格子回到原始的 28 × 28 像素座標，白色表示保留。","左圖給出訓練資料的平均灰階影像，其餘各圖依模型種子及熵係數分列。","共同架構比較中所有方法都沿用這些像素，因此無法由結果判斷哪種方法最會選擇像素。")
    }
