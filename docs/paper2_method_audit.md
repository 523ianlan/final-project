# Paper 2 方法稽核

原文 PDF 與可搜尋文字保存在 `references/paper2`，來源 https://doi.org/10.1016/j.ins.2025.122845 。

Eq 2 使用 mean absolute weight。Eq 9–10 使用 signed Pearson，先每影像 feature map 上計算，再對樣本與其他 filters 平均，排除自己；沒有 abs。Eq 12 為 layer minmax；Eq 13 為 alpha L1 + beta (1-PC)。
Eq 15 的 alpha 0.8→0.2、beta 0.3→0.7 不需和為 1。Eq 17 是相對 accuracy change，正變化增加 alpha、減少 beta；gamma .05。
Eq 18 有 layer importance 與 depth-dependent rate，本專案 matched widths 取代此式，屬 ADAPTED。

MLP 沒有空間 feature map，因此沿 calibration samples 計算 Pearson，不能稱原 CNN replication。使用 signed mean、zero variance correlation=0 並記錄計數；constant score=0.5。
四輪使用 q=t/(T-1)，使端點均實際使用，屬離散化 ADAPTED。累積 feedback multiplier 結合下一輪 schedule 是 ASSUMED，原文未給唯一組合方式。
Fig 2 聲稱交點 q=.5，所列端點代入亦得 .5；但文字對晚期 alpha≥beta 的敘述與公式矛盾，採公式。Eq 17 的 delta 排版缺括號，採 (current-previous)/previous，符合上下文相對變化解讀。
主實驗不啟用額外 fallback；固定最終 widths、每輪 2 epochs，最後一輪 checkpoint 是主結果。這些控制不同於原 CNN 全流程。

## 圖像演算法查核補充

PDF 第6頁 Algorithm1 與第8頁 Algorithm2 是嵌入圖像，已另存 algorithm1.png / algorithm2.png 並人工視讀。
Algorithm1 第12行用 absolute performance difference，但 Eq17 描述相對差；本專案選 Eq17，保留此不一致，不宣稱唯一解讀。Algorithm1 額外每輪先訓練一 epoch，且有 pruning frequency f；matched 主流程不加入額外 epoch。
Algorithm2：保存 current pre-fallback checkpoint；用 conservative lr 最多 E epochs，validation 超過 pre-fallback 即返回；若失敗，恢復該 checkpoint 並把最近 layer-rate changes 減半。保守 lr 與 fallback E 未唯一指定。文字另說 gamma 減半。本專案 `scripts/fallback_reference.py` 實作這個交易流程，獨立測試；主實驗不呼叫。
原文正式 CNN 訓練為15輪、各10 epochs、SGD momentum .9/weight decay5e-4，並非本專案的 Adam8epochs。Section4.6.4 討論 N=16至512，512報告最好；不據此假定所有 CNN runs 的唯一 N。此處共用3000 training calibration 是 matched-control adaptation。
