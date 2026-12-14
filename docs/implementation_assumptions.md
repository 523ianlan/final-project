# 實作假設與限制

1. ReLU、pixels /255、無額外 normalization；MNIST 原始實作缺漏，非已驗證原設定。
2. 原文 FT 設定 unavailable；採 8 epochs Adam .001 batch 50，稱 original-FT-assumed。與 matched FT 數值設定相同，模型可共用，但角色分別標示。
3. 每兩個 FT epochs 重設 Adam，所有 matched 方法（包括 Entropic）一致；lr 固定。baseline 獨立用 StepLR。
4. 替代求解器 inner 最多 200 次，outer 最多 501 次；absolute tolerance .001，內迴圈 tolerance 1e-10。初始 protocol 51 次使 E2/E3 最後一層未收斂；calibration-only diagnostic 顯示分別114、126次可達原 tolerance，因此正式替代 solver 上限明示延長。這不是原 MATLAB 51次上限，不調 epsilon 或 threshold 追逐文獻架構。
5. Calibration 來自 training；固定 split seed 2026；seeds 共用切分。GPU deterministic，CUBLAS workspace 設定鎖定。
6. Stable top-k tie-break 按原 neuron ID；排名相關使用 average ranks，常數為 N/A。Top-k ties 的選擇規則不是重要性證據。
7. Feedback gamma .05，正相對變化增加 alpha；累積 multiplier 是明示假設。固定架構取代原 depth-dependent rate。
8. 同 epochs 不是同 FLOPs 或時間；DIR 共用 Entropic pixels 與 widths，是 conditional comparison。
9. Smoke 與 formal 結果隔離。單 seed SD 為 N/A，noise seeds 不當作獨立模型。
10. 研究只支援 MNIST MLP 範圍內的描述性結論，不宣稱統計顯著或 CNN 重現。
