# Reproduction fidelity

|項目|狀態|說明|
|---|---|---|
|架構與 baseline training hyperparameters|EXACT|與文獻描述相同|
|Lambda ridge 子問題|EQUIVALENT|同縮放、含 bias，數值線性方程|
|Entropy sign / simplex / threshold|EXACT|依原文及官方實作|
|w solver|ADAPTED|Entropic-AlternativeSolver，非 fmincon|
|原始 MNIST preprocessing/activation|ASSUMED|raw /255、ReLU|
|原始 FT|ASSUMED|8 epochs，並非查證原設定|
|Supplement PDF / 原 MNIST code|UNAVAILABLE|403 / 未隨官方庫提供|
|Paper 2 magnitude與fusion|EQUIVALENT|公式相同|
|Paper 2 correlation axis|ADAPTED|MLP 改為 samples|
|Feedback與schedule結合|ASSUMED|累積倍率|
|Pruning rates|ADAPTED|共同幾何寬度目標|
|Fallback 主結果|ADAPTED|固定預算關閉|
