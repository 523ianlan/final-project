# 鎖定實驗 protocol

本文件在正式 test 評估前建立。超參數不可由 test 結果選擇。
研究問題：RQ1 熵目標替代數值實作得到何種壓縮與準確率？RQ2 共同架構下各 scoring 方法差異？RQ3 schedule/feedback 是否改變 mask 與 recovery？RQ4 高斯擾動退化？RQ5 重要性代理排序是否一致？

Quick seed 42，Final 加 123、2026。50k training，10k validation，10k test。baseline 20 epochs，用 validation best。
Calibration 3000 training samples，固定 indices。E1/E2/E3 使用 -(.0005,.001,.01) entropy 與相應正 L2。有效權重物理重建，最後 10 classes 保留。
Entropic before FT 與 8 epoch FT 都保存。E1/E2 各五種 DIR 比較，共享 pixels、最終 hidden widths；四輪 geometric targets，各 2 epochs。所有 matched 主要 checkpoint 是 final，非早期較佳架構。
Gaussian sigma 0,.1,.2,.3；noise seeds 1001,1002,1003；先 raw pixel noise、clip，再 input selection。所有模型擾動相同。clean 只計一次。
CPU/GPU latency 含 gather，不含 transfer；batch 1/128、warmup30、repeat200、CPU1 thread。
所有測量寫入 raw predictions、checkpoint、hash manifest。失敗、未收斂、逾時均保留；max-iteration solver 為 INCOMPLETE，不混為有效正式收斂結果。
Resume 要求 config fingerprint（不含 seed list、mode名稱與輸出目錄）、code fingerprint、split與checkpoint hashes 全符合；Quick與Final可重用 seed42。

## 數值 protocol 修訂（不依 test 結果）

初始 outer 上限51沿用官方範例，但替代 w optimizer 收斂速度不同。seed42 的 E2/E3 最後一層在51次仍持續下降；只用 training calibration 的延長診斷分別在114、126次達到 absolute delta<=.001。正式上限改為501，仍保留300秒/層，未改 epsilon、threshold、初始化、inner solver、FT 或選模規則。舊51次版本與 logs 保存在 results/protocol51_archive，明示 incomplete；修訂後全套採新 config fingerprint。這是替代 solver 數值資源修訂，不是原文 fmincon 精確重現。
