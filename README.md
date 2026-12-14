# 熵式稀疏化與動態重要性冗餘剪枝

比較 MNIST 784 → 500 → 300 → 10 MLP 的熵式重建與五種 DIR-MLP 剪枝規則。研究稽核為 **PASS_WITH_LIMITATIONS**。每個模型種子共用教師、校準集、輸入像素與終態層寬。三個模型種子使用固定切分，未進行交叉驗證。

## 免訓練核對主要結果

只需要 Python 3.11 和 Git，無需 GPU 或額外套件。

```sh
git clone https://github.com/523ianlan/final-project.git
cd final-project
python verify_results.py
```

此指令從 [evidence](evidence/) 內的正式 CSV 計算樣本標準差、參數移除率、各強度配對差與保留集合變化，檢查 48 個角色、42 個相異雜湊及 27 組停止條件。公開版本不含模型檔、MNIST、逐筆預測或論文全文。清單中的原始路徑供對照本機實驗，雜湊數量檢查無法驗證未附檔案內容。

|模型|平均乾淨準確率 ± 樣本 SD (%)|參數移除率|
|---|---:|---:|
|Dense|98.417 ± 0.038|0%|
|E1|98.117 ± 0.035|78.31%|
|E2|98.017 ± 0.057|86.24%|
|E3|96.543 ± 0.163|97.51%|

E2 中，Feedback 相對 Entropic 從乾淨影像低 0.280 pp 轉為 σ = 0.3 時高 3.722 pp。三個種子方向一致。與無回饋排程相比，僅一個種子的保留集合改變，無法把整體耐噪差異歸因於回饋。

## 程式及證據索引

|問題|實作|實驗紀錄|
|---|---|---|
|資料切分與設定|[資料處理](src/data.py)、[設定](configs/base.yaml)|[鎖定設定](evidence/locked_protocol.json)、[切分](evidence/split_manifest.json)|
|訓練與共同架構|[執行流程](src/pipeline.py)|[訓練清單](evidence/run_inventory.csv)、[測試結果](evidence/measured_results.csv)|
|熵式目標和數值停止|[求解器](src/pruning/entropic.py)|[數學核對](evidence/solver_math_verification.md)、[逐層數值](evidence/solver_verification.csv)|
|回饋與排名|[動態剪枝](src/pruning/dynamic.py)|[決策分析](evidence/feedback_decision_analysis.md)、[排名一致性](evidence/importance_agreement.csv)|
|高斯噪聲|[評估](src/evaluation.py)|[六方法比較](evidence/noise_all_methods_e2.csv)、[配對差](evidence/noise_paired_differences.csv)|
|硬體延遲|[GPU 補測](review/profile_gpu.py)|[主測](evidence/table8_efficiency.csv)、[補測](evidence/latency_component_breakdown.csv)|

## 重現實驗

正式環境使用 Python 3.11.14、PyTorch 2.11.0+cu128、RTX 5090。以下在儲存庫根目錄執行。上游程式供來源稽核，固定於研究時的版本。

```sh
conda env create -f environment.yml
conda activate entropic-pruning
git clone https://github.com/tibaris/EntropicSparsificationNN.git third_party/entropic_upstream
git -C third_party/entropic_upstream checkout 7fe660b87fd64e5bc9a3c303fc769f20cf6047f7
python scripts/download_data.py
python -m pytest -q
```

尚未建立正式切分時，依賴正式 MNIST 索引的測試會略過。以下指令會執行訓練，僅在需要重新產生實驗時使用。smoke 與正式結果分開存放。

```sh
python main.py --mode smoke --resume
python main.py --mode final --resume
python -m pytest -q
python scripts/replay.py final
```

新產物存於 data、checkpoints、results 及 submission。scripts/replay.py 需要 CUDA 與完整本機實驗產物。review 下的歷史補充分析及交付封裝腳本另依賴原始工作區目錄，無需執行即可查閱公開結果。不同硬體的延遲不可直接比較。

## 原文與方法限制

- [Barisin & Horenko (2025)](https://doi.org/10.1016/j.patrec.2025.04.025) 的部分重現採替代求解器。達到目標差容許值無法證明駐點或全域最佳。見[實驗協議](docs/experiment_protocol.md)。
- [Shaikh et al. (2026)](https://doi.org/10.1016/j.ins.2025.122845) 的 CNN 準則移植至 MLP，改用跨樣本 Pearson 相關，固定目標層寬。見[方法核對](docs/paper2_method_audit.md)。
- [既有稽核](evidence/final_audit_v2.json)與[推論重播紀錄](evidence/numerical_validation.json)來自完整研究環境。
