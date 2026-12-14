# Paper 1 方法稽核

來源：[論文](https://doi.org/10.1016/j.patrec.2025.04.025)、[官方程式](https://github.com/tibaris/EntropicSparsificationNN)。
官方 SHA: `7fe660b87fd64e5bc9a3c303fc769f20cf6047f7`。
原碼保存在 `third_party/entropic_upstream`，未修改。頂層 MIT；SPARTAn MATLAB 檔案另標 ASL 學術授權，保留兩者，勿假定全庫可商用。

## 已核對

- `SPARTA_L_v2.m`：MSE/(N M) + epsilon_l2 ||Lambda||²/(D M) + epsilon_w sum(w log w)，bias 在 L2 中。
- `SPARTA_EvaluateLambdaRegularize.m`：增廣 Xw 含常數一，ridge 對角加 epsilon_l2 N/D；使用線性方程。
- `SPARTA_EvaluateW.m`：simplex + [0,1]，MATLAB fmincon interior-point，200 次迭代；候選上升即退回。log 下限 1e-12。負 epsilon_w 對應正 Shannon entropy 懲罰。
- `SPARTA_sparse.m`：uniform w；先 Lambda 後 w；絕對 loss tolerance 0.001；首步後至多再 50 次。
- 各層使用獨立 dense teacher 輸入及線性 preactivation target，不串接 compressed activations 擬合。
- 論文重建：effective weight = Lambda_weight * w；threshold 1e-8。程式 demo 的顯示閾值 1e-4 不是本專案正式閾值。
- 官方 fullmatrix 腳本確認 MNIST 維度與 3000 calibration samples；CSV 未隨庫提供。
- 文獻 baseline：50k/10k/10k、Adam 20 epochs、batch 50、lr .001、每 7 epochs ×.5。
- §3.2 文字列 Dense 98.32%，Table 2 列 0.984。比較表使用 Table 2 以保持與 E1–E3 同表口徑。文獻計時涵蓋 validation 與 test，不能將其總秒數與本專案每批中位延遲直接換算。文獻參數照表保留，即使由該表寬度重算的參數與報告值不符也不改動。

## 無法確認與替代

本機無 MATLAB/Optimization Toolbox 可執行程式；官方庫沒有完整 MNIST notebook、環境版本或 CSV。原文網頁可由搜尋索引讀取，直接下載與 supplement HTTP 403，見下載 manifest。未找到指定 proposal docx。
原始 MNIST activation、pixel scaling、calibration indices、fine-tune epochs/lr、計時硬體細節仍 UNAVAILABLE；採 ReLU、raw pixels /255、training-only calibration、8-epoch Adam fine-tuning，皆屬 ASSUMED，不能稱精確重現。

替代求解器 `Entropic-AlternativeSolver` 保持上述縮放目標。Lambda 用精確 ridge 解；w 用 concave entropy 的切線 majorization，加上 simplex projected accelerated gradient 解 convex quadratic。只接受原目標不增加的更新；記錄每步。這是局部數值替代，不是 MATLAB fmincon，也不保證全域最優或相同稀疏度。數值測試比較直接 residual、Gram 形式與 ridge 最適性。

正式替代 solver 使用最多501 outer steps（原碼51），原因與 calibration-only diagnostic 證據見 experiment_protocol.md。所有論文原始數值資源與本專案替代數值資源分開紀錄。
