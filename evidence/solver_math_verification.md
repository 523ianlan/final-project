# Entropic-AlternativeSolver 數學核對

$$
\widehat Y=(X\operatorname{diag}(w))\Lambda_{:,1:}^{T}+\mathbf 1\Lambda_{:,0}^{T},
\quad L=\frac{\|Y-\widehat Y\|_F^2}{NM}+\frac{\epsilon_2\|\Lambda\|_F^2}{DM}+\epsilon_w\sum_i w_i\log w_i.
$$

令 N 為樣本數、D 為輸入維度、M 為輸出維度。預測值為偏差加上各輸入乘 w 後的線性映射。殘差平方和除以 NM。L2 項把含偏差的全部 Λ 平方和除以 DM，再乘正係數。此縮放沿用官方程式，與計畫書未縮放的寫法不同。

對照 MLP/swiss_roll/SPARTA_L_v2.m 與 SPARTA_EvaluateLambdaRegularize.m。增廣 Z=[1,X diag(w)]，解 (ZᵀZ + ε₂ N/D I)Λᵀ = ZᵀY，常數欄同樣正則化。使用前一次 w 驗算最後一次 Λ 的線性方程，因一次迭代先更新 Λ 再更新 w。沒有用最後的 w 假裝兩者同時最優。

w 非負且和為 1。取 0 log 0 = 0，負係數乘 Σw log w 等於正係數乘 Shannon 熵。官方 w 子問題使用 fmincon。替代實作對熵取切線，以投影加速梯度更新，梯度 log 下限 1e−12，目標用 xlogy。零點的有限梯度屬數值近似，不保證切線全域上界。候選接受誤差 1e−12，外迴圈上升檢查容差 1e−9。按 w > 1e−8 保留，全部逐一比對實際模型 ID。

27 組逐層求解都達到相鄰總目標差不超過 0.001。先導上限 51 次不足，經訓練校準資料診斷後改為 501 次。實際使用 12 至 135 次。這項停止判準不能證明一階駐點，也不保證全域最優。

最大目標分項回算誤差 4.44e-16，最大 simplex 和偏差 6.66e-16，最大 ridge 方程絕對殘差 5.82e-11。未驗證聯合 KKT 條件。