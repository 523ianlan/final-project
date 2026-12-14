# 42 次訓練與 48 個角色

每個種子有 1 個 Dense、3 個熵式微調、2 個預算各 5 個 DIR，合計 14 次訓練。再加 E1、E2 各一個共用的比較角色，每個種子有 16 個結果角色。三個種子因此是 42 次訓練、48 個角色。

正式設定的 Original FT 是假設值。它與 Matched FT 同從熵式剪枝後權重開始，均用 Adam、學習率 0.001、batch 50、8 epochs、每兩輪重設 Adam、共 8,000 次更新，取最後一輪。六組共用相同 SHA-256，沒有第二次獨立訓練。

三個 Dense 各 20,000 次訓練更新，FT 為零。另有九個熵式微調前檢查點，故原始評估涵蓋 51 個狀態。更新數按 50,000 / 50 × 實際 epoch 數推得，非 optimizer 內部計數器。原程式共用旗標只比較 epoch 數。本次另核對 src/pipeline.py、src/training.py、設定、歷程、實際雜湊與起點。共用僅適用此設定。

|   seed | method           | budget   | role                | checkpoint_hash                                                  |   ft_epochs |   optimizer_updates | run_status   |
|-------:|:-----------------|:---------|:--------------------|:-----------------------------------------------------------------|------------:|--------------------:|:-------------|
|    123 | Dense            | Dense    | baseline            | ec70bf19229755a25ae55eb962866beca9bea8107db1a89defb57d875e5f7ee6 |           0 |               20000 | COMPLETED    |
|    123 | Entropic         | E1       | original_ft_assumed | 8078d37daa8bab6f4362cbae672c7f776351ab7f2e0d7dd28a3baf7cb6240e5b |           8 |                8000 | COMPLETED    |
|    123 | Entropic         | E1       | matched             | 8078d37daa8bab6f4362cbae672c7f776351ab7f2e0d7dd28a3baf7cb6240e5b |           8 |                8000 | COMPLETED    |
|    123 | dynamic_feedback | E1       | matched             | e4088f202716683ebbd3a24986a973b6ef1a6d00ad6e05697b7fa875a6e6bde0 |           8 |                8000 | COMPLETED    |
|    123 | dynamic_schedule | E1       | matched             | c92d5d201d47003c4589fefa479ea57d2a98e74ed997f22de33a710f28e64275 |           8 |                8000 | COMPLETED    |
|    123 | l1_only          | E1       | matched             | 6b6d21526b54b7151e382dbc9390b540de2075a91b8dd5bc7b5b42dc766b5f52 |           8 |                8000 | COMPLETED    |
|    123 | pearson_only     | E1       | matched             | 75f6a1a93d1539351698e6207c51c886e5296688b26d0b66f8dbb98637e1e13c |           8 |                8000 | COMPLETED    |
|    123 | static_fusion    | E1       | matched             | 980a0cee76ca866cda88b5253720c3c84a7ef86011a2a3daec98f23895f96717 |           8 |                8000 | COMPLETED    |
|    123 | Entropic         | E2       | original_ft_assumed | 03a9fd51a6599c8005566424e01a0932f5f448f0325145d71c2e9e332fa44963 |           8 |                8000 | COMPLETED    |
|    123 | Entropic         | E2       | matched             | 03a9fd51a6599c8005566424e01a0932f5f448f0325145d71c2e9e332fa44963 |           8 |                8000 | COMPLETED    |
|    123 | dynamic_feedback | E2       | matched             | 95234a8077417403229c824b5d7d392f9854ddcdcd8beb4815318be0d78415c0 |           8 |                8000 | COMPLETED    |
|    123 | dynamic_schedule | E2       | matched             | f707dc1df06da90d5366fcdffa6106b24d8bde85f6ff2132e2f69aafbb2bf098 |           8 |                8000 | COMPLETED    |
|    123 | l1_only          | E2       | matched             | 492dbd5dd273bd41d01def0357df57a5b9972a0395d6975bca1a1b65b14e5aef |           8 |                8000 | COMPLETED    |
|    123 | pearson_only     | E2       | matched             | 62ce4b910a7157a9a13da39858553da557a32db8fe75f7398e00b136d8a8eb44 |           8 |                8000 | COMPLETED    |
|    123 | static_fusion    | E2       | matched             | 3587f7190302192a2f105951f8e7c88a82dde2031038e8141391abf60eee6da5 |           8 |                8000 | COMPLETED    |
|    123 | Entropic         | E3       | original_ft_assumed | 085e649244a0829eb737a3fca0c280bd9f623b7a761141e8fec9f8d17b888811 |           8 |                8000 | COMPLETED    |
|   2026 | Dense            | Dense    | baseline            | 4d3d8020dc13b10ea3a4bb7f56a24a898eb10227d0b68b9705a48667af93983f |           0 |               20000 | COMPLETED    |
|   2026 | Entropic         | E1       | original_ft_assumed | 8bb7781ba9cf52c27ec17b2174790414d4fcb6293f8da3f0a232f708463ce687 |           8 |                8000 | COMPLETED    |
|   2026 | Entropic         | E1       | matched             | 8bb7781ba9cf52c27ec17b2174790414d4fcb6293f8da3f0a232f708463ce687 |           8 |                8000 | COMPLETED    |
|   2026 | dynamic_feedback | E1       | matched             | 208a28537dd7f1fb410361bf45ebbb783d327c17490c0e8789427388fa8ad749 |           8 |                8000 | COMPLETED    |
|   2026 | dynamic_schedule | E1       | matched             | 8f52705203b8ccf4100d0aa09860337325b9efdff7527c1c02a584999c891a9c |           8 |                8000 | COMPLETED    |
|   2026 | l1_only          | E1       | matched             | fab9e196de320749b0e08e5d3a92cc22bea876d606b0e29eb96bc7ffeb3851d6 |           8 |                8000 | COMPLETED    |
|   2026 | pearson_only     | E1       | matched             | 448c5aebe1aa2baab55a6b544d0b6b2f757a2f203372cfcf1bdcfb83366d213c |           8 |                8000 | COMPLETED    |
|   2026 | static_fusion    | E1       | matched             | 5e12da96867be67ae02b24efa480190230fbdc69c79c1eef8ecb1dd4f8046e0c |           8 |                8000 | COMPLETED    |
|   2026 | Entropic         | E2       | original_ft_assumed | 9930d7fa144f3435b27c9cfd321a8dca98bbe816a84525cd6cb83df66214e091 |           8 |                8000 | COMPLETED    |
|   2026 | Entropic         | E2       | matched             | 9930d7fa144f3435b27c9cfd321a8dca98bbe816a84525cd6cb83df66214e091 |           8 |                8000 | COMPLETED    |
|   2026 | dynamic_feedback | E2       | matched             | 4c8f19fe0b1c13f48a8f884ff4f72f7b80f35a7da919e6379ec49ed1ff480f97 |           8 |                8000 | COMPLETED    |
|   2026 | dynamic_schedule | E2       | matched             | 579d94137d504a572c5187f99c7076b1be81630c9eda187e1ae4330754c16cbf |           8 |                8000 | COMPLETED    |
|   2026 | l1_only          | E2       | matched             | 6f7a8a019764f2219a8e56ff0a98b8bc34e3ee9f63ee42ee3c48d38a3101ac0f |           8 |                8000 | COMPLETED    |
|   2026 | pearson_only     | E2       | matched             | 79aca1909fd39dfa30035592c166b6ea3e80458c1768765adbb2eec15c49edf6 |           8 |                8000 | COMPLETED    |
|   2026 | static_fusion    | E2       | matched             | 06686953e19c924bc0c7d556f6e73a1d518cadad5413a0b695f90a64bb9c2408 |           8 |                8000 | COMPLETED    |
|   2026 | Entropic         | E3       | original_ft_assumed | 3b496cb2f32b5fcfb3274737cd58010de20db5f15dccd24a7049ac399c110206 |           8 |                8000 | COMPLETED    |
|     42 | Dense            | Dense    | baseline            | d5471cd24e17efd7c500f853271de0c81cb8ac8220e35775f8b9e99decd15b31 |           0 |               20000 | COMPLETED    |
|     42 | Entropic         | E1       | original_ft_assumed | bd25f460bb0686674e783dfddf2fb2ce2b45e1fd723407070ceb285cf72eaab5 |           8 |                8000 | COMPLETED    |
|     42 | Entropic         | E1       | matched             | bd25f460bb0686674e783dfddf2fb2ce2b45e1fd723407070ceb285cf72eaab5 |           8 |                8000 | COMPLETED    |
|     42 | dynamic_feedback | E1       | matched             | 920b494610b75710b51c29c84482be04b0f9b4c7b98b05474ac06ffc79f74872 |           8 |                8000 | COMPLETED    |
|     42 | dynamic_schedule | E1       | matched             | 95284f779eb753f224763739a57fd79c4b35bc7a3684de26c57f1be2a4658d63 |           8 |                8000 | COMPLETED    |
|     42 | l1_only          | E1       | matched             | 8e6d8a544ca024bbeb50a0d5a64ff429107105c45c3eb08e3643b5e28d5d7ee3 |           8 |                8000 | COMPLETED    |
|     42 | pearson_only     | E1       | matched             | 0373c3b2e909412fd34a488a74e423f63592b20fba9985d789ebf43e306fc4d3 |           8 |                8000 | COMPLETED    |
|     42 | static_fusion    | E1       | matched             | ceae8adc6fd5c8dcf3ae17671f4e12e56498256f581ec0e59c5c2661c2922693 |           8 |                8000 | COMPLETED    |
|     42 | Entropic         | E2       | original_ft_assumed | 2a25ec3489344a3802c41eb65dd9be6f3012e2127919fa0db7635c0596845b4a |           8 |                8000 | COMPLETED    |
|     42 | Entropic         | E2       | matched             | 2a25ec3489344a3802c41eb65dd9be6f3012e2127919fa0db7635c0596845b4a |           8 |                8000 | COMPLETED    |
|     42 | dynamic_feedback | E2       | matched             | 39d4d8809b867c0e66809e8436d74b1fba78f8cdd0dced59d184d64e51886f17 |           8 |                8000 | COMPLETED    |
|     42 | dynamic_schedule | E2       | matched             | 2b1b8af7f0a45080aa3f33584d97f406a540157c7b3e20cf6f2c206176f14bb1 |           8 |                8000 | COMPLETED    |
|     42 | l1_only          | E2       | matched             | 812eac4313e4c9adef1b17e74596c46e93ad96ccc50562e6cb34656c1aa7d086 |           8 |                8000 | COMPLETED    |
|     42 | pearson_only     | E2       | matched             | f0bd2a0380ca1afe0adb613226e895544e1128a7beaf06fa496032230cac397a |           8 |                8000 | COMPLETED    |
|     42 | static_fusion    | E2       | matched             | 70abfe3804422f54bbc4792118224d7c6fbfce6dfa1bc6cfb3de24659aa9e639 |           8 |                8000 | COMPLETED    |
|     42 | Entropic         | E3       | original_ft_assumed | 5806c94039b0951eb062e189796afc9eca6eff319aa0680fcba89326e4d18fe3 |           8 |                8000 | COMPLETED    |