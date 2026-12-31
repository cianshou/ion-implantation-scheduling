# DQIAM 期末實作｜SMT2020 離子植入站排程

本實作為為研究所課程的期末實作。而排程程式開發、實驗設計與執行，以及結果分析皆由我獨立完成。
這項實作把四批工單的強化學習雛型，接到以 SMT2020 參數建立的植入站案例。在同一個排程環境中比較規則派工、GA、PSO 和三種 Q-learning，並以相同工單、機台和評分規則測試 IAM、雙 Q 表及新增派工規則的效果。

先讀 [RESULTS_ZH.md](RESULTS_ZH.md)。第一次驗收時，可先打開 `results/semester/validation/30job_checks.csv` 看原案例有沒有重現，再看 `results/semester/summary.csv` 和下列圖表。

## 主要結果

- **SlackAware。** 在原設定的 540 份案例中，固定換線懲罰與 SlackAware 有 538 份綜合成本相同。詳見 [同案例配對結果](results/followup/slack/paired_effects.csv)。
- **DQIAM。** 在 32,000 回合的補充實驗中，相較 IQRL，小型正常情境的綜合成本低 3.51%，中型集中到達情境則高 2.74%。這兩組結果各來自 5 份案例，每份 3 個訓練種子。

![DQIAM 與 IQRL 在 1,000 和 32,000 回合的配對成本差](results/followup/rl/paired_effects.png)

本版保留逐次結果、摘要、代表性圖表與少量逐批排程範例。完整的逐批紀錄、案例及訓練曲線明細可用下列指令重新產生。

## 在 Windows 重跑

先依下方步驟安裝套件並準備 SMT2020 資料，再從 Windows 檔案總管雙擊以下任一個檔案。

| 啟動檔 | 執行內容 |
|---|---|
| `Run_All_Experiments.cmd` | 執行程式驗收、九種方法的正式比較、權重敏感度、三種 RL 的 32,000 回合長訓練，最後查核兩組輸出。長訓練每個規模與情境跑一份案例。 |
| `Run_With_Paper_Budget.cmd` | 跑完上述實驗後，加跑 `paper_budget`。每個規模與情境用 30 份案例，RL 每份訓練 32,000 回合，GA／PSO 也使用較大的搜尋預算。請預留較長執行時間。 |

每次執行都會在 `results` 下建立新的 `run_...` 資料夾。執行完畢後，視窗會顯示輸出路徑並等你按鍵。比較結果可從各組輸出的 `summary.csv`、`paired_effects.csv` 和 `figures/` 開始看，`manifest.json` 記錄實際使用的預算與設定。和論文比較時，請一併參照成果說明中的資料來源與排程假設差異。

### 首次安裝與個別重跑

在 VS Code 開啟專案資料夾，從 PowerShell 執行。下列指令使用 Python 3.11。第一次執行時，`inspect_smt2020.py` 會從第三方資料來源下載 SMT2020 檔案，`build_smt_case.py` 會據此產生 30 批的驗證案例。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe inspect_smt2020.py
.\.venv\Scripts\python.exe build_smt_case.py
.\.venv\Scripts\python.exe verify_project.py
.\.venv\Scripts\python.exe run_experiments.py --profile quick --output results/my_quick
```

`verify_project.py` 核對原 30 批案例、逐批資料、機台銜接、MINRUN 延後處理、報廢、非法動作、ε 重設及資料結構。快速模式會跑各規模和情境，每組兩個案例。若只驗算數值，可加 `--no-plots` 並省略安裝 Matplotlib。

| 想做的事 | 可用指令 |
|---|---|
| 重跑主要實驗，保留本次交付數據 | `py run_experiments.py --profile semester --output results/my_semester` |
| 只跑小型正常情境的 RL 長訓練 | `py run_experiments.py --profile long --scales S --scenarios normal --methods QRL IQRL DQIAM --output results/my_long` |
| 重跑九組長訓練 | `py run_experiments.py --profile long --methods QRL IQRL DQIAM --output results/my_long_all` |
| 重新畫圖 | `py visualize_results.py results/my_semester` |
| 使用 30 個案例、32,000 回合的擴充預算 | `py run_experiments.py --profile paper_budget --output results/my_paper_budget` |

以順序執行方便除錯時可指定 `--workers 1`。使用虛擬環境時，用 `.\.venv\Scripts\python.exe` 取代表中的 `py`。演算法輸出由種子控制，實際秒數依電腦與工作程序數量改變。

## 重跑補充對照

```powershell
.\.venv\Scripts\python.exe run_followup.py slack --output results/my_followup_slack
.\.venv\Scripts\python.exe run_followup.py rl --output results/my_followup_rl
```

這兩個指令各使用新的輸出資料夾。`slack` 比較 Greedy、Fixed、固定換線懲罰及 SlackAware。它使用原有案例種子和 30 個新種子，並對原有案例分別測試等待期限減半和關閉 MINRUN，三類設定共用原案例的正規化界線。`rl` 在小型正常和中型集中到達上，每組用 5 個案例種子和每案例 3 個訓練種子。IQRL 與 DQIAM 從同一條訓練過程取第 1,000 和 32,000 回合的 Q 表，用關閉探索的策略逐筆驗算排程。

`runs.csv` 保留逐次結果，`paired_effects.csv` 保留同案例配對差與區間。RL 比較先對每個案例的三個訓練種子取平均，再以案例估計區間。SlackAware 跨九組彙總時，以共用的案例種子為抽樣單位。`examples/` 保留代表性排程，`manifest.json` 記錄設定與查核筆數。

## 從資料到比較表

1. **建立案例。** 從 SMT2020 HVLM 取植入設備群、工序模板、加工時間、銜接間隔、裝卸、換線及 MINRUN。每個案例先放入十種配方，再依各群機台比例抽工序模板。相同規模、情境、案例種子由所有方法共用。
2. **建立共用排程。** `Environment` 讀取當批工單和目前機台，算何時可換線、何時開工、機台何時可接下一批、整批何時完成。合法派工更新機台狀態與績效，等待超時則記報廢並保留機台原狀態。
3. **替換選機方法。** 固定、Greedy、SPT、SlackAware 依規則選機。GA、PSO 用同一環境評估候選排程。QRL、IQRL、DQIAM 使用相同環境互動後，再以學到的 Q 值評估排程。
4. **整理可追溯結果。** 批次入口保存案例、逐次 KPI、平均與樣本標準差、逐案例配對比較、敏感度分析及代表性派工明細。原始資料檔的 SHA-256 與執行設定寫入 `manifest.json`。

## 各規模和到達情境

| 規模 | 正常／集中到達 | 加入 20% 急單後 | 取用機台 | 配方 |
|---|---:|---:|---:|---:|
| S | 50 批 | 60 批 | 10 台 | 10 種 |
| M | 100 批 | 120 批 | 10 台 | 10 種 |
| L | 150 批 | 180 批 | 15 台 | 10 種 |

設備群依序為 `Implant_128`、`Implant_132`、`Implant_91`、`Implant_119`。S、M 取 3／3／3／1 台，L 取 5／5／4／1 台。機台數是從各群可用台數內選出的實驗配置。工單依原工序的設備群取得可用機台，不另外假設群內逐台加工差異。前 3 群各含 3 種換線配方，`Implant_119` 取一種 `SU282`。提供的表格沒有列出 `SU282` 的換線時間或 MINRUN，本實驗採 0 分鐘且無 MINRUN。

- **正常。** 自訂每 15 分鐘釋出 4 批，普通工單以 240 分鐘為等待上限。
- **急單。** 保留正常情境的工單和到達時間，再隨機插入原件數 20% 的急單，其等待上限為 120 分鐘。
- **集中到達。** 維持原件數，約 55% 移到相距 6 分鐘的兩個釋出點。

這些到達時間、等待上限、抽樣工單與設備群取樣配置都是本專題設計。SMT2020 提供的是工廠模擬參數。本站案例省略整廠上下游、運輸、設備故障與保養，原始工序資料中的跨站 CQT 也沒有直接換算成本站等待期限。

## 問題模型與演算法

| 要素 | 實作 |
|---|---|
| State | 環境保留工單索引、釋出時鐘、機台可用時間、配方、連續批數和累計績效。正式對照的表格式 Q 值以工單編號為索引，呼應原文的工單×機台表示；設定另提供 `context` 可加上離散化的相同配方機台數和剩餘等待裕度。 |
| Action | 每一步替當前工單選一台機台。IQRL、DQIAM 依相容性、換線規則、MINRUN 建立當步有效清單。已排有其他工作的機台可在先前工作釋出後接單。 |
| Transition | 準備開始時間為目前決策時間、到達時間、機台可用時間的最大值。開始加工時間等於準備開始加設定時間。機台銜接時間和整批完成時間分別計算，因此同台前後批可以存在銜接加工尾段。 |
| 等待與可行性 | 超過最晚開工時刻就整批報廢，等於期限仍可加工。配方相容且有換線規則才可派工。要切換配方時，上一配方必須達到 MINRUN。暫時無可行機台的工單延後，之後若仍無法解鎖便以 `minrun_blocked` 記錄。此硬限制是實作選擇，SMT2020 模擬器將 MINRUN 用於派工排序。 |
| 指標與回饋 | 最小化複合成本，使用完工時間、設定次數和報廢晶圓片數。設定次數含有正耗時的初始設定。每次合法派工的逐步回饋等於派工前成本減派工後成本，未折扣總和對應期末成本。RL 訓練使用 γ=0.9，因而會區別成本出現的先後。 |

每個指標用同一組事前可計算的界線正規化。完工時間上界是釋出時程上界、最長等待及最長整批加工時間之和。其餘為工單數及晶圓總片數。初始成本為 0。設定三組權重 A、B、C，順序為完工時間／設定次數／報廢量，分別為 0.5／0.3／0.2、0.4／0.3／0.3、0.6／0.2／0.2。

| 方法 | 選機與學習方式 |
|---|---|
| Fixed | 同一配方選固定偏好的可行機台；優先機台暫不可用於該配方時，採同一循環順序挑其他合法機台。 |
| Greedy | 對目前工單挑預計整批完成時間最早的機台。 |
| SPT | 同時間釋出的工單先排短工序，平手依優先度、原始順序；選機取最早開工。由於同一工單在同群機台上的加工時間一致，這兩個選機指標可能產生相同結果。 |
| GA、PSO | 同一組基因含同一釋出時刻內的工單優先序及選機順位。GA 用菁英保留、排名抽樣、單點交配與變異，PSO 用收縮係數、個體最佳與群體最佳。兩者都用同一解碼器及固定評估次數；搜尋是已知案例的離線比較。 |
| QRL | 單 Q 表、無 IAM。非法動作由環境拒絕，學習扣分、記錄一次無效嘗試，再重選同一工單。非法嘗試的扣分只用於訓練，共同評分仍用實際排程的三個指標。 |
| IQRL | 單 Q 表、有 IAM。探索、最大 Q 選擇與下一狀態估值均只在合法機台中進行。 |
| DQIAM | 有 IAM；隨機決定當步主要 Q 表，主表選下一步動作、副表估值，更新主表。評估時以兩表相加選機。 |
| SlackAware | **新增規則。** 先挑能在期限內開工的候選機台，再比較整批完成時間及換線加權成本。裕度小時給換線較小額外權重，裕度大時傾向沿用既有設定。和 Greedy 做同案例配對比較。 |

派工在各工單釋出後依既定順序做機台預約。除 MINRUN 延後隊列外，規則與 RL 在一個釋出時刻內依 SPT、優先度和原始順序決定當前工單。範例中，假設 J1 第 0 分鐘完成準備並開工，機台占用 6 分鐘，整批需 8 分鐘。第 6 分鐘 M1 可接 J2，第 8 分鐘 J1 整批才完成。甘特圖把占用區段畫成長條，整批完成另用短線標記。

## 檔案怎麼接

| 檔案 | 角色 |
|---|---|
| `build_smt_case.py`、`inspect_smt2020.py` | 保留 30 批案例生成與原始資料讀取；增加正式案例生成函式。 |
| `scheduler.py` | 共用排程與環境介面，實現原先 `schedule_one_job()` 的共享用途。 |
| `baselines.py`、`optimizers.py` | 實作規則與 GA、PSO，比較方法可以換，排程計算由環境統一。 |
| `rl_agents.py` | 單表、雙表、兩種 IAM 選擇方式、α 衰減、ε 衰減和重設。 |
| `experiment_config.json`、`run_experiments.py` | 決定與執行案例、方法、種子和預算。 |
| `visualize_results.py`、`verify_project.py`、`audit_results.py` | 從輸出重畫圖表與核對程式行為。 |
| `main.py`、`run_smt_schedule.py`、`run_smt_greedy.py` | 原檔與其 `outputs` 留作教學、歷史輸出和整合比對。 |

本專題參考 Wang、Yang、Lin 的 *A novel double Q-learning with invalid action masking for semiconductor ion implantation scheduling problem*（*Computers & Industrial Engineering*, 211, 111620，DOI [10.1016/j.cie.2025.111620](https://doi.org/10.1016/j.cie.2025.111620)）及 Kopp 等人的 *SMT2020—A Semiconductor Manufacturing Testbed*（DOI [10.1109/TSM.2020.3001933](https://doi.org/10.1109/TSM.2020.3001933)）。來源檔來自使用者提供的 [PySCFabSim-release SMT2020_HVLM 資料](https://github.com/prosysscience/PySCFabSim-release/tree/master/datasets/SMT2020_HVLM) 副本，實際檔案雜湊可在各次執行的 `manifest.json` 核對。
