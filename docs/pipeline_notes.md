# 如何核對這份投稿評估

[閱讀報告](REPORT.md) · [主圖](evidence.pdf) · [分析資料表](results.xlsx)

## 本次更新的配對參考評估

[主分析圖](reference_figure.pdf) · [獨立點估計重現包](paired_benchmark.zip) · [分析設計](reference_plan.md)

若只重算兩張主表，解壓後依 paired_benchmark/README.md 執行即可。重現包只含位置、匿名化識別欄及標準函式庫程式。本目錄的 results.xlsx 共 19 張工作表，更正後的內部五折表在 eval_ok 的 eligible，早期 replication 中 cv 階段的 overall 使用全部有位置標籤資料。

完整工作流程沿用下方環境。建立舊版模型預測與 outoffold.tsv 後，以專案 Python 依次執行 reference_inputs.py 和 reference_analysis.py。以 GPU 執行 bash "$D/reference_dm.sh"。再以專案 Python 跑 reference_checks.py、prepare_release.py、bounds.py、paired_figure.py 和 publish_local.py。最上層 bounds.py 使用家族重抽，各組做 10,000 次。壓縮檔內的同名程式是獨立交叉核對，用標準函式庫列舉每個蛋白的候選參考，僅產生點估計。兩組資料無相同序列，可能有同研究或同蛋白家族。外測的每個蛋白使用與原 X1b 相同的兩筆 PSM 門檻。

這是本機的事後驗證目錄。原專案在 ../../subcellular_localization，當時 HEAD 為 59ce7fc。需保留原有資料、封存模型及已安裝的環境。此目錄尚未整理成可公開散布的獨立套件。未修改原專案及 Notion，也未發表資料或模型。

## 先看表

- evidence.tsv 中 x_hits 指本次三種子線性模型，other_hits 指 vs 欄的模型。tol 是容許的殘基偏差。delta、lo、hi 為比例，乘 100 得百分點。forced 指自行要求 DeepMaT model0 的 CRF 至少輸出一個合法位置。native 計法把長度零轉成 1 存檔，該值在主資料必為未命中。
- paired.tsv、coverage.tsv、stress.tsv、linear.tsv 的第一方是原 X1。ablation.tsv 以 method 為第一方。replication.tsv 的 cv 是線性減深層，noICP_train 是移除 ICP55 後減 vs。context.tsv 的 short 是編碼器只看前 200 位。acetyl.tsv 包含 AUC 和聯合命中，應依 comparison 分辨。
- observations.tsv 以序列 SHA 和家族編號連結。DM1_A 和 DM1_B 是同一批列用不同參考座標，不能合併。outoffold.tsv 為 R2 已有位置標籤者各自的家族折外預測，分類陰性不在其中。startbands.tsv 為診斷分段。詳細工作順序見 design.md 和 crossval.md，後者在主資料看過後建立。

## 使用現有結果核對

以下由原研究目錄執行，重算會覆寫本目錄的衍生表及圖。predict.py 刻意要求建立新檔，產生的核對檔不可覆寫。

```bash
cd "$RELOC_REPO"
export D=../reloc_review_20261218/ismb
export PYTHONPATH="$D:scripts" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=/tmp/relocfig HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=.venv/bin/python
"$P" "$D/predict.py" data/processed/x1_emb_esmc.h5 "$D/recheck.tsv" --keys "$D/eval.fa"
cmp "$D/recheck.tsv" "$D/roundtrip.tsv"
"$P" "$D/audit.py"
"$P" "$D/evidence.py"
"$P" "$D/cvscore.py"
"$P" "$D/confirm.py"
"$P" "$D/figure.py"
```

predict.py 只依賴 NumPy、h5py 及相鄰的 head15.npz。輸入為 HDF5，每條蛋白一個鍵，從第一個殘基開始的 ESM-C 600M 最後層特徵，每列 1,152 維，無 BOS、EOS 或填充。訓練時編碼器看前 1,022 位，位置層取前 200 列。最高分是模型相對分數，沒有跨研究的機率保證。head15.npz 的 SHA-256 為 4c640496653e39a6d34da20e86d1312b91d64a4fd3e06bdf7c58014cba62281a。

## 從原研究的快取和封存輸入重建

在具備相同快取、GPU 和目錄配置的節點執行。原版 ESM-C 權重使用機器已有的本機快取。請用分析目錄副本重建，以保留本次輸出。下列是相依順序，網路與原始譜圖重搜均不需要。

1. 用上述 Python 執行 inputs.py，再執行 bash "$D/homology.sh" 及 bash "$D/deepmat.sh"。前者呼叫既有的 DIAMOND 與 MMseqs2。後者使用 ../dm1 的離線安裝、model0 和專用環境，會先確認原始檔案指紋。
2. 依次執行 paired.py、coverage.py、audit.py、acetyl.py。乙醯化另依賴上一層的 checks.py。執行 extra.py write，再分別跑 bash "$D/extra.sh" deepmat 和 bash "$D/extra.sh" predict，之後執行 stress.py。以 ../GeneCAD/genecad-blackwell/.venv/bin/python 執行 force_dm.py。
3. 用原專案 Python 依序執行 ablation.py maskMS、ablation.py random、summarize.py、linear.py、linear_score.py、transfer.py、controls.py、first200.py。transfer.py 重新擬合並檢查線性預測，輸出權重及其他測試組的預測。執行 cv.py cvlinear、cv.py cvdeep，然後執行上一節的核對。若副本尚無 roundtrip.tsv，以 predict.py 建立。
4. 舊九折另跑 older.py。此程式引用 reports/SETVAL_20261218 內的原始函式，僅替換輸出路徑及修正兩個越界情況。錯誤保留在 older.log、legacy.log。成功紀錄在 legacy2.log。
5. 所有模型比較均為同列配對。bootstrap 以 20261218 為隨機種子，每列 4,000 次。audit.py 獨立重核 X1 的若干比較。confirm.py 用整數逐條重算主表、家族符號檢驗及輸入長度對照。展示檔用 publish_local.py 生成，只有本機輸出。
