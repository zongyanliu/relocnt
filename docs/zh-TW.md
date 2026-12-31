# reLocNT 快速上手

先用實驗或定位工具確認蛋白質會進入質體或粒線體，再用 reLocNT 預測成熟蛋白的第一個殘基。它會為每條有效序列給出一個位置，不能用分數判斷蛋白所在的胞器。

## 先跑五筆範例

建議使用 Python 3.12 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。如果已下載原始碼，解壓後進入專案目錄，從第三行開始。

```sh
git clone https://github.com/zongyanliu/relocnt.git
cd relocnt
uv sync --locked
uv run --no-sync relocnt-selfcheck
uv run --no-sync relocnt --example --out demo.tsv
```

安裝依賴時需要網路。自檢與附帶範例可離線執行，無須 GPU 或下載 ESM-C。看到 `Passed: 5/5` 代表程式重現了五筆參考輸出。第一筆預測位置為 37，表示移除前 36 個殘基。

## 換成自己的 FASTA

使用含完整 N 端的前驅蛋白序列。每筆標頭的第一個欄位須唯一。支援 `.fasta` 和 `.fasta.gz`。第一次從原始序列推論會下載約 2.4 GB 的 ESM-C 600M 權重。

```sh
uv sync --locked --extra embed
uv run --no-sync relocnt precursors.fasta --device cpu --out sites.tsv --mature-fasta mature.fasta
```

`sites.tsv` 的 `mature_start` 從 1 起算，`mature_sequence` 是預測的成熟序列。`score` 用來比較同一條蛋白質的候選位置。模型只搜尋第 2 至第 200 位。為保護既有結果，每次執行請使用新的輸出檔名。

## 檢查切點附近的分數和單點替換

v0.3.0 的離線範例可用 `uv run --no-sync relocnt scan-edits --example --out-dir demo --markdown`。自己的 FASTA 需要先安裝上方的 embed 套件。

```sh
uv run --no-sync relocnt scan-edits precursors.fasta --summary-only --out-dir wild
uv run --no-sync relocnt scan-edits precursors.fasta --mode construct --out-dir edits --markdown
```

讀取 `summary.tsv` 時，精確切點看 `wt_top1_score`，前後兩位以內的區域看 `pm2_mass`。兩者皆為未校準的排序分數。`--summary-only` 只算原序列。要比較替換，從 `mutants.tsv` 查看原位分數變化及切點是否偏移。

預設選取上限為 50 條，可用 `--ids` 指定蛋白。預設視窗涵蓋 P5 到 P4′。每條序列的 `construct`、`ala`、`sat` 模式分別最多計算 7、9、171 次單點替換。N-degron 標記只表示序列分組，無法判定體內穩定度或半衰期。[完整欄位與判讀界線](scan-edits.md)

## 使用 GPU

建議為 GPU 另開一個 Python 3.12 環境。依 [PyTorch 安裝頁](https://pytorch.org/get-started/locally/) 選擇符合驅動程式的版本，再從專案根目錄執行下列指令。Linux 和 Windows 的 `uv sync` 使用 CPU 版 PyTorch，請避免在已設定 GPU 的環境執行。

```sh
python -m pip install ".[embed]"
relocnt --devices
relocnt precursors.fasta --device auto --batch-size 4 --out sites-gpu.tsv
```

可用 `--device cuda:0` 指定 NVIDIA 顯示卡。AMD ROCm 使用 `rocm:0`，Apple 晶片使用 `mps`，Intel GPU 使用 `xpu:0`。目前已實測 Linux CPU 與 NVIDIA H100，其餘裝置仍待硬體驗證。遇到記憶體不足時先把 `--batch-size` 降至 1。

[其他安裝方式](alternative_installation_methods.md) · [完整參數與 HDF5 格式](usage.md) · [評測資料](REPORT.md)
