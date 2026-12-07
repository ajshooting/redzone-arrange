# redzone-arrange

「RED ZONE」系アレンジ（音MAD・東方アレンジ等の「〇〇 ZONE」シリーズ）の音声ファイル（`.mp3` / `.wav`）を入力とし、候補 MIDI（`ZONES_midi/*.mid`・52 曲）の中から**元のアレンジ曲を機械学習なしの信号処理アルゴリズムで特定・ランキングする**プロジェクトです。

---

## 主な特徴
- **ゼロショットで新曲対応**: 新しいアレンジ MIDI を `ZONES_midi/` に追加するだけで再学習なしに判定可能。
- **共通伴奏グループを高精度に識別**: MIDI の 4 トラック（メロディ / コード / アルペジオ / ベース）を自動分類し、伴奏が他曲と完全一致する RED ZONE 派生曲群でも Track 0 メロディ＋局所コントラストで分離。
- **全 12 半音・連続転調対応・広域テンポ・長尺 MAD 対応**: 共有 1D-FFT による全ラグ一括 **Block-Viterbi DP（約 1.5 秒ブロックごとの動的キー追跡）**、ピーク窓超過集約、Stage 2 マルチシフト＆復調 2 系統 DTW を組み合わせ、数十秒で複数回転調する音MADでも高精度に特定。
- **部分解析 & メドレータイムライン解析**: `--start` / `--end` による切り抜き判定や、`--timeline` による長尺合作の区間別推定に対応。

---

## 精度サマリ（実音声 47 曲・22 アレンジ × 候補 MIDI 52 曲）

| 指標 | 旧ベスト (旧融合 / 7曲) | Improved v3 (47曲・固定キー) | **現行 Improved v4.2 (47曲・転調追跡＋非アルペジオ＋ハブ校正)** |
|---|---:|---:|---:|
| **Top-1** | 0.429 (3/7) | 0.830 (39/47) / 実質 0.894 (42/47) | **0.915 (43/47) / 実質 0.979 (46/47)** |
| **Top-3** | 0.714 (5/7) | 0.894 (42/47) / 実質 0.957 (45/47) | **0.936 (44/47) / 実質 0.979 (46/47)** |
| **MRR** | 0.575 | 0.874 / 実質 0.926 | **0.936 / 実質 0.981** |

※ 「実質」は `Mermaid ...` タイトルの 3 曲（いずれも `MAR-MAID.mid` を `shift=+0` で 1 位的中）を実際の原曲 `MAR-MAID.mid` 正解として集計した値です。22 アレンジ中 **21 アレンジで Top-1 100%**、全 47 曲中 **46 曲で Top-1** を達成しています。強制転調テストでも、6 秒 2 回転調 `(0→+2→+4)` で Top-1 が `12.5% → 68.8%`（5.5 倍）、16 秒 3 回転調 `(0→+2→+4→+5)` で `68.8% → 87.5%` へ向上しています。

---

## クイックスタート

依存ライブラリ: `librosa`, `pretty_midi`, `numpy`, `scipy`（ローカル `.venv` 環境で実行）

```bash
# 1. 通常の 2 段階推定（zone_sounds2/*.mp3 を自動検出して精度集計）
.venv/bin/python match_improved.py --eval

# 2. 超軽量モード（Stage 1 共有 FFT + 区間投票のみ、DTW スキップ）
.venv/bin/python match_improved.py --no-dtw --eval

# 3. 特定の音声ファイルを指定して上位 5 件を表示
.venv/bin/python match_improved.py --audio-glob "zone_sounds2/YOUKAIZONE*.mp3" --top-n 5

# 4. 音声の一部分（例: 12秒〜24秒）だけ切り出して判定
.venv/bin/python match_improved.py --audio-glob "path/to/audio.mp3" --start 12.0 --end 24.0

# 5. 長尺動画・合作メドレーの区間別タイムライン解析
.venv/bin/python match_improved.py --audio-glob "path/to/medley.mp3" --timeline --window-sec 6.0 --hop-sec 3.0

# 6. 任意: MIDI 特徴量キャッシュを使う（未指定時はディスク書き込みなし）
.venv/bin/python match_improved.py --eval --cache-path .midi_cache.npz

# 7. 軽量ユニットテスト実行（Python 20件・約0.8秒 / JS 6件）
.venv/bin/python -B -m unittest discover -s tests -v
/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc -m tests/test_extension_js.mjs
```

---

## Chrome / Brave 拡張機能 (`extension/`)

ビルド不要・Pure JS (ES Modules) + Web Worker で動くサイドパネル型 MV3 拡張機能も同梱しています。MIDI 本体ではなく事前抽出した `uint8` クロマ特徴量（[extension/data/fingerprints.bin](extension/data/fingerprints.bin)・**489 KB**）のみを使用します。

- **精度（Pure JS v4.3 移植版・47 曲フル尺実測）**: 実質 **Top-1 93.6% (44/47)** / **Top-3 95.7% (45/47)** / **MRR 0.949**（アルペジオ除外＋ハブ校正により `HINA ZONE` / `PETAN ZONE` の誤検出は 6 秒・フル尺ともに **0 件**、16 秒 3 回転調 Top-1 `87.5%`、6 秒 2 回転調 Top-1 `43.8%` / Top-3 `62.5%`）
- **速度（最適化後・実測中央値）**: 48 kHz 6 秒で DSP **`57 ms`**・半リアルタイム **`105 ms`**・最終判定 **`183 ms`**、フル尺（25〜37 秒）でも最終判定 **`1.34 秒`**（最適化前 4.67 秒比 **3.5 倍高速化**）
- **転調＆処理中表示**: 確度の高い転調（固定キー比ゲイン `+0.035` 以上）を `0→+2→+4` 形式で表示し、アルペジオのみ・メロディ弱区間は `確定・低確度` として表示。停止時の全体判定中は進捗ステージ付きスピナー（`処理中…`）を表示します。

### 導入手順（Brave / Chrome）
1. `brave://extensions`（または `chrome://extensions`）を開き、右上の **デベロッパーモード** を ON にする
2. **「パッケージ化されていない拡張機能を読み込む」** をクリックし、このリポジトリ内の `extension/` フォルダを選択する
3. YouTube などの動画タブを開いた状態でツールバーの **RED ZONE** アイコンをクリックするとサイドパネルが開きます
4. **「連続モニターを開始」**（デフォルト `連続`、`6秒 / 10秒 / 15秒` 切替可、`タブ音声 / タブ選択 / マイク` 切替可）を押すと、タブの再生音をミュートせず録音しながら直近 10 秒で半リアルタイム更新し、停止時に連続録音した全体（最大 120 秒）で最終判定を行います

### 特徴量バイナリの再生成（MIDI 追加時）
```bash
.venv/bin/python export_fingerprints.py
```

---

## ドキュメント

- [docs/IMPROVEMENT_DESIGN.md](docs/IMPROVEMENT_DESIGN.md) — 設計方針、MIDI 構造解析の知見、処理パイプライン図、7 曲・47 曲ベンチマーク推移、失敗原因分析、今後の展望
- [docs/ARCHITECTURE_AND_CHANGES.md](docs/ARCHITECTURE_AND_CHANGES.md) — パッケージ構成、リファクタリング＆全バグ修正履歴、テスト方針
- [docs/EXPERIMENT_REPORT_2026-04-21.md](docs/EXPERIMENT_REPORT_2026-04-21.md) — 初期実験（MY-BEST / V1〜V3 / 旧融合）の記録

---

## データ配置（Git 除外対象）
- `ZONES_midi/*.mid`: 候補 MIDI 群（52 曲）
- `zone_sounds2/*.mp3`: 検証・クエリ用音声群
- `.env`: 任意（YouTube Data API 等を利用する場合の `YT_API_KEY` 配置用、`.gitignore` 除外済み）
