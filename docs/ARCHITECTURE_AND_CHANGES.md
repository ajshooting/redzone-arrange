# アーキテクチャ構成 & リファクタリング・修正履歴

本ドキュメントでは、`redzone-arrange` のモジュール構成、各スクリプトの役割、リファクタリングおよびバグ修正の詳細、テスト方針をまとめています。

---

## 1. ディレクトリ・モジュール構成

```text
redzone-arrange/
├── README.md                         # プロジェクト概要・クイックスタート
├── match_improved.py                 # 【現行主力 CLI】2段階照合・部分解析・タイムライン解析
├── export_fingerprints.py            # 拡張機能向け軽量バイナリ (RZFP v1) 書き出しツール
├── extension/                        # Chrome / Brave MV3 サイドパネル拡張機能（Pure JS・ビルド不要）
│   ├── manifest.json                 # MV3 マニフェスト (sidePanel, tabCapture, activeTab)
│   ├── background.js                 # アクションクリックでサイドパネル起動・tabCapture ID 取得
│   ├── sidepanel.{html,css,js}       # サイドパネル UI・タブパススルー録音・マイク切替・レベルメーター
│   ├── pcm-worklet.js                # AudioWorklet モノラル PCM キャプチャ
│   ├── worker.js                     # Web Worker（単一パスリサンプリング＋半リアルタイム/最終判定）
│   ├── dsp.js                        # Pure JS DSP（窓付き sinc リサンプラ・STFT・帯域HPSS・CQTクロマ）
│   ├── matcher.js                    # Pure JS Improved v4 照合器（All-Lag Block-Viterbi・2-for-1 FFT・復調DTW）
│   ├── icons/icon{16,48,128}.png     # 拡張アイコン
│   └── data/fingerprints.bin         # 52 曲 uint8 クロマ特徴量バイナリ (489 KB・MIDI 非同梱・arpOverlap メタデータ付)
├── redzone_arrange/                  # 共通ライブラリパッケージ
│   ├── __init__.py                   # 公開定数・設定ヘルパ
│   ├── config.py                     # 定数 (SR/HOP/FPS等)・V3Config・パス自動解決
│   ├── labels.py                     # 安全なラベル推定・Top-1/Top-3/MRR/LOOCV評価
│   ├── features.py                   # MIDI役割分類・トラック重み付け・局所コントラスト・音声特徴抽出
│   ├── matching.py                   # 共有1D-FFT相互相関・無音耐性DTW・V3ランキング
│   ├── fusion.py                     # 線形融合・RRF・正規化済み動的ゲート融合
│   └── improved.py                   # All-Lag Block-Viterbi 転調追跡＋マルチシフト復調2系統DTW・ピーク窓集約・タイムライン解析
├── tests/                            # 軽量ユニットテスト（Python 20件・JS 6件・音声I/O不要）
│   ├── test_core.py                  # リファクタリング基盤・FFT厳密一致・ラベル・融合・LOOCV検証
│   ├── test_improved.py              # 役割分類・局所コントラスト・All-Lag Block-Viterbi 3回転調復元・片側ハブ校正検証
│   └── test_extension_js.mjs         # Pure JS リサンプラ (5 SR)・RZFP 読込・DTW無音耐性・3回転調・ハブ校正検証 (jsc 実行)
├── docs/                             # ドキュメント群
│   ├── IMPROVEMENT_DESIGN.md         # 設計方針・アルゴリズム詳細・47曲ベンチマーク・失敗分析
│   ├── ARCHITECTURE_AND_CHANGES.md   # 本ドキュメント（モジュール構成＆修正履歴）
│   └── EXPERIMENT_REPORT_2026-04-21.md # 初期実験レポート（履歴保存）
├── MY-BEST.py                        # 旧ベースライン CLI (Top-K=3 CQT + DTW)
├── MY-BEST-FUSION.py                 # 旧主力 CLI (MY-BEST + V3 固定線形融合)
├── compare_and_fuse.py               # MY-BEST vs V3 vs 融合の比較 (+ LOOCV)
├── fusion_search_advanced.py         # RRF 順位融合探索 (+ LOOCV)
├── fusion_dynamic_gate.py            # 正規化マージン動的ゲート融合探索 (+ LOOCV)
├── zone_match_tune.py                # 初期検証 v1 (CENS/CQT/beat-sync)
├── zone_match_tune_v2.py             # 初期検証 v2 (pyin メロディ輪郭)
├── zone_match_tune_v3.py             # 初期検証 v3 (相互相関ベース)
├── tune_grid_v3.py                   # V3 グリッド探索
├── eval_custom_v3.py                 # V3 設定比較
├── quick_zone_test.py                # メロディ単体 DTW 簡易検証
├── test.ipynb                        # Google Colab 初期実験ノートブック
├── ZONES_midi/                       # (gitignore) 候補 MIDI 52 曲
└── zone_sounds2/                     # (gitignore) 検証用音声 (47 曲・22 アレンジ)
```

---

## 2. リファクタリング & 修正したバグ一覧

### 2.1 リポジトリ・環境整備
| 対象 | 問題点 | 修正内容 |
|---|---|---|
| [`.gitignore`](../.gitignore) | `ZONES/midi/*` の誤記により MIDI や `__pycache__/*.pyc` がステージ対象になっていた / `.env*` 未除外 | `ZONES_midi/*`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `*.npz`, `.env*` を整備 |
| 共通処理の重複 | 6 つ以上のスクリプトに同一の DSP・DTW・正規化・評価コードがコピペされていた | `redzone_arrange/` パッケージへ集約し、既存スクリプトは互換性を保ちつつ呼び出し側へ整理 |
| [MY-BEST.py](../MY-BEST.py) / 各種スクリプト | `/content/...` の Colab 固定パス、`Top-5` の誤ログ、存在しない `zone_sounds/*.mp3` 参照、import 時即時実行 | `argparse` CLI 化、`resolve_audio_paths` によるローカル自動解決、`if __name__ == "__main__":` 化、ログ表記統一 |

### 2.2 アルゴリズム・評価のバグ修正
| 対象 | 原因・症状 | 修正内容 | 効果 |
|---|---|---|---|
| `select_melody_instrument` ([features.py](../redzone_arrange/features.py)) | 75 パーセンタイル最高音トラックを選んでいたため、全 52 曲で Track 0（メロディ）ではなく **Track 2（高音アルペジオ）** を誤選択していた | 音高中央値・ノート密度・同時発音率から 4 役割を分類する `classify_midi_tracks` を導入（52/52 曲 100% 正分類） | V3 単体の MRR が `0.436 → 0.587` に大幅上昇 |
| `subseq_dtw_score` ([matching.py](../redzone_arrange/matching.py)) | MIDI 末尾に 1 フレームでも無音（全 0）があると `librosa.sequence.dtw(..., metric="cosine")` が `NaN` 例外を出し `inf` を返していた | L2 正規化済みコスト行列 `C = 1 - X^T Y` を明示構築して渡す方式に変更し、`extract_midi_improved` のフレーム切り上げも `floor` に修正 | Stage 2 DTW の無音クラッシュを完全解消 |
| `robust_zscore` ([improved.py](../redzone_arrange/improved.py)) | ① `max(mad, sd)` により外れ値 1 件で `sd` が膨張し MAD が無効化されていた ② 良い側（負の Z）も `-3.0` でクリップし `SECOND` と `DESIRE` が同点潰れを起こしていた | ① `mad > 1e-6` なら MAD を優先使用 ② 悪い側（`+3.0`）のみクリップし良い側の解像度を維持 | `SECOND KANA ZONE` が辞書順負けから 1 位へ回復 |
| `SHIFT_RANGE` ([improved.py](../redzone_arrange/improved.py)) | `[-3..+3]` に固定されており、実音 MAD の ±4〜6 半音移調（`ILLUSION +4`, `ORIENTAL -4`, `DARK +5`, `REMOVER -6` 等）が到達不能だった | Stage 1 共有 FFT を全 12 半音 (`-6..+5`) 探索へ拡張 | `ILLUSION` が 40 位 → 1 位、47 曲中でも多数の ±4〜6 半音曲が 1 位的中 |
| `trim_start_frame` ([features.py](../redzone_arrange/features.py)) | 常に `beats[4]`（1 小節）をトリムしていたため、ピックアップ小節のない `MAR-MAID.mid`（0.00s から全トラック開始）の本編 1 小節目を削っていた | 伴奏トラックが `0.5 * beat4` 以降に始まる曲だけトリムする条件付きトリムに変更 | `MAR-MAID.mid` の 1 小節目を保持 |
| `infer_label` ([labels.py](../redzone_arrange/labels.py)) | ① YouTube ID `[...]` や拡張子が検索対象に混入 ② 単純部分一致で短い語（`YOU`, `RED`）が誤爆 ③ 同点時タイブレークが長いファイル名優先のため `REDZONE` が `RED ZONE SHRINE.mid` に誤マッチ | ① 拡張子・YouTube ID 除去 ② 単語境界＋`<NAME>ZONE` 連結語マッチ ③ 同点時は短い完全一致 MIDI（`-len(stem)`）を優先 | 47 曲すべてで安全な自動ラベル付けを実現 |
| `fuse_with_gate` ([fusion.py](../redzone_arrange/fusion.py)) | `[0, 1]` 正規化済み V3 マージンと生 DTW 距離マージンを異スケールのまま大小比較していた | 両ブランチを `[0, 1]` 正規化した後のマージンで比較し、高重み側のシフトを採用するよう修正 | スケール不変性を担保（ユニットテストで検証） |
| 融合パラメータ探索 ([compare_and_fuse.py](../compare_and_fuse.py) 等) | 7 曲のテストセット自体でグリッド探索・評価しており過学習が見えなかった | `evaluate_loocv` と `evaluate_mrr` を追加し、in-sample と LOOCV を併記 | 汎化性能の定量監視が可能に |
| 2D 相互相関の計算量 ([matching.py](../redzone_arrange/matching.py)) | シフトループ内で毎回 `stretch_2d` を呼び、12 ピッチ分 `scipy.signal.correlate` を個別実行していた | テンポ伸縮をシフト外へ出し（7倍削減）、共有 1D-FFT (`scipy.fft.rfft/irfft`) で全シフトを一括計算 | 数値誤差 `< 1e-9` のまま高速化 |

---

## 3. コミット推移（開発履歴サマリ）

1. `86ab8bd`〜`d4f4897`: `.gitignore` 整備、Colab 原型・MY-BEST、v1〜v3 検証群、旧融合群＆初期レポートを機能別に分割コミット
2. `05a212e`: 共通処理の `redzone_arrange/` モジュール化、既存バグ修正、LOOCV 追加、FFT 相互相関ベクトル化、基盤テスト (`test_core.py`) 追加
3. `32b1b1d`: トラック役割分類・トラック重み付け・局所コントラスト・2段階同時 FFT+DTW (`improved.py` / `match_improved.py`) とテスト (`test_improved.py`) を実装
4. `cfdb502`: DTW 無音フレーム `NaN` 修正・Z スコア上位クリップ解消・全 12 半音対応（7 曲で Top-1 `0.429 → 0.857` / 実質 `7/7`）
5. `7e9d330`〜`2545528`: `.env*` 除外、`infer_label` タイブレーク修正、条件付きトリム・`mel+con` 並走・Stage 2 マルチシフト DTW・広域テンポ・部分/タイムライン解析追加（47 曲で MRR `0.915 → 0.919`）
6. `4b5dd4e`〜`f104b0f`: ピーク窓超過集約＋Stage 2 局所コントラスト DTW を追加（47 曲で実質 Top-3 `93.6% → 95.7%`、MRR `0.919 → 0.926`）
7. `289ad52`: ドキュメント群を `docs/` へ整理し、`README.md` / `docs/IMPROVEMENT_DESIGN.md` / `docs/ARCHITECTURE_AND_CHANGES.md` を整備
8. `4895486`〜`69e3bd1`: 488 KB `RZFP v1` バイナリ書き出し (`export_fingerprints.py`)、Pure JS DSP＋照合器 (`extension/{dsp,matcher}.js`)、MV3 サイドパネル拡張機能（`activeTab` 連携・タブパススルー録音・タブ選択フォールバック・マイク・半リアルタイム更新）を実装
9. `2960ce6`〜`2f74640` (Improved v4): Python・Pure JS 双方へ **All-Lag Block-Viterbi 転調追跡**・**Stage 2 復調 DTW**・**高確度転調表示フィルタ (`mod_gain >= 0.05`, `emit >= 0.35`)** を導入（47 曲実測 Top-1 `89.4% → 93.6%`・MRR `0.954` / JS 47 曲 `93.6%`・MRR `0.953`、6 秒 2 回転調 Top-1 `12.5% → 68.8%`、16 秒 3 回転調 `68.8% → 87.5%`）
10. `8803b7b`〜`833b226` (Improved v4.1〜v4.2): MIDI アルペジオ除外 `55/25/0/20` ＋ 片側ハブ性・テンプレート長校正 ＋ 拡張低類似度ガードを導入。Python 47 曲 **Top-1 `97.9% (46/47)`**・**MRR `0.981`**（21/22 アレンジ 100%）、Pure JS 47 曲 **Top-1 `93.6% (44/47)`**・**Top-3 `97.9%`**（`HINA`/`PETAN` 誤検出 **0 件**）を達成
11. Improved v4.3 (拡張機能デフォルト連続化・3.5 倍高速化・転調許容拡大・処理中進捗 UI): デフォルトを `連続`（直近 10s 半リアルタイム＋停止時に全体最大 120s で確定）へ変更。半スペクトルエルミート対称相関＋`Float32` スペクトル、2 段階粗密テンポ探索（3 アンカー＋上位 24 曲微調整）、Stage 1b 反転ループ＆テンポ再利用、フレーム連続 3 行ローリング DTW、windowed-sinc LUT により **フル尺 `4.67s → 1.34s`（3.5 倍）・6 秒 `455ms → 183ms`（2.5 倍）** へ高速化しつつ 47 曲 Top-1 `93.6%` を維持。`modulationPenalty=0.09` / `minGain=0.035` で 6 秒 2 回転調も `37.5% → 43.8%` へ向上し、最終解析中の進捗スピナー表示を実装

---

## 4. テスト方針

重い音声デコードや全曲ベンチマークを回さずにコアロジックの健全性を即座に確認できるよう、Python 標準ライブラリ `unittest`（20 件・約 0.8 秒）と macOS 組み込み `jsc` 向けの Pure JS テスト（6 件）を整備しています。

```bash
.venv/bin/python -B -m unittest discover -s tests -v
/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc -m tests/test_extension_js.mjs
```

- [tests/test_core.py](../tests/test_core.py)（7 件）: Top-K ベクトル化一致、共有 FFT 相関と `scipy.signal.correlate` の数値一致、既知シフト復元、`infer_label` 境界・YouTube ID・タイブレーク、融合シフト選択、動的ゲートのスケール不変性、RRF/LOOCV
- [tests/test_improved.py](../tests/test_improved.py)（12 件）: 順不同トラック役割分類、局所コントラストによる静的 EQ 抑制、同一伴奏＋ノイズバースト環境での 1 位特定、外れ値耐性＆上位非クリップ、DTW 無音フレーム耐性、5 度シフト乗っ取り回復、条件付きトリム（`MAR-MAID` vs `RED ZONE`）、2 曲メドレータイムライン分割、ピーク窓による単一サビ救出、実 MIDI（`ILLUSION` vs `LUNATE`）分離度検証、ブロック相関と全尺 FFT の厳密一致（両向き）、長尺＆短尺 3 回転調の All-Lag Block-Viterbi＋復調 DTW 復元
- [tests/test_extension_js.mjs](../tests/test_extension_js.mjs)（5 件）: 5 種類のサンプルレート（48k/44.1k/96k/22.05k/16kHz）からの抗折り返しリサンプリング音高検証、RZFP 52 曲読込、DTW 無音フレーム耐性、+4 半音移調復元、6 秒 3 回転調 `[0, 2, 4, -5]` の経路・1 位復元と区間復調一致検証
