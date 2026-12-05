# 精度改善設計メモ (Two-Stage Multi-Track Matcher)

## 1. `ZONES_midi/` 52 曲の軽量解析から判明したボトルネック

MIDI メタデータとトラック別クロマの解析により、従来手法（`MY-BEST` / `V3` / 現行融合）の精度頭打ちの主因が明確になりました。

### 1.1 従来の `select_melody_instrument()` がアルペジオを選んでしまっていた問題
全 52 曲は例外なく以下の 4 非ドラムトラック構造を持っていました：

| Track | 役割 | 音高中央値 (MIDI) | ノート数 | 特徴 |
|---|---|---|---|---|
| Track 0 | **メロディ** | 63〜76 (D#4〜E5) | 70〜206 | 単旋律・先頭小節 (0.00〜0.36s) から開始 |
| Track 1 | コード（和音） | 55〜67 (G3〜G4) | 15〜108 | 3〜4音同時発音、2小節目 (1.45s) から開始 |
| Track 2 | アルペジオ | **74〜88 (D5〜E6)** | 124〜256 | 高音域16分音符連打 |
| Track 3 | ベース | 30〜46 (F#1〜A#2) | 64〜128 | 低音域8分音符 |

従来の V3 (`select_melody_instrument`) は「75 パーセンタイル音高が最も高いトラック」を選んでいたため、**全 52 曲で Track 0（メロディ）ではなく Track 2（高音アルペジオ）をメロディとして誤選択**していました。

### 1.2 伴奏 3 トラックの 1.00 一致（共通バッキング問題）
多くの RED ZONE 系アレンジは、伴奏（コード・アルペジオ・ベース）が別曲と移調差を除いて **1.00 完全一致**しており、**曲固有の識別情報は Track 0（メロディ）に集中**しています。

- 例1: `ILLUSION ZONE.mid` は `LUNATE ZONE.mid`・`CHINESETEA ZONE.mid` と Chord/Arpeggio が **1.00 一致**（Melody の最大類似度は 0.32 のみ）。
- 例2: `SECOND ZONE.mid` / `RED ZONE.mid` / `MERMAID ZONE.mid` / `DARK ZONE.mid` / `PRISTINE ZONE.mid` 等は Chord/Arpeggio/Bass が相互に **1.00 一致**（Melody の最大類似度は 0.33〜0.41）。
- 一方、従来法で当たりやすかった `MORIYA ZONE.mid`・`YOUKAI ZONE.mid` はアルペジオ・ベース自体が他曲と異なっていました。

従来の `pretty_midi.get_chroma()` は全トラックの音量をそのまま加算するため、同時発音数の多い和音＋128音のアルペジオ＋ベースがエネルギーの約 80% を占め、単旋律のメロディが埋もれていました。

---

## 2. 実装した精度改善・軽量化施策

実装場所: [redzone_arrange/features.py](redzone_arrange/features.py), [redzone_arrange/improved.py](redzone_arrange/improved.py), [match_improved.py](match_improved.py)

1. **音響特徴ベースのトラック役割分類 (`classify_midi_tracks`)**
   - 音域（中央値）・ノート密度（notes/sec）・同時発音率（polyphony）から `melody / chord / arpeggio / bass` を自動分類。
   - `ZONES_midi/` 52 曲すべてで **52/52 (100%)** 正しく分類し、トラック順が異なる新規 MIDI にも対応。
   - 既存 V3 の `select_melody_instrument()` もこの修正版を利用するよう更新。
2. **トラック別正規化＋役割重み付け MIDI クロマ (`build_track_weighted_chroma`)**
   - 各トラックを個別に L2 正規化してから混合（デフォルト: `melody=0.45, chord=0.25, arpeggio=0.15, bass=0.15`）。
   - 和音・アルペジオのノート数にメロディが押し潰される問題を解消しつつ、「メロディ単体だと実音MADの伴奏と噛み合わない」弱点も回避。
3. **局所コントラスト（和音・フォルマント抑制）メロディクロマ (`local_contrast_chroma`)**
   - 音声側のメロディ帯域 CQT を Track 0 の実音域に合わせて `G3..G6` に修正。
   - 時間方向の移動平均（約 1.5 秒）を差し引く高域通過フィルタを音声・MIDI 双方のメロディクロマに適用し、持続和音や音MAD特有のキャラ声フォルマント偏りを抑えて速い旋律遷移を強調。
4. **3指標の同時アラインメント FFT 相関＋区間ロバスト検証 (`joint_corr_score`)**
   - 従来の V3 は `all` と `mel` を別々に最適化しており、異なるシフト・時間位置で一致する矛盾が起き得ました。
   - 共有 1D FFT で全シフトの相関曲線を一括計算し、**同一の `(shift, rate, time_lag)` 上で** `weighted_all + melody + local_contrast` を合算。
   - 最良アラインメント区間を 4 等分して下位 1 区間を除外した上位 3/4 平均をブレンドし、1小節程度のセリフ・SE・ブレイクによる劣化を緩和。
5. **信頼度付きマルチウィンドウ区間投票 (`window_vote_scores`)**
   - 長尺クリップ（例: 27 秒台の曲）を 6 秒窓・3 秒ホップで分割し、各窓の「1位と中央値の差（確信度）」で重み付けした RRF 投票を集約。これにより非 ZONE 区間（イントロ・セリフ・アウトロ）のランダム票を自動抑制。
6. **2段階絞り込み Top-K トラック重み付け DTW＋ロバスト Z スコア融合 (`rank_query_improved`)**
   - Stage 1（高速 FFT + 区間投票）で 52 曲 → 上位 `K=12` 曲に絞り込み、Stage 2 では推定シフト周辺 `±1`（3シフト）のみ DTW を実行（DTW 回数を **364 回 → 36 回/曲、約 10 倍軽量化**）。
   - 外れ値に弱い Min-Max 正規化の代わりに中央値・MAD ベースのクリップ付き Z スコアで融合。

---

## 3. 実行コマンド（ベンチマーク・推論）

> ローカルで重い計算を回さず試したい場合は、Stage 1 のみの `--no-dtw` モード（高速 FFT のみ）から確認できます。

```bash
# 1. 軽量な Stage 1 のみ (DTW なし) で zone_sounds2 を評価
.venv/bin/python match_improved.py --no-dtw --eval

# 2. フルの 2段階モード (Stage 1 FFT -> Top-12 Track-Weighted DTW) で評価
.venv/bin/python match_improved.py --eval

# 3. 任意: MIDI 特徴量キャッシュを使う場合（指定時のみ .npz を生成）
.venv/bin/python match_improved.py --eval --cache-path .midi_cache.npz

# 4. 既存手法 + LOOCV での再比較（track 分類バグ修正反映済み）
.venv/bin/python compare_and_fuse.py
```
