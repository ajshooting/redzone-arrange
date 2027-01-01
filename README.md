# redzone-arrange

[![GitHub Release](https://img.shields.io/github/v/release/ajshooting/redzone-arrange?label=GitHub%20Release)](https://github.com/ajshooting/redzone-arrange/releases/latest)
[![Chrome Web Store](https://img.shields.io/chrome-web-store/v/ojbhdpnpckgcabnhfnchjidjgbgobnmm?label=Chrome%20Web%20Store)](https://chromewebstore.google.com/detail/red-zone-arrange-identifi/ojbhdpnpckgcabnhfnchjidjgbgobnmm)

「RED ZONE」系アレンジ（音MAD・東方アレンジなどの「〇〇 ZONE」シリーズ）の音声から、元になったアレンジ曲を判定するツールです。機械学習は使わず、MIDI から作った特徴量との照合で判定します。

- `extension/` — Chrome / Brave 拡張機能。再生中のタブ音声をサイドパネルでリアルタイム判定（推定 BPM・転調表示にも対応）します
- `match_improved.py`, `redzone_arrange/` — Python 版の判定ツール
- `experiments/` — 初期の実験スクリプト

## 拡張機能

1. `chrome://extensions`（Brave は `brave://extensions`）を開き、デベロッパーモードを ON にする
2. 「パッケージ化されていない拡張機能を読み込む」から `extension/` フォルダを選ぶ
3. 動画のタブでツールバーのアイコンを押すとサイドパネルが開く

音声の処理はすべてブラウザ内で行い、外部には送信しません。詳しくは [PRIVACY.md](PRIVACY.md) を参照してください。更新履歴は [CHANGELOG.md](CHANGELOG.md) にあります。

ご要望や誤判定のご報告は、[お問い合わせフォーム](https://forms.gle/YtqtbkTRHmwNTxnn6)（Google フォーム）からお送りください。

## まだ苦手なもの / 未対応のもの

- 曲の途中で BPM が大きく変化するもの / 極端に遅い・速いもの（おおよそ 55〜246 BPM の範囲外）
- 途中でアレンジが変わるもの
- 主旋律がはっきりしていないもの / セリフパートが多めの場合
- 独自のアレンジが多く加わっている場合

## Python 版

`librosa`, `pretty_midi`, `numpy`, `scipy` が必要です。候補 MIDI（`ZONES_midi/*.mid`）はリポジトリに含まれていません。

```bash
# 音声ファイルを判定して上位 5 件を表示
.venv/bin/python match_improved.py --audio-glob "path/to/audio.mp3" --top-n 5

# 区間ごとに判定（メドレー向け）
.venv/bin/python match_improved.py --audio-glob "path/to/medley.mp3" --timeline

# 拡張機能用の特徴量 extension/data/fingerprints.bin を作り直す
.venv/bin/python export_fingerprints.py
```

`--midi-glob` にフォルダを渡すと、その直下の MIDI に加えて、アレンジごとのサブフォルダ（`<フォルダ>/<アレンジ名>/*.mid`）も読み込みます。同じサブフォルダにある MIDI（別の採譜や、曲の別の区間など）は同じアレンジのテンプレートとして扱い、いちばんよく一致したものでそのアレンジを順位付けします。

`experiments/` のスクリプトは、リポジトリ直下から `PYTHONPATH=. .venv/bin/python experiments/<name>.py` で実行します。

## テスト

```bash
.venv/bin/python -m unittest discover -s tests
/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc -m tests/test_extension_js.mjs
```
