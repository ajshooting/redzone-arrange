# Chrome Web Store 申請用テキスト・設定ガイド

デベロッパーダッシュボードの各項目にそのままコピー＆ペーストして使える文面と、GitHub Actions によるタグ連携自動更新のセットアップ手順をまとめています。

---

## 1. ストアの掲載情報（Store listing）

### 拡張機能名（Name）
```text
RED ZONE Arrange Identifier
```

### 概要 / 短い説明（Summary・132文字以内）

**日本語（64文字）** ※ `manifest.json` の `description` と一致
```text
タブ音声やマイクから RED ZONE 系アレンジ（52 曲）をローカル信号処理でリアルタイム判定。連続モニター・転調追従にも対応。
```

**English (127 chars)** ※ 英語版ストア掲載を追加する場合
```text
Identify 52 RED ZONE-style arrangements in real time from tab audio or mic via 100% local DSP—with continuous mode & modulation tracking.
```

---

### 詳細な説明（Description）

**日本語**
```text
ブラウザで再生中の動画・音楽タブやマイク音声から、どの「RED ZONE」系アレンジ楽曲（52 曲）が使われているかをリアルタイムに判定するサイドパネル拡張機能です。

■ 主な機能
・リアルタイム連続モニター（デフォルト）
  再生中の音声を継続的に聴きながら、直近 10 秒の音声で候補ランキングを約 2 秒ごとに自動更新します。停止ボタンを押すと録音全体を使って高精度に最終確定します。6 秒 / 10 秒 / 15 秒の固定時間モードも選択可能です。

・曲中の転調・キー変更・テンポ変化に対応
  音 MAD 等でよく見られるキー変更（±6 半音）、曲中の転調（例：0 → +2 半音）、テンポ変化（0.88x〜1.12x）にも対応しています。

・3 つの入力ソースに対応
  - タブ音声：再生中の現在タブからワンクリックで取得（再生音はそのまま聞こえます）
  - タブ選択：ブラウザの共有ピッカーから任意のタブを指定して取得
  - マイク：スピーカー再生音や外部音源をマイクから判定

・ワンクリックで曲名をコピー
  判定結果の候補行をクリックするだけで曲名をクリップボードにコピーできます。

・100% ローカル処理・完全オフライン動作
  52 曲のフィンガープリント DB（約 490 KB）を拡張機能内に同梱し、AudioWorklet + Web Worker による純粋な信号処理だけで判定します。音声データや閲覧情報を外部サーバーへ送信することは一切ありません。

■ 使い方
1. YouTube やニコニコ動画など、音声が再生されているタブを開きます。
2. ツールバーの「RED ZONE」アイコンをクリックしてサイドパネルを開きます。
3. 「連続モニターを開始」をクリックすると、リアルタイムに候補ランキングが表示されます。
4. 「停止して全体で確定」をクリックすると、録音全体から最終結果を確定します。

■ 注意事項
・chrome:// などのブラウザ内部ページではタブ音声を取得できません。通常の Web ページタブ上でご利用ください。
・タブを切り替えた場合は、対象タブ上でツールバーのアイコンを一度クリックするか、入力を「タブ選択」に切り替えてご利用ください。
```

**English（英語ロケールを追加する場合）**
```text
Identify which of 52 "RED ZONE"-style arrangement tracks is playing in your browser tab or via microphone—directly from Chrome's Side Panel.

Key Features:
• Real-Time Continuous Monitoring (Default)
  Continuously updates the Top-5 candidate ranking every ~2 seconds using a rolling 10-second window. Click stop to run a full-session final analysis across the entire recording, or choose fixed 6s / 10s / 15s capture modes.

• Key-Shift, Modulation & Tempo Support
  Handles ±6 semitone transpositions, mid-song key modulations, and 0.88x–1.12x tempo variations commonly heard in remixes and mashups.

• 3 Audio Input Modes
  - Active Tab Audio (one-click capture while keeping playback audible)
  - Tab Picker (pick any open tab via Chrome's picker)
  - Microphone (identify audio playing nearby)

• Click to Copy
  Click any ranked result row to copy the track name to your clipboard.

• 100% Local Processing & Privacy-First
  All 52 track fingerprints (~490 KB) are bundled locally. Audio is processed exclusively in-memory via AudioWorklet and Web Worker with zero external network requests or data collection.
```

---

### カテゴリ・URL・言語設定

| 項目 | 推奨値 |
|---|---|
| カテゴリ（Category） | `ツール`（Tools）または `エンターテイメント`（Entertainment） |
| 言語（Language） | 日本語（任意で英語を追加） |
| 公式サイト URL（Homepage URL） | `https://github.com/ajshooting/redzone-arrange` |
| サポート URL（Support URL） | `https://github.com/ajshooting/redzone-arrange/issues` |
| プライバシーポリシー URL | `https://github.com/ajshooting/redzone-arrange/blob/main/PRIVACY.md` |

---

## 2. プライバシー慣行（Privacy practices）コピペ用回答

Chrome Web Store の審査で最も重要になるセクションです。

### 単一用途の説明（Single purpose description）
```text
ユーザーが明示的に開始したときだけタブ音声またはマイク音声をローカルで信号処理し、52 曲の RED ZONE 系アレンジ楽曲から該当曲をリアルタイム判定してサイドパネルに表示すること。
```
*(English)*
```text
Identify which of 52 bundled RED ZONE-style arrangement songs is playing from user-initiated tab or microphone audio using 100% local signal processing in Chrome's side panel.
```

### 権限の理由（Permission justifications）

#### `sidePanel`
```text
動画や音楽を再生しているタブを閉じたり切り替えたりせずに、画面横のサイドパネル上で録音コントロール・レベルメーター・リアルタイム候補ランキングを表示するために使用します。
```

#### `tabCapture`
```text
ユーザーがサイドパネルで「開始」ボタンを押した際に、再生中タブの音声ストリーム（chrome.tabCapture.getMediaStreamId）を取得し、ブラウザ内の AudioWorklet / Web Worker でローカル信号処理（楽曲照合）を行うために使用します。音声は外部送信せず処理後に即破棄します。
```

#### `activeTab`
```text
広範なホスト権限を要求せず、ユーザーがツールバーの拡張機能アイコンをクリックした現在タブに対してのみ一時的に tabCapture による音声取得を許可するために使用します。ページ DOM の読み取りや書き換えは行いません。
```

### リモートコードの使用（Are you using remote code?）
- **「いいえ、リモートコードは使用していません」（No, I am not using remote code）** を選択。

### データ使用（Data usage）
- すべてのチェックボックスを **未チェック**（「ユーザーデータを収集・使用しない」）。
- 3 つの認定チェックボックス（制限付き使用ポリシーへの準拠等）に同意チェック。

---

## 3. 添付画像一覧（`store/images/`）

| ファイル | サイズ | 形式 | アップロード先 |
|---|---:|---|---|
| `store/images/icon-128.png` | `128 × 128` | PNG (RGBA, 中央96×96+16px余白) | ストアアイコン（Store icon） |
| `store/images/screenshot-1-realtime.png` | `1280 × 800` | 24-bit PNG (透過なし) | スクリーンショット 1（メイン画面・全体確定） |
| `store/images/screenshot-2-modulation.png` | `1280 × 800` | 24-bit PNG (透過なし) | スクリーンショット 2（連続モニター・転調追従・処理中UI） |
| `store/images/screenshot-3-modes-local.png` | `1280 × 800` | 24-bit PNG (透過なし) | スクリーンショット 3（3入力モード・100%ローカル処理） |
| `store/images/promo-small-440x280.png` | `440 × 280` | 24-bit PNG (透過なし) | スモールプロモーションタイル（Small promo tile） |
| `store/images/promo-marquee-1400x560.png` | `1400 × 560` | 24-bit PNG (透過なし) | マーキープロモーションタイル（Marquee promo tile） |

---

## 4. 初回申請〜GitHub タグ連携での自動更新セットアップ手順

Chrome Web Store API v2 を使うと、**2 回目以降の更新は `git tag v1.0.1 && git push origin v1.0.1` だけで自動ビルド → ZIP 化 → GitHub Release → Chrome Web Store アップロード＆審査提出**まで完結します。

### Step 1: 初回のみ手動でアップロード（Extension ID 発行のため）
1. ローカルで ZIP を生成します：
   ```bash
   ./scripts/package_extension.sh
   ```
   `dist/redzone-arrange-extension-v1.0.0.zip` が生成されます。
2. [Chrome Web Store デベロッパーダッシュボード](https://chrome.google.com/webstore/devconsole) で「新しいアイテム」→ 上記 ZIP をアップロード。
3. 本ドキュメントの文面と `store/images/` の画像を登録し、初回審査へ提出します。
4. アイテム作成後に発行される **32 文字のアイテム ID（Extension ID）** と、Account ページにある **Publisher ID** を控えます。

### Step 2: Google Cloud サービスアカウント作成（Chrome Web Store API v2）
1. [Google Cloud Console](https://console.cloud.google.com/) でプロジェクトを作成（または既存を選択）。
2. 「API とサービス」→「ライブラリ」から **Chrome Web Store API** を検索して有効化。
3. 「IAM と管理」→「サービス アカウント」から新規作成（特別な IAM ロール付与は不要）。
4. 作成したサービスアカウントの「キー」タブ →「鍵を追加」→ **JSON キー** をダウンロード。
5. Chrome Web Store デベロッパーダッシュボードの **Account（アカウント）** タブを開き、「API アクセス / Service Account」欄に作成したサービスアカウントのメールアドレス（`xxx@xxx.iam.gserviceaccount.com`）を登録。
   ※ 1 パブリッシャーアカウントにつき 1 サービスアカウントを登録でき、同じアカウント内の他拡張機能でも共有できます。

### Step 3: GitHub Repository Secrets を登録
GitHub リポジトリの `Settings` → `Secrets and variables` → `Actions` → `New repository secret` で以下 3 つを登録します。

| Secret 名 | 値 |
|---|---|
| `CWS_PUBLISHER_ID` | Chrome Web Store の Publisher ID（Account タブに表示される UUID / ID） |
| `CWS_EXTENSION_ID` | 初回アップロード時に発行された 32 文字の拡張機能 ID |
| `CWS_SERVICE_ACCOUNT_JSON` | Step 2 でダウンロードしたサービスアカウント JSON の中身そのまま |

### Step 4: 2 回目以降のリリース方法（タグ push で自動更新！）
1. `extension/manifest.json` の `"version"` を上げる（例：`"1.0.1"`）してコミット＆push。
2. タグを打って push するだけ：
   ```bash
   git tag v1.0.1
   git push origin v1.0.1
   ```
3. `.github/workflows/release-extension.yml` が自動で以下を実行します：
   - タグ名（`v1.0.1`）と `extension/manifest.json` のバージョン一致チェック
   - ユニットテスト（`tests/test_extension_js.mjs`）実行
   - `extension/` のクリーン ZIP パッケージ生成
   - GitHub Release 作成 & ZIP 添付
   - Chrome Web Store API v2 でパッケージアップロード → 審査提出（`:upload` → `:publish`）

> **補足**: GitHub Actions タブから手動実行（`workflow_dispatch`）すれば、`publish_mode: draft` を選んで「下書きアップロードのみ（審査提出はダッシュボードで目視確認してから）」という運用も可能です。
