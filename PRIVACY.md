# プライバシーポリシー / Privacy Policy

**最終更新日 / Last Updated:** 2026-12-08  
**対象拡張機能 / Extension:** RED ZONE Arrange Identifier

---

## 日本語

### 1. 個人情報の収集について
**RED ZONE Arrange Identifier**（以下「本拡張機能」）は、ユーザーの個人情報、閲覧履歴、タブの URL・コンテンツ、および音声データを**一切収集・保存・外部送信しません**。

### 2. 音声データの取り扱い
本拡張機能は、ユーザーが明示的に「開始」ボタンを押した間のみ、ブラウザのタブ音声またはマイク入力を取得します。

- 取得した音声データは、お使いのブラウザ内のメモリ（AudioWorklet / Web Worker）上でのみリアルタイムに信号処理（クロマ特徴抽出・楽曲照合）されます。
- 音声データや解析結果が外部サーバーや第三者に送信されることはありません。
- 録音・解析が終了すると、メモリ上の音声バッファは直ちに破棄され、ディスクやストレージに録音ファイルが残ることはありません。

### 3. 権限の使用目的
本拡張機能は、以下の最小限の権限のみを使用します。

- `sidePanel`: Chrome サイドパネルに判定 UI を表示するため。
- `tabCapture`: ユーザーが開始操作を行った際に、再生中タブの音声ストリームを取得して楽曲判定を行うため。
- `activeTab`: ツールバーの拡張機能アイコンをクリックした現在タブに対してのみ、`tabCapture` による音声取得を許可するため。

### 4. 第三者提供・解析ツール
本拡張機能は、外部 API、広告 SDK、アクセス解析（Google Analytics 等）、およびリモートコード実行を一切使用していません。

### 5. お問い合わせ
本ポリシーに関するお問い合わせは、GitHub リポジトリの Issues よりご連絡ください。  
https://github.com/ajshooting/redzone-arrange/issues

---

## English

### 1. Data Collection
**RED ZONE Arrange Identifier** ("the Extension") does **not** collect, store, sell, or transmit any personal data, browsing history, tab URLs/content, or audio recordings.

### 2. Audio Processing
The Extension accesses tab audio or microphone input **only** while the user actively starts monitoring/recording via the side panel UI.

- All audio processing (resampling, chroma extraction, and song matching against the bundled 52-track fingerprint database) runs **100% locally inside your browser** via AudioWorklet and Web Worker.
- No audio, fingerprints, or identification results are ever transmitted to external servers.
- Audio buffers are kept strictly in temporary memory and immediately discarded once identification completes.

### 3. Permissions Used
- `sidePanel`: Displays the identification interface in Chrome's side panel.
- `tabCapture`: Captures audio from the active tab when explicitly started by the user.
- `activeTab`: Grants temporary access to the clicked tab so `tabCapture` can capture its audio without requesting broad host permissions.

### 4. Third-Party Services & Remote Code
The Extension performs zero network requests, uses no third-party analytics/tracking SDKs, and loads no remote code.

### 5. Contact
For questions regarding this policy, please open an issue on GitHub:  
https://github.com/ajshooting/redzone-arrange/issues
