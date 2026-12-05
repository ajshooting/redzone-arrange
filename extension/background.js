/**
 * Manifest V3 background service worker.
 *
 * IMPORTANT MV3 quirk:
 *   `chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true })` does NOT
 *   grant `activeTab` permission on icon click, causing `chrome.tabCapture` to always
 *   fail with "Extension has not been invoked for the current page".
 *
 * Fix:
 *   Explicitly set `openPanelOnActionClick: false` and handle `chrome.action.onClicked`,
 *   calling `chrome.sidePanel.open({ windowId: tab.windowId })` synchronously inside the
 *   click handler so `activeTab` IS granted to the clicked tab.
 */

function disableNativePanelClick() {
  if (chrome.sidePanel && chrome.sidePanel.setPanelBehavior) {
    chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: false }).catch(() => {});
  }
}

chrome.runtime.onInstalled.addListener(disableNativePanelClick);
chrome.runtime.onStartup.addListener(disableNativePanelClick);
disableNativePanelClick();

chrome.action.onClicked.addListener((tab) => {
  // Must be called synchronously inside the user-gesture callback!
  if (chrome.sidePanel && chrome.sidePanel.open && tab && typeof tab.windowId === "number") {
    chrome.sidePanel.open({ windowId: tab.windowId }).catch(() => {});
  }
  // Notify side panel if already open so it knows this tab now has activeTab access.
  if (tab && typeof tab.id === "number") {
    chrome.runtime
      .sendMessage({
        type: "TAB_AUTHORIZED",
        tabId: tab.id,
        tabTitle: tab.title || "",
      })
      .catch(() => {});
  }
});

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || message.type !== "GET_TAB_STREAM_ID") {
    return false;
  }

  (async () => {
    try {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab || typeof tab.id !== "number") {
        sendResponse({ ok: false, error: "アクティブなタブが見つかりませんでした。" });
        return;
      }

      const url = tab.url || "";
      if (url.startsWith("chrome://") || url.startsWith("brave://") || url.startsWith("edge://")) {
        sendResponse({
          ok: false,
          error: "ブラウザ内部ページからは音声を取得できません。YouTube 等の再生タブに切り替えてから実行してください。",
        });
        return;
      }

      const streamId = await new Promise((resolve, reject) => {
        chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id }, (id) => {
          if (chrome.runtime.lastError) {
            reject(new Error(chrome.runtime.lastError.message));
          } else if (!id) {
            reject(new Error("タブ音声のストリーム ID を取得できませんでした。"));
          } else {
            resolve(id);
          }
        });
      });

      sendResponse({
        ok: true,
        streamId,
        tabId: tab.id,
        tabTitle: tab.title || "",
      });
    } catch (err) {
      const raw = err instanceof Error ? err.message : String(err);
      let friendly = raw;
      if (raw.includes("activeTab") || raw.includes("invoked")) {
        friendly =
          "このタブで拡張機能がまだ有効化されていません。このタブを表示した状態でツールバーの RED ZONE アイコンを一度クリックするか、入力を「タブ選択」に切り替えてください。";
      }
      sendResponse({ ok: false, error: friendly });
    }
  })();

  return true;
});
