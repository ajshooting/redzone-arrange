/**
 * Functions injected into the user's tab with chrome.scripting.executeScript (from background.js).
 *
 * They are serialized and run inside the page's isolated world, so each one must stay
 * self-contained: no imports, no references to anything outside its own body.
 */

// Mirror YouTube-style playback keys onto the page's main <video>
// (also works on Niconico and other HTML5 players).
export function controlPageVideo(cmd, arg) {
  let video = null;
  let bestScore = -1;
  for (const v of document.querySelectorAll("video")) {
    const r = v.getBoundingClientRect();
    const area = Math.max(0, r.width) * Math.max(0, r.height);
    // Prefer the large, loaded, playing player over hover previews and thumbnails.
    const score = area * (v.readyState > 0 ? 1 : 0.01) * (v.paused ? 1 : 2);
    if (score > bestScore) {
      bestScore = score;
      video = v;
    }
  }
  if (!video) return false;
  const dur = video.duration;
  const seekTo = (t) => {
    video.currentTime = Math.min(Number.isFinite(dur) ? dur : Infinity, Math.max(0, t));
  };
  if (cmd === "toggle") {
    if (video.paused || video.ended) video.play().catch(() => {});
    else video.pause();
  } else if (cmd === "seekBy") {
    seekTo(video.currentTime + arg);
  } else if (cmd === "seekFrac") {
    if (Number.isFinite(dur)) seekTo(dur * arg);
  } else if (cmd === "mute") {
    video.muted = !video.muted;
  } else if (cmd === "frame") {
    if (video.paused) seekTo(video.currentTime + arg / 30);
  }
  return true;
}

// Auto-stop support: report when the tab's main video finishes playing. The isolated world
// persists between injections, so the watcher lives on globalThis and replaces any old one.
// Media events don't bubble, so one capturing listener on document sees every <video>.
export function installPlaybackEndWatcher(token) {
  if (globalThis.__rzEndWatcher) globalThis.__rzEndWatcher.dispose();
  const isMainVideo = (v) => {
    if (!(v instanceof HTMLVideoElement)) return false;
    const r = v.getBoundingClientRect();
    return r.width * r.height >= 200 * 112; // ignore hover previews & thumbnails
  };
  // YouTube ads play in the same element; their end must not stop the session.
  const isAdPlaying = () => !!document.querySelector(".ad-showing, .ad-interrupting");
  const fire = () => {
    if (isAdPlaying()) return;
    watcher.dispose();
    chrome.runtime.sendMessage({ type: "RZ_MEDIA_ENDED", token }).catch(() => {});
  };
  const onEnded = (e) => {
    if (isMainVideo(e.target)) fire();
  };
  // Some players pause on the last frame instead of reaching `ended`.
  const onPause = (e) => {
    const v = e.target;
    if (isMainVideo(v) && Number.isFinite(v.duration) && v.duration - v.currentTime < 0.3) fire();
  };
  const watcher = {
    dispose() {
      document.removeEventListener("ended", onEnded, true);
      document.removeEventListener("pause", onPause, true);
      if (globalThis.__rzEndWatcher === watcher) globalThis.__rzEndWatcher = null;
    },
  };
  document.addEventListener("ended", onEnded, true);
  document.addEventListener("pause", onPause, true);
  globalThis.__rzEndWatcher = watcher;
  return true;
}

export function removePlaybackEndWatcher() {
  if (globalThis.__rzEndWatcher) globalThis.__rzEndWatcher.dispose();
  return true;
}
