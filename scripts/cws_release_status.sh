#!/usr/bin/env bash
# Write the Chrome Web Store status line at the top of a GitHub Release's notes.
#   scripts/cws_release_status.sh v1.2.0 pending '⏳ 審査待ち（申請: {now}）'
# {now} becomes a <relative-time> element, which the release page shows as "3 時間前" and so on.
# The status sits between "<!-- cws-status:<state> -->" and "<!-- /cws-status -->"; it replaces
# an existing one or is put first. .github/workflows/cws-status.yml reads <state> to know which
# releases are still waiting for the store.
# Needs gh with GH_TOKEN (and GH_REPO outside a checkout).
set -euo pipefail

TAG="${1:?usage: cws_release_status.sh <tag> <state> <text>}"
STATE="${2:?usage: cws_release_status.sh <tag> <state> <text>}"
TEXT="${3:?usage: cws_release_status.sh <tag> <state> <text>}"
STORE_URL="https://chromewebstore.google.com/detail/red-zone-arrange-identifi/ojbhdpnpckgcabnhfnchjidjgbgobnmm"

NOW_ISO="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
NOW_TEXT="$(date -u '+%Y-%m-%d %H:%M UTC')"
TEXT="${TEXT//\{now\}/<relative-time datetime=\"${NOW_ISO}\" lang=\"ja\">${NOW_TEXT}</relative-time>}"

BLOCK="$(printf '<!-- cws-status:%s -->\n> **[Chrome ウェブストア](%s)**: %s\n<!-- /cws-status -->' "${STATE}" "${STORE_URL}" "${TEXT}")"

BODY_FILE="$(mktemp)"
NOTES_FILE="$(mktemp)"
trap 'rm -f "${BODY_FILE}" "${NOTES_FILE}"' EXIT
gh release view "${TAG}" --json body -q .body | tr -d '\r' > "${BODY_FILE}"

BLOCK="${BLOCK}" awk '
  /^<!-- cws-status:[a-z]+ -->$/ {
    if (!done) lines[++n] = ENVIRON["BLOCK"]
    done = 1; skip = 1; next
  }
  skip { if ($0 == "<!-- /cws-status -->") skip = 0; next }
  { lines[++n] = $0 }
  END {
    if (!done) { print ENVIRON["BLOCK"]; print "" }
    for (i = 1; i <= n; i++) print lines[i]
  }
' "${BODY_FILE}" > "${NOTES_FILE}"

gh release edit "${TAG}" --notes-file "${NOTES_FILE}"
echo "${TAG}: cws-status:${STATE}"
