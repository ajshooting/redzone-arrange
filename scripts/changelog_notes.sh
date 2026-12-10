#!/usr/bin/env bash
# Print one version's section of CHANGELOG.md (used as the GitHub Release notes).
#   scripts/changelog_notes.sh 1.1.0     # or v1.1.0
# Prints nothing (exit 0) when the version has no section.
set -euo pipefail

VER="${1:?usage: changelog_notes.sh <version>}"
VER="${VER#v}"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

LC_ALL=C awk -v ver="${VER}" '
  /^## / {
    if (found) exit
    head = substr($0, 4)
    if (index(head, ver) == 1 && substr(head, length(ver) + 1, 1) !~ /[0-9.]/) { found = 1; next }
  }
  found { lines[++n] = $0 }
  END {
    first = 1; last = n
    while (first <= n && lines[first] ~ /^[[:space:]]*$/) first++
    while (last >= first && lines[last] ~ /^[[:space:]]*$/) last--
    for (i = first; i <= last; i++) print lines[i]
  }
' "${ROOT_DIR}/CHANGELOG.md"
