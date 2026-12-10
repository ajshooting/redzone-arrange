#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
EXT_DIR="${ROOT_DIR}/extension"
OUT_DIR="${ROOT_DIR}/dist"

if [[ ! -f "${EXT_DIR}/manifest.json" ]]; then
  echo "ERROR: ${EXT_DIR}/manifest.json not found." >&2
  exit 1
fi

VERSION="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["version"])' "${EXT_DIR}/manifest.json")"
OUT_FILE="${1:-${OUT_DIR}/redzone-arrange-extension-v${VERSION}.zip}"

mkdir -p "$(dirname "${OUT_FILE}")"
# Make the output path absolute: zip runs from inside extension/ below.
OUT_FILE="$(cd "$(dirname "${OUT_FILE}")" && pwd)/$(basename "${OUT_FILE}")"
rm -f "${OUT_FILE}"

# Package contents of extension/ directly at ZIP root (required by Chrome Web Store)
(
  cd "${EXT_DIR}"
  zip -r -9 "${OUT_FILE}" . \
    -x "*.DS_Store" \
    -x "__MACOSX/*" \
    -x ".*" \
    -x "*/.*" \
    -x "*.map"
)

echo ""
echo "Built: ${OUT_FILE}"
ls -lh "${OUT_FILE}"
echo ""
echo "ZIP entries:"
unzip -l "${OUT_FILE}"
