"""Export compact uint8 chroma fingerprints from ZONES_midi/*.mid for the Chrome extension.

Binary format (RZFP v1):
  - Bytes 0..3:   ASCII magic "RZFP"
  - Bytes 4..7:   uint32 little-endian format version (1)
  - Bytes 8..11:  uint32 little-endian UTF-8 JSON header byte length
  - Bytes 12..:   UTF-8 JSON header describing sample rate, fps, and per-track metadata
  - Payload:      For each track (in header order), 3 contiguous uint8 blocks of size 12 * frames:
                    1. weighted_corr   (pitch-major: [p * frames + t], scaled 0..255)
                    2. melody_corr     (pitch-major: [p * frames + t], scaled 0..255)
                    3. melody_contrast (pitch-major: [p * frames + t], scaled 0..255)

No raw MIDI note events are exported: the output contains only irreversible
12-pitch-class normalized energy statistics (~450 KB total for 52 songs).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
from typing import Dict, List

import numpy as np

from redzone_arrange.config import DEFAULT_MIDI_GLOB, FPS, HOP_LENGTH, POOL, SR, resolve_midi_paths
from redzone_arrange.features import extract_midi_improved

MAGIC = b"RZFP"
FORMAT_VERSION = 1
DEFAULT_OUTPUT = "extension/data/fingerprints.bin"


def quantize_u8(arr: np.ndarray) -> bytes:
    """Quantize a [0, 1] float chroma array (12, T) into pitch-major uint8 bytes."""
    clipped = np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 1.0)
    q = np.rint(clipped * 255.0).astype(np.uint8)
    return np.ascontiguousarray(q).tobytes()


def display_name_from_midi(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    return stem.strip()


def export_fingerprints(midi_glob: str, output_path: str) -> Dict[str, int]:
    midi_paths = resolve_midi_paths(midi_glob)
    if not midi_paths:
        raise RuntimeError(f"No MIDI files matched: {midi_glob}")

    tracks_meta: List[Dict[str, object]] = []
    payload_chunks: List[bytes] = []
    byte_offset = 0

    for mp in midi_paths:
        feat = extract_midi_improved(mp)
        if feat is None:
            continue

        filename = os.path.basename(mp)
        t_len = int(
            min(
                feat.weighted_corr.shape[1],
                feat.melody_corr.shape[1],
                feat.melody_contrast.shape[1],
            )
        )
        w_bytes = quantize_u8(feat.weighted_corr[:, :t_len])
        m_bytes = quantize_u8(feat.melody_corr[:, :t_len])
        c_bytes = quantize_u8(feat.melody_contrast[:, :t_len])
        track_blob = w_bytes + m_bytes + c_bytes

        tracks_meta.append(
            {
                "name": display_name_from_midi(filename),
                "filename": filename,
                "frames": t_len,
                "offset": byte_offset,
                "arpOverlap": round(float(feat.arpeggio_overlap), 5),
                "bpm": round(float(feat.base_bpm), 2),
            }
        )
        payload_chunks.append(track_blob)
        byte_offset += len(track_blob)

    if not tracks_meta:
        raise RuntimeError("No usable MIDI features extracted.")

    header_obj = {
        "version": FORMAT_VERSION,
        "sr": SR,
        "hopLength": HOP_LENGTH,
        "pool": POOL,
        "pooledFps": FPS / POOL,
        "numCues": 3,
        "cues": ["weighted_corr", "melody_corr", "melody_contrast"],
        "tracks": tracks_meta,
    }
    header_bytes = json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    prefix = struct.pack("<4sII", MAGIC, FORMAT_VERSION, len(header_bytes))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(prefix)
        f.write(header_bytes)
        for chunk in payload_chunks:
            f.write(chunk)

    total_bytes = len(prefix) + len(header_bytes) + byte_offset
    return {
        "tracks": len(tracks_meta),
        "header_bytes": len(header_bytes),
        "payload_bytes": byte_offset,
        "total_bytes": total_bytes,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export compact uint8 chroma fingerprints for Chrome extension")
    parser.add_argument("--midi-glob", default=DEFAULT_MIDI_GLOB, help="MIDI dir/glob (default: ZONES_midi/*.mid)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output binary path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = export_fingerprints(args.midi_glob, args.output)
    kb = stats["total_bytes"] / 1024.0
    print(
        f"Exported {stats['tracks']} tracks -> {args.output} "
        f"({kb:.1f} KB total: header={stats['header_bytes']} B, payload={stats['payload_bytes']} B)"
    )


if __name__ == "__main__":
    main()
