"""Shared constants, configurations, and dataset path helpers."""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

SR = 22050
HOP_LENGTH = 512
FPS = SR / HOP_LENGTH
CHROMA_FS = FPS
POOL = 2
TOP_K_PITCHES = 3
SHIFT_RANGE: Tuple[int, ...] = (-3, -2, -1, 0, 1, 2, 3)

DEFAULT_AUDIO_GLOB = "zone_sounds2/*.mp3"
DEFAULT_AUDIO_GLOBS: Tuple[str, ...] = ("zone_sounds2/*.mp3", "zone_sounds/*.mp3")
DEFAULT_MIDI_GLOB = "ZONES_midi/*.mid"


@dataclass(frozen=True)
class V3Config:
    """Hyperparameters for correlation-based V3 matching."""

    name: str
    w_all: float
    w_mel: float
    w_onset: float
    w_dtw: float
    dtw_topk: int
    rates: Tuple[float, ...]
    shifts: Tuple[int, ...]


def build_v3_config(name: str = "v3_tuned") -> V3Config:
    """Return the tuned V3 correlation configuration."""
    return V3Config(
        name=name,
        w_all=0.8,
        w_mel=0.2,
        w_onset=0.0,
        w_dtw=0.0,
        dtw_topk=0,
        rates=(0.96, 1.00, 1.04),
        shifts=SHIFT_RANGE,
    )


def resolve_audio_paths(
    audio_spec: Optional[str] = None,
    fallback_globs: Sequence[str] = DEFAULT_AUDIO_GLOBS,
) -> List[str]:
    """Resolve audio file paths from a file, directory, glob, or fallbacks."""
    if audio_spec:
        if os.path.isfile(audio_spec):
            return [audio_spec]
        if os.path.isdir(audio_spec):
            paths = sorted(glob.glob(os.path.join(audio_spec, "*.mp3")))
            if paths:
                return paths
            return sorted(glob.glob(os.path.join(audio_spec, "*.wav")))
        paths = sorted(glob.glob(audio_spec))
        if paths:
            return paths

    for pattern in fallback_globs:
        paths = sorted(glob.glob(pattern))
        if paths:
            return paths
    return []


def resolve_midi_paths(midi_spec: Optional[str] = None) -> List[str]:
    """Resolve MIDI file paths from a directory or glob pattern.

    A directory may hold MIDI files directly and/or one subfolder per arrange
    (``<dir>/<LABEL>/*.mid``): every file in such a subfolder is a template of that arrange.
    """
    spec = midi_spec or DEFAULT_MIDI_GLOB
    if os.path.isdir(spec):
        return sorted(glob.glob(os.path.join(spec, "*.mid")) + glob.glob(os.path.join(spec, "*", "*.mid")))
    return sorted(glob.glob(spec))


def candidate_key(path: str, midi_spec: Optional[str] = None) -> str:
    """Template name: the path relative to the candidate directory ("LABEL/file.mid" or "file.mid")."""
    spec = midi_spec or DEFAULT_MIDI_GLOB
    if os.path.isdir(spec):
        return os.path.relpath(path, spec).replace(os.sep, "/")
    return os.path.basename(path)


def candidate_label(key: str) -> str:
    """Arrange label of a template: its subfolder name, or the file name for a flat candidate."""
    return key.split("/", 1)[0] if "/" in key else key
