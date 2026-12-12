"""Core utilities for RED ZONE arrange identification."""

from .config import (
    CHROMA_FS,
    DEFAULT_AUDIO_GLOBS,
    DEFAULT_MIDI_GLOB,
    FPS,
    HOP_LENGTH,
    POOL,
    SHIFT_RANGE,
    SR,
    TOP_K_PITCHES,
    V3Config,
    build_v3_config,
    candidate_key,
    candidate_label,
    resolve_audio_paths,
    resolve_midi_paths,
)

__all__ = [
    "SR",
    "HOP_LENGTH",
    "FPS",
    "CHROMA_FS",
    "POOL",
    "SHIFT_RANGE",
    "TOP_K_PITCHES",
    "DEFAULT_AUDIO_GLOBS",
    "DEFAULT_MIDI_GLOB",
    "V3Config",
    "build_v3_config",
    "candidate_key",
    "candidate_label",
    "resolve_audio_paths",
    "resolve_midi_paths",
]
