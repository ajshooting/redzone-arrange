import argparse
import os
import warnings
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np

from redzone_arrange.config import (
    CHROMA_FS,
    DEFAULT_MIDI_GLOB,
    HOP_LENGTH,
    SHIFT_RANGE,
    SR,
    TOP_K_PITCHES,
    resolve_audio_paths,
    resolve_midi_paths,
)
from redzone_arrange.features import (
    extract_audio_mybest,
    extract_midi_mybest,
    filter_top_k_chroma,
)
from redzone_arrange.matching import dtw_mybest_score

warnings.filterwarnings("ignore")


def get_midi_chroma_optimized(midi_path: str, fs: float = CHROMA_FS) -> Optional[np.ndarray]:
    """MIDIからクロマを抽出（ドラム除外・先頭1小節トリム・フレーム最大正規化）。

    過去の実験知見:
    - Top-K ピッチは K=3 が最適（4以上や1,2は精度低下しやすい）
    - アルペジオ除外は1位と2位の差が縮まりやすく逆効果になる場合がある
    - メロディトラックのみに絞ると和音情報が欠け精度が落ちる
    """
    return extract_midi_mybest(midi_path, fs=fs)


def calculate_dtw_score(
    chroma_audio: np.ndarray,
    chroma_midi: np.ndarray,
    shifts: Tuple[int, ...] = SHIFT_RANGE,
) -> Tuple[float, int]:
    """半音シフト範囲内で最小の subsequence DTW 距離とシフト量を返す。"""
    return dtw_mybest_score(chroma_audio, chroma_midi, shifts=shifts)


def run_single_audio(
    audio_path: str,
    midi_chromas: Dict[str, np.ndarray],
    top_k: int = TOP_K_PITCHES,
    top_n: int = 10,
) -> List[Tuple[str, float, int]]:
    print(f"\n>>> クエリ音声の解析中: {os.path.basename(audio_path)}")
    y_audio, _ = librosa.load(audio_path, sr=SR, mono=True)

    print(f">>> 音声からCQTクロマを抽出し、マスキング(Top-{top_k})中...")
    chroma_audio = extract_audio_mybest(y_audio, sr=SR, hop_length=HOP_LENGTH, top_k=top_k)

    rows: List[Tuple[str, float, int]] = []
    print(f">>> 候補となるMIDIファイル {len(midi_chromas)}件 との照合を開始します")

    for file_name, chroma_midi in midi_chromas.items():
        score, shift = calculate_dtw_score(chroma_audio, chroma_midi)
        rows.append((file_name, score, shift))

    valid_rows = [r for r in rows if np.isfinite(r[1])]
    valid_rows.sort(key=lambda item: item[1])

    print("\n==================================================")
    print(f"判定結果トップ{top_n}: {os.path.basename(audio_path)}")
    for i, (name, score, shift) in enumerate(valid_rows[:top_n], start=1):
        print(f" {i:2d}位: {name:30s} スコア: {score:.4f} / ピッチ: {shift:+d}半音")
    print("==================================================")
    return valid_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MY-BEST (Top-K CQT + DTW) RED ZONE matcher")
    parser.add_argument(
        "--audio",
        default=None,
        help="クエリ音声ファイルまたはglob/ディレクトリ（省略時は zone_sounds2/*.mp3）",
    )
    parser.add_argument(
        "--midi-dir",
        default=DEFAULT_MIDI_GLOB,
        help="MIDIディレクトリまたはglob（デフォルト: ZONES_midi/*.mid）",
    )
    parser.add_argument("--top-k", type=int, default=TOP_K_PITCHES, help="フレームあたり残す上位ピッチ数")
    parser.add_argument("--top-n", type=int, default=10, help="表示する上位件数")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audio_paths = resolve_audio_paths(args.audio)
    midi_paths = resolve_midi_paths(args.midi_dir)

    if not audio_paths:
        raise RuntimeError("音声ファイルが見つかりません。--audio で指定してください。")
    if not midi_paths:
        raise RuntimeError("MIDIファイルが見つかりません。--midi-dir で指定してください。")

    midi_chromas: Dict[str, np.ndarray] = {}
    for mp in midi_paths:
        ch = get_midi_chroma_optimized(mp, CHROMA_FS)
        if ch is not None:
            midi_chromas[os.path.basename(mp)] = ch

    for ap in audio_paths:
        run_single_audio(ap, midi_chromas, top_k=args.top_k, top_n=args.top_n)


if __name__ == "__main__":
    main()
