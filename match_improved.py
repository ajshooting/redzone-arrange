"""CLI runner for the improved two-stage RED ZONE arrange matcher."""

from __future__ import annotations

import argparse
import os
import time
from typing import Dict, Optional

import librosa

from redzone_arrange.config import (
    DEFAULT_MIDI_GLOB,
    SR,
    resolve_audio_paths,
    resolve_midi_paths,
)
from redzone_arrange.features import (
    MidiImprovedFeatures,
    extract_audio_improved,
    extract_midi_improved,
)
from redzone_arrange.improved import (
    ImprovedConfig,
    load_midi_cache,
    rank_query_improved,
    save_midi_cache,
)
from redzone_arrange.labels import evaluate_method, evaluate_mrr, infer_label


def load_or_extract_midis(
    midi_glob: Optional[str],
    cache_path: Optional[str] = None,
) -> Dict[str, MidiImprovedFeatures]:
    if cache_path and os.path.isfile(cache_path):
        return load_midi_cache(cache_path)

    midi_paths = resolve_midi_paths(midi_glob)
    if not midi_paths:
        raise RuntimeError("MIDIファイルが見つかりません。")

    midi_feats: Dict[str, MidiImprovedFeatures] = {}
    for mp in midi_paths:
        feat = extract_midi_improved(mp)
        if feat is not None:
            midi_feats[os.path.basename(mp)] = feat

    if cache_path:
        save_midi_cache(cache_path, midi_feats)
    return midi_feats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Improved two-stage RED ZONE arrange matcher (track-weighted joint FFT + targeted DTW)"
    )
    parser.add_argument("--audio-glob", default=None, help="クエリ音声ファイル/ディレクトリ/glob")
    parser.add_argument("--midi-glob", default=DEFAULT_MIDI_GLOB, help="候補MIDIディレクトリ/glob")
    parser.add_argument("--top-n", type=int, default=5, help="クエリごとに表示する上位件数")
    parser.add_argument("--stage2-topk", type=int, default=12, help="Stage 2 DTW 再ランキング対象の上位件数")
    parser.add_argument(
        "--no-dtw",
        action="store_true",
        help="Stage 2 DTW をスキップして超軽量な Stage 1 (Joint FFT + 区間投票) のみで推定する",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="ファイル名から自動推定した正解ラベルに対する Top-1 / Top-3 / MRR を集計表示する",
    )
    parser.add_argument(
        "--cache-path",
        default=None,
        help="任意: MIDI特徴量のキャッシュ(.npz)読み書きパス（未指定ならディスク書き込みなし）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audio_paths = resolve_audio_paths(args.audio_glob)
    if not audio_paths:
        raise RuntimeError("音声ファイルが見つかりません。--audio-glob で指定してください。")

    t0 = time.perf_counter()
    midi_feats = load_or_extract_midis(args.midi_glob, cache_path=args.cache_path)
    t_midi = time.perf_counter() - t0

    cfg = ImprovedConfig(
        stage2_topk=0 if args.no_dtw else args.stage2_topk,
        fuse_w_dtw=0.0 if args.no_dtw else 0.35,
    )

    print(f"MIDI candidates: {len(midi_feats)} (loaded in {t_midi:.2f}s)")
    print(f"Audio queries:   {len(audio_paths)}")
    print(f"Mode:            {'Stage1-only (fast FFT)' if args.no_dtw else f'Two-stage (FFT -> Top-{cfg.stage2_topk} DTW)'}")

    predictions = {}
    labels: Dict[str, str] = {}
    midi_names = sorted(midi_feats.keys())

    t_q0 = time.perf_counter()
    for ap in audio_paths:
        q_name = os.path.basename(ap)
        y, _ = librosa.load(ap, sr=SR, mono=True)
        a_feat = extract_audio_improved(y)
        ranked, _ = rank_query_improved(a_feat, midi_feats, cfg=cfg)
        predictions[q_name] = ranked

        lb = infer_label(q_name, midi_names)
        if lb is not None:
            labels[q_name] = lb

        print("\n==================================================")
        print(f"Query: {q_name}")
        for i, (name, score, shift) in enumerate(ranked[: args.top_n], start=1):
            mark = " <-- TRUE" if lb == name else ""
            print(f" {i:2d}. {name:28s} score={score:+.4f} shift={shift:+d}{mark}")

    t_queries = time.perf_counter() - t_q0
    print(f"\nTotal query time: {t_queries:.2f}s ({t_queries / max(len(audio_paths), 1):.2f}s/query)")

    if args.eval and labels:
        t1, t3, ranks = evaluate_method(predictions, labels)
        mrr = evaluate_mrr(ranks)
        print("\n==== Evaluation Summary ====")
        print(f"Labeled queries: {len(labels)}")
        print(f"Top-1={t1:.3f}  Top-3={t3:.3f}  MRR={mrr:.3f}")
        for q in sorted(labels.keys()):
            print(f"  {q}: label={labels[q]} rank={ranks.get(q, -1)}")


if __name__ == "__main__":
    main()
