"""CLI runner for the improved two-stage RED ZONE arrange matcher.

Supports:
- Full-clip two-stage identification (or fast ``--no-dtw`` Stage 1 only)
- Partial-clip analysis via ``--start`` / ``--end`` (seconds)
- Sliding-window medley timeline segmentation via ``--timeline``
- Automatic evaluation metrics (Top-1, Top-3, MRR) via ``--eval``
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Dict, Optional

import librosa

from redzone_arrange.config import (
    DEFAULT_MIDI_GLOB,
    SR,
    candidate_key,
    candidate_label,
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
    analyze_timeline,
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
            midi_feats[candidate_key(mp, midi_glob)] = feat

    if cache_path:
        save_midi_cache(cache_path, midi_feats)
    return midi_feats


def _fmt_time(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Improved two-stage RED ZONE arrange matcher (track-weighted joint FFT + multi-shift DTW)"
    )
    parser.add_argument("--audio-glob", default=None, help="クエリ音声ファイル/ディレクトリ/glob")
    parser.add_argument("--midi-glob", default=DEFAULT_MIDI_GLOB, help="候補MIDIディレクトリ/glob")
    parser.add_argument("--top-n", type=int, default=5, help="クエリごとに表示する上位件数")
    parser.add_argument("--stage2-topk", type=int, default=14, help="Stage 2 DTW 再ランキング対象の上位件数")
    parser.add_argument(
        "--no-dtw",
        action="store_true",
        help="Stage 2 DTW をスキップして超軽量な Stage 1 (Joint FFT + 区間投票) のみで推定する",
    )
    parser.add_argument("--start", type=float, default=0.0, help="部分解析の開始秒数（デフォルト: 0.0）")
    parser.add_argument("--end", type=float, default=None, help="部分解析の終了秒数（省略時は末尾まで）")
    parser.add_argument(
        "--timeline",
        action="store_true",
        help="合作メドレー等の長尺音声に対して時刻区間ごとの推定結果を表示する",
    )
    parser.add_argument("--window-sec", type=float, default=6.0, help="タイムライン解析の窓長（秒）")
    parser.add_argument("--hop-sec", type=float, default=3.0, help="タイムライン解析のホップ幅（秒）")
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.04,
        help="タイムライン解析で不明区間とみなす信頼度閾値",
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
        fuse_w_dtw=0.0 if args.no_dtw else 0.16,
        fuse_w_dtw_contrast=0.0 if args.no_dtw else 0.10,
    )

    groups = {k: candidate_label(k) for k in midi_feats}
    n_labels = len(set(groups.values()))
    tmpl_note = f" ({len(midi_feats)} templates)" if n_labels != len(midi_feats) else ""
    print(f"MIDI candidates: {n_labels}{tmpl_note} (loaded in {t_midi:.2f}s)")
    print(f"Audio queries:   {len(audio_paths)}")
    if args.timeline:
        print(f"Mode:            Timeline (window={args.window_sec:.1f}s, hop={args.hop_sec:.1f}s)")
    elif args.no_dtw:
        print("Mode:            Stage1-only (fast FFT)")
    else:
        print(f"Mode:            Two-stage (FFT -> Top-{cfg.stage2_topk} multi-shift DTW)")

    duration = (args.end - args.start) if (args.end is not None and args.end > args.start) else None
    predictions = {}
    labels: Dict[str, str] = {}
    midi_names = sorted(set(groups.values()))

    t_q0 = time.perf_counter()
    shared_stretched_cache = {}
    shared_midi_fft_cache = {}
    for ap in audio_paths:
        q_name = os.path.basename(ap)
        y, _ = librosa.load(ap, sr=SR, mono=True, offset=max(args.start, 0.0), duration=duration)
        a_feat = extract_audio_improved(y)

        if args.timeline:
            segments = analyze_timeline(
                a_feat,
                midi_feats,
                cfg=cfg,
                window_sec=args.window_sec,
                hop_sec=args.hop_sec,
                min_confidence=args.min_confidence,
                groups=groups,
                stretched_cache=shared_stretched_cache,
                midi_fft_cache=shared_midi_fft_cache,
            )
            print("\n==================================================")
            print(f"Timeline: {q_name}")
            for seg in segments:
                st = _fmt_time(args.start + seg.start_sec)
                ed = _fmt_time(args.start + seg.end_sec)
                print(
                    f"  {st} - {ed} | {seg.name:26s} "
                    f"shift={seg.shift:+d} bpm={seg.bpm:5.1f} conf={seg.confidence:.3f} sim={seg.similarity:.3f}"
                )
            continue

        ranked, diag = rank_query_improved(
            a_feat,
            midi_feats,
            cfg=cfg,
            groups=groups,
            stretched_cache=shared_stretched_cache,
            midi_fft_cache=shared_midi_fft_cache,
        )
        predictions[q_name] = ranked

        lb = infer_label(q_name, midi_names)
        if lb is not None:
            labels[q_name] = lb

        mod_paths = diag.get("confirmed_modulation_paths", {})
        est_bpms = diag.get("estimated_bpm", {})
        print("\n==================================================")
        print(f"Query: {q_name}")
        for i, (name, score, shift) in enumerate(ranked[: args.top_n], start=1):
            mark = " <-- TRUE" if lb == name else ""
            bpm_val = est_bpms.get(name)
            bpm_str = f" bpm={bpm_val:5.1f}" if bpm_val is not None else ""
            comp_path = mod_paths.get(name, ())
            mod_str = (
                " mod=" + "->".join(f"{s:+d}" for s in comp_path)
                if len(comp_path) > 1
                else ""
            )
            print(f" {i:2d}. {name:28s} score={score:+.4f} shift={shift:+d}{bpm_str}{mod_str}{mark}")

    t_queries = time.perf_counter() - t_q0
    print(f"\nTotal query time: {t_queries:.2f}s ({t_queries / max(len(audio_paths), 1):.2f}s/query)")

    if args.eval and not args.timeline and labels:
        t1, t3, ranks = evaluate_method(predictions, labels)
        mrr = evaluate_mrr(ranks)
        print("\n==== Evaluation Summary ====")
        print(f"Labeled queries: {len(labels)}")
        print(f"Top-1={t1:.3f}  Top-3={t3:.3f}  MRR={mrr:.3f}")
        for q in sorted(labels.keys()):
            print(f"  {q}: label={labels[q]} rank={ranks.get(q, -1)}")


if __name__ == "__main__":
    main()
