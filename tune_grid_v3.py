import glob
import os

import librosa

from zone_match_tune_v3 import (
    AUDIO_GLOB,
    MIDI_GLOB,
    Config,
    SR,
    extract_audio_features,
    extract_midi_features,
    infer_known_label,
    rank_query,
)


def main() -> None:
    midi_paths = sorted(glob.glob(MIDI_GLOB))
    audio_paths = sorted(glob.glob(AUDIO_GLOB))

    midi_feat = {}
    for mp in midi_paths:
        f = extract_midi_features(mp)
        if f is not None:
            midi_feat[os.path.basename(mp)] = f

    queries = []
    for ap in audio_paths:
        q = os.path.basename(ap)
        y, _ = librosa.load(ap, sr=SR, mono=True)
        label = infer_known_label(q, list(midi_feat.keys()))
        if label is not None:
            queries.append((q, y, label))

    shift_sets = [
        (-3, -2, -1, 0, 1, 2, 3),
        (-4, -3, -2, -1, 0, 1, 2, 3, 4),
        tuple(range(12)),
    ]
    rate_sets = [
        (0.96, 1.00, 1.04),
        (0.94, 0.98, 1.00, 1.02, 1.06),
        (0.92, 0.96, 1.00, 1.04, 1.08),
    ]
    weights = [
        (1.0, 0.0, 0.0),
        (0.8, 0.2, 0.0),
        (0.6, 0.4, 0.0),
        (0.7, 0.2, 0.1),
    ]

    rows = []
    for shifts in shift_sets:
        for rates in rate_sets:
            for w_all, w_mel, w_on in weights:
                cfg = Config(
                    name="grid",
                    w_all=w_all,
                    w_mel=w_mel,
                    w_onset=w_on,
                    w_dtw=0.0,
                    dtw_topk=0,
                    rates=rates,
                    shifts=shifts,
                )

                hit1 = 0
                hit3 = 0
                rank_map = {}

                for q_name, y, label in queries:
                    ranked = rank_query(extract_audio_features(y), midi_feat, cfg)
                    names = [n for n, _, _ in ranked]
                    r = names.index(label) + 1
                    rank_map[q_name] = r
                    if r == 1:
                        hit1 += 1
                    if r <= 3:
                        hit3 += 1

                top1 = hit1 / len(queries)
                top3 = hit3 / len(queries)
                rows.append((top1, top3, rank_map, shifts, rates, (w_all, w_mel, w_on)))

    rows.sort(key=lambda x: (x[0], x[1], -sum(x[2].values())), reverse=True)

    for i, (top1, top3, rank_map, shifts, rates, w) in enumerate(rows[:15], start=1):
        print(
            f"{i:2d} top1={top1:.3f} top3={top3:.3f} "
            f"ranks={rank_map} weights={w} rates={rates} shifts={len(shifts)}"
        )


if __name__ == "__main__":
    main()
