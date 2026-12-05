import glob
import os

import librosa

from zone_match_tune_v3 import (
    AUDIO_GLOB,
    MIDI_GLOB,
    Config,
    build_configs,
    evaluate,
    extract_midi_features,
    generate_synthetic_queries,
)


def main() -> None:
    midi_paths = sorted(glob.glob(MIDI_GLOB))
    audio_paths = sorted(glob.glob(AUDIO_GLOB))

    midi_feat = {}
    for mp in midi_paths:
        f = extract_midi_features(mp)
        if f is not None:
            midi_feat[os.path.basename(mp)] = f

    real_queries = []
    for ap in audio_paths:
        y, _ = librosa.load(ap, sr=22050, mono=True)
        real_queries.append((os.path.basename(ap), y))

    synth_queries = generate_synthetic_queries(midi_paths, n_queries=10, seed=20260421)

    cfg_default = build_configs()[0]
    cfg_custom = Config(
        name="corr_tuned",
        w_all=0.8,
        w_mel=0.2,
        w_onset=0.0,
        w_dtw=0.0,
        dtw_topk=0,
        rates=(0.96, 1.00, 1.04),
        shifts=(-3, -2, -1, 0, 1, 2, 3),
    )

    for cfg in [cfg_default, cfg_custom]:
        r1, r3, s1, preds = evaluate(cfg, midi_feat, real_queries, synth_queries)
        objective = 0.60 * r1 + 0.20 * r3 + 0.20 * s1
        print(
            f"{cfg.name}: objective={objective:.3f} "
            f"real_top1={r1:.3f} real_top3={r3:.3f} synth_top1={s1:.3f}"
        )
        for q in sorted(preds.keys()):
            print(f"  {q}")
            for i, (name, score, shift) in enumerate(preds[q][:3], start=1):
                print(f"    {i}. {name} score={score:.4f} shift={shift:+d}")


if __name__ == "__main__":
    main()
