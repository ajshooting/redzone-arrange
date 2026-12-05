import glob
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import pretty_midi
from scipy import ndimage
from scipy import signal


SR = 22050
HOP_LENGTH = 512
FPS = SR / HOP_LENGTH
POOL = 2

AUDIO_GLOB = "zone_sounds/*.mp3"
MIDI_GLOB = "ZONES_midi/*.mid"


@dataclass(frozen=True)
class Config:
    name: str
    w_all: float
    w_mel: float
    w_onset: float
    w_dtw: float
    dtw_topk: int
    rates: Tuple[float, ...]
    shifts: Tuple[int, ...]


def normalize_framewise(chroma: np.ndarray) -> np.ndarray:
    chroma = np.nan_to_num(chroma, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(chroma, axis=0, keepdims=True)
    return chroma / np.maximum(norms, 1e-8)


def pool_2d(x: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1 or x.shape[1] < factor * 8:
        return x
    usable = (x.shape[1] // factor) * factor
    x = x[:, :usable]
    x = x.reshape(x.shape[0], -1, factor).mean(axis=2)
    return x


def pool_1d(x: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1 or x.shape[0] < factor * 8:
        return x
    usable = (x.shape[0] // factor) * factor
    x = x[:usable]
    x = x.reshape(-1, factor).mean(axis=1)
    return x


def standardize_1d(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    mu = float(np.mean(x))
    sd = float(np.std(x))
    if sd <= 1e-8:
        return np.zeros_like(x)
    return (x - mu) / sd


def stretch_2d(x: np.ndarray, rate: float) -> np.ndarray:
    n_old = x.shape[1]
    n_new = max(8, int(round(n_old * rate)))
    if n_new == n_old:
        return x
    old_idx = np.arange(n_old, dtype=np.float64)
    new_idx = np.linspace(0, n_old - 1, n_new)
    y = np.vstack([np.interp(new_idx, old_idx, row) for row in x])
    return normalize_framewise(y)


def stretch_1d(x: np.ndarray, rate: float) -> np.ndarray:
    n_old = x.shape[0]
    n_new = max(8, int(round(n_old * rate)))
    if n_new == n_old:
        return x
    old_idx = np.arange(n_old, dtype=np.float64)
    new_idx = np.linspace(0, n_old - 1, n_new)
    return np.interp(new_idx, old_idx, x)


def select_melody_instrument(pm: pretty_midi.PrettyMIDI) -> Optional[pretty_midi.Instrument]:
    candidates = []
    for inst in pm.instruments:
        if inst.is_drum or not inst.notes:
            continue
        pitches = np.array([n.pitch for n in inst.notes], dtype=np.float64)
        candidates.append((float(np.percentile(pitches, 75)), float(np.median(pitches)), len(inst.notes), inst))
    if not candidates:
        return None
    candidates.sort(reverse=True, key=lambda x: (x[0], x[1], x[2]))
    return candidates[0][3]


def trim_start_frame(total_frames: int, beat_times: np.ndarray) -> int:
    if beat_times.size >= 5:
        start = int(round(beat_times[4] * FPS))
        if 0 <= start < total_frames - 8:
            return start
    return 0


def extract_midi_onset(pm: pretty_midi.PrettyMIDI, total_frames: int, start_frame: int) -> np.ndarray:
    onset = np.zeros(total_frames, dtype=np.float64)
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for note in inst.notes:
            idx = int(round(note.start * FPS))
            if 0 <= idx < total_frames:
                onset[idx] += max(note.velocity, 1) / 127.0
    onset = onset[start_frame:]
    onset = ndimage.gaussian_filter1d(onset, sigma=1.0)
    onset = pool_1d(onset, POOL)
    return standardize_1d(onset)


def extract_midi_features(midi_path: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    pm = pretty_midi.PrettyMIDI(midi_path)

    all_pm = pretty_midi.PrettyMIDI()
    for inst in pm.instruments:
        if not inst.is_drum:
            all_pm.instruments.append(inst)
    if not all_pm.instruments:
        return None

    mel_inst = select_melody_instrument(pm)
    if mel_inst is None:
        return None
    mel_pm = pretty_midi.PrettyMIDI()
    mel_pm.instruments.append(mel_inst)

    all_ch = all_pm.get_chroma(fs=FPS)
    mel_ch = mel_pm.get_chroma(fs=FPS)

    if all_ch.shape[1] < 8 or mel_ch.shape[1] < 8:
        return None

    start = trim_start_frame(all_ch.shape[1], pm.get_beats())
    all_ch = all_ch[:, start:]
    mel_ch = mel_ch[:, start:]

    all_ch = ndimage.uniform_filter1d(all_ch, size=5, axis=1, mode="nearest")
    mel_ch = ndimage.uniform_filter1d(mel_ch, size=5, axis=1, mode="nearest")

    all_ch = pool_2d(normalize_framewise(all_ch), POOL)
    mel_ch = pool_2d(normalize_framewise(mel_ch), POOL)

    if all_ch.shape[1] < 8 or mel_ch.shape[1] < 8:
        return None

    total_frames = int(np.ceil(pm.get_end_time() * FPS)) + 1
    onset = extract_midi_onset(pm, total_frames, start)
    if onset.shape[0] < 8:
        return None

    return all_ch, mel_ch, onset


def extract_audio_features(y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_h, y_p = librosa.effects.hpss(y)

    ch_all = librosa.feature.chroma_cens(y=y_h, sr=SR, hop_length=HOP_LENGTH)
    y_mel = librosa.effects.preemphasis(y_h)
    ch_mel = librosa.feature.chroma_cqt(
        y=y_mel,
        sr=SR,
        hop_length=HOP_LENGTH,
        bins_per_octave=36,
        fmin=librosa.note_to_hz("C4"),
        n_octaves=3,
    )

    onset = librosa.onset.onset_strength(y=y_p, sr=SR, hop_length=HOP_LENGTH)

    ch_all = ndimage.uniform_filter1d(ch_all, size=5, axis=1, mode="nearest")
    ch_mel = ndimage.uniform_filter1d(ch_mel, size=5, axis=1, mode="nearest")

    ch_all = pool_2d(normalize_framewise(ch_all), POOL)
    ch_mel = pool_2d(normalize_framewise(ch_mel), POOL)
    onset = pool_1d(ndimage.gaussian_filter1d(onset, sigma=1.0), POOL)
    onset = standardize_1d(onset)

    return ch_all, ch_mel, onset


def corr_similarity_2d(short_x: np.ndarray, long_y: np.ndarray) -> float:
    if short_x.shape[1] > long_y.shape[1]:
        short_x, long_y = long_y, short_x
    if short_x.shape[1] < 4:
        return 0.0

    c = None
    for k in range(short_x.shape[0]):
        ck = signal.correlate(long_y[k], short_x[k], mode="valid")
        if c is None:
            c = ck
        else:
            c += ck

    best = float(np.max(c)) / max(short_x.shape[1], 1)
    return float(np.clip(best, -1.0, 1.0))


def corr_similarity_1d(short_x: np.ndarray, long_y: np.ndarray) -> float:
    if short_x.shape[0] > long_y.shape[0]:
        short_x, long_y = long_y, short_x
    if short_x.shape[0] < 4:
        return 0.0

    c = signal.correlate(long_y, short_x, mode="valid")
    denom = max(short_x.shape[0], 1)
    best = float(np.max(c)) / denom
    return float(np.clip(best, -3.0, 3.0))


def best_similarity_2d(
    audio_ch: np.ndarray,
    midi_ch: np.ndarray,
    shifts: Sequence[int],
    rates: Sequence[float],
) -> Tuple[float, int]:
    best = -1e9
    best_shift = 0
    for shift in shifts:
        shifted = np.roll(midi_ch, shift % 12, axis=0)
        for rate in rates:
            stretched = stretch_2d(shifted, rate)
            sim = corr_similarity_2d(stretched, audio_ch)
            if sim > best:
                best = sim
                best_shift = shift
    return best, best_shift


def best_similarity_1d(audio_onset: np.ndarray, midi_onset: np.ndarray, rates: Sequence[float]) -> float:
    best = -1e9
    for rate in rates:
        stretched = stretch_1d(midi_onset, rate)
        sim = corr_similarity_1d(stretched, audio_onset)
        if sim > best:
            best = sim
    return best


def subseq_dtw_score(audio_ch: np.ndarray, midi_ch: np.ndarray, shift: int) -> float:
    shifted = np.roll(midi_ch, shift % 12, axis=0)
    x, y = (audio_ch, shifted) if audio_ch.shape[1] <= shifted.shape[1] else (shifted, audio_ch)
    try:
        d, wp = librosa.sequence.dtw(
            X=x,
            Y=y,
            metric="cosine",
            subseq=True,
            step_sizes_sigma=np.array([[1, 1], [1, 2], [2, 1]]),
            weights_add=np.array([0.0, 0.1, 0.1]),
        )
        return float(np.nanmin(d[-1, :])) / max(len(wp), 1)
    except Exception:
        return float("inf")


def minmax(d: Dict[str, float], reverse: bool = False) -> Dict[str, float]:
    vals = np.array([v for v in d.values() if np.isfinite(v)], dtype=np.float64)
    if vals.size == 0:
        return {k: 1.0 for k in d.keys()}
    lo = float(vals.min())
    hi = float(vals.max())
    out = {}
    if hi - lo < 1e-8:
        for k, v in d.items():
            out[k] = 0.0 if np.isfinite(v) else 1.0
        return out
    for k, v in d.items():
        if not np.isfinite(v):
            out[k] = 1.0
            continue
        nv = (v - lo) / (hi - lo)
        out[k] = 1.0 - nv if reverse else nv
    return out


def infer_known_label(audio_name: str, midi_names: Sequence[str]) -> Optional[str]:
    upper = audio_name.upper()
    mapping = {
        "MORIYA": "MORIYA ZONE.mid",
        "PRISTINE": "PRISTINE ZONE.mid",
        "YOUKAI": "YOUKAI ZONE.mid",
    }
    for token, label in mapping.items():
        if token in upper and label in midi_names:
            return label
    return None


def generate_synthetic_queries(midi_paths: List[str], n_queries: int, seed: int) -> List[Tuple[str, np.ndarray, str]]:
    rng = np.random.default_rng(seed)
    picks = list(rng.choice(midi_paths, size=min(n_queries, len(midi_paths)), replace=False))
    out: List[Tuple[str, np.ndarray, str]] = []

    for idx, mp in enumerate(picks):
        pm = pretty_midi.PrettyMIDI(mp)
        y = pm.synthesize(fs=SR)
        if y.size < SR * 3:
            continue

        shift = int(rng.integers(-3, 4))
        if shift != 0:
            y = librosa.effects.pitch_shift(y, sr=SR, n_steps=shift)

        rate = float(rng.uniform(0.92, 1.08))
        y = librosa.effects.time_stretch(y, rate=rate)

        pre = rng.normal(0.0, 0.0035, int(rng.uniform(0.8, 2.5) * SR))
        post = rng.normal(0.0, 0.0035, int(rng.uniform(0.8, 2.5) * SR))
        y_mix = np.concatenate([pre, y, post])
        y_mix += rng.normal(0.0, 0.0025, y_mix.shape[0])

        peak = float(np.max(np.abs(y_mix)))
        if peak > 1e-8:
            y_mix /= peak

        out.append((f"synthetic_{idx:02d}_{os.path.basename(mp)}", y_mix.astype(np.float32), os.path.basename(mp)))

    return out


def rank_query(
    audio_feat: Tuple[np.ndarray, np.ndarray, np.ndarray],
    midi_feat: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    cfg: Config,
) -> List[Tuple[str, float, int]]:
    a_all, a_mel, a_on = audio_feat

    raw_scores: Dict[str, float] = {}
    best_shift: Dict[str, int] = {}

    for name, (m_all, m_mel, m_on) in midi_feat.items():
        sim_all, sh_all = best_similarity_2d(a_all, m_all, cfg.shifts, cfg.rates)
        sim_mel, sh_mel = best_similarity_2d(a_mel, m_mel, cfg.shifts, cfg.rates)
        sim_on = best_similarity_1d(a_on, m_on, cfg.rates)

        wsum = cfg.w_all + cfg.w_mel + cfg.w_onset
        sim = (cfg.w_all * sim_all + cfg.w_mel * sim_mel + cfg.w_onset * sim_on) / max(wsum, 1e-8)
        raw_scores[name] = sim
        best_shift[name] = sh_mel if cfg.w_mel >= cfg.w_all else sh_all

    base = minmax(raw_scores, reverse=True)

    if cfg.w_dtw <= 0.0 or cfg.dtw_topk <= 0:
        ranked = [(name, base[name], best_shift[name]) for name in midi_feat.keys()]
        ranked.sort(key=lambda x: x[1])
        return ranked

    top_names = sorted(base.keys(), key=lambda n: base[n])[: cfg.dtw_topk]
    dtw_raw: Dict[str, float] = {}
    for name in top_names:
        m_all, _, _ = midi_feat[name]
        shift = best_shift[name]
        dtw_raw[name] = subseq_dtw_score(a_all, m_all, shift)

    dtw_norm = minmax(dtw_raw, reverse=False)

    combined: List[Tuple[str, float, int]] = []
    for name in midi_feat.keys():
        if name in dtw_norm:
            score = (1.0 - cfg.w_dtw) * base[name] + cfg.w_dtw * dtw_norm[name]
        else:
            score = base[name] + 0.2
        combined.append((name, score, best_shift[name]))

    combined.sort(key=lambda x: x[1])
    return combined


def evaluate(
    cfg: Config,
    midi_feat: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    real_queries: List[Tuple[str, np.ndarray]],
    synth_queries: List[Tuple[str, np.ndarray, str]],
) -> Tuple[float, float, float, Dict[str, List[Tuple[str, float, int]]]]:
    midi_names = list(midi_feat.keys())
    preds: Dict[str, List[Tuple[str, float, int]]] = {}

    known_total = 0
    known_top1 = 0
    known_top3 = 0

    for q_name, y in real_queries:
        a_feat = extract_audio_features(y)
        ranked = rank_query(a_feat, midi_feat, cfg)
        preds[q_name] = ranked

        label = infer_known_label(q_name, midi_names)
        if label is not None:
            known_total += 1
            if ranked and ranked[0][0] == label:
                known_top1 += 1
            if label in [n for n, _, _ in ranked[:3]]:
                known_top3 += 1

    synth_total = 0
    synth_top1 = 0
    for _, y, ans in synth_queries:
        a_feat = extract_audio_features(y)
        ranked = rank_query(a_feat, midi_feat, cfg)
        if ranked:
            synth_total += 1
            if ranked[0][0] == ans:
                synth_top1 += 1

    r1 = (known_top1 / known_total) if known_total else 0.0
    r3 = (known_top3 / known_total) if known_total else 0.0
    s1 = (synth_top1 / synth_total) if synth_total else 0.0
    return r1, r3, s1, preds


def build_configs() -> List[Config]:
    shifts = (-3, -2, -1, 0, 1, 2, 3)
    rates_a = (0.94, 0.98, 1.00, 1.02, 1.06)
    rates_b = (0.92, 0.96, 1.00, 1.04, 1.08)

    return [
        Config("corr_all", 1.0, 0.0, 0.0, 0.0, 0, rates_a, shifts),
        Config("corr_mel_mix", 0.7, 0.3, 0.0, 0.0, 0, rates_a, shifts),
        Config("corr_mel_strong", 0.4, 0.6, 0.0, 0.0, 0, rates_a, shifts),
        Config("corr_with_onset", 0.6, 0.3, 0.1, 0.0, 0, rates_b, shifts),
        Config("corr_dtw_top10", 0.6, 0.3, 0.1, 0.35, 10, rates_b, shifts),
        Config("corr_dtw_top16", 0.7, 0.2, 0.1, 0.35, 16, rates_b, shifts),
    ]


def main() -> None:
    midi_paths = sorted(glob.glob(MIDI_GLOB))
    audio_paths = sorted(glob.glob(AUDIO_GLOB))

    if not midi_paths or not audio_paths:
        raise RuntimeError("Missing input files")

    midi_feat: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for mp in midi_paths:
        feat = extract_midi_features(mp)
        if feat is not None:
            midi_feat[os.path.basename(mp)] = feat

    if not midi_feat:
        raise RuntimeError("No usable MIDI features")

    real_queries: List[Tuple[str, np.ndarray]] = []
    for ap in audio_paths:
        y, _ = librosa.load(ap, sr=SR, mono=True)
        real_queries.append((os.path.basename(ap), y))

    synth_queries = generate_synthetic_queries(midi_paths, n_queries=10, seed=20260421)

    print(f"Usable MIDI: {len(midi_feat)}")
    print(f"Real queries: {len(real_queries)}")
    print(f"Synthetic queries: {len(synth_queries)}")
    print("\nRunning config comparison...")

    rows = []
    predictions_by_cfg: Dict[str, Dict[str, List[Tuple[str, float, int]]]] = {}

    for cfg in build_configs():
        r1, r3, s1, preds = evaluate(cfg, midi_feat, real_queries, synth_queries)
        objective = 0.60 * r1 + 0.20 * r3 + 0.20 * s1
        rows.append((cfg.name, objective, r1, r3, s1))
        predictions_by_cfg[cfg.name] = preds
        print(
            f"[{cfg.name}] objective={objective:.3f} "
            f"real_top1={r1:.3f} real_top3={r3:.3f} synth_top1={s1:.3f}"
        )

    rows.sort(key=lambda x: x[1], reverse=True)
    best_name = rows[0][0]

    print("\n==== Summary (sorted) ====")
    for name, objective, r1, r3, s1 in rows:
        print(
            f"{name:16s} objective={objective:.3f} "
            f"real_top1={r1:.3f} real_top3={r3:.3f} synth_top1={s1:.3f}"
        )

    print(f"\nBest config: {best_name}")
    print("\n==== Best Config Predictions (Top-5) ====")

    best_preds = predictions_by_cfg[best_name]
    for q_name in sorted(best_preds.keys()):
        print(f"\nQuery: {q_name}")
        for i, (name, score, shift) in enumerate(best_preds[q_name][:5], start=1):
            print(f"  {i}. {name:28s} score={score:.4f} shift={shift:+d}")


if __name__ == "__main__":
    main()
