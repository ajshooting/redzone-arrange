"""Lightweight unit tests for the improved multi-track two-stage matcher.

Runs strictly on small synthetic arrays and tiny MIDI metadata (no audio decoding
or heavy full-dataset benchmarks).
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import numpy as np
import pretty_midi

from redzone_arrange.features import (
    AudioImprovedFeatures,
    MidiImprovedFeatures,
    build_track_weighted_chroma,
    classify_midi_tracks,
    extract_midi_improved,
    extract_midi_mybest,
    local_contrast_chroma,
    normalize_framewise,
)
from redzone_arrange.improved import (
    ImprovedConfig,
    JointAlignmentResult,
    _collect_stage2_shifts,
    analyze_timeline,
    apply_piecewise_shift,
    block_corr_joint_and_mc,
    compute_hubness_penalties,
    corr_curves_2d_all_shifts,
    joint_corr_details,
    joint_corr_score,
    rank_query_improved,
    robust_zscore,
    viterbi_all_lags,
    window_vote_and_peak_scores,
    window_vote_scores,
)


def _make_synthetic_song(
    rng: np.random.Generator,
    shared_backing: np.ndarray,
    n_frames: int,
    melody_seed: int,
) -> MidiImprovedFeatures:
    """Create a synthetic MIDI feature set with identical backing and unique fast melody."""
    m_rng = np.random.default_rng(melody_seed)
    mel = np.zeros((12, n_frames), dtype=np.float64)
    # Rapidly changing monophonic melody notes (change every 3 frames)
    for t in range(0, n_frames, 3):
        p = int(m_rng.integers(0, 12))
        mel[p, t : min(t + 3, n_frames)] = 1.0

    weighted = normalize_framewise(0.45 * mel + 0.55 * shared_backing)
    mel_norm = normalize_framewise(mel)
    mel_con = local_contrast_chroma(mel_norm, win_frames=17)
    return MidiImprovedFeatures(
        weighted_corr=weighted,
        melody_corr=mel_norm,
        melody_contrast=mel_con,
        weighted_dtw=weighted,
    )


class TestImprovedMatcher(unittest.TestCase):
    def test_classify_midi_tracks_is_order_independent(self) -> None:
        """Even if track order is shuffled, roles must still be identified accurately."""
        pm = pretty_midi.PrettyMIDI(initial_tempo=165.0)
        # Melody: monophonic mid-high (pitch ~68-74)
        mel = pretty_midi.Instrument(program=0, name="mel")
        for i in range(40):
            mel.notes.append(pretty_midi.Note(100, 68 + (i % 7), i * 0.25, i * 0.25 + 0.22))
        # Chord: 3-note simultaneous triad (pitch ~57-64)
        chd = pretty_midi.Instrument(program=0, name="chd")
        for bar in range(8):
            t0 = 1.45 + bar * 1.0
            for p in (57, 60, 64):
                chd.notes.append(pretty_midi.Note(90, p, t0, t0 + 0.9))
        # Arpeggio: fast 16th-note high register (pitch ~81-90, high density)
        arp = pretty_midi.Instrument(program=0, name="arp")
        for i in range(96):
            t0 = 1.45 + i * 0.09
            arp.notes.append(pretty_midi.Note(85, 81 + (i % 9), t0, t0 + 0.07))
        # Bass: low register (pitch ~33-41)
        bas = pretty_midi.Instrument(program=0, name="bas")
        for i in range(48):
            t0 = 1.45 + i * 0.18
            bas.notes.append(pretty_midi.Note(100, 33 + (i % 5), t0, t0 + 0.16))

        # Deliberately shuffle order: bass, arpeggio, chord, melody
        pm.instruments = [bas, arp, chd, mel]
        roles = classify_midi_tracks(pm)
        self.assertIs(roles["melody"], mel)
        self.assertIs(roles["chord"], chd)
        self.assertIs(roles["arpeggio"], arp)
        self.assertIs(roles["bass"], bas)

    def test_classify_midi_tracks_trusts_role_names(self) -> None:
        """Canonical files name tracks after roles; a short high 'sub' line must not become the melody."""
        pm = pretty_midi.PrettyMIDI(initial_tempo=165.0)
        tracks = {}
        for name, pitch, step, count in (("melody", 64, 0.25, 40), ("chord", 57, 1.0, 8), ("arpeggio", 84, 0.09, 96),
                                          ("bass", 36, 0.18, 48), ("sub", 88, 1.0, 4)):
            inst = pretty_midi.Instrument(program=0, name=name)
            for i in range(count):
                inst.notes.append(pretty_midi.Note(100, pitch + (i % 3), i * step, i * step + step * 0.9))
            tracks[name] = inst
        pm.instruments = list(tracks.values())
        roles = classify_midi_tracks(pm)
        self.assertEqual(set(roles), {"melody", "chord", "arpeggio", "bass"})
        for role, inst in roles.items():
            self.assertIs(inst, tracks[role])

    def test_local_contrast_suppresses_static_eq_and_slow_chords(self) -> None:
        n_frames = 96
        # Static vocal formant / drone bias on pitch classes 0 and 7
        static_bias = np.zeros((12, n_frames))
        static_bias[0, :] = 0.8
        static_bias[7, :] = 0.6

        # Fast-changing melody pulse on pitch class 4 at frames 40..44
        fast_mel = np.zeros((12, n_frames))
        fast_mel[4, 40:44] = 0.5

        combined = static_bias + fast_mel
        contrast = local_contrast_chroma(combined, win_frames=25)
        # At frame 42, the fast melody pitch (4) should dominate over static pitch (0, 7)
        self.assertEqual(int(np.argmax(contrast[:, 42])), 4)

    def test_disambiguates_identical_backing_with_shift_eq_bias_and_burst_noise(self) -> None:
        """Simulates RED ZONE family: 6 songs share 100% identical backing, differ only in melody."""
        rng = np.random.default_rng(2026)
        n_midi = 80
        # Slow-changing shared chord+bass backing (changes every 16 frames)
        shared_backing = np.zeros((12, n_midi), dtype=np.float64)
        chords = [(0, 4, 7), (5, 9, 0), (7, 11, 2), (9, 0, 4), (2, 5, 9)]
        for idx, ch in enumerate(chords):
            st, ed = idx * 16, min((idx + 1) * 16, n_midi)
            for p in ch:
                shared_backing[p, st:ed] = 1.0
        shared_backing = normalize_framewise(shared_backing)

        midi_feats = {
            f"SONG_{i}.mid": _make_synthetic_song(rng, shared_backing, n_midi, melody_seed=100 + i)
            for i in range(6)
        }

        # Build a realistic longer query (140 frames) containing SONG_3 shifted by +2 semitones,
        # embedded at frame 25..105, mixed with LOUD shared backing (2x), static formant EQ bias,
        # and a severe 1-quarter localized noise burst (frames 65..85).
        target = midi_feats["SONG_3.mid"]
        true_shift = 2
        audio_all = normalize_framewise(rng.random((12, 140)) * 0.2)
        audio_mel = normalize_framewise(rng.random((12, 140)) * 0.2)

        static_eq = np.linspace(0.1, 0.5, 12)[:, None]
        backing_shifted = np.roll(shared_backing, true_shift, axis=0)
        mel_shifted = np.roll(target.melody_corr, true_shift, axis=0)

        audio_all[:, 25:105] = normalize_framewise(2.0 * backing_shifted + 1.0 * mel_shifted + 0.15 * static_eq)
        audio_mel[:, 25:105] = normalize_framewise(1.0 * backing_shifted + 1.2 * mel_shifted + 0.4 * static_eq)

        # Inject a 1-quarter MAD SFX / voice burst corrupting frames 65..85
        burst = rng.random((12, 20))
        audio_all[:, 65:85] = normalize_framewise(burst)
        audio_mel[:, 65:85] = normalize_framewise(burst)

        a_feat = AudioImprovedFeatures(
            all_corr=audio_all,
            melody_corr=audio_mel,
            melody_contrast=local_contrast_chroma(audio_mel, win_frames=17),
            dtw_chroma=audio_all,
        )

        cfg = ImprovedConfig(
            rates=(1.0,),
            window_rates=(1.0,),
            window_sec=2.0,
            window_hop_sec=1.0,
            stage2_topk=3,
            stage2_shift_radius=1,
        )

        # Verify Stage 1 joint alignment alone gets SONG_3 #1 with exact shift +2
        scores = {}
        shifts = {}
        for name, mf in midi_feats.items():
            sc, sh = joint_corr_score(a_feat, mf, cfg)
            scores[name] = sc
            shifts[name] = sh
        best_s1 = max(scores.items(), key=lambda x: x[1])[0]
        self.assertEqual(best_s1, "SONG_3.mid")
        self.assertEqual(shifts["SONG_3.mid"], true_shift)

        # Verify window voting ranks SONG_3 #1
        w_votes = window_vote_scores(a_feat, midi_feats, cfg, pooled_fps=20.0)
        self.assertEqual(max(w_votes.items(), key=lambda x: x[1])[0], "SONG_3.mid")

        # Verify full two-stage pipeline ranks SONG_3 #1 AND only invokes DTW on top-3 shortlist!
        with patch("redzone_arrange.improved.subseq_dtw_score", return_value=0.1) as mock_dtw:
            ranked, diag = rank_query_improved(a_feat, midi_feats, cfg=cfg, pooled_fps=20.0)
            self.assertEqual(ranked[0][0], "SONG_3.mid")
            self.assertEqual(ranked[0][2], true_shift)
            # Only 3 shortlisted candidates (not all 6!) were sent to Stage 2 DTW
            self.assertEqual(len(diag["dtw_raw"]), 3)
            self.assertEqual(len(diag["dtw_contrast_raw"]), 3)
            # At most 3 candidates * (5 shifts * 2 DTW cues + 2 de-modulated DTW calls) = 36 calls
            self.assertLessEqual(mock_dtw.call_count, 36)

    def test_grouped_templates_rank_arranges_by_their_best_variant(self) -> None:
        """Several templates of one arrange are scored as one label via its best template."""
        rng = np.random.default_rng(7)
        n_midi = 80
        shared_backing = np.zeros((12, n_midi), dtype=np.float64)
        for idx, ch in enumerate([(0, 4, 7), (5, 9, 0), (7, 11, 2), (9, 0, 4), (2, 5, 9)]):
            for p in ch:
                shared_backing[p, idx * 16 : min((idx + 1) * 16, n_midi)] = 1.0
        shared_backing = normalize_framewise(shared_backing)
        songs = {i: _make_synthetic_song(rng, shared_backing, n_midi, melody_seed=300 + i) for i in range(6)}

        audio = normalize_framewise(rng.random((12, 120)) * 0.2)
        audio[:, 20:100] = normalize_framewise(1.5 * shared_backing + 1.0 * songs[3].melody_corr)
        a_feat = AudioImprovedFeatures(
            all_corr=audio,
            melody_corr=audio,
            melody_contrast=local_contrast_chroma(audio, win_frames=17),
            dtw_chroma=audio,
        )
        cfg = ImprovedConfig(rates=(1.0,), window_rates=(1.0,), window_sec=2.0, window_hop_sec=1.0, stage2_topk=3)

        # Label "C" holds a decoy variant (another melody) next to the true one.
        feats = {"A/a.mid": songs[0], "B/b.mid": songs[1], "C/decoy.mid": songs[2], "C/true.mid": songs[3],
                 "D/d.mid": songs[4], "E/e.mid": songs[5]}
        groups = {k: k.split("/")[0] for k in feats}
        with patch("redzone_arrange.improved.subseq_dtw_score", return_value=0.1):
            ranked, diag = rank_query_improved(a_feat, feats, cfg=cfg, pooled_fps=20.0, groups=groups)
            self.assertEqual([r[0] for r in ranked].count("C"), 1)
            self.assertEqual(len(ranked), 5)
            self.assertEqual(ranked[0][0], "C")
            self.assertEqual(diag["best_template"]["C"], "C/true.mid")

            # One template per label behaves exactly like the ungrouped ranking.
            flat = {k: v for k, v in feats.items() if k != "C/decoy.mid"}
            ungrouped, _ = rank_query_improved(a_feat, flat, cfg=cfg, pooled_fps=20.0)
            identity, _ = rank_query_improved(a_feat, flat, cfg=cfg, pooled_fps=20.0, groups={k: k for k in flat})
            self.assertEqual(ungrouped, identity)

    def test_robust_zscore_resists_single_outlier_and_preserves_good_tail(self) -> None:
        # 5 normal candidates + 1 extreme outlier
        scores = {"A": 0.10, "B": 0.12, "C": 0.14, "D": 0.15, "E": 0.16, "OUTLIER": 100.0}
        z = robust_zscore(scores, higher_is_better=False)
        self.assertLess(z["A"], z["B"])
        # Bad outlier is clipped at +3.0
        self.assertAlmostEqual(z["OUTLIER"], 3.0)
        self.assertGreater(z["B"] - z["A"], 0.5)

        # Two strong winners well beyond -3 sigma must NOT tie artificially!
        winners = {"BEST": 0.90, "SECOND": 0.75, "C": 0.50, "D": 0.49, "E": 0.48, "F": 0.47, "G": 0.46}
        zw = robust_zscore(winners, higher_is_better=True)
        self.assertLess(zw["BEST"], zw["SECOND"])

    def test_subseq_dtw_score_handles_silent_zero_frames(self) -> None:
        from redzone_arrange.matching import subseq_dtw_score

        rng = np.random.default_rng(9)
        a = normalize_framewise(rng.random((12, 40)))
        m = a.copy()
        m[:, -1] = 0.0  # trailing silent frame
        sc = subseq_dtw_score(a, m, shift=0)
        self.assertTrue(np.isfinite(sc))
        self.assertLess(sc, 0.1)

    def test_stage2_multi_shift_recovers_fifth_hijack(self) -> None:
        # Simulate DESIRE ŌTSUKYŌ case: joint hijacked to +2 while melody peak is at -5
        res = JointAlignmentResult(
            joint_score=0.45,
            joint_shift=2,
            mel_con_score=0.40,
            mel_con_shift=-5,
            all_shift=2,
        )
        allowed = set(range(-6, 6))
        shifts = _collect_stage2_shifts(res, radius=1, allowed_shifts=allowed)
        self.assertIn(2, shifts)
        self.assertIn(-5, shifts)
        self.assertLessEqual(len(shifts), 5)

    def test_conditional_intro_trim_preserves_mar_maid_bar1(self) -> None:
        from redzone_arrange.features import trim_start_frame

        p_mar = "ZONES_midi/MAR-MAID.mid"
        p_red = "ZONES_midi/RED ZONE.mid"
        if not (os.path.isfile(p_mar) and os.path.isfile(p_red)):
            self.skipTest("ZONES_midi files not present")

        pm_mar = pretty_midi.PrettyMIDI(p_mar)
        st_mar = trim_start_frame(500, pm_mar.get_beats(), roles=classify_midi_tracks(pm_mar))
        self.assertEqual(st_mar, 0)

        pm_red = pretty_midi.PrettyMIDI(p_red)
        st_red = trim_start_frame(500, pm_red.get_beats(), roles=classify_midi_tracks(pm_red))
        self.assertGreater(st_red, 0)

    def test_analyze_timeline_segments_two_song_medley(self) -> None:
        rng = np.random.default_rng(77)
        n_midi = 60
        shared_backing = normalize_framewise(rng.random((12, n_midi)))
        midi_feats = {
            f"SONG_{i}.mid": _make_synthetic_song(rng, shared_backing, n_midi, melody_seed=300 + i)
            for i in range(5)
        }
        # Concatenate SONG_1 (+2 semitones) followed by SONG_4 (-3 semitones)
        s1 = midi_feats["SONG_1.mid"]
        s4 = midi_feats["SONG_4.mid"]
        a_all = np.concatenate([np.roll(s1.weighted_corr, 2, axis=0), np.roll(s4.weighted_corr, -3, axis=0)], axis=1)
        a_mel = np.concatenate([np.roll(s1.melody_corr, 2, axis=0), np.roll(s4.melody_corr, -3, axis=0)], axis=1)
        a_con = np.concatenate([np.roll(s1.melody_contrast, 2, axis=0), np.roll(s4.melody_contrast, -3, axis=0)], axis=1)
        medley = AudioImprovedFeatures(all_corr=a_all, melody_corr=a_mel, melody_contrast=a_con, dtw_chroma=a_all)

        cfg = ImprovedConfig(window_rates=(1.0,))
        segs = analyze_timeline(medley, midi_feats, cfg=cfg, window_sec=2.0, hop_sec=1.5, min_confidence=0.0, pooled_fps=20.0)
        names = [s.name for s in segs]
        self.assertEqual(names[0], "SONG_1.mid")
        self.assertEqual(segs[0].shift, 2)
        self.assertEqual(names[-1], "SONG_4.mid")
        self.assertEqual(segs[-1].shift, -3)

    def test_peak_window_pooling_rescues_single_short_chorus_in_long_noisy_clip(self) -> None:
        rng = np.random.default_rng(555)
        n_midi = 60
        shared_backing = normalize_framewise(rng.random((12, n_midi)))
        midi_feats = {
            f"SONG_{i}.mid": _make_synthetic_song(rng, shared_backing, n_midi, melody_seed=400 + i)
            for i in range(6)
        }
        # Long 260-frame clip (~13s at 20 fps) that is mostly noise EXCEPT frames 80..120 (SONG_2 shifted -4)
        a_all = normalize_framewise(rng.random((12, 260)))
        a_mel = normalize_framewise(rng.random((12, 260)))
        target = midi_feats["SONG_2.mid"]
        a_all[:, 80:120] = np.roll(target.weighted_corr[:, :40], -4, axis=0)
        a_mel[:, 80:120] = np.roll(target.melody_corr[:, :40], -4, axis=0)
        af = AudioImprovedFeatures(
            all_corr=a_all,
            melody_corr=a_mel,
            melody_contrast=local_contrast_chroma(a_mel, win_frames=17),
            dtw_chroma=a_all,
        )
        cfg = ImprovedConfig(window_rates=(1.0,), window_sec=2.0, window_hop_sec=1.5, max_windows=8)
        _, peak_z = window_vote_and_peak_scores(af, midi_feats, cfg, pooled_fps=20.0)
        self.assertEqual(max(peak_z.items(), key=lambda x: x[1])[0], "SONG_2.mid")

    def test_real_midi_shared_backing_separation(self) -> None:
        """Pure MIDI check (no audio): verify improved features separate ILLUSION vs LUNATE."""
        p_ill = "ZONES_midi/ILLUSION ZONE.mid"
        p_lun = "ZONES_midi/LUNATE ZONE.mid"
        if not (os.path.isfile(p_ill) and os.path.isfile(p_lun)):
            self.skipTest("ZONES_midi files not present")

        # Unweighted MY-BEST chromas have very high cross-similarity due to identical backing
        my_ill = normalize_framewise(extract_midi_mybest(p_ill))
        my_lun = normalize_framewise(extract_midi_mybest(p_lun))
        L_my = min(my_ill.shape[1], my_lun.shape[1])
        unweighted_sim = max(
            float(np.mean(np.sum(my_ill[:, :L_my] * np.roll(my_lun[:, :L_my], s, axis=0), axis=0)))
            for s in range(12)
        )

        # Improved features expose Track-0 melody & local-contrast separation
        imp_ill = extract_midi_improved(p_ill)
        imp_lun = extract_midi_improved(p_lun)
        self.assertIsNotNone(imp_ill)
        self.assertIsNotNone(imp_lun)
        assert imp_ill is not None and imp_lun is not None

        L_imp = min(imp_ill.melody_contrast.shape[1], imp_lun.melody_contrast.shape[1])
        mel_con_sim = max(
            float(
                np.mean(
                    np.sum(
                        imp_ill.melody_contrast[:, :L_imp]
                        * np.roll(imp_lun.melody_contrast[:, :L_imp], s, axis=0),
                        axis=0,
                    )
                )
            )
            for s in range(12)
        )
        # Melody local-contrast similarity between ILLUSION and LUNATE must be substantially lower
        # than their unweighted full-chroma similarity (where identical chords/arp/bass dominate).
        self.assertLess(mel_con_sim, unweighted_sim - 0.15)

    def test_block_corr_matches_full_fft_for_both_orientations(self) -> None:
        """Weighted average of block_corr_joint_and_mc must equal exact full-clip FFT corr."""
        rng = np.random.default_rng(1234)
        cfg = ImprovedConfig(w_all=0.35, w_mel=0.30, w_contrast=0.35)
        for ta, tm in [(120, 80), (80, 120)]:
            a_all = normalize_framewise(rng.random((12, ta)))
            a_mel = normalize_framewise(rng.random((12, ta)))
            a_con = normalize_framewise(rng.random((12, ta)))
            m_all = normalize_framewise(rng.random((12, tm)))
            m_mel = normalize_framewise(rng.random((12, tm)))
            m_con = normalize_framewise(rng.random((12, tm)))

            E_joint, _, E_all, blens, midi_shorter = block_corr_joint_and_mc(
                a_all, a_mel, a_con, m_all, m_mel, m_con, n_blocks=4, cfg=cfg
            )
            self.assertEqual(midi_shorter, tm <= ta)
            bw = blens / np.sum(blens)
            avg_joint = np.tensordot(bw, E_joint, axes=(0, 0))
            avg_all = np.tensordot(bw, E_all, axes=(0, 0))

            c_all, _ = corr_curves_2d_all_shifts(a_all, m_all, cfg.shifts)
            c_mel, _ = corr_curves_2d_all_shifts(a_mel, m_mel, cfg.shifts)
            c_con, _ = corr_curves_2d_all_shifts(a_con, m_con, cfg.shifts)
            for si, sh in enumerate(cfg.shifts):
                ref_joint = 0.35 * c_all[sh] + 0.30 * c_mel[sh] + 0.35 * c_con[sh]
                np.testing.assert_allclose(avg_joint[si], ref_joint, atol=1e-10)
                np.testing.assert_allclose(avg_all[si], c_all[sh], atol=1e-10)

    def test_all_lag_viterbi_and_ranker_recover_3_mid_clip_modulations(self) -> None:
        """All-Lag Block-Viterbi + De-Modulated DTW must recover SONG_4 #1 across 3 modulations."""
        rng = np.random.default_rng(2027)
        n_midi = 160
        shared_backing = np.zeros((12, n_midi), dtype=np.float64)
        chords = [(0, 4, 7), (5, 9, 0), (7, 11, 2), (9, 0, 4)]
        for idx in range(10):
            ch = chords[idx % len(chords)]
            st, ed = idx * 16, min((idx + 1) * 16, n_midi)
            for p in ch:
                shared_backing[p, st:ed] = 1.0
        shared_backing = normalize_framewise(shared_backing)

        midi_feats = {
            f"SONG_{i}.mid": _make_synthetic_song(rng, shared_backing, n_midi, melody_seed=500 + i)
            for i in range(6)
        }
        target = midi_feats["SONG_4.mid"]
        quarter_shifts = (-2, 0, 2, 4)

        # Case A (audio longer than MIDI): embed SONG_4 at lag=20 with 3 modulations
        a_all = normalize_framewise(rng.random((12, 200)) * 0.15)
        a_mel = normalize_framewise(rng.random((12, 200)) * 0.15)
        qlen = n_midi // 4
        for q, sh in enumerate(quarter_shifts):
            st, ed = q * qlen, (q + 1) * qlen
            b_sh = np.roll(shared_backing[:, st:ed], sh, axis=0)
            m_sh = np.roll(target.melody_corr[:, st:ed], sh, axis=0)
            a_all[:, 20 + st : 20 + ed] = normalize_framewise(1.8 * b_sh + 1.0 * m_sh)
            a_mel[:, 20 + st : 20 + ed] = normalize_framewise(0.9 * b_sh + 1.3 * m_sh)

        af_long = AudioImprovedFeatures(
            all_corr=a_all,
            melody_corr=a_mel,
            melody_contrast=local_contrast_chroma(a_mel, win_frames=17),
            dtw_chroma=a_all,
        )
        cfg_mod = ImprovedConfig(
            rates=(1.0,),
            window_rates=(1.0,),
            window_sec=2.5,
            window_hop_sec=1.5,
            stage2_topk=3,
            viterbi_block_frames=40,
            viterbi_min_blocks=4,
            viterbi_max_blocks=4,
            modulation_penalty=0.10,
        )
        cfg_fixed = ImprovedConfig(
            rates=(1.0,),
            window_rates=(1.0,),
            enable_modulation=False,
        )

        res_mod = joint_corr_details(af_long, target, cfg_mod)
        res_fix = joint_corr_details(af_long, target, cfg_fixed)
        self.assertEqual(res_mod.modulation_shifts, quarter_shifts)
        self.assertGreater(res_mod.joint_score, res_fix.joint_score + 0.20)

        ranked, diag = rank_query_improved(af_long, midi_feats, cfg=cfg_mod, pooled_fps=20.0)
        self.assertEqual(ranked[0][0], "SONG_4.mid")
        self.assertEqual(diag["modulation_paths"]["SONG_4.mid"], quarter_shifts)

        # Case B (short 6s audio SHORTER than MIDI, Chrome extension scenario):
        # Take frames 32..128 (96 frames) of SONG_4 modulated 3 times (0 -> +2 -> +4 -> -5)
        short_shifts = (0, 2, 4, -5)
        a_s_all = np.zeros((12, 96), dtype=np.float64)
        a_s_mel = np.zeros((12, 96), dtype=np.float64)
        for q, sh in enumerate(short_shifts):
            st, ed = q * 24, (q + 1) * 24
            a_s_all[:, st:ed] = np.roll(target.weighted_corr[:, 32 + st : 32 + ed], sh, axis=0)
            a_s_mel[:, st:ed] = np.roll(target.melody_corr[:, 32 + st : 32 + ed], sh, axis=0)
        af_short = AudioImprovedFeatures(
            all_corr=a_s_all,
            melody_corr=a_s_mel,
            melody_contrast=local_contrast_chroma(a_s_mel, win_frames=17),
            dtw_chroma=a_s_all,
        )
        cfg_short = ImprovedConfig(
            rates=(1.0,),
            window_rates=(1.0,),
            viterbi_block_frames=24,
            viterbi_min_blocks=4,
            viterbi_max_blocks=4,
            modulation_penalty=0.10,
        )
        res_short = joint_corr_details(af_short, target, cfg_short)
        self.assertFalse(res_short.midi_is_shorter)
        self.assertEqual(res_short.modulation_shifts, short_shifts)
        ranked_short, _ = rank_query_improved(af_short, midi_feats, cfg=cfg_short, pooled_fps=20.0)
        self.assertEqual(ranked_short[0][0], "SONG_4.mid")

        # Verify piecewise de-modulation recovers exact original key for Stage 2 DTW
        demod = apply_piecewise_shift(a_s_all, short_shifts, negate=True)
        np.testing.assert_allclose(demod, target.weighted_corr[:, 32:128], atol=1e-12)

        # Verify noisy edge-block flickers do NOT produce false confirmed modulation paths
        E_edge = np.full((4, 3, 2), 0.10, dtype=np.float64)
        # Blocks 1..3 cleanly match shift index 1 (+0), block 0 is weak noisy edge matching shift index 0 (-1)
        E_edge[1:, 1, 0] = 0.72
        E_edge[0, 1, 0] = 0.14
        E_edge[0, 0, 0] = 0.28  # raw Viterbi jumps on edge (gain 0.14 > pen 0.10), but emit=0.28 < 0.35 & mod_gain=0.01 < 0.05
        _, dom, _, raw_p, conf_p, mg = viterbi_all_lags(
            E_edge, shifts=(-1, 0, 1), penalty=0.10, min_display_gain=0.05, min_display_emit=0.35
        )
        self.assertEqual(raw_p, (-1, 0, 0, 0))
        self.assertEqual(dom, 0)
        self.assertEqual(conf_p, (0,))
        self.assertLess(mg, 0.05)

    def test_hubness_penalties_are_strictly_one_sided(self) -> None:
        """Arpeggio-overlap & length hubness trim must penalize only upper-tail outliers."""
        dummy = np.ones((12, 100), dtype=np.float64)
        dummy_long = np.ones((12, 200), dtype=np.float64)
        feats = {
            "LOW.mid": MidiImprovedFeatures(dummy, dummy, dummy, dummy, arpeggio_overlap=0.22),
            "MED1.mid": MidiImprovedFeatures(dummy, dummy, dummy, dummy, arpeggio_overlap=0.30),
            "MED2.mid": MidiImprovedFeatures(dummy, dummy, dummy, dummy, arpeggio_overlap=0.32),
            "HIGH_ARP.mid": MidiImprovedFeatures(dummy, dummy, dummy, dummy, arpeggio_overlap=0.45),
            "LONG_2X.mid": MidiImprovedFeatures(dummy_long, dummy_long, dummy_long, dummy_long, arpeggio_overlap=0.28),
        }
        cfg = ImprovedConfig(hubness_arp_weight=0.80, hubness_arp_cap=0.08, hubness_arp_scale=0.06, hubness_length_weight=0.02)
        pen_j, pen_mc = compute_hubness_penalties(feats, cfg)
        # Never gives a negative penalty (bonus) to low-overlap tracks
        for name in feats:
            self.assertGreaterEqual(pen_j[name], 0.0)
            self.assertGreaterEqual(pen_mc[name], 0.0)
        self.assertEqual(pen_mc["LOW.mid"], 0.0)
        self.assertEqual(pen_mc["MED1.mid"], 0.0)
        # High arpeggio overlap and 2x length are cleanly trimmed
        self.assertGreater(pen_mc["HIGH_ARP.mid"], 0.06)
        self.assertGreater(pen_j["HIGH_ARP.mid"], 0.04)
        self.assertAlmostEqual(pen_mc["LONG_2X.mid"], 0.02, places=6)
        # Extreme arpeggio overlap saturates smoothly at hubness_arp_cap instead of blowing up
        ext_feats = dict(feats)
        ext_feats["HIGH_ARP.mid"] = MidiImprovedFeatures(dummy, dummy, dummy, dummy, arpeggio_overlap=0.72)
        _, pen_ext = compute_hubness_penalties(ext_feats, cfg)
        self.assertGreater(pen_ext["HIGH_ARP.mid"], 0.07)
        self.assertLessEqual(pen_ext["HIGH_ARP.mid"], 0.081)

    def test_short_clip_loop_seam_recovery(self) -> None:
        """Short clips straddling the 8-bar template loop seam must still rank #1."""
        rng = np.random.default_rng(2028)
        n_midi = 200
        shared_backing = normalize_framewise(rng.random((12, n_midi)))
        midi_feats = {
            f"SONG_{i}.mid": _make_synthetic_song(rng, shared_backing, n_midi, melody_seed=600 + i)
            for i in range(6)
        }
        target = midi_feats["SONG_3.mid"]
        half = 80  # 160 frames (~8s at 20 fps) = last 80 + first 80 across loop seam, shifted -3
        seam = lambda arr: np.roll(np.concatenate([arr[:, -half:], arr[:, :half]], axis=1), -3, axis=0)
        af = AudioImprovedFeatures(
            all_corr=seam(target.weighted_corr),
            melody_corr=seam(target.melody_corr),
            melody_contrast=seam(target.melody_contrast),
            dtw_chroma=seam(target.weighted_dtw),
        )
        cfg = ImprovedConfig(rates=(1.0,), window_rates=(1.0,), stage2_topk=4)
        ranked, _ = rank_query_improved(af, midi_feats, cfg=cfg, pooled_fps=20.0)
        self.assertEqual(ranked[0][0], "SONG_3.mid")
        self.assertEqual(ranked[0][2], -3)

    def test_rolling_subseq_dtw_matches_librosa(self) -> None:
        """Fast 3-row rolling subsequence DTW must match librosa.sequence.dtw closely."""
        import librosa
        from redzone_arrange.matching import subseq_dtw_score

        rng = np.random.default_rng(99)
        for ta, tm in [(45, 70), (90, 60)]:
            a = normalize_framewise(rng.random((12, ta)))
            m = normalize_framewise(rng.random((12, tm)))
            got = subseq_dtw_score(a, m, shift=2)
            shifted = np.roll(m, 2, axis=0)
            x, y = (a, shifted) if ta <= tm else (shifted, a)
            cost = np.clip(1.0 - (x.T @ y), 0.0, 2.0)
            d, wp = librosa.sequence.dtw(
                C=cost,
                subseq=True,
                step_sizes_sigma=np.array([[1, 1], [1, 2], [2, 1]]),
                weights_add=np.array([0.0, 0.1, 0.1]),
            )
            ref = float(np.nanmin(d[-1, :])) / max(len(wp), 1)
            self.assertAlmostEqual(got, ref, places=10)

    def test_wide_bpm_discovery_rate_aligned_dtw_and_bpm_estimation(self) -> None:
        """Wide-BPM scan + rate-aligned DTW + parabolic BPM refinement recover slow (82.5) and fast (220) clips."""
        from redzone_arrange.matching import stretch_2d

        rng = np.random.default_rng(2029)
        n_midi = 180
        shared_backing = normalize_framewise(rng.random((12, n_midi)))
        midi_feats = {
            f"SONG_{i}.mid": _make_synthetic_song(rng, shared_backing, n_midi, melody_seed=700 + i)
            for i in range(6)
        }
        target = midi_feats["SONG_2.mid"]

        for target_bpm, shift in [(82.5, -2), (220.0, 3)]:
            rate = 165.0 / target_bpm
            loop_w = np.concatenate([target.weighted_corr, target.weighted_corr], axis=1)
            loop_m = np.concatenate([target.melody_corr, target.melody_corr], axis=1)
            a_all = np.roll(stretch_2d(loop_w, rate), shift, axis=0)
            a_mel = np.roll(stretch_2d(loop_m, rate), shift, axis=0)
            af = AudioImprovedFeatures(
                all_corr=a_all,
                melody_corr=a_mel,
                melody_contrast=local_contrast_chroma(a_mel, win_frames=17),
                dtw_chroma=a_all,
            )
            cfg = ImprovedConfig(stage2_topk=3, stage2_shift_radius=0)
            ranked, diag = rank_query_improved(af, midi_feats, cfg=cfg, pooled_fps=20.0)
            self.assertEqual(ranked[0][0], "SONG_2.mid")
            self.assertEqual(ranked[0][2], shift)
            est_bpm = diag["estimated_bpm"]["SONG_2.mid"]
            self.assertAlmostEqual(est_bpm, target_bpm, delta=2.5)

    def test_non_165_template_canonical_bpm_normalization(self) -> None:
        """A template authored at 140 BPM must match a 165 BPM query and report ~165 BPM."""
        from redzone_arrange.matching import stretch_2d

        rng = np.random.default_rng(2030)
        n_165 = 180
        shared = normalize_framewise(rng.random((12, n_165)))
        midi_feats = {
            f"SONG_{i}.mid": _make_synthetic_song(rng, shared, n_165, melody_seed=800 + i)
            for i in range(5)
        }
        # Re-author SONG_1 at 140 BPM (stretched by 165/140)
        orig = midi_feats["SONG_1.mid"]
        s140 = 165.0 / 140.0
        midi_feats["SONG_1.mid"] = MidiImprovedFeatures(
            weighted_corr=stretch_2d(orig.weighted_corr, s140),
            melody_corr=stretch_2d(orig.melody_corr, s140),
            melody_contrast=stretch_2d(orig.melody_contrast, s140),
            weighted_dtw=stretch_2d(orig.weighted_dtw, s140),
            base_bpm=140.0,
        )
        # Query plays SONG_1 at 165 BPM (2 loops)
        q_w = np.concatenate([orig.weighted_corr, orig.weighted_corr], axis=1)
        q_m = np.concatenate([orig.melody_corr, orig.melody_corr], axis=1)
        af = AudioImprovedFeatures(
            all_corr=q_w,
            melody_corr=q_m,
            melody_contrast=local_contrast_chroma(q_m, win_frames=17),
            dtw_chroma=q_w,
        )
        cfg = ImprovedConfig(stage2_topk=3, stage2_shift_radius=0)
        ranked, diag = rank_query_improved(af, midi_feats, cfg=cfg, pooled_fps=20.0)
        self.assertEqual(ranked[0][0], "SONG_1.mid")
        self.assertAlmostEqual(diag["estimated_bpm"]["SONG_1.mid"], 165.0, delta=2.0)

    def test_long_target_two_pass_dtw_matches_librosa_and_bandlimited_hpss(self) -> None:
        """2-pass branchless DTW (M > 2*N + 64) matches librosa exactly, and band-limited HPSS preserves pitch."""
        import librosa
        from redzone_arrange.features import extract_audio_improved
        from redzone_arrange.matching import subseq_dtw_score

        rng = np.random.default_rng(2031)
        a = normalize_framewise(rng.random((12, 60)))
        m = normalize_framewise(rng.random((12, 260)))  # M > 2*N + 64 triggers 2-pass path
        got = subseq_dtw_score(a, m, shift=3)
        shifted = np.roll(m, 3, axis=0)
        cost = np.clip(1.0 - (a.T @ shifted), 0.0, 2.0)
        d, wp = librosa.sequence.dtw(
            C=cost,
            subseq=True,
            step_sizes_sigma=np.array([[1, 1], [1, 2], [2, 1]]),
            weights_add=np.array([0.0, 0.1, 0.1]),
        )
        ref = float(np.nanmin(d[-1, :])) / max(len(wp), 1)
        self.assertAlmostEqual(got, ref, places=10)

        # Synthetic A4 (440 Hz -> PC 9) + E5 (659.25 Hz -> PC 4) tone through band-limited HPSS
        sr = 22050
        t = np.arange(int(sr * 2.5), dtype=np.float32) / float(sr)
        y = (0.5 * np.sin(2.0 * np.pi * 440.0 * t) + 0.35 * np.sin(2.0 * np.pi * 659.255 * t)).astype(np.float32)
        af = extract_audio_improved(y, sr=sr)
        mean_pc = np.mean(af.melody_corr[:, 4:-4], axis=1)
        top2 = set(np.argsort(mean_pc)[-2:].tolist())
        self.assertEqual(top2, {4, 9})


if __name__ == "__main__":
    unittest.main()
