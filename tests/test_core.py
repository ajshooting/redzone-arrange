"""Lightweight unit tests for refactored core utilities (no heavy DSP/audio I/O)."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from redzone_arrange.config import candidate_key, candidate_label, resolve_midi_paths
from redzone_arrange.features import filter_top_k_chroma, normalize_framewise
from redzone_arrange.fusion import (
    FusionParam,
    GateParam,
    RRFParam,
    fuse_scores,
    fuse_with_gate,
    rank_fuse_rrf,
)
from redzone_arrange.labels import evaluate_loocv, evaluate_method, evaluate_mrr, infer_label
from redzone_arrange.matching import (
    best_similarity_2d,
    corr_similarity_2d,
    corr_similarity_2d_all_shifts,
    stretch_2d,
)


def _reference_filter_top_k(chroma: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros_like(chroma)
    for t in range(chroma.shape[1]):
        frame = chroma[:, t]
        idx = np.argsort(frame)[-k:]
        out[idx, t] = frame[idx]
    return out


def _reference_best_similarity_2d(audio_ch, midi_ch, shifts, rates):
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


class TestCoreRefactoring(unittest.TestCase):
    def test_filter_top_k_matches_loop_reference(self) -> None:
        rng = np.random.default_rng(42)
        chroma = rng.random((12, 64))
        expected = _reference_filter_top_k(chroma, 3)
        actual = filter_top_k_chroma(chroma, 3)
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_fft_corr_matches_scipy_correlate_both_lengths(self) -> None:
        rng = np.random.default_rng(123)
        shifts = (-3, -2, -1, 0, 1, 2, 3)
        rates = (0.96, 1.00, 1.04)

        # Case 1: audio longer than midi
        a_long = normalize_framewise(rng.random((12, 95)))
        m_short = normalize_framewise(rng.random((12, 60)))
        ref_sim, ref_sh = _reference_best_similarity_2d(a_long, m_short, shifts, rates)
        got_sim, got_sh = best_similarity_2d(a_long, m_short, shifts, rates)
        self.assertAlmostEqual(got_sim, ref_sim, places=9)
        self.assertEqual(got_sh, ref_sh)

        # Case 2: midi longer than audio
        a_short = normalize_framewise(rng.random((12, 50)))
        m_long = normalize_framewise(rng.random((12, 85)))
        ref_sim2, ref_sh2 = _reference_best_similarity_2d(a_short, m_long, shifts, rates)
        got_sim2, got_sh2 = best_similarity_2d(a_short, m_long, shifts, rates)
        self.assertAlmostEqual(got_sim2, ref_sim2, places=9)
        self.assertEqual(got_sh2, ref_sh2)

    def test_fft_corr_recovers_exact_planted_shift(self) -> None:
        rng = np.random.default_rng(7)
        base = normalize_framewise(rng.random((12, 40)))
        # Embed pitch-shifted copy (+2 semitones) inside a longer audio sequence.
        audio = normalize_framewise(rng.random((12, 100)))
        audio[:, 30:70] = np.roll(base, 2, axis=0)
        sim, shift = corr_similarity_2d_all_shifts(audio, base, (-3, -2, -1, 0, 1, 2, 3))
        self.assertEqual(shift, 2)
        self.assertAlmostEqual(sim, 1.0, places=6)

    def test_infer_label_real_and_edge_cases(self) -> None:
        midi_names = [
            "DARK ZONE.mid",
            "ILLUSION ZONE.mid",
            "MAR-MAID.mid",
            "MERMAID ZONE.mid",
            "MORIYA ZONE.mid",
            "PRISTINE ZONE.mid",
            "QMA ZONE.mid",
            "RED ZONE SHRINE.mid",
            "RED ZONE.mid",
            "SECOND ZONE.mid",
            "TEI ZONE.mid",
            "YOU ZONE.mid",
            "YOUKAI ZONE.mid",
        ]
        cases = {
            "Mermaid Kokkoro [gBgvCXFJu3o].mp3": "MERMAID ZONE.mid",
            "YOUKAIZONE駄天 [2tEgmvJ7vJM].mp3": "YOUKAI ZONE.mid",
            "【合作単品】 ILLUSION CHISATO ZONE [el_HX7iHLvw].mp3": "ILLUSION ZONE.mid",
            "【合作単品】 PRISTINE HITORI ZONE [TU1mMUzadRE].mp3": "PRISTINE ZONE.mid",
            "【合作単品】 SECOND KANA ZONE [BORvWwbJiIA].mp3": "SECOND ZONE.mid",
            "【合作単品】MORIYA CHIKA ZONE [PIRT5BiBm6A].mp3": "MORIYA ZONE.mid",
            "【合作単品】RYO DARK ZONE [DZaFSLH0vwA].mp3": "DARK ZONE.mid",
            # Edge case: YouTube ID contains "YOU" or "QMA" -> must NOT cause false match!
            "Unknown Title [xxYOUxxQMA1].mp3": None,
            # Edge case: "COLORED" must not match "RED ZONE.mid"
            "COLORED SKY [abcdefghijk].mp3": None,
            # Edge case: "REDZONE" must prefer exact "RED ZONE.mid" over "RED ZONE SHRINE.mid"
            "REDZONE [edKLo-4fCZk].mp3": "RED ZONE.mid",
            "RED ZONE SHRINE [abcdefghijk].mp3": "RED ZONE SHRINE.mid",
        }
        for audio_name, expected in cases.items():
            with self.subTest(audio_name=audio_name):
                self.assertEqual(infer_label(audio_name, midi_names), expected)

    def test_candidate_folder_with_one_subfolder_per_arrange(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            for rel in ("FLAT ZONE.mid", "ALICE ZONE/a.mid", "ALICE ZONE/b @000-016.mid", "ALICE ZONE/notes.txt"):
                os.makedirs(os.path.dirname(os.path.join(d, rel)), exist_ok=True)
                open(os.path.join(d, rel), "wb").close()
            keys = [candidate_key(p, d) for p in resolve_midi_paths(d)]
            self.assertEqual(sorted(keys), ["ALICE ZONE/a.mid", "ALICE ZONE/b @000-016.mid", "FLAT ZONE.mid"])
            self.assertEqual(sorted({candidate_label(k) for k in keys}), ["ALICE ZONE", "FLAT ZONE.mid"])
            # A glob keeps the old flat behaviour: names are file names
            flat = resolve_midi_paths(os.path.join(d, "*.mid"))
            self.assertEqual([candidate_key(p, os.path.join(d, "*.mid")) for p in flat], ["FLAT ZONE.mid"])

    def test_fuse_scores_uses_dominant_branch_shift(self) -> None:
        v3_scores = {"A.mid": 0.1, "B.mid": 0.8}
        v3_shifts = {"A.mid": 2, "B.mid": -1}
        my_scores = {"A.mid": 0.2, "B.mid": 0.9}
        my_shifts = {"A.mid": -3, "B.mid": 1}

        # alpha_v3 = 0.2 -> MY-BEST dominates, so shifts should come from my_shifts
        p_my = FusionParam(alpha_v3=0.2, topk_from_v3=2, outside_penalty=0.05)
        res_my = fuse_scores(v3_scores, v3_shifts, my_scores, my_shifts, p_my)
        self.assertEqual(res_my[0][0], "A.mid")
        self.assertEqual(res_my[0][2], -3)

        # alpha_v3 = 0.7 -> V3 dominates, so shifts should come from v3_shifts
        p_v3 = FusionParam(alpha_v3=0.7, topk_from_v3=2, outside_penalty=0.05)
        res_v3 = fuse_scores(v3_scores, v3_shifts, my_scores, my_shifts, p_v3)
        self.assertEqual(res_v3[0][0], "A.mid")
        self.assertEqual(res_v3[0][2], 2)

    def test_dynamic_gate_is_scale_invariant(self) -> None:
        v3_scores = {"A.mid": 0.0, "B.mid": 0.05, "C.mid": 1.0}
        my_scores = {"A.mid": 0.10, "B.mid": 0.30, "C.mid": 0.50}
        shifts = {"A.mid": 0, "B.mid": 1, "C.mid": -1}
        p = GateParam(
            margin_thr_v3=0.04,
            margin_thr_my=0.04,
            alpha_base=0.3,
            alpha_v3_strong=0.7,
            alpha_my_strong=0.1,
        )

        res1 = fuse_with_gate(v3_scores, my_scores, shifts, p)
        # Affine rescaling of raw MY-BEST scores must NOT alter normalized gate decision!
        my_scaled = {k: v * 100.0 + 42.0 for k, v in my_scores.items()}
        res2 = fuse_with_gate(v3_scores, my_scaled, shifts, p)

        self.assertEqual([n for n, _, _ in res1], [n for n, _, _ in res2])
        for (_, s1, _), (_, s2, _) in zip(res1, res2):
            self.assertAlmostEqual(s1, s2, places=9)

    def test_rrf_and_loocv_metrics(self) -> None:
        r_v3 = [("A.mid", 0.0, 0), ("B.mid", 0.5, 1), ("C.mid", 1.0, -1)]
        r_my = [("B.mid", 0.1, 2), ("A.mid", 0.2, 0), ("C.mid", 0.9, -1)]
        fused = rank_fuse_rrf(r_v3, r_my, RRFParam(alpha_v3=0.5, k_rrf=10, both_top_n=2, both_bonus=0.02))
        self.assertEqual({n for n, _, _ in fused[:2]}, {"A.mid", "B.mid"})

        labels = {"q1": "A.mid", "q2": "B.mid", "q3": "A.mid"}
        params = [0, 1]

        def predict_fn(q: str, p: int):
            if p == 0:
                return [("A.mid", 0.0, 0), ("B.mid", 0.5, 0), ("C.mid", 1.0, 0)]
            return [("B.mid", 0.0, 0), ("A.mid", 0.5, 0), ("C.mid", 1.0, 0)]

        t1, t3, ranks, _ = evaluate_loocv(params, labels, predict_fn)
        self.assertGreaterEqual(t1, 0.0)
        self.assertEqual(t3, 1.0)
        self.assertAlmostEqual(evaluate_mrr(ranks), sum(1.0 / r for r in ranks.values()) / len(ranks))


if __name__ == "__main__":
    unittest.main()
