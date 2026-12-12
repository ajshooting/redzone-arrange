"""Tests for the canonical template MIDI format (synthetic MIDI only)."""

from __future__ import annotations

import os
import tempfile
import unittest

import mido

from redzone_arrange.midi_spec import (
    Note,
    Override,
    Part,
    assign_roles,
    check_file,
    clean_notes,
    fold_tempo,
    monophonic,
    normalize,
    read_parts,
    read_sections,
)


def line(pitches, start, step, length=None):
    """Monophonic run of notes, one every `step` beats."""
    length = length or step
    return [Note(start + i * step, start + i * step + length, p) for i, p in enumerate(pitches)]


def song(bars=8, pickup=1, melody_hook=None):
    """Four unnamed parts in the usual layout: pickup bar of melody, then the full band."""
    body = pickup * 4
    hook = melody_hook or [72, 74, 76, 79, 76, 74, 72, 71]
    mel = line([67, 69, 71, 72], 0, 1.0) if pickup else []
    for bar in range(bars):
        mel += line(hook, body + bar * 4, 4 / len(hook))
    chord = []
    for bar in range(bars):
        for p in (60, 64, 67):
            chord.append(Note(body + bar * 4, body + bar * 4 + 4, p))
    arp = [n for bar in range(bars) for n in line([84, 88, 91, 96] * 4, body + bar * 4, 0.25)]
    bass = [n for bar in range(bars) for n in line([36, 48] * 4, body + bar * 4, 0.5)]
    return [Part("t1c0", "", 0, mel), Part("t2c1", "", 1, chord), Part("t3c2", "", 2, arp), Part("t4c3", "", 3, bass)]


def role_keys(roles):
    return {r: sorted(p.key for p in ps) for r, ps in roles.items() if ps}


class TestRoles(unittest.TestCase):
    def test_unnamed_band_layout(self):
        roles, warnings = assign_roles(song())
        self.assertEqual(role_keys(roles), {"melody": ["t1c0"], "chord": ["t2c1"], "arpeggio": ["t3c2"], "bass": ["t4c3"]})
        self.assertEqual(warnings, [])

    def test_dense_sixteenth_melody_is_not_an_arpeggio(self):
        parts = song(melody_hook=[72, 74, 76, 77, 79, 77, 76, 74, 72, 74, 76, 77, 79, 81, 79, 77])
        # 16th-note hook with a few rests: busy, but not the steady arpeggio
        parts[0].notes = [n for i, n in enumerate(parts[0].notes) if i % 5 != 3]
        roles, _ = assign_roles(parts)
        self.assertEqual([p.key for p in roles["melody"]], ["t1c0"])
        self.assertEqual([p.key for p in roles["arpeggio"]], ["t3c2"])

    def test_track_names_win(self):
        parts = song()
        names = ["Bass", "Lead", "Pad", "Arp"]  # deliberately misleading order
        for p, n in zip(parts, names):
            p.name = n
        roles, _ = assign_roles(parts)
        self.assertEqual(role_keys(roles), {"bass": ["t1c0"], "melody": ["t2c1"], "chord": ["t3c2"], "arpeggio": ["t4c3"]})

    def test_chord_split_into_voices_is_grouped(self):
        parts = song()
        chord = parts.pop(1)
        for i, pitch in enumerate((60, 64, 67)):
            parts.append(Part(f"v{i}", "", 5 + i, [Note(n.start, n.end, n.pitch) for n in chord.notes if n.pitch == pitch]))
        roles, _ = assign_roles(parts)
        self.assertEqual(sorted(p.key for p in roles["chord"]), ["v0", "v1", "v2"])

    def test_extra_melody_lines_become_sub(self):
        parts = song()
        harmony = Part("h", "Melody-High", 4, [Note(n.start, n.end, n.pitch + 4) for n in parts[0].notes if n.start >= 4])
        parts[0].name = "Melody-Main"
        roles, _ = assign_roles(parts + [harmony])
        self.assertEqual([p.key for p in roles["melody"]], ["t1c0"])
        self.assertEqual([p.key for p in roles["sub"]], ["h"])

    def test_override(self):
        roles, _ = assign_roles(song(), Override(roles={"t3c2": "ignore", "t1c0": "sub", "t2c1": "melody"}))
        self.assertNotIn("t3c2", [p.key for ps in roles.values() for p in ps])
        self.assertEqual([p.key for p in roles["melody"]], ["t2c1"])


class TestNotesAndTempo(unittest.TestCase):
    def test_fold_tempo_keeps_real_time(self):
        self.assertEqual(fold_tempo(330, 90, 250), (165, 0.5))
        self.assertEqual(fold_tempo(60, 90, 250), (120, 2.0))
        self.assertEqual(fold_tempo(165, 90, 250), (165, 1.0))

    def test_far_away_notes_are_dropped(self):
        parts = song()
        parts[1].notes.append(Note(33_554_450, 33_554_451, 64))
        res = normalize(parts, [(0.0, 165.0)], "STRAY")
        self.assertEqual(res.end_bar, 9)
        self.assertTrue(any("dropped 1 notes" in w for w in res.warnings))

    def test_hung_note_is_capped(self):
        notes = clean_notes([Note(0, 1, 60), Note(1, 4_000_000, 62)])
        self.assertEqual(notes[-1].end, 1 + 16)

    def test_name_hints_do_not_misfire(self):
        from redzone_arrange.midi_spec import _name_role
        self.assertIsNone(_name_role("Orchestral Harp"))
        self.assertIsNone(_name_role("Bassoon"))
        self.assertIsNone(_name_role("Second Zone"))
        self.assertEqual(_name_role("Arp"), "arpeggio")
        self.assertEqual(_name_role("ベース"), "bass")
        self.assertEqual(_name_role("Melody-High"), "melody")
        self.assertEqual(_name_role("main_harm"), "sub")

    def test_monophonic_keeps_top_note(self):
        kept, removed = monophonic([Note(0, 1, 60), Note(0, 1, 67), Note(0.5, 2, 62)])
        self.assertEqual([(n.start, n.end, n.pitch) for n in kept], [(0, 0.5, 67), (0.5, 2, 62)])
        self.assertEqual([n.pitch for n in removed], [60])


class TestNormalize(unittest.TestCase):
    def test_pickup_and_single_loop(self):
        res = normalize(song(), [(0.0, 165.0)], "TEST")
        self.assertEqual(res.bpm, 165.0)
        self.assertEqual(res.sections, [("technique", 1)])
        self.assertEqual(res.end_bar, 9)
        self.assertFalse(res.technique_guessed)

    def test_double_time_file_is_folded(self):
        parts = song()
        for p in parts:
            p.notes = [Note(n.start * 2, n.end * 2, n.pitch) for n in p.notes]
        res = normalize(parts, [(0.0, 330.0)], "FAST")
        self.assertEqual(res.bpm, 165.0)
        self.assertEqual(res.sections, [("technique", 1)])

    def test_lead_in_tempo_is_ignored(self):
        parts = song()
        for p in parts:
            p.notes = [Note(n.start + 4, n.end + 4, n.pitch) for n in p.notes]
        res = normalize(parts, [(0.0, 512.0), (4.0, 165.0)], "LEADIN")
        self.assertEqual(res.bpm, 165.0)
        self.assertEqual(res.sections[0], ("technique", 2))

    def test_missing_tempo_is_reported_and_can_be_set_without_moving_notes(self):
        res = normalize(song(), [], "NOTEMPO")
        self.assertEqual(res.bpm, 120.0)
        self.assertTrue(any("no tempo" in w for w in res.warnings))
        fixed = normalize(song(), [], "NOTEMPO", Override(beat_bpm=165))
        self.assertEqual(fixed.bpm, 165.0)
        self.assertEqual((fixed.sections, fixed.end_bar), (res.sections, res.end_bar))
        self.assertFalse(any("no tempo" in w for w in fixed.warnings))
        # bpm (unlike beat_bpm) keeps real time, so the same notes span fewer bars at 60 BPM
        self.assertEqual(normalize(song(), [], "NOTEMPO", Override(bpm=60)).end_bar, 5)

    def test_repeated_hook_is_found_in_a_long_song(self):
        parts = song(bars=32)
        mel = parts[0]
        # verse: a different line in every bar, repeated once (bars 1-8 and 17-24, 1-based body bars);
        # hook: bars 9-16 and 25-32. Both repeat equally often; the hook is higher.
        for bar in range(32):
            start = 4 + bar * 4
            k = bar % 8
            hook_bar = [76 + k + h for h in (3, 1, 0, -2, 0, 1, 3, 8)]
            verse_bar = [60 + k + h % 3 for h in range(8)]
            notes = line(hook_bar if (bar // 8) % 2 else verse_bar, start, 0.5)
            mel.notes = [n for n in mel.notes if not start <= n.start < start + 4] + notes
        res = normalize(parts, [(0.0, 165.0)], "LONG")
        tech = dict((n, b) for n, b in res.sections)["technique"]
        self.assertEqual(tech, 9)
        self.assertTrue(res.technique_guessed)
        self.assertEqual([b for _, b in res.sections], [1, 9, 17, 25])


class TestFiles(unittest.TestCase):
    def test_round_trip_passes_check(self):
        res = normalize(song(), [(0.0, 165.0)], "ROUND")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.mid")
            res.midi.save(path)
            self.assertEqual([i for i in check_file(path) if i[0] == "error"], [])
            parts, tempos, _ = read_parts(path)
            self.assertEqual(sorted(p.name for p in parts), ["arpeggio", "bass", "chord", "melody"])
            self.assertEqual(len(tempos), 1)
            self.assertAlmostEqual(tempos[0][1], 165.0, places=2)
            sections = read_sections(path)
            self.assertEqual(sections[0][0], "technique")
            self.assertAlmostEqual(sections[0][1], 4 * 60 / 165, places=4)
            self.assertAlmostEqual(sections[0][2], 36 * 60 / 165, places=4)

    def test_japanese_track_names(self):
        mf = mido.MidiFile(type=1, ticks_per_beat=480)
        mf.tracks.append(mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(165))]))
        for name, pitch in (("主旋律", 72), ("ベース", 36)):
            raw = name.encode("cp932").decode("latin-1")  # how Shift_JIS files arrive through mido
            mf.tracks.append(mido.MidiTrack([mido.MetaMessage("track_name", name=raw),
                                             mido.Message("note_on", note=pitch, velocity=90),
                                             mido.Message("note_off", note=pitch, time=480)]))
        with tempfile.TemporaryDirectory() as d:
            src, out = os.path.join(d, "sjis.mid"), os.path.join(d, "out.mid")
            mf.save(src)
            parts, tempos, _ = read_parts(src)
            self.assertEqual(sorted(p.name for p in parts), ["ベース", "主旋律"])
            res = normalize(parts, tempos, "テスト ZONE")
            self.assertEqual(res.roles["melody"][0].split(" ")[0], "t1c0")
            res.midi.save(out)
            title = next(m.name for m in mido.MidiFile(out).tracks[0] if m.type == "track_name")
            self.assertEqual(title.encode("latin-1").decode("utf-8"), "テスト ZONE")

    def test_malformed_file_is_repaired(self):
        # Track length 2 bytes short and a dangling "note on" status before the second note:
        # strict readers fail although every note is intact.
        events = bytes.fromhex("00903c64" "8360803c00" "0090" "00903e64" "8360803e00" "00ff2f00")
        data = (b"MThd" + bytes.fromhex("00000006" "0001" "0001" "01e0")
                + b"MTrk" + (len(events) - 2).to_bytes(4, "big") + events)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "broken.mid")
            with open(path, "wb") as f:
                f.write(data)
            with self.assertRaises((EOFError, OSError)):
                mido.MidiFile(path)
            parts, tempos, _ = read_parts(path)
        self.assertEqual(tempos, [])
        self.assertEqual([(n.start, n.end, n.pitch) for n in parts[0].notes], [(0.0, 1.0, 60), (1.0, 2.0, 62)])

    def test_check_flags_raw_file(self):
        mf = mido.MidiFile(type=1, ticks_per_beat=480)
        t = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120)),
                            mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(165), time=480)])
        n = mido.MidiTrack([mido.MetaMessage("track_name", name="Piano"),
                            mido.Message("note_on", note=60, velocity=90), mido.Message("note_on", note=64, velocity=80),
                            mido.Message("note_off", note=60, time=480), mido.Message("note_off", note=64)])
        mf.tracks += [t, n]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "raw.mid")
            mf.save(path)
            errors = " | ".join(m for lvl, m in check_file(path) if lvl == "error")
        for needle in ("one tempo", "not a role", "no melody", "technique"):
            self.assertIn(needle, errors)


if __name__ == "__main__":
    unittest.main()
