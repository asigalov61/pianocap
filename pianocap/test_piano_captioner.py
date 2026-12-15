"""Regression checks for MIDI decoding, musical estimates and natural-language output."""

import copy
import io
import itertools
import json
import random
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import MIDI
import pianocap as pc
from make_example import demo_score


def note(t, p=60, length=240, v=75, ch=0):
    return ["note", t, length, ch, p, v]


def cc(t, v, ch=0, num=64):
    return ["control_change", t, ch, num, v]


def block(t, pitches, length=420):
    return [note(t, p, length) for p in pitches]


def smf(*events):
    return MIDI.score2midi([480, list(events)])


class DecodingTests(unittest.TestCase):
    def test_tempo_crossing_tracks(self):
        data = MIDI.score2midi(
            [
                480,
                [["set_tempo", 0, 500000], ["set_tempo", 480, 1000000], ["set_tempo", 960, 250000]],
                [note(0, 60, 1440)],
            ]
        )
        f = pc.analyze_piano(data, detail=True)
        self.assertEqual(f["timing"]["key_span_seconds"], 1.75)
        self.assertEqual(f["timing"]["tempo_changes"], 2)
        self.assertEqual(f["attacks"][0]["notes"][0]["release"], 1.75)

    def test_pickup_and_meter(self):
        data = smf(
            ["time_signature", 0, 6, 3, 36, 8], ["key_signature", 0, -3, 0], note(480, 63, 1440)
        )
        f = pc.analyze_piano(io.BytesIO(data))
        t = f["timing"]
        self.assertEqual(t["first_attack_file_seconds"], 0.5)
        self.assertEqual(t["meter_at_start"], "6/8")
        self.assertEqual(t["constant_meter_bar_equivalents"], 1)
        self.assertEqual(t["signature_at_start"], "E♭ major")
        self.assertEqual(f["register"]["low"], "E♭4")

    def test_no_signature_or_tempo(self):
        caption, f = pc.describe_piano(smf(*[note(i * 480, 60 + i) for i in range(10)]))
        self.assertTrue(f["timing"]["tempo_default_at_start"])
        self.assertIsNone(f["timing"]["meter_at_start"])
        self.assertNotIn("120", caption)
        self.assertNotIn("4/4", caption)
        self.assertEqual(f["timing"]["key_span_seconds"], 4.75)

    def test_changing_meter_key_and_tempo(self):
        track = [
            ["time_signature", 0, 4, 2, 24, 8],
            ["key_signature", 0, 0, 0],
            ["time_signature", 1920, 3, 2, 24, 8],
            ["key_signature", 1920, 1, 0],
            ["set_tempo", 1920, 750000],
        ]
        f = pc.analyze_piano([480, track, [note(i * 480) for i in range(9)]])
        self.assertIsNone(f["timing"]["constant_meter_bar_equivalents"])
        self.assertEqual(f["timing"]["meter_map"][-1]["at"], 2.0)
        self.assertEqual(f["timing"]["last_quarter_bpm"], 80)
        self.assertEqual(f["timing"]["key_signature_map"][-1]["signature"], "G major")

    def test_filters_and_selection(self):
        data = MIDI.score2midi(
            [480, [["set_tempo", 0, 1000000]], [note(0), note(480, 44, ch=9)], [note(0, 65, ch=2)]]
        )
        self.assertEqual(pc.analyze_piano(data)["source"]["notes"], 2)
        self.assertEqual(pc.analyze_piano(data, exclude_drums=False)["source"]["notes"], 3)
        f = pc.analyze_piano(data, channels={2}, tracks={3})
        self.assertEqual(f["register"]["low"], "F4")
        self.assertEqual(f["timing"]["key_span_seconds"], 0.5)
        with self.assertRaises(ValueError):
            pc.analyze_piano(data, channels=[9])

    def test_invalid_inputs(self):
        for source in (
            b"",
            b"abc",
            [480, []],
            [480, [note(0, length=0)]],
            [480, [["note_on", 0, 0, 64, 90]]],
            smf(note(0))[:-2],
        ):
            with self.assertRaises(ValueError):
                pc.analyze_piano(source)
        for typ, div in ((2, 480), (1, 0xE728)):
            with self.assertRaises(ValueError):
                pc.analyze_piano(struct.pack(">4sIHHH", b"MThd", 6, typ, 1, div))
        for kw in ({"tracks": [0]}, {"channels": [16]}, {"onset_ms": -1}, {"pedal_threshold": 0}):
            with self.assertRaises(ValueError):
                pc.analyze_piano(smf(note(0)), **kw)

    def test_program_warnings_and_zero_length(self):
        f = pc.analyze_piano(
            [480, [["patch_change", 0, 0, 40], note(0), note(90, 119), note(230, 48, 0)]]
        )
        self.assertEqual(len(f["source"]["warnings"]), 3)
        self.assertEqual(f["source"]["notes"], 2)


class PerformanceTests(unittest.TestCase):
    def test_pedal_restrike_and_channel(self):
        score = [480, [cc(0, 127), cc(1440, 0)], [note(0), note(0, 65, ch=1), note(480)]]
        f = pc.analyze_piano(score, detail=True)
        self.assertEqual(f["timing"]["sounding_span_seconds"], 1.5)
        n = f["attacks"][0]["notes"]
        self.assertEqual(n[0]["sustain_end"], 0.5)
        self.assertEqual(n[1]["sustain_end"], 0.25)
        self.assertEqual(f["pedals"]["sustain"]["extended_notes"], 2)
        self.assertEqual(f["texture"]["with_sustain"]["peak"], 2)

    def test_threshold_and_reset(self):
        s = [480, [cc(0, 60), note(0), cc(480, 0, num=121), cc(960, 0)]]
        self.assertEqual(pc.analyze_piano(s)["timing"]["sounding_span_seconds"], 0.25)
        self.assertEqual(
            pc.analyze_piano(s, pedal_threshold=50)["timing"]["sounding_span_seconds"], 0.5
        )

    def test_pedal_at_file_end(self):
        s = [480, [cc(0, 127), note(0), ["end_track", 960]]]
        f = pc.analyze_piano(s)
        self.assertEqual(f["timing"]["sounding_span_seconds"], 1)
        self.assertTrue(f["source"]["warnings"])

    def test_grouping(self):
        s = [1000, [note(0), note(50, 64), note(100, 67)]]
        f = pc.analyze_piano(s)
        self.assertEqual(f["rhythm"]["attack_groups"], 2)
        self.assertEqual(f["texture"]["physical_keys"]["peak"], 3)
        self.assertEqual(pc.analyze_piano(s, onset_ms=0)["rhythm"]["attack_groups"], 3)
        self.assertEqual(pc.analyze_piano([480, [note(0), note(10)]])["rhythm"]["attack_groups"], 2)

    def test_chord_and_held_upper(self):
        s = [
            480,
            block(0, [48, 52, 55])
            + [note(0, 72, 1920), note(480, 50), note(960, 55), note(1440, 57)],
        ]
        f = pc.analyze_piano(s)
        self.assertEqual(f["opening"]["chord"]["symbol"], "C")
        self.assertEqual(f["texture"]["held_upper"]["example"]["intervening_groups"], 3)
        self.assertEqual(f["lines"]["upper"]["events"], 1)

    def test_hold_query_against_bruteforce(self):
        rng = random.Random(776)
        for count in (3, 7, 8, 31, 32, 65, 208):
            ns = [
                pc._Note(
                    i,
                    i + 1,
                    0,
                    rng.randint(30, 90),
                    70,
                    1,
                    t=i * 0.1,
                    end=i * 0.1 + rng.uniform(0.01, 5),
                )
                for i in range(count)
            ]
            gs = pc._attacks(ns, 30)
            for upper in (True, False):
                examples = []
                for i, n in enumerate(ns):
                    k = 0
                    for m in ns[i + 1 :]:
                        if m.t >= n.end or (m.p >= n.p if upper else m.p <= n.p):
                            break
                        k += 1
                    if k >= 2:
                        examples.append(k)
                data = pc._over_held(gs, pc._Spelling(None), upper)
                self.assertEqual(data["instances"], len(examples))
                if examples:
                    self.assertEqual(data["example"]["intervening_groups"], max(examples))

    def test_progression_and_inversion(self):
        triads = [[48, 52, 55], [50, 53, 57], [43, 47, 50, 53], [48, 52, 55]] * 3
        s = [480, [n for i, ps in enumerate(triads) for n in block(i * 480, ps)]]
        f = pc.analyze_piano(s)
        self.assertEqual(f["harmony"]["dominant_resolutions"]["G7–C"], 3)
        self.assertIn("Dm–G7–C", f["harmony"]["recurring_three_chord_patterns"])
        self.assertEqual(
            pc.analyze_piano([480, block(0, [52, 55, 60])])["opening"]["chord"]["voicing"], "C/E"
        )

    def test_returning_motif(self):
        pattern = [60, 62, 64, 65, 67, 65, 62, 60, 59]
        s = [480, [note(i * 240, p, 195) for i, p in enumerate(pattern + [p + 7 for p in pattern])]]
        f = pc.analyze_piano(s)
        self.assertEqual(f["lines"]["returning_figure"]["transposition_semitones"], 7)
        self.assertEqual(f["rhythm"]["quarter_based_spacing_counts"], {"eighth": 17})

    def test_minor_leading_tone(self):
        sequence = [54, 57, 61, 66, 65, 66, 69, 68, 66] * 3
        f = pc.analyze_piano(
            [480, [["key_signature", 0, 3, 1]] + [note(i * 480, p) for i, p in enumerate(sequence)]]
        )
        self.assertEqual(f["tonality"]["estimated_key"], "F♯ minor")
        self.assertEqual(f["tonality"]["raised_seventh"], "E♯")
        self.assertEqual(f["tonality"]["raised_seventh_count"], 3)
        self.assertFalse(f["ending"]["possible_picardy_third"])

    def test_example(self):
        caption, f = pc.describe_piano(MIDI.score2midi(demo_score()))
        self.assertEqual(f["tonality"]["estimated_key"], "D minor")
        self.assertTrue(f["ending"]["possible_picardy_third"])
        self.assertIn("F♯5", f["ending"]["held_keys"])
        self.assertIn("Picardy third", caption)
        self.assertIn("crescendo", caption)
        self.assertTrue(470 <= len(caption.split()) <= 640)
        self.assertGreater(len(caption.split("\n\n")), 5)


class RenderingTests(unittest.TestCase):
    def test_determinism(self):
        s = demo_score()
        original = copy.deepcopy(s)
        state = random.getstate()
        a, f = pc.describe_piano(s)
        self.assertEqual(s, original)
        self.assertEqual(a, pc.render_caption(json.loads(json.dumps(f, allow_nan=False))))
        b, g = pc.describe_piano(s, deterministic=False, seed=42)
        self.assertEqual(f, g)
        self.assertEqual(b, pc.render_caption(f, deterministic=False, seed=42))
        self.assertNotEqual(a, b)
        self.assertEqual(state, random.getstate())
        self.assertEqual(
            len({pc.render_caption(f, deterministic=False, seed=i) for i in range(20)}), 20
        )

    def test_one_note(self):
        caption, f = pc.describe_piano(smf(note(0)))
        self.assertIn("C4", caption)
        self.assertIsNone(f["tonality"]["estimated_key"])
        self.assertIsNone(f["opening"]["chord"])
        self.assertLess(len(caption.split()), 50)

    def test_cli(self):
        with TemporaryDirectory() as root:
            source = Path(root) / "piano.mid"
            text = Path(root) / "caption.txt"
            info = Path(root) / "features.json"
            source.write_bytes(MIDI.score2midi(demo_score()))
            pc.main(
                [str(source), "--seed", "8", "--out", str(text), "--json", str(info), "--detail"]
            )
            data = json.loads(info.read_text(encoding="utf8"))
            self.assertEqual(len(data["attacks"]), data["rhythm"]["attack_groups"])
            self.assertEqual(
                text.read_text(encoding="utf8").strip(),
                pc.render_caption(data, deterministic=False, seed=8),
            )

    def test_fuzz(self):
        rng = random.Random(53)
        for _ in range(80):
            track = []
            t = 0
            for _ in range(rng.randint(1, 100)):
                track.append(note(t, rng.randrange(128), rng.randint(1, 1400), rng.randint(1, 127)))
                if rng.random() < 0.1:
                    track.append(cc(t, rng.randrange(128)))
                t += rng.choice([0, 6, 60, 120, 430, 800])
            cap, f = pc.describe_piano([480, track], deterministic=False, seed=54)
            json.dumps(f, allow_nan=False)
            self.assertTrue(cap.endswith("."))
            for token in ("None", "nan%", "{}", "  ", ".."):
                self.assertNotIn(token, cap)


class LiteraryTests(unittest.TestCase):
    def test_modes_and_numbers(self):
        score = demo_score()
        tech, f = pc.describe_piano(score)
        literary, g = pc.describe_piano(score, mode="literary")
        self.assertEqual(f, g)
        self.assertNotEqual(tech, literary)
        self.assertEqual(literary, pc.render_caption(f, mode="literal"))
        self.assertEqual(literary, pc.render_caption(json.loads(json.dumps(f)), mode="literary"))
        self.assertNotRegex(
            literary.lower(), r"\d|%|bpm|velocity|midi|timestamp|controller|percentile"
        )
        self.assertTrue(450 <= len(literary.split()) <= 620)
        self.assertIn("Picardy third", literary)
        self.assertTrue(
            literary.index("opening chord")
            < literary.index("urgency")
            < literary.index("returns at the same pitch")
            < literary.index("Picardy third")
        )
        self.assertIn("wistful", literary)
        self.assertIn("songlike", literary)
        self.assertIn("soft pedal", literary)
        self.assertIn("five octaves", literary)

    def test_chronology_and_evidence(self):
        f = pc.analyze_piano(demo_score())
        passages = f["character"]["passages"]
        self.assertEqual(passages[0]["first_group"], 0)
        self.assertEqual(passages[-1]["past_last_group"], f["rhythm"]["attack_groups"])
        for a, b in itertools.pairwise(passages):
            self.assertEqual(a["end"], b["start"])
            self.assertEqual(a["past_last_group"], b["first_group"])
        self.assertEqual(sum(p["note_count"] for p in passages), f["source"]["notes"])
        self.assertTrue(all(p["cues"] for p in passages))
        self.assertEqual(f["character"]["closing_color"], "brightening to a major tonic")
        self.assertGreater(passages[0]["soft_pedal_pct"], passages[2]["soft_pedal_pct"])
        self.assertEqual(f["character"]["emotional_arc"][2], "urgent")

    def test_literary_randomness(self):
        f = pc.analyze_piano(demo_score())

        def draw(i):
            return pc.render_caption(f, mode="literary", deterministic=False, seed=i)

        self.assertEqual(draw(9), draw(9))
        self.assertEqual(len({draw(i) for i in range(30)}), 30)
        with self.assertRaises(ValueError):
            pc.render_caption(f, mode="missing")

    def test_triple_meter_alone_is_insufficient(self):
        header = [["time_signature", 0, 3, 2, 24, 8]]
        waltz = header.copy()
        plain = header.copy()
        for i in range(16):
            start = 1440 * i
            waltz.extend(
                [
                    note(start, 36),
                    *block(start + 480, [60, 64, 67]),
                    *block(start + 960, [60, 64, 67]),
                ]
            )
            plain.extend(note(start + 480 * j, 60 + 2 * j) for j in range(3))
        a, x = pc.describe_piano([480, waltz], mode="literary")
        b, y = pc.describe_piano([480, plain], mode="literary")
        self.assertIn("waltz-like", x["character"]["styles"])
        self.assertIn("waltz", a)
        self.assertNotIn("waltz", b)
        self.assertNotIn("waltz-like", y["character"]["styles"])

    def test_sparse_and_older_analyses(self):
        cap, f = pc.describe_piano([480, [note(0, 61)]], mode="literary")
        self.assertNotRegex(cap, r"\d|MIDI|velocity|crescendo|melody")
        self.assertEqual(f["character"]["emotional_arc"], [])
        f = pc.analyze_piano(demo_score())
        del f["character"]
        self.assertNotRegex(pc.render_caption(f, mode="literary"), r"\d|MIDI|velocity")
        self.assertIn("Picardy third", pc.render_caption(f, mode="literary"))

    def test_direction_changes_with_music(self):
        def score(vs):
            return [480, [note(i * 240, 60 + (i % 5), 200, v) for i, v in enumerate(vs)]]

        rise = pc.analyze_piano(score(range(20, 120)))
        fall = pc.analyze_piano(score(range(119, 19, -1)))
        self.assertGreater(
            rise["character"]["passages"][-1]["mean_velocity"],
            rise["character"]["passages"][0]["mean_velocity"],
        )
        self.assertNotEqual(rise["character"]["emotional_arc"], fall["character"]["emotional_arc"])

    def test_cli_literary(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.mid"
            path.write_bytes(MIDI.score2midi(demo_score()))
            out = Path(tmp) / "sample.txt"
            pc.main([str(path), "--mode", "literal", "--out", str(out), "--seed", "3"])
            expected, _ = pc.describe_piano(path, mode="literary", deterministic=False, seed=3)
            self.assertEqual(out.read_text(encoding="utf8").strip(), expected)


class VariationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = pc.analyze_piano(demo_score())

    def test_single_sharp_opening(self):
        short = [480, [note(0, 61)]]
        long = [480, [note(i * 240, p) for i, p in enumerate([61, 63, 65, 66, 68, 70, 72])]]
        for score in (short, long):
            f = pc.analyze_piano(score)
            caps = pc.render_variants(f, 6, seed=98, soft_shuffle=True)
            self.assertGreaterEqual(len(set(caps)), 4)
            for text in caps:
                self.assertIn("C sharp", text)
                self.assertNotIn("C sharp alone", text)
                self.assertNotRegex(text, r"\d|  |MIDI|velocity")
        self.assertEqual(
            pc.describe_piano(long, mode="literary")[0].split(".")[0],
            "A single C sharp opens the piece",
        )

    def test_order_keeps_text_and_boundaries(self):
        for mode in ("literary", "technical"):
            for seed in range(10):
                kw = {"mode": mode, "seed": seed, "deterministic": False}
                base = pc.render_caption(self.f, **kw)
                shuffled = pc.render_caption(self.f, soft_shuffle=1.0, **kw)
                self.assertNotEqual(base, shuffled)
                self.assertEqual(shuffled, pc.render_caption(self.f, soft_shuffle=1.0, **kw))
                self.assertEqual(sorted(pc._sentences(base)), sorted(pc._sentences(shuffled)))
                self.assertEqual(base.split("\n\n")[-1], shuffled.split("\n\n")[-1])
                self.assertEqual(pc._sentences(base)[0], pc._sentences(shuffled)[0])
                if mode == "literary":
                    left = base.split("\n\n")
                    right = shuffled.split("\n\n")
                    if len(left) == 8:
                        self.assertEqual(left[1], right[2])
                        self.assertEqual(
                            sorted(pc._sentences(left[2])), sorted(pc._sentences(right[1]))
                        )
                        for a, b in zip(left[3:], right[3:], strict=True):
                            self.assertEqual(sorted(pc._sentences(a)), sorted(pc._sentences(b)))

    def test_batch(self):
        state = random.getstate()
        before = copy.deepcopy(self.f)
        kw = {"seed": "fixed", "soft_shuffle": True}
        captions = pc.render_variants(self.f, 5, **kw)
        self.assertEqual(captions[:3], pc.render_variants(self.f, 3, **kw))
        self.assertEqual(self.f, before)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(len(set(captions)), 5)
        for a, b in itertools.pairwise(captions):
            self.assertLess(len(set(pc._sentences(a)) & set(pc._sentences(b))), 6)

    def test_order_variation_is_optional(self):
        for mode in ("literary", "technical"):
            self.assertEqual(
                pc.render_caption(self.f, mode=mode),
                pc.render_caption(self.f, mode=mode, soft_shuffle=False),
            )
            self.assertEqual(
                pc.render_caption(self.f, mode=mode, soft_shuffle=True),
                pc.render_caption(self.f, mode=mode, soft_shuffle=True, seed=514),
            )

    def test_non_deterministic_sentence_diversity(self):
        for mode, limit in (("literary", 0.32), ("technical", 0.43)):
            variants = [
                pc.render_caption(self.f, mode=mode, seed=i, deterministic=False) for i in range(18)
            ]
            sets = [set(pc._sentences(s)) for s in variants]
            self.assertFalse(set.intersection(*sets))
            shares = [len(a & b) / min(len(a), len(b)) for a, b in itertools.combinations(sets, 2)]
            self.assertLess(sum(shares) / len(shares), limit)

    def test_options(self):
        for key, value in [
            ("count", 0),
            ("candidates", 0),
            ("count", True),
            ("soft_shuffle", 1.1),
            ("soft_shuffle", -1),
            ("soft_shuffle", "yes"),
            ("soft_shuffle", float("nan")),
            ("mode", "other"),
        ]:
            with self.assertRaises(ValueError):
                pc.render_variants(self.f, **{key: value})

    def test_cli_shuffle(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "test.mid"
            path.write_bytes(MIDI.score2midi(demo_score()))
            out = Path(root) / "text.txt"
            pc.main(
                [
                    str(path),
                    "--mode",
                    "literary",
                    "--soft-shuffle",
                    "--seed",
                    "55",
                    "--out",
                    str(out),
                ]
            )
            self.assertEqual(
                out.read_text(encoding="utf-8").strip(),
                pc.describe_piano(
                    path, mode="literary", deterministic=False, seed=55, soft_shuffle=True
                )[0],
            )


if __name__ == "__main__":
    unittest.main()
