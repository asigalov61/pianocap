"""Produce the original 36-bar solo piano example used in the tests."""

from pathlib import Path
from random import Random

import MIDI


def demo_score():
    rng = Random(31)
    ppq = 480
    conductor = [["time_signature", 0, 4, 2, 24, 8], ["key_signature", 0, -1, 1]]
    lower, upper = [], []
    controls = []
    patches = [["patch_change", 0, 0, 0]]
    # D minor. Opening statements, wider central figuration, return and coda.
    materials = {
        "Dm": ([38, 45, 50, 53], [77, 76, 74, 69, 72]),
        "Bb": ([34, 41, 46, 50], [74, 72, 70, 69, 65]),
        "Gm": ([31, 38, 43, 46], [70, 69, 67, 74, 70]),
        "A7": ([33, 40, 43, 49], [73, 74, 76, 79, 73]),
        "F": ([29, 36, 41, 45], [69, 72, 77, 76, 72]),
        "C": ([36, 43, 48, 52], [76, 74, 72, 67, 64]),
        "A": ([33, 40, 45, 49], [76, 73, 69, 76, 73]),
        "D": ([26, 38, 45, 50], [78, 81, 86]),
    }
    phrase = ["Dm", "Bb", "Gm", "A7", "Dm", "F", "A", "Dm"]
    changes = (
        phrase * 2
        + ["Gm", "C", "F", "Bb", "Gm", "Dm", "A7", "A"]
        + phrase
        + ["Gm", "A7", "Dm", "D"]
    )
    bpm = [
        72,
        74,
        76,
        76,
        74,
        75,
        69,
        64,
        72,
        73,
        75,
        77,
        80,
        82,
        79,
        70,
        78,
        80,
        82,
        84,
        86,
        88,
        82,
        67,
        74,
        76,
        78,
        80,
        79,
        75,
        71,
        64,
        63,
        60,
        55,
        47,
    ]

    def play(part, t, d, p, v):
        part.append(
            ["note", int(t), int(d), 0, p, min(121, max(15, round(v) + rng.randint(-3, 3)))]
        )

    for bar, name in enumerate(changes):
        t = bar * 4 * ppq
        conductor.append(["set_tempo", t, round(60_000_000 / bpm[bar])])
        bottom, melody = materials[name]
        intensity = (
            [
                48,
                52,
                56,
                64,
                61,
                66,
                59,
                48,
                54,
                57,
                60,
                68,
                65,
                72,
                77,
                63,
                68,
                72,
                76,
                82,
                87,
                94,
                98,
                85,
                72,
                69,
                67,
                65,
                64,
                58,
                53,
                49,
                47,
                54,
                45,
                36,
            ]
        )[bar]
        if bar in (0, 8, 31):
            controls.append(["control_change", t, 0, 67, 110 if bar != 8 else 0])
        controls.append(["control_change", t + 18, 0, 64, 108])
        controls.append(["control_change", t + (3800 if bar == 35 else 1850), 0, 64, 0])
        if bar == 35:
            for i, p in enumerate(bottom + melody):
                play(
                    lower if i < 4 else upper,
                    t + i * 3,
                    3350 - i * 4,
                    p,
                    intensity + (6 if i == 6 else 0),
                )
            continue
        if bar < 8 or bar >= 32:
            for j, p in enumerate(bottom):
                play(lower, t + 2 * j, 1640 - 12 * j, p, intensity - 9)
        else:
            subdivision = 120 if 16 <= bar < 24 else 240
            steps = [0, 1, 2, 3, 2, 1, 2, 3] if subdivision == 240 else [0, 1, 2, 3, 4, 3, 2, 1] * 2
            for j, ix in enumerate(steps):
                p = (bottom + [bottom[1] + 12])[ix]
                play(
                    lower,
                    t + j * subdivision + rng.randint(0, 6),
                    int(subdivision * 0.9),
                    p,
                    intensity - 13 + (5 if j % 4 == 0 else 0),
                )
            if bar >= 24:
                play(
                    lower,
                    t + 3,
                    420,
                    int(bottom[0] - 12 if bottom[0] >= 33 else bottom[1] + 12),
                    intensity - 8,
                )
        offsets = [0, 720, 960, 1440, 1680]
        if bar in (7, 15, 23, 31, 34):
            offsets = [0, 720, 960]
        for j, offset in enumerate(offsets):
            at = t + offset + rng.randint(1, 7)
            pitch = melody[j] + (12 if 16 <= bar < 24 else 0)
            length = (
                offsets[j + 1] if j + 1 < len(offsets) else (1640 if len(offsets) == 3 else 1920)
            ) - offset
            vel = intensity + [11, 2, 8, 1, 6][j]
            play(upper, at, length - 14, pitch, vel)
            if 16 <= bar < 24 or (24 <= bar < 32 and j in (0, 2)):
                play(upper, at + 4, length - 20, pitch - 12, vel - 7)
    return [ppq, conductor, sorted(patches + lower + controls, key=lambda e: e[1]), upper]


if __name__ == "__main__":
    out = Path(__file__).parent / "example.mid"
    out.write_bytes(MIDI.score2midi(demo_score()))
    print(out)
