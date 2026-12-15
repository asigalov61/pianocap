"""
pianocap
--------

Evidence-based captions for expressive solo piano MIDI, Python 3.10+.

Install
-------

Put Peter J. Billam's MIDI.py on the import path. No model or network required.
    from pianocap import describe_piano, analyze_piano, render_caption, render_variants
    caption, features = describe_piano("performance.mid")
    another = render_caption(features, mode="literary", deterministic=False, soft_shuffle=True)
    captions = render_variants(features, count=5, seed=42, soft_shuffle=True)
    
Note
----
    
Times in the public dictionary are in seconds from the first selected attack,
except tick positions and 'first_attack_file_seconds'. MIDI channels are 0-based.

License
-------

Apache 2.0

Attribution
-----------

Project Los Angeles
Tegridy Code 2026
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import random
import re
import struct
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import groupby, pairwise
from pathlib import Path
from statistics import fmean, median

__version__ = "1.2.0"


def _read_score(source):
    if isinstance(source, (tuple, list)):
        return source, None
    if isinstance(source, (str, Path)) or hasattr(source, "__fspath__"):
        raw = Path(source).read_bytes()
    elif hasattr(source, "read"):
        raw = source.read()
    else:
        raw = source
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise TypeError("Pass a MIDI path, bytes, binary stream or MIDI.py score.")
    raw = bytes(raw)
    if len(raw) < 14 or raw[:4] != b"MThd":
        raise ValueError("Expected a Standard MIDI File with an MThd header.")
    size, fmt, tracks, ppq = struct.unpack_from(">IHHH", raw, 4)
    if size != 6 or not tracks or (fmt == 0 and tracks != 1):
        raise ValueError("Invalid MIDI file header.")
    if fmt not in (0, 1):
        raise ValueError("Only synchronous Standard MIDI File formats 0 and 1 are supported.")
    if not 0 < ppq < 32768:
        raise ValueError("Expected ticks per quarter note. SMPTE divisions are unsupported.")
    try:
        import MIDI
    except ImportError as exc:
        raise ImportError("Place Peter Billam's MIDI.py next to pianocap.py.") from exc
    if not callable(getattr(MIDI, "midi2score", None)):
        raise TypeError("Expected Peter Billam's MIDI.py with midi2score().")
    try:
        score = MIDI.midi2score(raw)
    except (IndexError, ValueError, struct.error) as exc:
        raise ValueError("MIDI.py could not decode this file.") from exc
    if len(score) - 1 != tracks:
        raise ValueError("Incomplete MIDI file or mismatched track count.")
    return score, fmt


def _pct(x, y):
    return round(100 * x / y, 2) if y else 0.0


def _quantile(xs, p):
    if not xs:
        return None
    k = p * (len(xs) - 1)
    i = int(k)
    return xs[i] + (xs[min(i + 1, len(xs) - 1)] - xs[i]) * (k - i)


def _stats(values, digits=3):
    xs = sorted(values)
    if not xs:
        return {}
    return {
        k: round(v, digits)
        for k, v in (
            ("min", xs[0]),
            ("p10", _quantile(xs, 0.1)),
            ("median", median(xs)),
            ("mean", fmean(xs)),
            ("p90", _quantile(xs, 0.9)),
            ("max", xs[-1]),
        )
    }


def _top(counter, n=6):
    return dict(counter.most_common(n))


def _thin(events):
    """Deduplicate state changes. At the same tick, last event wins."""
    result = {}
    for tick, value in sorted(dict(events).items()):
        if not result or value != result[next(reversed(result))]:
            result[tick] = value
    return result


class _Clock:
    def __init__(self, ppq, tempo):
        self.ppq = ppq
        states = _thin([(0, 500000), *tempo.items()])
        self.ticks = list(states)
        self.values = list(states.values())
        self.seconds = [0.0]
        for i, (a, b) in enumerate(pairwise(self.ticks)):
            self.seconds.append(self.seconds[-1] + (b - a) * self.values[i] / ppq / 1e6)

    def __call__(self, t):
        i = bisect_right(self.ticks, t) - 1
        return self.seconds[i] + (t - self.ticks[i]) * self.values[i] / self.ppq / 1e6


@dataclass(slots=True)
class _Note:
    tick: int
    off: int
    ch: int
    p: int
    v: int
    track: int
    t: float = 0.0
    end: float = 0.0
    sound: float = 0.0


@dataclass(slots=True)
class _Attack:
    t: float
    tick: int
    notes: list
    pitches: list
    high: _Note
    low: _Note


def _extract(score, fmt, channels, tracks, exclude_drums):
    if len(score) < 2 or not isinstance(score[0], int) or not 0 < score[0] < 32768:
        raise ValueError("Expected MIDI.py score [ticks_per_quarter, track1, ...].")
    ppq = score[0]
    keep = None if channels is None else set(channels)
    parts = None if tracks is None else set(tracks)
    if keep is not None and not keep <= set(range(16)):
        raise ValueError("Channels must be in 0..15.")
    if parts is not None and not parts <= set(range(1, len(score))):
        raise ValueError("Track numbers start at 1 and include the conductor track.")
    notes = []
    tempi, meters, keys = [], [], []
    controls = defaultdict(list)
    programs = defaultdict(list)
    warnings = []
    skipped = Counter()
    file_end = 0
    for track, events in enumerate(score[1:], 1):
        for e in events:
            kind, t = e[:2]
            if t < 0:
                raise ValueError("Negative absolute event time.")
            file_end = max(file_end, t)
            if kind == "note":
                _, _, dur, ch, p, v = e
                file_end = max(file_end, t + dur)
                if parts is not None and track not in parts:
                    skipped["other tracks"] += 1
                elif keep is not None and ch not in keep:
                    skipped["other channels"] += 1
                elif exclude_drums and ch == 9:
                    skipped["GM drums"] += 1
                elif dur <= 0 or not (0 <= ch < 16 and 0 <= p < 128 and 0 < v < 128):
                    skipped["invalid or zero length"] += 1
                else:
                    notes.append(_Note(t, t + dur, ch, p, v, track))
            elif kind in ("note_on", "note_off"):
                raise ValueError("Pass an absolute-time score, not a delta-time opus.")
            elif kind == "set_tempo" and e[2] > 0:
                tempi.append((t, e[2]))
            elif kind == "time_signature" and e[2] > 0 and 0 <= e[3] <= 8:
                meters.append((t, (e[2], 2 ** e[3])))
            elif kind == "key_signature" and -7 <= e[2] <= 7 and e[3] in (0, 1):
                keys.append((t, (e[2], e[3])))
            elif kind == "control_change":
                controls[e[2]].append((t, e[3], e[4]))
            elif kind == "patch_change":
                programs[e[2]].append((t, e[3]))
    if not notes:
        raise ValueError("No positive-duration pitched notes remain after selection.")
    notes.sort(key=lambda n: (n.tick, n.p, n.ch, n.track))
    used = sorted({n.ch for n in notes})
    patches = {str(ch): sorted({p for _, p in programs[ch]}) for ch in used}
    if any(p > 5 for ps in patches.values() for p in ps):
        warnings.append(
            "Selected channels include programs outside GM pianos 0–5. Check the solo-piano assumption."
        )
    if any(n.p < 21 or n.p > 108 for n in notes):
        warnings.append("Notes extend outside the standard 88-key compass.")
    if skipped["invalid or zero length"]:
        warnings.append("Ignored invalid or zero-length notes.")
    if len({t for t, _ in tempi}) != len(set(tempi)):
        warnings.append("Conflicting tempos at the same tick. Last in track order used.")
    info = {
        "smf_format": fmt,
        "ticks_per_quarter": ppq,
        "track_count": len(score) - 1,
        "selected_note_tracks": sorted({n.track for n in notes}),
        "channels": used,
        "programs_by_channel": patches,
        "notes": len(notes),
        "discarded": dict(skipped),
        "warnings": warnings,
    }
    tempo = _thin(tempi)
    clock = _Clock(ppq, tempo)
    start = clock(notes[0].tick)
    for n in notes:
        n.t = clock(n.tick) - start
        n.end = n.sound = clock(n.off) - start
    # Track filtering retains global tempo, signatures and same-channel controllers.
    selected = {ch: sorted(controls[ch], key=lambda x: x[0]) for ch in used}
    if not any(c == 64 for seq in selected.values() for _, c, _ in seq) and any(
        c == 64 for seq in controls.values() for _, c, _ in seq
    ):
        warnings.append("Sustain data on unselected channels was not applied.")
    return notes, clock, tempo, _thin(meters), _thin(keys), selected, clock(file_end) - start, info


def _union(intervals):
    out = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if out and a <= out[-1][1] + 1e-9:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _pedals(notes, controls, clock, file_end, threshold, warnings):
    origin = clock(notes[0].tick)
    key_end = max(n.end for n in notes)
    data = {}
    intervals_by_pedal = {}
    for cc, name in ((64, "sustain"), (66, "sostenuto"), (67, "soft")):
        spans = {}
        vals = []
        open_ended = []
        for ch, seq in controls.items():
            intervals = []
            down = None
            for tick, num, val in seq:
                if num not in (cc, 121):
                    continue
                t = clock(tick) - origin
                if num == cc:
                    vals.append(val)
                if num == cc and val >= threshold:
                    if down is None:
                        down = t
                elif down is not None:
                    intervals.append((down, t))
                    down = None
            if down is not None:
                open_ended.append(ch)
                intervals.append((down, file_end))
            spans[ch] = _union(intervals)
        if cc == 64:
            # Clip pedal tails at a new attack of the same key and channel.
            starts = {ch: [a for a, _ in seq] for ch, seq in spans.items()}
            next_on = {}
            for n in reversed(notes):
                idx = bisect_right(starts[n.ch], n.end) - 1
                if idx >= 0:
                    up = spans[n.ch][idx][1]
                    n.sound = max(n.end, min(up, next_on.get((n.ch, n.p), up)))
                next_on[n.ch, n.p] = n.t
            if open_ended:
                warnings.append("Unreleased CC64 is bounded by the last available MIDI event.")
        active = _union((max(0, a), min(key_end, b)) for s in spans.values() for a, b in s)
        intervals_by_pedal[name] = active
        durations = [b - a for a, b in active]
        data[name] = {
            "controller": cc,
            "events": len(vals),
            "down_threshold": threshold,
            "distinct_values": len(set(vals)),
            "intermediate_values": sum(0 < v < 127 for v in vals),
            "down_spans": len(active),
            "coverage_pct": _pct(sum(durations), key_end),
            "span_seconds": _stats(durations),
            "unreleased_channels": open_ended,
            "down_spans_by_channel": {str(c): len(seq) for c, seq in spans.items()},
        }
    extra = [n.sound - n.end for n in notes if n.sound > n.end + 1e-6]
    data["sustain"].update(
        extended_notes=len(extra),
        extended_pct=_pct(len(extra), len(notes)),
        added_seconds=_stats(extra),
    )
    return data, intervals_by_pedal


def _attacks(notes, ms):
    out = []
    i = 0
    while i < len(notes):
        j = i + 1
        seen = {notes[i].p}
        while j < len(notes) and notes[j].t - notes[i].t <= ms / 1000 + 1e-9:
            n = notes[j]
            if n.p in seen and n.tick != notes[i].tick:
                break
            seen.add(n.p)
            j += 1
        ns = notes[i:j]
        out.append(
            _Attack(
                ns[0].t,
                ns[0].tick,
                ns,
                sorted(seen),
                max(ns, key=lambda n: (n.p, n.end)),
                min(ns, key=lambda n: (n.p, -n.end)),
            )
        )
        i = j
    return out


def _polyphony(notes, attr):
    # Count distinct keys, merging overlapped retriggers, even across tracks.
    by_pitch = defaultdict(list)
    for n in notes:
        by_pitch[n.p].append((n.t, getattr(n, attr)))
    changes = Counter()
    for spans in by_pitch.values():
        for a, b in _union(spans):
            changes[a] += 1
            changes[b] -= 1
    times = sorted(changes)
    active = 0
    dist = Counter()
    rests = []
    for t, u in pairwise(times):
        active += changes[t]
        dist[active] += u - t
        if not active:
            rests.append((u - t, t))
    return {
        "peak": max(dist),
        "mean": round(sum(k * s for k, s in dist.items()) / times[-1], 2),
        "monophonic_pct": _pct(dist[1], times[-1]),
        "silent_pct": _pct(dist[0], times[-1]),
        "gaps_over_0_4s": sum(s >= 0.4 for s, _ in rests),
        "longest_gaps": [
            {"at": round(t, 3), "seconds": round(s, 3)} for s, t in sorted(rests, reverse=True)[:5]
        ],
    }


def _at(events, t, default=None):
    return next((v for a, v in reversed(list(events.items())) if a <= t), default)


def _timing(notes, groups, clock, tempo, meters, keys):
    start = notes[0].tick
    stop = max(n.off for n in notes)
    origin = clock(start)

    def rows(mapping, convert):
        return [
            dict(tick=t, at=round(clock(t) - origin, 4), **convert(v))
            for t, v in mapping.items()
            if t < stop
        ]

    tempo_map = rows(
        tempo, lambda v: {"microseconds_per_quarter": v, "quarter_bpm": round(6e7 / v, 3)}
    )
    meter_map = rows(meters, lambda m: {"meter": f"{m[0]}/{m[1]}"})
    key_map = rows(
        keys,
        lambda k: {"signature": _signature(k), "fifths": k[0], "mode": ("major", "minor")[k[1]]},
    )
    m = _at(meters, start)
    relevant = [start] + [t for t in clock.ticks if start < t < stop]
    bpm = [6e7 / clock.values[bisect_right(clock.ticks, t) - 1] for t in relevant]
    ppq = clock.ppq
    elapsed = max(n.end for n in notes)
    quarters = (stop - start) / ppq
    iois = [b.t - a.t for a, b in pairwise(groups)]
    periods = [(b.tick - a.tick) / ppq for a, b in pairwise(groups)]
    # Test straight and ternary grids, at both file and opening phase.
    # This helps separate a performance clock from a score grid.
    grid = {}
    for denom, label in (
        (4, "straight_sixteenths"),
        (6, "triplet_sixteenths"),
        (8, "straight_32nds"),
    ):
        for phase, name in ((0, "file"), (start, "opening")):
            errors = [
                abs((g.tick - phase) * denom / ppq - round((g.tick - phase) * denom / ppq)) / denom
                for g in groups
            ]
            grid[label + "_" + name] = round(_pct(sum(x <= 0.024 for x in errors), len(errors)), 2)
    aligned = len(groups) >= 8 and max(grid.values()) >= 80
    choices = {
        0.125: "thirty-second",
        1 / 6: "sixteenth-triplet",
        0.25: "sixteenth",
        1 / 3: "eighth-triplet",
        0.375: "dotted sixteenth",
        0.5: "eighth",
        2 / 3: "quarter-triplet",
        0.75: "dotted eighth",
        1.0: "quarter",
        1.5: "dotted quarter",
        2.0: "half",
        3.0: "dotted half",
        4.0: "whole",
    }
    counts = Counter()
    for p in periods:
        q = min(choices, key=lambda k: abs(p - k))
        counts[choices[q] if abs(p - q) <= min(0.05, 0.14 * q) else "other"] += 1
    metric = {
        "first_attack_file_seconds": round(origin, 5),
        "key_span_seconds": round(elapsed, 5),
        "sounding_span_seconds": round(max(n.sound for n in notes), 5),
        "quarter_span": round(quarters, 4),
        "meter_at_start": f"{m[0]}/{m[1]}" if m else None,
        "meter_map": meter_map,
        "key_signature_map": key_map,
        "signature_at_start": _signature(_at(keys, start)),
        "tempo_map": tempo_map,
        "tempo_default_at_start": _at(tempo, start) is None,
        "initial_quarter_bpm": round(bpm[0], 3),
        "last_quarter_bpm": round(bpm[-1], 3),
        "min_quarter_bpm": round(min(bpm), 3),
        "max_quarter_bpm": round(max(bpm), 3),
        "mean_quarter_bpm": round(quarters * 60 / elapsed, 3),
        "tempo_changes": len(relevant) - 1,
        "constant_meter_bar_equivalents": (
            round(quarters * m[1] / (4 * m[0]), 3)
            if m and not any(start < t < stop for t in meters)
            else None
        ),
    }
    rhythm = {
        "attack_groups": len(groups),
        "attacks_per_second": round(len(groups) / elapsed, 3),
        "notes_per_second": round(len(notes) / elapsed, 3),
        "ioi_seconds": _stats(iois, 5),
        "key_duration_seconds": _stats(n.end - n.t for n in notes),
        "key_duration_quarters": _stats((n.off - n.tick) / ppq for n in notes),
        "near_grid_pct": grid,
        "grid_supported": aligned,
        "quarter_based_spacing_counts": dict(counts.most_common()),
    }
    if len(iois) >= 12:
        k = max(3, len(iois) // 8)
        rhythm["early_median_ioi"] = round(median(iois[:k]), 4)
        rhythm["late_median_ioi"] = round(median(iois[-k:]), 4)
    return metric, rhythm


# ---- Tonality and spelling -------------------------------------------------

_MAJOR = ["C♭", "G♭", "D♭", "A♭", "E♭", "B♭", "F", "C", "G", "D", "A", "E", "B", "F♯", "C♯"]
_MINOR = ["A♭", "E♭", "B♭", "F", "C", "G", "D", "A", "E", "B", "F♯", "C♯", "G♯", "D♯", "A♯"]
_SCALES = ((0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10))
_PROFILES = (
    (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88),
    (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17),
)


def _signature(sig):
    if sig is None:
        return None
    sf, mi = sig
    return (_MINOR if mi else _MAJOR)[7 + sf] + (" minor" if mi else " major")


def _tonic(sig):
    return (7 * sig[0] + 9 * sig[1]) % 12


def _fifths(root, mi, prefer=0):
    options = [sf for sf in range(-7, 8) if _tonic((sf, mi)) == root]
    return min(options, key=lambda sf: (abs(sf), abs(sf - prefer), -sf))


class _Spelling:
    def __init__(self, sig):
        sf, mi = sig or (0, 0)
        self.names = (
            "C D♭ D E♭ E F G♭ G A♭ A B♭ B" if sf < 0 else "C C♯ D D♯ E F F♯ G G♯ A A♯ B"
        ).split()
        self.shifts = [0] * 12
        for letter, p in zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11), strict=True):
            shift = int(letter in "FCGDAEB"[: max(sf, 0)]) - int(letter in "BEADGCF"[: max(-sf, 0)])
            self.names[(p + shift) % 12] = letter + {1: "♯", -1: "♭", 0: ""}[shift]
            self.shifts[(p + shift) % 12] = shift
        if mi:
            # Treat the chromatic leading tone as a raised seventh in minor.
            pc = (_tonic((sf, mi)) - 1) % 12
            shift = self.shifts[pc - 1] + 1
            self.names[pc] = self.names[pc - 1][0] + "♯" * shift
            self.shifts[pc] = shift

    def pc(self, p):
        return self.names[p % 12]

    def __call__(self, p):
        return self.pc(p) + str((p - self.shifts[p % 12]) // 12 - 1)


def _correlation(xs, ys):
    a, b = fmean(xs), fmean(ys)
    return sum((x - a) * (y - b) for x, y in zip(xs, ys, strict=True)) / max(
        1e-10, math.sqrt(sum((x - a) ** 2 for x in xs) * sum((y - b) ** 2 for y in ys))
    )


def _key(notes, groups, sig):
    # Krumhansl–Kessler profiles. Keep correlation separate from contextual bonuses.
    hist = [0.0] * 12
    counts = Counter(n.p % 12 for n in notes)
    for n in notes:
        hist[n.p % 12] += 0.25 + math.sqrt(min(2, n.end - n.t))
    bass = Counter(g.low.p % 12 for g in groups if len(g.pitches) > 1 or g.low.p < 60)
    ending = {p % 12 for p in groups[-1].pitches}
    finalists = []
    for mi, profile in enumerate(_PROFILES):
        for root in range(12):
            corr = _correlation(hist, [profile[(p - root) % 12] for p in range(12)])
            score = corr + 0.16 * bass[root] / max(1, bass.total())
            score += (
                0.055 * (groups[0].low.p % 12 == root)
                + 0.065 * (root in ending)
                + 0.07 * (groups[-1].low.p % 12 == root)
            )
            score += 0.04 * ((root + (3 if mi else 4)) % 12 in ending)
            sf = _fifths(root, mi, sig[0] if sig else 0)
            if sig and _tonic(sig) == root and sig[1] == mi:
                score += 0.08
                sf = sig[0]
            finalists.append((score, corr, sf, mi))
    finalists.sort(reverse=True)
    best, corr, sf, mi = finalists[0]
    gap = best - finalists[1][0]
    enough = len(notes) >= 12 and len(counts) >= 5 and len(groups) >= 5
    quality = "uncertain"
    if enough and corr >= 0.50 and gap >= 0.035:
        quality = "strong" if corr >= 0.70 and gap >= 0.10 else "moderate"
    established = quality != "uncertain"
    candidate = (sf, mi)
    chosen = candidate if established else sig
    nm = _Spelling(chosen)
    if chosen and chosen[1]:
        # A final major tonic requires the third to be spelled as a raised
        # third, e.g. F-sharp (not G-flat) over D in D minor.
        root = _tonic(chosen)
        if {(root + d) % 12 for d in (0, 4, 7)} <= {
            n.p % 12 for n in notes if n.end > groups[-1].notes[-1].t
        }:
            third = (root + 3) % 12
            new = (root + 4) % 12
            shift = nm.shifts[third] + 1
            nm.names[new] = nm.names[third][0] + "♯" * shift
            nm.shifts[new] = shift
    scale = set()
    if chosen:
        scale = {(_tonic(chosen) + d) % 12 for d in _SCALES[chosen[1]]}
    outside = (
        Counter({nm.pc(p): v for p, v in counts.items() if p not in scale}) if scale else Counter()
    )
    data = {
        "estimated_key": _signature(candidate) if established else None,
        "support": quality,
        "ranking_margin": round(gap, 4),
        "best_candidates": [
            {
                "key": _signature((s, m)),
                "profile_correlation": round(c, 4),
                "contextual_score": round(x, 4),
            }
            for x, c, s, m in finalists[:4]
        ],
        "reference_key": _signature(chosen),
        "reference_source": "estimate" if established else ("signature only" if sig else None),
        "tonic": nm.pc(_tonic(chosen)) if chosen else None,
        "mode": ("major", "minor")[chosen[1]] if chosen else None,
        "pitch_class_counts": {nm.pc(p): c for p, c in counts.most_common()},
        "diatonic_note_pct": _pct(len(notes) - outside.total(), len(notes)) if scale else None,
        "chromatic_note_counts": _top(outside, 12),
    }
    if chosen:
        data["relative_key"] = _signature((chosen[0], 1 - chosen[1]))
        if chosen[1]:
            data["raised_seventh"] = nm.pc(_tonic(chosen) - 1)
            data["raised_seventh_count"] = counts[(_tonic(chosen) - 1) % 12]
    return data, nm, chosen


# ---- Harmony ---------------------------------------------------------------
# Require all and only the specified pitch classes. Multiple readings are
# possible, especially with suspended, sixth and symmetrical chords.
_FORMS = [
    ("major", "", (0, 4, 7)),
    ("minor", "m", (0, 3, 7)),
    ("diminished", "dim", (0, 3, 6)),
    ("augmented", "aug", (0, 4, 8)),
    ("suspended fourth", "sus4", (0, 5, 7)),
    ("suspended second", "sus2", (0, 2, 7)),
    ("dominant seventh", "7", (0, 4, 7, 10)),
    ("major seventh", "maj7", (0, 4, 7, 11)),
    ("minor seventh", "m7", (0, 3, 7, 10)),
    ("half-diminished seventh", "ø7", (0, 3, 6, 10)),
    ("diminished seventh", "dim7", (0, 3, 6, 9)),
    ("minor major seventh", "m(maj7)", (0, 3, 7, 11)),
    ("major sixth", "6", (0, 4, 7, 9)),
    ("minor sixth", "m6", (0, 3, 7, 9)),
    ("added ninth", "add9", (0, 2, 4, 7)),
    ("minor added ninth", "m(add9)", (0, 2, 3, 7)),
    ("dominant ninth", "9", (0, 2, 4, 7, 10)),
    ("major ninth", "maj9", (0, 2, 4, 7, 11)),
    ("minor ninth", "m9", (0, 2, 3, 7, 10)),
    ("dominant seventh with flat ninth", "7♭9", (0, 1, 4, 7, 10)),
    ("suspended dominant seventh", "7sus4", (0, 5, 7, 10)),
]
_CHORDS = defaultdict(list)
for _quality, _suffix, _degrees in _FORMS:
    for _root in range(12):
        _CHORDS[frozenset((_root + d) % 12 for d in _degrees)].append(
            (_root, _quality, _suffix, _degrees)
        )


def _chord(pitches, nm):
    pcs = frozenset(p % 12 for p in pitches)
    if pcs not in _CHORDS:
        return None
    bass = min(pitches) % 12
    options = sorted(_CHORDS[pcs], key=lambda form: form[0] != bass)
    root, quality, suffix, steps = options[0]
    symbol = nm.pc(root) + suffix
    return {
        "root": nm.pc(root),
        "quality": quality,
        "symbol": symbol,
        "bass": nm.pc(bass),
        "voicing": symbol + ("/" + nm.pc(bass) if root != bass else ""),
        "bass_chord_index": steps.index((bass - root) % 12),
        "pitch_classes": [nm.pc(root + d) for d in steps],
        "other_readings": [nm.pc(r) + s for r, _, s, _ in options[1:]],
    }


def _stack(groups):
    """Yield the physical key snapshot at completion of each attack."""
    active = {}
    for g in groups:
        for n in g.notes:
            active[n.p] = max(active.get(n.p, 0), n.end)
        t = g.notes[-1].t
        active = {p: end for p, end in active.items() if end > t}
        yield sorted(active)


def _harmony(groups, nm, key, typical, detail):
    observations = []
    snapshots = list(_stack(groups))
    for i, (g, held) in enumerate(zip(groups, snapshots, strict=True)):
        chord = _chord(g.pitches, nm)
        how = "attack"
        if not chord and len({p % 12 for p in g.pitches}) < 3:
            chord = _chord(held, nm)
            how = "held keys"
        if chord:
            observations.append(dict(index=i, at=round(g.t, 3), source=how, **chord))
    # Broken chord evidence is kept apart from simultaneous sonorities.
    broken = []
    i = 0
    while i + 3 < len(groups):
        part = groups[i : i + 4]
        ps = [g.high.p for g in part]
        if (
            all(len(g.pitches) == 1 for g in part)
            and len({p % 12 for p in ps}) == 3
            and max(ps) - min(ps) >= 7
            and max(b.t - a.t for a, b in pairwise(part)) <= min(0.65, 2.4 * typical)
            and sum(abs(b - a) >= 3 for a, b in pairwise(ps)) >= 2
        ):
            c = _chord(ps, nm)
            if c and c["quality"] in ("major", "minor", "diminished", "augmented"):
                broken.append(
                    {"at": round(part[0].t, 3), "symbol": c["symbol"], "notes": [nm(p) for p in ps]}
                )
                i += 4
                continue
        i += 1
    # Do not join events across long gaps or chains of unidentified sonorities.
    chains = []
    prev = None
    for c in observations:
        if (
            not prev
            or c["index"] - prev["index"] > 3
            or c["at"] - prev["at"] > max(2.5, 5 * typical)
        ):
            chains.append([])
        if not chains[-1] or c["symbol"] != chains[-1][-1]["symbol"]:
            chains[-1].append(c)
        prev = c
    patterns = Counter()
    transitions = Counter()
    common = 0
    resolutions = Counter()
    for chain in chains:
        for a, b in pairwise(chain):
            transitions[a["symbol"] + "–" + b["symbol"]] += 1
            common += bool(set(a["pitch_classes"]) & set(b["pitch_classes"]))
            if (
                a["quality"]
                in ("dominant seventh", "dominant ninth", "dominant seventh with flat ninth")
                and b["quality"] in ("major", "minor")
                and nm.pc(nm.names.index(a["root"]) + 5) == b["root"]
            ):
                resolutions[a["symbol"] + "–" + b["symbol"]] += 1
        for i in range(len(chain) - 2):
            patterns["–".join(c["symbol"] for c in chain[i : i + 3])] += 1
    sounds = Counter(c["symbol"] for c in observations)
    nobs = len(observations)
    final = snapshots[-1]
    tail = _chord(final, nm)
    final_t = groups[-1].notes[-1].t
    held_ends = {}
    for g in groups:
        for n in g.notes:
            if n.end > final_t:
                held_ends[n.p] = max(held_ends.get(n.p, 0), n.end)
    # The strict Picardy test also requires repeated minor-tonic evidence.
    picardy = False
    tonic_count = 0
    last_change = None
    if key:
        root = nm.pc(_tonic(key))
        tonic_count = sounds[root + ("m" if key[1] else "")]
        picardy = bool(
            key[1] and tail and tail["symbol"] == root and tonic_count >= 2 and len(groups) >= 16
        )
    if (
        tail
        and chains
        and observations[-1]["index"] == len(groups) - 1
        and len(chains[-1]) >= 2
        and observations[-1]["symbol"] == tail["symbol"]
    ):
        last_change = "–".join(c["symbol"] for c in chains[-1][-2:])
    relative = None
    if key:
        rel = _tonic((key[0], 1 - key[1]))
        relative = nm.pc(rel) + ("" if key[1] else "m")
    harmony = {
        "matched_groups": nobs,
        "matched_pct": _pct(nobs, len(groups)),
        "relative_triad": relative,
        "relative_triad_observations": sounds[relative] if relative else 0,
        "source_counts": dict(Counter(c["source"] for c in observations)),
        "frequent_sonorities": _top(sounds, 12),
        "qualities": dict(Counter(c["quality"] for c in observations).most_common()),
        "non_root_bass_pct": _pct(sum(c["bass_chord_index"] != 0 for c in observations), nobs),
        "neighboring_changes": transitions.total(),
        "shared_pitch_class_pct": _pct(common, transitions.total()),
        "frequent_changes": _top(transitions),
        "recurring_three_chord_patterns": _top(
            Counter({p: n for p, n in patterns.items() if n >= 2})
        ),
        "dominant_resolutions": _top(resolutions),
        "tonic_triad_observations": tonic_count,
        "broken_triad_figures": len(broken),
        "broken_example": broken[0] if broken else None,
        "first_matches": observations[:4],
        "last_matches": observations[-4:],
    }
    if detail:
        harmony.update(observations=observations, broken_figures=broken)
    ending = {
        "last_attack_at": round(groups[-1].t, 4),
        "last_attack": [nm(p) for p in groups[-1].pitches],
        "held_keys": [nm(p) for p in final],
        "chord": tail,
        "approach": last_change,
        "possible_picardy_third": picardy,
        "span_semitones": final[-1] - final[0],
        "simultaneous_hold_seconds": round(min(held_ends.values()) - final_t, 4),
        "release_tail_seconds": round(max(held_ends.values()) - final_t, 4),
    }
    return harmony, ending, observations, broken


# ---- Lines, figuration, touch and formal contrasts --------------------------


def _line(groups, upper):
    """New extremes among still-depressed keys, with no hand assignment."""
    result = []
    heap = []
    sign = -1 if upper else 1
    for g in groups:
        while heap and heap[0][1] <= g.t:
            heapq.heappop(heap)
        n = g.high if upper else g.low
        if not heap or sign * n.p <= heap[0][0]:
            result.append(n)
        for k in g.notes:
            heapq.heappush(heap, (sign * k.p, k.end))
    return result


def _movement(line, nm):
    ps = [n.p for n in line]
    ds = [b - a for a, b in pairwise(ps)]
    intervals = Counter(abs(d) for d in ds)
    gaps = [b.t - a.end for a, b in pairwise(line)]
    runs = {}
    for kind, accept in (
        ("scalar", lambda d: 1 <= abs(d) <= 2),
        ("chromatic", lambda d: abs(d) == 1),
        ("wide_steps", lambda d: 3 <= abs(d) <= 9),
    ):
        longest = 0
        start = 0
        length = 0
        for i, d in enumerate(ds):
            if not accept(d) or line[i + 1].t - line[i].t > 0.55:
                length = 0
                continue
            length = length + 1 if length and d * ds[i - 1] > 0 else 1
            if length > longest:
                longest = length
                start = i + 1 - length
        if longest >= 3:
            runs[kind] = {
                "at": round(line[start].t, 3),
                "length": longest + 1,
                "start": nm(ps[start]),
                "end": nm(ps[start + longest]),
                "direction": "ascending" if ds[start] > 0 else "descending",
                "seconds": round(line[start + longest].t - line[start].t, 3),
            }
    repeated = alternating = None
    k = 0
    for p, grp in groupby(ps):
        size = sum(1 for _ in grp)
        if size >= 3 and (not repeated or repeated["count"] < size):
            repeated = {"pitch": nm(p), "count": size, "at": round(line[k].t, 3)}
        k += size
    count = 0
    for i in range(1, len(line)):
        if ds[i - 1] and line[i].t - line[i - 1].t <= 0.23:
            count = count + 1 if i >= 2 and ps[i] == ps[i - 2] and count else 2
            if count >= 5 and (not alternating or count > alternating["count"]):
                alternating = {
                    "count": count,
                    "notes": [nm(p) for p in ps[i + 1 - count : i + 3 - count]],
                    "at": round(line[i + 1 - count].t, 3),
                    "interval": abs(ds[i - 1]),
                }
        else:
            count = 0
    return {
        "events": len(line),
        "low": nm(min(ps)),
        "high": nm(max(ps)),
        "opening": [nm(p) for p in ps[:8]],
        "closing": [nm(p) for p in ps[-6:]],
        "opening_contour": _contour(ps[:4]),
        "interval_counts_semitones": dict(sorted((str(k), v) for k, v in intervals.items())),
        "step_pct": _pct(intervals[1] + intervals[2], len(ds)),
        "reiteration_pct": _pct(intervals[0], len(ds)),
        "leaps_7_or_more_pct": _pct(sum(abs(d) >= 7 for d in ds), len(ds)),
        "ascending_pct": _pct(sum(d > 0 for d in ds), len(ds)),
        "descending_pct": _pct(sum(d < 0 for d in ds), len(ds)),
        "median_velocity": median(n.v for n in line),
        "longest_runs": runs,
        "repeated": repeated,
        "rapid_alternation": alternating,
        "overlap_pct": _pct(sum(g < -0.025 for g in gaps), len(gaps)),
        "close_release_pct": _pct(sum(abs(g) <= 0.025 for g in gaps), len(gaps)),
        "separated_pct": _pct(sum(g > 0.025 for g in gaps), len(gaps)),
        "release_to_attack_ms": _stats((g * 1000 for g in gaps), 1),
    }


def _contour(ps):
    d = [b - a for a, b in pairwise(ps) if a != b]
    if not d:
        return "level"
    if min(d) > 0:
        return "ascending"
    if max(d) < 0:
        return "descending"
    if sum(a * b < 0 for a, b in pairwise(d)) == 1:
        return "arching" if d[0] > 0 else "falling then rising"
    return "changing direction"


def _motif(line, nm):
    """Choose a recurring figure by interval agreement, rhythm, length and separation."""
    if len(line) < 10:
        return None
    pitches = [n.p for n in line]
    deltas = [b - a for a, b in pairwise(pitches)]
    best = None
    best_score = -1
    for size in (9, 7, 6, 5):
        seen = defaultdict(list)
        for i in range(len(line) - size + 1):
            key = tuple(deltas[i : i + size - 1])
            span = pitches[i : i + size]
            if len(set(span)) < 3 or len(set(key)) < 2:
                continue
            times = [n.t - line[i].t for n in line[i : i + size]]
            if times[-1] <= 0.18 or times[-1] > 12 or max(b - a for a, b in pairwise(times)) > 3:
                continue
            rhythm = [t / times[-1] for t in times]
            bucket = seen[key]
            # Limit alternatives per contour for long repetitive pieces.
            if not bucket:
                bucket.append((i, rhythm))
                continue
            for j, old in bucket:
                if i - j < size or max(abs(a - b) for a, b in zip(old, rhythm, strict=True)) > 0.09:
                    continue
                shift = pitches[i] - pitches[j]
                separation = (line[i].t - line[j].t) / max(0.01, line[-1].t - line[0].t)
                score = size + 2 * (j < 4) + 2 * separation + 0.2 * len(set(span))
                if score > best_score:
                    best_score = score
                    best = {
                        "first_at": round(line[j].t, 3),
                        "first_end": round(line[j + size - 1].t, 3),
                        "return_end": round(line[i + size - 1].t, 3),
                        "return_at": round(line[i].t, 3),
                        "length": size,
                        "first_notes": [nm(p) for p in pitches[j : j + size]],
                        "return_notes": [nm(p) for p in span],
                        "transposition_semitones": shift,
                        "duration_ratio": round(times[-1] / (line[j + size - 1].t - line[j].t), 3),
                        "velocity_difference": round(
                            fmean(n.v for n in line[i : i + size])
                            - fmean(n.v for n in line[j : j + size]),
                            1,
                        ),
                    }
            if len(bucket) < 5 and all(
                max(abs(a - b) for a, b in zip(old, rhythm, strict=True)) > 0.09
                for _, old in bucket
            ):
                bucket.append((i, rhythm))
    return best


def _texture(notes, groups, nm, ms, typical):
    sizes = Counter(len(g.pitches) for g in groups)
    multiple = [g for g in groups if len(g.pitches) > 1]
    widths = [g.high.p - g.low.p for g in multiple]
    spreads = [1000 * (g.notes[-1].t - g.t) for g in multiple]
    intervals = Counter()
    doubled = thirds = sixths = lower_oct = 0
    roll_up = roll_down = 0
    for g in multiple:
        ps = g.pitches
        intervals.update(b - a for a, b in pairwise(ps))
        doubled += int(any(p + 12 in ps for p in ps))
        lower_oct += int(ps[0] + 12 in ps and ps[0] < 60)
        thirds += int(ps[-1] - ps[-2] in (3, 4))
        sixths += int(ps[-1] - ps[-2] in (8, 9))
        if len(ps) >= 3 and g.notes[-1].t - g.t >= 0.018:
            seq = [n.p for n in g.notes]
            if len({n.tick for n in g.notes}) >= 3:
                roll_up += int(seq == sorted(seq))
                roll_down += int(seq == sorted(seq, reverse=True))
    motion = Counter()
    for a, b in pairwise(groups):
        if min(len(a.pitches), len(b.pitches)) < 2 or b.t - a.t > max(2, 4 * typical):
            continue
        x = b.low.p - a.low.p
        y = b.high.p - a.high.p
        if x == y == 0:
            label = "stationary extremes"
        elif x == y:
            label = "parallel"
        elif x * y > 0:
            label = "similar"
        elif x * y < 0:
            label = "contrary"
        else:
            label = "oblique"
        motion[label] += 1
    # Count attacks beneath an actual depressed key, without inferring a suspension.
    upper_hold = _over_held(groups, nm, True)
    bass_hold = _over_held(groups, nm, False)
    basses = [g.low for g in groups if g.low.p < 60]
    albertis = []
    i = 0
    while i + 3 < len(basses):
        a, b, c, d = basses[i : i + 4]
        shape = _chord([a.p, b.p, c.p], nm)
        gaps = [b.t - a.t, c.t - b.t, d.t - c.t]
        if (
            a.p < c.p < b.p == d.p
            and d.t - a.t <= 2
            and max(gaps) < 2 * min(gaps)
            and shape
            and shape["quality"] in ("major", "minor", "diminished")
        ):
            albertis.append([nm(n.p) for n in (a, b, c, d)])
            i += 4
        else:
            i += 1
    broad = max(multiple, key=lambda g: g.high.p - g.low.p, default=None)
    return {
        "group_tolerance_ms": ms,
        "distinct_keys_per_attack": {str(k): v for k, v in sorted(sizes.items())},
        "single_pct": _pct(sizes[1], len(groups)),
        "multiple_pct": _pct(len(multiple), len(groups)),
        "three_or_more_pct": _pct(sum(len(g.pitches) >= 3 for g in groups), len(groups)),
        "max_simultaneous_group": max(sizes),
        "multi_key_span_semitones": _stats(widths),
        "widest_attack": (
            {"at": round(broad.t, 3), "low": nm(broad.low.p), "high": nm(broad.high.p)}
            if broad
            else None
        ),
        "within_group_spread_ms": _stats(spreads, 2),
        "ascending_spreads": roll_up,
        "descending_spreads": roll_down,
        "octave_groups": doubled,
        "bass_octave_groups": lower_oct,
        "top_thirds": thirds,
        "top_sixths": sixths,
        "adjacent_intervals_semitones": {str(k): v for k, v in intervals.most_common()},
        "outer_motion": dict(motion.most_common()),
        "held_upper": upper_hold,
        "held_bass": bass_hold,
        "low_high_middle_high_groups": len(albertis),
        "low_high_middle_high_example": albertis[0] if albertis else None,
        "physical_keys": _polyphony(notes, "end"),
        "with_sustain": _polyphony(notes, "sound"),
    }


def _over_held(groups, nm, upper):
    # Range maximum query on attack extremes. Find the first subsequent
    # attack which reaches or crosses the held pitch in O(log n).
    size = 1 << (len(groups) - 1).bit_length()
    tree = [-200] * (2 * size)
    times = [g.t for g in groups]
    for i, g in enumerate(groups):
        tree[i + size] = g.high.p if upper else -g.low.p
    for j in range(size - 1, 0, -1):
        tree[j] = max(tree[2 * j], tree[2 * j + 1])

    def first_cross(left, level):
        j = left + size
        while j < 2 * size:
            while j % 2 == 0:
                j //= 2
            if tree[j] >= level:
                while j < size:
                    j = 2 * j
                    if tree[j] < level:
                        j += 1
                return j - size
            j += 1
            if j & (j - 1) == 0:
                break
        return len(times)

    best = None
    count = 0
    for i, g in enumerate(groups):
        n = g.high if upper else g.low
        j = bisect_left(times, n.end)
        if j - i < 3:
            continue
        j = min(j, first_cross(i + 1, n.p if upper else -n.p))
        if j - i < 3:
            continue
        count += 1
        if not best or j - i - 1 > best["intervening_groups"]:
            best = {
                "pitch": nm(n.p),
                "at": round(n.t, 3),
                "held_seconds": round(n.end - n.t, 3),
                "intervening_groups": j - i - 1,
            }
    return {"instances": count, "example": best}


def _expression(notes, groups, nm, span):
    velocities = [n.v for n in notes]
    contrasts = [g.high.v - g.low.v for g in groups if len(g.pitches) > 1]
    peak = max(notes, key=lambda n: n.v)
    data = {
        "velocity": _stats(velocities, 2),
        "distinct_velocities": len(set(velocities)),
        "strongest_attack": {"at": round(peak.t, 3), "pitch": nm(peak.p), "velocity": peak.v},
        "top_minus_bottom_velocity": _stats(contrasts, 1),
    }
    # Equal-time windows measure contrasts; they are not assumed score sections.
    t = [n.t for n in notes]
    gt = [g.t for g in groups]

    def window(a, b):
        chunk = notes[bisect_left(t, a) : bisect_left(t, b)]
        first, last = bisect_left(gt, a), bisect_left(gt, b)
        ng = last - first
        row = {
            "start": round(a, 3),
            "end": round(b, 3),
            "notes": len(chunk),
            "attack_groups": ng,
            "groups_per_second": round(ng / (b - a), 3),
            "notes_per_second": round(len(chunk) / (b - a), 3),
        }
        if chunk:
            lo, hi = min(n.p for n in chunk), max(n.p for n in chunk)
            row.update(
                low=nm(lo),
                high=nm(hi),
                span_semitones=hi - lo,
                median_pitch=median(n.p for n in chunk),
                mean_velocity=round(fmean(n.v for n in chunk), 1),
                median_key_seconds=round(median(n.end - n.t for n in chunk), 3),
                multi_key_pct=_pct(sum(len(g.pitches) > 1 for g in groups[first:last]), ng),
            )
        return row

    def split(num):
        return [window(i * span / num, (i + 1) * span / num) for i in range(num)]

    divisions = min(24, max(1, int(span / 6)), max(1, len(groups) // 8))
    windows = split(divisions)
    busy = max(windows, key=lambda w: w["notes"])
    valid = [w for w in windows if w["notes"] >= max(3, 0.25 * len(notes) / divisions)]
    strongest = max(valid, key=lambda w: w["mean_velocity"], default=None)
    quietest = min(valid, key=lambda w: w["mean_velocity"], default=None)
    return data, {
        "thirds": split(3),
        "windows": windows,
        "densest_window": busy,
        "strongest_window": strongest,
        "softest_window": quietest,
    }


# ---- Local evidence for an account in performance order ---------------------


def _passage_bounds(groups):
    """Find changes near broad time divisions, leaving enough notes on either side."""
    n = len(groups)
    total = groups[-1].t
    count = (
        5 if n >= 90 and total >= 35 else 4 if n >= 55 else 3 if n >= 24 else 2 if n >= 12 else 1
    )
    times = [g.t for g in groups]
    edges = [0]
    for j in range(1, count):
        aim = total * j / count
        radius = total * 0.31 / count
        low = edges[-1] + 4
        high = n - 4 * (count - j)
        near = min(high, max(low, bisect_left(times, aim)))
        left = max(low, bisect_left(times, aim - radius))
        right = min(high, bisect_right(times, aim + radius) - 1)

        def change(i, aim=aim, radius=radius):
            size = min(i, n - i, 8)
            a, b = groups[i - size : i], groups[i : i + size]

            def speed(gs):
                return max(0.015, median(y.t - x.t for x, y in pairwise(gs)))

            def summary(gs):
                return (
                    fmean(g.high.v for g in gs),
                    fmean(len(g.pitches) for g in gs),
                    fmean(g.high.p for g in gs),
                )

            x, y = summary(a), summary(b)
            contrast = sum(
                min(2, abs(u - v) / scale) for u, v, scale in zip(x, y, (15, 1, 12), strict=True)
            )
            pause = min(2, (times[i] - times[i - 1]) / (speed(a) + speed(b)))
            return (
                contrast
                + abs(math.log(speed(a) / speed(b)))
                + pause
                - abs(times[i] - aim) / max(0.001, radius)
            )

        edges.append(max(range(left, right + 1), key=change, default=near))
    return edges + [n]


def _passage_character(row, prior, mode):
    """Descriptive readings. Each one has inspectable local musical cues."""
    pace = row["entries_per_second"]
    v = row["mean_velocity"]
    block = row["chord_pct"]
    sustain = row["pedal_extended_pct"] >= 38
    connected = row["joined_upper_pct"] >= 60
    steps = row["step_pct"]
    detached = row["detached_pct"] >= 55 and not sustain
    cues = []
    if row["attack_count"] < 4 or not row["span"]:
        return {"style": None, "mood": None, "cues": []}
    if row["waltz_bars"] >= 3:
        style = "waltz-like"
        cues.append("triple meter with a bass note followed by two higher chords")
    elif (
        row["broken_triads"] < max(2, row["attack_count"] * 0.038)
        and row["held_top_count"] >= 3
        and row["held_bass_count"] >= 3
        and min(row["held_top_count"], row["held_bass_count"]) >= row["attack_count"] * 0.055
    ):
        style = "interwoven voices"
        cues.append("alternating held notes above and below moving parts")
    elif row["broken_triads"] >= max(2, row["attack_count"] * 0.038):
        style = "arpeggiated"
        cues.append("repeated broken triads")
    elif block >= 55 and pace <= 2.4:
        style = "chorale-like"
        cues.append("widely spaced chordal entries")
    elif row["held_top_count"] >= 2 and row["top_balance"] >= 3:
        style = "melody with accompaniment"
        cues.append("prominent upper notes held over lower movement")
    elif block >= 36:
        style = "chordal"
        cues.append("frequent multi-note chords")
    elif detached and pace >= 2.7:
        style = "lightly articulated"
        cues.append("short, separated touches")
    elif steps >= 45 and (connected or sustain):
        style = "lyrical"
        cues.append("connected stepwise movement")
    elif pace >= 5.3 and row["span"] >= 36:
        style = "virtuosic"
        cues.append("rapid movement over a wide range")
    elif row["held_top_count"] and row["held_bass_count"]:
        style = "layered"
        cues.append("held notes in both outer parts")
    elif row["single_pct"] >= 83:
        style = "linear"
        cues.append("predominantly single-note entries")
    else:
        style = "mixed"
        cues.append("single notes and groups of notes")
    ratio = pace / max(0.001, prior["entries_per_second"]) if prior else 1
    dv = v - prior["mean_velocity"] if prior else 0
    if dv >= 9 and ratio > 1.15:
        mood = "urgent"
        cues.append("increasing force and quicker movement")
    elif dv <= -8 and ratio < 0.87:
        mood = "relieved"
        cues.append("less weight and more space between entries")
    elif v >= 81 and (pace >= 3 or block >= 36):
        mood = "dramatic"
        cues.append("strong accents with dense or rapid writing")
    elif pace >= 5 and v < 60:
        mood = "delicate"
        cues.append("rapid figures played softly")
    elif style == "arpeggiated" and row["even_pulse"] and sustain is False:
        mood = "serene"
        cues.append("even unfolding of broken chords")
    elif pace >= 4.7:
        mood = "restless" if mode == "minor" or row["wide_leap_pct"] >= 28 else "animated"
        cues.append("quick succession of notes")
    elif pace < 2.3 and v < 63:
        mood = "wistful" if mode == "minor" and row["step_pct"] >= 25 else "contemplative"
        cues.append("gentle touch and space between entries")
    elif detached and v < 76:
        mood = "playful"
        cues.append("light, separated notes")
    elif mode == "minor" and (connected or sustain) and v <= 70:
        mood = "pensive"
        cues.append("minor inflection and connected phrasing")
    elif v >= 72 and pace >= 2.6:
        mood = "energetic"
        cues.append("firm, closely spaced entries")
    elif sustain and v < 67:
        mood = "warm"
        cues.append("pedal overlap with a restrained touch")
    else:
        mood = "measured"
        cues.append("moderate movement or restrained emphasis")
    return {"style": style, "mood": mood, "cues": cues}


def _performance_arc(groups, nm, f, observations, broken, spans):
    bounds = _passage_bounds(groups)
    passages = []
    motif = f["lines"]["returning_figure"]
    if motif:
        for prefix in ("first", "return"):
            excerpt = [
                g
                for g in groups
                if motif[prefix + "_at"] <= round(g.high.t, 3) <= motif[prefix + "_end"]
            ]
            motif[prefix + "_entries"] = len(excerpt)
            motif[prefix + "_bass_octaves"] = sum(
                g.low.p < 60 and g.low.p + 12 in g.pitches for g in excerpt
            )
            motif[prefix + "_top_octaves"] = sum(g.high.p - 12 in g.pitches for g in excerpt)
    mode = f["tonality"]["mode"] if f["tonality"]["estimated_key"] else None
    for a, b in pairwise(bounds):
        gs = groups[a:b]
        notes = [n for g in gs for n in g.notes]
        upper = _line(gs, True)
        du = [m.p - n.p for n, m in pairwise(upper)]
        size = len(gs)
        gaps = [y.t - x.t for x, y in pairwise(gs)]
        chords = [g for g in gs if len(g.pitches) >= 2]
        basis = observations
        local = [c for c in basis if a <= c["index"] < b]
        # Favor explicit chords over the often more ambiguous held-key snapshots.
        seen = set()
        names = []
        for c in sorted(local, key=lambda x: x["source"] != "attack"):
            if c["symbol"] not in seen:
                seen.add(c["symbol"])
                names.append(c)
            if len(names) == 4:
                break
        names.sort(key=lambda x: x["index"])
        start = gs[0].t
        stop = groups[b].t if b < len(groups) else max(n.end for n in notes)
        figures = [fig for fig in broken if round(start, 3) <= fig["at"] < round(stop, 3)]
        high = max(n.p for n in notes)
        low = min(n.p for n in notes)
        top = _over_held(gs, nm, True)
        bass = _over_held(gs, nm, False)
        width = max(gs, key=lambda g: g.high.p - g.low.p)
        line = _movement(upper, nm)
        v = [n.v for n in notes]
        # End rates at the last onset, so a long final chord cannot mimic a ritardando.
        repeated = [n.p for n in upper]
        thirds = max(1, len(v) // 3)
        median_gap = median(gaps) if gaps else None
        waltz_bars = 0
        if (
            f["timing"]["meter_at_start"] == "3/4"
            and len(f["timing"]["meter_map"]) == 1
            and f["rhythm"]["grid_supported"]
        ):
            ppq = f["source"]["ticks_per_quarter"]
            origin = f["timing"]["meter_map"][0]["tick"]
            beats = {}
            for g in gs:
                index = (g.tick - origin) / ppq
                if abs(index - round(index)) <= 0.065:
                    beats[round(index)] = g
            for k, g in beats.items():
                if (
                    k % 3 == 0
                    and g.low.p < 60
                    and all(
                        k + j in beats
                        and len(beats[k + j].pitches) >= 2
                        and beats[k + j].low.p >= g.low.p + 5
                        for j in (1, 2)
                    )
                ):
                    waltz_bars += 1
        row = {
            "waltz_bars": waltz_bars,
            "even_pulse": bool(
                gaps
                and sum(abs(g - median_gap) < 0.12 * median_gap for g in gaps) >= 0.82 * len(gaps)
            ),
            "start": round(start, 4),
            "end": round(stop, 4),
            "first_group": a,
            "past_last_group": b,
            "attack_count": size,
            "note_count": len(notes),
            "entries_per_second": round(1 / max(1e-8, fmean(gaps)), 3) if gaps else 0.0,
            "median_gap": round(median_gap, 4) if gaps else None,
            "mean_velocity": round(fmean(v), 1),
            "velocity_change": round(fmean(v[-thirds:]) - fmean(v[:thirds]), 1),
            "single_pct": _pct(size - len(chords), size),
            "chord_pct": _pct(sum(len(g.pitches) >= 3 for g in gs), size),
            "top_balance": round(fmean(g.high.v - g.low.v for g in chords), 1) if chords else 0.0,
            "top_octaves": sum(g.high.p - 12 in g.pitches for g in chords),
            "low_octaves": sum(g.low.p < 60 and g.low.p + 12 in g.pitches for g in chords),
            "thirds": sum(g.high.p - g.pitches[-2] in (3, 4) for g in chords),
            "sixths": sum(g.high.p - g.pitches[-2] in (8, 9) for g in chords),
            "held_top_count": top["instances"],
            "held_top": top["example"],
            "held_bass_count": bass["instances"],
            "held_bass": bass["example"],
            "low": nm(low),
            "high": nm(high),
            "low_midi": low,
            "high_midi": high,
            "span": high - low,
            "median_top": median(repeated),
            "top_opening": line["opening"],
            "top_closing": line["closing"],
            "runs": line["longest_runs"],
            "alternation": line["rapid_alternation"],
            "step_pct": line["step_pct"],
            "wide_leap_pct": line["leaps_7_or_more_pct"],
            "joined_upper_pct": _pct(
                sum(y.t - x.end <= 0.035 for x, y in pairwise(upper)), len(du)
            ),
            "detached_pct": _pct(
                sum(x.end - x.t < 0.63 * (y.t - x.t) for x, y in pairwise(upper)), len(du)
            ),
            "pedal_extended_pct": _pct(sum(n.sound - n.end > 0.03 for n in notes), len(notes)),
            "soft_pedal_pct": _pct(
                sum(max(0, min(stop, y) - max(start, x)) for x, y in spans["soft"]), stop - start
            ),
            "widest_chord": [nm(p) for p in width.pitches],
            "widest_span": width.high.p - width.low.p,
            "chords": names,
            "broken_triads": len(figures),
            "broken_example": figures[0] if figures else None,
            "low_entries": [nm(g.low.p) for g in gs if g.low.p < 60][:6],
        }
        row["opening_bass_contour"] = _contour([g.low.p for g in gs if g.low.p < 60][:4])
        row["top_contour"] = _contour([n.p for n in upper[:4]])
        row["top_initial_repeat"] = len(upper) > 1 and upper[0].p == upper[1].p
        row["wide_steps"] = line["longest_runs"].get("wide_steps")
        row["broken_contour"] = (
            _contour([n.high.p for n in gs if figures and n.t >= figures[0]["at"] - 0.00051][:4])
            if figures
            else None
        )
        row.update(_passage_character(row, passages[-1] if passages else None, mode))
        passages.append(row)
    return {
        "interpretation": "Mood and pianistic style are suggested by the playing. Passage boundaries are approximate.",
        "closing_color": (
            "brightening to a major tonic" if f["ending"]["possible_picardy_third"] else None
        ),
        "styles": list(dict.fromkeys(p["style"] for p in passages if p["style"])),
        "emotional_arc": [p["mood"] for p in passages if p["mood"]],
        "passages": passages,
    }


def analyze_piano(
    source,
    *,
    channels=None,
    tracks=None,
    exclude_drums=True,
    onset_ms=38.0,
    pedal_threshold=64,
    detail=False,
):
    """Measure a piano performance once, without generating a caption.

    Peter Billam's MIDI.midi2score performs MIDI decoding. When an absolute-time
    score is supplied, decoding is skipped. Tempo changes are integrated across
    tracks. The original score is left untouched.

    Parameters
    ----------
    source : str, path-like, bytes-like, binary stream or list
        Standard MIDI File type 0 or 1 with ticks per quarter, or a MIDI.py
        score [ticks_per_quarter, track1, ...]. Each score note has the form
        ["note", absolute_tick, duration_ticks, channel, pitch, velocity].
        For a delta-time opus, call MIDI.opus2score first. A stream is read
        from its current position and is not closed by the analyzer.
    channels : iterable of int or None
        Zero-based channel numbers from 0 to 15. None keeps all eligible channels.
    tracks : iterable of int or None
        One-based score track numbers, including the conductor track. None
        keeps all note tracks. Global timing, signatures and matching channel
        controls can come from other tracks. Both filters must match when set.
    exclude_drums : bool, default True
        Skip the conventional percussion channel (index 9) even if explicitly
        selected. Use False for piano performances recorded on that channel.
    onset_ms : float, default 38.0
        Span of an attack group measured from the earliest onset, in [0, 200].
        Reduce for fast ornaments, raise slightly for loosely voiced chords.
        A restrike of the same key at a different tick starts a new group.
    pedal_threshold : int, default 64
        A value in [1, 127]. Sustain, soft and sostenuto pedal values at or
        above this threshold count as engaged. Only sustain extends the
        estimated sounding time. The model does not simulate acoustic decay.
    detail : bool, default False
        Add attacks, harmony.observations and harmony.broken_figures. Leave
        off for smaller records when processing large collections.

    Returns
    -------
    dict
        JSON-compatible record. source gives warnings and filters, timing
        includes tempo and signature maps, and tonality ranks key candidates.
        register, opening, harmony, lines, rhythm, texture, dynamics, gestures,
        pedals, form and ending describe the musical evidence. character
        contains the inferred styles, emotional arc and chronological passages.
        interpretation explains assumptions. Pitch names use C4 for middle C.
        Event times are seconds from the first selected attack except explicit
        tick fields and first_attack_file_seconds. Percentages run from 0 to 100.

    Raises
    ------
    ValueError
        For invalid selection or timing options, empty input, unsupported type
        2 or SMPTE files, malformed headers or an empty selection.
    TypeError
        For unsupported inputs or a module without the expected MIDI.py API.
    ImportError
        When MIDI decoding is requested but MIDI.py cannot be imported.
    OSError
        When a path or stream cannot be read.

    Examples
    --------
    >>> features = analyze_piano("example.mid", detail=True)
    >>> features["timing"]["meter_at_start"]
    '4/4'
    >>> text = render_caption(features, mode="literary")
    >>> versions = render_variants(features, count=3, seed=42)
    """

    if not 0 <= onset_ms <= 200:
        raise ValueError("onset_ms must lie between 0 and 200.")
    if not isinstance(pedal_threshold, int) or not 1 <= pedal_threshold <= 127:
        raise ValueError("pedal_threshold must lie between 1 and 127.")
    score, fmt = _read_score(source)
    notes, clock, tempo, meters, keys, controls, file_end, info = _extract(
        score, fmt, channels, tracks, exclude_drums
    )
    pedals, spans = _pedals(notes, controls, clock, file_end, pedal_threshold, info["warnings"])
    groups = _attacks(notes, onset_ms)
    timing, rhythm = _timing(notes, groups, clock, tempo, meters, keys)
    if not rhythm["grid_supported"] and len(groups) >= 8:
        info["warnings"].append(
            "Weak subdivision alignment. Treat tempo and meter as file metadata."
        )
    typical = rhythm["ioi_seconds"].get("median", 0.5)
    tonality, nm, key = _key(notes, groups, _at(keys, notes[0].tick))
    if (
        tonality["estimated_key"]
        and timing["signature_at_start"]
        and timing["signature_at_start"] != tonality["estimated_key"]
    ):
        info["warnings"].append("Estimated tonal center differs from the opening signature.")
    harmony, ending, observations, broken = _harmony(groups, nm, key, typical, detail)
    if tonality["support"] == "uncertain":
        ending["possible_picardy_third"] = False
    upper = _line(groups, True)
    bass = _line(groups, False)
    lines = {
        "upper": _movement(upper, nm),
        "lower": _movement(bass, nm),
        "returning_figure": _motif(upper, nm),
    }
    texture = _texture(notes, groups, nm, onset_ms, typical)
    dynamics, form = _expression(notes, groups, nm, max(n.end for n in notes))
    gestures = _gestures(groups, nm, form, meters, clock.ppq, rhythm)
    low = min(notes, key=lambda n: n.p)
    high = max(notes, key=lambda n: n.p)
    register = {
        "low": nm(low.p),
        "high": nm(high.p),
        "low_midi": low.p,
        "high_midi": high.p,
        "first_low_at": round(low.t, 3),
        "first_high_at": round(high.t, 3),
        "span_semitones": high.p - low.p,
        "distinct_pitches": len({n.p for n in notes}),
        "frequent_pitches": _top(Counter(nm(n.p) for n in notes)),
        "below_C3_pct": _pct(sum(n.p < 48 for n in notes), len(notes)),
        "C3_through_B4_pct": _pct(sum(48 <= n.p < 72 for n in notes), len(notes)),
        "C5_and_above_pct": _pct(sum(n.p >= 72 for n in notes), len(notes)),
    }
    first = groups[0]
    opening = {
        "attack": [nm(p) for p in first.pitches],
        "chord": _chord(first.pitches, nm),
        "bass": nm(first.low.p),
        "top": nm(first.high.p),
        "span_semitones": first.high.p - first.low.p,
    }
    result = {
        "schema_version": __version__,
        "source": info,
        "timing": timing,
        "tonality": tonality,
        "register": register,
        "opening": opening,
        "harmony": harmony,
        "lines": lines,
        "rhythm": rhythm,
        "texture": texture,
        "dynamics": dynamics,
        "gestures": gestures,
        "pedals": pedals,
        "form": form,
        "ending": ending,
        "interpretation": {
            "time": "Seconds from first selected attack. PPQ is ticks per MIDI quarter. C4 is middle C.",
            "measured": "Note and controller events, tempo, signatures, durations, velocities and pitches.",
            "inferred": "Grouping, spelling, key, sonorities, outer lines, recurrence and expressive contrasts.",
            "voice_model": "Extremes among depressed keys, not performer hand assignments.",
            "sustain_model": "Binary CC64 per channel, clipped at same-pitch restrike. CC66 and CC67 are reported only.",
            "harmony_model": "Exact pitch-class sets on attacks or held keys. Pedal tails excluded. Counts are observations.",
            "form_model": "Equal-duration comparisons and interval-pattern returns. No automatic formal labels.",
        },
    }
    result["character"] = _performance_arc(groups, nm, result, observations, broken, spans)
    if detail:
        result["attacks"] = [
            {
                "tick": g.tick,
                "at": round(g.t, 5),
                "notes": [
                    {
                        "pitch": nm(n.p),
                        "midi": n.p,
                        "channel": n.ch,
                        "track": n.track,
                        "velocity": n.v,
                        "start": round(n.t, 5),
                        "release": round(n.end, 5),
                        "sustain_end": round(n.sound, 5),
                    }
                    for n in g.notes
                ],
            }
            for g in groups
        ]
    return result


def _gestures(groups, nm, form, meter, ppq, rhythm):
    """Find sustained dynamic trends, bass patterns and metrically displaced attacks."""
    gestures = {}
    windows = form["windows"]
    for direction, sign in (("crescendo", 1), ("diminuendo", -1)):
        best = None
        for i, start in enumerate(windows):
            if start["notes"] < 5:
                continue
            for j in range(i + 1, len(windows)):
                last = windows[j]
                if (
                    last["notes"] < 5
                    or sign * (last["mean_velocity"] - windows[j - 1]["mean_velocity"]) < 1
                ):
                    break
                diff = sign * (last["mean_velocity"] - start["mean_velocity"])
                if diff >= 14 and j - i >= 2 and (best is None or diff > best["change"]):
                    best = {
                        "start": start["start"],
                        "end": last["end"],
                        "from_velocity": start["mean_velocity"],
                        "to_velocity": last["mean_velocity"],
                        "change": round(diff, 1),
                        "windows": j - i + 1,
                    }
        gestures[direction] = best
    bass = [g.low for g in groups if g.low.p < 60]
    gestures["bass_entries_below_C4"] = [nm(n.p) for n in bass[:6]]
    gestures["first_low_entry_at"] = round(bass[0].t, 3) if bass else None
    gestures["bass_descent"] = None
    count = 0
    for i, (a, b) in enumerate(pairwise(bass)):
        count = count + 1 if 1 <= a.p - b.p <= 2 and b.t - a.t <= 3 else 0
        if count >= 3 and (
            not gestures["bass_descent"] or count + 1 > len(gestures["bass_descent"]["notes"])
        ):
            start = i + 1 - count
            gestures["bass_descent"] = {
                "at": round(bass[start].t, 3),
                "notes": [nm(n.p) for n in bass[start : i + 2]],
            }
    # Repeated low pitch with changing upper notes. Require several distinct
    # upper pitch classes, not just a doubled octave or an isolated trill.
    gestures["bass_pedal_candidate"] = None
    anchors = [g for g in groups if g.low.p < 60 and g.low.p <= g.high.p - 7]
    for bass_key, seq in groupby(anchors, key=lambda g: g.low.p):
        seq = list(seq)
        if len(seq) < 4:
            continue
        for i in range(len(seq) - 3):
            part = seq[i : i + 4]
            start, stop = part[0].t, part[-1].t
            if stop - start < 1.2 or max(y.t - x.t for x, y in pairwise(part)) > 3.5:
                continue
            if len({g.high.p % 12 for g in part}) < 3:
                continue
            gestures["bass_pedal_candidate"] = {
                "at": round(start, 3),
                "pitch": nm(bass_key),
                "span_seconds": round(stop - start, 3),
                "above": [nm(g.high.p) for g in part],
            }
            break
        if gestures["bass_pedal_candidate"]:
            break
    gestures["bass_repetition"] = None
    for width in (4, 3, 2, 5, 6, 8):
        for i in range(len(bass) - 3 * width + 1):
            pitches = [n.p for n in bass[i : i + width]]
            if len(set(pitches)) < 2:
                continue
            if all(bass[i + j].p == pitches[j % width] for j in range(width, 3 * width)):
                seq = bass[i : i + 3 * width]
                gaps = [b.t - a.t for a, b in pairwise(seq)]
                if max(gaps) <= 2 and seq[-1].t - seq[0].t >= 1.5:
                    gestures["bass_repetition"] = {
                        "at": round(seq[0].t, 3),
                        "notes": [nm(p) for p in pitches],
                        "cycles": 3,
                    }
                    break
        if gestures["bass_repetition"]:
            break
    if rhythm["grid_supported"] and meter and len(meter) == 1:
        tick, (num, den) = next(iter(meter.items()))
        beat = ppq * 4 / den * (3 if num >= 6 and num % 3 == 0 and den == 8 else 1)
        if tick <= groups[0].tick:
            on = off = across = 0
            for g in groups:
                position = (g.tick - tick) / beat
                if abs(position - round(position)) <= 0.045:
                    on += 1
                else:
                    off += 1
                    boundary = tick + math.ceil(position) * beat
                    if any(n.off > boundary + 0.07 * beat for n in g.notes):
                        across += 1
            rhythm["meter_grid"] = {
                "beat_quarters": round(beat / ppq, 4),
                "on_beat": on,
                "off_beat": off,
                "off_beat_sustained_across_next_beat": across,
            }
    return gestures


def _word(n):
    return (
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
        ][n]
        if 0 <= n <= 12
        else str(n)
    )


def _where(t):
    return "at the opening" if t < 0.5 else "at " + _time(t)


def _distance(n):
    distances = {
        1: "a semitone",
        2: "a whole tone",
        3: "a minor third",
        4: "a major third",
        5: "a fourth",
        6: "a tritone",
        7: "a fifth",
        8: "a minor sixth",
        9: "a major sixth",
        10: "a minor seventh",
        11: "a major seventh",
        12: "an octave",
    }
    return distances.get(n, _span(n))


# ---- Narrative realization --------------------------------------------------
# Each paragraph has a backbone plus optional details ranked by musical interest.
# The random generator is private to the renderer. Nothing in analysis is sampled.


def _join(items):
    xs = list(items)
    if len(xs) <= 2:
        return " and ".join(xs)
    return ", ".join(xs[:-1]) + ", and " + xs[-1]


def _seq(notes):
    return "–".join(notes)


def _num(x):
    return f"{x:.2f}".rstrip("0").rstrip(".")


def _time(sec):
    m, s = divmod(round(sec), 60)
    return f"{m}:{s:02d}"


def _duration(s):
    if s < 1:
        n = round(s * 1000)
        return f"{n} ms" if n else "less than a millisecond"
    if s < 60:
        v = _num(s)
        return v + (" second" if v == "1" else " seconds")
    mins, secs = divmod(round(s), 60)
    return (
        f"{mins} minute"
        + ("s" if mins != 1 else "")
        + (f" {secs} second" + ("s" if secs != 1 else "") if secs else "")
    )


def _span(n):
    octaves, extra = divmod(n, 12)
    parts = []
    if octaves:
        parts.append("an octave" if octaves == 1 else f"{_word(octaves)} octaves")
    if extra:
        parts.append("a semitone" if extra == 1 else f"{_word(extra)} semitones")
    return _join(parts) or "a unison"


def _pcnt(x):
    if 0 < x < 1:
        return "less than 1%"
    if 99 < x < 100:
        return "over 99%"
    return f"{x:.0f}%"


def _named_chord(ch):
    if ch["quality"] in ("major", "minor", "diminished", "augmented"):
        return ch["root"] + " " + ch["quality"]
    return ch["symbol"]


class _Narrator:
    def __init__(self, f, deterministic, seed, soft_shuffle=False, history=None):
        self.strength = _shuffle_strength(soft_shuffle)
        # Ordering is a separate stream. It never influences content selection.
        self.order_rng = random.Random(0 if deterministic else seed)
        self.history = history
        self.parallel = []
        self.flexible = []
        self.split_points = {}
        self.rng = None if deterministic else random.Random(seed)
        self.f = f
        self.t = f["timing"]
        self.k = f["tonality"]
        self.r = f["rhythm"]
        self.h = f["harmony"]
        self.x = f["texture"]
        self.u = f["lines"]["upper"]
        self.b = f["lines"]["lower"]
        self.d = f["dynamics"]
        self.form = f["form"]
        self.gestures = f["gestures"]
        self.paras = []

    def pick(self, *choices):
        if self.rng is None:
            return choices[0]
        # Prefer changes of sentence subject when a choice follows a similar lead.
        if self.paras and self.paras[-1]:
            last = self.paras[-1][-1][1].rsplit(". ", 1)[-1].split()[:2]
            other = tuple(c for c in choices if c.split()[:2] != last)
            if other:
                choices = other
        if self.history is None:
            return self.rng.choice(choices)
        # Favor unused constructions across a batch, including individual
        # sentences that occur in more than one multi-sentence template.
        scores = [self.history.cost(text) for text in choices]
        best = min(scores)
        return self.rng.choice(
            [text for text, cost in zip(choices, scores, strict=True) if cost == best]
        )

    @contextmanager
    def independent(self):
        """Permit adjacent swaps only inside this explicitly independent span."""
        index = len(self.paras) - 1
        left = len(self.paras[index])
        yield
        right = len(self.paras[index])
        if right - left > 1:
            self.flexible.append((index, left, right))

    def _soft_order(self, chosen):
        """Arrange whole observations. Never parse, split, or reorder a dependent clause."""
        order = [
            [j for j in range(len(para)) if (i, j) in chosen] for i, para in enumerate(self.paras)
        ]
        if self.strength:
            for i, left, right in self.flexible:
                ids = order[i]
                j = bisect_left(ids, left)
                stop = bisect_left(ids, right)
                while j + 1 < stop:
                    if self.order_rng.random() < self.strength:
                        ids[j], ids[j + 1] = ids[j + 1], ids[j]
                        j += 2
                    else:
                        j += 1
        # Each paired paragraph describes the same point in time.
        chunks = []
        for i, ids in enumerate(order):
            pivot = self.split_points.get(i)
            if pivot is not None:
                first = [j for j in ids if j < pivot]
                second = [j for j in ids if j >= pivot]
                if len(first) >= 2 and len(second) >= 2:
                    halves = [first, second]
                    if self.strength and self.order_rng.random() < self.strength:
                        halves.reverse()
                    chunks.append([" ".join(self.paras[i][j][1] for j in half) for half in halves])
                    continue
            chunks.append([" ".join(self.paras[i][j][1] for j in ids)])
        if self.strength:
            for a, b in self.parallel:
                if self.order_rng.random() < self.strength:
                    chunks[a], chunks[b] = chunks[b], chunks[a]
        return "\n\n".join(line for paragraph in chunks for line in paragraph if line)

    def paragraph(self):
        self.paras.append([])

    def add(self, s, priority=0):
        if s:
            weight = priority + (self.rng.uniform(-0.8, 0.8) if self.rng and priority else 0)
            self.paras[-1].append((weight, s))

    def introduction(self):
        self.paragraph()
        t, k = self.t, self.k
        reg = self.f["register"]
        duration = _duration(t["key_span_seconds"])
        lo, hi = reg["low"], reg["high"]
        key = k["estimated_key"]
        sig = t["signature_at_start"]
        meter = t["meter_at_start"]
        bpm = _num(t["initial_quarter_bpm"])
        if reg["span_semitones"]:
            span = _span(reg["span_semitones"])
            self.add(
                self.pick(
                    f"Over the course of {duration}, the piano ranges from {lo} to {hi}, a span of {span}.",
                    f"The piano traces a span of {span} from {lo} to {hi} in a performance lasting {duration}.",
                    f"The solo performance lasts {duration} from the first attack to the last key release, reaching down to {lo} and up to {hi}.",
                    f"The performance spans {duration}, covering {span} from {lo} to {hi}.",
                    f"From {lo} in the bass to {hi} in the treble, this performance covers {span} in {duration}.",
                    f"The piano ranges over {span}, reaching down to {lo} and up to {hi}.",
                )
            )
        else:
            self.add(
                self.pick(
                    f"The piano stays on {lo} throughout this {_num(t['key_span_seconds'])}-second passage.",
                    f"Only {lo} sounds in this {_num(t['key_span_seconds'])}-second excerpt.",
                    f"The performance lasts {duration} and uses only {lo}.",
                )
            )
        if key and sig == key:
            self.add(
                self.pick(
                    f"The music centers on {key}, in keeping with the opening key signature.",
                    f"The key signature points to {key}, a reading reinforced by the notes themselves.",
                    f"The pitches favor {key}, consistent with the opening signature.",
                    f"Both the signature and the pitch distribution suggest {key}.",
                )
            )
        elif key and sig:
            self.add(
                self.pick(
                    f"Although the opening signature indicates {sig}, the pitch distribution across the performance points more strongly to {key}.",
                    f"The recording starts with the signature of {sig}, though {key} has stronger support overall.",
                    f"The notes favor {key} over the initial signature of {sig}.",
                )
            )
        elif key:
            verb = "suggests" if k["support"] == "moderate" else "points strongly to"
            self.add(
                self.pick(
                    f"The distribution of pitches {verb} {key} as the tonal center.",
                    f"Across the piece, the relative weight of the different scale degrees {verb} {key}.",
                    f"The pitch profile {verb} a tonal center of {key}.",
                    f"The way the pitches are distributed {verb} {key}.",
                )
            )
        elif sig:
            self.add(
                self.pick(
                    f"The opening key signature indicates {sig}.",
                    f"The signature at the start is {sig}.",
                    f"The file opens with the signature of {sig}.",
                )
            )
        elif self.r["attack_groups"] >= 16:
            a, b = k["best_candidates"][:2]
            if a["profile_correlation"] > 0.45 and k["ranking_margin"] < 0.06:
                self.add(
                    self.pick(
                        f"The pitch distribution leaves the tonal center open, with {a['key']} and {b['key']} close contenders.",
                        f"There is little to separate {a['key']} from {b['key']} in the key estimate.",
                        f"The pitch profile fits both {a['key']} and {b['key']} about equally well.",
                    )
                )
            else:
                self.add(
                    self.pick(
                        "The distribution of pitches gives little support for a single major or minor key.",
                        "No single major or minor key stands out clearly in the pitch profile.",
                        "The pitches leave the tonal center uncertain.",
                    )
                )
        if t["tempo_default_at_start"] and t["tempo_changes"]:
            self.add(
                f"The file begins at the default MIDI tempo of {bpm} quarter notes per minute"
                + (f" in {meter}" if meter else "")
                + f" and later sets the tempo explicitly, ending at {_num(t['last_quarter_bpm'])} BPM."
            )
        elif t["tempo_changes"]:
            frame = f"in {meter} " if meter else ""
            self.add(
                self.pick(
                    f"The tempo map begins {frame}at {bpm} quarter notes per minute and ranges from {_num(t['min_quarter_bpm'])} to {_num(t['max_quarter_bpm'])} BPM.",
                    f"The music starts {frame}at {bpm} quarter notes per minute, with tempo markings between {_num(t['min_quarter_bpm'])} and {_num(t['max_quarter_bpm'])} BPM.",
                    f"The opening tempo is {bpm} BPM, with a range from {_num(t['min_quarter_bpm'])} to {_num(t['max_quarter_bpm'])} BPM.",
                )
            )
        elif t["tempo_default_at_start"]:
            if meter:
                self.add(
                    self.pick(
                        f"The file marks {meter} and leaves the tempo unspecified, so the durations follow the default MIDI clock.",
                        f"The file gives a meter of {meter}. Timing follows the default MIDI tempo.",
                        f"The meter is {meter}, with no explicit tempo event.",
                    )
                )
            else:
                self.add(
                    self.pick(
                        "The file supplies neither a meter nor a tempo marking, so the durations follow the default MIDI clock.",
                        "Neither meter nor tempo is specified. Durations use the standard MIDI clock.",
                        "With no explicit tempo or meter, the timing follows the default MIDI clock.",
                    )
                )
        else:
            pulse = (
                f"{meter} at {bpm} quarter notes per minute"
                if meter
                else f"a quarter-note pulse of {bpm} BPM"
            )
            if self.r["grid_supported"]:
                self.add(
                    self.pick(
                        f"The MIDI indicates {pulse}.",
                        f"The recorded pulse is {pulse}.",
                        f"The opening is marked {pulse}.",
                        f"The file gives {pulse}.",
                    )
                )
            else:
                self.add(
                    self.pick(
                        f"The MIDI file specifies {pulse}.",
                        f"The recording uses a MIDI timebase of {pulse}.",
                        f"The recorded setting is {pulse}.",
                        f"The opening MIDI events indicate {pulse}.",
                    )
                )
        if (
            not self.r["grid_supported"]
            and self.r["attack_groups"] >= 8
            and (meter or not t["tempo_default_at_start"])
        ):
            self.add(
                self.pick(
                    "The attacks often fall between the divisions of that pulse, leaving considerable rhythmic freedom within the recorded meter.",
                    "The played rhythm often falls between the subdivisions of this grid, which makes the written pulse a poor guide to the surface movement.",
                    "The playing frequently departs from the subdivisions of that pulse.",
                    "Many entries fall between the divisions of the recorded beat.",
                )
            )
        for field, what, attr in (
            ("meter_map", "meter", "meter"),
            ("key_signature_map", "key signature", "signature"),
        ):
            changes = [m for m in t[field] if m["at"] > 0]
            if changes:
                row = changes[0]
                self.add(
                    self.pick(
                        f"At {_time(row['at'])} the {what} changes to {row[attr]}.",
                        f"The first change of {what} comes at {_time(row['at'])}, to {row[attr]}.",
                        f"At {_time(row['at'])} a new {what} of {row[attr]} takes effect.",
                    ),
                    1,
                )
        mid = reg["C3_through_B4_pct"]
        if 40 <= mid < 95 and reg["span_semitones"] >= 30:
            self.add(
                self.pick(
                    f"Within that compass, {_pcnt(mid)} of the notes lie between C3 and B4.",
                    f"The central range from C3 to B4 contains {_pcnt(mid)} of the notes.",
                    f"Some {_pcnt(mid)} of the pitches fall between C3 and B4.",
                ),
                4,
            )

    def opening(self):
        self.paragraph()
        o = self.f["opening"]
        chord = o["chord"]
        pitches = o["attack"]
        sequence = _seq(pitches)
        if chord:
            name = _named_chord(chord)
            self.add(
                self.pick(
                    f"The piano opens on {name}, voiced {sequence} from the bass upward.",
                    f"The first sonority places {o['top']} above {o['bass']}, setting out {name} in the voicing {sequence}.",
                    f"The opening voicing {sequence} outlines {name}.",
                    f"The first chord is {name}, arranged from bottom to top as {sequence}.",
                )
            )
        elif len(pitches) == 1:
            self.add(
                self.pick(
                    f"The first note is {pitches[0]}.",
                    f"A single {pitches[0]} opens the performance.",
                    f"The opening phrase begins with {pitches[0]}.",
                )
            )
        elif len(pitches) == 2 and o["span_semitones"] == 12:
            self.add(
                self.pick(
                    f"The opening doubles {o['bass']} at the octave with {o['top']}.",
                    f"An exposed octave, {sequence}, opens the performance.",
                    f"The first two notes, {sequence}, form an octave.",
                    f"The piece opens with the octave {sequence}.",
                )
            )
        else:
            self.add(
                self.pick(
                    f"The opening brings together {sequence}, with {_span(o['span_semitones'])} between the outer notes.",
                    f"The opening pitches {sequence} span {_span(o['span_semitones'])}.",
                    f"The first sonority spans {_span(o['span_semitones'])}, with the notes {sequence}.",
                )
            )
        u = self.u
        if u["events"] >= 4 and u["opening_contour"] != "level":
            first = _seq(u["opening"][:4])
            phrase = {
                "ascending": "rises through",
                "descending": "descends through",
                "arching": "rises and turns back through",
                "falling then rising": "dips and recovers through",
                "level": "repeats a single pitch in",
                "changing direction": "changes direction in",
            }[u["opening_contour"]]
            self.add(
                self.pick(
                    f"The upper line {phrase} {first}.",
                    f"At the top of the texture, the line {phrase} {first}.",
                    f"The highest part {phrase} {first}.",
                    f"The initial melodic figure is {first}.",
                )
            )
        low = self.gestures["bass_entries_below_C4"]
        if (
            len(low) >= 4
            and self.gestures["first_low_entry_at"] <= 3
            and low[:4] != u["opening"][:4]
            and self.x["physical_keys"]["peak"] > 1
        ):
            if len(set(low[:4])) == 1:
                self.add(
                    self.pick(
                        f"Below middle C, the first four entries keep returning to {low[0]}.",
                        f"The first four notes below middle C repeat {low[0]}.",
                        f"The low part begins with four statements of {low[0]}.",
                    ),
                    3,
                )
            else:
                self.add(
                    self.pick(
                        f"Below middle C, the first four bass entries trace {_seq(low[:4])}.",
                        f"The lower register opens with {_seq(low[:4])}.",
                        f"The first four notes below C4 are {_seq(low[:4])}.",
                    ),
                    3,
                )
        if u["events"] >= 10:
            if u["step_pct"] >= 50:
                self.add(
                    self.pick(
                        f"Stepwise movement accounts for {_pcnt(u['step_pct'])} of the transitions along this upper line.",
                        f"The upper contour proceeds mainly by step, with semitones and whole tones accounting for {_pcnt(u['step_pct'])} of the movement.",
                        f"The line moves by step in {_pcnt(u['step_pct'])} of its intervals.",
                        f"Steps predominate in the treble at {_pcnt(u['step_pct'])} of all intervals.",
                    )
                )
            elif u["reiteration_pct"] >= 30:
                self.add(
                    self.pick(
                        f"Repeated pitches shape the upper contour, accounting for {_pcnt(u['reiteration_pct'])} of its successive entries.",
                        f"In the upper line, {_pcnt(u['reiteration_pct'])} of the pitches repeat the previous note.",
                        f"Repetitions make up {_pcnt(u['reiteration_pct'])} of the intervals in the upper part.",
                    )
                )
            elif u["leaps_7_or_more_pct"] >= 22:
                self.add(
                    self.pick(
                        f"In the upper part, intervals of a fifth or more account for {_pcnt(u['leaps_7_or_more_pct'])} of the movement.",
                        f"Leaps of a fifth or more account for {_pcnt(u['leaps_7_or_more_pct'])} of the upper line's intervals.",
                        f"The upper voice spans at least a fifth in {_pcnt(u['leaps_7_or_more_pct'])} of its successive moves.",
                    )
                )
            elif (
                u["step_pct"] >= 15 and u["reiteration_pct"] >= 5 and u["leaps_7_or_more_pct"] >= 3
            ):
                self.add(
                    self.pick(
                        f"Steps account for {_pcnt(u['step_pct'])} of the movement along this line, interspersed with repeated notes and wider intervals.",
                        f"In the upper part, steps make up {_pcnt(u['step_pct'])} of all intervals.",
                        f"The line mixes repeated notes and skips with stepwise movement, which accounts for {_pcnt(u['step_pct'])} of the intervals.",
                    )
                )
        runs = u["longest_runs"]
        run = None
        for name, label, minimum in (
            ("chromatic", "chromatic", 5),
            ("scalar", "stepwise", 5),
            ("wide_steps", "disjunct", 5),
        ):
            cand = runs.get(name)
            if (
                cand
                and cand["length"] >= minimum
                and (not run or cand["length"] > run["length"] + 2)
            ):
                run = cand
                kind = label
        if run:
            motion = "climbs" if run["direction"] == "ascending" else "descends"
            self.add(
                self.pick(
                    f"{_where(run['at']).capitalize()}, a {kind} figure of {_word(run['length'])} notes {motion} from {run['start']} to {run['end']} in {_duration(run['seconds'])}.",
                    f"One {kind} passage begins {_where(run['at'])} and {motion} from {run['start']} to {run['end']} in a chain of {run['length']} notes.",
                    f"The {kind} passage {_where(run['at'])} {motion} from {run['start']} to {run['end']}, taking {_duration(run['seconds'])}.",
                    f"A {kind} run of {run['length']} notes {motion} from {run['start']} to {run['end']} {_where(run['at'])}.",
                ),
                1,
            )
        alt = u["rapid_alternation"]
        if alt:
            self.add(
                self.pick(
                    f"A rapid alternation between {_join(alt['notes'])} extends over {alt['count']} attacks {_where(alt['at'])}.",
                    f"The upper part alternates rapidly between {_join(alt['notes'])} {_where(alt['at'])}.",
                    f"A figure of {alt['count']} notes alternates between {_join(alt['notes'])} {_where(alt['at'])}.",
                ),
                2,
            )
        rep = u["repeated"]
        if rep and rep["count"] >= 5:
            self.add(
                self.pick(
                    f"{_where(rep['at']).capitalize()}, {rep['pitch']} recurs {_word(rep['count'])} times in succession at the top of the texture.",
                    f"The upper voice repeats {rep['pitch']} {_word(rep['count'])} times {_where(rep['at'])}.",
                    f"A string of {_word(rep['count'])} entries on {rep['pitch']} is heard {_where(rep['at'])}.",
                ),
                3,
            )

    def harmony(self):
        self.paragraph()
        h, k = self.h, self.k
        if k["estimated_key"]:
            pc = k["diatonic_note_pct"]
            mode = "natural minor" if k["mode"] == "minor" else "major"
            if pc == 100:
                self.add(
                    self.pick(
                        f"All the pitches belong to the {k['tonic']} {mode} scale.",
                        f"The notes stay within {k['tonic']} {mode} throughout.",
                        f"The pitches are entirely diatonic to {k['tonic']} {mode}.",
                    )
                )
            else:
                self.add(
                    self.pick(
                        f"The harmony {'remains largely diatonic' if pc>=85 else 'draws on a broader chromatic palette'}, with {_pcnt(pc)} of the notes drawn from the {k['tonic']} {mode} scale.",
                        f"Of all the notes played, {_pcnt(pc)} fall within the {k['tonic']} {mode} scale.",
                        f"The {k['tonic']} {mode} scale contains {_pcnt(pc)} of the notes.",
                        f"Of the pitches played, {_pcnt(pc)} belong to {k['tonic']} {mode}.",
                    )
                )
                if k.get("raised_seventh_count", 0) >= 3:
                    self.add(
                        self.pick(
                            f"The raised seventh, {k['raised_seventh']}, introduces a leading tone just below the tonic.",
                            f"The raised seventh, {k['raised_seventh']}, lies a semitone below {k['tonic']}.",
                            f"The minor harmony makes use of {k['raised_seventh']} as a leading tone.",
                        ),
                        1,
                    )
                elif k["chromatic_note_counts"]:
                    most = next(iter(k["chromatic_note_counts"]))
                    self.add(
                        self.pick(
                            f"Among the chromatic pitches, {most} occurs most often.",
                            f"The most frequent pitch outside the scale is {most}.",
                            f"Chromatic inflections most often take the form of {most}.",
                        ),
                        3,
                    )
        sounds = [s for s, n in h["frequent_sonorities"].items() if n >= 2]
        if len(sounds) >= 2:
            names = _join(sounds[:5])
            self.add(
                self.pick(
                    (
                        f"Both chordal attacks and overlaps between held notes contribute to the harmonic vocabulary, which includes {names}."
                        if len(h["source_counts"]) == 2
                        else f"Recurring sonorities include {names}."
                    ),
                    f"Among the vertical combinations that recur most often are {names}.",
                    f"The harmony repeatedly takes the shape of {names}.",
                    f"The harmony frequently outlines {names}.",
                    f"The most frequent sonorities include {names}.",
                )
            )
        elif sounds:
            self.add(
                self.pick(
                    f"The notes of {sounds[0]} come together repeatedly.",
                    f"The {sounds[0]} sonority recurs.",
                    f"The piano outlines {sounds[0]} several times.",
                )
            )
        elif h["matched_groups"] and h["first_matches"][0]["index"] > 0:
            first = h["first_matches"][0]
            self.add(
                self.pick(
                    f"The pitches of {first['voicing']} come together at {_time(first['at'])}.",
                    f"At {_time(first['at'])} the notes outline {first['voicing']}.",
                    f"A voicing of {first['voicing']} occurs at {_time(first['at'])}.",
                ),
                2,
            )
        elif (
            not h["matched_groups"]
            and self.x["physical_keys"]["peak"] == 1
            and self.r["attack_groups"] > 4
        ):
            self.add(
                self.pick(
                    "Only one key is held at a time, leaving the succession of pitches to suggest the harmony.",
                    "The harmony is implicit in the sequence of individual notes.",
                    "The pianist holds only one key at a time, allowing the line itself to outline the harmony.",
                )
            )
        if k["estimated_key"] and h["relative_triad_observations"] >= max(
            4, 0.06 * h["matched_groups"]
        ):
            self.add(
                self.pick(
                    f"The {h['relative_triad']} triad gives particular prominence to the relative {'major' if k['mode']=='minor' else 'minor'}.",
                    f"The frequent appearance of the {h['relative_triad']} triad gives the relative {'major' if k['mode']=='minor' else 'minor'} a place alongside the tonic.",
                    f"The triad of {k['relative_key']} recurs alongside the tonic.",
                    f"The harmony often touches on {k['relative_key']}, the relative key.",
                ),
                2,
            )
        dom = list(h["dominant_resolutions"].items())
        if dom:
            pair, num = dom[0]
            if num > 1:
                self.add(
                    self.pick(
                        f"The motion {pair} repeatedly resolves a dominant sonority.",
                        (
                            f"The dominant seventh repeatedly finds resolution in the motion {pair}."
                            if "7–" in pair
                            else f"The motion {pair} recurs as a point of dominant resolution."
                        ),
                        f"The dominant movement {pair} occurs {num} times.",
                        f"The progression {pair} provides a recurrent resolution.",
                    ),
                    1,
                )
            else:
                self.add(
                    self.pick(
                        f"The progression {pair} supplies a clear instance of dominant motion.",
                        f"There is an instance of dominant resolution in {pair}.",
                        f"The progression includes the dominant motion {pair}.",
                    ),
                    2,
                )
        if len(dom) > 1 and k["estimated_key"]:
            tonic = k["tonic"] + ("m" if k["mode"] == "minor" else "")
            second = next(
                (q for q, n in dom if n >= 2 and q != dom[0][0] and q.split("–")[1] != tonic), None
            )
            if second:
                self.add(
                    self.pick(
                        f"The motion {second} suggests a secondary dominant, briefly directing attention away from the prevailing tonic.",
                        f"The progression {second} has the effect of a secondary dominant.",
                        f"The resolution {second} suggests a local secondary dominant.",
                    ),
                    2,
                )
        if h["recurring_three_chord_patterns"]:
            pattern, n = next(iter(h["recurring_three_chord_patterns"].items()))
            left, middle, right = pattern.split("–")
            if left == right:
                self.add(
                    self.pick(
                        f"The figure {pattern} introduces a brief change of color before returning to the same harmony.",
                        f"The return to {left} after {middle} forms a recurrent three-chord figure, {pattern}.",
                        f"The pattern {pattern} returns to its starting chord after a change of harmony.",
                        f"The figure {pattern} is heard {n} times.",
                    ),
                    1,
                )
            else:
                self.add(
                    self.pick(
                        f"The sequence {pattern} connects three of these sonorities in a recurring progression.",
                        f"One recurrent harmonic figure, {pattern}, can be traced in {_word(n)} places.",
                        f"One progression that recurs is {pattern}.",
                        f"The motion {pattern} appears {n} times.",
                    ),
                    1,
                )
        elif h["neighboring_changes"] >= 8 and h["shared_pitch_class_pct"] >= 65:
            self.add(
                self.pick(
                    f"Common tones help link successive shapes, with at least one pitch class shared across {_pcnt(h['shared_pitch_class_pct'])} of the observed changes.",
                    f"A common pitch class links {_pcnt(h['shared_pitch_class_pct'])} of the observed changes.",
                    f"In {_pcnt(h['shared_pitch_class_pct'])} of the changes the chords share at least one pitch class.",
                ),
                3,
            )
        colors = [q for q, n in h["qualities"].items() if q not in ("major", "minor") and n >= 3]
        if colors and len(sounds) < 5:
            self.add(
                self.pick(
                    f"Alongside these harmonies are {_join(colors[:3])} sonorities.",
                    f"The writing also makes use of {_join(colors[:3])} chords.",
                    f"Other colors come from {_join(colors[:3])} sonorities.",
                ),
                4,
            )
        if h["matched_groups"] >= 10 and h["non_root_bass_pct"] >= 25:
            self.add(
                self.pick(
                    f"In {_pcnt(h['non_root_bass_pct'])} of the identified sonorities the lowest note lies on a chord tone other than the apparent root.",
                    f"In {_pcnt(h['non_root_bass_pct'])} of the matched chords the bass differs from the inferred root.",
                    f"Inversions account for an estimated {_pcnt(h['non_root_bass_pct'])} of the matched sonorities.",
                ),
                5,
            )

    def texture(self):
        self.paragraph()
        x, h = self.x, self.h
        single = x["single_pct"]
        multi = x["multiple_pct"]
        keys = x["physical_keys"]
        if single == 100:
            if keys["peak"] > 1:
                self.add(
                    self.pick(
                        f"The notes enter one at a time, yet their overlapping durations bring as many as {keys['peak']} keys together.",
                        f"Overlaps bring as many as {keys['peak']} keys together despite the single-note entries.",
                        f"All the notes enter individually, with up to {keys['peak']} keys held together.",
                    )
                )
        elif multi == 100:
            self.add(
                self.pick(
                    f"Every attack contains at least two pitches, and the fullest voicing brings together {x['max_simultaneous_group']} distinct keys.",
                    f"The piano always strikes more than one pitch, with up to {x['max_simultaneous_group']} in a group.",
                    f"The fullest of these multi-note groups contains {x['max_simultaneous_group']} pitches.",
                )
            )
        elif single >= 65:
            self.add(
                self.pick(
                    f"Single notes account for {_pcnt(single)} of the attacks, punctuated by groups of as many as {x['max_simultaneous_group']} pitches.",
                    f"Much of the movement comes from individual notes, which make up {_pcnt(single)} of the attacks. The fullest groups contain {x['max_simultaneous_group']} pitches.",
                    f"Single notes make up {_pcnt(single)} of the attacks, with the largest group spanning {x['max_simultaneous_group']} distinct pitches.",
                    f"The music is largely built from single entries, which account for {_pcnt(single)} of the attacks.",
                )
            )
        else:
            self.add(
                self.pick(
                    f"The texture alternates between individual notes and chordal entries. Two or more keys enter together in {_pcnt(multi)} of the attacks.",
                    f"Against the single notes, the pianist sets groups of up to {x['max_simultaneous_group']} pitches. These multiple attacks make up {_pcnt(multi)} of the total.",
                    f"In {_pcnt(multi)} of the attacks several keys sound together.",
                    f"The texture combines single notes with groups of two or more pitches, the latter forming {_pcnt(multi)} of the attacks.",
                )
            )
        br = h["broken_example"]
        if h["broken_triad_figures"] >= 3:
            self.add(
                self.pick(
                    f"The broken-chord figure {_seq(br['notes'])} spreads the notes of {br['symbol']} across four attacks.",
                    f"The pattern {_seq(br['notes'])} distributes the notes of {br['symbol']} across successive attacks, one of several broken triads.",
                    f"The figure {_seq(br['notes'])} outlines a broken {br['symbol']} chord.",
                    f"The piano arpeggiates {br['symbol']} in the figure {_seq(br['notes'])}.",
                ),
                1,
            )
        if x["low_high_middle_high_groups"] >= 4:
            self.add(
                self.pick(
                    f"Below middle C the notes repeatedly follow the low–high–middle–high order of an Alberti bass, as in {_seq(x['low_high_middle_high_example'])}.",
                    f"There is an Alberti-like pattern in the lower part, as in {_seq(x['low_high_middle_high_example'])}.",
                    f"The figure {_seq(x['low_high_middle_high_example'])} suggests an Alberti bass.",
                ),
                2,
            )
        with self.independent():
            if x["bass_octave_groups"] >= 3:
                self.add(
                    self.pick(
                        "Octave doublings give added weight to the bass.",
                        "Octaves frequently reinforce the lower line.",
                        "The pianist doubles bass notes an octave higher.",
                        "Octave reinforcement gives the bass greater depth.",
                    ),
                    2,
                )
            parallel = x["outer_motion"].get("parallel", 0)
            if min(x["top_thirds"], x["top_sixths"]) >= 3:
                self.add(
                    self.pick(
                        "Thirds and sixths recur between the two uppermost notes, thickening the melodic line.",
                        "The piano repeatedly harmonizes the top line in thirds and sixths.",
                        "Thirds and sixths recur between the upper notes of the chords.",
                    ),
                    3,
                )
            elif parallel >= 4:
                self.add(
                    self.pick(
                        "At several points the outer notes move in parallel, preserving the distance between them as the harmony shifts.",
                        "The outer voices sometimes move in parallel.",
                        "Several chord changes preserve the spacing of the moving outer voices.",
                    ),
                    3,
                )
        pattern = self.gestures["bass_repetition"]
        down = self.gestures["bass_descent"]
        point = self.gestures["bass_pedal_candidate"]
        if point:
            self.add(
                self.pick(
                    f"The return to {point['pitch']} in the bass {_where(point['at'])} suggests a pedal point under the changing upper notes {_seq(point['above'])}.",
                    f"The repeated bass {point['pitch']} {_where(point['at'])} suggests a pedal point.",
                    f"The bass reiterates {point['pitch']} under changing harmonies {_where(point['at'])}.",
                ),
                1,
            )
        elif pattern:
            self.add(
                self.pick(
                    f"{_where(pattern['at']).capitalize()}, the bass pattern {_seq(pattern['notes'])} repeats for at least three cycles, suggesting an ostinato.",
                    f"A possible ostinato {_where(pattern['at'])} repeats {_seq(pattern['notes'])}.",
                    f"The bass pattern {_seq(pattern['notes'])} recurs over at least three cycles {_where(pattern['at'])}.",
                ),
                1,
            )
        elif down:
            self.add(
                self.pick(
                    f"A descending bass figure {_where(down['at'])} moves by step through {_seq(down['notes'][:7])}.",
                    f"The lower part descends through {_seq(down['notes'][:7])} {_where(down['at'])}.",
                    f"The bass moves downward by step {_where(down['at'])}, tracing {_seq(down['notes'][:7])}.",
                ),
                2,
            )
        wide = x["widest_attack"]
        if wide and x["multi_key_span_semitones"]["max"] >= 24:
            self.add(
                self.pick(
                    f"The widest chordal spacing occurs {_where(wide['at'])}, reaching from {wide['low']} to {wide['high']}.",
                    f"The most widely spaced chord reaches from {wide['low']} to {wide['high']} {_where(wide['at'])}.",
                    f"The outer notes are farthest apart {_where(wide['at'])}, at {wide['low']} and {wide['high']}.",
                ),
                4,
            )
        high = x["held_upper"]["example"]
        low = x["held_bass"]["example"]
        if (
            high
            and low
            and min(high["intervening_groups"], low["intervening_groups"]) >= 3
            and abs(high["at"] - low["at"]) > 2
        ):
            first, second, loc1, loc2 = (
                (low, high, "above", "below")
                if low["at"] < high["at"]
                else (high, low, "below", "above")
            )
            self.add(
                self.pick(
                    f"{_where(first['at']).capitalize()}, the pianist holds {first['pitch']} while {_word(first['intervening_groups'])} entries move {loc1} it. The roles reverse at {_time(second['at'])}, where {second['pitch']} stays in place through {_word(second['intervening_groups'])} attacks {loc2} it.",
                    f"The sustained part shifts between registers. A held {first['pitch']} {_where(first['at'])} leaves room for movement {loc1} it, while {second['pitch']} at {_time(second['at'])} lasts {_duration(second['held_seconds'])} against a moving part {loc2}.",
                    f"The sustained {first['pitch']} {_where(first['at'])} supports movement {loc1} it. Later, {second['pitch']} stays in place as the other notes move {loc2} it.",
                ),
                1,
            )
            return
        for key, role, place in (
            ("held_upper", "upper", "beneath it"),
            ("held_bass", "bass", "above it"),
        ):
            e = x[key]["example"]
            if e and e["intervening_groups"] >= 3:
                self.add(
                    self.pick(
                        f"{_where(e['at']).capitalize()}, {e['pitch']} is held for {_duration(e['held_seconds'])} while {_word(e['intervening_groups'])} further attacks unfold {place}.",
                        f"{_where(e['at']).capitalize()}, the pianist sustains {e['pitch']} through {_word(e['intervening_groups'])} new entries {place}.",
                        f"The pianist sustains {e['pitch']} {_where(e['at'])} while {_word(e['intervening_groups'])} other entries sound {place}.",
                    ),
                    1 if role == "upper" else 3,
                )

    def rhythm_and_touch(self):
        self.paragraph()
        r, x, d = self.r, self.x, self.d
        io = r["ioi_seconds"]
        if r["grid_supported"]:
            intervals = [
                k
                for k, n in r["quarter_based_spacing_counts"].items()
                if k != "other" and n >= 0.09 * (r["attack_groups"] - 1)
            ]
            if intervals:
                labels = _join(
                    [
                        k.replace("-triplet", "-note triplet") + ("" if "triplet" in k else "-note")
                        for k in intervals[:3]
                    ]
                )
                self.add(
                    self.pick(
                        f"The movement often falls into {labels} subdivisions of the written pulse.",
                        f"Successive attacks often fall at {labels} intervals against the written pulse.",
                        f"The dominant rhythmic intervals correspond to {labels} subdivisions.",
                        f"The most common spaces between notes follow {labels} values.",
                    )
                )
        grid = r.get("meter_grid")
        if grid and grid["off_beat_sustained_across_next_beat"] >= max(
            5, 0.12 * r["attack_groups"]
        ):
            self.add(
                self.pick(
                    "Notes repeatedly enter between beats and carry across the following beat, creating a syncopated layer against the pulse.",
                    "Notes beginning between the beats often extend over the following beat.",
                    "Repeated offbeat entries cross the beat, suggesting syncopation.",
                ),
                2,
            )
        if io and r["attack_groups"] >= 4:
            median_io = _duration(io["median"])
            if io["p90"] > 1.4 * io["p10"]:
                self.add(
                    self.pick(
                        f"The median interval between attacks is {median_io}. Closely spaced entries of {_duration(io['p10'])} or less alternate with gaps of {_duration(io['p90'])} or more.",
                        f"The median interval between attacks is {median_io}. In the quickest passages, successive entries fall just {_duration(io['p10'])} apart or closer.",
                        f"The typical spacing between attacks is {median_io}, with the tenth and ninetieth percentiles at {_duration(io['p10'])} and {_duration(io['p90'])}.",
                    ),
                    1 if r["grid_supported"] else 0,
                )
            else:
                self.add(
                    self.pick(
                        f"The pulse of successive entries is fairly even, with a median interval of {median_io}.",
                        f"The attacks come at fairly regular intervals, typically {median_io} apart.",
                        f"The timing is fairly uniform around a median interval of {median_io}.",
                    ),
                    2,
                )
        with self.independent():
            key = r["key_duration_seconds"]
            if key["p90"] > key["p10"] * 2:
                self.add(
                    self.pick(
                        f"Short touches of {_duration(key['p10'])} or less contrast with notes held for {_duration(key['p90'])} or longer.",
                        f"The longest notes last at least {_duration(key['p90'])}, giving them time to stand out against the shorter attacks.",
                        f"The central 80% of key durations fall between {_duration(key['p10'])} and {_duration(key['p90'])}.",
                    ),
                    4,
                )
            if self.u["events"] >= 10 and self.f["register"]["distinct_pitches"] > 1:
                u = self.u
                if u["overlap_pct"] >= 35:
                    self.add(
                        self.pick(
                            f"In the upper line, {_pcnt(u['overlap_pct'])} of the notes overlap the next entry by more than 25 ms, giving the line a connected articulation.",
                            f"In {_pcnt(u['overlap_pct'])} of the upper line's transitions the notes overlap by more than 25 ms.",
                            f"Overlaps longer than 25 ms occur in {_pcnt(u['overlap_pct'])} of the upper voice's transitions.",
                        ),
                        2,
                    )
                elif u["separated_pct"] >= 45:
                    self.add(
                        self.pick(
                            f"In the upper outline, {_pcnt(u['separated_pct'])} of the key releases precede the next entry by more than 25 ms, leaving space between the attacks.",
                            f"Along the upper line, {_pcnt(u['separated_pct'])} of the transitions have a gap exceeding 25 ms.",
                            f"The upper part separates successive notes by more than 25 ms in {_pcnt(u['separated_pct'])} of cases.",
                        ),
                        3,
                    )
                elif u["close_release_pct"] >= 45:
                    self.add(
                        self.pick(
                            "In the upper part, the release of one key often coincides closely with the attack of the next, allowing the notes to join smoothly.",
                            "The upper part often releases one note just as the next begins.",
                            "Many upper notes join closely at the point of release.",
                        ),
                        3,
                    )
            spread = x["within_group_spread_ms"]
            if spread and spread["median"] >= 3 and x["multiple_pct"] >= 5:
                self.add(
                    self.pick(
                        f"Even within the chords the entries are slightly staggered, with a median spread of {_num(spread['median'])} ms from the first note to the last.",
                        f"The median spread within multi-note attacks is {_num(spread['median'])} ms.",
                        f"The first and last notes in a chord are typically separated by {_num(spread['median'])} ms.",
                    ),
                    3,
                )
            if (
                x["ascending_spreads"] >= 4
                and x["ascending_spreads"] >= 2 * x["descending_spreads"]
            ):
                self.add(
                    self.pick(
                        f"In {x['ascending_spreads']} of the more widely staggered chords the notes enter in order from the bass upwards.",
                        f"The notes enter from low to high in {x['ascending_spreads']} staggered chords.",
                        f"There are {x['ascending_spreads']} slightly spread chords that unfold from the bass upward.",
                    ),
                    4,
                )
        self.paragraph()
        v = d["velocity"]
        if v["min"] == v["max"]:
            self.add(
                self.pick(
                    f"All the attacks share a MIDI velocity of {v['min']}, leaving the timing and distribution of the notes to convey differences in emphasis.",
                    f"The file uses a fixed note velocity of {v['min']}.",
                    f"Each note has the same MIDI velocity, {v['min']}.",
                )
            )
        else:
            self.add(
                self.pick(
                    f"The touch ranges from MIDI velocity {v['min']} to {v['max']}, with most of the playing between {_num(v['p10'])} and {_num(v['p90'])}.",
                    f"The dynamic profile centers on a median velocity of {_num(v['median'])}, with individual attacks ranging from {v['min']} to {v['max']} on the MIDI scale.",
                    f"The MIDI velocities range from {v['min']} to {v['max']}, centered on a median of {_num(v['median'])}.",
                    f"The central 80% of note velocities fall between {_num(v['p10'])} and {_num(v['p90'])}.",
                )
            )
            diff = d["top_minus_bottom_velocity"]
            if diff and abs(diff["mean"]) >= 4 and x["multiple_pct"] >= 5:
                side = "upper" if diff["mean"] > 0 else "lower"
                self.add(
                    self.pick(
                        f"Within the chords, the {side} note has the stronger attack on average, by {_num(abs(diff['mean']))} velocity units.",
                        f"The {side} notes of the chords are stronger by an average of {_num(abs(diff['mean']))} velocity units.",
                        f"The {side} voice stands out in the chords by {_num(abs(diff['mean']))} MIDI velocity units on average.",
                    ),
                    2,
                )
            hi = self.form["strongest_window"]
            lo = self.form["softest_window"]
            up = self.gestures["crescendo"]
            down = self.gestures["diminuendo"]
            if up and down and up["end"] >= down["start"] and up["start"] < down["start"]:
                self.add(
                    self.pick(
                        f"From {_time(up['start'])} the playing gathers weight in a gradual crescendo. Average velocity rises from {_num(up['from_velocity'])} to {_num(up['to_velocity'])}, then falls to {_num(down['to_velocity'])} as the emphasis subsides.",
                        f"Mean velocity climbs from {_num(up['from_velocity'])} to {_num(up['to_velocity'])} and falls back to {_num(down['to_velocity'])}.",
                        f"The crescendo beginning at {_time(up['start'])} reaches a mean velocity of {_num(up['to_velocity'])} before the following diminuendo.",
                    ),
                    1,
                )
            elif up or down:
                trend = up or down
                term = "crescendo" if up else "diminuendo"
                self.add(
                    self.pick(
                        f"A gradual {term} emerges between {_time(trend['start'])} and {_time(trend['end'])}, with average velocity moving from {_num(trend['from_velocity'])} to {_num(trend['to_velocity'])}.",
                        f"The passage starting at {_time(trend['start'])} suggests a {term}, with mean velocity moving from {_num(trend['from_velocity'])} to {_num(trend['to_velocity'])}.",
                        f"Mean velocity moves from {_num(trend['from_velocity'])} to {_num(trend['to_velocity'])} in a {term} spanning {_time(trend['start'])} to {_time(trend['end'])}.",
                    ),
                    1,
                )
            elif hi and lo and hi["mean_velocity"] - lo["mean_velocity"] >= 12:
                self.add(
                    self.pick(
                        f"The contrast is especially clear between the passage beginning at {_time(lo['start'])}, with a mean velocity of {_num(lo['mean_velocity'])}, and the more emphatic playing at {_time(hi['start'])}, averaging {_num(hi['mean_velocity'])}.",
                        f"The strongest sustained emphasis comes around {_time(hi['start'])}, where the mean velocity reaches {_num(hi['mean_velocity'])}, compared with {_num(lo['mean_velocity'])} near {_time(lo['start'])}.",
                        f"The mean velocity reaches {_num(hi['mean_velocity'])} near {_time(hi['start'])}, against {_num(lo['mean_velocity'])} near {_time(lo['start'])}.",
                    ),
                    1,
                )
        p = self.f["pedals"]["sustain"]
        if p["extended_notes"]:
            self.add(
                self.pick(
                    f"The damper pedal is down for {_pcnt(p['coverage_pct'])} of the performance, carrying {_pcnt(p['extended_pct'])} of the notes beyond their key releases.",
                    f"Pedaling allows {_pcnt(p['extended_pct'])} of the notes to continue beyond the release of the keys, with the dampers raised for {_pcnt(p['coverage_pct'])} of the performance.",
                    f"Sustain covers {_pcnt(p['coverage_pct'])} of the playing time and extends {_pcnt(p['extended_pct'])} of the notes.",
                    f"With the damper pedal down for {_pcnt(p['coverage_pct'])} of the performance, {_pcnt(p['extended_pct'])} of notes extend beyond their releases.",
                )
            )
            if 18 >= x["with_sustain"]["peak"] >= x["physical_keys"]["peak"] + 3:
                self.add(
                    self.pick(
                        f"Counting notes through pedal release gives a peak of {x['with_sustain']['peak']} pitches, against {x['physical_keys']['peak']} keys held down at once.",
                        f"Sustain raises the estimated peak from {x['physical_keys']['peak']} held keys to {x['with_sustain']['peak']} sounding pitches.",
                        f"The peak of {x['physical_keys']['peak']} depressed keys rises to {x['with_sustain']['peak']} pitches under the pedal.",
                    ),
                    3,
                )
        elif not p["events"]:
            self.add(
                self.pick(
                    "The MIDI contains no damper-pedal data.",
                    "The file contains no sustain controller events.",
                    "No damper-pedal changes are recorded.",
                ),
                3,
            )
        elif p["down_spans"]:
            self.add(
                self.pick(
                    f"The sustain pedal is down for {_pcnt(p['coverage_pct'])} of the playing time.",
                    f"Sustain covers {_pcnt(p['coverage_pct'])} of the passage.",
                    f"The damper pedal is engaged for {_pcnt(p['coverage_pct'])} of the music.",
                ),
                3,
            )
        for cc, label in (("soft", "soft"), ("sostenuto", "sostenuto")):
            ped = self.f["pedals"][cc]
            if ped["coverage_pct"] > 0:
                self.add(
                    self.pick(
                        f"The {label} pedal is engaged for {_pcnt(ped['coverage_pct'])} of the performance.",
                        f"The {label} pedal is down for {_pcnt(ped['coverage_pct'])} of the playing time.",
                        f"The pianist uses the {label} pedal for {_pcnt(ped['coverage_pct'])} of the performance.",
                    ),
                    2,
                )

    def development(self):
        form = self.form
        a, b, c = form["thirds"]
        self.paragraph()
        motif = self.f["lines"]["returning_figure"]
        if motif:
            st = motif["transposition_semitones"]
            where = (
                "at the original pitch"
                if not st
                else _distance(abs(st)) + (" higher" if st > 0 else " lower")
            )
            orig = _where(motif["first_at"])
            back = _time(motif["return_at"])
            fragment = _seq(motif["first_notes"][:4])
            self.add(
                self.pick(
                    f"The {_word(motif['length'])}-note figure heard {orig}, beginning {fragment}, returns {where} around {back}. Its intervals and rhythmic proportions remain recognizable.",
                    f"The upper outline at {back} recalls a pattern of {_word(motif['length'])} notes heard {orig}. The pattern, which begins {fragment}, comes back {where} with similar rhythmic proportions.",
                    f"The figure beginning {fragment}, first heard {orig}, comes back {where} near {back}, with the same interval pattern and similar timing.",
                )
            )
            ratio = motif["duration_ratio"]
            delta = motif["velocity_difference"]
            if abs(ratio - 1) > 0.18:
                comp = "more" if ratio > 1 else "less"
                self.add(
                    self.pick(
                        f"On its return the figure takes {_pcnt(abs(ratio-1)*100)} {comp} time to unfold.",
                        f"The figure takes {_pcnt(abs(ratio-1)*100)} {comp} time on its return.",
                        f"The duration changes by {_pcnt(abs(ratio-1)*100)} relative to the first statement.",
                    ),
                    2,
                )
            elif abs(delta) >= 8:
                self.add(
                    self.pick(
                        f"The returning figure is played with {'greater' if delta>0 else 'less'} emphasis, a difference of {_num(abs(delta))} in mean velocity.",
                        f"The return differs by {_num(abs(delta))} in mean velocity.",
                        f"On its return, the phrase has a mean velocity {_num(abs(delta))} units {'higher' if delta>0 else 'lower'}.",
                    ),
                    2,
                )
        if len(form["windows"]) >= 3:
            busy = form["densest_window"]
            if busy["notes_per_second"] > self.r["notes_per_second"] * 1.15:
                self.add(
                    self.pick(
                        f"The densest passage falls between {_time(busy['start'])} and {_time(busy['end'])}, where the piano covers {busy['low']} to {busy['high']} at {_num(busy['notes_per_second'])} notes per second.",
                        f"Activity reaches a peak around {_time(busy['start'])}. Over the next {_duration(busy['end']-busy['start'])} the pianist plays {busy['notes']} notes, ranging from {busy['low']} to {busy['high']}.",
                        f"The highest density occurs near {_time(busy['start'])}, at {_num(busy['notes_per_second'])} notes per second.",
                        f"The pianist plays {busy['notes']} notes between {_time(busy['start'])} and {_time(busy['end'])}.",
                    ),
                    1 if motif else 0,
                )
        if min(s["attack_groups"] for s in (a, b, c)) >= 4:
            if b["groups_per_second"] > 1.3 * max(a["groups_per_second"], c["groups_per_second"]):
                self.add(
                    self.pick(
                        f"The middle third has the greatest rhythmic activity, averaging {_num(b['groups_per_second'])} entries per second before easing to {_num(c['groups_per_second'])} in the final third.",
                        "The more widely spaced attacks of the outer thirds frame a much busier central passage.",
                        "The pace in the middle third exceeds that in either outer third.",
                    ),
                    1,
                )
            if b["span_semitones"] >= max(a["span_semitones"], c["span_semitones"]) + 5:
                self.add(
                    self.pick(
                        f"The middle third opens out from {b['low']} to {b['high']}, a wider compass than either of the outer thirds.",
                        f"The keyboard range is widest in the middle third, from {b['low']} to {b['high']}.",
                        f"In the middle third the writing expands to {b['low']}–{b['high']}.",
                    ),
                    2,
                )
            elif abs(a["span_semitones"] - c["span_semitones"]) >= 7:
                verb = "expands" if c["span_semitones"] > a["span_semitones"] else "contracts"
                self.add(
                    self.pick(
                        f"The compass {verb} from {a['low']}–{a['high']} in the first third to {c['low']}–{c['high']} in the last.",
                        f"The register {verb} between the opening third ({a['low']}–{a['high']}) and the last ({c['low']}–{c['high']}).",
                        f"The range changes from {a['low']}–{a['high']} to {c['low']}–{c['high']}.",
                    ),
                    2,
                )
            if abs(a["multi_key_pct"] - c["multi_key_pct"]) >= 15:
                self.add(
                    self.pick(
                        f"Chords and pairs of notes account for {_pcnt(a['multi_key_pct'])} of the opening third’s entries and {_pcnt(c['multi_key_pct'])} of those in the final third.",
                        f"The proportion of multi-note entries shifts from {_pcnt(a['multi_key_pct'])} in the first third to {_pcnt(c['multi_key_pct'])} in the last.",
                    ),
                    2,
                )
        gaps = self.x["with_sustain"]["longest_gaps"]
        if gaps and gaps[0]["seconds"] >= max(0.5, 2 * self.r["ioi_seconds"].get("median", 0)):
            self.add(
                self.pick(
                    f"A pause lasting {_duration(gaps[0]['seconds'])} separates the phrases near {_time(gaps[0]['at'])}, after all held and sustained notes have ended.",
                    f"Near {_time(gaps[0]['at'])}, a gap of {_duration(gaps[0]['seconds'])} separates two phrases.",
                    f"A silence of {_duration(gaps[0]['seconds'])} occurs near {_time(gaps[0]['at'])}.",
                ),
                2,
            )

    def ending(self):
        self.paragraph()
        e = self.f["ending"]
        a, _, c = self.form["thirds"]
        if min(a["attack_groups"], c["attack_groups"]) >= 5 and a["groups_per_second"] > 0:
            ratio = c["groups_per_second"] / a["groups_per_second"]
            dv = c["mean_velocity"] - a["mean_velocity"]
            if abs(ratio - 1) >= 0.18:
                word = "more" if ratio > 1 else "fewer"
                self.add(
                    self.pick(
                        f"The closing third has {_pcnt(100*abs(ratio-1))} {word} attacks per second than the opening third.",
                        f"The final third averages {_pcnt(100*abs(ratio-1))} {word} entries per second than the first.",
                        f"The rate of attacks in the last third is {_pcnt(100*abs(ratio-1))} {'higher' if ratio>1 else 'lower'} than in the opening third.",
                    ),
                    1,
                )
            elif abs(dv) >= 7:
                self.add(
                    self.pick(
                        f"The last third is played with {'a firmer' if dv>0 else 'a lighter'} touch, averaging {_num(c['mean_velocity'])} in velocity against {_num(a['mean_velocity'])} in the opening third.",
                        f"Mean velocity moves from {_num(a['mean_velocity'])} to {_num(c['mean_velocity'])} between the first and last thirds.",
                    ),
                    2,
                )
        if (
            self.t["tempo_changes"]
            and not self.t["tempo_default_at_start"]
            and abs(self.t["last_quarter_bpm"] - self.t["initial_quarter_bpm"]) > 4
        ):
            self.add(
                self.pick(
                    f"The tempo map ends at {_num(self.t['last_quarter_bpm'])} quarter notes per minute.",
                    f"The last marked tempo is {_num(self.t['last_quarter_bpm'])} BPM.",
                    f"By the close, the marked pulse is {_num(self.t['last_quarter_bpm'])} quarter notes per minute.",
                ),
                2,
            )
        if (
            len(self.u["closing"]) >= 4
            and len(set(self.u["closing"][-4:])) > 1
            and self.u["events"] >= 12
        ):
            self.add(
                self.pick(
                    f"The upper line closes with {_seq(self.u['closing'][-4:])}.",
                    f"The highest part ends with {_seq(self.u['closing'][-4:])}.",
                    f"The last upper notes trace {_seq(self.u['closing'][-4:])}.",
                ),
                2,
            )
        ps = e["held_keys"]
        seq = _seq(ps)
        ch = e["chord"]
        if ch:
            name = _named_chord(ch)
            if e["possible_picardy_third"]:
                self.add(
                    self.pick(
                        f"The change to {ch['pitch_classes'][1]} brings a major third above the prevailing minor tonic. The resulting {name} chord suggests a Picardy third.",
                        f"With {ch['pitch_classes'][1]} in the final chord, the piano turns from {self.k['estimated_key']} to {name} for a close suggestive of a Picardy third.",
                        f"The final chord supplies a major third, {ch['pitch_classes'][1]}, above the minor tonic, suggesting a Picardy third.",
                    )
                )
            elif e["approach"]:
                self.add(
                    self.pick(
                        f"The last identifiable change, {e['approach']}, leads into {name}.",
                        f"The final harmony is {name}, approached through {e['approach']}.",
                        f"The final change is {e['approach']}, ending on {name}.",
                        f"The movement {e['approach']} brings the music to {name}.",
                    )
                )
            else:
                self.add(
                    self.pick(
                        f"The pitches held at the final entry outline {name}.",
                        f"The piano settles on a sonority consistent with {name}.",
                        f"The closing notes suggest {name}.",
                        f"The piano ends with the notes of {name}.",
                    )
                )
            self.add(
                self.pick(
                    f"The voicing {seq} spans {_span(e['span_semitones'])}, with the full chord held for {_duration(e['simultaneous_hold_seconds'])}.",
                    f"From {ps[0]} up to {ps[-1]}, the notes of the final chord ({seq}) overlap for {_duration(e['simultaneous_hold_seconds'])} before the first release.",
                    f"The final chord {seq} spans {_span(e['span_semitones'])}, its notes overlapping for {_duration(e['simultaneous_hold_seconds'])}.",
                )
            )
        elif (
            len(ps) > 1
            and e["span_semitones"] % 12 == 0
            and len({p.rstrip("0123456789-") for p in ps}) == 1
        ):
            self.add(
                self.pick(
                    f"The closing notes, {seq}, reinforce a single pitch class across {_span(e['span_semitones'])}. Without a third, the final sonority leaves its major or minor quality open.",
                    f"The last notes are {seq}, reinforcing a single pitch class.",
                    f"The final octaves, {seq}, leave the third unstated.",
                )
            )
        elif len(ps) > 1:
            self.add(
                self.pick(
                    f"At the last attack, the notes still held together are {seq}.",
                    f"The final sonority stretches from {ps[0]} to {ps[-1]}, with the keys {seq} held together.",
                    f"The closing notes are {seq}.",
                    f"The last entry leaves {seq} sounding together.",
                )
            )
            self.add(
                self.pick(
                    f"The notes overlap for {_duration(e['simultaneous_hold_seconds'])} before the first release.",
                    f"These notes sound together for {_duration(e['simultaneous_hold_seconds'])}.",
                    f"The first release comes after {_duration(e['simultaneous_hold_seconds'])}.",
                ),
                2,
            )
        else:
            self.add(
                self.pick(
                    f"The last entry leaves {ps[0]} alone under the fingers for {_duration(e['release_tail_seconds'])}.",
                    f"The piano comes to rest on {ps[0]}, held for {_duration(e['release_tail_seconds'])}.",
                    f"The last pitch is {ps[0]}, held for {_duration(e['release_tail_seconds'])}.",
                )
            )
        tail = self.t["sounding_span_seconds"] - self.t["key_span_seconds"]
        if tail > 0.08:
            self.add(
                self.pick(
                    f"The damper pedal extends the close by a further {_duration(tail)} after the last key release.",
                    f"The pedal sustains the last sound for another {_duration(tail)}.",
                    f"After the keys are released, the pedal keeps the sound for {_duration(tail)} longer.",
                ),
                1,
            )

    def short(self):
        """Avoid fabricating development for a single gesture or a few notes."""
        self.paragraph()
        e = self.f["ending"]
        count = self.f["source"]["notes"]
        o = self.f["opening"]
        if count == 1:
            self.add(
                self.pick(
                    f"The piano sounds a single {o['top']} for {_duration(self.t['key_span_seconds'])} at MIDI velocity {self.d['velocity']['max']}.",
                    f"A solitary {o['top']}, struck at velocity {self.d['velocity']['max']}, lasts {_duration(self.t['key_span_seconds'])}.",
                )
            )
        else:
            unit = "attack" if self.r["attack_groups"] == 1 else "attacks"
            self.add(
                f"The piano plays {count} notes in {self.r['attack_groups']} {unit} over {_duration(self.t['key_span_seconds'])}."
            )
            self.add(
                f"The opening sounds {_seq(o['attack'])}"
                + (f", outlining {_named_chord(o['chord'])}." if o["chord"] else ".")
            )
            if self.r["attack_groups"] > 1:
                self.add(f"The upper outline follows {_seq(self.u['opening'])}.")
                self.add(
                    f"The pitches held at the last entry are {_seq(e['held_keys'])}."
                    if len(e["held_keys"]) > 1
                    else f"The last key held is {e['held_keys'][0]}."
                )
            vel = self.d["velocity"]
            self.add(
                f"Velocity ranges from {vel['min']} to {vel['max']}."
                if vel["min"] != vel["max"]
                else f"The velocity stays at {vel['min']}."
            )
        if self.f["pedals"]["sustain"]["extended_notes"]:
            self.add(
                f"With the damper pedal, the estimated sounding span is {_duration(self.t['sounding_span_seconds'])}."
            )

    def render(self, limit):
        n = self.r["attack_groups"]
        if n < 8:
            self.short()
        elif self.f["register"]["distinct_pitches"] == 1:
            self.paragraph()
            self.add(
                self.pick(
                    f"The piano repeats {self.f['register']['low']} over {_duration(self.t['key_span_seconds'])}, with {n} separate attacks.",
                    f"A single pitch, {self.f['register']['low']}, is struck {n} times in {_duration(self.t['key_span_seconds'])}.",
                )
            )
            self.rhythm_and_touch()
        else:
            self.introduction()
            self.opening()
            first = len(self.paras)
            self.harmony()
            self.texture()
            self.rhythm_and_touch()
            self.parallel.extend([(first, first + 1), (first + 2, first + 3)])
            self.development()
            self.ending()
        return self._assemble(limit)

    def _assemble(self, limit):
        # Keep the narrative backbone. Fit the optional observations to the
        # remaining space, preserving paragraph order and whole sentences.
        chosen = set()
        total = 0
        extras = []
        for i, para in enumerate(self.paras):
            for j, (rank, s) in enumerate(para):
                words = len(s.split())
                if rank == 0:
                    chosen.add((i, j))
                    total += words
                else:
                    extras.append((rank, i, j, words))
        for _, i, j, words in sorted(extras):
            if total + words <= limit:
                chosen.add((i, j))
                total += words
        return self._soft_order(chosen)


# ---- Literary narration ----------------------------------------------------
# Describe the local musical gesture first. Where an impression is offered,
# give the listener the sound that prompted it. No MIDI measurements in prose.


def _spoken(name):
    """Speak a note or key without scientific octave numbers."""
    return (
        name.rstrip("0123456789-")
        .replace("♯♯", " double sharp")
        .replace("♯", " sharp")
        .replace("♭", " flat")
    )


def _chord_words(ch):
    if ch is None:
        return ""
    return _spoken(ch["root"]) + " " + ch["quality"]


def _notes_in_words(notes):
    names = [_spoken(n) for n in notes]
    return _join(names)


def _literary_distance(st):
    if st == 0:
        return "at the same pitch"
    if abs(st) <= 12:
        span = _distance(abs(st))
    else:
        octaves, extra = divmod(abs(st), 12)
        span = "an octave" if octaves == 1 else _word(octaves) + " octaves"
        if extra:
            span += " and " + _distance(extra)
    return span + (" higher" if st > 0 else " lower")


def _meter_words(meter):
    return {
        "4/4": "common time",
        "3/4": "three-four time",
        "2/4": "two-four time",
        "2/2": "cut time",
        "6/8": "six-eight time",
        "9/8": "nine-eight time",
        "12/8": "twelve-eight time",
        "5/4": "five-four time",
        "7/8": "seven-eight time",
        "3/8": "three-eight time",
        "5/8": "five-eight time",
    }.get(meter)


class _LiteraryNarrator(_Narrator):
    def render(self, limit):
        self.used = set()
        self.spoken_style = set()
        self.passages = self.f.get("character", {}).get("passages", [])
        self.motif = self.f["lines"]["returning_figure"]
        self.small = self.r["attack_groups"] < 8 or self.f["register"]["distinct_pitches"] == 1
        if self.small:
            self.miniature()
        else:
            self.begin()
            if self.passages:
                self.story()
            else:
                self.legacy()
            self.close()
        return self._assemble(limit)

    def once(self, key, s, priority=2):
        if key not in self.used:
            self.add(s, priority)
            self.used.add(key)

    def miniature(self):
        self.paragraph()
        o = self.f["opening"]
        n = self.r["attack_groups"]
        if self.f["register"]["distinct_pitches"] == 1:
            pitch = _spoken(o["top"])
            if n == 1:
                self.add(
                    self.pick(
                        f"The piano sounds a solitary {pitch}.",
                        f"The pianist plays a single note, {pitch}.",
                        f"The music consists of a single {pitch}.",
                        f"The only note the pianist plays is {pitch}.",
                        f"A single {pitch} sounds on the piano.",
                        f"The pianist plays just one note, {pitch}.",
                    )
                )
                if self.t["key_span_seconds"] >= 2:
                    self.add(
                        self.pick(
                            "The pianist holds the key, allowing the sound to settle before releasing it.",
                            "The sound has time to settle before the pianist lifts the key.",
                            "The note is held for a long moment.",
                            "There is a long wait before the pianist releases the note.",
                        )
                    )
            else:
                self.add(
                    self.pick(
                        f"The piano keeps returning to the same {pitch}.",
                        f"The entire passage turns on a single repeated note, {pitch}.",
                        f"The pianist sounds {pitch} again and again.",
                        f"The piece is built around repetitions of {pitch}.",
                        f"The pianist stays on {pitch} throughout.",
                        f"All the motion here comes from repeating {pitch}.",
                    )
                )
                if self.d["velocity"]["max"] - self.d["velocity"]["min"] >= 15:
                    self.add(
                        self.pick(
                            "A change in touch gives some repetitions more weight than others.",
                            "The weight of the touch varies from one repetition to the next.",
                            "Some notes stand out more strongly than others.",
                            "Alternating degrees of emphasis give the repetitions their shape.",
                        )
                    )
                if self.r["ioi_seconds"]["p90"] > self.r["ioi_seconds"]["p10"] * 1.6:
                    self.add(
                        self.pick(
                            "The uneven spaces between repetitions give the line its rhythm.",
                            "The pauses between notes vary in length.",
                            "Some repetitions come close together, others after a longer wait.",
                            "The rhythm comes from the changing distance between repetitions.",
                        )
                    )
        else:
            self.opening_notes()
            if n > 1:
                self.contour()
                tail = self.f["ending"]
                if tail["chord"]:
                    self.add(
                        self.pick(
                            f"The last notes come together in a chord of {_chord_words(tail['chord'])}.",
                            f"The last chord outlines {_chord_words(tail['chord'])}.",
                            f"The phrase ends on {_chord_words(tail['chord'])}.",
                        )
                    )
                elif len(tail["held_keys"]) == 1 and len(self.u["opening"]) < n:
                    self.add(
                        self.pick(
                            f"The final note is {_spoken(tail['held_keys'][0])}.",
                            f"The piano comes to rest on {_spoken(tail['held_keys'][0])}.",
                            f"At the end only {_spoken(tail['held_keys'][0])} remains.",
                        )
                    )
        if self.f["pedals"]["sustain"]["extended_notes"]:
            self.add(
                self.pick(
                    "The pedal lets the sound linger after the fingers lift.",
                    "A touch of pedal prolongs the sound beyond the release of the keys.",
                    "The sound continues under the pedal once the keys are released.",
                )
            )

    def opening_notes(self):
        o = self.f["opening"]
        bass, top = _spoken(o["bass"]), _spoken(o["top"])
        chord = o["chord"]
        if chord:
            name = _chord_words(chord)
            if o["span_semitones"] >= 24 and bass != top:
                self.add(
                    self.pick(
                        f"A low {bass} and a high {top} frame the opening chord of {name}.",
                        f"The first chord, {name}, reaches from {bass} in the bass to {top} in the treble.",
                        f"The opening chord of {name} stretches from {bass} in the bass to {top} in the treble.",
                        f"The pianist gives the opening {name} chord considerable breadth, placing {top} well above the bass {bass}.",
                        f"The first chord spans a wide interval, with {bass} below and {top} above.",
                        f"The music opens in a wide register, with {bass} and {top} at the outer edges of a {name} chord.",
                        f"A widely spaced {name} chord opens the piece.",
                        f"The first sound is a chord of {name} spread across the keyboard.",
                    )
                )
            elif bass == top:
                self.add(
                    self.pick(
                        f"The opening chord of {name} places {bass} at both ends of the harmony.",
                        f"The piano opens with {bass} in both outer voices of a {name} chord.",
                        f"The first chord is {name}, with {bass} in both outer parts.",
                        f"The pianist begins with {name}, doubling {bass} in the outer voices.",
                        f"In the opening {name} chord, the upper and lower voices meet on different octaves of {bass}.",
                        f"The opening harmony is {name}. Its highest and lowest notes are both {bass}.",
                    )
                )
            else:
                self.add(
                    self.pick(
                        f"The piano opens on {name}, with {bass} in the bass and {top} above.",
                        f"The first chord spells out {name}, from {bass} in the lower part to {top} in the upper one.",
                        f"The first chord is {name}, with {top} sounding above {bass}.",
                        f"A chord of {name} opens the piece.",
                        f"The first harmony, {name}, places {top} at the top of the chord.",
                        f"The pianist begins with {name} over {bass} in the lower voice.",
                        f"The opening notes outline {name}, from {bass} up to {top}.",
                    )
                )
        elif len(o["attack"]) == 1:
            self.add(
                self.pick(
                    f"A single {top} opens the piece.",
                    f"A solitary {top} opens the performance.",
                    f"The first sound is a single {top}.",
                    f"The pianist opens with one unaccompanied note, {top}.",
                    f"The first phrase begins with a single {top}.",
                    f"At first we hear just one note, {top}.",
                    f"The pianist begins with a single {top}.",
                    f"The piano sounds a single {top} at the outset.",
                )
            )
        elif len(o["attack"]) == 2 and o["span_semitones"] == 12:
            self.add(
                self.pick(
                    f"The piano begins with {bass} doubled at the octave.",
                    f"The pianist strikes two {bass} notes an octave apart.",
                    f"Two notes an octave apart sound together on {bass}.",
                    f"An octave on {bass} opens the phrase.",
                    f"The first sound is a bare octave on {bass}.",
                    f"The pianist plays {bass} in two registers at once.",
                    f"The music opens with an octave on {bass}.",
                )
            )
        elif bass == top:
            self.add(
                self.pick(
                    f"The opening sonority has {bass} in both the bass and the upper voice.",
                    f"The opening notes share a {bass} at the top and bottom.",
                    f"The pianist places {bass} in both outer voices at the outset.",
                    f"The piece opens with {bass} sounding in different registers.",
                    f"At the opening, {bass} sounds at both extremes of the chord.",
                )
            )
        else:
            self.add(
                self.pick(
                    f"The piano opens with {bass} in the lower part and {top} above.",
                    f"The first notes sound together, from {bass} up to {top}.",
                    f"The opening places {top} above a bass {bass}.",
                    f"The piece begins with {top} sounding over {bass}.",
                    f"The opening harmony stretches from {bass} to {top}.",
                    f"At the outset, {top} sounds above {bass}.",
                )
            )

    def contour(self):
        notes = self.u["opening"][:4]
        if len(notes) < 2:
            return
        names = [_spoken(n) for n in notes]
        contour = self.u["opening_contour"]
        if len(set(names)) == 1:
            self.add(
                self.pick(
                    f"The upper part dwells on {names[0]}, sounding the note several times.",
                    f"The upper voice keeps coming back to {names[0]}.",
                    f"The first few notes in the upper part dwell on {names[0]}.",
                    f"The line begins with several statements of {names[0]}.",
                )
            )
        elif self.passages and self.passages[0]["top_initial_repeat"] and len(set(names)) >= 2:
            self.add(
                self.pick(
                    f"The upper part repeats {names[0]} before moving on to {_join(names[2:])}.",
                    f"A repeated {names[0]} leads into {_join(names[2:])}.",
                    f"{names[0]} sounds twice in the upper part before the line continues to {_join(names[2:])}.",
                    f"The upper voice repeats {names[0]} and continues to {_join(names[2:])}.",
                )
            )
        elif contour in ("ascending", "descending"):
            action = "rises" if contour == "ascending" else "falls"
            through = " through " + _join(names[1:-1]) if len(names) > 2 else ""
            self.add(
                self.pick(
                    f"The upper voice {action} from {names[0]}{through} to {names[-1]}.",
                    f"From {names[0]} the melody {action}{through} to {names[-1]}.",
                    f"In the upper part, the line {action}{through} to {names[-1]}.",
                    f"The melody begins with {'an ascent' if action=='rises' else 'a descent'} from {names[0]}{through} to {names[-1]}.",
                    f"The melody moves {'upward' if action=='rises' else 'downward'}{through} to {names[-1]}.",
                    f"The upper voice traces {'an ascending' if action=='rises' else 'a descending'} figure, {_join(names)}.",
                )
            )
        elif contour == "arching":
            self.add(
                self.pick(
                    f"The first few notes of the upper line, {_join(names)}, rise and then turn back down.",
                    f"The first figure arches upward and back down through {_join(names)}.",
                    f"The melody rises and then turns downward in the figure {_join(names)}.",
                    f"An arch takes shape in the first notes of the melody, {_join(names)}.",
                )
            )
        elif contour == "falling then rising":
            self.add(
                self.pick(
                    f"The upper voice dips and recovers in the figure {_join(names)}.",
                    f"The opening figure falls and then rises again through {_join(names)}.",
                    f"The first notes of the melody trace a dip and a rise, {_join(names)}.",
                    f"In the upper part, {_join(names)} form a descending figure that turns upward again.",
                )
            )
        else:
            self.add(
                self.pick(
                    f"The upper line changes direction several times in the short figure {_join(names)}.",
                    f"The notes {_join(names)} give the first phrase its changing contour.",
                    f"The melody turns back and forth through {_join(names)}.",
                    f"In the first few notes, {_join(names)}, the line changes direction more than once.",
                )
            )

    def begin(self):
        self.paragraph()
        first = self.u["opening"][:4]
        direction = self.u["opening_contour"]
        # In a solo entry let the first melodic gesture carry the opening
        # sentence. Omit the separate contour line if it would repeat the idea.
        if (
            len(self.f["opening"]["attack"]) == 1
            and len(first) >= 3
            and len(set(first)) == len(first)
            and direction in ("ascending", "descending")
            and (not self.rng or self.rng.random() < 0.6)
        ):
            start, finish = _spoken(first[0]), _spoken(first[-1])
            interior = _notes_in_words(first[1:-1])
            motion = "rises" if direction == "ascending" else "falls"
            self.add(
                self.pick(
                    f"The opening phrase {motion} from {start} through {interior} to {finish}.",
                    f"From a single {start}, the melody {motion} through {interior} to {finish}.",
                    f"The piano begins with a short {'ascent' if direction=='ascending' else 'descent'} from {start} to {finish}, passing through {interior}.",
                    f"A single {start} sets the melody in motion. It {motion} through {interior} to {finish}.",
                )
            )
        else:
            self.opening_notes()
            self.contour()
        key = self.k["estimated_key"]
        o = self.f["opening"]["chord"]
        meter = _meter_words(self.t["meter_at_start"]) if self.r["grid_supported"] else None
        if key and (not o or _chord_words(o) != _spoken(key)):
            self.add(
                self.pick(
                    f"The prevailing key appears to be {_spoken(key)}.",
                    f"Across the piece the harmony gravitates toward {_spoken(key)}.",
                    f"The harmony points to {_spoken(key)} as the home key.",
                    f"The music seems to settle most naturally in {_spoken(key)}.",
                    f"The notes suggest {_spoken(key)} as the tonal center.",
                    f"The harmony as a whole suggests {_spoken(key)}.",
                ),
                1,
            )
        if meter:
            self.add(
                self.pick(
                    f"The opening is set in {meter}.",
                    f"The opening unfolds in {meter}.",
                    f"The first phrases are in {meter}.",
                    f"The piece is in {meter}.",
                    f"The first phrases follow the pulse of {meter}.",
                    f"The rhythm settles into {meter}.",
                ),
                2,
            )
        with self.independent():
            if self.passages:
                p = self.passages[0]
                self.character(p)
                if p["soft_pedal_pct"] >= 65:
                    self.once(
                        "soft",
                        self.pick(
                            "With the soft pedal engaged, even the more prominent notes have a muted color.",
                            "The pianist keeps the soft pedal down through much of the opening, softening the edges of the chords.",
                            "The soft pedal lends a muted color to the opening.",
                            "Much of the first passage is played with the soft pedal, giving the sound a gentle edge.",
                            "The pianist uses the soft pedal to shade the first phrases.",
                            "There is a veiled sound to the opening, helped by the use of the soft pedal.",
                        ),
                        1,
                    )
                if p["held_bass_count"] >= 2:
                    self.hold(p, False)
                elif p["top_balance"] >= 5:
                    self.balance(p)
        reg = self.f["register"]
        if reg["span_semitones"] >= 48:
            octaves, part = divmod(reg["span_semitones"], 12)
            extent = ("more than " if part else "") + _word(octaves) + " octaves"
            self.add(
                self.pick(
                    f"Over the course of the piece the piano ranges across {extent}, from a low {_spoken(reg['low'])} to a high {_spoken(reg['high'])}.",
                    f"Across the performance, the distance from {_spoken(reg['low'])} in the bass to {_spoken(reg['high'])} in the treble spans {extent}.",
                    f"The writing eventually takes in {extent} of the keyboard.",
                    f"The music ranges over {extent}, reaching down to {_spoken(reg['low'])} and up to {_spoken(reg['high'])}.",
                ),
                4,
            )

    def character(self, p):
        mood = p["mood"]
        if mood is None or "mood-" + mood in self.used:
            return
        self.used.add("mood-" + mood)
        pairs = {
            "serene": (
                "The even unfolding of the chords gives the music a serene character.",
                "There is a sense of repose in the regular movement from note to note.",
                "The regular pattern has a quiet, almost meditative quality.",
                "The music has a sense of calm, the notes following at even intervals.",
                "The even rhythm of the chords lends the passage a sense of repose.",
            ),
            "wistful": (
                "At this unhurried pace, the gentle fall of the melody sounds almost wistful.",
                "There is a wistful quality to the way the pianist allows each note of the minor melody its own space.",
                "The quiet minor melody has a hint of longing about it.",
                "There is something wistful in the space the pianist leaves between these notes.",
                "The restrained touch and minor inflection suggest a gentle melancholy.",
            ),
            "contemplative": (
                "The quiet playing leaves time to hear each note settle, giving the music a contemplative air.",
                "The gentle touch and the space between notes suggest a moment of reflection.",
                "The pianist leaves space around the softer notes, and the mood is reflective.",
                "The quiet, spacious phrasing suggests a moment of contemplation.",
                "Each note has time to settle in the stillness of the phrase.",
            ),
            "warm": (
                "The pedal gently blends the quieter notes, giving the passage a warm, intimate sound.",
                "A little of each sound carries into the next, lending warmth to the restrained playing.",
                "The piano takes on a warm, intimate sound as the quieter tones overlap.",
                "A gentle resonance draws the quieter notes together.",
                "The warmth of the passage comes in part from the way the pedal joins the notes.",
            ),
            "urgent": (
                "A quicker succession of notes, now played with greater force, gives the music a mounting urgency.",
                "A firmer touch and quicker movement give the music a new urgency.",
                "The pace quickens, and the pianist presses forward with greater urgency.",
                "There is a growing urgency as the notes come faster and the touch becomes firmer.",
                "The playing takes on an insistent quality as the pianist adds weight and quickens the pace.",
            ),
            "relieved": (
                "As the touch grows gentler and the notes come farther apart, the tension begins to ease.",
                "There is a sense of release as the playing softens and the phrases have more room to breathe.",
                "The notes are gentler and more widely spaced now, creating a sense of release.",
                "The music relaxes as the pianist eases the pressure and allows more space between notes.",
                "A quieter touch and a little more space between entries ease the tension.",
            ),
            "dramatic": (
                "The force of the playing gives the music a dramatic intensity.",
                "The pianist gives the notes considerable weight, lending the passage a dramatic character.",
                "The notes land with considerable force, lending the passage a dramatic edge.",
                "The pianist draws a strong, dramatic sound from the instrument.",
                "The weight behind the individual notes makes the playing sound particularly intense.",
            ),
            "delicate": (
                "For all the speed of the notes, the pianist keeps the touch delicate.",
                "The rapid movement has a light, delicate quality, with little weight on the individual notes.",
                "Lightness of touch keeps even the fastest movement delicate.",
                "The quick notes pass with very little weight, almost brushing against one another.",
                "A gentle touch lends delicacy to the rapid figures.",
            ),
            "animated": (
                "The quick succession of notes gives the music a lively, animated quality.",
                "There is a buoyancy to the way one note follows close upon another.",
                "The line moves with a lively spring from note to note.",
                "There is a lively swing to the succession of short intervals between notes.",
                "The close spacing of the notes in time gives the music a lively character.",
            ),
            "restless": (
                "The quick succession of notes gives the line a restless energy.",
                "The notes follow one another so closely that the music seems reluctant to pause.",
                "The line presses forward with a restless quality.",
                "There is little room for repose in this quick flow of notes.",
                "The rapid movement has a certain nervous energy.",
            ),
            "playful": (
                "The lightly detached notes give the passage a playful lilt.",
                "The pianist leaves small gaps between the shorter notes, giving the phrase a playful character.",
                "The spaces between the notes give the line a playful bounce.",
                "The music has a light, almost teasing quality as the pianist releases each short note.",
                "There is a sense of play in the gently detached phrasing.",
            ),
            "pensive": (
                "The notes blend over the minor harmony with a pensive softness.",
                "There is a reflective quality to the way the notes blend over the minor harmony.",
                "The line has a pensive sound, its notes joined over a minor harmony.",
                "The blending of sounds over the minor harmony suggests a reflective mood.",
                "There is a touch of melancholy in the gently joined notes.",
            ),
            "energetic": (
                "The firm touch gives the quick movement a vigorous character.",
                "The playing has an energetic quality, each new note arriving promptly and with considerable weight.",
                "The pianist gives the quick notes a firm, energetic touch.",
                "The music moves briskly, with plenty of weight behind the notes.",
                "The quick, firm playing gives the phrase a sense of drive.",
            ),
            "measured": (
                "There is a measured quality to the phrasing.",
                "The pianist shapes the line with a certain restraint.",
                "The line moves with a measured ease.",
                "The phrasing feels restrained.",
                "The pianist gives the music a composed, measured character.",
            ),
        }
        if mood == "wistful" and self.u["opening_contour"] != "descending":
            pairs[mood] = (
                "The gentle touch gives the minor melody a wistful quality.",
                *pairs[mood][1:],
            )
        self.add(self.pick(*pairs[mood]), 0 if p is self.passages[0] else 1)

    def balance(self, p):
        if abs(p["top_balance"]) >= 4 and p["single_pct"] < 93:
            if p["top_balance"] > 0:
                self.once(
                    "balance",
                    self.pick(
                        "The pianist tends to bring out the highest notes of the chords, letting the melody stand clear of the accompaniment.",
                        "In the chords, the pianist generally brings out the upper note. The ear can follow its movement even where the harmony grows full.",
                        "A firmer touch on the highest notes of the chords helps the melody carry.",
                        "A slight emphasis on the upper notes draws the ear to the tune within the chords.",
                        "The highest notes of the chords tend to sing out over the rest of the harmony.",
                        "The upper notes stand out in relief against the more lightly played notes below.",
                    ),
                    1,
                )
            else:
                self.once(
                    "balance",
                    self.pick(
                        "The lower notes often carry more weight than the upper ones, drawing attention to the course of the bass.",
                        "The pianist often leans into the bass, bringing out the lower line.",
                        "The lowest notes tend to sound more firmly than the notes above them.",
                        "A stronger touch in the lower part gives the bass a prominent voice.",
                    ),
                    2,
                )

    def hold(self, p, upper=True):
        h = p["held_top" if upper else "held_bass"]
        if not h or h["intervening_groups"] < 2:
            return
        pitch = _spoken(h["pitch"])
        if upper:
            self.once(
                "hold_top",
                self.pick(
                    f"At one point the pianist holds {pitch} in the upper voice while the accompaniment continues to move beneath it.",
                    f"A sustained {pitch} stands out above the moving lower notes. For a moment the accompaniment carries the rhythm on its own.",
                    f"The melody lingers on {pitch} while the lower line continues beneath it.",
                    f"A sustained {pitch} in the upper voice carries across several notes of the accompaniment.",
                    f"The pianist lets {pitch} ring above a moving lower part.",
                    f"The sound of {pitch} continues in the upper voice as the notes below change.",
                ),
                1,
            )
        else:
            self.once(
                "hold_bass",
                self.pick(
                    f"The bass lingers on {pitch} beneath the moving line.",
                    f"A sustained {pitch} in the bass supports several notes of the upper line.",
                    f"Several notes pass above a sustained {pitch} in the bass.",
                    f"For a moment the lower voice rests on {pitch} while the upper line moves on.",
                    f"The pianist holds {pitch} beneath the moving treble.",
                    f"A long {pitch} in the bass supports a succession of higher notes.",
                ),
                1,
            )

    def harmony_words(self, p, i):
        names = [_chord_words(c) for c in p["chords"]]
        if len(names) >= 2 and "harmonies" not in self.used:
            self.once(
                "harmonies",
                self.pick(
                    f"The early harmonies include {_join(names[:4])}.",
                    f"The harmony draws on {_join(names[:4])}.",
                    f"Chords of {_join(names[:4])} are among the first to emerge.",
                    f"The harmony takes in {_join(names[:4])}.",
                    f"Here the ear can pick out {_join(names[:4])}.",
                    f"The notes come together in harmonies that include {_join(names[:4])}.",
                ),
                1,
            )
        elif i > 0 and len(names) >= 2 and "local_harmony" not in self.used:
            fresh = [n for n in names if n not in self.initial_harmonies]
            if len(fresh) >= 2:
                self.once(
                    "local_harmony",
                    self.pick(
                        f"The harmonies here include {_join(fresh[:2])}, adding a different color to the passage.",
                        f"The colors of {_join(fresh[:2])} come into focus here.",
                        f"There are touches of {_join(fresh[:2])} in the harmony.",
                        f"The piano also outlines {_join(fresh[:2])} in this passage.",
                    ),
                    3,
                )
        if i == 0 and self.k["estimated_key"]:
            raised = self.k.get("raised_seventh")
            if raised and self.k.get("raised_seventh_count", 0) >= 3:
                tonic = _spoken(self.k["tonic"])
                self.add(
                    self.pick(
                        f"The raised seventh, {_spoken(raised)}, lies a semitone below {tonic} and gives the return to the tonic a particular pull.",
                        f"The use of {_spoken(raised)} as a leading tone gives the minor harmony a strong sense of direction toward {tonic}.",
                        f"The {_spoken(raised)} just below {tonic} acts as a leading tone, drawing the harmony back toward the tonic.",
                        f"The raised seventh, {_spoken(raised)}, heightens the pull toward {tonic}.",
                        f"The pianist often sounds {_spoken(raised)}, a semitone below the tonic {tonic}.",
                        f"The raised seventh, {_spoken(raised)}, gives the minor harmony its leading tone.",
                    ),
                    1,
                )
            elif self.k["diatonic_note_pct"] >= 90:
                outside = self.k["chromatic_note_counts"]
                if outside:
                    self.add(
                        self.pick(
                            f"The harmony stays close to the scale of {_spoken(self.k['estimated_key'])}, with occasional touches of {_spoken(next(iter(outside)))}.",
                            f"The notes lie mostly within {_spoken(self.k['estimated_key'])}, with { _spoken(next(iter(outside))) } among the chromatic touches.",
                            f"Much of the writing is diatonic, though {_spoken(next(iter(outside)))} adds a different color.",
                            f"Against the prevailing scale of {_spoken(self.k['estimated_key'])}, {_spoken(next(iter(outside)))} stands out.",
                        ),
                        3,
                    )
                else:
                    self.add(
                        self.pick(
                            f"The entire passage draws on the notes of the {_spoken(self.k['estimated_key'])} scale.",
                            f"The writing stays within the scale of {_spoken(self.k['estimated_key'])}.",
                            f"The harmony uses only the notes of {_spoken(self.k['estimated_key'])}.",
                            f"All the notes fit the {_spoken(self.k['estimated_key'])} scale.",
                        ),
                        3,
                    )
            if self.h["relative_triad_observations"] >= max(3, 0.08 * self.h["matched_groups"]):
                rel = _spoken(self.k["relative_key"])
                self.add(
                    self.pick(
                        f"The harmony also draws on the relative {'major' if self.k['mode']=='minor' else 'minor'}, {rel}.",
                        f"The harmony often touches on {rel}, the relative {'major' if self.k['mode']=='minor' else 'minor'}.",
                        f"The chord of {rel} recurs alongside the tonic.",
                        f"There is also a close affinity with {rel}, whose tonic chord appears repeatedly.",
                        f"The triad of {rel} appears frequently in the harmony.",
                    ),
                    3,
                )

    def transition(self, i, p, prev):
        final = i == len(self.passages) - 1
        where = (
            self.pick(
                "As the close approaches",
                "In the closing phrases",
                "Toward the end",
                "As the piece draws to a close",
            )
            if final
            else (
                self.pick(
                    "As the piece develops",
                    "As the opening gives way to the next passage",
                    "In the phrases that follow",
                    "As the music continues",
                )
                if i == 1
                else (
                    self.pick(
                        "In the middle of the piece",
                        "Around the midpoint",
                        "In the central passage",
                    )
                    if i == len(self.passages) // 2
                    else self.pick(
                        "In the later phrases",
                        "Further on",
                        "As the music continues",
                        "Later in the piece",
                    )
                )
            )
        )
        move = p["entries_per_second"] / max(0.001, prev["entries_per_second"])
        change = p["mean_velocity"] - prev["mean_velocity"]
        top = p["median_top"] - prev["median_top"]
        density = p["chord_pct"] - prev["chord_pct"]
        # Never impose a predetermined climax or slowing at the end.
        if p["mood"] != prev["mood"] and p["mood"] in ("urgent", "relieved"):
            self.character(p)
            return
        if final and 0.8 <= move <= 1.25 and abs(change) < 7 and abs(density) < 12 and abs(top) < 5:
            self.add(
                self.pick(
                    "The music keeps its pace as the last phrase begins.",
                    "The music holds its pace almost to the last note.",
                    "The approach to the ending follows much the same rhythm as the preceding phrases.",
                    "The music carries its earlier pace into the closing phrases.",
                    "The flow of notes continues almost undisturbed as the ending approaches.",
                )
            )
            if p["mood"] != prev["mood"]:
                self.character(p)
            return
        if move > 1.25:
            self.add(
                self.pick(
                    f"{where}, the notes follow one another more quickly.",
                    f"{where}, the shorter spaces between notes give the music fresh momentum.",
                    f"{where}, less time separates one note from the next.",
                    f"{where}, the movement gathers speed.",
                    f"{where}, the rhythm grows busier.",
                    f"{where}, a quicker flow of notes takes over.",
                )
            )
        elif move < 0.8:
            self.add(
                self.pick(
                    f"{where}, the movement broadens and there is more space between notes.",
                    f"{where}, the pianist allows more time between one entry and the next.",
                    f"{where}, the music moves at a more spacious pace.",
                    f"{where}, the notes begin to fall farther apart.",
                    f"{where}, a slower succession of notes leaves more room for each to sound.",
                    f"{where}, the rhythm of the entries relaxes.",
                )
            )
        elif abs(change) >= 7:
            touch = "a firmer" if change > 0 else "a gentler"
            self.add(
                self.pick(
                    f"{where}, the pianist adopts {touch} touch while maintaining much the same pace.",
                    f"{where}, the pace holds steady while the pianist plays with {touch} touch.",
                    f"{where}, {touch} touch changes the character of the line without much change in pace.",
                    f"{where}, the notes arrive at much the same rate, now with {touch} touch.",
                )
            )
        elif abs(density) >= 12:
            phrase = (
                "chords begin to play a larger part"
                if density > 0
                else "the chords become less frequent"
            )
            self.add(
                self.pick(
                    f"{where}, {phrase} in the texture.",
                    f"{where}, {phrase} in the piano writing.",
                    f"{where}, {phrase}, changing the balance between melody and harmony.",
                    f"{where}, {phrase} in the flow of the music.",
                )
            )
        elif abs(top) >= 5:
            self.add(
                self.pick(
                    f"{where}, the upper part settles into a {'higher' if top>0 else 'lower'} register.",
                    f"{where}, the melody moves {'up' if top>0 else 'down'} into another part of the keyboard.",
                    f"{where}, the upper line shifts {'upward' if top>0 else 'downward'}.",
                    f"{where}, the upper part moves {'higher' if top>0 else 'lower'} on the keyboard.",
                )
            )
        elif p["style"] == prev["style"] == "arpeggiated" and "steady_arps" not in self.used:
            self.used.add("steady_arps")
            self.add(
                self.pick(
                    f"{where}, the broken chords continue at much the same pace.",
                    f"{where}, the piano sustains the flow of the arpeggios.",
                    f"{where}, the arpeggios keep their earlier rhythm.",
                    f"{where}, the broken chords maintain their flow.",
                    f"{where}, the figures continue to unfold at much the same rate.",
                )
            )
        else:
            if "steady" not in self.used:
                self.once(
                    "steady",
                    self.pick(
                        f"{where}, the pulse of the music remains much as it was.",
                        f"{where}, the notes continue at a similar pace.",
                        f"{where}, the music keeps its earlier pace.",
                        f"{where}, the flow of the line remains much the same.",
                    ),
                    0,
                )
            else:
                self.add(
                    self.pick(
                        f"{where}, the piano moves between {_spoken(p['low'])} in the bass and {_spoken(p['high'])} at the top of the line.",
                        f"{where}, the music ranges from a low {_spoken(p['low'])} to a high {_spoken(p['high'])}.",
                        f"{where}, the writing extends from {_spoken(p['low'])} below to {_spoken(p['high'])} above.",
                    ),
                    2,
                )
        if p["mood"] != prev["mood"]:
            self.character(p)

    def local_detail(self, p, i):
        style = p["style"]
        if style == "waltz-like":
            self.once(
                "waltz",
                self.pick(
                    "A low note on the first beat and two answering chords higher up give the accompaniment the characteristic lilt of a waltz.",
                    "A bass note followed by two chords gives the music a waltz-like swing.",
                    "The lower note marks the first beat, with a pair of chords answering on the next two. The rhythm has the lilt of a waltz.",
                    "There is a hint of a waltz in the way the bass leads into two higher chords.",
                ),
                0,
            )
        elif style == "interwoven voices":
            self.once(
                "woven",
                self.pick(
                    "The writing has a contrapuntal character. A note held in the treble leaves a lower voice free to move, and the parts exchange roles when the bass comes to rest.",
                    "The voices weave in and out of prominence. Now the treble sustains a note above the moving bass, now the bass holds steady as the treble takes up the motion.",
                    "The bass sometimes moves under a sustained treble note. Elsewhere the upper voice moves over a steady bass.",
                    "There is a contrapuntal quality to the exchange between the two parts, each holding a note while the other moves.",
                    "The melody and bass take turns moving against a held note, lending each a distinct voice.",
                    "The ear moves between two independent lines as the sustained notes pass from one register to the other.",
                ),
                1,
            )
        elif style == "chorale-like":
            self.once(
                "chorale",
                self.pick(
                    "The broad chords move together in a manner reminiscent of a chorale. Each new harmony is given time to sound before the next one enters.",
                    "The measured succession of full chords recalls the movement of a chorale.",
                    "There is a chorale-like breadth to the chords and the spaces between them.",
                    "The pianist plays the chords in broad, measured succession, almost like a chorale.",
                ),
                1,
            )
        elif style == "arpeggiated":
            self.once(
                "arpeggios",
                self.pick(
                    "Broken chords lend the passage a flowing rhythm. Their separate notes trace the harmony across the keyboard.",
                    "The writing takes on a flowing, arpeggiated character. The notes of each chord sound in succession, carrying the rhythm forward through the changes of harmony.",
                    "The rhythm flows through a series of broken chords, with each note contributing to the shape of the harmony.",
                    "The movement comes largely from arpeggios. One note leads to the next through the changing chords.",
                    "The pianist spreads the chords out in time, tracing their notes in a flowing sequence.",
                    "The writing has an arpeggiated quality, the harmony emerging a note at a time.",
                ),
                1,
            )
        elif style == "melody with accompaniment":
            self.once(
                "lyrical",
                self.pick(
                    "The melody takes on a songlike character. Its longer notes carry across several changes in the accompaniment below.",
                    "A more sustained upper voice sings above the moving accompaniment. The difference in the lengths of the notes gives each part its own rhythm.",
                    "Over the shorter notes below, the melody unfolds in longer, more sustained phrases.",
                    "The pianist lets the melody sing, carrying each longer tone over the movement of the lower part.",
                    "The accompaniment keeps moving under a more sustained line, much as it might under a singing voice.",
                    "The writing suggests a song for piano, with the tune sustained above a moving accompaniment.",
                ),
                1,
            )
        elif style == "lyrical":
            self.once(
                "lyrical",
                self.pick(
                    "The melody has a lyrical ease, its steps joined closely enough for the line to sound almost sung.",
                    "The melody seems almost vocal in its smooth movement from one note to the next.",
                    "Closely connected steps give the line a singing quality.",
                    "The line moves so easily by step that the phrasing suggests a singer's legato.",
                ),
                1,
            )
        elif style == "chordal":
            self.once(
                "chordal",
                self.pick(
                    "Much of the writing is chordal. The motion of the highest notes gives the succession of harmonies a melodic shape.",
                    "The highest notes of the chords carry the tune.",
                    "The highest notes trace a melody through the succession of chords.",
                    "Much of the melody is woven into the changing chords.",
                ),
                2,
            )
        elif style == "virtuosic":
            self.once(
                "virtuosic",
                self.pick(
                    "The writing takes a virtuosic turn as the rapid figures travel between widely separated registers.",
                    "The rapid movement across the keyboard lends the writing a virtuosic character.",
                    "The pianist moves quickly between registers in a display of agility.",
                    "There is a flourish of virtuosity in the quick movement from one register to another.",
                ),
                1,
            )
        elif style == "layered":
            self.once(
                "layered",
                self.pick(
                    "The upper and lower parts take turns sustaining a note against the movement of the other, giving the writing a sense of independence between the voices.",
                    "The writing falls into two layers, one moving while the other holds a note.",
                    "The lower voice has room to move under a held note, and at other points the higher voice has the same freedom.",
                    "The parts exchange roles, each in turn moving against the other's sustained notes.",
                ),
                1,
            )
        elif style == "linear":
            self.once(
                "linear",
                self.pick(
                    "Much of the harmony is implied by the course of a single line, with one note following another.",
                    "Single notes predominate, leaving the melody to suggest the underlying chords.",
                    "The line unfolds one note at a time, carrying much of the harmony in its contour.",
                    "A single strand of notes accounts for much of the movement.",
                ),
                2,
            )
        elif style == "mixed":
            self.once(
                "mixed",
                self.pick(
                    "Sometimes the melody stands alone. Elsewhere it forms the upper edge of a chord.",
                    "The pianist alternates single notes with chords, bringing the tune in and out of the harmony.",
                    "The upper line moves between single notes and the tops of chords.",
                    "Full chords alternate with individual notes, changing the weight of the melody as it goes.",
                    "The melody emerges from the chords in short stretches of single notes.",
                ),
                2,
            )
        elif style == "lightly articulated":
            self.once(
                "separated",
                self.pick(
                    "The pianist releases the shorter notes cleanly, giving each its own distinct place in the rhythm.",
                    "Short, clearly separated notes give the rhythm a lightness of touch.",
                    "The shorter notes come away cleanly, with a little space around each one.",
                    "A light, detached touch brings the shorter notes into relief.",
                ),
                2,
            )
        self.balance(p)
        if (
            p["held_top_count"]
            and style != "interwoven voices"
            and (style != "melody with accompaniment" or i > 1)
        ):
            self.hold(p)
        if p["held_bass_count"] and i > 0 and style != "interwoven voices":
            self.hold(p, False)
        with self.independent():
            if p["low_octaves"] >= max(3, p["attack_count"] * 0.07):
                self.once(
                    "low_octaves",
                    self.pick(
                        "Octaves in the bass add weight to the lower part and widen the distance between the outer voices.",
                        "Octaves in the lower register give the bass a firmer outline.",
                        "The pianist reinforces the bass in octaves.",
                        "The bass gains depth from repeated octave doublings.",
                        "At times the lower voice sounds in two octaves at once.",
                    ),
                    2,
                )
            if p["top_octaves"] >= max(3, p["attack_count"] * 0.09):
                self.once(
                    "top_octaves",
                    self.pick(
                        "Doubled in octaves, the upper line takes on a fuller, more ringing sound.",
                        "Octaves reinforce the upper part, helping it stand out against the activity below.",
                        "The upper notes often sound with their lower octaves.",
                        "Octave doubling brings a fuller sound to the upper voice.",
                        "The upper part rings out in octaves above the lower notes.",
                    ),
                    1,
                )
            if p["thirds"] >= 3 and p["sixths"] >= 3:
                self.once(
                    "paired",
                    self.pick(
                        "Thirds and sixths appear between the two highest notes of the chords, filling out the sound just below the melody.",
                        "The upper part is often harmonized in thirds and sixths.",
                        "At the top of the chords, thirds alternate with the more open sound of sixths.",
                        "Thirds and sixths give the upper notes a fuller sound.",
                    ),
                    2,
                )
        if p["broken_example"]:
            ex = p["broken_example"]["notes"]
            if len({_spoken(x) for x in ex}) >= 3:
                self.once(
                    "broken",
                    (
                        self.pick(
                            (
                                "One broken chord unfolds through " + _notes_in_words(ex) + "."
                                if style == "arpeggiated"
                                else "A broken chord sounds in the sequence "
                                + _notes_in_words(ex)
                                + ", its harmony unfolding one note at a time."
                            ),
                            f"The notes {_notes_in_words(ex)} trace the shape of a broken chord.",
                            f"The pianist outlines one harmony with {_notes_in_words(ex)} in succession.",
                            f"In the figure {_notes_in_words(ex)}, the notes of a single chord enter one by one.",
                            f"A short figure on {_notes_in_words(ex)} spreads a chord across four successive notes.",
                        )
                    ),
                    2,
                )
        if p["pedal_extended_pct"] >= 48 and p["mood"] != "warm":
            self.once(
                "pedal",
                self.pick(
                    "The damper pedal lets one sound linger beneath the next. Even after the fingers have moved on, traces of the earlier notes remain in the harmony.",
                    "The pianist makes generous use of the pedal, letting the notes overlap and lending continuity to the changes of harmony.",
                    "The damper pedal carries the resonance of the lower notes into the sounds that follow.",
                    "Generous pedaling joins successive harmonies, leaving a trace of the last chord under the next.",
                    "The pianist lets the sounds overlap under the pedal, softening the boundaries between them.",
                    "With the damper pedal down, notes continue to sound as the fingers move on.",
                ),
                1,
            )
        elif p["pedal_extended_pct"] < 10 and p["detached_pct"] > 50:
            self.once(
                "separated",
                self.pick(
                    "Short releases leave a little silence between notes in the upper part, giving the line a crisp articulation.",
                    "The upper notes often end just before the next ones begin, lending the line a crisp edge.",
                    "A lightly detached touch leaves space between the upper notes.",
                    "The melody has a clean articulation, with audible gaps suggested by the short releases.",
                ),
                2,
            )
        if i and p["soft_pedal_pct"] > 65 and self.passages[i - 1]["soft_pedal_pct"] < 25:
            self.once(
                "soft_return",
                self.pick(
                    "With the soft pedal comes a more muted tone.",
                    "The soft pedal lends this passage a more intimate color.",
                    "The sound grows more muted as the pianist brings in the soft pedal.",
                    "The soft pedal gives the notes a more subdued tone.",
                ),
                2,
            )

    def movement(self, p, i):
        prev = self.passages[i - 1] if i else None
        if prev and p["span"] - prev["span"] >= 9:
            self.once(
                "opening_out",
                self.pick(
                    f"The piano now ranges from a low {_spoken(p['low'])} to a high {_spoken(p['high'])}.",
                    f"The range expands, reaching down to {_spoken(p['low'])} and up to {_spoken(p['high'])}.",
                    f"The music reaches farther across the keyboard, from {_spoken(p['low'])} up to {_spoken(p['high'])}.",
                    f"The distance between the lowest {_spoken(p['low'])} and the highest {_spoken(p['high'])} gives the passage greater breadth.",
                ),
                2,
            )
        elif prev and p["span"] - prev["span"] <= -9:
            self.once(
                "drawing_in",
                self.pick(
                    "The writing draws back into a narrower range.",
                    "The outer parts now draw closer together.",
                    "The range of the writing narrows.",
                    "The music now occupies a smaller part of the keyboard.",
                ),
                3,
            )
        if p["velocity_change"] >= 13:
            self.once(
                "growing",
                self.pick(
                    "The pianist brings out the later notes more strongly as the phrase unfolds.",
                    "The playing gathers weight across the passage, suggesting a gradual crescendo.",
                    "The playing grows more emphatic as the phrase continues.",
                    "A gradual increase in weight gives the later notes a stronger presence.",
                    "The pianist leans more firmly into the later notes, shaping a crescendo.",
                ),
                1,
            )
        elif p["velocity_change"] <= -13:
            self.once(
                "easing",
                self.pick(
                    "The pianist gradually lightens the touch, letting the passage fall away in a diminuendo.",
                    "The later notes are played more gently, allowing the intensity of the phrase to subside.",
                    "The pianist eases the weight of the touch as the passage continues.",
                    "A diminuendo softens the latter part of the phrase.",
                    "The sound gradually recedes as the notes grow quieter.",
                ),
                1,
            )
        runs = p["runs"]
        chrom = runs.get("chromatic")
        step = runs.get("scalar")
        if chrom and chrom["length"] >= 5:
            run, how = chrom, "a semitone at a time"
        elif step and step["length"] >= 5:
            run, how = step, "by step"
        else:
            run = None
        if run:
            motion = "rises" if run["direction"] == "ascending" else "descends"
            a, b = _spoken(run["start"]), _spoken(run["end"])
            dest = f"from {a} to {b}" if a != b else f"from one {a} to another"
            self.once(
                how,
                self.pick(
                    f"In one continuous run the upper line {motion} {how} {dest}.",
                    f"A run in the upper voice {motion} {dest}, moving {how}.",
                    f"One passage {motion} {dest} {how}.",
                    f"The upper part {motion} {dest} in a run that moves {how}.",
                ),
                1,
            )
        alt = p["alternation"]
        if alt:
            if alt["interval"] == 12:
                self.once(
                    "alternating",
                    self.pick(
                        "A quick alternation between two notes an octave apart gives the line a springing rhythm.",
                        "The upper voice moves rapidly back and forth over an octave.",
                        "Two notes an octave apart alternate in a quick figure.",
                        "A quick rocking figure spans an octave.",
                    ),
                    2,
                )
            elif alt["interval"] % 12:
                self.once(
                    "alternating",
                    self.pick(
                        f"The upper part turns repeatedly between {_notes_in_words(alt['notes'])} in a quick alternation.",
                        f"The notes {_notes_in_words(alt['notes'])} alternate rapidly in the upper part.",
                        f"The melody rocks quickly between {_notes_in_words(alt['notes'])}.",
                        f"A rapid figure alternates between {_notes_in_words(alt['notes'])}.",
                    ),
                    2,
                )
        if i and i == max(
            range(len(self.passages)), key=lambda j: self.passages[j]["entries_per_second"]
        ):
            mean = fmean(x["entries_per_second"] for x in self.passages)
            if (
                p["entries_per_second"] > 1.35 * mean
                and p["mean_velocity"] >= max(x["mean_velocity"] for x in self.passages) - 4
            ):
                self.once(
                    "peak",
                    self.pick(
                        "The most active writing coincides with some of the strongest playing, bringing the passage to an expressive peak.",
                        "Here the music reaches a high point, with the strongest playing close to the busiest part of the piece.",
                        "The pianist brings particular force to the busiest passage, giving it the character of a climax.",
                        "The music reaches a climax in the force and speed of the playing.",
                        "The music reaches a peak of activity here, sharpened by the weight of the playing.",
                    ),
                    1,
                )
        if self.t["tempo_changes"] and self.r["grid_supported"]:
            states = self.t["tempo_map"]
            inside = [m["quarter_bpm"] for m in states if p["start"] <= m["at"] < p["end"]]
            if (
                len(inside) >= 3
                and abs(inside[-1] - inside[0]) >= 8
                and (i > 0 or len(self.passages) == 1)
            ):
                if inside[-1] > inside[0]:
                    self.once(
                        "faster",
                        self.pick(
                            "The underlying pulse also quickens, adding to the forward motion of the phrase.",
                            "The pulse quickens beneath the moving notes.",
                            "There is a quickening of the underlying beat as well.",
                            "The tempo rises through this passage.",
                        ),
                        2,
                    )
                elif i == len(self.passages) - 1 or inside[-1] == self.t["min_quarter_bpm"]:
                    self.once(
                        "slower",
                        self.pick(
                            "The underlying tempo slows as well, allowing each change of harmony more time to sound.",
                            "The pulse also slows, giving the chords more time to resonate.",
                            "A gradual easing of the tempo broadens the phrases.",
                            "The underlying beat slows through the passage.",
                        ),
                        2,
                    )

    def returning(self):
        m = self.motif
        if not m:
            return
        orig = "the opening" if m["first_at"] < 0.5 else "an earlier passage"
        where = _literary_distance(m["transposition_semitones"])
        notes = _notes_in_words(m["first_notes"][:4])
        self.add(
            self.pick(
                f"The figure that began with {notes} in {orig} returns {where}, its rhythm still recognizable.",
                f"A familiar turn of the melody comes back {where}. Its first notes recall the sequence {notes} from {orig}, with much the same rhythm.",
                f"The figure from {orig} returns {where}. Its first intervals recall the notes {notes}.",
                f"The melody recalls the figure {notes} from {orig}, repeating its shape {where}.",
                f"A familiar phrase comes back {where}. Its rhythm and intervals recall the figure {notes} from {orig}.",
                f"The pattern first heard in {orig} on {notes} reappears {where}.",
            )
        )
        if m.get("return_entries", 0) >= max(m.get("first_entries", 0) * 1.45, 6):
            self.add(
                self.pick(
                    "This time a busier accompaniment fills the spaces between the notes of the tune.",
                    "The accompaniment moves more freely between the notes of the returning phrase.",
                    "More notes fill the spaces around the returning melody.",
                    "The accompaniment is busier on the return than it was the first time.",
                ),
                1,
            )
        elif m.get("first_entries", 0) >= max(m.get("return_entries", 0) * 1.45, 6):
            self.add(
                self.pick(
                    "Fewer notes intervene between the notes of the tune, which stands out more clearly on its return.",
                    "Less movement in the surrounding parts leaves the tune more exposed.",
                    "The accompaniment thins out around the returning line.",
                    "The return is more spare, with fewer notes beneath the tune.",
                ),
                1,
            )
        if m.get("return_top_octaves", 0) >= m.get("first_top_octaves", 0) + 3:
            self.add(
                self.pick(
                    "Octave doubling gives the returning melody added weight.",
                    "The returning figure gains weight from the octave doublings.",
                    "The pianist reinforces more of the returning tune in octaves.",
                    "Octaves bring the melody into sharper relief on its return.",
                ),
                1,
            )
        dv = m["velocity_difference"]
        ratio = m["duration_ratio"]
        if abs(dv) >= 8 and m.get("return_top_octaves", 0) < m.get("first_top_octaves", 0) + 3:
            self.add(
                (
                    self.pick(
                        (
                            "The pianist brings out the figure more strongly than on its first appearance."
                            if dv > 0
                            else "This time the pianist plays the figure more gently, almost as an echo."
                        ),
                        f"The returning phrase is played {'more firmly' if dv>0 else 'more gently'} than before.",
                        f"The pianist gives the figure {'more' if dv>0 else 'less'} weight on its return.",
                        f"The melody comes back with {'greater' if dv>0 else 'less'} emphasis.",
                    )
                ),
                1,
            )
        elif abs(ratio - 1) > 0.2:
            self.add(
                (
                    self.pick(
                        (
                            "This time the figure unfolds more slowly."
                            if ratio > 1
                            else "The same figure now passes more quickly."
                        ),
                        f"The return takes {'more' if ratio>1 else 'less'} time than the first statement.",
                        f"The figure is {'more spacious' if ratio>1 else 'quicker'} the second time.",
                        f"The rhythm of the figure is {'broader' if ratio>1 else 'more compressed'} on its return.",
                    )
                ),
                2,
            )

    def story(self):
        self.initial_harmonies = {_chord_words(c) for c in self.passages[0]["chords"]}
        motif_index = None
        if self.motif:
            motif_index = max(
                0, bisect_right([p["start"] for p in self.passages], self.motif["return_at"]) - 1
            )
        for i, p in enumerate(self.passages):
            self.paragraph()
            if i:
                self.transition(i, p, self.passages[i - 1])
            if i == motif_index:
                self.returning()
            if (
                i
                and p["style"] in self.spoken_style
                and p["style"] == self.passages[i - 1]["style"]
            ):
                if (
                    p["style"] == "arpeggiated"
                    and p["broken_example"]
                    and p["broken_triads"] >= 3
                    and p["broken_contour"] in ("ascending", "descending")
                    and _notes_in_words(p["broken_example"]["notes"])
                    != _notes_in_words((self.h["broken_example"] or {}).get("notes", []))
                ):
                    notes = p["broken_example"]["notes"]
                    self.once(
                        "arps_again",
                        self.pick(
                            f"One of the broken chords {'rises' if p['broken_contour']=='ascending' else 'falls'} through {_notes_in_words(notes)}.",
                            f"One arpeggio moves {'up' if p['broken_contour']=='ascending' else 'down'} through {_notes_in_words(notes)}.",
                            f"There is {'an ascent' if p['broken_contour']=='ascending' else 'a descent'} through {_notes_in_words(notes)} in one of the broken chords.",
                        ),
                        2,
                    )
                elif (
                    p["held_bass"]
                    and p["held_top"]
                    and "hold_top" in self.used
                    and "hold_bass" in self.used
                ):
                    higher = _spoken(p["held_top"]["pitch"])
                    lower = _spoken(p["held_bass"]["pitch"])
                    if higher != lower:
                        self.once(
                            "two_held",
                            self.pick(
                                f"A sustained {higher} in the treble and, elsewhere, a long {lower} in the bass show how the movement passes between the parts.",
                                f"The treble sustains {higher} at one point, the bass {lower} at another.",
                                f"The moving voice changes places with the sustained one, as in the long {higher} above and the {lower} below.",
                            ),
                            3,
                        )
            self.spoken_style.add(p["style"])
            self.harmony_words(p, i)
            if i == 0 and motif_index != 0 and (self.rng or self.strength):
                self.split_points[len(self.paras) - 1] = len(self.paras[-1])
            self.local_detail(p, i)
            with self.independent():
                if i and i < len(self.passages) - 1:
                    lows = p["low_entries"][:4]
                    if len({_spoken(n) for n in lows}) >= 3 and p["opening_bass_contour"] in (
                        "ascending",
                        "descending",
                    ):
                        motion = "rises" if p["opening_bass_contour"] == "ascending" else "descends"
                        self.once(
                            "bass_walk",
                            self.pick(
                                f"Early in this passage the bass {motion} through {_notes_in_words(lows)}, giving the lower part a clear direction of its own.",
                                f"The bass begins this passage with {_notes_in_words(lows)}.",
                                f"The lower line {motion} through {_notes_in_words(lows)}.",
                                f"The bass gives the phrase direction as it {motion} through {_notes_in_words(lows)}.",
                            ),
                            2,
                        )
                    if p["even_pulse"] and p["broken_triads"] >= 3:
                        self.once(
                            "regular",
                            self.pick(
                                "The changes of harmony are especially easy to follow because the rhythm of the broken chords remains so even.",
                                "Against the regular movement of the arpeggios, each change of harmony stands out.",
                                "The steady rhythm of the broken chords allows the ear to follow the changing harmonies beneath them.",
                                "The even pace of the broken chords makes the changes of harmony easy to hear.",
                            ),
                            2,
                        )
                    if p["wide_steps"] and p["wide_steps"]["length"] >= 5:
                        r = p["wide_steps"]
                        self.once(
                            "leaps",
                            self.pick(
                                f"A succession of leaps carries the upper line {'up' if r['direction']=='ascending' else 'down'} from {_spoken(r['start'])} to {_spoken(r['end'])}.",
                                f"The treble leaps {'up' if r['direction']=='ascending' else 'down'} from {_spoken(r['start'])} to {_spoken(r['end'])}.",
                                f"The upper line moves in leaps from {_spoken(r['start'])} to {_spoken(r['end'])}.",
                            ),
                            3,
                        )
                    if p["widest_span"] >= 36:
                        low = _spoken(p["widest_chord"][0])
                        high = _spoken(p["widest_chord"][-1])
                        if high == low:
                            self.once(
                                "spacing",
                                self.pick(
                                    f"In one especially wide spacing, the same {low} sounds several octaves apart in the bass and treble.",
                                    f"In one chord the pianist doubles {low} across several octaves.",
                                    f"One chord reaches from a low {low} to the same note several octaves higher.",
                                ),
                                3,
                            )
            if i == len(self.passages) - 1 and self.u["events"] >= 12:
                closing = self.u["closing"][-4:]
                if len({_spoken(n) for n in closing}) >= 3:
                    self.add(
                        self.pick(
                            f"The last turn of the upper voice traces {_notes_in_words(closing)}.",
                            f"In the last phrase the upper notes trace {_notes_in_words(closing)}.",
                            f"The upper voice moves through {_notes_in_words(closing)} on its way to the close.",
                            f"The last few notes in the upper part are {_notes_in_words(closing)}.",
                        ),
                        2,
                    )
            self.movement(p, i)
            if i >= 1 and i != motif_index and p["chords"] and (len(self.paras[-1]) < 4):
                local = p["chords"]
                colors = [_chord_words(x) for x in local if x["quality"] not in ("major", "minor")]
                if colors:
                    self.once(
                        "color",
                        self.pick(
                            f"The sound of {_join(colors[:2])} adds tension to the prevailing harmony.",
                            f"Hints of {_join(colors[:2])} give the harmony a sharper edge.",
                            f"The passage takes some of its color from {_join(colors[:2])}.",
                            f"Among the more distinctive chords here are {_join(colors[:2])}.",
                        ),
                        2,
                    )
                elif len(local) >= 2:
                    self.once(
                        "harmony_later",
                        self.pick(
                            f"The pitches of {_chord_words(local[0])} and {_chord_words(local[1])} come together in the course of the passage.",
                            f"The harmony also touches on {_chord_words(local[0])} and {_chord_words(local[1])}.",
                            f"The writing here includes the colors of {_chord_words(local[0])} and {_chord_words(local[1])}.",
                        ),
                        3,
                    )
            if i == 0 and self.r["grid_supported"]:
                counts = self.r["quarter_based_spacing_counts"]
                common = [
                    k
                    for k in ("eighth", "sixteenth", "thirty-second")
                    if counts.get(k, 0) > 0.13 * self.r["attack_groups"]
                ]
                if common:
                    self.add(
                        self.pick(
                            f"Much of the rhythmic movement comes from {_join([k+' notes' for k in common])}.",
                            f"Much of the motion falls into {_join([k+' notes' for k in common])}.",
                            f"The rhythm often moves in {_join([k+' notes' for k in common])}.",
                            f"The piano frequently moves in {_join([k+' notes' for k in common])}.",
                        ),
                        3,
                    )
            # Place individual bass gestures in their observed passage.
            for key in ("bass_repetition", "bass_descent", "bass_pedal_candidate"):
                g = self.gestures[key]
                if not g or not p["start"] <= g["at"] < p["end"]:
                    continue
                if key == "bass_repetition":
                    self.once(
                        "ostinato",
                        self.pick(
                            f"The bass repeats {_notes_in_words(g['notes'])} in an ostinato beneath the upper line.",
                            f"Under the moving upper voice, the bass keeps returning to the pattern {_notes_in_words(g['notes'])}.",
                            f"The bass repeats the figure {_notes_in_words(g['notes'])} beneath the changing upper part.",
                            f"An ostinato takes shape in the bass on {_notes_in_words(g['notes'])}.",
                        ),
                        2,
                    )
                elif key == "bass_descent":
                    self.once(
                        "descent",
                        self.pick(
                            f"The bass descends by step through {_notes_in_words(g['notes'][:5])}.",
                            f"The lower line steps down through {_notes_in_words(g['notes'][:5])}.",
                            f"A descending bass figure moves through {_notes_in_words(g['notes'][:5])}.",
                            f"The bass moves downward by step, tracing {_notes_in_words(g['notes'][:5])}.",
                        ),
                        2,
                    )
                else:
                    self.once(
                        "point",
                        self.pick(
                            f"The bass keeps returning to {_spoken(g['pitch'])} beneath the changing upper notes, suggesting a pedal point.",
                            f"The repeated {_spoken(g['pitch'])} in the bass suggests a pedal point beneath the upper line.",
                            f"A recurring {_spoken(g['pitch'])} anchors the bass as the notes above change.",
                        ),
                        2,
                    )

    def legacy(self):
        """Older feature dictionaries only have overall and third-by-third evidence."""
        self.paragraph()
        a, b, c = self.form["thirds"]
        if self.h["broken_example"]:
            self.add(
                "Broken chords give the music a flowing character. One figure moves through "
                + _notes_in_words(self.h["broken_example"]["notes"])
                + "."
            )
        if self.x["held_upper"]["example"]:
            self.add(
                "The melody occasionally sustains a note while the lower voices move beneath it."
            )
        if self.f["pedals"]["sustain"]["extended_pct"] >= 45:
            self.add(
                "The pianist lets the notes blend under the pedal, giving the playing a warm, resonant quality."
            )
        if b["groups_per_second"] > 1.2 * a["groups_per_second"]:
            self.add(
                "In the middle of the piece the quicker movement lends a new urgency to the playing."
            )
        if self.motif:
            self.returning()
        if c["groups_per_second"] < 0.8 * b["groups_per_second"]:
            self.add("The notes come farther apart as the music approaches its close.")

    def close(self):
        self.paragraph()
        e = self.f["ending"]
        ps = e["held_keys"]
        ch = e["chord"]
        if e["possible_picardy_third"] and ch:
            root = _spoken(ch["root"])
            third = _spoken(ch["pitch_classes"][1])
            self.add(
                self.pick(
                    f"A single note changes the color of the final chord. The {third} above the tonic turns the harmony to {root} major. This Picardy third brings an unexpected brightness to the close.",
                    f"A change of a single scale degree colors the close. With {third} above the tonic, the piano settles on {root} major. This Picardy third brings a touch of brightness to the prevailing minor sound.",
                    f"The pianist closes in {root} major. The change to {third} gives the final chord the brightness of a Picardy third.",
                    f"One note brightens the ending. The {third} over {root} suggests a Picardy third, turning the minor tonic to major.",
                    f"The last chord settles on {root} major, the {third} above the tonic sounding as a Picardy third.",
                    f"A Picardy third colors the final chord. With {third} above the tonic, the music closes in {root} major.",
                )
            )
        elif ch:
            name = _chord_words(ch)
            if self.k["estimated_key"] and name == _spoken(self.k["estimated_key"]):
                self.add(
                    self.pick(
                        f"The piano comes to rest on {name}, bringing the harmony home to the tonic.",
                        f"The final chord of {name} gives the piece a clear sense of return.",
                        f"The final {name} chord has the settled sound of a return home.",
                        f"The music settles back on the tonic, {name}.",
                        f"The last chord restores the sound of {name}.",
                        f"The return to {name} brings the piece to a close.",
                    )
                )
            else:
                self.add(
                    self.pick(
                        f"The notes held at the close outline {name}.",
                        f"The last notes come together in a sonority suggesting {name}.",
                        f"The final chord outlines {name}.",
                        f"The closing notes suggest the harmony of {name}.",
                        f"The piece comes to rest on a chord that suggests {name}.",
                    )
                )
        elif len(ps) == 1:
            self.add(
                self.pick(
                    f"The piano closes on a single {_spoken(ps[0])}.",
                    f"The final note is {_spoken(ps[0])}.",
                    f"The music comes to rest on {_spoken(ps[0])}.",
                    f"At the end only {_spoken(ps[0])} remains under the fingers.",
                    f"The last note is {_spoken(ps[0])}.",
                    f"A single {_spoken(ps[0])} brings the piece to a close.",
                )
            )
        elif len({_spoken(n) for n in ps}) == 1:
            self.add(
                self.pick(
                    f"The final octaves reinforce {_spoken(ps[0])}, leaving the ear to supply the missing third.",
                    f"The piece ends in octaves on {_spoken(ps[0])}, leaving the mode open.",
                    f"The pianist closes with bare octaves on {_spoken(ps[0])}.",
                    f"At the close, {_spoken(ps[0])} sounds in octaves without a third to indicate the mode.",
                )
            )
        else:
            if _spoken(ps[0]) == _spoken(ps[-1]):
                middle = list(dict.fromkeys(_spoken(n) for n in ps if _spoken(n) != _spoken(ps[0])))
                self.add(
                    self.pick(
                        f"The final sonority places {_join(middle)} between two statements of {_spoken(ps[0])}.",
                        f"The closing chord frames {_join(middle)} with {_spoken(ps[0])} in the outer voices.",
                        f"The outer notes of the last chord are both {_spoken(ps[0])}, with {_join(middle)} between them.",
                    )
                )
            else:
                self.add(
                    self.pick(
                        f"The last notes sound together, with {_spoken(ps[0])} in the bass and {_spoken(ps[-1])} above it.",
                        f"The final notes stretch from {_spoken(ps[0])} up to {_spoken(ps[-1])}.",
                        f"The lower voice rests on {_spoken(ps[0])} with {_spoken(ps[-1])} above.",
                        f"At the close, {_spoken(ps[-1])} sounds over {_spoken(ps[0])} in the bass.",
                    )
                )
        span = e["span_semitones"]
        if span >= 24:
            octaves, extra = divmod(span, 12)
            phrase = ("more than " if extra else "") + _word(octaves) + " octaves"
            if _spoken(ps[0]) == _spoken(ps[-1]):
                self.add(
                    (
                        self.pick(
                            (
                                f"From the low {_spoken(ps[0])} to its counterpart in the treble, the final sonority spans {phrase}."
                                if span >= 36
                                else f"The outer notes stand {phrase} apart."
                            ),
                            f"The outer notes of the last chord lie {phrase} apart.",
                            f"The distance between the bass and the highest note is {phrase}.",
                            f"The piano spans {phrase} in the final chord.",
                        )
                    ),
                    1,
                )
            else:
                self.add(
                    self.pick(
                        f"The wide spacing of the last chord leaves {phrase} between bass and treble.",
                        f"The outer voices stand {phrase} apart at the close.",
                        f"The last chord reaches across {phrase}.",
                        f"There are {phrase} between the lowest and highest notes.",
                    ),
                    1,
                )
        held = e["simultaneous_hold_seconds"]
        tail = self.t["sounding_span_seconds"] - self.t["key_span_seconds"]
        if held >= 1.8:
            if tail > 0.15:
                self.add(
                    self.pick(
                        "The pianist sustains the final harmony at length, then allows its resonance to linger under the pedal.",
                        "The final sound lingers, first under the fingers and then under the pedal.",
                        "The pianist holds the closing sound, then lets it linger a little longer under the pedal.",
                        "After a long hold, the pedal carries the sound beyond the release of the keys.",
                        "The sound continues under the pedal even after the pianist releases the long final notes.",
                    )
                )
            elif len(ps) > 1:
                self.add(
                    self.pick(
                        "The pianist lets these notes sound together at length before releasing them.",
                        "The pianist lets the last chord ring.",
                        "The pianist lingers over the last chord, letting its notes blend before they fall silent.",
                        "The pianist gives the closing chord time to settle before releasing it.",
                        "The final harmony rings out for a long moment.",
                    )
                )
            else:
                self.add(
                    self.pick(
                        "The pianist sustains it at length before letting it go.",
                        "The last note is held for a long moment.",
                        "The pianist lingers on the final note.",
                        "The sound is sustained before the key is released.",
                    )
                )
        elif tail > 0.15:
            self.add(
                self.pick(
                    "The pedal lets the last sound linger after the fingers have lifted.",
                    "The last traces of sound linger under the pedal.",
                    "The pianist lets the pedal prolong the ending.",
                    "The resonance outlasts the release of the keys.",
                )
            )
        elif e["release_tail_seconds"] < 0.22 and self.f["pedals"]["sustain"]["coverage_pct"] < 10:
            self.add(
                self.pick(
                    "The pianist releases the last sound quickly, giving the ending a crisp edge.",
                    "A quick release gives the ending a clean edge.",
                    "The last sound breaks off quickly.",
                    "The pianist brings the music to a crisp close.",
                )
            )


def _shuffle_strength(value):
    if isinstance(value, bool):
        return 0.45 if value else 0.0
    if not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError("soft_shuffle must be a boolean or a number from 0 to 1.")
    return float(value)


def _sentences(text):
    """Split for comparison only, preserving decimals and time values."""
    return tuple(part.casefold() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part)


class _History:
    """Short-lived template and wording history for a single batch."""

    def __init__(self):
        self.counts = Counter()
        self.openings = Counter()
        self.previous = set()
        self.documents = set()
        self.grams = Counter()

    def cost(self, text):
        sentences = _sentences(text)
        return sum(self.counts[s] + 2 * (s in self.previous) for s in sentences) / max(
            1, len(sentences)
        )

    @staticmethod
    def _grams(text):
        terms = re.findall(r"\w+", text.casefold())
        return {tuple(terms[i : i + 5]) for i in range(len(terms) - 4)}

    def score(self, text):
        # Normalize by length so an abbreviated caption cannot win just by
        # containing fewer words. Prefer a new opening among similar candidates.
        grams = self._grams(text)
        reused = sum(self.grams[g] for g in sorted(grams)) / max(1, len(grams))
        return (
            text in self.documents,
            self.cost(text) + 0.2 * reused + 0.25 * self.openings[_sentences(text)[0]],
        )

    def remember(self, text):
        sentences = _sentences(text)
        self.previous = set(sentences)
        self.counts.update(sentences)
        self.documents.add(text)
        self.openings[sentences[0]] += 1
        self.grams.update(self._grams(text))


def _renderer(mode, target_words):
    if isinstance(target_words, bool) or not isinstance(target_words, int) or target_words < 200:
        raise ValueError("target_words must be an integer of at least 200.")
    if mode not in ("technical", "literary", "literal"):
        raise ValueError("mode must be 'technical', 'literary' or 'literal'.")
    return _Narrator if mode == "technical" else _LiteraryNarrator


def render_caption(
    features,
    *,
    mode="technical",
    deterministic=True,
    seed=None,
    target_words=620,
    soft_shuffle=False,
):
    """Write one caption from a previously analyzed performance.

    This step uses the feature dictionary only. It does not read a MIDI file,
    modify the dictionary, call a language model or change Python's global RNG.

    Parameters
    ----------
    features : dict
        Complete output of analyze_piano or the second result of describe_piano.
        Can be reloaded with json.load. Keep the dictionary's original key order
        because the most frequent chords and pitches are ranked in that order.
    mode : str, default "technical"
        "technical" describes measurements and musical findings. "literary"
        follows the music in chronological prose with numbers in words.
        "literal" is an alias for "literary".
    deterministic : bool, default True
        Use the preferred wording. Set False to vary sentence construction,
        opening emphasis and the selection of secondary details.
    seed : int, str, bytes or None, optional
        With deterministic=False, a seed reproduces a particular variant for
        the same features, options, Python and captioner version. None samples
        fresh choices. Deterministic rendering ignores this argument.
    target_words : int, default 620
        Approximate upper budget, at least 200. The narrative keeps essential
        statements intact and omits optional detail as needed. Sparse input can
        produce a much shorter text. Small budgets can be exceeded.
    soft_shuffle : bool or float, default False
        False keeps the original order. True gives each eligible local swap
        a probability of 0.45. A number from 0.0 to 1.0 sets it explicitly.
        Only independent statements and paired topical paragraphs may switch
        places. Passage order, opening and close are protected. A short input
        may have no safe swaps. With deterministic=True the ordering is fixed.
        With a seed, changing this option alone preserves the selected wording.

    Returns
    -------
    str
        A title-free caption with a blank line between paragraphs.

    Raises
    ------
    ValueError
        If mode, target_words or soft_shuffle is invalid.
    KeyError
        If a required part of the feature dictionary is missing.

    Examples
    --------
    >>> features = analyze_piano("example.mid")
    >>> text = render_caption(features, mode="literary", deterministic=False,
    ...                       seed=42, soft_shuffle=True)
    >>> print(text.splitlines()[0])  # doctest: +SKIP

    See Also
    --------
    render_variants : Coordinate several drafts to reduce repeated wording.
    """
    narrator = _renderer(mode, target_words)
    return narrator(features, deterministic, seed, soft_shuffle).render(target_words)


def render_variants(
    features,
    count=5,
    *,
    mode="literary",
    seed=None,
    target_words=620,
    soft_shuffle=False,
    candidates=4,
):
    """Produce a batch of differently worded captions for one performance.

    Use this for dataset augmentation or when comparing alternative descriptions.
    Each call starts with an empty history. Later captions favor sentence forms
    that were uncommon in earlier captions. A candidate that repeats a whole
    document is disfavored. Repeated openings, complete sentences and five-word
    sequences also incur a penalty. The same musical material and technical
    facts remain available to every variant.

    Parameters
    ----------
    features : dict
        Unmodified feature dictionary from analyze_piano or describe_piano.
    count : int, default 5
        Number of captions to return, at least one.
    mode : str, default "literary"
        "literary", its alias "literal", or "technical".
    seed : int, str, bytes or None, optional
        Seed for the entire batch. None creates fresh variations. Repeat the
        seed and other arguments to reconstruct the same batch. Increasing count
        does not change earlier items.
    target_words : int, default 620
        Soft word budget per caption, at least 200. See render_caption.
    soft_shuffle : bool or float, default False
        Enable gentle reordering or set its probability. The same protections
        as render_caption apply. No cross-passage shuffling is performed.
    candidates : int, default 4
        Drafts considered per caption. One is fastest. Larger values allow
        more comparisons. Runtime scales with count times candidates.
        The MIDI is never reanalyzed.

    Returns
    -------
    list[str]
        Exactly count captions. The method encourages variety without promising
        unique wording, particularly on very short or repetitive performances.

    Raises
    ------
    ValueError
        If count or candidates is not a positive integer, or a rendering
        option is invalid.

    Examples
    --------
    >>> features = analyze_piano("example.mid")
    >>> captions = render_variants(features, count=4, seed=73, soft_shuffle=True)
    >>> len(captions)
    4
    """
    for name, value in (("count", count), ("candidates", candidates)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    narrator = _renderer(mode, target_words)
    history = _History()
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        drafts = (
            narrator(features, False, rng.getrandbits(128), soft_shuffle, history).render(
                target_words
            )
            for _ in range(candidates)
        )
        chosen = min(drafts, key=history.score)
        history.remember(chosen)
        out.append(chosen)
    return out


def describe_piano(
    source,
    *,
    mode="technical",
    deterministic=True,
    seed=None,
    target_words=620,
    soft_shuffle=False,
    channels=None,
    tracks=None,
    exclude_drums=True,
    onset_ms=38.0,
    pedal_threshold=64,
    detail=False,
):
    """Analyze a solo piano MIDI performance and return its caption and evidence.

    This is the main entry point for Python and Jupyter. It runs analyze_piano
    once and passes its result to render_caption. The same analysis can support
    both modes and as many variants as needed.

    Parameters
    ----------
    source : path-like, bytes, binary file or MIDI.py score
        Path to a .mid or .midi file, raw Standard MIDI File bytes, a readable
        binary stream at its current position, or an absolute-time score.
    mode : str, default "technical"
        "technical" retains numerical details. "literary" and "literal" use
        narrative prose, named notes, interpretation and words for numbers.
    deterministic : bool, default True
        False selects varied wording and optional observations.
    seed : int, str, bytes or None, optional
        Set together with deterministic=False for a repeatable variant.
    target_words : int, default 620
        Approximate page budget, minimum 200. Never pads short performances.
    soft_shuffle : bool or float, default False
        True allows limited local swaps of independent observations. A number
        in [0, 1] controls the probability. The chronology is retained.
        Deterministic mode uses a fixed order for each shuffle setting.
    channels : iterable of int or None, optional
        MIDI channels to include, numbered 0 through 15.
    tracks : iterable of int or None, optional
        One-based note tracks including any conductor track in the numbering.
    exclude_drums : bool, default True
        Omit channel 9. Disable if this channel actually contains piano.
    onset_ms : float, default 38
        Maximum distance in milliseconds from the first note in an attack group.
        Zero only groups notes struck on the same tick.
    pedal_threshold : int, default 64
        Minimum controller value considered down, from 1 through 127.
    detail : bool, default False
        Include per-note times and per-attack harmonic evidence. This increases
        memory and JSON size without changing the caption.

    Returns
    -------
    tuple[str, dict]
        Narrative followed by JSON-compatible measurements, musical estimates,
        passage-level character, assumptions and warnings.

    Raises
    ------
    ValueError
        If the file, selection or rendering options are invalid, or no notes
        survive filtering. See analyze_piano for supported MIDI formats.
    OSError
        If the input cannot be read.
    ImportError
        If Peter Billam's MIDI.py is unavailable for decoding MIDI bytes.

    Examples
    --------
    >>> caption, f = describe_piano("example.mid", mode="literary",
    ...     deterministic=False, seed=7, soft_shuffle=True)
    >>> other_versions = render_variants(f, count=3, seed=9)
    >>> technical = render_caption(f)
    """
    _renderer(mode, target_words)
    _shuffle_strength(soft_shuffle)
    features = analyze_piano(
        source,
        channels=channels,
        tracks=tracks,
        exclude_drums=exclude_drums,
        onset_ms=onset_ms,
        pedal_threshold=pedal_threshold,
        detail=detail,
    )
    return (
        render_caption(
            features,
            mode=mode,
            deterministic=deterministic,
            seed=seed,
            target_words=target_words,
            soft_shuffle=soft_shuffle,
        ),
        features,
    )


def main(argv=None):
    """Run the command-line captioner on one MIDI file.

    Parameters
    ----------
    argv : sequence of str or None
        Arguments after the program name. None reads the command line.
        --vary selects random templates. --seed implies --vary in the CLI.
        --soft-shuffle permits local reordering. --out writes UTF-8 text
        instead of printing. --json saves the analysis for later rendering.

    Returns
    -------
    None
        Run python pianocap.py --help for all available flags.

    Raises
    ------
    SystemExit
        On --help (status 0), invalid arguments or a file error (status 2).

    Examples
    --------
    >>> main(["example.mid", "--mode", "literary", "--vary",
    ...       "--soft-shuffle", "--out", "caption.txt"])  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(
        description="Describe an expressive solo piano performance from MIDI."
    )
    parser.add_argument("midi", type=Path)
    parser.add_argument("--out", type=Path, help="UTF-8 caption path. Default prints to stdout.")
    parser.add_argument("--json", type=Path, help="Write the complete feature dictionary.")
    parser.add_argument(
        "--mode",
        choices=("technical", "literary", "literal"),
        default="technical",
        help="Choose technical analysis or a chronological literary description.",
    )
    parser.add_argument(
        "--soft-shuffle",
        action="store_true",
        help="Allow local swaps of independent statements and topical paragraphs.",
    )
    parser.add_argument("--vary", action="store_true", help="Vary the narrative templates.")
    parser.add_argument("--seed", type=int, help="Reproducible variation. Implies --vary.")
    parser.add_argument("--words", type=int, default=620, help="Approximate page budget.")
    parser.add_argument(
        "--detail", action="store_true", help="Include note and chord observations in JSON."
    )
    parser.add_argument(
        "--onset-ms", type=float, default=38, help="Maximum spread of an attack group."
    )
    parser.add_argument("--pedal-threshold", type=int, default=64)
    parser.add_argument("--channels", type=int, nargs="+", help="0-based MIDI channel numbers.")
    parser.add_argument(
        "--tracks", type=int, nargs="+", help="1-based track numbers, conductor track included."
    )
    parser.add_argument("--include-drums", action="store_true", help="Keep MIDI channel 9.")
    args = parser.parse_args(argv)
    try:
        files = [p.resolve() for p in (args.midi, args.out, args.json) if p]
        if len(set(files)) != len(files):
            parser.error("Input and output paths must be distinct.")
        caption, features = describe_piano(
            args.midi,
            mode=args.mode,
            deterministic=not (args.vary or args.seed is not None),
            seed=args.seed,
            soft_shuffle=args.soft_shuffle,
            target_words=args.words,
            detail=args.detail,
            channels=args.channels,
            tracks=args.tracks,
            exclude_drums=not args.include_drums,
            onset_ms=args.onset_ms,
            pedal_threshold=args.pedal_threshold,
        )
        if args.out:
            args.out.write_text(caption + "\n", encoding="utf-8")
        else:
            import sys

            if hasattr(sys.stdout, "reconfigure"):
                sys.stdout.reconfigure(encoding="utf-8")
            print(caption)
        if args.json:
            args.json.write_text(
                json.dumps(features, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    except (ValueError, OSError, ImportError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
