# pianocap
## Stand-alone, advanced, expressive solo piano performance MIDI captioner

<img width="1536" height="1024" alt="pianocap" src="https://github.com/user-attachments/assets/9a0da298-3922-45a2-8433-0148ab6c1e73" />

***

## Install and usage guide

```sh
!pip install -U pianocap
```

Alternativelly, you can use Python 3.10 or later with the included MIDI.py beside pianocap.py. There are no additional dependencies. Examples below assume your working directory is the extracted folder.

***

### Several descriptions of one performance

```python
from pianocap import analyze_piano, describe_piano, render_caption, render_variants

features = analyze_piano("example.mid")
captions = render_variants(
    features, count=5, mode="literary", seed=42, soft_shuffle=True
)
print(captions[0])
print(captions[1])
```

Use `render_variants` for a group of captions that should sound different from one another. Each batch remembers previously used sentences and gives preference to alternatives. It also compares opening sentences and repeated five-word phrases. All choices come from the same analysis. Musical facts, pitch sequences and specialist terms may naturally recur. Very short inputs have fewer meaningful alternatives.

The batch defaults to literary mode. The other functions retain their technical default. Set `candidates=1` to minimize generation time, or leave the default of four drafts per caption for more choice. Omit the seed for fresh results. With the same seed, options, software version and input the batch is repeatable. Calls share no hidden history. A second call starts a new batch.

***

### One caption

```python
text, features = describe_piano(
    "example.mid", mode="literary", deterministic=False,
    soft_shuffle=True, seed=42
)
print(text)

# Switch styles without reanalyzing the MIDI.
technical = render_caption(features)
standard = render_caption(features, mode="literary")
fresh = render_caption(features, mode="literary", deterministic=False)
```

| Option | Effect |
| --- | --- |
| `soft_shuffle=False` | Default order. No local swaps. |
| `soft_shuffle=True` | Allow each eligible local swap with probability 0.45. |
| `soft_shuffle=0.2` | A lighter touch. Any value from zero to one is accepted. |
| `soft_shuffle=1.0` | Always swap eligible neighboring pairs, at most one place per item. |
| `deterministic=True` | Preferred wording. If shuffling is enabled, its order is fixed. |
| `deterministic=False` | Vary phrasing, sentence structure and optional details. |
| `seed=42` | Repeat a single variant when deterministic is False, or a whole batch with render_variants. |

Shuffling preserves the first gesture, the order of musical passages, motif returns, the ending and the links between related sentences. It can swap two observations of the same passage. In literary mode two substantial paragraphs on the harmony and texture of the opening can exchange places. The technical account may also swap the rhythm and dynamics paragraphs. An excerpt with no eligible pairs can stay unchanged. With a fixed seed in `render_caption`, enabling soft shuffling alone leaves the selected wording intact.

For a quick comparison, read `example_variants.txt`. It contains three complete captions made with the same analysis, seed 42 and soft shuffling. The public functions include detailed docstrings. In Jupyter, run `describe_piano?`, `analyze_piano?`, `render_caption?` or `render_variants?`. In a script or the Python console, use `help(render_variants)`.

***

### Literary descriptions

The default `mode="technical"` preserves the original caption style. Both `mode="literary"` and `mode="literal"` select the new style. The literary renderer tells the story in performance order and spells out numbers, musical intervals, note names and chords. It leaves measurements and timestamps in the dictionary. It can still use a feature dictionary saved by version one, with fewer passage-specific details. Analyze the MIDI again for the full set of observations.

```shell
python pianocap.py example.mid --mode literary --out story.txt --json observations.json
python pianocap.py example.mid --mode literary --vary --soft-shuffle
python pianocap.py example.mid --mode literal --seed 42
```

Compare `example_literary.txt`, `example_literary_variant.txt` and `example_caption.txt`. All three describe the same performance. The file `example_features.json` contains the shared evidence.

### Interpreting emotion and style

The `character` dictionary includes `styles`, `emotional_arc`, `closing_color` and a chronological list of `passages`. In each passage, `mood`, `style` and `cues` explain the interpretation. Values such as `mean_velocity`, `entries_per_second`, `held_top`, `soft_pedal_pct`, `top_octaves` and `broken_example` let you inspect the underlying evidence.

The analyzer divides substantial performances into up to five passages, favoring nearby changes in pace, register, intensity, spacing and chord size. The boundaries are approximate listening landmarks. A long final chord is excluded from calculations of the local pace of new entries. Recurring figures are compared for their rhythm, transposition, emphasis, octave reinforcement and the activity between melody notes.

These are musical interpretations. For instance, a passage that grows firmer and quicker can suggest urgency. A waltz-like reading requires triple meter and a repeated pattern of low notes followed by two higher chords. The code does not identify the composer's intentions, the performer's feelings, an exact genre or historical period. Velocity calibration and the way a performance was captured can affect the result. The original measurements are available whichever mode you choose.

***

###  Technical descriptions


```shell
python pianocap.py example.mid
python pianocap.py example.mid --out caption.txt --json features.json --detail
python pianocap.py example.mid --seed 42 --out another.txt
python -m unittest -v
```

The test of an intentionally truncated file can produce a warning from MIDI.py. The example is an original 36-bar performance generated by `make_example.py`. Compare `example_caption.txt` and `example_variant.txt` with `example_features.json`. The text files are UTF-8. The example uses D minor, changing tempos, dynamic contrasts, pedaling, a variation on the opening and a major tonic at the close.

***

### Python and Jupyter

```python
from pianocap import describe_piano, analyze_piano, render_caption
from pprint import pprint

caption, features = describe_piano("example.mid", detail=True)
print(caption)
pprint(features["tonality"], sort_dicts=False)
pprint(features["ending"], sort_dicts=False)

# Reuse one analysis for multiple captions.
fresh = render_caption(features, deterministic=False)
repeatable = render_caption(features, deterministic=False, seed=42)
variants = [render_caption(features, deterministic=False, seed=i) for i in range(5)]
```

The default produces a consistent caption. Set `deterministic=False` for variation. A local random generator selects sentence templates and secondary observations. A seed reproduces the same choices with the same code and interpreter. In Python, a seed is used only in variation mode. At the command line, `--seed` implies `--vary`. Very short or sparse inputs have fewer alternatives.

The input may be a path, MIDI bytes, a binary stream or an absolute-time score produced by Peter Billam's `MIDI.midi2score`. Convert any delta-time opus with `MIDI.opus2score` first. Use the original ticks and tempo map to preserve musical subdivisions. The file reader supports synchronous Standard MIDI File types 0 and 1 with ticks per quarter note. It rejects independent type 2 sequences and SMPTE time divisions.

| Argument | Default | Meaning |
| --- | --- | --- |
| `target_words` | 620 | Soft page budget. The renderer keeps whole sentences. Sparse pieces receive shorter narratives. |
| `detail` | False | Include each attack, its notes, channel, track, timing, release, estimated sustain end, chord observations and broken figures. |
| `channels` | None | Keep these zero-based channel numbers, for example `[0, 1]`. |
| `tracks` | None | Keep these one-based note tracks, counting the conductor track. Global timing and matching controllers remain available. |
| `exclude_drums` | True | Skip channel 9, the conventional General MIDI percussion channel. Disable for piano recorded there. |
| `onset_ms` | 38 | Maximum distance from the first onset in a chord group. Use 0 for exactly simultaneous attacks. Lower it if fast runs merge. |
| `pedal_threshold` | 64 | Minimum controller value counted as down. |

***

### Reading the features

- **source** identifies tracks, channels, General MIDI programs, skipped notes and warnings. The analyzer assumes solo piano. Select the piano tracks explicitly for mixed files. It ignores title, lyrics and artist metadata.
- **timing** integrates the tempo map across tracks, including changes inside held notes. Quarter-note BPM comes from the file. In the absence of an explicit tempo, elapsed time uses the MIDI default of 120 BPM. A missing meter stays unknown. Times are relative to the first selected attack. Earlier metadata can have negative offsets. The separate key and sounding spans exclude leading silence.
- **tonality** ranks 24 major and minor candidates by correlation with Krumhansl–Kessler pitch profiles, using note durations and contextual bonuses for bass emphasis, boundaries and the signature. The scores are ranking aids, not probabilities. Weak evidence leaves the estimate unset. Minor-scale coverage uses natural minor. The raised seventh is tracked separately. Spelling uses one global key context, so local changes of key can require different enharmonics.
- **register**, **opening** and **ending** give named pitches, range, boundary sonorities and release timing. Middle C is C4. The closing chord uses the keys still down at the completion of the final attack. A possible Picardy third requires a supported minor key, repeated minor tonic observations and a complete major tonic at the end.
- **harmony** matches complete pitch-class sets on attacks or, for sparse entries, among overlapping keys. Counts describe observations. An overlap can produce a passing sonority. Ambiguous sets include alternative readings. Chords with omitted tones may go unidentified. Pedal tails stay out of chord matching. Adjacent changes and recurring progressions are local estimates.
- **lines** tracks the highest and lowest new attacks that reach the edges of the held texture. They may cross between voices. Hand assignments and fingering remain unknown. A returning figure requires the same signed intervals and similar relative timing across nonoverlapping passages. Scales can also meet that test.
- **texture**, **rhythm** and **gestures** describe chords, spacing, octave doubling, bass patterns, sustained lines, runs, attack intervals and articulation. Grid checks gate rhythmic labels. A fixed MIDI clock need not indicate a steady musical pulse. Beat-relative features assume the meter event is on a downbeat.
- **dynamics** and **form** compare note-on velocities and activity across equal time windows and thirds. Gradual changes require at least three windows of consistent motion. MIDI velocity is a proxy for emphasis. These comparisons do not establish written dynamics or formal section boundaries.
- **pedals** reports sustain, sostenuto and soft-pedal data. Only CC64 extends notes in the model, per channel until release, same-key restrike or file end. Coverage is the union of down intervals clipped to the key span. Intermediate controller values are counted. Acoustic decay, half-pedaling depth and sympathetic resonance cannot be recovered precisely from these events.
- **interpretation** summarizes assumptions. With `detail=True`, inspect `attacks` and `harmony["observations"]` for the underlying data.

***

### Caption a directory incrementally

The following example appends one JSON object per input file, including failures, so one unreadable file does not stop the job. Start with a new output path on each run to avoid duplicate rows.

```python
import json
from pathlib import Path
from pianocap import describe_piano

root = Path("piano_midis")
with open("captions.jsonl", "a", encoding="utf-8") as out:
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".mid", ".midi"}:
            continue
        row = {"path": str(path.relative_to(root))}
        try:
            text, features = describe_piano(path, mode="literary", deterministic=False, seed=row["path"])
            row.update(caption=text, features=features)
        except (ValueError, OSError, TypeError) as exc:
            row["error"] = str(exc)
        out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        out.flush()
```

***

### Included parser

The included [MIDI.py version 6.7](https://peterbillam.gitlab.io/miditools/free/MIDI.py) is the unmodified Python module by Peter J. Billam, copyright 2009 Peter J. Billam. Its Apache License 2.0 is included in `LICENSE-MIDI.txt`. Keep the parser beside the captioner or place it on your Python import path.

***

### Attribution

* pianocap was passionately vibe-coded with OpenAI Astra 6.3 AI model

* Artwork was generated using OpenAI Astra 6.3 image AI model

***

### Project Los Angeles
### Tegridy Code 2026

