# Semantic perception: vision, audio, video and audiovisual binding (M6)

**Status:** Implemented as transparent, dependency-free **baseline** encoders behind the existing consent-gated `LocalMediaAdapter`. They are evaluated only on procedural stimuli. No learned recogniser, speech model or natural-media dataset is included.
**Code:** `src/artificial_human/perception/` · **Tests:** `tests/test_semantic_perception.py` · **CLI:** `artificial-human perception-eval [--output PATH]` · **Report:** [benchmarks/semantic-perception.md](benchmarks/semantic-perception.md)

## Scientific question

Can consented image, audio and video input become structured percepts (objects with attributes and relations, sound segments with pitch, tracked events) that drive attention, prediction error, episodic memory and the organism runtime, while staying measurable and privacy-bounded?

Evidence used, and how it is used:

- **Bottom-up salience.** Itti, Koch & Niebur (1998, *IEEE TPAMI* 20:1254) model salience from feature contrast. Here salience is reduced to colour contrast × √area per proto-object and picks a single attention focus.
- **Figure/ground and proto-objects.** Perceptual grouping by similarity and connectedness is long established (Gestalt grouping; review: Wagemans et al., 2012, *Psychol Bull* 138:1172). This is implemented as colour-homogeneous region growing against an estimated background.
- **Pitch from periodicity.** Autocorrelation pitch estimation and its failure modes are reviewed by de Cheveigné & Kawahara (2002, *JASA* 111:1917).
- **Audiovisual temporal binding.** Signals are bound when they fall within a temporal binding window of roughly ±100 ms or more, which varies by person and task (Wallace & Stevenson, 2014, *Neuropsychologia* 64:105). A fixed ±100 ms window is used here.
- **Prediction error and salience.** Surprise-weighted memory encoding is a computational hypothesis consistent with predictive-processing accounts. It is contested as a general theory and is not established as *the* encoding rule.

## What is implemented

| Component | Behaviour |
|---|---|
| `HeuristicVisionEncoder` v2 | Downsamples to ≤ 96 px (bounded CPU). Estimates the background as the median border colour, grows foreground regions that are 4-connected and colour-homogeneous, and reports per-object box, centroid, area, colour name, shape class (rectangular/rounded/irregular), saliency and confidence. Also reports `left_of`/`above`/`contains` relations, global brightness, edge density, dominant colours and an attention focus. |
| `HeuristicAudioEncoder` v1 | 20 ms frames (at most 400 analysed). Classifies each frame as silence (RMS < 0.01), tonal (normalised autocorrelation ≥ 0.7 at the period implied by the zero-crossing rate) or noise. Merges frames into segments with median pitch and reports onsets and loudness. |
| `SpeechRecognizer` | A pluggable protocol. The default `UnavailableSpeechRecognizer` returns `status="unavailable"` and never invents a transcript. |
| `VideoAnalyser` | Samples ≤ 32 frames evenly. Reports motion energy, scene cuts (colour-histogram distance > 0.5), greedy same-colour nearest-centroid tracks that reset at cuts, and appear/disappear/move/cut/motion-onset events. Track IDs are anonymous. |
| `PerceptionService` | Every input first passes `LocalMediaAdapter`, which checks explicit, expiring, budgeted grants. Adds rate limits (vision ≤ 10 fps, video ≤ 30 fps, audio ≥ 100 ms apart), a bounded observation deque, and per-modality prediction error that sets salience. Writes episodic memory only when given an owner ID and a personal-memory consent ID. Optionally projects compact features into the `ContinuousOrganismRuntime` queue. Revocation and session end also delete derived memories. |
| `bind()` | Pairs audio onsets with visual events inside a window, fuses the time with confidence weighting, and reports unbound events and missing modalities. |

Privacy and safety:
- No device is opened. Media arrives only as explicitly supplied buffers.
- Raw bytes are never stored; a test walks every observation looking for `bytes` objects.
- Nothing identifies a person, face or speaker.
- The perception service is **not** exposed through the HTTP API in this phase. The existing owner-authenticated identity flow keeps camera frames in the browser.
- Every output is labelled `predicted`.

## Evaluation

The stimuli are procedural: flat dark backgrounds with 0–3 solid discs or rectangles of eight colours, sequences of silence, pure tones (200–900 Hz) and white noise, and 12-frame clips in which a disc moves and then a scene cut follows.
- Dev seeds 0–29 were used during development. They revealed the nested-object merge, which was fixed by colour-homogeneous growing (vision v1 → v2).
- Eval seeds 1000–1059 were run **once**, after the encoders were frozen.

| Measure (eval) | Result | Baseline / ablation |
|---|---|---|
| Object count accuracy | 1.00 | majority-count baseline 0.15; **pixel-shuffled input: detection recall 0.00** (count 0.22, from empty scenes only) |
| Colour / shape / left-right accuracy | 1.00 / 1.00 / 1.00 | chance 0.125 / 0.5 / 0.5 |
| Audio frame-label accuracy | 1.00 | within-clip majority label 0.53 |
| Pitch error (median relative) | 0.8% | — |
| Onset F1 (±40 ms) | 1.00 | — |
| Video cut / track count / direction | 1.00 / 1.00 / 1.00 | — |
| AV binding (12 offsets, ±100 ms window) | 1.00 | — |

Robustness and failure modes (eval seeds 1000–1029):

| Condition | Result |
|---|---|
| pixel noise SD 25 | count 0.87, shape 0.86, colour 1.00 |
| pixel noise SD 40 | **count 0.13** (noise forms spurious regions), shape 0.56 |
| audio background noise amplitude 0.02 / 0.05 | **frame labels 0.70 / 0.69, onset F1 0.56**: silences are labelled noise because the silence threshold is fixed |

**Interpretation.** On clean procedural stimuli the full chain (consent → encoders → events → prediction error → memory → runtime) works and is measurable. The shuffle ablation shows the vision result depends on spatial structure. The perfect clean scores reflect easy stimuli, not perceptual competence. Fixed thresholds fail quickly under noise, which is the main thing to improve next.

## Not implemented (blocked or deferred)

- Learned object/scene recognition, open-vocabulary labels and natural-image evaluation. These need a chosen on-device model, a licence review and a dataset.
- Speech recognition. This needs an on-device ASR model (e.g. a Whisper-family model) as an optional extra, and an audio retention policy.
- Browser camera and microphone capture into this service. This needs an authenticated API route, payload limits and a UI consent flow. The existing Control Room camera preview stays local and is unchanged.
- An adaptive noise floor and an adaptive background model.

## Next steps

1. Adaptive thresholds: an audio noise-floor estimate and robust vision background statistics. Re-evaluate on new held-out seeds.
2. An optional learned vision encoder behind the `VisionEncoder` protocol, compared with this baseline on a licensed natural-image subset.
3. An authenticated, rate-limited API route plus Control Room consent UI for live, explicitly started capture.
