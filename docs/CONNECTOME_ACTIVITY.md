# Neural activity, forecasting and structure/activity alignment (M3)

**Status:** Implemented and evaluated on a deterministic **simulated** recording. No biological activity dataset (ZAPBench or Fish Fire&Wire) has been ingested.
**Code:** `src/artificial_human/connectomics/{activity,forecasting,alignment}.py`, fixture in `fixtures.py` · **Tests:** `tests/test_connectome_activity.py` · **CLI:** `artificial-human activity-eval [--output PATH]` · **Report:** [benchmarks/connectome-activity-forecasting.md](benchmarks/connectome-activity-forecasting.md)

## Scientific question

Can recorded neural activity be represented, forecast and linked to the structural wiring of the same animal, without confusing measurements with model predictions and without cross-specimen joins?

Evidence and references:

- **ZAPBench** (Lueckmann et al., 2025, ICLR, "ZAPBench: A Benchmark for Whole-Brain Activity Prediction in Zebrafish"). Whole-brain light-sheet calcium imaging of larval zebrafish (~70,000 segmented neurons) in several stimulus conditions. Forecasting is scored by per-step MAE over contiguous held-out segments. Simple baselines (mean, persistence/"stimulus" baselines, linear models) are competitive at short horizons. This module copies its *evaluation design*, not its data or results.
- **Same-specimen structure/activity.** Functional imaging followed by EM of the same animal is what makes cell-level structure→function claims possible. Examples are the MICrONS functional-connectomics project (MICrONS Consortium, 2025, *Nature* 640:435) and the Google/Janelia zebrafish "Fire&Wire" programme described in the [research dossier](GOOGLE_RESEARCH_NEURAL_MAPPING_CONNECTOMICS_DOSSIER.md). Registration between imaging and EM is imperfect, so correspondences carry a confidence score and some cells stay unmatched.
- **Competing view.** Activity can be forecast well by models that ignore structure, and structure underdetermines dynamics (Bargmann & Marder, 2013). Coupling learned by a forecaster is statistical, not causal connectivity.

## Computational design

| Contract | Rule enforced in code |
|---|---|
| `ActivityRecording` | Holds `observed`, `synthetic` or `simulated` signals only. `predicted` evidence is rejected. `simulated_rate` must carry `simulated` evidence. Finite values, unique cells, a bounded value budget (5M), and epochs inside the recording. Preprocessing is a `Transformation` history. |
| `ActivityForecast` | Always `predicted`. Carries model, version, split checksum and context end frame. |
| `temporal_split` | Contiguous train/validation/test segments with guard gaps of at least `context + horizon` frames. Evaluation refuses splits whose gap is smaller than the window. |
| Forecasters | `mean`, `persistence`, `linear_ar` (per-cell ridge AR), `linear_var` (multivariate ridge AR over all cells). Pure Python. Fitting reads the training segment only (tested by corrupting non-training frames). |
| `StructureActivityAlignment` | Refuses a different specimen or dataset version. One-to-one matches with confidence and review state. Unmatched ROIs *and* unmatched neurons are kept. Versioned and checksummed. |

### Simulated fixture and parameterisation profile

`simulated_activity_from_connectome()` runs a linear rate model on the synthetic connectome's own specimen. The structure→dynamics mapping is written down in `SIMULATION_PROFILE` and is an **assumption**:

- weight = sign(pre) × contact_count / (1.6 × the largest per-cell sum of incoming contacts);
- the sign is negative for presynaptic `interneuron` cells, which is assumed rather than measured;
- leak 0.3, Gaussian noise SD 0.05, exogenous drive of 1.0 to the `input` region in alternating 50-frame stimulus epochs;
- neuron `h` is not imaged, and an extra noise-only ROI `roi-x` has no structural partner.

## Result (fixed seeds 7, 11, 23; context 4, horizon 8; 28 test windows per seed)

| Model | Mean MAE (7 / 11 / 23) | Step-1 MAE (7 / 11 / 23) |
|---|---|---|
| mean | 0.289 / 0.288 / 0.287 | 0.287 / 0.285 / 0.287 |
| persistence | **0.100** / 0.100 / 0.097 | 0.062 / 0.060 / 0.061 |
| linear_ar | 0.107 / 0.103 / 0.100 | 0.060 / 0.053 / 0.058 |
| linear_var | 0.103 / **0.099** / **0.097** | **0.054** / **0.051** / **0.053** |

What the numbers show:

1. Every model that uses context beats the context-free mean by about 3×.
2. Cross-cell coupling helps. `linear_var` beats per-cell `linear_ar` on every seed and clearly beats persistence at step 1.
3. **Averaged over the horizon, `linear_var` does not reliably beat persistence.** It wins narrowly on 2 of 3 seeds and loses on seed 7. The errors grow with horizon because the stimulus switches on and off outside the network and no forecaster is given it. This matches ZAPBench's observation that persistence-style baselines are hard to beat. The next model should get the stimulus as an input, rather than having its parameters tuned on the test segment.

## What this does not do

- It ingests no real recordings. ZAPBench data access, licence and storage budget still need checking before a bounded subset is added.
- It has no motion correction, segmentation or spike/event inference. Those steps belong upstream and would appear as `Transformation` records.
- It does no learned (deep) forecasting and makes no claim about causal connectivity.
- It does no automatic registration. Matches in tests come from the fixture's ground truth.

## Next steps

1. Add a stimulus-conditioned linear baseline, comparing it on the validation segment only.
2. Ingest a bounded, licence-verified ZAPBench subset as an `observed` `delta_f_over_f` recording, with its published splits.
3. Phase 4: proofreading/annotation ledger; then Phase 5: graph→LIF profile with shuffled/disconnected controls.
