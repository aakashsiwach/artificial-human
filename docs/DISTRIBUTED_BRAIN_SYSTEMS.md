# Distributed brain research systems

**Status:** Integrated computational research prototype. This is not a biologically faithful
human-brain simulation and does not establish consciousness, sentience, or clinical capability.

The `DistributedBrain` subsystem is connected to `OrganismLoop.tick`. Each organism
cycle now advances the following bounded modules and exposes their state in the tick result
and organism snapshot.

## Seven implementation areas

1. **Large-scale recurrent cortex** — five coupled visual, auditory, somatosensory,
   association and prefrontal fields. Each field has recurrent excitation, adaptive
   inhibitory feedback and one-cycle delayed long-range projections. History and queues
   are bounded; area activity and ablations can be measured.
2. **Interacting thalamic nuclei** — LGN, MGN, VPL, VPM, pulvinar, mediodorsal and
   reticular populations. Modality-specific relay activity, arousal modulation and
   reticular competition produce bounded dynamic gates.
3. **Hippocampal separation/completion** — dentate-inspired sparse deterministic codes
   separate input patterns; a bounded CA3-like trace store performs similarity-based
   pattern completion and reports mismatch/interference signals.
4. **Basal-ganglia loops** — direct/D1 and indirect/D2 value channels compete through
   an STN/GPi-inspired output stage. Reward prediction error updates bounded action values.
5. **Cerebellar closed-loop learning** — feature eligibility traces update bounded
   parallel-fibre-like weights from a teaching error. The organism loop feeds normalized
   task reward into the model every cycle and exposes prediction errors and update counts.
6. **Sleep-stage consolidation** — wake, NREM1, NREM2, NREM3 and REM states have
   different replay budgets and phase windows for slow oscillation, spindle and ripple
   events. Replay is disabled unless explicit synthetic replay consent is enabled.
7. **Neural activity/connectome validation** — provenance-required manifests preserve
   dataset ID, species, source URL, license, modality and citation. Typed activity and
   directed-edge records are validated; activity MAE/Pearson correlation and connectome
   edge precision/recall/F1 are computed. This is an adapter/evaluation harness for
   externally supplied data, not a claim that a specific external dataset has already
   been downloaded or benchmarked in this repository.

## API

- `DistributedBrain.process(modality, features, salience=..., arousal=...)`
- `DistributedBrain.learn_feedback(features, reward, action_index=...)`
- `DistributedBrain.sleep_cycle(SleepStage.NREM3)`
- `DistributedBrain.snapshot()` and `reset()`
- `NeuralDatasetValidator.validate_activity(manifest, records)`
- `NeuralDatasetValidator.validate_connectome(manifest, edges)`
- `NeuralDatasetValidator.compare_activity(observed, predicted)`
- `NeuralDatasetValidator.compare_connectomes(reference, model)`

## Validation and evidence boundaries

Unit tests cover recurrent propagation and queue bounds, thalamic relay interaction,
sparse hippocampal encoding and cue completion, direct/indirect action competition,
cerebellar error reduction, consent-gated sleep replay, provenance validation and
dataset-comparison metrics. The integration test exercises the modules through the
organism loop.

Real-data evaluation must select a named dataset with a compatible species, acquisition
modality, temporal resolution, region mapping, license and citation. The harness reports
the species instead of silently treating fly, fish, mouse or other connectomes as a
human connectome. Synthetic fixtures are software tests only and must never be cited as
biological validation.

All values are deterministic computational abstractions. The nucleus labels and
circuit motifs are hypotheses used to organize experiments; they are not claims of
cell-type, anatomical-scale or physiological fidelity. No external dataset is fetched,
no raw human subject data is included, and no physical actuator is connected.
