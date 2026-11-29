# Top-level brain architecture integration

**Status:** Implemented first integrated coordination slice; research prototype, not a biological brain simulation.  
**Reference:** `docs/BRAIN_RESEARCH_IMPLEMENTATION_MATRIX.md`, `docs/GOOGLE_RESEARCH_NEURAL_MAPPING_CONNECTOMICS_DOSSIER.md`, and the evidence/analogy rules in the research matrix.

## What this change implements

- A bounded `BrainArchitecture` coordinator connected to every `OrganismLoop.tick`.
- Explicit network correspondence records mapped to named visual/auditory relay and cortical areas, prefrontal and parietal subdivisions, hippocampal fields, basal-ganglia nuclei, cerebellar nuclei, brainstem nuclei, and language-related cortical regions, including visual and auditory processing, thalamocortical routing, attention, executive/working memory, hippocampal memory, basal-ganglia action selection, cerebellar prediction, brainstem/homeostatic regulation, affective valuation, language/social cognition, autonomic/interoceptive processing, and sleep/consolidation.
- Atlas identifier validation at construction. Networks with missing anatomy identifiers are excluded and reported rather than silently linked to invented structures.
- Modality-to-network routing for vision, audition, touch, proprioception, interoception, memory, sleep and language.
- Bounded activity history, event counters, uncertainty metadata, and a reset operation.
- Per-cycle network routing is returned in the organism tick result and included in its snapshot.
- Typed inter-network messages travel through a bounded, one-cycle-delayed queue with explicit delivery sequencing and dropped-message accounting under backpressure.
- A smoothed, bounded global modulation controller tracks reward-prediction error, surprise, uncertainty and salience; its learning gate modulates action-policy updates and its attention gain modulates sensory salience.
- Brainstem-inspired arousal/vigilance/sleep-pressure state and a finite support-budget controller (energy, oxygen, perfusion and buffering) are updated in every organism cycle and exposed in snapshots. These are explicit simulation abstractions, not physiological models.
- A bounded cross-tick multisensory evidence window fuses recent vision, audition, touch, proprioception and interoception estimates through the existing reliability- and common-cause-aware integrator; stale cues expire after two timestamp units.
- Global learning modulation now gates synaptic plasticity during both sensory-driven LIF experience and recurrent propagation, in addition to gating action-policy learning.

## Important interpretation

The coordinator emits routing metadata, confidence-weighted candidate activations and typed inter-network messages. The global modulation variables are computational control signals, not neurotransmitter concentrations. It does **not** emit biological neural firing, implement a thalamocortical circuit, or prove that a named brain region's function has been reproduced. Existing computational systems (LIF substrate, population encoder, attention, working memory, action selection, prediction, episodic memory and sleep proposals) remain distinct modules with their own validation.

Anatomical structures are taken from the versioned local atlas. The atlas is structural metadata; its existence is not evidence that the associated circuit is simulated. The whole human connectome is not present. Fly/zebrafish connectomics datasets and synthetic connectomes must not be represented as a human connectome.

## Next implementation work within this architecture

1. Extend delayed inter-network queues with cancellation, priority policies, modality synchronization and recurrent-cycle stability controls.
2. Expand modality-specific sensory encoders and permission/provenance contracts across all live input adapters; the organism numeric-event path now performs bounded cross-tick cue fusion.
3. Add recurrent thalamocortical and cortico-cortical subnetworks with measurable delay, excitation/inhibition, ablation and stability tests.
4. Extend modulation into sleep scheduling and compare fixed-gain/no-modulation baselines; do not label computational control signals as dopamine/serotonin biology.
5. Extend hippocampal pattern separation/completion into replay and cortical semantic consolidation with interference and delayed-recall evaluations.
6. Expand motor, cerebellar and basal-ganglia pathways using closed-loop simulated tasks and held-out dynamics.
7. Expand brainstem/autonomic and interoceptive computational models with circadian and sleep-stage experiments; no physical actuation or medical inference.
8. Validate glial/vascular/metabolic support abstractions against explicit resource-constrained baselines and measurable coupling.
9. Validate against connectomics/activity datasets only where licenses, data provenance, species, scale and task definitions support the comparison.
10. Keep every claim tied to a baseline, ablation, confidence interval where applicable, and documented failure mode.

## Non-goals and safety

This prototype does not claim consciousness, sentience, human-level cognition, medical capability, or biological equivalence. No autonomous code mutation, unreviewed self-modification, biometric identity inference, or physical actuation is introduced.


## Adaptive motor prediction feedback

The organism action cycle now feeds the selected bounded motor command and
current simulated velocity into the adaptive forward model. Its predicted next
velocity is compared with the simulated body's observed next velocity, and the
resulting prediction error updates the model through the existing bounded,
optionally delayed feedback path. Prediction, observation, update status and
model counters are exposed in the cycle result and snapshot. This remains a
simulation-only controller; it has no physical actuator interface.


## Integrated recurrent cortex and neural replay (research phase)

The organism loop now includes a separate bounded six-neuron recurrent
thalamocortical/cortical LIF subnetwork. Its relay, excitatory/inhibitory
populations, association unit and executive feedback produce measurable spikes.
The resulting bounded attention and memory gates condition sensory selection,
working-memory salience and hippocampal engram encoding. A coarse cortical
state also becomes part of the learned action-state representation.

Temporal episodic replay is connected to the same simulation-owned neural
engrams: after an episode is encoded, the loop records only opaque event IDs in
a bounded sequence store, replays temporal neighbours, and strengthens matching
engrams under the loop's explicit synthetic simulation consent. Replay and
circuit state are visible in tick results and snapshots; reset clears both.

The new circuit includes recurrent-disabled, inhibition-disabled and
disconnected controls, plus a bounded scaling benchmark. These controls test
the contribution of computational mechanisms; they do not establish that the
network reproduces biological thalamocortical or cortical physiology.

See [Integrated Brain Research Phase](INTEGRATED_BRAIN_RESEARCH_PHASE.md) for
the status of all five requested workstreams and the optional MaleCNS sample
import procedure.


## Seven distributed research systems (integrated follow-up)

The next research milestone is implemented in
[Distributed Brain Research Systems](DISTRIBUTED_BRAIN_SYSTEMS.md). A bounded
`DistributedBrain` now advances from every `OrganismLoop.tick` and exposes
its state in tick results and snapshots. It adds five coupled recurrent cortical
fields, interacting LGN/MGN/VPL/VPM/pulvinar/mediodorsal/reticular relay models,
sparse hippocampal separation and cue completion, direct/indirect basal-ganglia
value loops, eligibility-trace cerebellar feedback learning, stage-gated sleep
replay, and provenance-aware neural activity/connectome validation metrics.

The validation code can ingest externally supplied, cited datasets and report
species and provenance; no external dataset is bundled or claimed as already
benchmarked. These models remain computational abstractions rather than
biologically faithful simulations. Sleep replay requires explicit opt-in consent.
