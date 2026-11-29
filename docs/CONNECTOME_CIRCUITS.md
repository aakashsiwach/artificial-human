# Connectome-informed neural circuits (M5)

**Status:** Implemented and evaluated on the synthetic 8-neuron connectome. It reuses the existing deterministic LIF kernel (`neural/simulation.py`); no second simulator was added.
**Code:** `src/artificial_human/connectomics/circuit.py` · **Tests:** `tests/test_connectome_circuit.py` · **CLI:** `artificial-human circuit-eval [--output PATH]` · **Report:** [benchmarks/connectome-circuit-transfer.md](benchmarks/connectome-circuit-transfer.md)

## Scientific question

When a spiking circuit is built from connectome wiring, does the wiring itself, as opposed to the number of cells or edges, determine a measurable behaviour? Which parts of the graph (topology, contact counts, inhibition, single cells) carry that effect?

Evidence and competing accounts:

- **Connectome-constrained models need extra parameters.** Lappalainen et al. (2024, *Nature* 634:1132) built a model of the fly motion pathway from the visual-system connectome. Unknown single-cell and synaptic parameters were fitted by training on a task, and the connectome constrained but did not fully determine the dynamics.
- **Whole-brain fly models with contact count as weight.** Shiu et al. (2024, *Nature* 634:210) used synapse counts as weights and predicted transmitter signs in a LIF model of the whole *Drosophila* brain, and reproduced some sensorimotor pathways. This supports *testing* contact-count weighting; it does not establish it as a general rule.
- **Structure underdetermines function.** Neuromodulation and degenerate parameters let one wiring diagram produce many dynamics (Bargmann & Marder, 2013, *Nat Methods* 10:483; Marder & Goaillard, 2006, *Nat Rev Neurosci* 7:563).
- **Controls.** Degree-preserving rewiring (Maslov & Sneppen, 2002, *Science* 296:910) separates the effect of topology from the effect of degree. Fixed-weight, sign-flip, inhibition-removed and lesion controls separate weights, sign and single-cell contributions.

## Computational design

- **`ParameterisationProfile` (versioned).** Weight = min(360, 36 × contact count). Sign comes from the presynaptic identity annotation through a named `SignMap`. Unknown sign defaults to excitatory (configurable to excluded); modulatory cells are excluded. Edges with confidence < 0.5 are dropped. Delay = 1 + floor(soma distance / 10 µm) steps. All cells share one LIF parameter set, and synaptic currents decay with τ = 5 ms. `assumptions()` lists all of this in plain text, and it is embedded in every circuit manifest.
- **Calibration, stated plainly.** The weight per contact (36) is the smallest value in the grid 12–60 (step 4) at which every hub neuron fires at maximum drive in the **connectome** variant. The criterion was set before comparing controls, and all controls reuse the same profile. At 12, only one hub neuron fired and inhibition never engaged.
- **`build_circuit`.** Records the source graph, `source_version` (manifest checksum plus proofreading-ledger version), variant, per-edge contact→weight→polarity→delay mapping, exclusion counts and a checksum. It enforces a neuron budget, and only bounded subgraphs are simulated.
- **Controls (`control_graph`):**
  - `disconnected`;
  - `shuffled`: out-degree and contact multiset preserved, no self-loops or duplicate pairs;
  - `random`: edge count and contact multiset preserved;
  - `fixed_weight`: same topology, every edge set to the mean contact count;
  - `no_inhibition`;
  - `sign_flipped`;
  - `lesion=<cell>`, which combines with any variant.
- **Task (`TransferTask`).** Drive the `input` region at 0, 18, 24, 32 and 40 current units for 100 steps of 1 ms, then 100 steps off. Read `hub` spikes. Metrics:
  - gain: hub spikes per input spike at maximum drive;
  - Spearman correlation between drive and hub response;
  - latency to the first hub spike;
  - spontaneous activity;
  - post-stimulus activity;
  - dropped events, which checks that activity stays bounded.

## Result (deterministic; shuffled/random use seeds 0–9)

| Variant | Gain at max drive | Note |
|---|---|---|
| connectome | **0.92** | hub spikes by drive level: 0 / 4 / 10 / 17 / 23; Spearman 1.0; latency 14 steps; no spontaneous activity |
| disconnected | 0.00 | |
| shuffled (median) | 0.48 | 2 of 10 rewirings ≥ connectome |
| random (median) | 0.33 | 1 of 10 ≥ connectome |
| fixed_weight | 0.91 | contact counts barely matter here |
| no_inhibition | 0.96 | inhibition barely matters here |
| sign_flipped | 0.00 | excitatory relays become inhibitory, so propagation stops |
| lesion c | 0.00 | c is the only hub cell receiving input |
| lesion d | 0.64 | |
| lesion e | 0.92 | the inhibitory feedback e→c has no measurable effect at this drive |

What the result shows:

1. **Topology matters for this task.** The connectome's routing beats 8 of 10 degree-preserving rewirings and 9 of 10 random graphs. This is **partly by construction**, because the fixture was hand-designed with an input→hub pathway. It shows the comparison pipeline works and is discriminating; it is not evidence about any biological circuit.
2. **Contact counts, given the topology, add little.** The fixed-weight result is about the same as the connectome.
3. **Inhibition is nearly inert at this size and drive.** The interneuron fires rarely, so `no_inhibition` and `lesion e` change almost nothing. The "E/I balance" here is nominal, and the circuit is too small to show it.
4. **The circuit is stable.** Activity stays bounded, with no dropped events, no runaway and no spontaneous firing.

## What this does not model

Real connectome data, cell-type-specific excitability, receptor kinetics, short-term plasticity, neuromodulation, gap junctions, dendritic computation and learned parameters are all absent. Sign comes from fixture-assumed transmitters. A whole-brain simulation is out of scope until small circuits are shown to scale.

## Next steps

1. Fit the unknown parameters (per-cell-type gain, delay) on a training task and evaluate on a held-out stimulus set, as connectome-constrained models do, against the same controls.
2. Run on a bounded real extract (e.g. a FlyWire/MaleCNS motif with predicted transmitters) once licence-reviewed.
3. Feed circuit output into the organism loop through a typed interface (Phase 11 integration).
