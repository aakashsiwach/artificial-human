# Connectomics Beyond Morphology — Deep Research Notes

**Research snapshot:** 29 November 2026  
**Companion to:** `GOOGLE_RESEARCH_NEURAL_MAPPING_CONNECTOMICS_DOSSIER.md`  
**Scope:** Deeper study of the five connected capabilities behind modern connectomics: structural connectivity, neural activity, molecular identity, proofreading/reconstruction quality, and circuit-level interpretation. This remains a research document, not an Artificial Human implementation plan.

## 1. Why the full pipeline matters

MoGen addresses one narrow but useful problem: generating plausible neuronal morphology fragments for data augmentation and shape-plausibility assessment. A usable connectome requires much more than plausible shapes. It requires a chain of evidence connecting image voxels to segmented objects, reconstructed neurites, synaptic sites, partner identities, molecular labels, cell types, anatomical regions and (where available) activity and behaviour.

A useful way to understand the evidence stack is:

1. **Image evidence:** microscopy pixels/voxels and acquisition metadata.
2. **Segmentation evidence:** which voxels belong to which object or fragment.
3. **Morphology evidence:** how fragments trace through 3D space and connect to a soma.
4. **Synapse evidence:** where pre- and postsynaptic specializations are located.
5. **Connectivity evidence:** which neuron sends a synapse to which other neuron, with what confidence and multiplicity.
6. **Identity evidence:** cell type, transmitter class, molecular markers, region and lineage, with evidence provenance.
7. **Functional evidence:** observed neural activity under known stimuli/behavioural conditions.
8. **Circuit evidence:** testable models connecting input, internal processing, output and behaviour.

Each layer inherits uncertainty from upstream layers. A correct-looking neuron shape does not guarantee correct synaptic partners; a plausible connection graph does not prove physiological strength; a transmitter prediction does not establish receptor response; and a functional correlation does not by itself prove a causal circuit mechanism.

## 2. Structural connectivity — from image volume to a directed graph

### 2.1 What the structural representation contains

At minimum, a connectome graph represents neurons (or neuron fragments) as nodes and directed synaptic relationships as edges. Real releases are richer than a simple adjacency matrix:

- Neuron/body identifiers and segment identifiers.
- Presynaptic and postsynaptic site identifiers and 3D coordinates.
- Synaptic partner pairs, potentially multiple contacts between the same two cells.
- Connection weights such as synapse counts or confidence-filtered counts.
- Anatomical region / neuropil labels.
- Neuron skeletons, meshes and morphology.
- Segmentation confidence and proofreading provenance.
- Cell annotations and transmitter predictions.

MaleCNS exposes this richness through its flat-connectome Feather tables and neuPrint query service. The official download documentation separates body annotations, body-level transmitter predictions, per-T-bar transmitter probabilities, body statistics, connection weights, synaptic points and partner-pair records. These should not be flattened prematurely into one opaque graph.

### 2.2 Edges are not all equivalent

A graph edge may represent a single synaptic contact, a count of contacts, a confidence-filtered aggregate, or a weighted relationship across a region. These meanings must be explicit. For a pair of neurons A and B, an edge weight may be the number of accepted A-to-B synapses; it is not automatically a measured postsynaptic current, connection efficacy, firing probability or behavioural influence.

Likewise, synapse location matters: contacts in different neuropils or dendritic compartments may have different functional implications. The MaleCNS synaptic partner data include pre-/postsynaptic coordinates and primary postsynaptic neuropil; those details should remain available for circuit analyses.

### 2.3 Segmentation and synapse-detection uncertainty

Google's FFN paper explains why neuron tracing is difficult: all neurites must be traced through densely packed volume EM, and automated tracing historically needed extensive human proofreading before producing reliable circuit diagrams. FFNs use a recurrent pathway to iteratively extend/optimize a neuronal process from a seed location. Their 2018 paper reports dataset-specific error-free path length and merger results, alongside substantially higher computational cost.

Fish1 adds another concrete warning: automated segmentation produces supervoxels and neurite fragments; not every cell is fully reconstructed. Its paper documents manual proofreading and estimates errors in synapse annotations. In its methods/results, the team reports ~29.5 million axon-to-dendrite synaptic connections and ~9.5 million axon-to-axon connections. It also describes a synapse-level CNN classifier with 83% held-out accuracy for its labelled task and an estimated false-positive rate around 15% from manual review. These are study-specific results and do not establish universal accuracy.

### 2.4 Biological graph versus model graph

A software system may use a simplified directed graph to simulate activity. That graph should be labelled as one of:

- **Observed/reconstructed:** derived from an identified specimen's released connectome.
- **Proofread/curated:** corrected or reviewed by humans to a stated standard.
- **Predicted:** inferred by an algorithm (e.g. synapse polarity or transmitter class).
- **Synthetic:** generated by a model (e.g. MoGen morphology fragments).
- **Simulated:** produced by a computational dynamics model.

Do not mix these categories without preserving the label and provenance. In particular, a synthetic neuron must not silently become an observed neuron, and a predicted synaptic label must not be treated as ground truth.

## 3. Neural activity — the firing dimension

### 3.1 Why a structural connectome is insufficient

A static connectome records wiring, not the time-varying state of the nervous system. Neural activity depends on time, stimuli, internal state, neuromodulation, cell physiology, synaptic dynamics, adaptation and ongoing network state. The Google neural-mapping article explicitly highlights zebrafish as useful because larvae are transparent and allow whole-brain activity measurements during experiments.

### 3.2 ZAPBench

Google Research publication: https://research.google/pubs/zapbench-a-benchmark-for-whole-brain-activity-prediction-in-zebrafish/  
Google neural-mapping datasets: https://sites.research.google/gr/neural-mapping/datasets/

The ICLR 2025 ZAPBench paper defines a quantitative benchmark for predicting cellular-resolution activity throughout a vertebrate brain. The abstract specifies:

- 4D light-sheet microscopy recordings.
- More than 70,000 neurons in a larval zebrafish brain.
- Motion-stabilized recordings and voxel-level cell segmentations.
- Forecasting approaches using time-series and volumetric-video models.
- Initial results above naive baselines, with significant room for improvement.
- The same specimen undergoing synaptic-level anatomical mapping, with potential future structure/activity integration.

**What the benchmark measures:** predictive accuracy against recorded neural activity over time. A model can perform well at forecasting without having recovered the underlying biological mechanism. Benchmark success is evidence of predictive performance under the benchmark's data split and metrics, not proof of causal understanding.

### 3.3 Same-specimen alignment is unusually valuable

Fish Fire&Wire is important because it is described as combining a whole-brain wiring diagram and previously recorded activity from the same larval zebrafish specimen. The same-specimen property reduces a major source of ambiguity: matching cells across different animals. It still requires accurate registration, segmentation identity correspondence, time alignment and explicit confidence. The Google article describes the resource as preliminary/open and notes sensory inputs and muscle outputs, which could support stimulus-to-action pathway analysis.

### 3.4 Activity data model

To reason about functional recordings, keep distinct entities for:

- specimen and experiment session;
- stimulus and behavioural condition;
- time base, frame index and sampling interval;
- cell identity / segmentation mask;
- raw or processed fluorescence/voltage signal;
- motion correction and preprocessing provenance;
- inferred activity events or normalized traces;
- prediction target, forecast horizon and evaluation split;
- observed versus predicted values.

Do not replace raw observations with thresholded events without retaining the original signal and transformation. Do not compare activity traces across animals as if cell IDs were shared. Where structural mapping and activity recordings come from the same specimen, maintain a versioned correspondence table with registration confidence rather than joining by approximate cell location alone.

## 4. Molecular identity — cell type and synaptic polarity

### 4.1 Identity is multimodal

A cell's identity is not a single label. It may be described by morphology, anatomical location, gene expression, neurotransmitter markers, lineage, projection targets, physiology and connectivity. Different datasets expose different subsets of these properties.

Fish1 demonstrates correlated light and electron microscopy (CLEM): fluorescent reporter expression for vglut2a and gad1b is recorded with confocal microscopy, then aligned to the same specimen's EM volume. The paper describes challenges in this registration: sparse fluorescent labels versus dense EM cell representation, diffuse cytoplasmic fluorescence and non-rigid deformation from tissue processing. The authors use coarse anatomical landmarks, point-cloud matching, iterative registration and extensive manual review.

From this process, the paper reports 9,421 unambiguous correspondence landmarks and 41,175 EM-resolved fluorescently labelled neurons: 26,915 vglut2a-positive and 14,510 gad1b-positive. It estimates ~58,000 such marker-expressing neurons overall, with ~70% matched within the specified landmark radius. The paper explicitly notes that some other transmitter populations (e.g. glycinergic, cholinergic and neuromodulatory cells) are not covered by those two reporters.

### 4.2 Excitatory/inhibitory balance is regional and evidence-dependent

The Fish1 paper defines an overall labelling index (O) and an excitatory-inhibitory index (EI). O describes the fraction of neurons represented by the selected canonical excitatory/inhibitory labels relative to other/unlabelled populations. EI quantifies normalized difference between validated vglut2a- and gad1b-labelled populations in registered brain regions.

The authors report excitatory dominance in many regions (including pallium, optic tectum and habenula) and an inhibitory bias in the tegmentum. This is a region-specific result from a particular specimen and marker set, not a universal brain-wide constant. The presence of unlabelled cell classes is a meaningful limitation, not a reason to force every neuron into excitatory or inhibitory categories.

### 4.3 Synapse polarity and transmitter inference

Fish1's authors trained a synapse-level convolutional classifier using manually validated molecularly labelled neurons and their synapses. They report 83% accuracy on held-out labelled data. Since not all synapses belong to the canonical excitatory or inhibitory classes, the authors use a third 'other' category and Bayesian inference over synapses to estimate axonal transmitter identity. They leverage the biological constraint associated with Dale's principle as an inference assumption, while noting ambiguity for axons with mixed/uncertain evidence.

MaleCNS provides a separate example: its official downloads include both aggregate per-neuron transmitter predictions and per-presynapse T-bar probability tables. These are predictions from EM-derived evidence and should remain probabilistic, with source model/version and confidence preserved. The existence of a neurotransmitter prediction is not equivalent to direct molecular measurement for every synapse.

### 4.4 Cell typing is hierarchical, not merely a class string

MaleCNS's public resource supports hierarchical neuron annotations and explorers for cell types and dimorphism. Its project pages describe labels including class/type, side, sex-related annotations, and related metadata. A cell-type record should therefore retain the ontology/version, parent category, region, laterality, lineage/marker evidence and annotation source. A plain text label such as 'visual neuron' loses important structure and uncertainty.

## 5. Proofreading and reconstruction — a scientific workflow

### 5.1 Human review is part of the pipeline

Google's FFN publication states that error rates in automated tracing have historically been too high for reliable circuit diagrams without extensive human proofreading. Google's 2026 male-fly article says the complete MaleCNS was verified/proofread by human experts at HHMI Janelia, and that mapping still requires years of human work to verify and annotate neural shapes.

This is not simply a UI feature. Proofreading produces corrections, decisions and provenance that determine which graph is trusted for downstream scientific claims.

### 5.2 CAVE and VAST are different correction modes

Fish1's paper and release documentation describe:

- **CAVE (Connectome Annotation Versioning Engine):** collaborative proofreading platform that lets users edit links between automatically segmented supervoxels, e.g. break rare incorrect links or add missing links while the underlying supervoxels remain fixed. Shared edits can be visible to the broader community.
- **VAST:** voxel-level annotation/editing tool for detailed segmentation corrections, including tasks that require changing the segmentation itself. The Fish1 documentation says VAST edits remain private to the user who performs them.

These are complementary. Correcting a graph link between fixed fragments is not the same operation as redrawing a boundary in the raw voxel volume.

### 5.3 CAVEclient and versioned annotations

CAVEclient's documentation exposes clients for annotation-engine services, authentication, chunked graph, materialization engine, info service and related endpoints. This indicates an architecture with distinct services for annotation, graph access and materialized query tables, rather than one monolithic static file. The exact service configuration is dataset-dependent and must be read from that dataset's release docs.

### 5.4 Quality-control dimensions

A credible proofreading system needs to preserve at least:

- object/segment IDs before and after edits;
- edit type (split, merge, link correction, annotation, confidence update);
- who/what made the change and when;
- source image and spatial context;
- annotation version / snapshot;
- reviewer and adjudication status;
- confidence and unresolved disagreement;
- downstream graph versions affected by the edit.

Quality assurance should sample across cell classes, regions, image quality and error types. A single global accuracy score can hide rare but catastrophic merges in long-range projections.

## 6. Circuit-level analysis — turning graphs into testable mechanisms

### 6.1 Circuit analysis is not just graph visualization

Circuit-level reasoning asks how defined inputs are transformed through identified populations and connections into outputs under a particular condition. A useful analysis combines anatomy, cell identity, synaptic direction/polarity, activity, behavioural state and targeted experiments.

### 6.2 Fish1's three circuit demonstrations

The Fish1 paper illustrates how a connectome supports hypothesis testing through three case studies:

1. **Posterior lateral line:** directionally tuned hair cells convey water-flow information to hindbrain neurons; the authors report an analogue representation with a chiral bias toward counterclockwise flow.
2. **Anterior hindbrain motion integration:** reconstructed motifs include recurrent excitation and contralateral inhibition, consistent with evidence-accumulation models.
3. **Tegmental excitatory nucleus:** long-range projections from an excitatory cluster, compared to the mammalian periaqueductal grey, refine models of arousal, motor state and visceral threat responses.

The paper uses these examples to demonstrate the value of combining cell bodies, synaptic annotations and molecular labels. The circuit interpretations are specific to those analyses and should not be generalized without matching evidence.

### 6.3 Input and output drive indices

Fish1's authors compute region-wise input and output drive indices at single-cell resolution to characterize directional flow across the brain. These are derived measures built from the synaptic and cell-body annotations; they are not direct recordings of firing rate. The paper's abstract describes them as a way to characterize the directional flow of activity, but their numerical interpretation depends on the paper's exact definitions and normalization.

Do not substitute an intuitive formula for the authors' formal definitions. For any reproduction, extract the precise equations, edge inclusion criteria, region mapping and normalization from the paper's Methods/Supplement and unit-test a small worked example.

### 6.4 A static wiring map can be combined with experiments to study learning

Google's male-fly article highlights a Columbia-led elephantnose fish study, “Connectome analysis of a cerebellum-like circuit for sensory prediction,” as an example of combining a static connectome with other information to study neural plasticity and learning. The lesson is important: a connectome alone does not show synaptic change over time. Learning mechanisms require additional physiological, behavioural, perturbation or longitudinal evidence that constrains how the circuit changes.

### 6.5 From descriptive to causal circuit claims

Evidence levels should be kept separate:

- **Descriptive:** cells and connections are present in the reconstruction.
- **Predictive:** the graph or activity model predicts held-out observations.
- **Correlative:** activity and behaviour covary under a condition.
- **Mechanistic:** a specified circuit model explains observed transformations.
- **Causal:** targeted perturbation/ablation/stimulation changes the predicted activity or behaviour in the expected way.

A strong connectome analysis can generate hypotheses, but causal claims require experiments or validated interventions. A graph centrality score or dense projection is not by itself evidence that a neuron is behaviourally essential.

## 7. How the five capabilities fit together

| Capability | Primary evidence | Main output | What it cannot establish alone |
|---|---|---|---|
| Structural connectivity | EM images, segmentation, synapse locations and partners | Directed, weighted, spatial connectome | Actual firing, synaptic efficacy or causal function |
| Neural activity | Time-resolved functional imaging/recordings | Cell activity traces and forecast benchmarks | Wiring or causal mechanism from prediction alone |
| Molecular identity | Fluorescent reporters, molecular assays, ultrastructure-based inference | Cell/transmitter labels with confidence | Complete identity for every cell or synapse |
| Proofreading | Human-reviewed segmentation and annotation edits | Versioned, corrected reconstructions | Perfect ground truth or absence of residual errors |
| Circuit analysis | Integrated structure, identity, activity, anatomy and experiments | Testable circuit hypotheses/models | Causality without perturbation/validation |

## 8. Important technical resources

- Google Research Neural Mapping: https://sites.research.google/gr/neural-mapping/
- Google Research Open Datasets: https://sites.research.google/gr/neural-mapping/datasets/
- Google Research MaleCNS article: https://research.google/blog/a-connectomics-milestone-mapping-the-complete-male-fruit-fly-brain/
- Google Research FFN paper: https://research.google/pubs/high-precision-automated-reconstruction-of-neurons-with-flood-filling-networks/
- Google Research ZAPBench paper: https://research.google/pubs/zapbench-a-benchmark-for-whole-brain-activity-prediction-in-zebrafish/
- Fish1 paper (full text): https://pmc.ncbi.nlm.nih.gov/articles/PMC12259123/
- Fish1 release: https://fish1-release.storage.googleapis.com/index.html
- MaleCNS project and explorers: https://male-cns.janelia.org/
- MaleCNS data download documentation: https://male-cns.janelia.org/download/
- neuPrint: https://neuprint.janelia.org/
- CAVEclient documentation: https://caveclient.readthedocs.io/en/latest/
- PyTorch Connectomics documentation: https://connectomics.readthedocs.io/
- H01 release / CREST / CAVE references: https://h01-release.storage.googleapis.com/landing.html
- ZAPBench ICLR 2025 publication page: https://research.google/pubs/zapbench-a-benchmark-for-whole-brain-activity-prediction-in-zebrafish/

## 9. Research gaps that remain before any implementation proposal

This section records unanswered research questions; it intentionally does not choose an implementation:

1. Which dataset/version is suitable for each target task, and what are its licence and access constraints?
2. What are the authoritative schemas and identifiers for bodies, segments, synapses, ROIs, annotations and skeletons in each release?
3. Which segmentation and synapse labels are human-proofread, machine-predicted or unresolved?
4. What are the exact cell correspondence and registration confidence methods for any structure/activity pairing?
5. What are the precise ZAPBench data splits, baselines, forecast horizons, metrics and leakage controls?
6. What are the formal equations and normalization choices for Fish1 input/output drive indices?
7. Which molecular identity labels are measured versus inferred, and how are confidence/calibration represented?
8. What are the CAVE annotation versioning, edit conflict, review and export semantics for the selected dataset?
9. Which circuit hypotheses have perturbation evidence, and which are structural/predictive only?
10. Can the relevant research results be reproduced from public data and code under available compute, storage and licence constraints?

## 10. Source limitations

Primary sources inspected for this document include the Google Research male-fly article, Google Research FFN publication abstract, Google Research ZAPBench publication abstract, Fish1 full-text paper and abstract, official MaleCNS project/download pages, CAVEclient documentation and PyTorch Connectomics documentation. Search-result summaries were used only to discover sources, not as sole evidence for quantitative claims.

The Fish1 paper was inspected directly. The CAVEclient and PyTorch Connectomics pages were inspected at documentation landing-page level, not every API method or training recipe. neuPrint required login at the time of inspection. This document does not claim to have queried the live graph or downloaded large imaging datasets.

**Scientific boundary:** These resources support research into biological structure and function. They do not demonstrate that an engineered software system built from them would be a human brain, conscious, sentient or capable of human cognition.