# Google Research: ten years of neuroscience and the human cortex connectome (2024)

## Source

Viren Jain, "Ten years of neuroscience at Google yields maps of human brain", Google Research Blog, 2 May 2024.

- Official article: https://research.google/blog/ten-years-of-neuroscience-at-google-yields-maps-of-human-brain/
- Associated Science paper: "A petavoxel fragment of human cerebral cortex reconstructed at nanoscale resolution"
- Google Research describes this as a synaptic-resolution reconstruction of approximately 1 mm³ of human cerebral cortex.

## What the article reports

The sample was taken from the left anterior temporal lobe during surgery for epilepsy. The source explicitly cautions that findings in this specimen may be related to epilepsy or treatment and may not generalize to healthy human brains.

Reported dataset scale:
- Approximately 1.4 petabytes of data.
- Approximately 57,000 cells in total: about 16,000 neurons, 32,000 glia and 8,000 blood-vessel cells.
- Approximately 150 million synapses.
- More than 5,000 serial tissue sections, roughly 30 nm thick.
- Image acquisition took 326 days.

The article describes the reconstruction workflow:
1. Acquire high-resolution serial-section electron microscopy.
2. Stitch and align image sections.
3. Reconstruct 3D cell morphology, including axons and dendrites.
4. Identify synaptic connections.
5. Classify cell types.
6. Enable community inspection and correction.

Tools named by the article:
- Flood-filling networks (FFNs) for automated neuron reconstruction across image sections.
- SegCLR for identifying cell parts and cell types.
- TensorStore for large multidimensional data storage and access.
- Neuroglancer for browser-based visualization.
- CAVE for proofreading and refining reconstructions and annotations.

## Findings reported — and their uncertainty

- Some neuron pairs had unusually many repeated synaptic contacts; rare pairs had more than 50 individual synapses. The article reports that 96.5% of axon-target contacts had one synapse and 0.092% had four or more.
- The deepest cortical layer contained triangular neurons with mirror-symmetric basal-dendrite orientations; 77% were reported in two orientation categories.
- Rare "axon whorls" were observed, but their function was unknown.

These are structural observations in a small surgical specimen. The article explicitly says the functional purpose of these patterns is not yet known and that further study is needed.

## Engineering implications for Artificial Human

This is a high-value reference for the **human cortical connectomics data pipeline**, not a complete human brain blueprint.

The repository should represent the source as a versioned, specimen-scoped dataset and keep separate:
- raw EM image volumes and acquisition metadata;
- aligned image volumes and segmentation labels;
- neuron/glia/vascular cell segmentations;
- synaptic cleft/contact annotations;
- neuron morphology and cell-type predictions;
- proofreading edits and adjudication history;
- derived neuron-to-neuron connectivity graphs.

Every derived object should retain source dataset/version, specimen scope, spatial coordinate frame, annotation method, confidence/uncertainty, and proofreading provenance. Predicted cell types and automatically segmented edges must never be silently promoted to manually proofread ground truth.

Do not use the reported ~57,000 cells or ~150 million synapses as a complete-human-brain count. This is a small tissue fragment, not a whole brain. Do not infer functional roles from morphology or connectivity alone.

## Implementation status and boundaries

This document records research implications only. It does not claim that the repository has downloaded or ingested the 1.4 PB dataset, implemented FFNs/SegCLR, run Neuroglancer/CAVE, reconstructed 57,000 cells, or built a human cortical connectome.

A realistic implementation path is to first support metadata and manifest ingestion, then small public sample/fixture ingestion, spatially indexed segmentation and synapse records, proofreading provenance, graph extraction, and reproducible validation. Full-scale data processing requires storage and compute far beyond an ordinary application deployment.

## Relationship to other connectomes

Keep this dataset separate from:
- *C. elegans* whole-nervous-system connectomes (different organism and scale).
- Drosophila connectomes.
- Mouse hippocampal or other animal datasets.
- Simulated and synthetic graphs.

Comparative datasets may share a typed schema, but organism, specimen, region, modality, resolution and evidence status must remain explicit.
