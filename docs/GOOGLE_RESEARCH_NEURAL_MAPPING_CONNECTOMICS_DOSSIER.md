# Google Research Neural Mapping & Connectomics — Research Dossier

**Research snapshot:** 29 November 2026  
**Purpose:** Source-grounded inventory of Google Research neural mapping, datasets, publications, tools and MoGen resources supplied for this research pass. This is a research dossier only; it does not prescribe an implementation plan.

## 1. Scope and crawl notes

The Google Research neural-mapping landing page and Open Datasets subpage were read. The supplied male-fly connectomics article, MoGen release site, Google Research Connectomics MoGen directory, MoGen ICLR 2026 proceedings page, Research@ 2026 overview and Google Research Generative AI / Health & Bioscience category pages were inspected. Linked primary resources followed included official MaleCNS downloads and release notes, Fish1 release and paper, H01 release, Google Research MoGen publication record and an indexed MoGen PDF.

**Access limitations:** OpenReview's forum/PDF endpoint requested browser verification. The ICLR proceedings abstract, Google Research publication page and indexed PDF copy were available, but the OpenReview forum itself was not inspected interactively. The Google Research Connectomics GitHub directory was inspected at directory level; individual source files, configs and the complete training pipeline were not exhaustively audited. Crawling pages does not mean downloading terabyte/petabyte datasets. Verify current versions, access policy and licences before acquisition.

## 2. Executive synthesis

Google Research's neural-mapping work is an ecosystem, not one model. It combines microscopy, volumetric image alignment, AI segmentation, 3D neuron reconstruction, synapse detection, connectivity graph creation, molecular annotation, expert proofreading, Neuroglancer visualization and programmatic analysis. Functional neural recordings and forecasting benchmarks add an activity dimension for selected specimens.

The crucial distinction is **structure (wiring)** versus **activity (firing)**. A connectome describes structural connections in a particular specimen and reconstruction release. It is not a recording of neural dynamics, complete physiology, a cognitive model, or a digital mind. Functional recordings, molecular annotations, behaviour and validated mechanistic models provide additional evidence.

## 3. Connectomics fundamentals and pipeline

Google describes connectomics as mapping the connections between cells in the brain. The broad pipeline is:

1. Section tissue into thin slices.
2. Acquire microscopy images of each section.
3. Align and stitch images into a 3D volume.
4. Segment cells and neurites using AI and computational methods.
5. Extend and agglomerate fragments into longer neural processes.
6. Detect synapses and assign pre-/postsynaptic partners.
7. Annotate cell bodies, regions, cell types and molecular properties where evidence allows.
8. Proofread/correct uncertain reconstructions with human experts.
9. Publish queryable graph, image, segmentation, skeleton and annotation products.
10. Explore and analyze the data using large-volume visualization and programmatic interfaces.

The male-fly article specifically describes flood-filling networks (FFNs): convolutional networks with a recurrent pathway that iteratively optimize and extend neuronal-process segmentation. Proofreading remains important because split/merge errors and incomplete neurite tracing persist.

**Split error:** one biological process is represented as multiple disconnected fragments. **Merge error:** distinct biological processes are incorrectly joined. MoGen's reported downstream use is to improve shape plausibility classification in a reconstruction pipeline; it does not replace raw EM segmentation, synapse detection or expert verification.

## 4. Milestones and datasets

### 4.1 Google neural-mapping timeline

| Date | Milestone | Description |
|---|---|---|
| 1986 | C. elegans | 302-neuron connectome; completed over 16 years with manual tracing from enlarged photographs. |
| 2020 | Fly hemibrain | Morphology/connectivity for roughly half a fly brain; Google says ML tools mapped about 125,000 neurons an order of magnitude faster than without them. |
| 2021 | H01 | 1.4 PB nanoscale EM rendering of a small human cortical sample. |
| 2023 | Mouse mapping programme | Announced target of 2–3% of the mouse brain over five years, with hippocampal focus. |
| 2026 | Male Drosophila CNS | Central brain, optic lobes and ventral nerve cord; more than 166,000 neurons. |
| 2026 | Zebrafish | Fish1 structural map; Fish2 activity / ZAPBench and Fish Fire&Wire structural-functional resource. |

These are the programme milestones as presented by Google; they do not mean the full human or mouse brain has been mapped.

### 4.2 H01 — human cortical tissue sample

Official release: https://h01-release.storage.googleapis.com/landing.html

H01 is a nanoscale serial-section EM reconstruction of a small human cortical tissue sample, released by Google's Connectomics team and Harvard's Lichtman laboratory.

- Approximately 1 cubic millimeter of tissue and 1.4 petabytes of imaging data.
- The Neural Mapping page reports roughly 57,000 cells: around 16,000 neurons, 32,000 glia and 8,000 vascular cells.
- The Neural Mapping summary says around 150 million synapses; H01's release landing page says 183 million annotated synapses.
- The release page reports tens of thousands of reconstructed neurons, millions of neuron fragments and 100 proofread cells.
- Neuroglancer browsing; release resources include Science paper, embeddings, programmatic access material, CREST and CAVE proofreading.

**Count discrepancy:** retain the source and context when using 150M versus 183M synapses; the official programme summary and release page use different totals. H01 is not a whole human connectome.

### 4.3 MaleCNS — male Drosophila central nervous system

Google article: https://research.google/blog/a-connectomics-milestone-mapping-the-complete-male-fruit-fly-brain/  
Official project: https://male-cns.janelia.org/  
Official downloads: https://male-cns.janelia.org/download/  
Release notes: https://male-cns.janelia.org/release/

The 3 September 2026 Google article describes a decade-long collaboration led by HHMI Janelia, with Google Research, MRC LMB, University of Cambridge and other partners.

- 166,691 neurons (Google blog rounds to more than 166,000).
- Approximately 125 million synaptic connections.
- Covers central brain, optic lobes and ventral nerve cord (VNC).
- The neural-mapping paper abstract describes a fully proofread and annotated map including fruitless/doublesex expression and 11,691 types.
- Enables study of sensory-to-motor pathways and male/female structural differences.
- Neuroglancer visualization and neuPrint programmatic querying.

Google's page reports comparison categories of 7,205 isomorphic, 114 dimorphic, 262 male-specific and 69 female-specific neuron types. Preserve the paper's definitions and don't assume these are exhaustive biological cell types.

#### MaleCNS data access and formats

All details below are from the official download page. The release identifies MaleCNS as CC-BY; confirm attribution/version terms on acquisition.

**Programmatic query:** neuprint-python (Python), neuprintr (R), dataset `male-cns:v1.0`, endpoint `https://neuprint.janelia.org`; account/API token required. Documented functions include neuron annotation queries, adjacency queries and skeleton retrieval. navis can represent and visualize skeletons/meshes.

**Volumes and segmentations:**
- `gs://flyem_cns_z0720_07m_dvidcoords_n5`: aligned raw EM N5 volume, 8 nm isotropic, uint8.
- `gs://flyem-male-cns/em/em-clahe-jpeg`: contrast-adjusted EM volume.
- `gs://flyem-male-cns/v1.0/segmentation`: proofread neuron segmentation, 8 nm isotropic, uint64 storage.
- `gs://flyem-male-cns/v1.0/malecns-v1.0-nuclei-seg-16nm`: nuclear segmentation at 16 nm; not filtered to exclude glia/noise; used as basis for manually reviewed cell-body annotations.
- `gs://flyem-male-cns/rois/fullbrain-roi-v4`: brain neuropil ROIs, 256 nm isotropic.
- `gs://flyem-male-cns/rois/malecns-vnc-neuropil-roi-v0`: VNC neuropil ROIs, 256 nm isotropic.

**Flat-connectome tables** under `gs://flyem-male-cns/v1.0/connectome-data/flat-connectome/`:
- `body-annotations-male-cns-v1.0-minconf-0.5.feather`: neuron labels/types/sides (~13 MB).
- `body-neurotransmitters-male-cns-v1.0.feather`: aggregate neurotransmitter predictions by neuron (~42 MB).
- `body-stats-male-cns-v1.0-minconf-0.5.feather`: synapse-count summary statistics (~780 MB).
- `connectome-weights-male-cns-v1.0-minconf-0.5.feather`: full segment-to-segment graph (~1.1 GB).
- `syn-points-male-cns-v1.0-minconf-0.5.feather`: pre-/postsynaptic point locations (~12.7 GB).
- `syn-partners-male-cns-v1.0-minconf-0.5.feather`: partner pairs and primary neuropil (~6.8 GB).
- `tbar-neurotransmitters-male-cns-v1.0.feather`: synapse-level transmitter prediction probabilities (~2.7 GB).

**Skeletons:** SWC in EM coordinates at 8 nm units: `gs://flyem-male-cns/v1.0/segmentation/skeletons-malecns/skeletons-swc/`. Neuroglancer precomputed skeletons use 1 nm units. Mirrored and unisex-template-space skeleton directories are also provided; do not mix coordinate spaces or units without recording transforms.

Because the flat-connectome data are large, start with neuPrint or bounded extracts; don't download multi-GB synapse tables by default.

### 4.4 Fish1 — larval zebrafish structural resource

Official release: https://fish1-release.storage.googleapis.com/index.html  
Companion paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC12259123/

Fish1 is a 7-day post-fertilization zebrafish resource combining EM and confocal light microscopy in the same specimen, led by Harvard laboratories with Google Connectomics collaborators.

- EM resolution: 4 nm × 4 nm × 30 nm.
- 187,053 segmented cell bodies across brain, spinal cord and ganglia.
- 26,915 vglut2a-positive and 14,510 gad1b-positive cells (release landing-page values).
- CAVE collaborative proofreading, programmatic neuron/synapse/skeleton access, VAST voxel annotation and FishExplorer atlas integration.

The paper reports more than 180,000 soma, over 40,000 molecularly annotated neurons and about 30 million synapses. It describes a 370 TB EM dataset. FFN segmentation produced neurite fragments; automatic segmentation was not a fully reconstructed neuron for every cell. The paper reports ~29.5M axon-to-dendrite and ~9.5M axon-to-axon synapses in its subcategory accounting, an ~83% held-out accuracy for its particular synapse classifier and about a 15% false-positive estimate from manual review. It documents limitations in registration, incomplete tracing and tissue preservation quality.

Fish1 is useful for structural vertebrate circuit research, molecular labels and synapse-level analysis. It is not by itself a functional activity recording.

### 4.5 Fish2 / Fish Fire&Wire

The Google Open Datasets page describes a single-synapse-resolution wiring diagram for an entire larval zebrafish brain, with a 2026 draft release. Activity from the same fish had been recorded during behaviours, enabling an aligned firing-and-wiring view. The page notes sensory structures (ear, nose, skin) and muscle outputs, opening sensory-to-action circuit analysis.

Fish2 is not Fish1. Do not attach Fish1 anatomical data to Fish2 activity as if individual cells correspond. The programme page describes ongoing human verification; verify the exact current version and data policy on its release portal before use.

### 4.6 ZAPBench — zebrafish activity prediction

The Google page describes cellular-resolution whole-brain activity recordings of more than 70,000 zebrafish neurons. The ICLR 2025 abstract describes 4D light-sheet microscopy, motion-stabilized recordings and voxel-level cell segmentations for activity forecasting. Initial approaches beat naive baselines but leave room for improvement. The specimen is also undergoing synaptic anatomical mapping, potentially supporting future structure/function alignment.

ZAPBench is a functional forecasting benchmark, not a structural connectome graph. Model-generated forecasts must not be labelled measured neural activity.

### 4.7 Mouse connectomics programme

The programme page states that Google and collaborators announced a 2023 effort targeting 2–3% of the mouse brain over five years, focused on hippocampal regions, as part of a longer-term whole-mouse-brain programme. This research pass did not verify a single consolidated official download page for all mouse assets. Do not infer that the target is completed or that it represents a whole mouse brain.

### 4.8 Female fly and earlier fly resources

The programme overview includes the 2020 hemibrain and female fly connectome as complementary to MaleCNS. Male/female comparisons require careful alignment of specimen, release, anatomical coverage, reconstruction quality and annotation conventions.

## 5. MoGen — neuronal morphology generation

Google publication: https://research.google/pubs/mogen-detailed-neuronal-morphology-generation-via-point-cloud-flow-matching/  
ICLR proceedings: https://proceedings.iclr.cc/paper_files/paper/2026/hash/d8f5f134febb4bd74d8f79e338de382c-Abstract-Conference.html  
OpenReview: https://openreview.net/forum?id=HpIxllcNtb  
Release site: https://mogen-release.web.app/  
Google Research code directory: https://github.com/google-research/connectomics/tree/main/connectomics/mogen

### 5.1 Method described in public abstract

MoGen (Neuronal Morphology Generation) is a flow-matching model generating high-resolution 3D point clouds of mouse-cortex axon and dendrite fragments. The abstract describes a scalable latent-transformer backbone adapted to inject local geometric context. It includes controllable generation and smooth shape interpolation by varying conditioning vectors. The authors propose a neuronal geometry/topology evaluation suite, validated in a user study.

The public abstract does not expose the complete layer-by-layer architecture, all training schedules, exact compute requirements or every benchmark metric. Those require full paper, supplement and code inspection.

### 5.2 Reported downstream result

The authors augmented a shape-plausibility classifier's training set in a production connectomics reconstruction pipeline with millions of generated samples. The abstract reports better classifier accuracy and a 4.4% reduction in remaining split/merge errors, and estimates over 157 person-years of proofreading savings extrapolated to a full mouse-brain reconstruction. These are paper-reported results, not guaranteed transfer to other datasets or pipelines.

### 5.3 Public release artifacts

The release page offers an interactive Jupyter notebook (`mogen_demo.ipynb`) and supporting archive (`demo_archive.zip`). Pretrained checkpoints are hosted under `gs://mogen-release/models`, with directories:
- `drosophila_10um`
- `mouse_mixed`
- `mouse_negative`
- `zebrafinch_10um`
- `zebrafinch_50um`

The site gives `gsutil` as the download method. Directory names alone do not fully specify dataset composition or task semantics; inspect each model's configs, metadata and notebook before selecting a checkpoint.

### 5.4 Code directory observed

The observed `connectomics/mogen` directory lists `feature_regression/`, `flow_matching/`, `models/`, `reorder.py`, `reorder_test.py` and `utils.py`. This is a directory-level observation, not a code-level audit of every module, config, dependency or training script.

### 5.5 What MoGen is not

MoGen is a morphology-fragment generator and connectomics data-augmentation method. It is not a model of neuron electrophysiology, synaptic transmission, full brain connectivity, activity forecasting, cognition, memory or consciousness. Synthetic fragments must always remain labelled synthetic.

## 6. Other publications surfaced

- **Male Drosophila connectome:** “Sexual dimorphism in the complete connectome of the Drosophila male central nervous system”, Cell (2026), DOI https://doi.org/10.1016/j.cell.2026.08.015. Male/female structural comparison and annotated types.
- **Larval zebrafish resource:** “A connectomic resource for neural cataloguing and circuit dissection of the larval zebrafish brain” (2025), https://pmc.ncbi.nlm.nih.gov/articles/PMC12259123/ and https://www.biorxiv.org/content/10.1101/2025.06.10.658982v1.
- **H01:** “A petavoxel fragment of human cerebral cortex reconstructed at nanoscale resolution”, Science (2024), https://h01-release.storage.googleapis.com/landing.html.
- **LICONN:** “Light-microscopy-based dense connectomic reconstruction of mammalian brain tissue”, Nature (2025). The abstract describes hydrogel embedding/expansion, deep-learning segmentation and connectivity analysis integrating molecular information.
- **ZAPBench:** “ZAPBench: a benchmark for whole-brain activity prediction in zebrafish”, ICLR (2025).
- **Zebrafish automated reconstruction:** Svara et al., “Automated synapse-level reconstruction of neural circuits in the larval zebrafish brain”, Nature Methods 19 (2022), 1357–1366.
- **Flood-filling networks:** Kornfeld, Lindsey & Denk, “High-Precision Automated Reconstruction of Neurons with Flood-Filling Networks”, Nature Methods (2018). The featured abstract reports 1.1 mm mean error-free neurite path length and four mergers across 97 mm of test path in the reported zebra finch dataset; these are not universal FFN guarantees.

## 7. Visualization, query and proofreading tools

- **Neuroglancer:** open-source viewer for very large multidimensional image, segmentation and reconstruction datasets.
- **neuPrint / neuprint-python / neuprintr:** interactive and programmatic MaleCNS graph querying; access requires token/account.
- **navis:** neuron skeleton/mesh representation, analysis and visualization, including neuPrint interfaces.
- **CAVE:** Connectome Annotation Versioning Engine; collaborative proofreading/reconstruction and annotation.
- **VAST:** voxel annotation tool for detailed segmentation work; the Fish1 release distinguishes private VAST edits from globally visible CAVE edits.
- **CREST:** Connectome Reconstruction and Exploration Simple Tool, referenced by H01.
- **FishExplorer:** atlas integration for cross-fish comparison.
- **TensorStore / CloudVolume:** volume readers for supported formats including neuroglancer precomputed data; preserve coordinate transforms and voxel units.

## 8. Research@ 2026 and other Google Research categories

The supplied Research@ 2026 article (14 Oct 2026, updated 20 Oct) describes broad research-workflow tools: multi-agent orchestration to reproduce/adapt analyses, Empirical Research Assistance for code-variation experiments, Co-Scientist for hypothesis generation, Deep Review for technical-document verification and guarded learning interactives. These are contextual research-workflow developments, not specifications of the connectomics stack.

The Health & Bioscience and Generative AI category pages are dynamic discovery indexes. They help identify related research releases but are not stable technical specifications.

## 9. Data quality, provenance, licences and responsible use

Keep, at minimum, the following metadata for every acquired/derived artifact: original URL; dataset and version; acquisition date; species/specimen/sex; brain region; modality; voxel spacing and units; coordinate frame; segmentation version and confidence threshold; annotation type and human-verification status; molecular/transmitter inference method and confidence; tool/version and transformations; checksum; licence, attribution and citation.

Do not conflate distinct specimens or types of evidence:
- Fish1 structural data and Fish2/ZAPBench activity are different specimens.
- MaleCNS and female fly maps are different animals and may have different releases/annotation conventions.
- H01 is a particular human surgical tissue sample, not a whole or representative human brain.
- MoGen outputs are synthetic, not observations.
- Predicted transmitter labels and predicted activity are not direct measurements.
- A proofread subset does not imply all fragments in a dataset have equivalent confidence.

MaleCNS official page identifies the data as CC-BY; confirm exact terms and attribution. Other dataset licences and policies must be reviewed separately. Code, pretrained weights and biological datasets can carry different terms. Human tissue data require attention to original ethics, institutional governance and use restrictions. No clinical or diagnostic claim should be made from this dossier.

## 10. What the inspected sources establish — and do not establish

**Established in inspected sources:** public structural datasets across fly, zebrafish and a small human tissue sample; MaleCNS coverage and its neuron count; MaleCNS bulk tables, skeletons, volumes and neuPrint access; Fish1 multimodal EM/LM resource and proofreading ecosystem; ZAPBench's functional activity forecasting task; Fish Fire&Wire's same-specimen structure/activity framing; MoGen's flow-matching point-cloud method and its reported production-pipeline augmentation outcome.

**Not established:** a complete human connectome; whole-brain physiology from a static graph; a validated general-purpose whole-brain emulation; synthetic morphology being biological observation; MoGen independently reconstructing neurites from raw EM; MoGen directly improving cognition; safe cell-level correspondence between different fish specimens; transfer of the reported 4.4% result to another pipeline without reproduction.

## 11. Source register

### Supplied sources
1. Neural Mapping: https://sites.research.google/gr/neural-mapping/
2. Open Datasets: https://sites.research.google/gr/neural-mapping/datasets/
3. Male fruit fly connectomics article: https://research.google/blog/a-connectomics-milestone-mapping-the-complete-male-fruit-fly-brain/
4. MoGen release: https://mogen-release.web.app/
5. Google Research Connectomics MoGen directory: https://github.com/google-research/connectomics/tree/main/connectomics/mogen
6. MoGen OpenReview forum: https://openreview.net/forum?id=HpIxllcNtb
7. MoGen OpenReview PDF supplied URL: https://openreview.net/pdf?id=HpIxllcNtb
8. Research@ 2026: https://research.google/blog/research-2026-10-ways-were-amplifying-human-ingenuity/
9. Generative AI category: https://research.google/blog/label/generative-ai/
10. Health & Bioscience category: https://research.google/blog/label/health-bioscience/

### Primary resources followed
11. MaleCNS download: https://male-cns.janelia.org/download/
12. MaleCNS release notes: https://male-cns.janelia.org/release/
13. MaleCNS Cell paper DOI: https://doi.org/10.1016/j.cell.2026.08.015
14. Fish1 release: https://fish1-release.storage.googleapis.com/index.html
15. Fish1 paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC12259123/
16. Fish1 preprint: https://www.biorxiv.org/content/10.1101/2025.06.10.658982v1
17. H01 release: https://h01-release.storage.googleapis.com/landing.html
18. MoGen Google Research publication: https://research.google/pubs/mogen-detailed-neuronal-morphology-generation-via-point-cloud-flow-matching/
19. MoGen ICLR 2026 proceedings: https://proceedings.iclr.cc/paper_files/paper/2026/hash/d8f5f134febb4bd74d8f79e338de382c-Abstract-Conference.html
20. Indexed MoGen PDF copy: https://openreview.net/pdf/4c3daae7354b6cf6b161086b80dfbde6696d7e7a.pdf

---

**Status:** Research dossier only. No dataset download, model training, system architecture change or production integration is implied.