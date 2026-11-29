# Comparative connectome reference: *C. elegans*

## Why this belongs in Artificial Human

White, Southgate, Thomson and Brenner (1986) reconstructed the nervous system of the *Caenorhabditis elegans* hermaphrodite from serial-section electron micrographs. The supplied abstract reports 302 neurons in 118 classes, approximately 5,000 chemical synapses, 2,000 neuromuscular junctions and 600 gap junctions.

This is a **comparative organism reference**, not part of the human anatomical hierarchy. The software model is deliberately separate from `artificial_human.anatomy`.

## Implemented in code

- `connectomics/comparative.py` defines typed dataset, neuron and synaptic-edge records.
- Chemical synapses, electrical gap junctions and neuromuscular junctions are distinct edge kinds.
- Every imported record carries a dataset identifier; validation checks endpoint existence and provenance.
- `WHITE_1986` records the approximate totals from the supplied paper abstract.

## Important data-integrity boundary

The count metadata is not a loaded connectome. No 302 individual neuron records or complete edge list are fabricated from the abstract. The published totals are approximate and later digitized/curated datasets may have different counts because of scope, specimen, inclusion and curation choices.

The OpenWorm Connectome Toolbox provides separate White 1986 JSH/L4, N2U/adult and whole-worm datasets, and later datasets including Varshney 2011, Cook 2019 and developmental connectomes. An importer must select one named dataset/version, preserve its original identifiers and metadata, and report its actual parsed counts rather than silently combining them.

## Research sources

- White et al. (1986), DOI: https://doi.org/10.1098/rstb.1986.0056
- OpenWorm Connectome Toolbox, White et al. 1986: https://openworm.org/ConnectomeToolbox/White_1986/
- OpenWorm whole-worm dataset page: https://openworm.org/ConnectomeToolbox/BrainmapA_White_whole_data/
- Open Connectome Project overview: https://openconnectomeproject.org/celegans

## Not yet implemented

- Download/ingestion of a pinned raw dataset release.
- Full neuron inventory and cell-class mapping.
- Full chemical, gap-junction and neuromuscular edge lists.
- Dataset-to-dataset reconciliation and specimen-level uncertainty.
- Spatial morphology, synapse locations, neurotransmitter identity and functional activity.
- Dynamic simulation calibrated against observed *C. elegans* behaviour.

A complete anatomical wiring diagram alone does not determine organism dynamics: neuromodulation, extrasynaptic signalling, physiology and environmental interaction also matter.
