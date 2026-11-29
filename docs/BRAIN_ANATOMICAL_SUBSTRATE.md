# Brain anatomical substrate (hardware layer)

**Status:** first structural implementation; macro-/meso-anatomical inventory, not a complete human connectome.

This layer intentionally contains no cognition, learning, neural dynamics, or behaviour. It represents anatomical structures and known large-scale relationships as typed, stable, inspectable data. Later BIOS/OS-like layers may refer to these IDs without redefining anatomy.

## Nervous-system root and developmental top-to-bottom hierarchy\n\n- **Nervous system**\n  - **Central nervous system (CNS):** brain and spinal cord. The spinal cord is a CNS structure, but not a brain division.\n  - **Peripheral nervous system (PNS):** cranial and spinal nerves, peripheral ganglia and sensory endings. Its major functional groupings include somatic and autonomic systems; autonomic organization includes sympathetic, parasympathetic and enteric components.\n- **Brain** (within CNS)\n\n## Developmental top-to-bottom hierarchy

- **Forebrain / prosencephalon**
  - **Telencephalon:** cerebral hemispheres, cerebral cortex and lobes, insula, limbic lobe, basal nuclei, hippocampal formation, amygdala, septal nuclei and cerebral white matter.
  - **Diencephalon:** thalamus, hypothalamus, epithalamus/habenula/pineal, and subthalamic nucleus.
- **Midbrain / mesencephalon**
  - Tectum and superior/inferior colliculi; tegmentum, red nucleus, periaqueductal gray, substantia nigra and CN III/IV nuclei; cerebral peduncles.
- **Hindbrain / rhombencephalon**
  - **Metencephalon:** pons, pontine and cranial nerve nuclei, cerebellum, cerebellar cortex, vermis, hemispheres, arbor vitae and deep nuclei.
  - **Myelencephalon:** medulla, pyramids, inferior olivary complex and selected cranial nerve/autonomic nuclei.
- **Cross-cutting structures:** reticular formation, commissural/association/projection tracts, cerebellar peduncles and ventricular/CSF pathway.

The spinal cord is included only as the caudal endpoint of central canal and descending/ascending pathways; it is not classified as a brain division.

## Anatomical qualifications

- The three primary divisions are embryological. The adult gross grouping cerebrum/cerebellum/brainstem is a different classification; both can coexist.
- Substantia nigra is anatomically in midbrain; subthalamic nucleus is in diencephalon. They are basal-ganglia circuit partners, not misplaced anatomical children.
- Basal ganglia and limbic system are distributed/functional groupings; membership varies by convention.
- Broca and Wernicke labels are approximate historical functional localizations, not fixed universal modules.
- Cranial nerve nuclei are represented as brainstem structures. Cranial nerves and precise root/exit trajectories require a dedicated extension.
- CSF flows from lateral ventricles through foramina of Monro, third ventricle, cerebral aqueduct and fourth ventricle. Fourth-ventricle apertures also lead to subarachnoid spaces; central canal is not the sole continuation.

## Data contract

BrainStructure records stable ID, parent, developmental division, laterality, type, description, aliases, notes and evidence classification. BrainConnection records source/target IDs, pathway class and direction. The ventricular sequence is explicit. validate_atlas() checks ID uniqueness and references.

## Not yet represented at full detail

This is not “all neurons” or a complete brain. Missing expansions include exhaustive cortical parcels/layers/columns, complete thalamic and hypothalamic nuclei, full cranial nerve origins and courses, detailed brainstem reticular/nuclear maps, vascular and venous trees, meninges, choroid plexus, glial subtypes, cell taxonomies, synapse/receptor inventories, spatial coordinates, individual variation, and a human whole-brain connectome. Unknowns must remain unknown rather than fabricated.

## Research sources

- NCBI Bookshelf, Anatomy, Central Nervous System: https://www.ncbi.nlm.nih.gov/books/NBK542179/
- NCBI Bookshelf, Neuroanatomy, Ventricular System: https://www.ncbi.nlm.nih.gov/books/NBK532932/
- NCBI Bookshelf, Neuroanatomy, Reticular Formation: https://www.ncbi.nlm.nih.gov/books/NBK556102/
- NCBI Bookshelf, Neuroanatomy, Cerebral Cortex: https://www.ncbi.nlm.nih.gov/books/NBK537247/
- NLM MeSH, Brain: https://ncbi.nlm.nih.gov/mesh/68001921

These are introductory anchors, not an exhaustive bibliography. Structure-specific research records and primary references must be added as each region is expanded.
