# Neuron taxonomy and population model

**Status:** Implemented as an evidence-aware software taxonomy and approximate population reference. This is not an 86-billion-agent simulation.

## Four independent classification axes

1. **Anatomical region:** cerebellum, cerebral cortex, and the remainder of the brain. The supplied rounded reference values are 69.0B, 16.0B, and 0.7B respectively.
2. **Functional role:** interneuron, sensory afferent, motor efferent, projection neuron, and neuromodulatory neuron. Projection and neuromodulatory labels are included because the three-way sensory/interneuron/motor split does not fully describe all CNS populations.
3. **Morphology:** multipolar, bipolar, pseudounipolar, and unipolar.
4. **Chemical phenotype:** glutamate, GABA, dopamine, serotonin, acetylcholine, norepinephrine, glycine, and other. Multiple transmitters are supported to represent co-release. Descriptions cover all groups; a scoped midbrain dopaminergic estimate is represented as a 400k–600k range (500k midpoint), not a whole-brain count.

A profile has one value for region, function and morphology, and a set of neurotransmitter phenotypes. The axes are orthogonal. For example, a cortical pyramidal cell is multipolar, glutamatergic, and typically a projection neuron. It should not be labeled a local interneuron merely because it participates in internal processing.

## Population estimate policy

The reference total is approximately 86 billion neurons. The three rounded regional values sum to 85.7 billion, leaving a 0.3-billion rounding gap. The implementation preserves this gap rather than inventing a residual population.

The 80% glutamatergic and 15–20% GABAergic values are exposed only as approximate **cerebral cortex** context, never as whole-brain constraints. Functional global counts and morphology/chemical whole-brain totals are deliberately unknown rather than fabricated. The often-repeated “over 99% interneurons” statement is not encoded as a fact: it depends on whether the denominator is CNS-only or the entire nervous system and how projection neurons are categorized. Sensory afferents include peripheral nervous system populations, so their denominator must be stated before any percentage is used. Qualitative definitions are provided for each functional, structural and chemical group. The dopamine estimate is explicitly scoped to the midbrain; serotonergic, noradrenergic and cholinergic descriptions identify major anatomical sources without inventing cell counts.

## API

- NeuronProfile: typed phenotype with region, function, morphology, multiple transmitters and optional polarity/projection metadata.
- NeuronTaxonomy.matches: query profiles across any combination of classification axes.
- NeuronTaxonomy.regional_estimates: approximate regional reference counts.
- NeuronTaxonomy.reference_counts_by_axis: known estimates plus explicit unknowns and qualitative group descriptions.
- FUNCTIONAL_GROUP_DESCRIPTIONS, STRUCTURAL_TYPE_DESCRIPTIONS and NEUROTRANSMITTER_DESCRIPTIONS: concise biological descriptions for every taxonomy member.
- CHEMICAL_POPULATION_ESTIMATES: scoped dopamine-neuron range for the human midbrain.
- validate_profiles: validates unique neuron IDs while allowing transmitter co-release.

## Scope and limitations

This is a compact taxonomy and population-parameter layer. It does not instantiate billions of neuron objects, claim exact global counts, or assert biological equivalence. Real dataset-backed population calibration remains a separate validation task requiring documented species, region, method, citation and license.
