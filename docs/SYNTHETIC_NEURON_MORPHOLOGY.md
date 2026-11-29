# Synthetic neuron morphology and connectomics

**Status:** Experimental geometric baseline; not a reproduction of Google MoGen.  
**Research inspiration:** Google Research, [AI-generated synthetic neurons speed up brain mapping](https://research.google/blog/ai-generated-synthetic-neurons-speed-up-brain-mapping/) (16 April 2026).

## What the research reports

The Google Research article describes MoGen (Neuronal Morphology Generation), a point-cloud flow-matching model based on PointInfinity. It was trained on 1,795 human-verified mouse-cortex axons by sampling points from reconstructed surfaces. Experts evaluated a mixture of real and generated neurite fragments. Synthetic morphologies were added to the PATHFINDER reconstruction training pipeline; using 10% simulated data reduced held-out mouse-axon reconstruction errors by 4.4%, mainly by reducing merge errors. The article also describes species-specific models for mouse, zebra finch and fruit fly.

This is a connectomics training-data improvement. It does not imply that generated point clouds are real neurons or that morphology generation directly improves cognition.

## What this repository implements now

`src/artificial_human/neural/morphology.py` provides a dependency-free, deterministic geometric baseline:

- 3D branching trees with explicit parent indices;
- axon/dendrite compartments and segment radii;
- seeded generation for reproducible tests;
- structural validation (single soma root, ordered acyclic parent links, finite coordinates and positive radii);
- geometry summaries (segment count, path length and branch points);
- explicit synthetic provenance and a flag that generated data are not biological observations;
- quantitative `morphology_metrics()` (Sholl profile, critical radius, leaf tortuosity, spatial extent, radius statistics, and near-collision proxy);
- deterministic cylindrical `sample_surface_points()` emitting explicitly labelled `synthetic_surface_point_cloud` coordinates;
- training-mix accounting that reports the actual synthetic fraction.

This is a data-contract and pipeline foundation. It is **not** MoGen's learned flow-matching model, does not consume electron-microscopy volumes, does not reconstruct neurites, and is not integrated into PATHFINDER (which is not part of this repository).

## Planned faithful integration

1. Adopt the released Google Research MoGen implementation under its published licence and exact dependency/checkpoint requirements; do not silently substitute this geometric baseline for MoGen.
2. Add curated, permissioned, species-labelled SWC or validated reconstruction ingestion with source, licence, species, brain region, cell type, resolution and split metadata.
3. Implement point-cloud surface sampling and train/validate a conditional flow-matching model; compare against the published model and geometric baselines.
4. Add morphology quality metrics: branch topology, Sholl intersections, cable length, radius distribution, tortuosity, spatial extent and self-intersection, plus expert review.
5. Keep training and test biological reconstructions disjoint by neuron/dataset to prevent leakage. Report real-only, synthetic-only and mixed-data results across multiple synthetic ratios, including 10%.
6. Integrate with a separately validated neurite segmentation/reconstruction task. Measure split and merge errors on held-out real data; do not claim the article's 4.4% improvement without reproducing its evaluation.
7. Only after these gates pass, expose the capability to the broader organism as a connectomics research tool. Synthetic geometry must never be inserted into live neural activity as if it were a measured biological connectome.

## Reproducibility

```python
from artificial_human.neural.morphology import GeneratorConfig, SyntheticNeuronGenerator

generator = SyntheticNeuronGenerator(GeneratorConfig(point_count=256))
neuron = generator.generate(
    neuron_id="mouse-cortex-synthetic-0001", species="mouse", seed=17
)
print(neuron.summary())
```

## Scientific and safety boundaries

- Generated samples are synthetic geometry, not evidence of a biological neuron.
- Species and region labels are metadata only; the baseline does not learn species-specific morphology.
- This is not medical software and makes no claims about an individual's brain.
- Real neural tissue, animal/human datasets and participant data require appropriate licensing, consent and institutional approvals.
- Keep synthetic and biological records separately labelled through all downstream datasets and evaluations.

## References

- Google Research article (2026): https://research.google/blog/ai-generated-synthetic-neurons-speed-up-brain-mapping/
- MoGen release and checkpoints: https://mogen-release.web.app/
- Google Research Connectomics code: https://github.com/google-research/connectomics/tree/main/connectomics/mogen
- MoGen paper: https://openreview.net/forum?id=HpIxllcNtb
