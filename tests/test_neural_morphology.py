from __future__ import annotations

import pytest

from artificial_human.neural.morphology import (
    GeneratorConfig,
    SyntheticNeuronGenerator,
    mix_synthetic_examples,
)


def test_generation_is_reproducible_and_synthetic() -> None:
    generator = SyntheticNeuronGenerator(GeneratorConfig(point_count=64))
    first = generator.generate(neuron_id="sample-a", species="mouse", seed=42)
    second = generator.generate(neuron_id="sample-a", species="mouse", seed=42)
    assert first == second
    first.validate()
    assert len(first.points) == 64
    assert first.points[0].compartment == "soma"
    assert first.provenance == "synthetic"
    assert first.biological_observation is False


def test_parent_links_form_ordered_tree() -> None:
    neuron = SyntheticNeuronGenerator(
        GeneratorConfig(point_count=32)
    ).generate(neuron_id="tree", seed=7)
    assert neuron.points[0].parent_index is None
    assert all(
        point.parent_index is None or point.parent_index < index
        for index, point in enumerate(neuron.points)
    )
    assert neuron.summary()["edge_count"] == 31


def test_summary_contains_geometry_metrics() -> None:
    neuron = SyntheticNeuronGenerator(
        GeneratorConfig(point_count=24)
    ).generate(neuron_id="metrics", seed=3)
    summary = neuron.summary()
    assert summary["point_count"] == 24
    assert summary["total_path_length"] > 0
    assert summary["mean_segment_length"] > 0


@pytest.mark.parametrize("config", [
    GeneratorConfig(point_count=7),
    GeneratorConfig(point_count=16, branch_probability=1.5),
    GeneratorConfig(point_count=16, step_length=0),
])
def test_invalid_configuration_is_rejected(config: GeneratorConfig) -> None:
    with pytest.raises(ValueError):
        SyntheticNeuronGenerator(config)


def test_training_mix_keeps_provenance_counts_separate() -> None:
    result = mix_synthetic_examples(90, 10, synthetic_fraction=0.1)
    assert result["total_count"] == 100
    assert result["actual_synthetic_fraction"] == pytest.approx(0.1)
    assert result["real_count"] == 90
    assert result["synthetic_count"] == 10


def test_training_mix_rejects_negative_counts() -> None:
    with pytest.raises(ValueError):
        mix_synthetic_examples(-1, 2, synthetic_fraction=0.1)


def test_morphology_metrics_and_surface_point_cloud() -> None:
    neuron = SyntheticNeuronGenerator(
        GeneratorConfig(point_count=48)
    ).generate(neuron_id="sholl-sample", species="mouse", seed=11)
    metrics = neuron.morphology_metrics(shell_step=2.0, shell_count=10)
    assert metrics["biological_observation"] is False
    assert metrics["sholl_max_crossings"] >= 1
    assert len(metrics["sholl_profile"]) == 10
    assert metrics["mean_tortuosity"] >= 1.0
    assert metrics["spatial_extent"]["bounding_volume"] >= 0.0
    assert metrics["radius_stats"]["min"] > 0.0

    cloud = neuron.sample_surface_points(count=128, seed=5)
    assert cloud["provenance"] == "synthetic_surface_point_cloud"
    assert cloud["biological_observation"] is False
    assert cloud["point_count"] == 128
    assert len(cloud["points"]) == 128
