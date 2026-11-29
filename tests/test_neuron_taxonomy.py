from __future__ import annotations

import pytest

from artificial_human.neural.neuron_taxonomy import (
    BrainRegion,
    FunctionalType,
    Neurotransmitter,
    NeuronProfile,
    NeuronTaxonomy,
    PopulationEstimate,
    StructuralType,
    CHEMICAL_POPULATION_ESTIMATES,
    cortical_chemical_reference,
    validate_profiles,
)


def test_region_estimates_preserve_rounding_gap() -> None:
    estimates = NeuronTaxonomy.regional_estimates()
    assert [item.population for item in estimates] == [
        "cerebellum", "cerebral_cortex", "rest_of_brain"
    ]
    assert NeuronTaxonomy.estimated_regional_total() == 85_700_000_000
    assert NeuronTaxonomy.regional_rounding_gap() == 300_000_000


def test_profile_uses_orthogonal_axes() -> None:
    profile = NeuronProfile(
        neuron_id="cortex-pyramidal-1",
        region=BrainRegion.CEREBRAL_CORTEX,
        functional_type=FunctionalType.PROJECTION_NEURON,
        structural_type=StructuralType.MULTIPOLAR,
        neurotransmitters=frozenset({Neurotransmitter.GLUTAMATE}),
        excitatory=True,
        projection_target="other_cortical_area",
    )
    assert NeuronTaxonomy.matches(
        (profile,), region=BrainRegion.CEREBRAL_CORTEX,
        structural_type=StructuralType.MULTIPOLAR,
        neurotransmitter=Neurotransmitter.GLUTAMATE,
    ) == (profile,)


def test_multiple_transmitters_are_supported() -> None:
    profile = NeuronProfile(
        "co-release-1", BrainRegion.BRAINSTEM, FunctionalType.NEUROMODULATORY,
        StructuralType.MULTIPOLAR,
        frozenset({Neurotransmitter.ACETYLCHOLINE, Neurotransmitter.GLUTAMATE}),
    )
    assert len(profile.neurotransmitters) == 2


def test_duplicate_neuron_ids_are_rejected() -> None:
    profile = NeuronProfile(
        "same", BrainRegion.CEREBELLUM, FunctionalType.INTERNEURON,
        StructuralType.MULTIPOLAR, frozenset({Neurotransmitter.GABA}),
    )
    with pytest.raises(ValueError, match="unique"):
        validate_profiles((profile, profile))


def test_estimate_validation_and_cortical_scope_note() -> None:
    with pytest.raises(ValueError):
        PopulationEstimate("bad", 10, "neurons", "brain", share_of_reference=1.2)
    reference = cortical_chemical_reference()
    assert reference["glutamatergic_share"] == 0.80
    assert "entire brain" in str(reference["warning"])


def test_classification_descriptions_cover_all_four_systems() -> None:
    from artificial_human.neural.neuron_taxonomy import (
        CHEMICAL_POPULATION_ESTIMATES,
        FUNCTIONAL_GROUP_DESCRIPTIONS,
        NEUROTRANSMITTER_DESCRIPTIONS,
        STRUCTURAL_TYPE_DESCRIPTIONS,
    )
    assert set(FUNCTIONAL_GROUP_DESCRIPTIONS) == set(FunctionalType)
    assert set(STRUCTURAL_TYPE_DESCRIPTIONS) == set(StructuralType)
    assert set(NEUROTRANSMITTER_DESCRIPTIONS) == set(Neurotransmitter)
    dopamine = CHEMICAL_POPULATION_ESTIMATES[0]
    assert dopamine.scope == "human midbrain"
    assert (dopamine.lower_bound, dopamine.upper_bound) == (400_000, 600_000)


def test_reference_counts_include_scoped_chemical_estimate() -> None:
    counts = NeuronTaxonomy.reference_counts_by_axis()
    assert counts["chemical_population_estimates"] == CHEMICAL_POPULATION_ESTIMATES
    assert counts["functional"][FunctionalType.INTERNEURON.value] is None
