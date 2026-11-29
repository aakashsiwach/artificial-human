"""Evidence-aware neuron taxonomy and approximate population references.

Classification axes are independent: one neuron has an anatomical region,
functional role and morphology, and may release multiple neurotransmitters.
Counts are approximate reference parameters, not exact cell-by-cell totals.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final


class BrainRegion(StrEnum):
    CEREBELLUM = "cerebellum"
    CEREBRAL_CORTEX = "cerebral_cortex"
    REST_OF_BRAIN = "rest_of_brain"
    BRAINSTEM = "brainstem"
    SPINAL_CORD = "spinal_cord"
    PERIPHERAL_NERVOUS_SYSTEM = "peripheral_nervous_system"


class FunctionalType(StrEnum):
    INTERNEURON = "interneuron"
    SENSORY_AFFERENT = "sensory_afferent"
    MOTOR_EFFERENT = "motor_efferent"
    PROJECTION_NEURON = "projection_neuron"
    NEUROMODULATORY = "neuromodulatory"


class StructuralType(StrEnum):
    MULTIPOLAR = "multipolar"
    BIPOLAR = "bipolar"
    PSEUDOUNIPOLAR = "pseudounipolar"
    UNIPOLAR = "unipolar"


class Neurotransmitter(StrEnum):
    GLUTAMATE = "glutamate"
    GABA = "gaba"
    DOPAMINE = "dopamine"
    SEROTONIN = "serotonin"
    ACETYLCHOLINE = "acetylcholine"
    NOREPINEPHRINE = "norepinephrine"
    GLYCINE = "glycine"
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class PopulationEstimate:
    population: str
    estimate: int
    unit: str
    scope: str
    share_of_reference: float | None = None
    lower_bound: int | None = None
    upper_bound: int | None = None
    evidence_note: str = ""

    def __post_init__(self) -> None:
        if not self.population.strip() or not self.scope.strip() or not self.unit.strip():
            raise ValueError("population, unit and scope are required")
        if isinstance(self.estimate, bool) or not isinstance(self.estimate, int) or self.estimate < 0:
            raise ValueError("estimate must be a non-negative integer")
        if self.lower_bound is not None and (
            isinstance(self.lower_bound, bool)
            or not isinstance(self.lower_bound, int)
            or self.lower_bound < 0
            or self.lower_bound > self.estimate
        ):
            raise ValueError("lower_bound must be an integer between zero and estimate")
        if self.upper_bound is not None and (
            isinstance(self.upper_bound, bool)
            or not isinstance(self.upper_bound, int)
            or self.upper_bound < self.estimate
        ):
            raise ValueError("upper_bound cannot be below estimate")
        if self.share_of_reference is not None and (
            isinstance(self.share_of_reference, bool)
            or not isinstance(self.share_of_reference, (int, float))
            or not 0 <= self.share_of_reference <= 1
        ):
            raise ValueError("share_of_reference must be in [0, 1]")


REFERENCE_TOTAL_NEURONS: Final[int] = 86_000_000_000

# Rounded values sum to 85.7B; the 0.3B difference is preserved as a rounding gap.
REGIONAL_POPULATIONS: Final[tuple[PopulationEstimate, ...]] = (
    PopulationEstimate("cerebellum", 69_000_000_000, "neurons", "human whole brain", 0.80,
                       evidence_note="Approximate rounded estimate"),
    PopulationEstimate("cerebral_cortex", 16_000_000_000, "neurons", "human whole brain", 0.19,
                       evidence_note="Approximate rounded estimate"),
    PopulationEstimate("rest_of_brain", 700_000_000, "neurons", "human whole brain", 0.01,
                       evidence_note="Approximate rounded estimate; includes other brain regions"),
)


# Qualitative definitions deliberately avoid unsupported whole-nervous-system shares.
FUNCTIONAL_GROUP_DESCRIPTIONS: Final[dict[FunctionalType, str]] = {
    FunctionalType.INTERNEURON: "Local CNS processing and connections between neurons.",
    FunctionalType.SENSORY_AFFERENT: "Carries receptor information toward the CNS.",
    FunctionalType.MOTOR_EFFERENT: "Carries CNS commands toward muscles or glands.",
    FunctionalType.PROJECTION_NEURON: "Projects to another brain or spinal-cord region; may be excitatory or inhibitory.",
    FunctionalType.NEUROMODULATORY: "Modulates circuit activity, often through diffuse projections.",
}

STRUCTURAL_TYPE_DESCRIPTIONS: Final[dict[StructuralType, str]] = {
    StructuralType.MULTIPOLAR: "One axon and multiple dendrites; common in the human CNS.",
    StructuralType.BIPOLAR: "One axon and one dendrite; found in specialized sensory pathways.",
    StructuralType.PSEUDOUNIPOLAR: "One process that bifurcates; typical of many primary sensory neurons.",
    StructuralType.UNIPOLAR: "A single process; uncommon in mature humans and seen during development.",
}

CHEMICAL_POPULATION_ESTIMATES: Final[tuple[PopulationEstimate, ...]] = (
    PopulationEstimate(
        "dopaminergic_midbrain_neurons", 500_000, "neurons", "human midbrain",
        lower_bound=400_000, upper_bound=600_000,
        evidence_note="Approximate range; midpoint stored as estimate, not an exact census.",
    ),
)

NEUROTRANSMITTER_DESCRIPTIONS: Final[dict[Neurotransmitter, str]] = {
    Neurotransmitter.GLUTAMATE: "Major excitatory transmitter; cortical share reference is scoped separately.",
    Neurotransmitter.GABA: "Major inhibitory transmitter; cortical share reference is scoped separately.",
    Neurotransmitter.DOPAMINE: "Involved in reward, motivation and movement; many neurons are in midbrain nuclei.",
    Neurotransmitter.SEROTONIN: "Involved in mood, sleep and appetite; cell bodies cluster in brainstem raphe nuclei.",
    Neurotransmitter.ACETYLCHOLINE: "Involved in muscle activation, attention and memory.",
    Neurotransmitter.NOREPINEPHRINE: "Involved in alertness and stress responses; locus coeruleus is a major source.",
    Neurotransmitter.GLYCINE: "An important inhibitory transmitter, especially in spinal cord and brainstem.",
    Neurotransmitter.OTHER: "Other or not-yet-specified chemical phenotypes.",
}


@dataclass(frozen=True, slots=True)
class NeuronProfile:
    neuron_id: str
    region: BrainRegion
    functional_type: FunctionalType
    structural_type: StructuralType
    neurotransmitters: frozenset[Neurotransmitter]
    excitatory: bool | None = None
    projection_target: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.neuron_id.strip():
            raise ValueError("neuron_id is required")
        if not isinstance(self.region, BrainRegion):
            raise ValueError("region must be a BrainRegion")
        if not isinstance(self.functional_type, FunctionalType):
            raise ValueError("functional_type must be a FunctionalType")
        if not isinstance(self.structural_type, StructuralType):
            raise ValueError("structural_type must be a StructuralType")
        if not isinstance(self.neurotransmitters, frozenset) or not self.neurotransmitters or any(
            not isinstance(item, Neurotransmitter) for item in self.neurotransmitters
        ):
            raise ValueError("one or more valid neurotransmitters are required")
        if self.excitatory is not None and not isinstance(self.excitatory, bool):
            raise ValueError("excitatory must be bool or None")
        if self.projection_target is not None and not self.projection_target.strip():
            raise ValueError("projection_target cannot be blank")


class NeuronTaxonomy:
    @staticmethod
    def matches(
        profiles: tuple[NeuronProfile, ...],
        *,
        region: BrainRegion | None = None,
        functional_type: FunctionalType | None = None,
        structural_type: StructuralType | None = None,
        neurotransmitter: Neurotransmitter | None = None,
    ) -> tuple[NeuronProfile, ...]:
        return tuple(
            profile for profile in profiles
            if (region is None or profile.region == region)
            and (functional_type is None or profile.functional_type == functional_type)
            and (structural_type is None or profile.structural_type == structural_type)
            and (neurotransmitter is None or neurotransmitter in profile.neurotransmitters)
        )

    @staticmethod
    def regional_estimates() -> tuple[PopulationEstimate, ...]:
        return REGIONAL_POPULATIONS

    @staticmethod
    def estimated_regional_total() -> int:
        return sum(item.estimate for item in REGIONAL_POPULATIONS)

    @staticmethod
    def regional_rounding_gap() -> int:
        return REFERENCE_TOTAL_NEURONS - NeuronTaxonomy.estimated_regional_total()

    @staticmethod
    def reference_counts_by_axis() -> dict[str, object]:
        return {
            "brain_region": REGIONAL_POPULATIONS,
            "chemical_population_estimates": CHEMICAL_POPULATION_ESTIMATES,
            "functional": {
                item.value: None for item in FunctionalType
            },
            "structural": {item.value: None for item in StructuralType},
            "neurotransmitter": {item.value: None for item in Neurotransmitter},
            "functional_descriptions": FUNCTIONAL_GROUP_DESCRIPTIONS,
            "structural_descriptions": STRUCTURAL_TYPE_DESCRIPTIONS,
            "neurotransmitter_descriptions": NEUROTRANSMITTER_DESCRIPTIONS,
            "note": "Unknown global counts remain None; the frequently repeated >99% interneuron claim is not treated as a validated whole-CNS estimate because its denominator and taxonomy vary.",
        }


def validate_profiles(profiles: tuple[NeuronProfile, ...]) -> None:
    if any(not isinstance(profile, NeuronProfile) for profile in profiles):
        raise ValueError("all entries must be NeuronProfile instances")
    identifiers = [profile.neuron_id for profile in profiles]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("neuron_id values must be unique")


def cortical_chemical_reference() -> dict[str, float | str]:
    return {
        "glutamatergic_share": 0.80,
        "gabaergic_share_lower": 0.15,
        "gabaergic_share_upper": 0.20,
        "scope": "cerebral cortex; approximate literature-level proportions",
        "warning": "Do not apply these proportions to the entire brain.",
    }
