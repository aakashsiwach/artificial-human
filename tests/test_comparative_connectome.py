from artificial_human.connectomics.comparative import (
    WHITE_1986,
    NeuronRecord,
    SynapseKind,
    SynapticConnection,
    validate_connectome,
)


def test_white_1986_reference_metadata_preserves_reported_counts():
    assert WHITE_1986.neuron_count_reported == 302
    assert WHITE_1986.neuron_class_count_reported == 118
    assert WHITE_1986.chemical_synapses_reported == 5000
    assert WHITE_1986.neuromuscular_junctions_reported == 2000
    assert WHITE_1986.gap_junctions_reported == 600


def test_connectome_validator_accepts_provenance_matched_records():
    neurons = (
        NeuronRecord("AVAL", "AVA", "left", WHITE_1986.dataset_id),
        NeuronRecord("AVAR", "AVA", "right", WHITE_1986.dataset_id),
    )
    edges = (
        SynapticConnection(
            "AVAL", "AVAR", SynapseKind.GAP_JUNCTION, 1,
            WHITE_1986.dataset_id,
        ),
    )
    assert validate_connectome(WHITE_1986, neurons, edges) == ()


def test_connectome_validator_rejects_unknown_endpoints():
    neurons = (NeuronRecord("AVAL", "AVA", "left", WHITE_1986.dataset_id),)
    edges = (
        SynapticConnection(
            "MISSING", "AVAL", SynapseKind.CHEMICAL, 1,
            WHITE_1986.dataset_id,
        ),
    )
    assert "unknown source neuron: MISSING" in validate_connectome(
        WHITE_1986, neurons, edges
    )


def test_neuromuscular_connection_requires_muscle_target():
    try:
        SynapticConnection(
            "AVAL", "AVAR", SynapseKind.NEUROMUSCULAR, 1,
            WHITE_1986.dataset_id,
        )
    except ValueError as exc:
        assert "must target a muscle" in str(exc)
    else:
        raise AssertionError("invalid neuromuscular edge was accepted")
