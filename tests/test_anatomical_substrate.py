from artificial_human.anatomy import (
    ALL_CONNECTIONS, ALL_STRUCTURES, VENTRICULAR_FLOW, children_of,
    get_structure, validate_atlas,
)

def test_expanded_atlas_references_resolve():
    assert validate_atlas() == ()
    assert len(ALL_STRUCTURES) > 150
    assert len(ALL_CONNECTIONS) >= 18

def test_telencephalon_has_deep_and_cortical_subdivisions():
    assert get_structure("frontal_lobe").parent_id == "cortex"
    assert get_structure("dentate_gyrus").parent_id == "hippocampal_formation"
    assert get_structure("globus_pallidus_external").parent_id == "globus_pallidus"
    assert get_structure("broca_region").evidence.value == "approximate_functional_localization"

def test_diencephalic_nuclei_are_nested():
    assert get_structure("lateral_geniculate_nucleus").parent_id == "thalamus"
    assert get_structure("suprachiasmatic_nucleus").parent_id == "hypothalamus"

def test_brainstem_regions_are_explicit():
    assert get_structure("locus_coeruleus").parent_id == "pontine_tegmentum"
    assert get_structure("prebotzinger_complex").parent_id == "ventral_respiratory_group"
    assert get_structure("pyramidal_decussation").parent_id == "medulla"

def test_cerebellar_layers_and_interposed_nuclei_are_explicit():
    assert get_structure("purkinje_layer").parent_id == "cerebellar_cortex"
    assert get_structure("emboliform_nucleus").parent_id == "interposed_nuclei"
    assert get_structure("globose_nucleus").parent_id == "interposed_nuclei"

def test_pathway_inventory_contains_named_systems():
    assert {c.id for c in ALL_CONNECTIONS} >= {
        "corticospinal", "spinothalamic", "dorsal_column_medial_lemniscus",
        "visual_thalamocortical", "auditory_thalamocortical",
        "corticopontocerebellar", "cerebellothalamic",
    }

def test_children_query_returns_direct_children():
    assert {item.id for item in children_of("forebrain")} == {"telencephalon", "diencephalon"}

def test_fourth_ventricle_outlets_are_represented():
    assert "fourth_ventricle" in VENTRICULAR_FLOW.sequence
    assert get_structure("foramen_magendie").parent_id == "fourth_ventricle"
    assert get_structure("foramina_luschka").parent_id == "fourth_ventricle"

def test_nervous_system_root_and_cns_pns_hierarchy():
    assert get_structure("nervous_system").parent_id is None
    assert get_structure("central_nervous_system").parent_id == "nervous_system"
    assert get_structure("peripheral_nervous_system").parent_id == "nervous_system"
    assert get_structure("brain").parent_id == "central_nervous_system"
    assert get_structure("spinal_cord").parent_id == "central_nervous_system"
    assert get_structure("forebrain").parent_id == "brain"
    assert get_structure("midbrain").parent_id == "brain"
    assert get_structure("hindbrain").parent_id == "brain"
    assert get_structure("sympathetic_division").parent_id == "autonomic_nervous_system"
    assert get_structure("parasympathetic_division").parent_id == "autonomic_nervous_system"
