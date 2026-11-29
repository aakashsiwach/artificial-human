from artificial_human.anatomy import get_structure, validate_atlas, VENTRICULAR_FLOW

def test_primary_and_secondary_brain_divisions():
    assert get_structure("forebrain").developmental_division == "prosencephalon"
    assert get_structure("midbrain").developmental_division == "mesencephalon"
    assert get_structure("hindbrain").developmental_division == "rhombencephalon"
    assert get_structure("telencephalon").parent_id == "forebrain"
    assert get_structure("diencephalon").parent_id == "forebrain"
    assert get_structure("metencephalon").parent_id == "hindbrain"
    assert get_structure("myelencephalon").parent_id == "hindbrain"

def test_parent_references_and_connection_endpoints_are_valid():
    assert validate_atlas() == ()

def test_basal_ganglia_anatomical_locations_are_not_conflated():
    assert get_structure("substantia_nigra").parent_id == "midbrain"
    assert get_structure("subthalamic_nucleus").parent_id == "diencephalon"

def test_ventricular_flow_is_ordered():
    assert VENTRICULAR_FLOW.sequence[0] == "lateral_ventricles"
    assert VENTRICULAR_FLOW.sequence[-1] == "central_canal"

def test_hemispheres_are_explicitly_lateralized():
    assert get_structure("hemisphere_left").laterality == "left"
    assert get_structure("hemisphere_right").laterality == "right"
