"""The node catalog, whose texts an editor shows to the user."""
from skellytracker.core.pipelines import list_node_types


def test_the_type_of_a_param_has_no_module_path():
    types = {f"{node.type}.{param.name}": param.type for node in list_node_types() for param in node.params}
    assert types["redetect_trigger.fitness_checks"] == "list[MinKeypointScoreCheck | KeypointsWithinBboxRatioCheck | BboxAreaCollapseCheck | BoxMissingCheck]"
    assert not [name for name, text in types.items() if "skellytracker." in text]
