import numpy as np
import pytest

from memory_machine.experiments.mm06_visual_features import (
    STIMULI_REVISION,
    _cosine_similarity,
    _pearson_similarity,
    _top_k_binary,
    _validate_positive_int,
    _stimulus_group_key,
    _image_disjoint_group_labels,
    _joint_generalization_group_labels,
    _joint_generalization_fold_diagnostics,
    _joint_graph_diagnostics,
)


def test_stimulus_source_is_pinned_to_an_immutable_commit():
    assert len(STIMULI_REVISION) == 40
    assert all(character in "0123456789abcdef" for character in STIMULI_REVISION)


def test_visual_patch_code_has_exact_sparsity():
    values = np.arange(128, dtype=np.float64)
    code = _top_k_binary(values, k=16)
    assert code.shape == (128,)
    assert code.dtype == np.bool_
    assert int(code.sum()) == 16
    assert np.all(code[-16:])


def test_visual_patch_code_resolves_ties_by_lower_index():
    code = _top_k_binary(np.ones(128), k=3)
    assert np.flatnonzero(code).tolist() == [0, 1, 2]


@pytest.mark.parametrize("values", [np.zeros(127), np.zeros((8, 8))])
def test_visual_patch_code_rejects_wrong_number_of_values(values):
    with pytest.raises(ValueError, match="exactly 128"):
        _top_k_binary(values)


@pytest.mark.parametrize("k", [0, 129])
def test_visual_patch_code_rejects_out_of_range_sparsity(k):
    with pytest.raises(ValueError, match="between 1 and 128"):
        _top_k_binary(np.zeros(128), k=k)


@pytest.mark.parametrize("k", [1.5, True])
def test_visual_patch_code_rejects_non_integer_sparsity(k):
    with pytest.raises(TypeError, match="must be an integer"):
        _top_k_binary(np.zeros(128), k=k)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_visual_patch_code_rejects_non_finite_values(bad_value):
    values = np.zeros(128)
    values[10] = bad_value
    with pytest.raises(ValueError, match="must all be finite"):
        _top_k_binary(values)


def test_visual_similarity_metrics_return_one_for_identical_vectors():
    values = np.linspace(0.0, 1.0, 128)
    assert np.isclose(_cosine_similarity(values, values), 1.0)
    assert np.isclose(_pearson_similarity(values, values), 1.0)



@pytest.mark.parametrize("value", [1, 2, np.int64(3)])
def test_mm06_positive_integer_validation_accepts_positive_integers(value):
    assert _validate_positive_int("n_bootstrap", value) == int(value)


@pytest.mark.parametrize("value", [0, -1, 1.5, True, np.bool_(False), "3"])
def test_mm06_positive_integer_validation_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="must be a positive integer"):
        _validate_positive_int("n_seed_blocks", value)



def test_stimulus_group_key_is_order_invariant():
    first = _stimulus_group_key("image-a.jpg", "image-b.jpg", "image-c.jpg")
    reordered = _stimulus_group_key("image-a.jpg", "image-c.jpg", "image-b.jpg")
    assert first == reordered


def test_stimulus_group_key_changes_when_any_stimulus_changes():
    first = _stimulus_group_key("image-a.jpg", "image-b.jpg", "image-c.jpg")
    changed = _stimulus_group_key("image-a.jpg", "image-b.jpg", "image-d.jpg")
    assert first != changed



def test_image_disjoint_groups_join_trials_that_share_any_image():
    rows = [
        {"current": "a.jpg", "image_a": "b.jpg", "image_b": "c.jpg"},
        {"current": "d.jpg", "image_a": "c.jpg", "image_b": "e.jpg"},
        {"current": "x.jpg", "image_a": "y.jpg", "image_b": "z.jpg"},
    ]
    labels, components = _image_disjoint_group_labels(rows)
    assert labels[0] == labels[1]
    assert labels[2] != labels[0]
    assert len(components) == 2
    assert sorted(item["n_unique_images"] for item in components) == [3, 5]


def test_image_disjoint_groups_are_invariant_to_member_order():
    rows = [
        {"current": "a.jpg", "image_a": "b.jpg", "image_b": "c.jpg"},
        {"current": "c.jpg", "image_a": "a.jpg", "image_b": "b.jpg"},
    ]
    labels, components = _image_disjoint_group_labels(rows)
    assert labels == [labels[0], labels[0]]
    assert len(components) == 1
    assert components[0]["n_unique_images"] == 3


def test_image_disjoint_groups_reject_missing_image_names():
    rows = [
        {"current": "a.jpg", "image_a": "b.jpg", "image_b": ""},
    ]
    with pytest.raises(ValueError, match="all three stimulus image names"):
        _image_disjoint_group_labels(rows)



def test_image_disjoint_fold_diagnostics_report_balanced_auditable_folds():
    from memory_machine.experiments.mm06_visual_features import (
        _image_disjoint_fold_diagnostics,
    )

    rows = []
    for index, prefix in enumerate(("a", "d", "g")):
        rows.append({
            "image_component": f"component-{index}",
            "participant": f"participant-{index % 2}",
            "response_new": index % 2,
            "current": f"{prefix}.jpg",
            "image_a": f"{prefix}1.jpg",
            "image_b": f"{prefix}2.jpg",
        })
    diagnostics = _image_disjoint_fold_diagnostics(rows)
    assert len(diagnostics) == 3
    for fold in diagnostics:
        assert fold["n_shared_images"] == 0
        assert fold["n_test_images"] == 3
        assert fold["n_train_images"] == 6
        assert fold["n_test_trials"] == 1
        assert fold["test_old_trials"] + fold["test_new_trials"] == 1


def test_image_disjoint_fold_diagnostics_fail_on_image_leakage():
    from memory_machine.experiments.mm06_visual_features import (
        _image_disjoint_fold_diagnostics,
    )

    rows = [
        {
            "image_component": "component-a",
            "participant": "participant-1",
            "response_new": 0,
            "current": "shared.jpg",
            "image_a": "a1.jpg",
            "image_b": "a2.jpg",
        },
        {
            "image_component": "component-b",
            "participant": "participant-1",
            "response_new": 1,
            "current": "shared.jpg",
            "image_a": "b1.jpg",
            "image_b": "b2.jpg",
        },
        {
            "image_component": "component-c",
            "participant": "participant-2",
            "response_new": 0,
            "current": "c.jpg",
            "image_a": "c1.jpg",
            "image_b": "c2.jpg",
        },
    ]
    with pytest.raises(RuntimeError, match="leaks"):
        _image_disjoint_fold_diagnostics(rows)



def test_joint_generalization_groups_link_shared_participants_and_images():
    rows = [
        {"participant": "p1", "image_component": "i1"},
        {"participant": "p1", "image_component": "i2"},
        {"participant": "p2", "image_component": "i2"},
        {"participant": "p3", "image_component": "i3"},
    ]
    labels, components = _joint_generalization_group_labels(rows)
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] != labels[0]
    assert len(components) == 2
    assert sorted(item["n_participants"] for item in components) == [1, 2]
    assert sorted(item["n_image_components"] for item in components) == [1, 2]


def test_joint_generalization_groups_are_infeasible_when_graph_is_connected():
    rows = [
        {"participant": "p1", "image_component": "i1"},
        {"participant": "p2", "image_component": "i1"},
        {"participant": "p2", "image_component": "i2"},
        {"participant": "p3", "image_component": "i2"},
    ]
    labels, components = _joint_generalization_group_labels(rows)
    assert len(set(labels)) == 1
    assert len(components) == 1
    assert components[0]["n_participants"] == 3
    assert components[0]["n_image_components"] == 2


def test_joint_generalization_fold_diagnostics_have_no_shared_entities():
    rows = []
    for index in range(3):
        rows.append({
            "joint_component": f"joint-{index}",
            "participant": f"p{index}",
            "image_component": f"i{index}",
            "response_new": index % 2,
        })
    diagnostics = _joint_generalization_fold_diagnostics(rows)
    assert len(diagnostics) == 3
    for fold in diagnostics:
        assert fold["n_shared_participants"] == 0
        assert fold["n_shared_image_components"] == 0
        assert fold["n_test_trials"] == 1



def test_github_api_headers_use_workflow_token_when_available(monkeypatch):
    from memory_machine.experiments.mm06_visual_features import _github_api_headers

    monkeypatch.setenv("GITHUB_TOKEN", "test-read-only-token")
    headers = _github_api_headers()
    assert headers["Authorization"] == "Bearer test-read-only-token"
    assert headers["User-Agent"] == "The-Memory-Machine-MM06/1.0"


def test_github_api_headers_remain_usable_without_token(monkeypatch):
    from memory_machine.experiments.mm06_visual_features import _github_api_headers

    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    headers = _github_api_headers()
    assert "Authorization" not in headers
    assert headers["User-Agent"] == "The-Memory-Machine-MM06/1.0"



def test_joint_graph_diagnostics_deduplicate_edges_and_find_articulation_points_and_bridges():
    rows = [
        {"participant": "p1", "image_component": "i1"},
        {"participant": "p1", "image_component": "i1"},
        {"participant": "p1", "image_component": "i2"},
        {"participant": "p2", "image_component": "i2"},
        {"participant": "p3", "image_component": "i3"},
    ]
    summary, nodes, edges, components = _joint_graph_diagnostics(rows)

    assert summary == [{
        "n_participants": 3,
        "n_image_components": 3,
        "n_nodes": 6,
        "n_edges": 4,
        "n_connected_components": 2,
        "n_articulation_points": 2,
        "n_bridges": 4,
        "largest_component_nodes": 4,
        "largest_component_edges": 3,
    }]
    assert len(edges) == 4
    assert sorted(item["n_nodes"] for item in components) == [2, 4]
    assert {item["node_id"] for item in nodes if item["is_articulation_point"]} == {
        "participant-0000", "image-component-0001"
    }
    assert all(item["is_bridge"] for item in edges)
    exported = repr((summary, nodes, edges, components))
    for raw_identifier in ("p1", "p2", "p3", "i1", "i2", "i3"):
        assert raw_identifier not in exported


def test_joint_graph_diagnostics_detect_cycle_without_articulation_or_bridges():
    rows = [
        {"participant": "p1", "image_component": "i1"},
        {"participant": "p1", "image_component": "i2"},
        {"participant": "p2", "image_component": "i1"},
        {"participant": "p2", "image_component": "i2"},
    ]
    summary, nodes, edges, components = _joint_graph_diagnostics(rows)

    assert summary[0]["n_connected_components"] == 1
    assert summary[0]["n_articulation_points"] == 0
    assert summary[0]["n_bridges"] == 0
    assert not any(item["is_articulation_point"] for item in nodes)
    assert not any(item["is_bridge"] for item in edges)
    assert len(components) == 1


def test_joint_graph_diagnostics_empty_input_returns_zero_summary():
    summary, nodes, edges, components = _joint_graph_diagnostics([])
    assert summary[0]["n_nodes"] == 0
    assert summary[0]["n_edges"] == 0
    assert summary[0]["n_connected_components"] == 0
    assert nodes == []
    assert edges == []
    assert components == []


def test_joint_graph_diagnostics_rejects_missing_identifiers():
    with pytest.raises(ValueError, match="participant and image_component"):
        _joint_graph_diagnostics([{"participant": "p1", "image_component": ""}])
