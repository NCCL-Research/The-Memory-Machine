"""MM-06: visual-feature and MM-01 encoder comparison on fractal stimuli.

Only the object-recognition stimuli referenced by the public OSF behavioural
workbook are downloaded. Raw images and participant identifiers are never
included in exported artifacts.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from memory_machine.associative import WillshawAssociativeMemory
from memory_machine.encoding.encoders import build_mm01_encoders
from memory_machine.experiments.mm05_pattern_separation import (
    _load_workbook_rows,
    _normalise_id,
    _participant_bootstrap,
    download_osf_workbooks,
)

STIMULI_REPO = "zs-nemecz/terkepesz"
STIMULI_REVISION = "55f470787d96e5e0f13afafd7711db954d6ddd4a"
ENCODER_NAMES = (
    "identity",
    "gaussian_threshold",
    "kwta",
    "random_hash",
)
RAW_FEATURE_NAMES = ("pixel", "histogram", "ssim", "hog")
WILLSHAW_THRESHOLDS = (0.5, 0.75, 1.0, 1.25)


def _basename(value: Any) -> str:
    return PurePosixPath(str(value).replace("\\", "/")).name.casefold()


def _top_k_binary(values: np.ndarray, k: int = 16) -> np.ndarray:
    """Encode a 16x8 grid as a 128-bit code with exactly k active patches."""
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise TypeError("k must be an integer")
    if not 1 <= k <= 128:
        raise ValueError("k must be between 1 and 128")
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size != 128:
        raise ValueError("visual patch vector must contain exactly 128 values")
    if not np.all(np.isfinite(array)):
        raise ValueError("visual patch values must all be finite")
    indices = np.argsort(-array, kind="stable")[:k]
    result = np.zeros(128, dtype=np.bool_)
    result[indices] = True
    return result


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float(np.dot(a, b) / denominator)


def _pearson_similarity(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    if np.std(a) == 0.0 or np.std(b) == 0.0:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _image_features(image_bytes: bytes) -> dict[str, np.ndarray | float]:
    from PIL import Image
    from skimage.feature import hog

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    resized = image.resize((64, 64), Image.Resampling.LANCZOS)
    gray_image = resized.convert("L")
    gray = np.asarray(gray_image, dtype=np.float32) / 255.0
    rgb = np.asarray(resized, dtype=np.uint8)

    small = gray_image.resize((16, 8), Image.Resampling.LANCZOS)
    patch_values = np.asarray(small, dtype=np.float32).reshape(-1)

    hist_parts = []
    for channel in range(3):
        histogram, _ = np.histogram(
            rgb[:, :, channel], bins=16, range=(0, 256)
        )
        histogram = histogram.astype(np.float64)
        histogram /= max(float(histogram.sum()), 1.0)
        hist_parts.append(histogram)
    color_histogram = np.concatenate(hist_parts)

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return {
        "gray": gray,
        "patch_code": _top_k_binary(patch_values, k=16),
        "histogram": color_histogram,
        "hog": np.asarray(hog_features, dtype=np.float64),
    }


def _pair_features(
    current: dict,
    encoded: dict,
) -> dict[str, float]:
    from skimage.metrics import structural_similarity

    gray_current = current["gray"]
    gray_encoded = encoded["gray"]
    pixel_similarity = _pearson_similarity(gray_current, gray_encoded)
    histogram_similarity = _cosine_similarity(
        current["histogram"], encoded["histogram"]
    )
    hog_similarity = _cosine_similarity(current["hog"], encoded["hog"])
    ssim_similarity = float(structural_similarity(
        gray_current, gray_encoded, data_range=1.0
    ))
    return {
        "pixel": 1.0 - pixel_similarity,
        "histogram": 1.0 - histogram_similarity,
        "ssim": 1.0 - ssim_similarity,
        "hog": 1.0 - hog_similarity,
    }


def _github_api_headers() -> dict[str, str]:
    """Use the workflow's read-only token when available to avoid anonymous API limits."""
    headers = {"User-Agent": "The-Memory-Machine-MM06/1.0"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _download_image_features(
    filenames: set[str],
    cache_dir: Path,
) -> dict[str, dict]:
    request = urllib.request.Request(
        f"https://api.github.com/repos/{STIMULI_REPO}/git/trees/"
        f"{STIMULI_REVISION}?recursive=1",
        headers=_github_api_headers(),
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        tree = json.loads(response.read().decode("utf-8"))["tree"]

    path_map: dict[str, str] = {}
    for item in tree:
        path = item.get("path", "")
        if (
            item.get("type") == "blob"
            and path.startswith("html/resources/stimuli/")
            and path.lower().endswith((".jpg", ".jpeg", ".png"))
        ):
            name = PurePosixPath(path).name.casefold()
            if name in path_map and path_map[name] != path:
                raise ValueError(f"duplicate stimulus basename in source repository: {name}")
            path_map[name] = path

    missing = filenames - set(path_map)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} referenced stimuli are absent from the source repository"
        )

    cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch_one(name: str) -> tuple[str, dict]:
        relative_path = path_map[name]
        local_path = cache_dir / name
        if local_path.exists():
            data = local_path.read_bytes()
        else:
            url = (
                f"https://raw.githubusercontent.com/{STIMULI_REPO}/"
                f"{STIMULI_REVISION}/{urllib.parse.quote(relative_path, safe='/')}"
            )
            req = urllib.request.Request(
                url, headers={"User-Agent": "The-Memory-Machine-MM06/1.0"}
            )
            with urllib.request.urlopen(req, timeout=90) as response:
                data = response.read()
            local_path.write_bytes(data)
        return name, _image_features(data)

    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(pool.map(fetch_one, sorted(filenames)))


def _stimulus_group_key(current: str, image_a: str, image_b: str) -> str:
    """Stable key for one unordered three-image stimulus combination."""
    return json.dumps(sorted((current, image_a, image_b)), separators=(",", ":"))


def _image_disjoint_group_labels(rows: list[dict]) -> tuple[list[str], list[dict]]:
    """Assign trials to connected image components for leakage-safe grouped CV.

    Every image appearing in one trial is joined to the same component. Therefore,
    holding out a complete component guarantees that none of its images occur in
    the training rows. If stimulus reuse connects the whole dataset, this method
    deliberately reports one component rather than pretending image-disjoint CV
    is possible.
    """
    if not rows:
        return [], []

    parent: dict[str, str] = {}
    rank: dict[str, int] = {}

    def find(item: str) -> str:
        parent.setdefault(item, item)
        rank.setdefault(item, 0)
        if parent[item] != item:
            parent[item] = find(parent[item])
        return parent[item]

    def union(left: str, right: str) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left == root_right:
            return
        if rank[root_left] < rank[root_right]:
            root_left, root_right = root_right, root_left
        parent[root_right] = root_left
        if rank[root_left] == rank[root_right]:
            rank[root_left] += 1

    row_images = []
    for row in rows:
        images = tuple(
            _basename(row.get(column, ""))
            for column in ("current", "image_a", "image_b")
        )
        if any(not image for image in images):
            raise ValueError("every trial must contain all three stimulus image names")
        for image in images:
            find(image)
        union(images[0], images[1])
        union(images[0], images[2])
        row_images.append(images)

    members: dict[str, list[str]] = defaultdict(list)
    for image in parent:
        members[find(image)].append(image)

    ordered_components = sorted(
        (sorted(images) for images in members.values()),
        key=lambda images: images[0],
    )
    image_to_label = {}
    component_rows = []
    for index, images in enumerate(ordered_components):
        label = f"image-component-{index:04d}"
        for image in images:
            image_to_label[image] = label
        component_rows.append({
            "component": label,
            "n_unique_images": len(images),
        })

    labels = []
    for images in row_images:
        row_labels = {image_to_label[image] for image in images}
        if len(row_labels) != 1:
            raise RuntimeError("trial images were assigned to different components")
        labels.append(row_labels.pop())
    return labels, component_rows


def _joint_generalization_group_labels(rows: list[dict]) -> tuple[list[str], list[dict]]:
    """Group trials by connected participant/image-component bipartite components."""
    if not rows:
        return [], []
    required = ("participant", "image_component")
    if any(any(not row.get(column) for column in required) for row in rows):
        raise ValueError("every row must contain participant and image_component")

    parent: dict[str, str] = {}
    rank: dict[str, int] = {}

    def find(item: str) -> str:
        parent.setdefault(item, item)
        rank.setdefault(item, 0)
        if parent[item] != item:
            parent[item] = find(parent[item])
        return parent[item]

    def union(left: str, right: str) -> None:
        root_left, root_right = find(left), find(right)
        if root_left == root_right:
            return
        if rank[root_left] < rank[root_right]:
            root_left, root_right = root_right, root_left
        parent[root_right] = root_left
        if rank[root_left] == rank[root_right]:
            rank[root_left] += 1

    for row in rows:
        union(
            f"participant::{row['participant']}",
            f"image::{row['image_component']}",
        )

    members: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {"participants": set(), "image_components": set()}
    )
    for row in rows:
        participant = str(row["participant"])
        image_component = str(row["image_component"])
        root = find(f"participant::{participant}")
        members[root]["participants"].add(participant)
        members[root]["image_components"].add(image_component)

    ordered = sorted(
        members.values(),
        key=lambda item: (
            min(item["participants"]),
            min(item["image_components"]),
        ),
    )
    labels_by_participant = {}
    component_rows = []
    for index, item in enumerate(ordered):
        label = f"joint-component-{index:04d}"
        for participant in item["participants"]:
            labels_by_participant[participant] = label
        component_rows.append({
            "component": label,
            "n_participants": len(item["participants"]),
            "n_image_components": len(item["image_components"]),
        })
    return [labels_by_participant[str(row["participant"])] for row in rows], component_rows



def _joint_graph_diagnostics(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Summarize the participant/image-component bipartite graph without exporting identifiers."""
    if not rows:
        return ([{
            "n_participants": 0, "n_image_components": 0, "n_nodes": 0,
            "n_edges": 0, "n_connected_components": 0,
            "n_articulation_points": 0, "n_bridges": 0,
            "largest_component_nodes": 0, "largest_component_edges": 0,
        }], [], [], [])
    if any(not row.get("participant") or not row.get("image_component") for row in rows):
        raise ValueError("every row must contain participant and image_component")

    participants = sorted({str(row["participant"]) for row in rows})
    image_components = sorted({str(row["image_component"]) for row in rows})
    participant_ids = {value: f"participant-{i:04d}" for i, value in enumerate(participants)}
    image_ids = {value: f"image-component-{i:04d}" for i, value in enumerate(image_components)}
    node_types = {node_id: "participant" for node_id in participant_ids.values()}
    node_types.update({node_id: "image_component" for node_id in image_ids.values()})

    edge_pairs = {
        (participant_ids[str(row["participant"])], image_ids[str(row["image_component"])])
        for row in rows
    }
    adjacency = {node_id: set() for node_id in node_types}
    for participant_node, image_node in edge_pairs:
        adjacency[participant_node].add(image_node)
        adjacency[image_node].add(participant_node)

    raw_components = []
    unseen = set(adjacency)
    while unseen:
        start = min(unseen)
        stack = [start]
        unseen.remove(start)
        members = []
        while stack:
            node = stack.pop()
            members.append(node)
            for neighbor in sorted(adjacency[node], reverse=True):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
        raw_components.append(sorted(members))
    raw_components.sort(key=lambda members: members[0])
    component_by_node = {}
    component_rows = []
    for index, members in enumerate(raw_components):
        label = f"graph-component-{index:04d}"
        for node in members:
            component_by_node[node] = label
        participant_count = sum(node_types[node] == "participant" for node in members)
        image_count = sum(node_types[node] == "image_component" for node in members)
        edge_count = sum(len(adjacency[node]) for node in members) // 2
        component_rows.append({
            "component": label,
            "n_participants": participant_count,
            "n_image_components": image_count,
            "n_nodes": len(members),
            "n_edges": edge_count,
        })

    discovery = {}
    low = {}
    child_counts = defaultdict(int)
    articulation = set()
    bridges = set()
    clock = 0
    roots = set()
    for root in sorted(adjacency):
        if root in discovery:
            continue
        roots.add(root)
        clock += 1
        discovery[root] = low[root] = clock
        frames = [[root, None, iter(sorted(adjacency[root]))]]
        while frames:
            node, parent, neighbors = frames[-1]
            try:
                neighbor = next(neighbors)
            except StopIteration:
                frames.pop()
                if parent is None:
                    if child_counts[node] > 1:
                        articulation.add(node)
                else:
                    low[parent] = min(low[parent], low[node])
                    if parent not in roots and low[node] >= discovery[parent]:
                        articulation.add(parent)
                    if low[node] > discovery[parent]:
                        bridges.add(tuple(sorted((parent, node))))
                continue
            if neighbor == parent:
                continue
            if neighbor not in discovery:
                child_counts[node] += 1
                clock += 1
                discovery[neighbor] = low[neighbor] = clock
                frames.append([neighbor, node, iter(sorted(adjacency[neighbor]))])
            else:
                low[node] = min(low[node], discovery[neighbor])

    node_rows = [{
        "node_id": node,
        "node_type": node_types[node],
        "degree": len(adjacency[node]),
        "component": component_by_node[node],
        "is_articulation_point": node in articulation,
    } for node in sorted(adjacency)]
    edge_rows = [{
        "participant_node": participant_node,
        "image_component_node": image_node,
        "component": component_by_node[participant_node],
        "is_bridge": tuple(sorted((participant_node, image_node))) in bridges,
    } for participant_node, image_node in sorted(edge_pairs)]
    largest = max(component_rows, key=lambda item: item["n_nodes"], default=None)
    summary_rows = [{
        "n_participants": len(participants),
        "n_image_components": len(image_components),
        "n_nodes": len(node_types),
        "n_edges": len(edge_pairs),
        "n_connected_components": len(raw_components),
        "n_articulation_points": len(articulation),
        "n_bridges": len(bridges),
        "largest_component_nodes": largest["n_nodes"] if largest else 0,
        "largest_component_edges": largest["n_edges"] if largest else 0,
    }]
    return summary_rows, node_rows, edge_rows, component_rows

def _joint_generalization_fold_diagnostics(rows: list[dict]) -> list[dict]:
    """Audit folds for zero participant and image-component overlap."""
    if not rows:
        raise ValueError("rows must contain at least one trial")
    required = ("joint_component", "participant", "image_component", "response_new")
    if any(any(column not in row for column in required) for row in rows):
        raise ValueError("every row must contain joint component, participant, image component, and label")
    groups = np.asarray([row["joint_component"] for row in rows])
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError("at least three joint components are required for fold diagnostics")
    n_splits = min(5, len(unique_groups))
    group_counts = {group: int(np.sum(groups == group)) for group in unique_groups}
    fold_sizes = np.zeros(n_splits, dtype=np.int64)
    group_to_fold = {}
    for group in sorted(unique_groups, key=lambda value: -group_counts[value]):
        fold = int(np.argmin(fold_sizes))
        group_to_fold[group] = fold
        fold_sizes[fold] += group_counts[group]
    fold_ids = np.asarray([group_to_fold[group] for group in groups])
    participants = np.asarray([row["participant"] for row in rows])
    image_components = np.asarray([row["image_component"] for row in rows])
    labels = np.asarray([row["response_new"] for row in rows], dtype=np.int64)
    diagnostics = []
    for fold_number in range(n_splits):
        test = np.flatnonzero(fold_ids == fold_number)
        train = np.flatnonzero(fold_ids != fold_number)
        shared_participants = set(participants[train]) & set(participants[test])
        shared_images = set(image_components[train]) & set(image_components[test])
        if shared_participants or shared_images:
            raise RuntimeError("joint-generalization fold contains participant or image-component leakage")
        diagnostics.append({
            "fold": fold_number,
            "n_train_joint_components": len(set(groups[train])),
            "n_test_joint_components": len(set(groups[test])),
            "n_train_trials": len(train),
            "n_test_trials": len(test),
            "n_train_participants": len(set(participants[train])),
            "n_test_participants": len(set(participants[test])),
            "n_train_image_components": len(set(image_components[train])),
            "n_test_image_components": len(set(image_components[test])),
            "n_shared_participants": len(shared_participants),
            "n_shared_image_components": len(shared_images),
            "train_old_trials": int(np.sum(labels[train] == 0)),
            "train_new_trials": int(np.sum(labels[train] == 1)),
            "test_old_trials": int(np.sum(labels[test] == 0)),
            "test_new_trials": int(np.sum(labels[test] == 1)),
        })
    return diagnostics


def _image_disjoint_fold_diagnostics(rows: list[dict]) -> list[dict]:
    """Audit each image-disjoint CV fold and fail on any image leakage."""
    if not rows:
        raise ValueError("rows must contain at least one trial")
    required = ("image_component", "participant", "response_new", "current", "image_a", "image_b")
    if any(any(column not in row for column in required) for row in rows):
        raise ValueError("every row must contain image component, participant, label, and three images")

    groups = np.asarray([row["image_component"] for row in rows])
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError("at least three image components are required for fold diagnostics")
    # Match sklearn GroupKFold's deterministic, unshuffled allocation:
    # distribute largest groups first to the currently smallest fold.
    n_splits = min(5, len(unique_groups))
    group_counts = {
        group: int(np.sum(groups == group)) for group in unique_groups
    }
    fold_sizes = np.zeros(n_splits, dtype=np.int64)
    group_to_fold = {}
    for group in sorted(unique_groups, key=lambda value: -group_counts[value]):
        fold = int(np.argmin(fold_sizes))
        group_to_fold[group] = fold
        fold_sizes[fold] += group_counts[group]
    fold_ids = np.asarray([group_to_fold[group] for group in groups])
    participants = np.asarray([row["participant"] for row in rows])
    labels = np.asarray([row["response_new"] for row in rows], dtype=np.int64)
    row_images = [
        {_basename(row[column]) for column in ("current", "image_a", "image_b")}
        for row in rows
    ]

    diagnostics = []
    for fold_number in range(n_splits):
        test = np.flatnonzero(fold_ids == fold_number)
        train = np.flatnonzero(fold_ids != fold_number)
        train_groups = set(groups[train])
        test_groups = set(groups[test])
        if train_groups & test_groups:
            raise RuntimeError("image-disjoint fold contains a shared component")
        train_images = set().union(*(row_images[index] for index in train))
        test_images = set().union(*(row_images[index] for index in test))
        shared_images = train_images & test_images
        if shared_images:
            raise RuntimeError(
                f"image-disjoint fold {fold_number} leaks {len(shared_images)} images"
            )

        train_labels = labels[train]
        test_labels = labels[test]
        diagnostics.append({
            "fold": fold_number,
            "n_train_groups": len(train_groups),
            "n_test_groups": len(test_groups),
            "n_train_trials": len(train),
            "n_test_trials": len(test),
            "n_train_participants": len(np.unique(participants[train])),
            "n_test_participants": len(np.unique(participants[test])),
            "n_train_images": len(train_images),
            "n_test_images": len(test_images),
            "n_shared_images": len(shared_images),
            "train_old_trials": int(np.sum(train_labels == 0)),
            "train_new_trials": int(np.sum(train_labels == 1)),
            "test_old_trials": int(np.sum(test_labels == 0)),
            "test_new_trials": int(np.sum(test_labels == 1)),
        })
    return diagnostics


def _group_cv(
    rows: list[dict],
    feature_sets: dict[str, tuple[str, ...]],
    *,
    seed: int,
    n_bootstrap: int,
    group_column: str = "participant",
) -> tuple[list[dict], list[dict]]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score, balanced_accuracy_score, brier_score_loss,
        log_loss, roc_auc_score,
    )
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if not rows:
        raise ValueError("rows must contain at least one trial")
    if any(group_column not in row for row in rows):
        raise ValueError(f"every row must contain group column {group_column!r}")
    groups = np.asarray([row[group_column] for row in rows])
    participants = np.asarray([row["participant"] for row in rows])
    unique_participants = np.unique(participants)
    y = np.asarray([row["response_new"] for row in rows], dtype=np.int64)
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:        raise ValueError(
            f"at least three unique {group_column} groups are required for grouped CV"
        )
    n_splits = min(5, len(unique_groups))
    splitter = GroupKFold(n_splits=n_splits)
    group_descriptions = {
        "participant": "participant",
        "stimulus_group": "stimulus triplet",
        "image_component": "connected image component (image-disjoint)",
    }
    group_description = group_descriptions.get(group_column, group_column)
    cv_label = f"{n_splits}-fold GroupKFold by {group_description}"
    rng = np.random.default_rng(seed)
    output = []
    subject_metrics_by_model = {}
    for model_name, feature_names in feature_sets.items():
        X = np.asarray([[row[name] for name in feature_names] for row in rows], dtype=np.float64)
        predictions = np.full(y.shape, np.nan, dtype=np.float64)
        for train, test in splitter.split(X, y, groups):
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1.0, max_iter=2000),
            )
            model.fit(X[train], y[train])
            predictions[test] = model.predict_proba(X[test])[:, 1]

        per_subject = {}
        for participant in unique_participants:
            mask = participants == participant
            subject_y = y[mask]
            subject_p = predictions[mask]
            if not np.all(np.isfinite(subject_p)):
                continue
            per_subject[participant] = {
                "auc": (
                    float(roc_auc_score(subject_y, subject_p))
                    if len(np.unique(subject_y)) == 2 else float("nan")
                ),
                "brier": float(brier_score_loss(subject_y, subject_p)),
                "log_loss": float(log_loss(subject_y, subject_p, labels=[0, 1])),
                "accuracy": float(accuracy_score(subject_y, subject_p >= 0.5)),
                "balanced_accuracy": float(
                    balanced_accuracy_score(subject_y, subject_p >= 0.5)
                ),
            }
        subject_metrics_by_model[model_name] = per_subject
        row = {
            "model": model_name,
            "cv_scheme": cv_label,
            "group_column": group_column,
            "n_cv_groups": len(unique_groups),
            "n_trials": len(rows),
            "n_participants": len(per_subject),
        }
        for metric in ("auc", "brier", "log_loss", "accuracy", "balanced_accuracy"):
            values = [
                value[metric] for value in per_subject.values()
                if np.isfinite(value[metric])
            ]
            mean, low, high = _participant_bootstrap(
                values, rng=rng, n_bootstrap=n_bootstrap
            )
            row[f"mean_subject_{metric}"] = mean
            row[f"subject_{metric}_ci_low"] = low
            row[f"subject_{metric}_ci_high"] = high
        output.append(row)

    comparisons = []
    comparison_specs = []
    for encoder_name in ENCODER_NAMES:
        for threshold_fraction in WILLSHAW_THRESHOLDS:
            label = f"{threshold_fraction:.2f}".replace(".", "p")
            reference_name = f"willshaw_{encoder_name}_t{label}"
            comparison_specs.extend([
                (reference_name, f"nearest_hog_sparse_{encoder_name}"),
                (reference_name, "human_ratings"),
                (reference_name, "hog_features"),
            ])
    for reference_name, comparator_name in comparison_specs:
        reference = subject_metrics_by_model.get(reference_name, {})
        comparator = subject_metrics_by_model.get(comparator_name, {})
        paired_subjects = sorted(set(reference) & set(comparator))
        for metric in ("auc", "brier", "log_loss"):
            differences = [
                reference[participant][metric] - comparator[participant][metric]
                for participant in paired_subjects
                if np.isfinite(reference[participant][metric])
                and np.isfinite(comparator[participant][metric])
            ]
            mean, low, high = _participant_bootstrap(
                differences, rng=rng, n_bootstrap=n_bootstrap
            )
            comparisons.append({
                "reference_model": reference_name,
                "comparator_model": comparator_name,
                "metric": metric,
                "delta_reference_minus_comparator": mean,
                "ci_low": low,
                "ci_high": high,
                "n_paired_participants": len(differences),
                "interpretation": (
                    "positive favors reference for AUC; negative favors reference "
                    "for Brier/log_loss"
                ),
            })
    return output, comparisons


def _validate_positive_int(name: str, value: Any) -> int:
    """Return a positive integer parameter, rejecting booleans and floats."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def run_mm06(
    *,
    cache_dir: str | Path = "external/mm06",
    output_dir: str | Path = "artifacts/mm06",
    base_seed: int = 20261221,
    n_seed_blocks: int = 30,
    n_bootstrap: int = 10_000,
) -> dict[str, list[dict]]:
    n_seed_blocks = _validate_positive_int("n_seed_blocks", n_seed_blocks)
    n_bootstrap = _validate_positive_int("n_bootstrap", n_bootstrap)
    if (
        isinstance(base_seed, (bool, np.bool_))
        or not isinstance(base_seed, (int, np.integer))
        or base_seed < 0
    ):
        raise ValueError("base_seed must be a non-negative integer")

    from scipy.stats import pearsonr, spearmanr

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    workbooks = download_osf_workbooks(cache / "osf")
    _, object_rows = _load_workbook_rows(workbooks["OBJ"])
    _, summary_rows = _load_workbook_rows(workbooks["SUMMARY"])
    included = {
        _normalise_id(row.get("Online_ID"))
        for row in summary_rows if _normalise_id(row.get("Online_ID"))
    }

    trial_rows = []
    filenames = set()
    for row in object_rows:
        participant = _normalise_id(row.get("online_ID"))
        stim = str(row.get("StimType", "")).strip().upper()
        correct = row.get("ResponseCorrect")
        response_new = row.get("ResponseNew")
        if participant not in included or stim not in ("TARGET", "LURE"):
            continue
        try:
            if float(correct) not in (0.0, 1.0) or float(response_new) not in (0.0, 1.0):
                continue
            rating1 = float(row["RATING_Enc1_to_Rec"])
            rating2 = float(row["RATING_Enc2_to_Rec"])
        except (TypeError, ValueError, KeyError):
            continue
        current = _basename(row.get("CurrentImage"))
        image_a = _basename(row.get("TripletMemberA"))
        image_b = _basename(row.get("TripletMemberB"))
        if not current or not image_a or not image_b:
            continue
        filenames.update((current, image_a, image_b))
        trial_rows.append({
            "participant": participant,
            "stim_type": stim,
            "response_new": int(float(response_new)),
            "rating1": rating1,
            "rating2": rating2,
            "current": current,
            "image_a": image_a,
            "image_b": image_b,
            "stimulus_group": _stimulus_group_key(current, image_a, image_b),
        })

    image_features = _download_image_features(
        filenames, cache / "stimuli"
    )
    input_patterns = {
        name: image_features[name]["patch_code"]
        for name in filenames
    }
    sorted_filenames = sorted(filenames)
    hog_matrix = np.stack([
        np.asarray(image_features[name]["hog"], dtype=np.float64)
        for name in sorted_filenames
    ])
    filename_indices = {name: index for index, name in enumerate(sorted_filenames)}

    encoded: dict[str, dict[str, list[dict[str, np.ndarray]]]] = {
        family: {name: [] for name in ENCODER_NAMES}
        for family in ("patch", "hog_sparse")
    }
    for block in range(n_seed_blocks):
        encoder_set = build_mm01_encoders(seed=base_seed + block)
        encoder_map = {
            "identity": encoder_set.identity,
            "gaussian_threshold": encoder_set.gaussian_threshold,
            "kwta": encoder_set.kwta,
            "random_hash": encoder_set.random_hash,
        }
        projection_rng = np.random.default_rng(base_seed + 10_000 + block)
        projection = projection_rng.normal(
            loc=0.0,
            scale=1.0 / np.sqrt(hog_matrix.shape[1]),
            size=(hog_matrix.shape[1], 128),
        )
        hog_scores = hog_matrix @ projection
        hog_input_patterns = {
            name: _top_k_binary(hog_scores[filename_indices[name]], k=16)
            for name in sorted_filenames
        }
        pattern_families = {
            "patch": input_patterns,
            "hog_sparse": hog_input_patterns,
        }
        for family, patterns in pattern_families.items():
            for encoder_name, encoder in encoder_map.items():
                encoded[family][encoder_name].append({
                    image_name: encoder.transform(pattern)
                    for image_name, pattern in patterns.items()
                })

    unique_triplets = sorted({
        (row["current"], row["image_a"], row["image_b"])
        for row in trial_rows
    })
    willshaw_by_triplet: dict[tuple[str, str, str], dict[str, dict]] = {}
    for triplet in unique_triplets:
        current_name, image_a_name, image_b_name = triplet
        triplet_results = {}
        for encoder_name in ENCODER_NAMES:
            for threshold_fraction in WILLSHAW_THRESHOLDS:
                measurements = []
                for block in range(n_seed_blocks):
                    representations = encoded["hog_sparse"][encoder_name][block]
                    stored = np.stack([
                        representations[image_a_name],
                        representations[image_b_name],
                    ])
                    memory = WillshawAssociativeMemory(n_features=128).fit(stored)
                    cue = representations[current_name]
                    threshold = max(
                        1, int(np.ceil(threshold_fraction * int(cue.sum())))
                    )
                    recalled = memory.recall(cue, threshold=threshold)
                    distance_a = float(np.mean(recalled != stored[0]))
                    distance_b = float(np.mean(recalled != stored[1]))

                    def _f1(reference: np.ndarray) -> float:
                        tp = int(np.count_nonzero(recalled & reference))
                        fp = int(np.count_nonzero(recalled & ~reference))
                        fn = int(np.count_nonzero(~recalled & reference))
                        return (
                            2.0 * tp / (2 * tp + fp + fn)
                            if (2 * tp + fp + fn) else 0.0
                        )

                    measurements.append({
                        "d1": distance_a,
                        "d2": distance_b,
                        "best_distance": min(distance_a, distance_b),
                        "margin": abs(distance_a - distance_b),
                        "best_f1": max(_f1(stored[0]), _f1(stored[1])),
                        "active_fraction": float(recalled.mean()),
                    })
                label = f"{threshold_fraction:.2f}".replace(".", "p")
                triplet_results[f"{encoder_name}_t{label}"] = {
                    metric: float(np.mean([item[metric] for item in measurements]))
                    for metric in measurements[0]
                }
        willshaw_by_triplet[triplet] = triplet_results

    enriched_rows = []
    pair_values: dict[tuple[str, str, str], list[dict[str, float]]] = defaultdict(list)
    for row in trial_rows:
        current = image_features[row["current"]]
        image_a = image_features[row["image_a"]]
        image_b = image_features[row["image_b"]]
        pair_a = _pair_features(current, image_a)
        pair_b = _pair_features(current, image_b)
        enriched = dict(row)
        for feature in RAW_FEATURE_NAMES:
            enriched[f"{feature}_d1"] = pair_a[feature]
            enriched[f"{feature}_d2"] = pair_b[feature]
        for family in ("patch", "hog_sparse"):
            for encoder_name in ENCODER_NAMES:
                d1_values = []
                d2_values = []
                for block in range(n_seed_blocks):
                    representations = encoded[family][encoder_name][block]
                    current_code = representations[row["current"]]
                    a_code = representations[row["image_a"]]
                    b_code = representations[row["image_b"]]
                    d1_values.append(float(np.mean(current_code != a_code)))
                    d2_values.append(float(np.mean(current_code != b_code)))
                enriched[f"{family}_{encoder_name}_d1"] = float(np.mean(d1_values))
                enriched[f"{family}_{encoder_name}_d2"] = float(np.mean(d2_values))
                enriched[f"{family}_{encoder_name}_min"] = float(
                    np.mean(np.minimum(d1_values, d2_values))
                )
                enriched[f"{family}_{encoder_name}_margin"] = float(
                    np.mean(np.abs(np.asarray(d1_values) - np.asarray(d2_values)))
                )
        triplet = (row["current"], row["image_a"], row["image_b"])
        for model_name, metrics in willshaw_by_triplet[triplet].items():
            for metric, value in metrics.items():
                enriched[f"willshaw_{model_name}_{metric}"] = value
        enriched_rows.append(enriched)

        if row["stim_type"] == "LURE":
            pair_values[("Enc1", row["current"], row["image_a"])].append({
                "rating": row["rating1"],
                **pair_a,
                **{
                    f"patch_{encoder_name}": enriched[f"patch_{encoder_name}_d1"]
                    for encoder_name in ENCODER_NAMES
                },
                **{
                    f"hog_sparse_{encoder_name}": enriched[f"hog_sparse_{encoder_name}_d1"]
                    for encoder_name in ENCODER_NAMES
                },
            })
            pair_values[("Enc2", row["current"], row["image_b"])].append({
                "rating": row["rating2"],
                **pair_b,
                **{
                    f"patch_{encoder_name}": enriched[f"patch_{encoder_name}_d2"]
                    for encoder_name in ENCODER_NAMES
                },
                **{
                    f"hog_sparse_{encoder_name}": enriched[f"hog_sparse_{encoder_name}_d2"]
                    for encoder_name in ENCODER_NAMES
                },
            })

    correlation_rows = []
    for encoder_label in ("Enc1", "Enc2"):
        for feature in RAW_FEATURE_NAMES:
            ratings = []
            distances = []
            for (label, current_name, encoded_name), values in pair_values.items():
                if label != encoder_label:
                    continue
                ratings.append(float(np.mean([item["rating"] for item in values])))
                distances.append(float(np.mean([item[feature] for item in values])))
            if len(ratings) >= 3:
                pearson = pearsonr(ratings, distances)
                spearman = spearmanr(ratings, distances)
                correlation_rows.append({
                    "encoding_reference": encoder_label,
                    "visual_feature": feature,
                    "n_unique_image_pairs": len(ratings),
                    "pearson_r": float(pearson.statistic),
                    "pearson_p": float(pearson.pvalue),
                    "spearman_rho": float(spearman.statistic),
                    "spearman_p": float(spearman.pvalue),
                })

    encoder_correlation_rows = []
    for encoder_reference in ("Enc1", "Enc2"):
        for family in ("patch", "hog_sparse"):
            for encoder_name in ENCODER_NAMES:
                ratings = []
                distances = []
                feature_name = f"{family}_{encoder_name}"
                for (label, current_name, encoded_name), values in pair_values.items():
                    if label != encoder_reference:
                        continue
                    ratings.append(float(np.mean([item["rating"] for item in values])))
                    distances.append(float(np.mean([item[feature_name] for item in values])))
                if len(ratings) >= 3:
                    pearson = pearsonr(ratings, distances)
                    spearman = spearmanr(ratings, distances)
                    encoder_correlation_rows.append({
                        "encoding_reference": encoder_reference,
                        "input_family": family,
                        "encoder": encoder_name,
                        "n_unique_image_pairs": len(ratings),
                        "pearson_r": float(pearson.statistic),
                        "spearman_rho": float(spearman.statistic),
                        "spearman_p": float(spearman.pvalue),
                    })

    feature_sets = {
        "human_ratings": ("rating1", "rating2"),
        "pixel_similarity": ("pixel_d1", "pixel_d2"),
        "color_histogram": ("histogram_d1", "histogram_d2"),
        "structural_similarity": ("ssim_d1", "ssim_d2"),
        "hog_features": ("hog_d1", "hog_d2"),
        "mm01_patch_identity": (
            "patch_identity_d1", "patch_identity_d2"
        ),
        "mm01_patch_gaussian_threshold": (
            "patch_gaussian_threshold_d1", "patch_gaussian_threshold_d2"
        ),
        "mm01_patch_kwta": ("patch_kwta_d1", "patch_kwta_d2"),
        "mm01_patch_random_hash": (
            "patch_random_hash_d1", "patch_random_hash_d2"
        ),
        "mm01_hog_sparse_identity": (
            "hog_sparse_identity_d1", "hog_sparse_identity_d2"
        ),
        "mm01_hog_sparse_gaussian_threshold": (
            "hog_sparse_gaussian_threshold_d1", "hog_sparse_gaussian_threshold_d2"
        ),
        "mm01_hog_sparse_kwta": (
            "hog_sparse_kwta_d1", "hog_sparse_kwta_d2"
        ),
        "mm01_hog_sparse_random_hash": (
            "hog_sparse_random_hash_d1", "hog_sparse_random_hash_d2"
        ),
        "mm01_hog_sparse_kwta_plus_ratings": (
            "hog_sparse_kwta_d1", "hog_sparse_kwta_d2", "rating1", "rating2"
        ),
    }
    for encoder_name in ENCODER_NAMES:
        feature_sets[f"nearest_hog_sparse_{encoder_name}"] = (
            f"hog_sparse_{encoder_name}_d1",
            f"hog_sparse_{encoder_name}_d2",
        )
        for threshold_fraction in WILLSHAW_THRESHOLDS:
            label = f"{threshold_fraction:.2f}".replace(".", "p")
            model_name = f"willshaw_{encoder_name}_t{label}"
            feature_sets[model_name] = (
                f"willshaw_{encoder_name}_t{label}_d1",
                f"willshaw_{encoder_name}_t{label}_d2",
                f"willshaw_{encoder_name}_t{label}_active_fraction",
            )
    participant_cv_rows, participant_cv_comparison_rows = _group_cv(
        enriched_rows,
        feature_sets,
        seed=base_seed + 999,
        n_bootstrap=n_bootstrap,
        group_column="participant",
    )
    stimulus_cv_rows, stimulus_cv_comparison_rows = _group_cv(
        enriched_rows,
        feature_sets,
        seed=base_seed + 1_999,
        n_bootstrap=n_bootstrap,
        group_column="stimulus_group",
    )

    image_component_labels, image_component_rows = _image_disjoint_group_labels(
        enriched_rows
    )
    for row, component_label in zip(enriched_rows, image_component_labels):
        row["image_component"] = component_label
    image_disjoint_cv_rows = []
    image_disjoint_comparison_rows = []
    if len(image_component_rows) >= 3:
        image_disjoint_cv_rows, image_disjoint_comparison_rows = _group_cv(
            enriched_rows,
            feature_sets,
            seed=base_seed + 2_999,
            n_bootstrap=n_bootstrap,
            group_column="image_component",
        )

    image_disjoint_fold_diagnostics = (
        _image_disjoint_fold_diagnostics(enriched_rows)
        if len(image_component_rows) >= 3 else []
    )

    joint_component_labels, joint_component_rows = (
        _joint_generalization_group_labels(enriched_rows)
    )
    for row, component_label in zip(enriched_rows, joint_component_labels):
        row["joint_component"] = component_label
    (
        joint_graph_summary,
        joint_graph_nodes,
        joint_graph_edges,
        joint_graph_components,
    ) = _joint_graph_diagnostics(enriched_rows)
    joint_cv_rows = []
    joint_cv_comparison_rows = []
    joint_fold_diagnostics = []
    if len(joint_component_rows) >= 3:
        joint_cv_rows, joint_cv_comparison_rows = _group_cv(
            enriched_rows,
            feature_sets,
            seed=base_seed + 3_999,
            n_bootstrap=n_bootstrap,
            group_column="joint_component",
        )
        joint_fold_diagnostics = _joint_generalization_fold_diagnostics(
            enriched_rows
        )

    cv_rows = participant_cv_rows + stimulus_cv_rows
    cv_comparison_rows = (
        participant_cv_comparison_rows + stimulus_cv_comparison_rows
    )

    triplet_stim_types = {}
    for row in trial_rows:
        key = (row["current"], row["image_a"], row["image_b"])
        triplet_stim_types.setdefault(key, set()).add(row["stim_type"])
    willshaw_reconstruction_rows = []
    for stim_type in ("TARGET", "LURE"):
        selected_triplets = [
            triplet for triplet in unique_triplets
            if triplet_stim_types.get(triplet) == {stim_type}
        ]
        for encoder_name in ENCODER_NAMES:
            for threshold_fraction in WILLSHAW_THRESHOLDS:
                label = f"{threshold_fraction:.2f}".replace(".", "p")
                model_name = f"{encoder_name}_t{label}"
                measurements = [
                    willshaw_by_triplet[triplet][model_name]
                    for triplet in selected_triplets
                ]
                if not measurements:
                    continue
                willshaw_reconstruction_rows.append({
                    "stim_type": stim_type,
                    "encoder": encoder_name,
                    "threshold_fraction": threshold_fraction,
                    "n_unique_triplets": len(measurements),
                    "mean_best_distance": float(np.mean([
                        item["best_distance"] for item in measurements
                    ])),
                    "mean_best_f1": float(np.mean([
                        item["best_f1"] for item in measurements
                    ])),
                    "mean_output_active_fraction": float(np.mean([
                        item["active_fraction"] for item in measurements
                    ])),
                    "mean_reconstruction_margin": float(np.mean([
                        item["margin"] for item in measurements
                    ])),
                })

    target_triplets_by_pair = {}
    lure_triplets_by_pair = {}
    for triplet, types in triplet_stim_types.items():
        pair_key = (triplet[1], triplet[2])
        if types == {"TARGET"}:
            target_triplets_by_pair[pair_key] = triplet
        elif types == {"LURE"}:
            lure_triplets_by_pair[pair_key] = triplet
    paired_stimulus_pairs = sorted(
        set(target_triplets_by_pair) & set(lure_triplets_by_pair)
    )
    pair_rng = np.random.default_rng(base_seed + 12_345)
    willshaw_pair_comparison_rows = []
    for encoder_name in ENCODER_NAMES:
        for threshold_fraction in WILLSHAW_THRESHOLDS:
            label = f"{threshold_fraction:.2f}".replace(".", "p")
            model_name = f"{encoder_name}_t{label}"
            target_metrics = [
                willshaw_by_triplet[target_triplets_by_pair[pair_key]][model_name]
                for pair_key in paired_stimulus_pairs
            ]
            lure_metrics = [
                willshaw_by_triplet[lure_triplets_by_pair[pair_key]][model_name]
                for pair_key in paired_stimulus_pairs
            ]
            comparisons = {
                "target_minus_lure_best_f1": [
                    target["best_f1"] - lure["best_f1"]
                    for target, lure in zip(target_metrics, lure_metrics)
                ],
                "lure_minus_target_best_distance": [
                    lure["best_distance"] - target["best_distance"]
                    for target, lure in zip(target_metrics, lure_metrics)
                ],
            }
            for metric, values in comparisons.items():
                mean, low, high = _participant_bootstrap(
                    values, rng=pair_rng, n_bootstrap=n_bootstrap
                )
                willshaw_pair_comparison_rows.append({
                    "encoder": encoder_name,
                    "threshold_fraction": threshold_fraction,
                    "metric": metric,
                    "mean_paired_difference": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "n_paired_stimulus_pairs": len(values),
                    "bootstrap_unit": "unique stimulus pair (stored image A/B)",
                })

    counts = [{
        "published_final_sample": len(included),
        "participants_with_valid_target_lure_trials": len({
            row["participant"] for row in enriched_rows
        }),
        "valid_target_lure_trials": len(enriched_rows),
        "unique_stimulus_images": len(filenames),
        "unique_target_lure_triplets": len(unique_triplets),
        "image_disjoint_component_count": len(image_component_rows),
        "joint_generalization_component_count": len(joint_component_rows),
        "joint_generalization_cv_feasible": len(joint_component_rows) >= 3,
        "largest_image_component_images": max(
            (item["n_unique_images"] for item in image_component_rows),
            default=0,
        ),
        "image_disjoint_cv_feasible": len(image_component_rows) >= 3,
        "willshaw_threshold_fractions": ";".join(map(str, WILLSHAW_THRESHOLDS)),
        "image_files_featured": len(image_features),
        "encoder_seed_blocks": n_seed_blocks,
        "input_code_dimensions": 128,
        "input_active_features": 16,
        "current_image_equals_triplet_A_targets": sum(
            row["stim_type"] == "TARGET" and row["current"] == row["image_a"]
            for row in trial_rows
        ),
        "current_image_equals_triplet_C_lures": sum(
            str(row.get("StimType", "")).strip().upper() == "LURE"
            and _basename(row.get("CurrentImage")) == _basename(row.get("TripletMemberC"))
            for row in object_rows
            if _normalise_id(row.get("online_ID")) in included
        ),
        "scope": "object-recognition behavior and public fractal stimulus images only",
    }]
    metadata = [{
        "analysis": "MM-06 visual feature and MM-01 encoder comparison",
        "stimuli_source_repository": STIMULI_REPO,
        "stimuli_source_revision": STIMULI_REVISION,
        "visual_input": "grayscale 16x8 patch means and HOG random projection; top 16 of 128 inputs active",
        "visual_baselines": "pixel correlation, RGB histogram cosine, SSIM, HOG cosine",
        "memory_encoders": "MM-01 identity, Gaussian threshold, k-WTA, random hash applied to patch and HOG-derived sparse codes",
        "randomization": f"{n_seed_blocks} fixed encoder seed blocks",
        "evaluation": (
            "GroupKFold evaluated separately by participant and by unordered "
            "three-image stimulus triplet; target and lure trials only. "
            "Stimulus-triplet grouping does not guarantee that individual images "
            "are unseen across folds. An additional image-disjoint analysis groups "
            "trials by connected components of the image co-occurrence graph; "
            "each component is held out as a unit, so no image in a test component "
            "can occur in training. This analysis is run only when at least three "
            "independent image components exist. If stimulus reuse connects the "
            "dataset into fewer than three components, image-disjoint CV is "
            "reported as infeasible rather than weakened."
        ),
        "associative_stage": "two-pattern auto-associative Willshaw recall on HOG-derived sparse codes; thresholds swept, not selected on held-out data",
        "interpretation_limit": "visual and behavioral prediction; not a neural or biological validation",
        "privacy": "participant identifiers and image files are not exported",
    }]
    return {
        "counts": counts,
        "feature_correlations": correlation_rows,
        "encoder_correlations": encoder_correlation_rows,
        "willshaw_reconstruction": willshaw_reconstruction_rows,
        "willshaw_pair_comparisons": willshaw_pair_comparison_rows,
        "cross_validation": cv_rows,
        "cross_validation_comparisons": cv_comparison_rows,
        "image_disjoint_diagnostics": image_component_rows,
        "image_disjoint_cross_validation": image_disjoint_cv_rows,
        "image_disjoint_cross_validation_comparisons": image_disjoint_comparison_rows,
        "image_disjoint_fold_diagnostics": image_disjoint_fold_diagnostics,
        "joint_generalization_components": joint_component_rows,
        "joint_generalization_cross_validation": joint_cv_rows,
        "joint_generalization_cross_validation_comparisons": joint_cv_comparison_rows,
        "joint_generalization_fold_diagnostics": joint_fold_diagnostics,
        "joint_graph_summary": joint_graph_summary,
        "joint_graph_nodes": joint_graph_nodes,
        "joint_graph_edges": joint_graph_edges,
        "joint_graph_components": joint_graph_components,
        "metadata": metadata,
    }


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=Path("external/mm06"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/mm06"))
    parser.add_argument("--seed-blocks", type=int, default=30)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    args = parser.parse_args()
    result = run_mm06(
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        n_seed_blocks=args.seed_blocks,
        n_bootstrap=args.bootstrap,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in result.items():
        _write_rows(args.output_dir / f"mm06_{name}.csv", rows)
    print(f"MM06_COUNTS|{result['counts'][0]}")
    for row in result["feature_correlations"]:
        print(
            "MM06_CORR|"
            f"reference={row['encoding_reference']}|feature={row['visual_feature']}|"
            f"n_pairs={row['n_unique_image_pairs']}|"
            f"spearman={row['spearman_rho']:.6f}|p={row['spearman_p']:.6g}"
        )
    for row in result["encoder_correlations"]:
        print(
            "MM06_ENCODER_CORR|"
            f"reference={row['encoding_reference']}|input={row['input_family']}|"
            f"encoder={row['encoder']}|n_pairs={row['n_unique_image_pairs']}|"
            f"spearman={row['spearman_rho']:.6f}|p={row['spearman_p']:.6g}"
        )
    for row in result["willshaw_reconstruction"]:
        print(
            "MM06_WILLSHAW|"
            f"stim={row['stim_type']}|encoder={row['encoder']}|"
            f"threshold={row['threshold_fraction']:.2f}|"
            f"best_distance={row['mean_best_distance']:.6f}|"
            f"best_f1={row['mean_best_f1']:.6f}|"
            f"active_fraction={row['mean_output_active_fraction']:.6f}|"
            f"n_triplets={row['n_unique_triplets']}"
        )
    for row in result["cross_validation"]:
        print(
            "MM06_CV|"
            f"scheme={row['cv_scheme']}|model={row['model']}|"
            f"mean_subject_auc={row['mean_subject_auc']:.6f}|"
            f"auc_ci=[{row['subject_auc_ci_low']:.6f},{row['subject_auc_ci_high']:.6f}]|"
            f"mean_subject_brier={row['mean_subject_brier']:.6f}|"
            f"mean_subject_log_loss={row['mean_subject_log_loss']:.6f}"
        )


    for row in result["willshaw_pair_comparisons"]:
        print(
            "MM06_WILLSHAW_PAIRED|"
            f"encoder={row['encoder']}|threshold={row['threshold_fraction']:.2f}|"
            f"metric={row['metric']}|"
            f"delta={row['mean_paired_difference']:.6f}|"
            f"ci=[{row['ci_low']:.6f},{row['ci_high']:.6f}]|"
            f"n_pairs={row['n_paired_stimulus_pairs']}"
        )
    print(
        "MM06_IMAGE_DISJOINT|"
        f"components={result['counts'][0]['image_disjoint_component_count']}|"
        f"largest_component_images={result['counts'][0]['largest_image_component_images']}|"
        f"feasible={result['counts'][0]['image_disjoint_cv_feasible']}"
    )
    for row in result["image_disjoint_fold_diagnostics"]:
        print(
            "MM06_IMAGE_DISJOINT_FOLD|"
            f"fold={row['fold']}|train_trials={row['n_train_trials']}|"
            f"test_trials={row['n_test_trials']}|train_images={row['n_train_images']}|"
            f"test_images={row['n_test_images']}|shared_images={row['n_shared_images']}|"
            f"train_old={row['train_old_trials']}|train_new={row['train_new_trials']}|"
            f"test_old={row['test_old_trials']}|test_new={row['test_new_trials']}"
        )
    for row in result["image_disjoint_cross_validation"]:
        print(f"MM06_IMAGE_DISJOINT_CV|{row}")
    for row in result["joint_generalization_cross_validation"]:
        print(f"MM06_JOINT_CV|{row}")
    for row in result["joint_generalization_fold_diagnostics"]:
        print(f"MM06_JOINT_FOLD|{row}")
    print(f"MM06_JOINT_GRAPH|{result['joint_graph_summary'][0]}")

if __name__ == "__main__":
    main()
