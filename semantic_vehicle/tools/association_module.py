"""MOT tracklet I/O, feature aggregation, fragment repair and disjoint sets."""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image

CameraKey = str
LocalTrackId = int
GlobalTrackId = int
GlobalIdMapping = Dict[Tuple[CameraKey, LocalTrackId], GlobalTrackId]


@dataclass
class JointMatchingStats:
    same_camera_candidates: int = 0
    same_camera_continuity_pruned: int = 0
    same_camera_gap_pruned: int = 0
    same_camera_low_sim_pruned: int = 0
    same_camera_merged: int = 0
    same_camera_motion_pruned: int = 0
    same_camera_overlap_blocked: int = 0
    same_camera_position_pruned: int = 0
    same_camera_predict_pruned: int = 0
    same_camera_size_pruned: int = 0


@dataclass
class TrackObservation:
    frame: int
    tlbr: np.ndarray
    score: float


@dataclass
class Tracklet:
    camera: CameraKey
    local_track_id: LocalTrackId
    observations: List[TrackObservation] = field(default_factory=list)

    @property
    def start_frame(self) -> int:
        return min(obs.frame for obs in self.observations)

    @property
    def end_frame(self) -> int:
        return max(obs.frame for obs in self.observations)


def load_mot_results(path: Path) -> Dict[int, List[Tuple[LocalTrackId, np.ndarray, float]]]:
    by_frame: Dict[int, List[Tuple[LocalTrackId, np.ndarray, float]]] = defaultdict(list)
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.reader(f):
            if len(row) < 7:
                continue
            frame = int(float(row[0]))
            track_id = int(float(row[1]))
            x, y, w, h = [float(value) for value in row[2:6]]
            score = float(row[6])
            if w <= 0 or h <= 0:
                continue
            by_frame[frame].append(
                (track_id, np.asarray([x, y, x + w, y + h], dtype=np.float32), score)
            )
    return by_frame


def build_tracklets(
    camera: CameraKey,
    pred_by_frame: Dict[int, List[Tuple[LocalTrackId, np.ndarray, float]]],
) -> List[Tracklet]:
    grouped: Dict[LocalTrackId, List[TrackObservation]] = defaultdict(list)
    for frame, entries in pred_by_frame.items():
        for track_id, tlbr, score in entries:
            grouped[track_id].append(TrackObservation(frame=frame, tlbr=tlbr, score=score))
    tracklets: List[Tracklet] = []
    for track_id, observations in grouped.items():
        observations.sort(key=lambda obs: obs.frame)
        tracklets.append(Tracklet(camera=camera, local_track_id=track_id, observations=observations))
    return tracklets


def _observation_quality(obs: TrackObservation) -> float:
    x1, y1, x2, y2 = [float(value) for value in obs.tlbr]
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    area = width * height
    if area <= 0.0:
        return 0.0
    aspect = width / (height + 1e-12)
    if aspect < 0.2 or aspect > 5.0:
        return 0.0
    return max(0.0, float(obs.score)) * area


def sample_observations(
    tracklet: Tracklet,
    max_samples: int,
    strategy: str = "uniform",
) -> List[TrackObservation]:
    observations = list(tracklet.observations)
    if max_samples <= 0 or len(observations) <= max_samples:
        return observations

    strategy = (strategy or "uniform").strip().lower()
    if strategy == "uniform":
        indices = np.linspace(0, len(observations) - 1, num=max_samples, dtype=int)
        return [observations[int(i)] for i in indices]

    if strategy == "quality":
        ranked = [
            (idx, _observation_quality(obs))
            for idx, obs in enumerate(observations)
        ]
        ranked.sort(key=lambda item: (-item[1], item[0]))
        selected = sorted(idx for idx, _quality in ranked[:max_samples])
        return [observations[idx] for idx in selected]

    raise ValueError(f"unsupported tracklet_sample_strategy: {strategy}")


def crop_from_frame(image: Image.Image, tlbr: np.ndarray) -> Image.Image:
    x1, y1, x2, y2 = [int(round(float(value))) for value in tlbr]
    x1 = max(0, min(image.width, x1))
    y1 = max(0, min(image.height, y1))
    x2 = max(0, min(image.width, x2))
    y2 = max(0, min(image.height, y2))
    if x2 <= x1 or y2 <= y1:
        return image
    return image.crop((x1, y1, x2, y2))


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right) + 1e-12))


def _feature_nodes(feature: np.ndarray) -> np.ndarray:
    arr = np.asarray(feature, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"tracklet feature must be 1D or 2D, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    return (arr / norms).astype(np.float32)


def _feature_mean(feature: np.ndarray) -> np.ndarray:
    nodes = _feature_nodes(feature)
    vector = np.mean(nodes, axis=0)
    return (vector / (np.linalg.norm(vector) + 1e-12)).astype(np.float32)


def _weighted_feature_mean(feature: np.ndarray, weights: Sequence[float]) -> np.ndarray:
    nodes = _feature_nodes(feature)
    weight_arr = np.asarray(list(weights), dtype=np.float32)
    if weight_arr.shape[0] != nodes.shape[0]:
        raise ValueError(
            f"feature/weight length mismatch: {nodes.shape[0]} features vs {weight_arr.shape[0]} weights"
        )
    weight_arr = np.maximum(weight_arr, 0.0)
    if float(np.sum(weight_arr)) <= 1e-12:
        return _feature_mean(nodes)
    vector = np.average(nodes, axis=0, weights=weight_arr)
    return (vector / (np.linalg.norm(vector) + 1e-12)).astype(np.float32)


def _attention_weights(nodes: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute self-attention weights: central nodes get higher weight."""
    nodes_2d = _feature_nodes(nodes)
    n = nodes_2d.shape[0]
    if n <= 1:
        return np.ones(n, dtype=np.float32)
    sim_matrix = nodes_2d @ nodes_2d.T
    np.fill_diagonal(sim_matrix, 0.0)
    mean_sim = np.sum(sim_matrix, axis=1) / max(1, n - 1)
    logits = temperature * mean_sim
    logits -= np.max(logits)
    exp_logits = np.exp(logits)
    weights = exp_logits / (np.sum(exp_logits) + 1e-12)
    return weights.astype(np.float32)


def _attention_weighted_feature_mean(feature: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    nodes = _feature_nodes(feature)
    weights = _attention_weights(nodes, temperature)
    return _weighted_feature_mean(nodes, weights)


def _pairwise_node_similarity(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return _feature_nodes(left) @ _feature_nodes(right).T


def tracklet_similarity(
    left: np.ndarray,
    right: np.ndarray,
    mode: str = "mean",
    topk: int = 8,
    temperature: float = 1.0,
) -> float:
    """Compare tracklets while optionally preserving multi-frame node structure."""
    mode = (mode or "mean").strip().lower()
    if mode == "mean":
        return cosine_similarity(_feature_mean(left), _feature_mean(right))
    if mode == "attention_mean":
        return cosine_similarity(
            _attention_weighted_feature_mean(left, temperature),
            _attention_weighted_feature_mean(right, temperature),
        )

    sims = _pairwise_node_similarity(left, right)
    if sims.size == 0:
        return 0.0

    if mode == "graph_topk":
        k = max(1, min(int(topk), sims.size))
        values = np.partition(sims.ravel(), -k)[-k:]
        return float(np.mean(values))

    if mode == "graph_bipartite":
        remaining_rows = set(range(sims.shape[0]))
        remaining_cols = set(range(sims.shape[1]))
        selected: List[float] = []
        for flat_idx in np.argsort(sims.ravel())[::-1]:
            row, col = divmod(int(flat_idx), sims.shape[1])
            if row not in remaining_rows or col not in remaining_cols:
                continue
            selected.append(float(sims[row, col]))
            remaining_rows.remove(row)
            remaining_cols.remove(col)
            if not remaining_rows or not remaining_cols:
                break
        return float(np.mean(selected)) if selected else 0.0

    raise ValueError(f"unsupported tracklet_similarity_mode: {mode}")


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, node: int) -> int:
        while self.parent[node] != node:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left != root_right:
            self.parent[root_right] = root_left


def _mapping_from_components(tracklets: Sequence[Tracklet], uf: UnionFind) -> GlobalIdMapping:
    clusters: Dict[int, List[int]] = defaultdict(list)
    for idx in range(len(tracklets)):
        clusters[uf.find(idx)].append(idx)
    mapping: GlobalIdMapping = {}
    for cluster_id, (_, members) in enumerate(sorted(clusters.items(), key=lambda item: min(item[1]))):
        for member_idx in members:
            tracklet = tracklets[member_idx]
            mapping[(tracklet.camera, tracklet.local_track_id)] = cluster_id + 1
    return mapping


def _same_camera_gap(left: Tracklet, right: Tracklet) -> Optional[int]:
    if left.end_frame < right.start_frame:
        return right.start_frame - left.end_frame
    if right.end_frame < left.start_frame:
        return left.start_frame - right.end_frame
    return None


def _observation_center(obs: TrackObservation) -> np.ndarray:
    x1, y1, x2, y2 = [float(value) for value in obs.tlbr]
    return np.asarray([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)


def _observation_area(obs: TrackObservation) -> float:
    x1, y1, x2, y2 = [float(value) for value in obs.tlbr]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _observation_diag(obs: TrackObservation) -> float:
    x1, y1, x2, y2 = [float(value) for value in obs.tlbr]
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    return float(np.hypot(width, height))


def _predict_position(
    tracklet: Tracklet,
    target_frame: int,
) -> Optional[np.ndarray]:
    """Predict center position at target_frame using linear motion model."""
    obs = tracklet.observations
    if len(obs) < 2:
        return None
    n_fit = max(2, min(3, len(obs)))
    fit_obs = obs[-n_fit:]
    frames = np.array([o.frame for o in fit_obs], dtype=np.float64)
    centers = np.array([_observation_center(o) for o in fit_obs], dtype=np.float64)
    dt = frames[-1] - frames[0]
    if abs(dt) < 1e-6:
        return centers[-1]
    velocity = (centers[-1] - centers[0]) / dt
    delta = target_frame - frames[-1]
    return (centers[-1] + velocity * delta).astype(np.float32)


def _appearance_continuity_score(
    earlier: Tracklet,
    later: Tracklet,
    embeddings: Sequence[np.ndarray],
    earlier_idx: int,
    later_idx: int,
    n_tail: int = 2,
    n_head: int = 2,
) -> Optional[float]:
    """Compute frame-level appearance continuity between tail of earlier and head of later."""
    earlier_emb = embeddings[earlier_idx]
    later_emb = embeddings[later_idx]
    if earlier_emb.ndim == 1:
        earlier_emb = earlier_emb.reshape(1, -1)
    if later_emb.ndim == 1:
        later_emb = later_emb.reshape(1, -1)
    tail = earlier_emb[-min(n_tail, len(earlier_emb)):]
    head = later_emb[:min(n_head, len(later_emb))]
    tail_norm = tail / (np.linalg.norm(tail, axis=1, keepdims=True) + 1e-12)
    head_norm = head / (np.linalg.norm(head, axis=1, keepdims=True) + 1e-12)
    sim_matrix = tail_norm @ head_norm.T
    return float(np.mean(sim_matrix))


def _ordered_same_camera_fragments(left: Tracklet, right: Tracklet) -> Tuple[Tracklet, Tracklet, int]:
    if left.end_frame < right.start_frame:
        return left, right, int(right.start_frame - left.end_frame)
    if right.end_frame < left.start_frame:
        return right, left, int(left.start_frame - right.end_frame)
    raise ValueError("same-camera fragments overlap in time")


def _cosine_01(left: np.ndarray, right: np.ndarray) -> Optional[float]:
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm <= 1e-6 or right_norm <= 1e-6:
        return None
    cosine = float(np.dot(left, right) / (left_norm * right_norm + 1e-12))
    return float((cosine + 1.0) * 0.5)


def _same_camera_motion_score(earlier: Tracklet, later: Tracklet) -> float:
    earlier_first = earlier.observations[0]
    earlier_last = earlier.observations[-1]
    later_first = later.observations[0]
    later_last = later.observations[-1]
    bridge = _observation_center(later_first) - _observation_center(earlier_last)
    scores: List[float] = []
    earlier_motion = _observation_center(earlier_last) - _observation_center(earlier_first)
    later_motion = _observation_center(later_last) - _observation_center(later_first)
    earlier_score = _cosine_01(earlier_motion, bridge)
    later_score = _cosine_01(later_motion, bridge)
    if earlier_score is not None:
        scores.append(earlier_score)
    if later_score is not None:
        scores.append(later_score)
    return float(np.mean(scores)) if scores else 1.0


def _same_camera_fragment_geometry_ok(
    left: Tracklet,
    right: Tracklet,
    max_center_speed: float,
    max_size_ratio: float,
    min_motion_score: float,
    stats: JointMatchingStats,
) -> bool:
    earlier, later, gap = _ordered_same_camera_fragments(left, right)
    earlier_last = earlier.observations[-1]
    later_first = later.observations[0]

    if float(min_motion_score) > 0.0:
        motion_score = _same_camera_motion_score(earlier, later)
        if motion_score < float(min_motion_score):
            stats.same_camera_motion_pruned += 1
            return False

    if float(max_center_speed) > 0.0:
        center_dist = float(np.linalg.norm(_observation_center(later_first) - _observation_center(earlier_last)))
        mean_diag = max(1.0, (_observation_diag(earlier_last) + _observation_diag(later_first)) * 0.5)
        speed = center_dist / max(1, int(gap)) / mean_diag
        if speed > float(max_center_speed):
            stats.same_camera_position_pruned += 1
            return False

    if float(max_size_ratio) > 0.0:
        left_area = _observation_area(earlier_last)
        right_area = _observation_area(later_first)
        min_area = max(1.0, min(left_area, right_area))
        size_ratio = max(left_area, right_area) / min_area
        if size_ratio > float(max_size_ratio):
            stats.same_camera_size_pruned += 1
            return False

    return True


def _repair_same_camera_fragments(
    tracklets: Sequence[Tracklet],
    embeddings: Sequence[np.ndarray],
    uf: UnionFind,
    stats: JointMatchingStats,
    policy: str,
    min_sim: float,
    max_gap: int,
    min_motion_score: float,
    max_center_speed: float,
    max_size_ratio: float,
    similarity_mode: str,
    similarity_topk: int,
    motion_predict: bool = False,
    appearance_continuity: bool = False,
    continuity_min_sim: float = 0.0,
    max_predict_error_ratio: float = 0.0,
) -> None:
    if policy == "block_all":
        return
    if policy not in {"non_overlap_high_sim", "allow_all"}:
        raise ValueError(f"unsupported same_camera_policy: {policy}")

    candidate_edges: List[Tuple[float, int, int]] = []
    for i in range(len(tracklets)):
        for j in range(i + 1, len(tracklets)):
            if tracklets[i].camera != tracklets[j].camera:
                continue
            stats.same_camera_candidates += 1
            if policy == "non_overlap_high_sim":
                gap = _same_camera_gap(tracklets[i], tracklets[j])
                if gap is None:
                    stats.same_camera_overlap_blocked += 1
                    continue
                if gap > max_gap:
                    stats.same_camera_gap_pruned += 1
                    continue
                if not _same_camera_fragment_geometry_ok(
                    tracklets[i],
                    tracklets[j],
                    max_center_speed,
                    max_size_ratio,
                    min_motion_score,
                    stats,
                ):
                    continue
                # Motion prediction check
                if motion_predict and gap > 5:
                    earlier, later, _ = _ordered_same_camera_fragments(tracklets[i], tracklets[j])
                    predicted = _predict_position(earlier, later.start_frame)
                    if predicted is not None:
                        actual = _observation_center(later.observations[0])
                        error = float(np.linalg.norm(predicted - actual))
                        diag = max(1.0, (_observation_diag(earlier.observations[-1]) + _observation_diag(later.observations[0])) * 0.5)
                        if max_predict_error_ratio > 0.0 and error / diag > max_predict_error_ratio:
                            stats.same_camera_predict_pruned += 1
                            continue
                # Appearance continuity check
                if appearance_continuity and continuity_min_sim > 0.0:
                    cont_score = _appearance_continuity_score(tracklets[i], tracklets[j], embeddings, i, j)
                    if cont_score is not None and cont_score < continuity_min_sim:
                        stats.same_camera_continuity_pruned += 1
                        continue
            score = tracklet_similarity(embeddings[i], embeddings[j], similarity_mode, similarity_topk)
            if score < min_sim:
                stats.same_camera_low_sim_pruned += 1
                continue
            candidate_edges.append((score, i, j))

    for _, i, j in sorted(candidate_edges, reverse=True):
        if uf.find(i) == uf.find(j):
            continue
        uf.union(i, j)
        stats.same_camera_merged += 1
