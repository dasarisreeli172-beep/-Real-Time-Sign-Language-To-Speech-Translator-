"""Real-time sign language hand-landmark detection and ML prediction module.

Supports both Single-Hand (31 classes: A-Z + 4 words + SPEAK command) and
Double-Hand (8 classes) gestures with automatic 1-hand / 2-hand routing,
2D-anchored geometric feature extraction, J/Z trajectory tracking, and
calibrated OOD unknown rejection.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
from collections import Counter, deque
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np


def _preload_windows_vc_runtime() -> None:
    """Preload bundled VC++ runtime DLLs on Windows when present in sys.prefix."""
    if sys.platform != "win32":
        return
    if hasattr(os, "add_dll_directory") and os.path.isdir(sys.prefix):
        os.add_dll_directory(sys.prefix)
    for dll_name in (
        "vcruntime140_threads.dll",
        "msvcp140.dll",
        "msvcp140_1.dll",
        "msvcp140_2.dll",
        "msvcp140_atomic_wait.dll",
    ):
        dll_path = os.path.join(sys.prefix, dll_name)
        if os.path.exists(dll_path):
            try:
                ctypes.CDLL(dll_path)
            except OSError:
                pass


_preload_windows_vc_runtime()
import mediapipe as mp

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "sign_model.joblib"
DEFAULT_DUAL_MODEL_PATH = BASE_DIR / "models" / "dual_sign_model.joblib"

# Canonical 21-landmark connections for MediaPipe Hands skeleton rendering
HAND_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm arch
]

# Single-Hand Vocabulary: Complete ASL Alphabet (A-Z) + 4 Common Words
SIGN_DEFINITIONS: dict[str, dict[str, str]] = {
    "A": {"category": "Alphabet", "description": "Closed fist with four fingers curled and thumb resting upright beside the index finger."},
    "B": {"category": "Alphabet", "description": "All four fingers straight up and pressed together; thumb folded across the palm."},
    "C": {"category": "Alphabet", "description": "Fingers and thumb curved smoothly into a C-arc facing sideways or three-quarters."},
    "D": {"category": "Alphabet", "description": "Index finger straight up while middle, ring, and pinky curve to meet the thumb tip."},
    "E": {"category": "Alphabet", "description": "All four fingers tightly curled downward with fingertips resting above the tucked thumb."},
    "F": {"category": "Alphabet", "description": "Thumb and index fingertips touch in a circle; middle, ring, and pinky straight up."},
    "G": {"category": "Alphabet", "description": "Index finger and thumb pointing horizontally sideways; middle, ring, and pinky curled."},
    "H": {"category": "Alphabet", "description": "Index and middle fingers extended together horizontally sideways; ring and pinky curled."},
    "I": {"category": "Alphabet", "description": "Pinky finger straight upright while other fingers curl and thumb crosses over them."},
    "J": {"category": "Alphabet", "description": "Pinky extended and tilted/swept in a J-curve (hold tilted pinky or trace a J in the air)."},
    "K": {"category": "Alphabet", "description": "Index straight up, middle angled forward, thumb tip between them; ring and pinky curled."},
    "L": {"category": "Alphabet", "description": "Index straight up and thumb extended sideways at 90 degrees forming an L."},
    "M": {"category": "Alphabet", "description": "Index, middle, and ring fingers draped forward over the tucked thumb; pinky curled."},
    "N": {"category": "Alphabet", "description": "Index and middle fingers draped forward over the tucked thumb; ring and pinky curled."},
    "O": {"category": "Alphabet", "description": "All fingertips curve inward to touch the thumb tip forming a closed O-ring."},
    "P": {"category": "Alphabet", "description": "K-handshape pointed downward: index forward/down, middle straight down, thumb between them."},
    "Q": {"category": "Alphabet", "description": "G-handshape pointed downward: index finger and thumb pointing down; other fingers curled."},
    "R": {"category": "Alphabet", "description": "Index and middle fingers straight up and crossed over each other; ring and pinky curled."},
    "S": {"category": "Alphabet", "description": "Closed fist with thumb wrapped horizontally across the front of the curled fingers."},
    "T": {"category": "Alphabet", "description": "Closed fist with thumb tucked and peeking out between the index and middle fingers."},
    "U": {"category": "Alphabet", "description": "Index and middle fingers straight up and pressed tightly together; ring and pinky curled."},
    "V": {"category": "Alphabet", "description": "Index and middle fingers straight up and spread apart in a V; ring and pinky curled."},
    "W": {"category": "Alphabet", "description": "Index, middle, and ring fingers straight up and spread; pinky curled touching thumb."},
    "X": {"category": "Alphabet", "description": "Index finger bent sharply into a hook; middle, ring, and pinky curled."},
    "Y": {"category": "Alphabet", "description": "Thumb and pinky extended outward; index, middle, and ring fingers curled."},
    "Z": {"category": "Alphabet", "description": "Index finger extended diagonally or traced in a Z-zigzag path in the air."},
    "HELLO": {"category": "Word", "description": "Open palm (5-hand) with all five digits fully extended and spread wide apart."},
    "YES": {"category": "Word", "description": "Thumbs-up gesture: thumb extended straight upward with all four fingers curled into a side fist."},
    "NO": {"category": "Word", "description": "Index and middle fingers extended forward pinching against the thumb tip; ring and pinky curled."},
    "I_LOVE_YOU": {"category": "Word", "description": "Thumb, index finger, and pinky extended outward; middle and ring fingers curled down."},
    "SPEAK": {"category": "Gesture Command", "description": "Sentence-to-Speech gesture (3-hand): thumb, index, and middle fingers extended wide; ring and pinky curled. Hold steady to speak the built sentence aloud."},
}

COMMAND_SIGNS: dict[str, str] = {
    "SPEAK": "speak_sentence",
}

# Double-Hand Vocabulary: 8 Two-Handed Communication Signs
DUAL_SIGN_DEFINITIONS: dict[str, dict[str, str]] = {
    "BOOK": {"category": "Double-Hand", "description": "Both flat open palms side-by-side facing upward/forward with inner pinky edges touching."},
    "HELP": {"category": "Double-Hand", "description": "One flat open palm held horizontally below while the other hand rests above it in a thumbs-up."},
    "LOVE": {"category": "Double-Hand", "description": "Both hands side-by-side forming the I-Love-You sign (thumb, index, and pinky extended)."},
    "MEET": {"category": "Double-Hand", "description": "Both hands with index fingers pointing straight up side-by-side close together."},
    "MORE": {"category": "Double-Hand", "description": "Both hands in pinched O-shapes facing each other with fingertips touching or close together."},
    "PLAY": {"category": "Double-Hand", "description": "Both hands side-by-side forming Y-hands (thumb and pinky extended, middle three fingers curled)."},
    "STOP": {"category": "Double-Hand", "description": "One flat horizontal palm below intersected perpendicularly by the other flat vertical hand."},
    "WORK": {"category": "Double-Hand", "description": "Both hands in closed fists stacked vertically one directly above the other."},
}

SIGN_CLASSES: list[str] = list(SIGN_DEFINITIONS.keys())
DUAL_SIGN_CLASSES: list[str] = list(DUAL_SIGN_DEFINITIONS.keys())
ALL_SIGN_DEFINITIONS: dict[str, dict[str, str]] = {**SIGN_DEFINITIONS, **DUAL_SIGN_DEFINITIONS}

_FINGER_TRIPLETS: list[tuple[int, int, int]] = [
    (1, 2, 4),    # Thumb
    (5, 6, 8),    # Index
    (9, 10, 12),  # Middle
    (13, 14, 16), # Ring
    (17, 18, 20), # Pinky
]
_FINGERTIPS: list[int] = [4, 8, 12, 16, 20]
_EPS: float = 1e-6


def normalize_landmarks(landmarks: np.ndarray | list[list[float]]) -> np.ndarray:
    """Center 21 (x, y, z) landmarks at the wrist and scale using 2D image span."""
    pts = np.asarray(landmarks, dtype=np.float32).reshape(21, 3)
    centered = pts - pts[0:1, :]
    norms_2d = np.linalg.norm(centered[:, :2], axis=1)
    scale = float(np.max(norms_2d))
    if scale < _EPS:
        scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if scale < _EPS:
        scale = 1.0
    return (centered / scale).reshape(-1)


def normalize_dual_landmarks(
    hand_a: np.ndarray | list[list[float]],
    hand_b: np.ndarray | list[list[float]],
) -> np.ndarray:
    """Order two 21-point hands left-to-right, center at wrist midpoint, and scale by 2D span.

    Returns:
        1D float32 numpy array of shape (126,) representing [left_hand(63), right_hand(63)].
    """
    pts_a = np.asarray(hand_a, dtype=np.float32).reshape(21, 3)
    pts_b = np.asarray(hand_b, dtype=np.float32).reshape(21, 3)

    # Canonical left-to-right ordering by wrist x (tie-break by wrist y)
    if (pts_a[0, 0], pts_a[0, 1]) <= (pts_b[0, 0], pts_b[0, 1]):
        left_pts, right_pts = pts_a, pts_b
    else:
        left_pts, right_pts = pts_b, pts_a

    combined = np.vstack([left_pts, right_pts])
    midpoint = 0.5 * (left_pts[0:1, :] + right_pts[0:1, :])
    centered = combined - midpoint

    norms_2d = np.linalg.norm(centered[:, :2], axis=1)
    scale = float(np.max(norms_2d))
    if scale < _EPS:
        scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if scale < _EPS:
        scale = 1.0

    return (centered / scale).reshape(-1)


def extract_geometric_features(norm_landmarks_63: np.ndarray | list[float]) -> np.ndarray:
    """Extract 96 geometric features anchored on reliable 2D coords + invariant ratios."""
    pts = np.asarray(norm_landmarks_63, dtype=np.float32).reshape(21, 3).copy()
    pts[:, 2] = np.clip(pts[:, 2], -1.2, 1.2)
    xy = pts[:, :2]

    wrist_dists_2d = np.linalg.norm(xy[_FINGERTIPS], axis=1)

    pair_dists_2d: list[float] = []
    for i in range(len(_FINGERTIPS)):
        for j in range(i + 1, len(_FINGERTIPS)):
            pair_dists_2d.append(float(np.linalg.norm(xy[_FINGERTIPS[i]] - xy[_FINGERTIPS[j]])))

    ext_ratios_2d: list[float] = []
    curl_cosines_2d: list[float] = []
    tip_pip_ratios_2d: list[float] = []
    for mcp, pip, tip in _FINGER_TRIPLETS:
        mcp_dist = float(np.linalg.norm(xy[mcp])) + _EPS
        tip_dist = float(np.linalg.norm(xy[tip]))
        pip_dist = float(np.linalg.norm(xy[pip])) + _EPS
        ext_ratios_2d.append(tip_dist / mcp_dist)
        tip_pip_ratios_2d.append(tip_dist / pip_dist)

        v1 = xy[pip] - xy[mcp]
        v2 = xy[tip] - xy[pip]
        denom = (float(np.linalg.norm(v1)) * float(np.linalg.norm(v2))) + _EPS
        curl_cosines_2d.append(float(np.dot(v1, v2) / denom))

    palm_vec = xy[9]
    palm_norm = float(np.linalg.norm(palm_vec)) + _EPS
    palm_dx = float(palm_vec[0] / palm_norm)
    palm_dy = float(palm_vec[1] / palm_norm)

    mcp_dx = xy[9, 0] - xy[5, 0]
    tip_dx = xy[12, 0] - xy[8, 0]
    cross_indicator = float(np.sign(mcp_dx) * tip_dx) if abs(mcp_dx) > _EPS else 0.0

    return np.concatenate([
        pts.reshape(-1),
        wrist_dists_2d,
        np.asarray(pair_dists_2d, dtype=np.float32),
        np.asarray(ext_ratios_2d, dtype=np.float32),
        np.asarray(curl_cosines_2d, dtype=np.float32),
        np.asarray(tip_pip_ratios_2d, dtype=np.float32),
        np.asarray([palm_dx, palm_dy, cross_indicator], dtype=np.float32),
    ]).astype(np.float32)


def extract_dual_geometric_features(norm_dual_126: np.ndarray | list[float]) -> np.ndarray:
    """Extract 204 features from 126 normalized dual-hand coordinates.

    Layout:
        [0:96]    Left hand self-normalized 96 geometric features
        [96:192]  Right hand self-normalized 96 geometric features
        [192:204] 12 inter-hand relational geometry features (wrist delta, palm delta,
                  min fingertip distance, palm axis dot/cross, stacking ratio, etc.)
    """
    pair = np.asarray(norm_dual_126, dtype=np.float32).reshape(2, 21, 3)
    left_global = pair[0]
    right_global = pair[1]

    left_feat = extract_geometric_features(normalize_landmarks(left_global))
    right_feat = extract_geometric_features(normalize_landmarks(right_global))

    l_xy = left_global[:, :2]
    r_xy = right_global[:, :2]

    wrist_delta = r_xy[0] - l_xy[0]
    palm_center_l = np.mean(l_xy[[0, 5, 9, 13, 17]], axis=0)
    palm_center_r = np.mean(r_xy[[0, 5, 9, 13, 17]], axis=0)
    palm_delta = palm_center_r - palm_center_l

    wrist_dist = float(np.linalg.norm(wrist_delta))
    palm_dist = float(np.linalg.norm(palm_delta))
    idx_tip_dist = float(np.linalg.norm(r_xy[8] - l_xy[8]))
    thumb_tip_dist = float(np.linalg.norm(r_xy[4] - l_xy[4]))

    # Minimum fingertip-to-fingertip distance across the two hands
    l_tips = l_xy[_FINGERTIPS]
    r_tips = r_xy[_FINGERTIPS]
    cross_dists = np.linalg.norm(l_tips[:, None, :] - r_tips[None, :, :], axis=2)
    min_tip_dist = float(np.min(cross_dists))

    # Relative palm orientation (dot & signed 2D cross product)
    axis_l = l_xy[9] - l_xy[0]
    axis_r = r_xy[9] - r_xy[0]
    axis_l_u = axis_l / (float(np.linalg.norm(axis_l)) + _EPS)
    axis_r_u = axis_r / (float(np.linalg.norm(axis_r)) + _EPS)
    axis_dot = float(np.dot(axis_l_u, axis_r_u))
    axis_cross_abs = float(abs(axis_l_u[0] * axis_r_u[1] - axis_l_u[1] * axis_r_u[0]))

    # Vertical stacking indicator (high when one hand is above the other)
    stack_ratio = float(abs(palm_delta[1]) / (abs(palm_delta[0]) + 0.15))

    relational = np.asarray([
        float(wrist_delta[0]),
        float(wrist_delta[1]),
        float(palm_delta[0]),
        float(palm_delta[1]),
        wrist_dist,
        palm_dist,
        idx_tip_dist,
        thumb_tip_dist,
        min_tip_dist,
        axis_dot,
        axis_cross_abs,
        stack_ratio,
    ], dtype=np.float32)

    return np.concatenate([left_feat, right_feat, relational]).astype(np.float32)


def extract_ood_shape_features(feat_96: np.ndarray) -> np.ndarray:
    """Extract the 33 z-free geometric shape features (indices 63..96) for OOD gating."""
    return feat_96[63:]


def extract_dual_ood_features(feat_204: np.ndarray) -> np.ndarray:
    """Extract z-free shape + inter-hand features (33 + 33 + 12 = 78 dims) for dual OOD gating."""
    return np.concatenate([feat_204[63:96], feat_204[159:192], feat_204[192:]]).astype(np.float32)


def extract_feature_matrix(landmarks_matrix: np.ndarray) -> np.ndarray:
    """Convert an (N, 63) single-hand landmark matrix into (N, 96) features."""
    return np.vstack([extract_geometric_features(row) for row in landmarks_matrix])


def extract_dual_feature_matrix(landmarks_matrix: np.ndarray) -> np.ndarray:
    """Convert an (N, 126) dual-hand landmark matrix into (N, 204) features."""
    return np.vstack([extract_dual_geometric_features(row) for row in landmarks_matrix])


class HandLandmarkDetector:
    """Wrapper around MediaPipe Hands supporting single- and double-hand extraction."""

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        static_image_mode: bool = True,
    ) -> None:
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect_all(self, bgr_frame: np.ndarray) -> list[list[list[float]]]:
        """Detect up to `max_num_hands` hands and return list of 21 [x, y, z] lists."""
        if bgr_frame is None or bgr_frame.size == 0:
            return []
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb_frame)
        if not results.multi_hand_landmarks:
            return []
        return [
            [[float(lm.x), float(lm.y), float(lm.z)] for lm in hand.landmark]
            for hand in results.multi_hand_landmarks
        ]

    def detect(self, bgr_frame: np.ndarray) -> list[list[float]] | None:
        """Detect primary hand (21 [x, y, z] landmarks) for single-hand tools."""
        hands = self.detect_all(bgr_frame)
        return hands[0] if hands else None

    def close(self) -> None:
        self._hands.close()


class SignPredictor:
    """Loads single-hand and double-hand trained models and predicts signs with OOD gating."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        dual_model_path: str | Path = DEFAULT_DUAL_MODEL_PATH,
        confidence_threshold: float | None = None,
        dual_confidence_threshold: float | None = None,
        smoothing_window: int = 1,
    ) -> None:
        self.model_path = Path(model_path)
        self.dual_model_path = Path(dual_model_path)
        self.bundle: dict[str, Any] | None = None
        self.dual_bundle: dict[str, Any] | None = None
        self.confidence_threshold: float = 0.45
        self.dual_confidence_threshold: float = 0.50
        self._history: deque[str] = deque(maxlen=max(1, smoothing_window))
        self._motion_trail: deque[tuple[float, float, float, float, str]] = deque(maxlen=12)
        self._last_mode: str = "single_hand"
        self.load(
            confidence_threshold=confidence_threshold,
            dual_confidence_threshold=dual_confidence_threshold,
        )

    @property
    def is_loaded(self) -> bool:
        return self.bundle is not None

    @property
    def is_dual_loaded(self) -> bool:
        return self.dual_bundle is not None

    @property
    def classes(self) -> list[str]:
        single = list(self.bundle["classes"]) if self.bundle else []
        dual = list(self.dual_bundle["classes"]) if self.dual_bundle else []
        return single + dual

    @property
    def single_classes(self) -> list[str]:
        return list(self.bundle["classes"]) if self.bundle else []

    @property
    def dual_classes(self) -> list[str]:
        return list(self.dual_bundle["classes"]) if self.dual_bundle else []

    @property
    def metrics(self) -> dict[str, Any]:
        return dict(self.bundle.get("metrics", {})) if self.bundle else {}

    @property
    def dual_metrics(self) -> dict[str, Any]:
        return dict(self.dual_bundle.get("metrics", {})) if self.dual_bundle else {}

    def load(
        self,
        confidence_threshold: float | None = None,
        dual_confidence_threshold: float | None = None,
    ) -> bool:
        if self.model_path.exists():
            self.bundle = joblib.load(self.model_path)
            default_t = float(self.bundle.get("confidence_threshold", 0.45))
            self.confidence_threshold = (
                float(confidence_threshold) if confidence_threshold is not None else default_t
            )
        else:
            self.bundle = None

        if self.dual_model_path.exists():
            self.dual_bundle = joblib.load(self.dual_model_path)
            default_dt = float(self.dual_bundle.get("confidence_threshold", 0.50))
            self.dual_confidence_threshold = (
                float(dual_confidence_threshold)
                if dual_confidence_threshold is not None
                else default_dt
            )
        else:
            self.dual_bundle = None

        return self.bundle is not None

    def reset_smoothing(self) -> None:
        self._history.clear()
        self._motion_trail.clear()

    def _detect_jz_motion(self, raw_landmarks: np.ndarray, base_sign: str) -> str | None:
        """Detect dynamic J (pinky hook sweep) and Z (index zigzag) trajectories."""
        pts = np.asarray(raw_landmarks, dtype=np.float32).reshape(21, 3)
        idx_x, idx_y = float(pts[8, 0]), float(pts[8, 1])
        pnk_x, pnk_y = float(pts[20, 0]), float(pts[20, 1])
        self._motion_trail.append((idx_x, idx_y, pnk_x, pnk_y, base_sign))

        if len(self._motion_trail) < 8:
            return None

        recent = list(self._motion_trail)
        if base_sign in ("I", "J"):
            pxs = [r[2] for r in recent]
            pys = [r[3] for r in recent]
            if (max(pxs) - min(pxs)) > 0.08 and (max(pys) - min(pys)) > 0.06:
                return "J"

        if base_sign in ("D", "Z", "X"):
            ixs = [r[0] for r in recent]
            iys = [r[1] for r in recent]
            diffs_x = np.diff(ixs)
            has_reversal = bool(np.any(diffs_x > 0.015) and np.any(diffs_x < -0.015))
            if (max(ixs) - min(ixs)) > 0.10 and (max(iys) - min(iys)) > 0.05 and has_reversal:
                return "Z"

        return None

    def _classify_with_bundle(
        self,
        bundle: dict[str, Any],
        feat_row: np.ndarray,
        shape_feat: np.ndarray,
        threshold: float,
        mode: str,
    ) -> tuple[bool, str, float, str, list[dict[str, Any]]]:
        """Shared classifier + OOD check helper for single- and dual-hand models."""
        pipeline = bundle["pipeline"]
        probs = pipeline.predict_proba(feat_row)[0]
        class_labels: list[str] = list(pipeline.classes_)

        top_indices = np.argsort(probs)[::-1][:3]
        top_candidates = [
            {"sign": class_labels[idx], "confidence": round(float(probs[idx]), 4)}
            for idx in top_indices
        ]

        best_idx = int(top_indices[0])
        best_sign = class_labels[best_idx]
        best_conf = float(probs[best_idx])

        if best_conf < threshold:
            return (
                False,
                "Unknown",
                best_conf,
                f"Low confidence ({best_conf * 100:.1f}% < {threshold * 100:.0f}% threshold).",
                top_candidates,
            )

        if "ood_scaler" in bundle and "class_centroids" in bundle:
            scaled_shape = bundle["ood_scaler"].transform(shape_feat)[0]
            centroid = bundle["class_centroids"][best_sign]
            ood_distance = float(np.linalg.norm(scaled_shape - centroid))
            ood_limit = float(bundle["centroid_limits"][best_sign])
            if ood_distance > ood_limit:
                return (
                    False,
                    "Unknown",
                    best_conf,
                    f"{'Two-hand' if mode == 'double_hand' else 'Hand'} pose falls outside trained sign distributions.",
                    top_candidates,
                )

        return True, best_sign, best_conf, "", top_candidates

    def predict_landmarks(self, raw_landmarks: list[list[float]] | np.ndarray) -> dict[str, Any]:
        """Classify 21 raw single-hand landmarks with confidence & OOD gating."""
        if not self.bundle:
            raise RuntimeError(
                f"Trained single-hand model not found at {self.model_path}. Run `python train_model.py` first."
            )

        if self._last_mode != "single_hand":
            self.reset_smoothing()
            self._last_mode = "single_hand"

        pts_arr = np.asarray(raw_landmarks, dtype=np.float32).reshape(21, 3)
        norm_63 = normalize_landmarks(pts_arr)
        feat_96 = extract_geometric_features(norm_63)

        accepted, best_sign, best_conf, reason, top_candidates = self._classify_with_bundle(
            self.bundle,
            feat_96.reshape(1, -1),
            extract_ood_shape_features(feat_96).reshape(1, -1),
            self.confidence_threshold,
            "single_hand",
        )

        if not accepted:
            return {
                "hand_detected": True,
                "num_hands": 1,
                "mode": "single_hand",
                "status": "unknown",
                "sign": "Unknown",
                "confidence": round(best_conf, 4),
                "reason": reason,
                "is_command": False,
                "command": None,
                "top_candidates": top_candidates,
            }

        motion_sign = self._detect_jz_motion(pts_arr, best_sign)
        final_sign = motion_sign if motion_sign is not None else best_sign

        self._history.append(final_sign)
        smoothed_sign = Counter(reversed(self._history)).most_common(1)[0][0]
        command = COMMAND_SIGNS.get(smoothed_sign)

        return {
            "hand_detected": True,
            "num_hands": 1,
            "mode": "single_hand",
            "status": "recognized",
            "sign": smoothed_sign,
            "confidence": round(best_conf, 4),
            "reason": "",
            "is_command": command is not None,
            "command": command,
            "top_candidates": top_candidates,
        }

    def predict_dual_landmarks(
        self,
        hand_a: list[list[float]] | np.ndarray,
        hand_b: list[list[float]] | np.ndarray,
    ) -> dict[str, Any]:
        """Classify a pair of 21-point hands as a double-hand gesture."""
        if not self.dual_bundle:
            raise RuntimeError(
                f"Trained dual-hand model not found at {self.dual_model_path}. Run `python train_model.py` first."
            )

        if self._last_mode != "double_hand":
            self.reset_smoothing()
            self._last_mode = "double_hand"

        norm_126 = normalize_dual_landmarks(hand_a, hand_b)
        feat_204 = extract_dual_geometric_features(norm_126)

        accepted, best_sign, best_conf, reason, top_candidates = self._classify_with_bundle(
            self.dual_bundle,
            feat_204.reshape(1, -1),
            extract_dual_ood_features(feat_204).reshape(1, -1),
            self.dual_confidence_threshold,
            "double_hand",
        )

        if not accepted:
            return {
                "hand_detected": True,
                "num_hands": 2,
                "mode": "double_hand",
                "status": "unknown",
                "sign": "Unknown",
                "confidence": round(best_conf, 4),
                "reason": reason,
                "is_command": False,
                "command": None,
                "top_candidates": top_candidates,
            }

        self._history.append(best_sign)
        smoothed_sign = Counter(reversed(self._history)).most_common(1)[0][0]

        return {
            "hand_detected": True,
            "num_hands": 2,
            "mode": "double_hand",
            "status": "recognized",
            "sign": smoothed_sign,
            "confidence": round(best_conf, 4),
            "reason": "",
            "is_command": False,
            "command": None,
            "top_candidates": top_candidates,
        }

    def predict_from_bgr(
        self,
        bgr_frame: np.ndarray,
        detector: HandLandmarkDetector,
    ) -> dict[str, Any]:
        """Detect 0, 1, or 2 hands in a BGR frame and route to the appropriate classifier."""
        hands = detector.detect_all(bgr_frame)
        if not hands:
            self.reset_smoothing()
            return {
                "hand_detected": False,
                "num_hands": 0,
                "mode": "none",
                "status": "no_hand",
                "sign": None,
                "confidence": 0.0,
                "reason": "No hand detected in frame.",
                "landmarks": [],
                "hands": [],
                "connections": HAND_CONNECTIONS,
                "is_command": False,
                "command": None,
                "top_candidates": [],
            }

        if len(hands) >= 2 and self.is_dual_loaded:
            result = self.predict_dual_landmarks(hands[0], hands[1])
            result["hands"] = hands[:2]
            result["landmarks"] = hands[0]
        else:
            result = self.predict_landmarks(hands[0])
            result["hands"] = [hands[0]]
            result["landmarks"] = hands[0]

        result["connections"] = HAND_CONNECTIONS
        return result


def run_webcam_cli() -> None:
    """Standalone OpenCV preview for testing single- and double-hand sign prediction."""
    predictor = SignPredictor(smoothing_window=3)
    if not predictor.is_loaded:
        print(f"Error: Model not found at {predictor.model_path}. Run `python train_model.py` first.")
        return

    detector = HandLandmarkDetector(max_num_hands=2, static_image_mode=False)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access webcam (device 0).")
        detector.close()
        return

    print("Press 'q' to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            res = predictor.predict_from_bgr(frame, detector)

            h, w, _ = frame.shape
            for hand_idx, lms in enumerate(res.get("hands", [])):
                line_color = (235, 99, 37) if hand_idx == 0 else (247, 85, 168)
                for i, j in HAND_CONNECTIONS:
                    p1 = (int(lms[i][0] * w), int(lms[i][1] * h))
                    p2 = (int(lms[j][0] * w), int(lms[j][1] * h))
                    cv2.line(frame, p1, p2, line_color, 2)
                for pt in lms:
                    cv2.circle(frame, (int(pt[0] * w), int(pt[1] * h)), 4, (237, 58, 124), -1)

            if res["hand_detected"]:
                mode_tag = "2H" if res["num_hands"] >= 2 else "1H"
                label = f"[{mode_tag}] {res['sign']} ({res['confidence'] * 100:.0f}%)"
            else:
                label = "No Hand Detected"

            cv2.putText(frame, label, (18, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2)
            cv2.imshow("SignVoice AI - CLI Test", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test SignVoice AI predictor on webcam.")
    parser.add_argument("--webcam", action="store_true", help="Launch OpenCV webcam test window.")
    args = parser.parse_args()
    if args.webcam:
        run_webcam_cli()
    else:
        p = SignPredictor()
        print(
            f"Single-hand loaded: {p.is_loaded} ({len(p.single_classes)} classes) | "
            f"Double-hand loaded: {p.is_dual_loaded} ({len(p.dual_classes)} classes)"
        )
