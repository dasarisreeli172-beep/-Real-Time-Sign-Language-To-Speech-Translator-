"""Dataset collection and anatomical hand-landmark dataset generator.

Supports both Single-Hand (31 signs -> dataset/sign_landmarks.csv) and
Double-Hand (8 signs -> dataset/dual_sign_landmarks.csv) workflows:
1. Interactive webcam recording (`python collect_data.py`)
2. Kinematic 3D hand-pose dataset generation (`python collect_data.py --generate-base`)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from predict import (
    ALL_SIGN_DEFINITIONS,
    DUAL_SIGN_CLASSES,
    HAND_CONNECTIONS,
    SIGN_CLASSES,
    HandLandmarkDetector,
    normalize_dual_landmarks,
    normalize_landmarks,
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
DATASET_PATH = DATASET_DIR / "sign_landmarks.csv"
DUAL_DATASET_PATH = DATASET_DIR / "dual_sign_landmarks.csv"

LANDMARK_COLUMNS: list[str] = [
    f"{axis}{idx}" for idx in range(21) for axis in ("x", "y", "z")
]
CSV_COLUMNS: list[str] = ["label", *LANDMARK_COLUMNS]

DUAL_LANDMARK_COLUMNS: list[str] = [
    f"{hand}_{axis}{idx}"
    for hand in ("h1", "h2")
    for idx in range(21)
    for axis in ("x", "y", "z")
]
DUAL_CSV_COLUMNS: list[str] = ["label", *DUAL_LANDMARK_COLUMNS]


def _rot_x(deg: float) -> np.ndarray:
    r = np.deg2rad(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def _rot_y(deg: float) -> np.ndarray:
    r = np.deg2rad(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _rot_z(deg: float) -> np.ndarray:
    r = np.deg2rad(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _build_finger_chain(
    mcp_pos: np.ndarray,
    lengths: tuple[float, float, float],
    mcp_flex: float,
    pip_flex: float,
    dip_flex: float,
    abduction: float,
) -> list[np.ndarray]:
    """Compute MCP, PIP, DIP, TIP 3D coordinates from joint flexion & splay angles."""
    base_dir = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    splay_mat = _rot_z(abduction)

    pts = [mcp_pos.copy()]
    cum_flex = mcp_flex
    for seg_len, delta_flex in zip(lengths, (0.0, pip_flex, dip_flex)):
        cum_flex += delta_flex
        direction = splay_mat @ (_rot_x(-cum_flex) @ base_dir)
        pts.append(pts[-1] + direction * seg_len)
    return pts


def _pose_hand_skeleton(
    sign: str,
    rng: np.random.Generator,
    force_mirror: bool | None = None,
) -> np.ndarray:
    """Synthesize a realistic 21x3 MediaPipe hand pose for any single-hand ASL sign."""
    scale_jitter = rng.uniform(0.91, 1.09, size=5)

    wrist = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    cmc = np.array([-0.14, -0.11, -0.02], dtype=np.float32) * scale_jitter[0]
    idx_mcp = np.array([-0.16, -0.44, 0.00], dtype=np.float32) * scale_jitter[1]
    mid_mcp = np.array([-0.02, -0.47, 0.00], dtype=np.float32) * scale_jitter[2]
    rng_mcp = np.array([0.12, -0.44, 0.01], dtype=np.float32) * scale_jitter[3]
    pnk_mcp = np.array([0.25, -0.37, 0.02], dtype=np.float32) * scale_jitter[4]

    idx_len = (0.20, 0.14, 0.11)
    mid_len = (0.22, 0.16, 0.11)
    rng_len = (0.20, 0.15, 0.11)
    pnk_len = (0.16, 0.11, 0.09)

    curled = (82.0, 92.0, 58.0)
    straight = (4.0, 4.0, 3.0)

    fingers: dict[str, tuple[float, float, float, float]] = {
        "index": (*curled, -2.0),
        "middle": (*curled, 0.0),
        "ring": (*curled, 2.0),
        "pinky": (*curled, 4.0),
    }

    thumb_mode = "across_palm"
    hand_rot = np.eye(3, dtype=np.float32)

    if sign == "A":
        thumb_mode = "side_upright"
    elif sign == "B":
        fingers = {
            "index": (*straight, 3.0),
            "middle": (*straight, 0.5),
            "ring": (*straight, -1.5),
            "pinky": (*straight, -3.5),
        }
        thumb_mode = "across_palm"
    elif sign == "C":
        curve = (float(rng.uniform(28.0, 44.0)), float(rng.uniform(36.0, 52.0)), float(rng.uniform(28.0, 42.0)))
        fingers = {
            "index": (*curve, -2.0),
            "middle": (*curve, 0.0),
            "ring": (*curve, 2.0),
            "pinky": (*curve, 4.0),
        }
        thumb_mode = "c_open"
        hand_rot = _rot_y(float(rng.uniform(18.0, 52.0)))
    elif sign == "D":
        loop = (float(rng.uniform(62.0, 76.0)), float(rng.uniform(56.0, 72.0)), float(rng.uniform(30.0, 44.0)))
        fingers = {
            "index": (*straight, 0.0),
            "middle": (*loop, -4.0),
            "ring": (*loop, -6.0),
            "pinky": (*loop, -8.0),
        }
        thumb_mode = "touch_middle"
    elif sign == "E":
        tight = (98.0, 106.0, 68.0)
        fingers = {
            "index": (*tight, 2.0),
            "middle": (*tight, 0.0),
            "ring": (*tight, -2.0),
            "pinky": (*tight, -4.0),
        }
        thumb_mode = "tucked_under"
    elif sign == "F":
        fingers = {
            "index": (62.0, 66.0, 42.0, 8.0),
            "middle": (*straight, -4.0),
            "ring": (*straight, -10.0),
            "pinky": (*straight, -16.0),
        }
        thumb_mode = "touch_index"
    elif sign == "G":
        fingers["index"] = (*straight, 2.0)
        thumb_mode = "g_parallel"
        hand_rot = _rot_z(float(rng.uniform(76.0, 96.0))) @ _rot_y(float(rng.uniform(-12.0, 22.0)))
    elif sign == "H":
        fingers = {
            "index": (*straight, 2.5),
            "middle": (*straight, -1.5),
            "ring": (*curled, 0.0),
            "pinky": (*curled, 4.0),
        }
        thumb_mode = "across_palm"
        hand_rot = _rot_z(float(rng.uniform(78.0, 98.0))) @ _rot_y(float(rng.uniform(-12.0, 22.0)))
    elif sign == "I":
        fingers["pinky"] = (*straight, -8.0)
        thumb_mode = "across_palm"
    elif sign == "J":
        fingers["pinky"] = (12.0, 24.0, 18.0, -14.0)
        thumb_mode = "across_palm"
        hand_rot = _rot_z(float(rng.uniform(38.0, 62.0))) @ _rot_y(float(rng.uniform(-15.0, 15.0)))
    elif sign == "K":
        fingers = {
            "index": (3.0, 4.0, 3.0, 6.0),
            "middle": (34.0, 6.0, 4.0, -8.0),
            "ring": (*curled, 0.0),
            "pinky": (*curled, 3.0),
        }
        thumb_mode = "between_index_middle"
    elif sign == "L":
        fingers["index"] = (*straight, 2.0)
        thumb_mode = "l_extended"
    elif sign == "M":
        drape = (104.0, 72.0, 35.0)
        fingers = {
            "index": (*drape, 2.0),
            "middle": (*drape, 0.0),
            "ring": (*drape, -2.0),
            "pinky": (88.0, 95.0, 60.0, 4.0),
        }
        thumb_mode = "tucked_under_mn"
    elif sign == "N":
        drape = (104.0, 72.0, 35.0)
        fingers = {
            "index": (*drape, 2.0),
            "middle": (*drape, 0.0),
            "ring": (88.0, 95.0, 60.0, 2.0),
            "pinky": (88.0, 95.0, 60.0, 4.0),
        }
        thumb_mode = "tucked_under_mn"
    elif sign == "O":
        o_curve = (58.0, 64.0, 48.0)
        fingers = {
            "index": (*o_curve, 3.0),
            "middle": (*o_curve, 0.0),
            "ring": (*o_curve, -3.0),
            "pinky": (*o_curve, -6.0),
        }
        thumb_mode = "o_pinch"
        hand_rot = _rot_y(float(rng.uniform(12.0, 36.0)))
    elif sign == "P":
        fingers = {
            "index": (3.0, 4.0, 3.0, 6.0),
            "middle": (36.0, 6.0, 4.0, -8.0),
            "ring": (*curled, 0.0),
            "pinky": (*curled, 3.0),
        }
        thumb_mode = "between_index_middle"
        hand_rot = _rot_z(float(rng.uniform(118.0, 145.0))) @ _rot_x(float(rng.uniform(-25.0, -5.0)))
    elif sign == "Q":
        fingers["index"] = (*straight, 2.0)
        thumb_mode = "g_parallel"
        hand_rot = _rot_z(float(rng.uniform(158.0, 185.0))) @ _rot_y(float(rng.uniform(-15.0, 20.0)))
    elif sign == "R":
        fingers = {
            "index": (4.0, 4.0, 3.0, -10.0),
            "middle": (10.0, 4.0, 3.0, 9.0),
            "ring": (*curled, 0.0),
            "pinky": (*curled, 4.0),
        }
        thumb_mode = "across_palm"
    elif sign == "S":
        fingers = {
            "index": (88.0, 98.0, 62.0, 0.0),
            "middle": (88.0, 98.0, 62.0, 0.0),
            "ring": (88.0, 98.0, 62.0, 0.0),
            "pinky": (88.0, 98.0, 62.0, 2.0),
        }
        thumb_mode = "front_fist_s"
    elif sign == "T":
        fingers = {
            "index": (92.0, 82.0, 48.0, -3.0),
            "middle": (*curled, 2.0),
            "ring": (*curled, 2.0),
            "pinky": (*curled, 4.0),
        }
        thumb_mode = "between_index_middle"
    elif sign == "U":
        fingers = {
            "index": (*straight, 2.5),
            "middle": (*straight, -2.0),
            "ring": (*curled, 0.0),
            "pinky": (*curled, 4.0),
        }
        thumb_mode = "across_palm"
    elif sign == "V":
        spread = float(rng.uniform(13.0, 21.0))
        fingers = {
            "index": (*straight, spread),
            "middle": (*straight, -spread * 0.9),
            "ring": (*curled, 0.0),
            "pinky": (*curled, 4.0),
        }
        thumb_mode = "across_palm" if rng.random() < 0.6 else "front_fist_s"
    elif sign == "W":
        fingers = {
            "index": (*straight, 16.0),
            "middle": (*straight, 0.0),
            "ring": (*straight, -15.0),
            "pinky": (84.0, 90.0, 55.0, -6.0),
        }
        thumb_mode = "touch_pinky"
    elif sign == "X":
        fingers["index"] = (24.0, 82.0, 74.0, 0.0)
        thumb_mode = "across_palm"
    elif sign == "Y":
        fingers["pinky"] = (*straight, -22.0)
        thumb_mode = "y_outward"
    elif sign == "Z":
        fingers["index"] = (12.0, 8.0, 6.0, 4.0)
        thumb_mode = "across_palm"
        hand_rot = _rot_z(float(rng.uniform(35.0, 55.0))) @ _rot_y(float(rng.uniform(10.0, 30.0)))
    elif sign == "HELLO":
        fingers = {
            "index": (*straight, 14.0),
            "middle": (*straight, 3.0),
            "ring": (*straight, -9.0),
            "pinky": (*straight, -22.0),
        }
        thumb_mode = "spread_outward"
    elif sign == "YES":
        thumb_mode = "side_upright"
        hand_rot = _rot_z(72.0) @ _rot_y(25.0)
    elif sign == "NO":
        pinch_ext = (38.0, 18.0, 12.0)
        fingers = {
            "index": (*pinch_ext, 4.0),
            "middle": (*pinch_ext, -2.0),
            "ring": (*curled, 0.0),
            "pinky": (*curled, 4.0),
        }
        thumb_mode = "pinch_no"
    elif sign == "I_LOVE_YOU":
        fingers = {
            "index": (*straight, 10.0),
            "middle": (*curled, 0.0),
            "ring": (*curled, 0.0),
            "pinky": (*straight, -20.0),
        }
        thumb_mode = "spread_outward"
    elif sign == "SPEAK":
        fingers = {
            "index": (*straight, 10.0),
            "middle": (*straight, -10.0),
            "ring": (*curled, 2.0),
            "pinky": (*curled, 4.0),
        }
        thumb_mode = "spread_outward"

    def jitter_spec(spec: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        return tuple(float(v + rng.normal(0.0, 4.5)) for v in spec)  # type: ignore[return-value]

    idx_pts = _build_finger_chain(idx_mcp, idx_len, *jitter_spec(fingers["index"]))
    mid_pts = _build_finger_chain(mid_mcp, mid_len, *jitter_spec(fingers["middle"]))
    rng_pts = _build_finger_chain(rng_mcp, rng_len, *jitter_spec(fingers["ring"]))
    pnk_pts = _build_finger_chain(pnk_mcp, pnk_len, *jitter_spec(fingers["pinky"]))

    if thumb_mode == "side_upright":
        t_mcp = cmc + np.array([-0.10, -0.14, -0.02], dtype=np.float32)
        t_ip = t_mcp + np.array([-0.04, -0.14, -0.01], dtype=np.float32)
        t_tip = t_ip + np.array([-0.01, -0.13, -0.01], dtype=np.float32)
    elif thumb_mode == "front_fist_s":
        t_mcp = cmc + np.array([0.07, -0.14, -0.08], dtype=np.float32)
        t_ip = t_mcp + np.array([0.13, -0.04, -0.07], dtype=np.float32)
        t_tip = t_ip + np.array([0.11, 0.01, -0.02], dtype=np.float32)
    elif thumb_mode == "across_palm":
        t_mcp = cmc + np.array([0.05, -0.12, -0.06], dtype=np.float32)
        t_ip = t_mcp + np.array([0.11, -0.07, -0.05], dtype=np.float32)
        t_tip = t_ip + np.array([0.10, -0.02, -0.02], dtype=np.float32)
    elif thumb_mode == "tucked_under":
        t_mcp = cmc + np.array([0.06, -0.09, -0.03], dtype=np.float32)
        t_ip = t_mcp + np.array([0.12, -0.03, -0.02], dtype=np.float32)
        t_tip = t_ip + np.array([0.10, 0.02, -0.01], dtype=np.float32)
    elif thumb_mode == "tucked_under_mn":
        t_mcp = cmc + np.array([0.08, -0.10, -0.02], dtype=np.float32)
        t_ip = t_mcp + np.array([0.14, -0.04, -0.01], dtype=np.float32)
        t_tip = t_ip + np.array([0.12, 0.02, 0.00], dtype=np.float32)
    elif thumb_mode == "c_open":
        t_mcp = cmc + np.array([-0.12, -0.10, -0.08], dtype=np.float32)
        t_ip = t_mcp + np.array([-0.08, -0.08, -0.10], dtype=np.float32)
        t_tip = t_ip + np.array([0.02, -0.08, -0.09], dtype=np.float32)
    elif thumb_mode == "g_parallel":
        t_mcp = cmc + np.array([-0.04, -0.16, -0.04], dtype=np.float32)
        t_ip = t_mcp + np.array([0.00, -0.15, -0.03], dtype=np.float32)
        t_tip = t_ip + np.array([0.02, -0.14, -0.02], dtype=np.float32)
    elif thumb_mode == "l_extended":
        t_mcp = cmc + np.array([-0.14, -0.05, -0.02], dtype=np.float32)
        t_ip = t_mcp + np.array([-0.15, 0.00, -0.01], dtype=np.float32)
        t_tip = t_ip + np.array([-0.14, 0.01, 0.00], dtype=np.float32)
    elif thumb_mode in ("spread_outward", "y_outward"):
        t_mcp = cmc + np.array([-0.14, -0.09, -0.02], dtype=np.float32)
        t_ip = t_mcp + np.array([-0.13, -0.07, -0.02], dtype=np.float32)
        t_tip = t_ip + np.array([-0.11, -0.06, -0.01], dtype=np.float32)
    elif thumb_mode == "between_index_middle":
        t_mcp = cmc + np.array([0.03, -0.15, -0.06], dtype=np.float32)
        t_ip = t_mcp + np.array([0.07, -0.14, -0.06], dtype=np.float32)
        t_tip = t_ip + np.array([0.06, -0.11, -0.05], dtype=np.float32)
    elif thumb_mode == "touch_index":
        target = idx_pts[-1] + np.array([0.01, 0.01, 0.00], dtype=np.float32)
        t_mcp = cmc + (target - cmc) * 0.36 + np.array([-0.04, 0.02, -0.04], dtype=np.float32)
        t_ip = cmc + (target - cmc) * 0.72 + np.array([-0.02, 0.01, -0.03], dtype=np.float32)
        t_tip = target.copy()
    elif thumb_mode == "touch_middle":
        target = (mid_pts[-1] + rng_pts[-1]) * 0.5
        t_mcp = cmc + (target - cmc) * 0.35 + np.array([-0.03, 0.02, -0.05], dtype=np.float32)
        t_ip = cmc + (target - cmc) * 0.72 + np.array([-0.01, 0.01, -0.04], dtype=np.float32)
        t_tip = target.copy()
    elif thumb_mode == "touch_pinky":
        target = pnk_pts[-1]
        t_mcp = cmc + (target - cmc) * 0.35 + np.array([0.00, 0.02, -0.06], dtype=np.float32)
        t_ip = cmc + (target - cmc) * 0.72 + np.array([0.00, 0.01, -0.04], dtype=np.float32)
        t_tip = target.copy()
    elif thumb_mode == "o_pinch":
        target = (idx_pts[-1] + mid_pts[-1]) * 0.5
        t_mcp = cmc + np.array([-0.08, -0.10, -0.08], dtype=np.float32)
        t_ip = cmc + np.array([-0.02, -0.16, -0.14], dtype=np.float32)
        t_tip = target.copy()
    elif thumb_mode == "pinch_no":
        target = (idx_pts[-1] + mid_pts[-1]) * 0.5 + np.array([0.0, 0.02, 0.0], dtype=np.float32)
        t_mcp = cmc + (target - cmc) * 0.35 + np.array([-0.02, 0.01, -0.04], dtype=np.float32)
        t_ip = cmc + (target - cmc) * 0.70 + np.array([-0.01, 0.01, -0.03], dtype=np.float32)
        t_tip = target.copy()
    else:
        t_mcp = cmc + np.array([-0.08, -0.12, -0.03], dtype=np.float32)
        t_ip = t_mcp + np.array([-0.05, -0.10, -0.02], dtype=np.float32)
        t_tip = t_ip + np.array([-0.03, -0.09, -0.01], dtype=np.float32)

    all_pts = np.vstack([
        wrist,
        cmc, t_mcp, t_ip, t_tip,
        *idx_pts,
        *mid_pts,
        *rng_pts,
        *pnk_pts,
    ]).astype(np.float32)

    view_rot = (
        _rot_x(float(rng.normal(0.0, 9.0)))
        @ _rot_y(float(rng.normal(0.0, 12.0)))
        @ _rot_z(float(rng.normal(0.0, 7.5)))
        @ hand_rot
    )
    all_pts = all_pts @ view_rot.T
    all_pts[:, 2] *= float(rng.uniform(0.45, 1.85))

    mirror = force_mirror if force_mirror is not None else (rng.random() < 0.5)
    if mirror:
        all_pts[:, 0] *= -1.0

    all_pts += rng.normal(0.0, 0.012, size=all_pts.shape).astype(np.float32)
    return all_pts


def _pose_dual_skeleton(sign: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a realistic pair of 21x3 hands for any of the 8 double-hand gestures."""
    if sign == "BOOK":
        h1 = _pose_hand_skeleton("B", rng, force_mirror=True) @ _rot_y(-22.0).T
        h2 = _pose_hand_skeleton("B", rng, force_mirror=False) @ _rot_y(22.0).T
        h1 += np.array([-0.38 + rng.normal(0, 0.04), rng.normal(0, 0.04), 0.0], dtype=np.float32)
        h2 += np.array([0.38 + rng.normal(0, 0.04), rng.normal(0, 0.04), 0.0], dtype=np.float32)
    elif sign == "HELP":
        palm = _pose_hand_skeleton("B", rng, force_mirror=False) @ (_rot_z(78.0) @ _rot_x(55.0)).T
        fist = _pose_hand_skeleton("YES", rng, force_mirror=False)
        if rng.random() < 0.5:
            h1 = palm + np.array([-0.22, 0.34, 0.0], dtype=np.float32)
            h2 = fist + np.array([0.08, -0.08, -0.05], dtype=np.float32)
        else:
            h1 = fist + np.array([-0.08, -0.08, -0.05], dtype=np.float32)
            h2 = palm + np.array([0.22, 0.34, 0.0], dtype=np.float32)
    elif sign == "LOVE":
        h1 = _pose_hand_skeleton("I_LOVE_YOU", rng, force_mirror=True)
        h2 = _pose_hand_skeleton("I_LOVE_YOU", rng, force_mirror=False)
        gap = float(rng.uniform(0.45, 0.72))
        h1 += np.array([-gap, rng.normal(0, 0.05), 0.0], dtype=np.float32)
        h2 += np.array([gap, rng.normal(0, 0.05), 0.0], dtype=np.float32)
    elif sign == "MEET":
        h1 = _pose_hand_skeleton("D", rng, force_mirror=True) @ _rot_y(32.0).T
        h2 = _pose_hand_skeleton("D", rng, force_mirror=False) @ _rot_y(-32.0).T
        gap = float(rng.uniform(0.24, 0.44))
        h1 += np.array([-gap, rng.normal(0, 0.04), 0.0], dtype=np.float32)
        h2 += np.array([gap, rng.normal(0, 0.04), 0.0], dtype=np.float32)
    elif sign == "MORE":
        h1 = _pose_hand_skeleton("O", rng, force_mirror=True) @ _rot_y(55.0).T
        h2 = _pose_hand_skeleton("O", rng, force_mirror=False) @ _rot_y(-55.0).T
        gap = float(rng.uniform(0.30, 0.48))
        h1 += np.array([-gap, rng.normal(0, 0.04), 0.0], dtype=np.float32)
        h2 += np.array([gap, rng.normal(0, 0.04), 0.0], dtype=np.float32)
    elif sign == "PLAY":
        h1 = _pose_hand_skeleton("Y", rng, force_mirror=True)
        h2 = _pose_hand_skeleton("Y", rng, force_mirror=False)
        gap = float(rng.uniform(0.46, 0.78))
        h1 += np.array([-gap, rng.normal(0, 0.05), 0.0], dtype=np.float32)
        h2 += np.array([gap, rng.normal(0, 0.05), 0.0], dtype=np.float32)
    elif sign == "STOP":
        base = _pose_hand_skeleton("B", rng, force_mirror=False) @ (_rot_z(82.0) @ _rot_x(45.0)).T
        blade = _pose_hand_skeleton("B", rng, force_mirror=True) @ _rot_y(-65.0).T
        if rng.random() < 0.5:
            h1 = base + np.array([-0.15, 0.30, 0.0], dtype=np.float32)
            h2 = blade + np.array([0.15, -0.10, -0.04], dtype=np.float32)
        else:
            h1 = blade + np.array([-0.15, -0.10, -0.04], dtype=np.float32)
            h2 = base + np.array([0.15, 0.30, 0.0], dtype=np.float32)
    elif sign == "WORK":
        fist_a = _pose_hand_skeleton("S", rng, force_mirror=True) @ (_rot_z(-35.0) @ _rot_x(35.0)).T
        fist_b = _pose_hand_skeleton("S", rng, force_mirror=False) @ (_rot_z(35.0) @ _rot_x(35.0)).T
        if rng.random() < 0.5:
            h1 = fist_a + np.array([-0.12, -0.24, -0.03], dtype=np.float32)
            h2 = fist_b + np.array([0.12, 0.24, 0.03], dtype=np.float32)
        else:
            h1 = fist_a + np.array([-0.12, 0.24, 0.03], dtype=np.float32)
            h2 = fist_b + np.array([0.12, -0.24, -0.03], dtype=np.float32)
    else:
        raise ValueError(f"Unknown double-hand sign: {sign}")

    return h1, h2


def generate_base_dataset(
    samples_per_class: int = 240,
    output_path: Path = DATASET_PATH,
    dual_output_path: Path = DUAL_DATASET_PATH,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate both single-hand (31 classes) and double-hand (8 classes) CSV datasets."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    single_rows: list[list[Any]] = []
    for sign in SIGN_CLASSES:
        for _ in range(samples_per_class):
            raw_pts = _pose_hand_skeleton(sign, rng)
            norm_63 = normalize_landmarks(raw_pts)
            single_rows.append([sign, *norm_63.tolist()])

    df_single = pd.DataFrame(single_rows, columns=CSV_COLUMNS)
    df_single.to_csv(output_path, index=False)
    print(f"[Dataset] Generated {len(df_single)} single-hand samples across {len(SIGN_CLASSES)} signs -> {output_path}")

    dual_rows: list[list[Any]] = []
    for sign in DUAL_SIGN_CLASSES:
        for _ in range(samples_per_class):
            h1, h2 = _pose_dual_skeleton(sign, rng)
            norm_126 = normalize_dual_landmarks(h1, h2)
            dual_rows.append([sign, *norm_126.tolist()])

    df_dual = pd.DataFrame(dual_rows, columns=DUAL_CSV_COLUMNS)
    df_dual.to_csv(dual_output_path, index=False)
    print(f"[Dataset] Generated {len(df_dual)} double-hand samples across {len(DUAL_SIGN_CLASSES)} signs -> {dual_output_path}")
    return df_single, df_dual


def append_samples_to_csv(
    rows: list[list[Any]],
    output_path: Path = DATASET_PATH,
    columns: list[str] = CSV_COLUMNS,
) -> None:
    """Append collected hand-landmark samples to a dataset CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=columns)
    write_header = not output_path.exists()
    df.to_csv(output_path, mode="a", header=write_header, index=False)


def print_dataset_stats() -> None:
    """Print class distributions for single- and double-hand CSV datasets."""
    for title, path in (("Single-Hand", DATASET_PATH), ("Double-Hand", DUAL_DATASET_PATH)):
        if not path.exists():
            print(f"{title} dataset not found at {path}.")
            continue
        df = pd.read_csv(path)
        print(f"\n{title} Dataset: {path} | Total samples: {len(df)}")
        print(df["label"].value_counts().sort_index().to_string())


def collect_from_webcam(samples_per_sign: int = 100) -> None:
    """Interactive OpenCV webcam utility to capture single- or double-hand landmarks."""
    print("\n=== SignVoice AI — Webcam Landmark Collector ===")
    all_labels = SIGN_CLASSES + DUAL_SIGN_CLASSES
    print("Available classes:")
    for idx, name in enumerate(all_labels, start=1):
        cat = ALL_SIGN_DEFINITIONS[name]["category"]
        print(f"  {idx:2d}. {name:12s} ({cat})")

    choice = input("\nEnter sign label or number (e.g. HELP or 32): ").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(all_labels):
        label = all_labels[int(choice) - 1]
    else:
        label = choice.upper().replace(" ", "_")

    if not label:
        print("No label entered. Exiting.")
        return

    is_dual = label in DUAL_SIGN_CLASSES
    required_hands = 2 if is_dual else 1

    detector = HandLandmarkDetector(max_num_hands=2, static_image_mode=False)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Unable to open webcam (device 0).")
        detector.close()
        return

    collected: list[list[Any]] = []
    recording = False
    print(f"\nTarget Sign: {label} ({'Double-Hand' if is_dual else 'Single-Hand'}) — {samples_per_sign} samples")
    print("Controls: Press [SPACE] to start/pause recording, [Q] to save & quit.")

    try:
        while len(collected) < samples_per_sign:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            hands = detector.detect_all(frame)

            h, w, _ = frame.shape
            for lms in hands:
                for i, j in HAND_CONNECTIONS:
                    p1 = (int(lms[i][0] * w), int(lms[i][1] * h))
                    p2 = (int(lms[j][0] * w), int(lms[j][1] * h))
                    cv2.line(frame, p1, p2, (235, 99, 37), 2)
                for pt in lms:
                    cv2.circle(frame, (int(pt[0] * w), int(pt[1] * h)), 4, (237, 58, 124), -1)

            if recording and len(hands) >= required_hands:
                if is_dual:
                    norm_126 = normalize_dual_landmarks(hands[0], hands[1])
                    collected.append([label, *norm_126.tolist()])
                else:
                    norm_63 = normalize_landmarks(hands[0])
                    collected.append([label, *norm_63.tolist()])

            status_txt = "RECORDING" if recording else "PAUSED (Press SPACE)"
            cv2.putText(
                frame,
                f"{label} ({len(hands)}H) | {len(collected)}/{samples_per_sign} | {status_txt}",
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 220, 120) if recording else (255, 255, 255),
                2,
            )
            cv2.imshow("SignVoice AI - Data Collector", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                recording = not recording
            elif key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()

    if collected:
        target_path = DUAL_DATASET_PATH if is_dual else DATASET_PATH
        target_cols = DUAL_CSV_COLUMNS if is_dual else CSV_COLUMNS
        append_samples_to_csv(collected, output_path=target_path, columns=target_cols)
        print(f"Saved {len(collected)} samples for '{label}' to {target_path}")
    else:
        print("No samples captured.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect or generate sign-language landmark datasets.")
    parser.add_argument(
        "--generate-base",
        action="store_true",
        help="Generate both single-hand (31-class) and double-hand (8-class) datasets.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=240,
        help="Samples per class when using --generate-base, or target webcam frames.",
    )
    parser.add_argument("--stats", action="store_true", help="Display dataset class distributions.")
    args = parser.parse_args()

    if args.generate_base:
        generate_base_dataset(samples_per_class=args.samples)
    elif args.stats:
        print_dataset_stats()
    else:
        collect_from_webcam(samples_per_sign=args.samples)
