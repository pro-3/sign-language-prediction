from __future__ import annotations

from typing import List, Optional

import numpy as np


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Normalize landmarks by translating wrist to origin and scaling by max distance."""
    if landmarks.size == 0:
        return landmarks

    wrist = landmarks[0].copy()
    shifted = landmarks - wrist
    max_dist = np.linalg.norm(shifted, axis=1).max()
    if max_dist > 0:
        shifted = shifted / max_dist
    return shifted


def hand_landmarks_to_feature_vector(hand_landmarks) -> Optional[np.ndarray]:
    """Convert MediaPipe hand landmarks to a flattened normalized feature vector."""
    if hand_landmarks is None:
        return None

    coords: List[List[float]] = []
    for lm in hand_landmarks.landmark:
        coords.append([lm.x, lm.y, lm.z])

    arr = np.array(coords, dtype=np.float32)
    arr = normalize_landmarks(arr)
    return arr.flatten()
