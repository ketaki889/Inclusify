
import numpy as np

def normalize_landmarks(features):
    landmarks = np.array(
        features, dtype=np.float32
    ).reshape(21, 3)

    # Make wrist the reference point
    landmarks = landmarks - landmarks[0]

    # Normalize hand size
    scale = np.max(
        np.linalg.norm(landmarks, axis=1)
    )

    if scale > 0:
        landmarks = landmarks / scale

    return landmarks.flatten()
