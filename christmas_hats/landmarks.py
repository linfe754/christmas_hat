from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from .detection import Face


def locate_landmarks(rgb: np.ndarray, faces: list[Face], model: Path):
    height, width = rgb.shape[:2]
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)), num_faces=5,
        min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
    )
    results = []
    with vision.FaceLandmarker.create_from_options(options) as detector:
        for face in faces:
            x, y, w, h = face.box
            x0, y0 = max(0, x-w//2), max(0, y-h//2)
            x1, y1 = min(width, x+w+w//2), min(height, y+h+h//2)
            crop = rgb[y0:y1, x0:x1]
            scale = max(1, 384 / min(crop.shape[:2]))
            crop = cv2.resize(crop, None, fx=scale, fy=scale)
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                               data=np.ascontiguousarray(crop)))
            candidates = [np.array([(x0+p.x*(x1-x0), y0+p.y*(y1-y0))
                                    for p in mesh]) for mesh in result.face_landmarks]
            nose = np.array(face.keypoints[2])
            candidates = [p for p in candidates if np.linalg.norm(p[1]-nose) < max(w, h)*0.5]
            results.append(min(candidates, key=lambda p: np.linalg.norm(p[1]-nose))
                           if candidates else None)
    return results
