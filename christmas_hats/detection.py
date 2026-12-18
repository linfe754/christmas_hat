from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision


@dataclass(frozen=True)
class Face:
    box: tuple[int, int, int, int]
    score: float
    keypoints: tuple[tuple[float, float], ...]


def suppress_duplicates(faces: list[Face]) -> list[Face]:
    if not faces:
        return []
    indices = cv2.dnn.NMSBoxes(
        [list(f.box) for f in faces], [f.score for f in faces], 0.0, 0.3
    )
    return sorted((faces[int(i)] for i in np.asarray(indices).flatten()),
                  key=lambda f: f.box[0] + f.box[2] / 2)


def detect_faces(rgb: np.ndarray, model: Path) -> list[Face]:
    height, width = rgb.shape[:2]
    regions = [(0, 0, width, height)]
    for fraction in (0.65, 0.4):
        side = round(min(width, height) * fraction)
        xs = np.linspace(0, width - side, max(2, int(np.ceil(width / (side * 0.6))))).astype(int)
        ys = np.linspace(0, height - side, max(2, int(np.ceil(height / (side * 0.6))))).astype(int)
        regions.extend((int(x), int(y), side, side) for y in ys for x in xs)
    options = vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        min_detection_confidence=0.65,
    )
    faces = []
    with vision.FaceDetector.create_from_options(options) as detector:
        for x, y, w, h in regions:
            crop = np.ascontiguousarray(rgb[y:y+h, x:x+w])
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
            for detection in result.detections:
                b = detection.bounding_box
                x0, y0 = max(0, x+b.origin_x), max(0, y+b.origin_y)
                x1 = min(width, x+b.origin_x+b.width)
                y1 = min(height, y+b.origin_y+b.height)
                if x1 <= x0 or y1 <= y0:
                    continue
                points = tuple((x+p.x*w, y+p.y*h) for p in detection.keypoints)
                faces.append(Face((x0, y0, x1-x0, y1-y0),
                                  detection.categories[0].score, points))
    return suppress_duplicates(faces)
