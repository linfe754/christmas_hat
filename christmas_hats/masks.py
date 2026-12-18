import cv2
import numpy as np

from .detection import Face


def protection_mask(shape: tuple[int, int], face: Face,
                    landmarks: np.ndarray | None = None) -> np.ndarray:
    height, width = shape
    x, y, w, h = face.box
    x0, y0 = x-0.3*w, y-0.5*h
    x1, y1 = x+1.3*w, y+1.3*h
    if landmarks is not None:
        x0 = min(x0, landmarks[:, 0].min()-0.2*w)
        x1 = max(x1, landmarks[:, 0].max()+0.2*w)
        y0 = min(y0, landmarks[:, 1].min()-0.15*h)
        y1 = max(y1, landmarks[:, 1].max()+0.15*h)
    if face.keypoints:
        points = np.asarray(face.keypoints)
        x0 = min(x0, points[:, 0].min()-0.15*w)
        x1 = max(x1, points[:, 0].max()+0.15*w)
    x0, y0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
    x1, y1 = min(width, int(np.ceil(x1))), min(height, int(np.ceil(y1)))
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def add_protection(mask: np.ndarray, polygon: list[tuple[int, int]]) -> np.ndarray:
    if len(polygon) < 3:
        raise ValueError('A protection polygon needs at least three points.')
    extra = np.zeros(mask.shape, dtype=np.uint8)
    cv2.fillPoly(extra, [np.asarray(polygon, dtype=np.int32)], 1)
    return mask | extra.astype(bool)


def overlay_protection(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    preview = rgb.copy()
    preview[mask] = np.rint(rgb[mask] * 0.65 + np.array([255, 40, 130]) * 0.35).astype(np.uint8)
    return preview

def landmark_protection_mask(shape, face, landmarks, extra_polygons=()):
    if landmarks is None or len(landmarks) < 3:
        return protection_mask(shape, face)
    mask = np.zeros(shape, dtype=np.uint8)
    points = np.rint(landmarks).astype(np.int32)
    cv2.fillConvexPoly(mask, cv2.convexHull(points), 1)
    for polygon in extra_polygons:
        cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], 1)
    margin = max(3, round(face.box[2]*0.015))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*margin+1, 2*margin+1))
    return cv2.dilate(mask, kernel).astype(bool)

def reduce_upper_safety_margin(mask, core, amount, ceiling):
    if mask.shape != core.shape or amount < 0:
        raise ValueError('Mask shapes must match and the reduction must be nonnegative.')
    result = mask.copy()
    for x in range(mask.shape[1]):
        old_rows = np.where(mask[:,x])[0]
        core_rows = np.where(core[:,x])[0]
        if not len(old_rows) or not len(core_rows):
            continue
        old_top, core_top = int(old_rows[0]), int(core_rows[0])
        if core_top > ceiling:
            continue
        new_top = min(old_top+amount, max(old_top,core_top-1))
        result[old_top:new_top,x] = False
    return result | core
