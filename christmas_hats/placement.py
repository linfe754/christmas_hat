from dataclasses import dataclass

import numpy as np
from PIL import Image

from .detection import Face


@dataclass(frozen=True)
class Placement:
    center_x: float
    bottom_y: float
    width: int
    angle: float = 0


def automatic_placement(face: Face, mask: np.ndarray, angle: float = 0) -> Placement:
    ys, _ = np.where(mask)
    x, _, w, _ = face.box
    return Placement(x+w/2, float(ys.min()-2), round(w*1.5), -angle)


def accessory_layer(asset: Image.Image, placement: Placement,
                    shape: tuple[int, int], brim_anchor=None) -> np.ndarray:
    if placement.width < 1 or placement.width > max(shape)*4:
        raise ValueError('Accessory width is outside the supported range.')
    if not all(np.isfinite(v) for v in (placement.center_x, placement.bottom_y, placement.angle)):
        raise ValueError('Placement must contain finite numbers.')
    hat, anchor = transform_with_anchor(asset, placement.width, placement.angle, brim_anchor)
    canvas = Image.new('RGBA', (shape[1], shape[0]))
    canvas.alpha_composite(hat, (round(placement.center_x-anchor[0]),
                                 round(placement.bottom_y-anchor[1])))
    return np.array(canvas)


def authorize_layer(layer: np.ndarray, protection: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    allowed = (layer[:, :, 3] > 0) & ~protection
    safe = layer.copy()
    safe[:, :, 3][~allowed] = 0
    return safe, allowed

def fit_placement(asset: Image.Image, placement: Placement, protection: np.ndarray, brim_anchor=None):
    from dataclasses import replace

    options = []
    for scale in (1.0, 0.9, 0.8, 0.7, 0.6):
        for shift in (0, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4):
            for lift in (0, 0.1, 0.2, 0.3):
                cost = 6*(1-scale)**2 + 4*shift**2 + 8*lift**2
                options.append((cost, scale, shift, lift))
    height, width = protection.shape
    for _, scale, shift, lift in sorted(options):
        candidate = replace(placement, width=max(1, round(placement.width*scale)),
                            center_x=placement.center_x+shift*placement.width,
                            bottom_y=placement.bottom_y-lift*placement.width)
        hat, anchor = transform_with_anchor(asset, candidate.width, candidate.angle, brim_anchor)
        x, y = round(candidate.center_x-anchor[0]), round(candidate.bottom_y-anchor[1])
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x+hat.width), min(height, y+hat.height)
        if x1 <= x0 or y1 <= y0:
            continue
        alpha = np.array(hat.getchannel('A'))[y0-y:y1-y, x0-x:x1-x] > 0
        if np.any(alpha) and not np.any(alpha & protection[y0:y1, x0:x1]):
            return candidate, True
    return placement, False


def transform_asset(asset: Image.Image, width: int, angle: float) -> Image.Image:
    return transform_with_anchor(asset, width, angle)[0]


def transform_with_anchor(asset: Image.Image, width: int, angle: float,
                          brim_anchor=None):
    resized = asset.convert('RGBA').resize(
        (width, max(1, round(width*asset.height/asset.width))), Image.Resampling.LANCZOS)
    hat = resized.rotate(angle, Image.Resampling.BICUBIC, expand=True)
    bounds = hat.getbbox()
    if bounds is None:
        raise ValueError('Accessory asset is fully transparent.')
    cropped = hat.crop(bounds)
    if brim_anchor is None:
        return cropped, (cropped.width/2, cropped.height)
    px, py = brim_anchor[0]*resized.width, brim_anchor[1]*resized.height
    dx, dy = px-resized.width/2, py-resized.height/2
    radians = np.radians(angle)
    ax = np.cos(radians)*dx + np.sin(radians)*dy + hat.width/2 - bounds[0]
    ay = -np.sin(radians)*dx + np.cos(radians)*dy + hat.height/2 - bounds[1]
    return cropped, (ax, ay)
