from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class HatStyle:
    label: str
    filename: str
    brim_anchor: tuple[float, float] | None = None
    width_factor: float = 1.0


STYLES = {
    'photo_plush_right': HatStyle('Plush red - right droop', 'plush_right.png', (0.4,0.95)),
    'photo_plush': HatStyle('Plush red - narrow fur cuff', 'plush_fitted.png', (0.6,0.95)),
    'photo_soft': HatStyle('Soft plush - left droop', 'soft_plush_fitted.png', (0.52,0.98)),
    'photo_soft_right': HatStyle('Soft plush - right droop', 'soft_plush_right.png', (0.48,0.98)),
    'photo_velvet': HatStyle('Textured velvet - soft fur', 'velvet_photo_fitted.png', (0.65,0.82)),
    'classic': HatStyle('Classic fluffy red', 'santa_hat_fitted.png'),
    'soft_red': HatStyle('Soft red - left droop', 'knit.png', (0.57, 0.51), 1.0),
    'holly': HatStyle('Red with holly and berries', 'holly.png', (0.50, 0.95), 1.0),
    'velvet': HatStyle('Dark red velvet', 'velvet.png', (0.45, 0.92), 1.0),
    'long_tail': HatStyle('Long red tail', 'long_tail.png', (0.34, 0.59), 1.1),
}


def load_asset(root: Path, style_id: str) -> Image.Image:
    if style_id not in STYLES:
        raise ValueError('Unknown hat style.')
    with Image.open(root / 'assets' / STYLES[style_id].filename) as source:
        image = source.convert('RGBA')
    bounds = image.getbbox()
    if bounds is None:
        raise ValueError('Hat asset is fully transparent.')
    return image.crop(bounds)
