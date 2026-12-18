from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def make_hat(path: Path):
    width, height = 600, 520
    rng = np.random.default_rng(42)
    cloth = Image.new('L', (width, height))
    draw = ImageDraw.Draw(cloth)
    draw.polygon([(65, 425), (83, 335), (118, 245), (170, 145), (240, 68),
                  (298, 40), (359, 55), (403, 108), (444, 183), (477, 222),
                  (456, 255), (415, 224), (367, 159), (343, 157), (360, 242),
                  (401, 330), (454, 427)], fill=255)
    alpha = np.array(cloth.filter(ImageFilter.GaussianBlur(1)))
    yy, xx = np.mgrid[:height, :width]
    noise = rng.normal(0, 3, (height, width))
    light = 0.74 + 0.22*np.exp(-((xx-210)/145)**2)
    folds = 13*np.sin(xx/23+yy/85)*np.clip(yy/height, 0, 1)
    red = np.clip(220*light+folds+noise, 0, 255)
    rgba = np.stack((red, np.clip(26*light+noise, 0, 255),
                     np.clip(39*light+noise, 0, 255), alpha), axis=-1).astype(np.uint8)
    hat = Image.fromarray(rgba.copy())
    fur = Image.new('RGBA', (width, height))
    draw = ImageDraw.Draw(fur)
    draw.rounded_rectangle((42, 396, 477, 479), radius=31, fill=(224, 220, 210, 255))
    draw.ellipse((433, 209, 513, 292), fill=(232, 229, 219, 255))
    fur_alpha = np.array(fur)[:, :, 3]
    texture = rng.normal(0, 6, (height, width))
    shade = 16*np.clip((yy-435)/45, -1, 1)
    for channel, base in enumerate((243, 240, 230)):
        rgba[:, :, channel] = np.clip(base+texture-shade, 0, 255)
    rgba[:, :, 3] = fur_alpha
    fur = Image.fromarray(rgba)
    draw = ImageDraw.Draw(fur)
    for _ in range(7000):
        x, y = int(rng.integers(width)), int(rng.integers(height))
        if fur_alpha[y, x]:
            c = int(rng.integers(220, 256))
            draw.line((x, y, x+int(rng.integers(-2, 3)), y-2), fill=(c, c, max(0, c-7), 255))
    hat = Image.alpha_composite(hat, fur)
    hat = hat.crop(hat.getbbox())
    hat.save(path)


if __name__ == '__main__':
    make_hat(Path(__file__).resolve().parents[1] / 'assets/christmas_hat.png')
