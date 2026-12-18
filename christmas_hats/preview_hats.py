import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from .detection import Face
from .placement import accessory_layer, automatic_placement, authorize_layer, fit_placement
from .compositing import composite
from .validation import export_png


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / 'outputs'
    detections = json.loads((output / 'detections.json').read_text())
    metadata = json.loads((output / 'protection_report.json').read_text())
    source = root / 'raw' / detections['source']
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != detections['source_sha256'] or digest != metadata['source_sha256']:
        raise ValueError('Source differs from the reviewed detection/mask reports.')
    with Image.open(source) as image:
        original = np.array(image.convert('RGB'))
    original.flags.writeable = False
    protection = np.array(Image.open(output / 'protection_mask.png')) > 0
    asset_path = root / 'assets/santa_hat_fitted.png'
    if not asset_path.exists():
        raise FileNotFoundError('Photographic hat asset is missing.')
    layers, placements, fitting = [], [], []
    authorized = np.zeros(original.shape[:2], dtype=bool)
    with Image.open(asset_path) as asset:
        for index, (data, detail) in enumerate(zip(detections['faces'], metadata['faces']), 1):
            face = Face(tuple(data['box']), data['score'], tuple(map(tuple, data['keypoints'])))
            mask = np.array(Image.open(output / f'protection_{index:02}.png')) > 0
            placement = automatic_placement(face, mask, detail['eye_line_degrees'] or 0)
            placement, fits = fit_placement(asset, placement, protection)
            fitting.append(fits)
            layer = accessory_layer(asset, placement, original.shape[:2])
            safe, allowed = authorize_layer(layer, protection)
            layers.append(safe)
            authorized |= allowed
            placements.append(asdict(placement))
    edited = composite(original, layers, authorized, protection)
    count = sum(bool(np.any(layer[:, :, 3])) for layer in layers)
    report = export_png(output / 'hats_preview.png', original, edited, protection,
                        authorized, len(detections['faces']), count)
    Image.fromarray(authorized.astype(np.uint8)*255).save(output / 'authorized_regions.png')
    (output / 'placements.json').write_text(json.dumps(placements, indent=2))
    report['unclipped_accessories'] = sum(fitting)
    report['asset'] = asset_path.name
    (output / 'qa_report.json').write_text(json.dumps(report, indent=2))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
