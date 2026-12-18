import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .detection import detect_faces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('image', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    before = hashlib.sha256(args.image.read_bytes()).hexdigest()
    with Image.open(args.image) as source:
        original = source.convert('RGB')
    faces = detect_faces(np.array(original), root / 'models/blaze_face_short_range.tflite')
    preview = original.copy()
    draw = ImageDraw.Draw(preview)
    for number, face in enumerate(faces, 1):
        x, y, w, h = face.box
        draw.rectangle((x, y, x+w, y+h), outline='#00ff65', width=3)
        draw.rectangle((x, max(0, y-29), x+95, max(0, y-29)+28), fill='black')
        draw.text((x+4, max(0, y-29)+3), f'{number}: {face.score:.2f}', fill='white', font_size=19)
        for px, py in face.keypoints:
            draw.ellipse((px-2, py-2, px+2, py+2), fill='#00ffff')
    output = root / 'outputs'
    output.mkdir(exist_ok=True)
    preview.save(output / 'detection_preview.png')
    report = {'source': args.image.name, 'source_sha256': before,
              'dimensions': list(original.size), 'face_count': len(faces),
              'faces': [asdict(f) for f in faces]}
    (output / 'detections.json').write_text(json.dumps(report, indent=2))
    assert hashlib.sha256(args.image.read_bytes()).hexdigest() == before
    print(f'Detected {len(faces)} faces. Original file unchanged.')
    print(output / 'detection_preview.png')


if __name__ == '__main__':
    main()
