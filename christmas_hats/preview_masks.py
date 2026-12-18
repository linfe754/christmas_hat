import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .detection import Face
from .landmarks import locate_landmarks
from .masks import overlay_protection, protection_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('image', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / 'outputs'
    report = json.loads((output / 'detections.json').read_text())
    original_hash = hashlib.sha256(args.image.read_bytes()).hexdigest()
    if original_hash != report['source_sha256']:
        raise ValueError('Source image differs from the detection report. Run detection again.')
    faces = [Face(tuple(f['box']), f['score'], tuple(map(tuple, f['keypoints'])))
             for f in report['faces']]
    with Image.open(args.image) as image:
        rgb = np.array(image.convert('RGB'))
    meshes = locate_landmarks(rgb, faces, root / 'models/face_landmarker.task')
    masks = [protection_mask(rgb.shape[:2], face, mesh) for face, mesh in zip(faces, meshes)]
    union = np.logical_or.reduce(masks) if masks else np.zeros(rgb.shape[:2], dtype=bool)
    Image.fromarray(union.astype(np.uint8)*255).save(output / 'protection_mask.png')
    preview = Image.fromarray(overlay_protection(rgb, union))
    draw = ImageDraw.Draw(preview)
    details = []
    for number, (face, mesh, mask) in enumerate(zip(faces, meshes, masks), 1):
        Image.fromarray(mask.astype(np.uint8)*255).save(output / f'protection_{number:02}.png')
        ys, xs = np.where(mask)
        draw.rectangle((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())), outline='yellow', width=2)
        draw.text((int(xs.min())+4, int(ys.min())+4), str(number), fill='yellow', stroke_width=1, font_size=24)
        angle = None
        if mesh is not None:
            eye_line = mesh[263]-mesh[33]
            angle = float(np.degrees(np.arctan2(eye_line[1], eye_line[0])))
        details.append({'id': number, 'landmark_count': len(mesh) if mesh is not None else 0,
                        'eye_line_degrees': angle, 'protected_pixels': int(mask.sum()),
                        'landmarks': mesh.tolist() if mesh is not None else None})
    preview.save(output / 'protection_preview.png')
    reloaded = np.array(Image.open(output / 'protection_mask.png')) > 0
    assert np.array_equal(reloaded, union)
    assert hashlib.sha256(args.image.read_bytes()).hexdigest() == original_hash
    data = {'source_sha256': original_hash, 'dimensions': [rgb.shape[1], rgb.shape[0]],
            'face_count': len(faces), 'landmarked_faces': sum(m is not None for m in meshes),
            'mask_reload_pass': True, 'faces': details}
    (output / 'protection_report.json').write_text(json.dumps(data, indent=2))
    print(f'Protected {len(faces)} faces. Landmarks: {data["landmarked_faces"]}/{len(faces)}.')
    print('Binary mask PNG reload: PASS. Original file unchanged.')
    print(output / 'protection_preview.png')


if __name__ == '__main__':
    main()
