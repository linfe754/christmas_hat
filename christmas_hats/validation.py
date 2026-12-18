from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


def validate(original: np.ndarray, output: np.ndarray, protection: np.ndarray,
             authorized: np.ndarray, face_count: int, accessory_count: int) -> dict:
    if protection.shape != original.shape[:2] or authorized.shape != original.shape[:2]:
        raise ValueError('Mask dimensions differ from the original.')
    if protection.dtype != bool or authorized.dtype != bool:
        raise ValueError('Validation masks must be boolean.')
    dimensions_ok = original.shape == output.shape
    dtype_ok = original.dtype == output.dtype == np.uint8
    overlap = int(np.count_nonzero(protection & authorized))
    facial = unauthorized = None
    if dimensions_ok and dtype_ok:
        changed = np.any(original != output, axis=2)
        facial = int(np.count_nonzero(changed & protection))
        unauthorized = int(np.count_nonzero(changed & ~authorized))
    passed = dimensions_ok and dtype_ok and facial == 0 and unauthorized == 0 and overlap == 0
    return {'detected_faces': face_count, 'accessories_added': accessory_count,
            'modified_facial_pixels': facial, 'unauthorised_modified_pixels': unauthorized,
            'placement_protection_overlap_pixels': overlap, 'dimensions_identical': dimensions_ok,
            'status': 'PASS' if passed else 'FAIL'}


def export_png(path: Path, original: np.ndarray, output: np.ndarray,
               protection: np.ndarray, authorized: np.ndarray,
               face_count: int, accessory_count: int) -> dict:
    report = validate(original, output, protection, authorized, face_count, accessory_count)
    if report['status'] != 'PASS':
        raise ValueError(f'Export blocked: {report}')
    buffer = BytesIO()
    Image.fromarray(output).save(buffer, format='PNG')
    buffer.seek(0)
    with Image.open(buffer) as image:
        if image.format != 'PNG':
            raise ValueError('Export blocked: invalid PNG.')
        reloaded = np.array(image)
    reload_report = validate(original, reloaded, protection, authorized, face_count, accessory_count)
    if reload_report['status'] != 'PASS' or not np.array_equal(reloaded, output):
        raise ValueError('Export blocked: PNG reload validation failed.')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.getvalue())
    report['png_reload_status'] = 'PASS'
    return report
