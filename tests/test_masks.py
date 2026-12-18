import numpy as np

from christmas_hats.detection import Face
from christmas_hats.masks import add_protection, overlay_protection, protection_mask


def test_edge_clipping_and_landmarks_are_protected():
    face = Face((0, 10, 30, 30), 0.9, ((-5, 20), (25, 20)))
    points = np.array([[0, 8], [29, 40], [5, 25]])
    mask = protection_mask((60, 80), face, points)
    assert mask.dtype == bool
    assert mask.shape == (60, 80)
    assert all(mask[int(y), int(x)] for x, y in points)
    assert mask[20, 0]
    assert not mask[:, -1].any()


def test_manual_protection_can_only_add_pixels():
    mask = np.zeros((100, 100), dtype=bool)
    mask[5:20, 5:20] = True
    before = mask.copy()
    expanded = add_protection(mask, [(40, 40), (80, 40), (60, 80)])
    assert np.all(expanded[mask])
    assert expanded[50, 60]
    assert np.array_equal(mask, before)


def test_overlay_does_not_change_source_or_unprotected_pixels():
    rgb = np.random.default_rng(7).integers(0, 256, (50, 60, 3), dtype=np.uint8)
    before = rgb.copy()
    rgb.flags.writeable = False
    mask = np.zeros((50, 60), dtype=bool)
    mask[10:30, 10:30] = True
    preview = overlay_protection(rgb, mask)
    assert np.array_equal(rgb, before)
    assert np.array_equal(preview[~mask], rgb[~mask])
    assert np.any(preview[mask] != rgb[mask])

def test_refined_mask_protects_landmarks_and_manual_glasses_extension():
    from christmas_hats.masks import landmark_protection_mask
    face = Face((30, 30, 30, 30), .9, ())
    landmarks = np.array([[35, 35], [55, 35], [60, 55], [45, 65], [30, 55]])
    glasses = [(25, 40), (65, 40), (65, 48), (25, 48)]
    mask = landmark_protection_mask((100, 100), face, landmarks, [glasses])
    assert all(mask[int(y), int(x)] for x, y in landmarks)
    assert mask[44, 25] and mask[44, 65]
    assert not mask[20, 45]
    assert mask.sum() < protection_mask((100, 100), face, landmarks).sum()


def test_refined_mask_uses_conservative_fallback_without_landmarks():
    from christmas_hats.masks import landmark_protection_mask
    face = Face((10, 10, 20, 20), .9, ())
    assert np.array_equal(landmark_protection_mask((50, 50), face, None),
                          protection_mask((50, 50), face))

def test_upper_margin_reduction_keeps_face_core_and_lower_edges():
    from christmas_hats.masks import reduce_upper_safety_margin
    mask=np.zeros((60,60),dtype=bool);mask[7:53,7:53]=True
    core=np.zeros_like(mask);core[10:50,10:50]=True
    result=reduce_upper_safety_margin(mask,core,2,ceiling=20)
    assert np.all(result[core])
    assert not result[7:9,10:50].any()
    assert np.all(result[9,10:50])
    assert np.array_equal(result[20:],mask[20:])
    assert not np.any(result & ~mask)
