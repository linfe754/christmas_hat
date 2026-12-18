import numpy as np
import pytest
from PIL import Image

from christmas_hats.assets import make_hat
from christmas_hats.compositing import composite
from christmas_hats.placement import authorize_layer
from christmas_hats.validation import export_png, validate


def scene():
    original = np.random.default_rng(21).integers(0, 256, (40, 60, 3), dtype=np.uint8)
    protection = np.zeros((40, 60), dtype=bool)
    protection[20:35, 15:45] = True
    layer = np.zeros((40, 60, 4), dtype=np.uint8)
    layer[5:25, 10:50] = [200, 10, 20, 160]
    safe, allowed = authorize_layer(layer, protection)
    return original, protection, safe, allowed


def test_compositing_preserves_protection_and_outside_region(tmp_path):
    original, protection, safe, allowed = scene()
    before = original.copy()
    original.flags.writeable = False
    edited = composite(original, [safe], allowed, protection)
    assert np.array_equal(original, before)
    assert np.array_equal(edited[protection], original[protection])
    assert np.array_equal(edited[~allowed], original[~allowed])
    assert np.any(edited[allowed] != original[allowed])
    path = tmp_path / 'result.png'
    report = export_png(path, original, edited, protection, allowed, 1, 1)
    assert report['status'] == report['png_reload_status'] == 'PASS'
    with Image.open(path) as png:
        assert png.format == 'PNG'
        assert validate(original, np.array(png), protection, allowed, 1, 1)['status'] == 'PASS'


@pytest.mark.parametrize('pixel', [(25, 20), (0, 0)])
def test_export_blocks_even_one_bad_pixel(tmp_path, pixel):
    original, protection, safe, allowed = scene()
    edited = composite(original, [safe], allowed, protection)
    edited[pixel] ^= 1
    path = tmp_path / 'blocked.png'
    with pytest.raises(ValueError, match='Export blocked'):
        export_png(path, original, edited, protection, allowed, 1, 1)
    assert not path.exists()


def test_overlap_and_dimension_mismatch_fail_validation():
    original, protection, safe, allowed = scene()
    assert validate(original, original[:-1], protection, allowed, 1, 1)['status'] == 'FAIL'
    overlap = allowed | protection
    assert validate(original, original, protection, overlap, 1, 1)['status'] == 'FAIL'
    with pytest.raises(ValueError, match='overlap'):
        composite(original, [safe], overlap, protection)


def test_compositor_rejects_unauthorised_layer_pixels():
    original, protection, safe, allowed = scene()
    safe[0, 0] = [255, 0, 0, 255]
    with pytest.raises(ValueError, match='unauthorised'):
        composite(original, [safe], allowed, protection)


def test_hat_asset_contains_red_cloth_and_transparency(tmp_path):
    path = tmp_path / 'hat.png'
    make_hat(path)
    rgba = np.array(Image.open(path))
    assert np.any(rgba[:, :, 3] == 0)
    red = (rgba[:, :, 0] > 100) & (rgba[:, :, 1] < 60) & (rgba[:, :, 3] > 0)
    assert np.count_nonzero(red) > 10000
