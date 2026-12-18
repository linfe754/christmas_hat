import numpy as np
from PIL import Image
import pytest

from christmas_hats.placement import Placement, accessory_layer, fit_placement


def test_rotation_anchors_visible_pixels_without_transparent_padding():
    asset = Image.new('RGBA', (100, 100))
    asset.paste((255, 0, 0, 255), (30, 30, 70, 70))
    layer = accessory_layer(asset, Placement(100, 90, 100, 20), (120, 200))
    ys, xs = np.where(layer[:, :, 3] > 0)
    assert ys.max() == 89
    assert abs((xs.min()+xs.max())/2-100) <= 1


def test_fit_avoids_neighbour_without_erasing_hat():
    asset = Image.new('RGBA', (100, 100), (255, 0, 0, 255))
    protected = np.zeros((200, 200), dtype=bool)
    protected[60:180, 10:80] = True
    placement, fits = fit_placement(asset, Placement(100, 120, 80), protected)
    assert fits
    layer = accessory_layer(asset, placement, protected.shape)
    assert not np.any((layer[:, :, 3] > 0) & protected)
    assert layer[:, :, 3].max() == 255


def test_fully_transparent_asset_is_rejected():
    asset = Image.new('RGBA', (10, 10))
    with pytest.raises(ValueError, match='transparent'):
        accessory_layer(asset, Placement(20, 20, 10), (50, 50))
