from dataclasses import asdict, replace

import numpy as np
from PIL import Image

from christmas_hats.head_fitting import contour_layer
from christmas_hats.placement import Placement, authorize_layer
from christmas_hats.compositing import composite
from christmas_hats.validation import validate


def scene():
    asset = np.zeros((100, 100, 4), dtype=np.uint8)
    asset[10:90, 5:95] = [190, 20, 20, 255]
    asset[70:90, 5:95] = [240, 240, 230, 255]
    placement = Placement(60, 90, 80)
    fit = {'style':'classic', 'curve':[[20,90],[60,75],[100,90]],
           'reference':asdict(placement)}
    return Image.fromarray(asset), placement, fit


def test_brim_follows_curve_instead_of_staying_flat():
    asset, placement, fit = scene()
    layer = contour_layer(asset, placement, fit, (180, 180))
    center = np.where(layer[:, 60, 3] > 128)[0].max()
    left = np.where(layer[:, 25, 3] > 128)[0].max()
    right = np.where(layer[:, 95, 3] > 128)[0].max()
    assert abs(center-75) <= 2
    assert left-center > 8 and right-center > 8


def test_manual_position_controls_move_the_fitted_hat():
    asset, placement, fit = scene()
    base = contour_layer(asset, placement, fit, (180, 180))
    moved = contour_layer(asset, replace(placement, center_x=65, bottom_y=97), fit, (180, 180))
    assert np.array_equal(base[:-7, :-5], moved[7:, 5:])


def test_contour_warp_cannot_modify_face_or_outside_authorisation():
    asset, placement, fit = scene()
    layer = contour_layer(asset, placement, fit, (180, 180))
    original = np.full((180,180,3), 100, dtype=np.uint8)
    protected = np.zeros((180,180), dtype=bool)
    protected[70:130,40:80] = True
    safe, allowed = authorize_layer(layer,protected)
    result = composite(original,[safe],allowed,protected)
    assert validate(original,result,protected,allowed,1,1)['status']=='PASS'
    assert np.array_equal(result[protected],original[protected])
    assert np.array_equal(result[~allowed],original[~allowed])

def test_brim_cleanup_removes_red_underside_without_touching_source():
    from christmas_hats.head_fitting import clean_underbrim
    rgba = np.zeros((80,40,4), dtype=np.uint8)
    rgba[20:50,:, :] = [240,240,230,255]
    rgba[50:56,:, :] = [180,10,20,255]
    before = rgba.copy()
    xs = np.arange(4,36,dtype=np.float32)
    result = clean_underbrim(rgba,xs,np.full(len(xs),49,dtype=np.float32))
    assert np.array_equal(rgba,before)
    assert np.all(result[45,4:36,3] == 255)
    assert np.all(result[51:56,4:36,3] == 0)
    assert np.array_equal(result[:,:4],rgba[:,:4])


def test_brim_cleanup_maintains_a_continuous_hem_across_missing_red_columns():
    from christmas_hats.head_fitting import clean_underbrim
    rgba = np.zeros((100,60,4),dtype=np.uint8)
    rgba[30:80] = [240,240,230,255]
    rgba[75:80,::2] = [180,10,20,255]
    xs=np.arange(5,55,dtype=np.float32)
    result=clean_underbrim(rgba,xs,np.full(len(xs),79,dtype=np.float32))
    edges=[np.where(result[:,int(x),3]>128)[0].max() for x in xs]
    assert max(edges)-min(edges)<=1
