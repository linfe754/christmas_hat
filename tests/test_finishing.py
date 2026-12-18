from dataclasses import asdict
import numpy as np
from christmas_hats.finishing import finish_accessory
from christmas_hats.placement import Placement


def test_contact_shadow_and_hair_occlusion_respect_protection_and_hair_region():
    original=np.full((80,100,3),[40,35,30],dtype=np.uint8)
    original[:,70:]=[180,120,90]
    protected=np.zeros((80,100),dtype=bool);protected[35:,20:35]=True
    layer=np.zeros((80,100,4),dtype=np.uint8);layer[5:40,10:90]=[230,230,220,255]
    original_copy=original.copy();layer_copy=layer.copy()
    placement=Placement(50,40,80)
    fit={'reference':asdict(placement),'curve':[[10,40],[50,38],[90,40]]}
    finished,shadow=finish_accessory(layer,original,protected,placement,fit)
    assert np.any(shadow[:,:,3])
    assert not shadow[:,:,3][protected].any()
    assert not shadow[:,70:,3].any()
    assert not shadow[50:,:,3].any()
    assert np.all(finished[:,:,3]<=layer[:,:,3])
    assert np.array_equal(original,original_copy)
    assert np.array_equal(layer,layer_copy)
