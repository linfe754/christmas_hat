import numpy as np
import pytest
from gpu.compositing import merge_hat_crop


def test_diffusion_output_is_gated_to_selected_hat_and_keeps_input_immutable():
    baseline=np.random.default_rng(9).integers(0,256,(60,80,3),dtype=np.uint8)
    before=baseline.copy();baseline.flags.writeable=False
    editable=np.zeros((60,80),dtype=bool);editable[15:25,25:35]=True
    candidate=np.full((30,40,3),255,dtype=np.uint8)
    result=merge_hat_crop(baseline,candidate,editable,[20,10,40,30],np.ones((30,40)))
    assert np.array_equal(baseline,before)
    assert np.array_equal(result[~editable],baseline[~editable])
    assert np.all(result[editable]==255)


def test_diffusion_crop_and_opacity_are_validated():
    baseline=np.zeros((30,40,3),dtype=np.uint8);mask=np.ones((30,40),dtype=bool)
    candidate=np.zeros((20,20,3),dtype=np.uint8)
    with pytest.raises(ValueError,match='outside'):
        merge_hat_crop(baseline,candidate,mask,[30,20,20,20],np.ones((20,20)))
    with pytest.raises(ValueError,match='opacity'):
        merge_hat_crop(baseline,candidate,mask,[0,0,20,20],np.full((20,20),np.nan))
