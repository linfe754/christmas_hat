from dataclasses import asdict
import cv2
import numpy as np
from christmas_hats.pose import estimate_pose,orient_crown
from christmas_hats.realism import integrate,local_light


def test_pose_recovers_synthetic_projection():
    model=np.array([[0,0,0],[0,330,-65],[-225,-170,-135],[225,-170,-135],[-150,150,-125],[150,150,-125]],dtype=float)
    camera=np.array([[800,0,400],[0,800,300],[0,0,1]],dtype=float)
    rotation=np.array([.1,-.2,.08]);translation=np.array([0.,0.,1500.])
    projected,_=cv2.projectPoints(model,rotation,translation,camera,np.zeros(4))
    points=np.zeros((478,2));points[[1,152,33,263,61,291]]=projected[:,0]
    pose=estimate_pose(points,(600,800))
    expected=cv2.RQDecomp3x3(cv2.Rodrigues(rotation)[0])[0]
    assert pose['relative_error']<1e-5
    assert abs(pose['yaw']-expected[1])<.01
    assert abs(pose['pitch']-expected[0])<.01


def test_pose_keeps_brim_anchored_and_rejects_poor_fit():
    layer=np.zeros((100,120,4),dtype=np.uint8);layer[10:65,20:100]=[180,30,20,255]
    curve=np.array([[20,65],[60,65],[100,65]])
    pose={'pitch':15,'yaw':30,'relative_error':.03}
    result=orient_crown(layer,curve,pose)
    assert np.array_equal(result[65:],layer[65:])
    assert not np.array_equal(result[:60],layer[:60])
    assert np.array_equal(orient_crown(layer,curve,dict(pose,relative_error=.3)),layer)


def test_fur_integration_is_deterministic_and_keeps_footprint_and_protection():
    layer=np.zeros((80,100,4),dtype=np.uint8);layer[10:40,20:80]=[230,225,210,255]
    layer[10:40,19]=[20,20,20,90]
    original=np.full((80,100,3),[40,35,30],dtype=np.uint8)
    protection=np.zeros((80,100),bool);protection[40:,30:50]=True
    config={'light':{'gain':[1,1,1],'exposure':1},'seed':12,'optical_sigma':.35}
    before=layer.copy();source=original.copy()
    a,shadow=integrate(layer,original,protection,[[20,40],[50,40],[80,40]],config)
    b,_=integrate(layer,original,protection,[[20,40],[50,40],[80,40]],config)
    assert np.array_equal(a,b)
    assert not a[:,:,3][layer[:,:,3]==0].any()
    assert not shadow[:,:,3][protection].any()
    assert a[20,19,:3].min()>100
    assert np.array_equal(layer,before) and np.array_equal(original,source)


def test_light_sampling_falls_back_when_no_neutral_reference():
    rgb=np.full((80,100,3),[220,30,20],dtype=np.uint8)
    light=local_light(rgb,np.zeros((80,100),bool),[[20,40],[50,40],[80,40]])
    assert light['gain']==[1,1,1] and light['exposure']==1
