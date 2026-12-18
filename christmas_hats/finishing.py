import cv2
import numpy as np


def finish_accessory(layer, original, protection, placement, fit):
    result = layer.copy()
    rgb = result[:,:,:3].astype(np.float32)
    luminance = rgb @ np.array([.2126,.7152,.0722],dtype=np.float32)
    rgb = luminance[:,:,None]+.92*(rgb-luminance[:,:,None])
    result[:,:,:3] = np.rint(np.clip(rgb*.95*np.array([1.015,1,.975]),0,255)).astype(np.uint8)
    lighting = fit.get('lighting')
    if lighting:
        rgb = result[:, :, :3].astype(np.float32)
        high = rgb.max(axis=2); low = rgb.min(axis=2)
        saturation = (high-low)/np.maximum(high, 1)
        fur = np.clip((.48-saturation)/.25, 0, 1)*np.clip((rgb.mean(axis=2)-95)/75, 0, 1)
        luma = rgb @ np.array([.2126,.7152,.0722], dtype=np.float32)
        neutral = (rgb-np.maximum(luma-185, 0)[:, :, None]*.16)*lighting['fur_exposure']
        fabric = luma[:, :, None]+lighting.get('red_saturation', .90)*(rgb-luma[:, :, None])
        fabric *= lighting.get('red_exposure', .96)
        matched = fabric*(1-fur[:, :, None])+neutral*fur[:, :, None]
        active = result[:, :, 3]>0
        columns = np.where(active)[1]
        if len(columns):
            horizontal = np.clip((np.arange(result.shape[1])-columns.min())/max(1, np.ptp(columns)), 0, 1)
            matched *= (1-lighting.get('side_shade', .055)*horizontal)[None, :, None]
        matched *= np.array([1.012, 1., .978], dtype=np.float32)
        result[:, :, :3] = np.rint(np.clip(matched, 0, 255)).astype(np.uint8)
    reference=fit['reference']
    transform=cv2.getRotationMatrix2D((reference['center_x'],reference['bottom_y']),
                                      placement.angle-reference['angle'],placement.width/reference['width'])
    transform[:,2]+=np.array([placement.center_x-reference['center_x'],placement.bottom_y-reference['bottom_y']])
    curve=np.c_[fit['curve'],np.ones(len(fit['curve']))]@transform.T
    curve=curve[np.argsort(curve[:,0])]
    yy,xx=np.mgrid[:original.shape[0],:original.shape[1]]
    distance=yy-np.interp(xx,curve[:,0],curve[:,1])
    within=(xx>=curve[0,0])&(xx<=curve[-1,0])
    source=original.astype(np.int16)
    hair=(source[:,:,0]<100)&((source[:,:,0]-source[:,:,1])<30)&((source[:,:,0]-source[:,:,2])<40)
    gray=cv2.cvtColor(original,cv2.COLOR_RGB2GRAY)
    strands=cv2.Canny(gray,65,130).astype(np.float32)/255
    strands=cv2.GaussianBlur(strands,(0,0),.55)
    fringe=hair&within&(distance>=-1.5)&(distance<=1.5)&~protection
    factor=np.where(fringe,1-.30*strands,1)
    result[:,:,3]=np.rint(result[:,:,3]*factor).astype(np.uint8)
    shadow=np.zeros_like(result)
    shadow_zone=hair&within&(distance>0)&(distance<5)&~protection
    opacity=np.where(shadow_zone,22*np.exp(-np.maximum(distance,0)/2),0)
    shadow[:,:,3]=np.rint(opacity).astype(np.uint8)
    if fit.get('realism'):
        from .realism import integrate
        result, shadow = integrate(result, original, protection, curve, fit['realism'])
    return result,shadow
