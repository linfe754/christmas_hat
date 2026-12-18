import cv2
import numpy as np


def local_light(original, protection, curve):
    curve=np.asarray(curve);width=float(np.ptp(curve[:,0]));cx=float(curve[:,0].mean());cy=float(np.median(curve[:,1]))
    h,w=original.shape[:2]
    x0=max(0,int(cx-width*1.2));x1=min(w,int(cx+width*1.2))
    y0=max(0,int(cy-width*.9));y1=min(h,int(cy+width*.6))
    rgb=original[y0:y1,x0:x1].astype(np.float32)
    high=rgb.max(axis=2);low=rgb.min(axis=2)
    neutral=((high-low)/np.maximum(high,1)<.18)&(low>65)&(high<240)&~protection[y0:y1,x0:x1]
    samples=rgb[neutral]
    if len(samples)<30:return {'gain':[1.,1.,1.],'exposure':1.,'samples':int(len(samples))}
    mid=np.median(samples,axis=0);gain=np.clip(mid/max(1,float(mid.mean())),.95,1.05)
    exposure=float(np.clip((float(mid.mean())/175)**.10,.96,1.025))
    return {'gain':gain.tolist(),'exposure':exposure,'samples':int(len(samples))}


def integrate(layer, original, protection, curve, config):
    result=layer.copy();alpha=result[:,:,3].astype(np.float32)/255
    active=alpha>0
    if not active.any():return result,np.zeros_like(result)
    ys,xs=np.where(active);pad=4
    x0=max(0,xs.min()-pad);x1=min(result.shape[1],xs.max()+pad+1)
    y0=max(0,ys.min()-pad);y1=min(result.shape[0],ys.max()+pad+1)
    crop=result[y0:y1,x0:x1].copy();a=crop[:,:,3].astype(np.float32)/255
    rgb=crop[:,:,:3].astype(np.float32)
    opaque=a>.85
    if opaque.any():
        _,labels=cv2.distanceTransformWithLabels((~opaque).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
        colors=rgb[opaque]
        nearest=colors[np.clip(labels-1,0,len(colors)-1)]
        fringe=(a>0)&(a<.7)
        # Replace contaminated fringe colour, retaining the original fur alpha.
        rgb[fringe]=rgb[fringe]*.25+nearest[fringe]*.75
    rgb*=np.array(config['light']['gain'],dtype=np.float32)*config['light']['exposure']
    sigma=float(config.get('optical_sigma',.25))
    premult=rgb*a[:,:,None]
    soft_a=cv2.GaussianBlur(a,(0,0),sigma)
    soft_rgb=cv2.GaussianBlur(premult,(0,0),sigma)
    rgb=np.divide(soft_rgb,soft_a[:,:,None],out=rgb.copy(),where=soft_a[:,:,None]>1e-6)
    # Optical blending never expands the existing asset footprint.
    crop[:,:,3]=np.rint(np.where(a>0,np.minimum(a,soft_a),0)*255).astype(np.uint8)
    rng=np.random.default_rng(config.get('seed',17))
    noise=rng.normal(0,config.get('grain',.8),a.shape).astype(np.float32)
    rgb+=noise[:,:,None]
    crop[:,:,:3]=np.rint(np.clip(rgb,0,255)).astype(np.uint8)
    result[y0:y1,x0:x1]=crop
    yy,xx=np.mgrid[:result.shape[0],:result.shape[1]]
    curve=np.asarray(curve);within=(xx>=curve[0,0])&(xx<=curve[-1,0])
    colors=result[:,:,:3].astype(np.float32)
    neutral=(colors.max(axis=2)-colors.min(axis=2)<95)&(colors.min(axis=2)>65)&(result[:,:,3]>70)
    expected=np.interp(np.arange(result.shape[1]),curve[:,0],curve[:,1])
    near=(yy>expected[None,:]-18)&(yy<expected[None,:]+24)
    cuff=neutral&near&within
    edge=np.max(np.where(cuff,yy,-1),axis=0)
    valid=edge>=0
    if valid.sum()<3:return result,np.zeros_like(result)
    edge=np.interp(np.arange(result.shape[1]),np.where(valid)[0],edge[valid])
    distance=yy-edge[None,:]
    lower=within&(distance>=-4)&(distance<=0)&(result[:,:,3]>0)
    strength=.075*np.exp(-np.abs(distance)/2)
    result[:,:,:3]=np.rint(result[:,:,:3]*(1-np.where(lower,strength,0)[:,:,None])).astype(np.uint8)
    source=original.astype(np.int16)
    hair=(source.max(axis=2)<105)&((source.max(axis=2)-source.min(axis=2))<40)
    shadow_zone=within&hair&(distance>0)&(distance<3)&~protection
    shadow=np.zeros_like(result)
    shadow[:,:,3]=np.rint(np.where(shadow_zone,16*np.exp(-np.maximum(distance,0)/1.4),0)).astype(np.uint8)
    shadow[:,:,3][protection]=0
    return result,shadow
