import cv2
import numpy as np


def estimate_pose(points, shape):
    points=np.asarray(points,dtype=np.float64)
    image=points[[1,152,33,263,61,291]]
    model=np.array([[0,0,0],[0,330,-65],[-225,-170,-135],[225,-170,-135],[-150,150,-125],[150,150,-125]],dtype=np.float64)
    h,w=shape;focal=max(h,w)
    camera=np.array([[focal,0,w/2],[0,focal,h/2],[0,0,1]],dtype=np.float64)
    ok,rotation,translation=cv2.solvePnP(model,image,camera,np.zeros(4),flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:raise ValueError('Pose fit failed.')
    projected,_=cv2.projectPoints(model,rotation,translation,camera,np.zeros(4))
    error=float(np.linalg.norm(projected[:,0]-image,axis=1).mean())
    matrix,_=cv2.Rodrigues(rotation)
    pitch,yaw,roll=cv2.RQDecomp3x3(matrix)[0]
    eye=points[263]-points[33]
    return {'pitch':float(pitch),'yaw':float(yaw),'roll':float(np.degrees(np.arctan2(eye[1],eye[0]))),
            'reprojection_error_px':error,'relative_error':error/max(1,float(np.linalg.norm(eye)))}


def orient_crown(layer, curve, pose):
    if pose['relative_error']>.15:return layer
    yy,xx=np.mgrid[:layer.shape[0],:layer.shape[1]].astype(np.float32)
    curve=np.asarray(curve);edge=np.interp(xx,curve[:,0],curve[:,1])
    active=layer[:,:,3]>0
    if not active.any():return layer
    top=np.where(active)[0].min();height=max(1,float(np.median(curve[:,1])-top))
    t=np.clip((edge-yy)/height,0,1)
    width=curve[-1,0]-curve[0,0]
    yaw=np.clip(pose['yaw'],-35,35)/35
    pitch=np.clip(pose['pitch'],-25,25)/25
    sx=xx-yaw*width*.035*t*t
    sy=yy+pitch*height*.035*t*t
    alpha=layer[:,:,3:4].astype(np.float32)/255
    rgba=np.concatenate((layer[:,:,:3]*alpha,layer[:,:,3:4]),axis=2).astype(np.float32)
    warped=cv2.remap(rgba,sx.astype(np.float32),sy.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    a=warped[:,:,3:4]/255
    rgb=np.divide(warped[:,:,:3],a,out=np.zeros_like(warped[:,:,:3]),where=a>0)
    return np.rint(np.clip(np.concatenate((rgb,warped[:,:,3:4]),axis=2),0,255)).astype(np.uint8)
