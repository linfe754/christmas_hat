import cv2
import numpy as np

from .masks import overlay_protection


def ensure_history(session):
    if session.mask_saved is None:
        session.mask_saved=session.protection.copy()
    if session.mask_reference is None:
        session.mask_reference=session.protection.copy()


def review_image(session):
    image=overlay_protection(session.original,session.protection)
    if session.mask_reference is not None:
        released=session.mask_reference & ~session.protection
        image[released]=np.rint(session.original[released]*.55+np.array([0,220,180])*.45).astype(np.uint8)
    return image


def view(session,person,mode,zoom,pan_x,pan_y):
    ensure_history(session)
    height,width=session.protection.shape
    zoom=float(zoom)
    if not np.isfinite(zoom) or not 1<=zoom<=8:
        raise ValueError('Zoom must be between 1 and 8.')
    if mode=='Selected person':
        index=int(person)
        fit=session.head_fits[index] if session.head_fits else None
        if fit:
            points=np.asarray(fit['curve']);span=max(50,float(np.ptp(points[:,0])))
            cx=(points[:,0].min()+points[:,0].max())/2
            cy=np.median(points[:,1])+span*.55
        else:
            p=session.placements[index];span=max(50,p.width*.75);cx=p.center_x;cy=p.bottom_y+span*.55
        base=span*3
        crop_w=min(width,max(48,round(base/zoom)))
        crop_h=min(height,max(48,round(base/zoom)))
        cx+=float(pan_x)/100*base/2;cy+=float(pan_y)/100*base/2
    else:
        crop_w=min(width,max(48,round(width/zoom)));crop_h=min(height,max(48,round(height/zoom)))
        cx=width/2+float(pan_x)/100*width/2;cy=height/2+float(pan_y)/100*height/2
    x=max(0,min(width-crop_w,round(cx-crop_w/2)));y=max(0,min(height-crop_h,round(cy-crop_h/2)))
    crop=review_image(session)[y:y+crop_h,x:x+crop_w]
    scale=min(900/crop_w,650/crop_h)
    display_w=max(1,round(crop_w*scale));display_h=max(1,round(crop_h*scale))
    image=cv2.resize(crop,(display_w,display_h),interpolation=cv2.INTER_NEAREST)
    rgba=np.dstack((image,np.full(image.shape[:2],255,dtype=np.uint8)))
    value={'background':rgba,'layers':[],'composite':rgba}
    mapping={'crop':[x,y,crop_w,crop_h],'display_size':[display_w,display_h],'session_token':session.token}
    return value,mapping


def _install(session,new):
    ensure_history(session)
    if new.shape!=session.protection.shape or new.dtype!=bool:
        raise ValueError('Protection must be a matching boolean mask.')
    if np.array_equal(new,session.protection):return False
    session.mask_undo.append(np.packbits(session.protection))
    session.mask_undo=session.mask_undo[-30:]
    session.mask_redo=[]
    session.protection=new.copy();session.protection.flags.writeable=False
    session.mask_revisions+=1
    return True


def apply_strokes(session,value,mapping):
    ensure_history(session)
    if not value or not value.get('layers'):return False
    if not mapping or mapping['session_token']!=session.token:
        raise ValueError('The project or view changed. Refresh the mask view before drawing.')
    x,y,width,height=mapping['crop'];display_w,display_h=mapping['display_size']
    if x<0 or y<0 or x+width>session.original.shape[1] or y+height>session.original.shape[0]:
        raise ValueError('Mask view is outside the original image.')
    result=session.protection.copy();crop=result[y:y+height,x:x+width]
    for layer in value['layers']:
        rgba=np.asarray(layer)
        if rgba.shape!=(display_h,display_w,4) or rgba.dtype!=np.uint8:
            raise ValueError('Mask strokes must match the current canvas dimensions.')
        active=rgba[:,:,3]>=64
        colors=rgba[:,:,:3].astype(np.int16)
        red=active & (np.abs(colors-np.array([239,68,68])).max(axis=2)<=12)
        green=active & (np.abs(colors-np.array([34,197,94])).max(axis=2)<=12)
        protect=cv2.resize(green.astype(np.float32),(width,height),interpolation=cv2.INTER_AREA)>.01
        unprotect=cv2.resize(red.astype(np.float32),(width,height),interpolation=cv2.INTER_AREA)>.01
        crop[protect]=True;crop[unprotect]=False
    return _install(session,result)


def undo(session):
    ensure_history(session)
    if not session.mask_undo:return False
    session.mask_redo.append(np.packbits(session.protection))
    data=session.mask_undo.pop()
    session.protection=np.unpackbits(data,count=session.protection.size).reshape(session.protection.shape).astype(bool)
    session.protection.flags.writeable=False;session.mask_revisions+=1
    return True


def redo(session):
    ensure_history(session)
    if not session.mask_redo:return False
    session.mask_undo.append(np.packbits(session.protection))
    data=session.mask_redo.pop()
    session.protection=np.unpackbits(data,count=session.protection.size).reshape(session.protection.shape).astype(bool)
    session.protection.flags.writeable=False;session.mask_revisions+=1
    return True


def reset(session):
    ensure_history(session)
    return _install(session,session.mask_saved)


def save_recovery(session):
    from pathlib import Path
    import json
    from PIL import Image
    from .editor import ROOT
    directory=ROOT / 'outputs' / 'mask_recovery' / session.token
    directory.mkdir(parents=True,exist_ok=True)
    for name,mask in [('protection',session.protection),('reference',session.mask_reference)]:
        target=directory / f'{name}.png'
        temporary=directory / f'{name}.tmp.png'
        Image.fromarray(mask.astype(np.uint8)*255).save(temporary)
        temporary.replace(target)
    (directory/'review.json').write_text(json.dumps({
        'source':str(session.source_path), 'revisions':session.mask_revisions,
        'added':int(np.count_nonzero(session.protection & ~session.mask_reference)),
        'released':int(np.count_nonzero(session.mask_reference & ~session.protection))
    },indent=2))
