import numpy as np


def merge_hat_crop(baseline, candidate, editable, crop, opacity):
    x,y,width,height=crop
    if baseline.dtype!=np.uint8 or baseline.ndim!=3 or baseline.shape[2]!=3:
        raise ValueError('Baseline must be an 8-bit RGB image.')
    if editable.shape!=baseline.shape[:2] or editable.dtype!=bool:
        raise ValueError('Editable mask must be a matching boolean mask.')
    if min(x,y)<0 or width<1 or height<1 or x+width>baseline.shape[1] or y+height>baseline.shape[0]:
        raise ValueError('Refinement crop is outside the original image.')
    if candidate.shape!=(height,width,3) or candidate.dtype!=np.uint8 or opacity.shape!=(height,width):
        raise ValueError('Candidate or blend mask dimensions are invalid.')
    if not np.isfinite(opacity).all() or opacity.min()<0 or opacity.max()>1:
        raise ValueError('Blend opacity must be finite and between zero and one.')
    gate=editable[y:y+height,x:x+width]
    source=baseline[y:y+height,x:x+width]
    blended=np.rint(source*(1-opacity[:,:,None])+candidate*opacity[:,:,None]).astype(np.uint8)
    result=baseline.copy()
    result[y:y+height,x:x+width][gate]=blended[gate]
    return result
