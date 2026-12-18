import cv2
import numpy as np
from PIL import Image

from .placement import Placement

BRIM_RANGES = {
    'photo_plush_right': (0.02,0.74,0.65,1.0),
    'photo_plush': (0.26,0.98,0.65,1.0),
    'photo_soft': (0.08,0.98,0.65,1.0),
    'photo_soft_right': (0.02,0.92,0.65,1.0),
    'photo_velvet': (0.36,0.98,0.50,0.95),
    'classic': (0.04, 0.96, 0.55, 1.0),
    'holly': (0.02, 0.90, 0.50, 1.0),
    'velvet': (0.04, 0.73, 0.40, 1.0),
    'soft_red': (0.23, 0.96, 0.25, 0.72),
    'long_tail': (0.02, 0.69, 0.30, 0.70),
}


def brim_curve(asset: Image.Image, style_id: str):
    rgba = np.array(asset.convert('RGBA'))
    height, width = rgba.shape[:2]
    left, right, top, bottom = BRIM_RANGES[style_id]
    xs = np.arange(round(left*width), round(right*width))
    rgb = rgba[:, :, :3].astype(np.int16)
    white = (rgb.min(axis=2) > 75) & ((rgb.max(axis=2)-rgb.min(axis=2)) < 90) & (rgba[:, :, 3] > 48)
    white[:round(top*height)] = False
    white[round(bottom*height):] = False
    values = []
    for x in xs:
        ys = np.where(white[:, x])[0]
        values.append(float(ys[-1]) if len(ys) else np.nan)
    values = np.array(values)
    valid = np.isfinite(values)
    if valid.sum() < 3:
        raise ValueError('Unable to locate the white brim in this asset.')
    values = np.interp(xs, xs[valid], values[valid])
    values = cv2.GaussianBlur(values.reshape(1, -1), (0, 0), 3).ravel()
    return xs.astype(np.float32), values.astype(np.float32)


def contour_layer(asset: Image.Image, placement: Placement, fit: dict,
                  shape: tuple[int, int]) -> np.ndarray:
    asset = asset.copy()
    asset.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    if fit.get('height_scale', 1.0) != 1.0:
        asset = asset.resize((asset.width, max(1, round(asset.height*fit['height_scale']))), Image.Resampling.LANCZOS)
    rgba = np.array(asset.convert('RGBA'))
    source_x, source_y = brim_curve(asset, fit['style'])
    if fit.get('clean_brim', False):
        rgba = clean_underbrim(rgba, source_x, source_y)
    target = np.asarray(fit['curve'], dtype=np.float32)
    if len(target) < 3 or np.any(np.diff(target[:, 0]) <= 0):
        raise ValueError('Head contour must contain ordered horizontal points.')
    anchor_y = target[len(target)//2, 1]
    smoothing = float(fit.get('curve_smooth_px', 0))
    if smoothing > 0:
        dense_x = np.linspace(target[0, 0], target[-1, 0], max(3, round(target[-1, 0]-target[0, 0])+1))
        dense_y = np.interp(dense_x, target[:, 0], target[:, 1]).astype(np.float32)
        padded = np.pad(dense_y, 40, mode='linear_ramp', end_values=(
            dense_y[0]-40*(dense_y[1]-dense_y[0]), dense_y[-1]+40*(dense_y[-1]-dense_y[-2])))
        smooth_y = cv2.GaussianBlur(padded.reshape(1, -1), (0, 0), smoothing).ravel()[40:-40]
        target = np.c_[dense_x, smooth_y].astype(np.float32)
    scale = (target[-1, 0]-target[0, 0])/(source_x[-1]-source_x[0])
    x0 = max(0, int(np.floor(target[0, 0]-source_x[0]*scale))-3)
    x1 = min(shape[1], int(np.ceil(target[0, 0]+(asset.width-source_x[0])*scale))+3)
    columns = np.arange(x0, x1, dtype=np.float32)
    source_columns = (columns-target[0, 0])/scale+source_x[0]
    source_brim = np.interp(source_columns, source_x, source_y).astype(np.float32)
    target_brim = np.interp(columns, target[:, 0], target[:, 1]).astype(np.float32)
    target_center = anchor_y
    source_center = np.interp((source_x[0]+source_x[-1])/2, source_x, source_y)
    vertical_offset = target_center-source_center*scale
    displacement = np.maximum(target_brim-(source_brim*scale+vertical_offset), -0.30*source_brim*scale)
    y0 = max(0, int(np.floor(vertical_offset+min(0, displacement.min())))-3)
    y1 = min(shape[0], int(np.ceil(vertical_offset+asset.height*scale+max(0, displacement.max())))+3)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((*shape, 4), dtype=np.uint8)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    sx = np.broadcast_to(source_columns, xx.shape).copy()
    edge_blend = np.clip(np.minimum(source_columns-source_x[0], source_x[-1]-source_columns)
                         / ((source_x[-1]-source_x[0])*0.07), 0, 1)
    low = np.full_like(xx, -asset.height, dtype=np.float32)
    high = np.full_like(xx, asset.height*2, dtype=np.float32)
    for _ in range(16):
        sy = (low+high)/2
        weight = np.clip((sy/np.maximum(source_brim, 1)-0.25)/0.75, 0, 1)
        weight = (weight*weight*(3-2*weight))*edge_blend+(1-edge_blend)
        projected = sy*scale+vertical_offset+displacement*weight
        low = np.where(projected < yy, sy, low)
        high = np.where(projected >= yy, sy, high)
    sy = (low+high)/2
    alpha = rgba[:, :, 3:4].astype(np.float32)/255
    premultiplied = np.concatenate((rgba[:, :, :3]*alpha, rgba[:, :, 3:4]), axis=2).astype(np.float32)
    region = cv2.remap(premultiplied, sx.astype(np.float32), sy.astype(np.float32),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    warped = np.zeros((*shape, 4), dtype=np.float32)
    warped[y0:y1, x0:x1] = region
    reference = fit['reference']
    ratio = placement.width/reference['width']
    matrix = cv2.getRotationMatrix2D((reference['center_x'], reference['bottom_y']),
                                     placement.angle-reference['angle'], ratio)
    matrix[0, 2] += placement.center_x-reference['center_x']
    matrix[1, 2] += placement.bottom_y-reference['bottom_y']
    warped = cv2.warpAffine(warped, matrix, (shape[1], shape[0]), flags=cv2.INTER_LINEAR)
    a = warped[:, :, 3:4]/255
    rgb = np.divide(warped[:, :, :3], a, out=np.zeros_like(warped[:, :, :3]), where=a>0)
    result = np.rint(np.clip(np.concatenate((rgb, warped[:, :, 3:4]), axis=2), 0, 255)).astype(np.uint8)
    sideways = float(fit.get('left_extension_px', 0))
    if sideways > 0:
        curve = np.c_[target, np.ones(len(target))] @ matrix.T
        pivot = float(np.median(curve[:, 0]))
        span = max(1., pivot-float(curve[:, 0].min()))
        yy, xx = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
        sx = np.where(xx<pivot,pivot+(xx-pivot)*span/(span+sideways),xx).astype(np.float32)
        alpha = result[:, :, 3:4].astype(np.float32)/255
        premult = np.concatenate((result[:, :, :3]*alpha,result[:, :, 3:4]),axis=2).astype(np.float32)
        stretched = cv2.remap(premult,sx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        a = stretched[:, :, 3:4]/255
        rgb = np.divide(stretched[:, :, :3],a,out=np.zeros_like(stretched[:, :, :3]),where=a>0)
        result = np.rint(np.clip(np.concatenate((rgb,stretched[:, :, 3:4]),axis=2),0,255)).astype(np.uint8)
    if fit.get('pose'):
        from .pose import orient_crown
        oriented_curve = np.c_[target, np.ones(len(target))] @ matrix.T
        result = orient_crown(result, oriented_curve, fit['pose'])
    extra = float(fit.get('brim_extra_px', 0))
    if extra > 0:
        curve = np.c_[target, np.ones(len(target))] @ matrix.T
        curve = curve[np.argsort(curve[:, 0])]
        result = extend_fur_brim(result, curve, extra)
    return result


def clean_underbrim(rgba: np.ndarray, source_x: np.ndarray, source_y: np.ndarray):
    cleaned = rgba.copy()
    height = rgba.shape[0]
    red_edges = np.full(len(source_x), np.nan, dtype=np.float32)
    for i, (x, edge) in enumerate(zip(source_x.astype(int), source_y)):
        start = max(0, round(edge-height*0.065))
        end = min(height, round(edge+height*0.035)+1)
        rgb = rgba[start:end, x, :3].astype(np.float32)
        red = (rgb[:, 0] > 65) & (rgb[:, 0] > rgb[:, 1]*1.6) & (rgb[:, 0] > rgb[:, 2]*1.4)
        indices = np.where(red & (rgba[start:end, x, 3] > 16))[0]
        if len(indices):
            red_edges[i] = start+indices[0]
    valid = np.isfinite(red_edges)
    cuts = source_y+1
    if valid.sum() >= max(3, len(source_x)*0.12):
        continuous_edge = np.interp(source_x, source_x[valid], red_edges[valid])
        cuts = np.minimum(cuts, continuous_edge)
    cuts = cv2.GaussianBlur(cuts.reshape(1,-1), (0,0), 3).ravel()
    fade = np.clip(cuts[None,:]-np.arange(height)[:,None]+0.5, 0, 1)
    columns = source_x.astype(int)
    cleaned[:,columns,3] = np.rint(cleaned[:,columns,3]*fade).astype(np.uint8)
    return cleaned


def extend_fur_brim(layer, curve, extra):
    yy, xx = np.mgrid[:layer.shape[0], :layer.shape[1]].astype(np.float32)
    edge = np.interp(xx, curve[:, 0], curve[:, 1]).astype(np.float32)
    span = curve[-1, 0] - curve[0, 0]
    taper = np.clip(np.minimum(xx-curve[0, 0], curve[-1, 0]-xx)/max(1, span*.10), 0, 1)
    extension = extra*taper
    band = max(12., extra*2.5)
    distance = yy-edge
    active = (taper>0) & (distance>=-band) & (distance<=extension+2)
    source_y = edge-band+(distance+band)*band/(band+extension)
    alpha = layer[:, :, 3:4].astype(np.float32)/255
    premult = np.concatenate((layer[:, :, :3]*alpha,layer[:, :, 3:4]),axis=2).astype(np.float32)
    sampled = cv2.remap(premult,xx,source_y.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    a=sampled[:, :, 3:4]/255
    rgb=np.divide(sampled[:, :, :3],a,out=np.zeros_like(sampled[:, :, :3]),where=a>0)
    rgba=np.rint(np.clip(np.concatenate((rgb,sampled[:, :, 3:4]),axis=2),0,255)).astype(np.uint8)
    result=layer.copy()
    result[active]=rgba[active]
    return result
