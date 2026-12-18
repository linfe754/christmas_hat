import numpy as np


def composite(original: np.ndarray, layers: list[np.ndarray],
              authorized: np.ndarray, protection: np.ndarray) -> np.ndarray:
    if original.dtype != np.uint8 or original.ndim != 3 or original.shape[2] != 3:
        raise ValueError('Expected an 8-bit RGB original.')
    if authorized.shape != original.shape[:2] or protection.shape != original.shape[:2]:
        raise ValueError('Mask dimensions differ from the original.')
    if authorized.dtype != bool or protection.dtype != bool:
        raise ValueError('Masks must be boolean.')
    if np.any(authorized & protection):
        raise ValueError('Authorised regions overlap protected pixels.')
    output = original.copy()
    for layer in layers:
        if layer.shape != (*original.shape[:2], 4) or layer.dtype != np.uint8:
            raise ValueError('Accessory layer must be matching 8-bit RGBA.')
        active = layer[:, :, 3] > 0
        if np.any(active & (~authorized | protection)):
            raise ValueError('Accessory layer contains unauthorised pixels.')
        alpha = layer[:, :, 3][active, None].astype(np.float64)/255
        output[active] = np.rint(layer[:, :, :3][active]*alpha + output[active]*(1-alpha)).astype(np.uint8)
    return output
