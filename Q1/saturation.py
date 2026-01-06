import numpy as np
from skimage.color import rgb2hsv, hsv2rgb

def boost_saturation(rgb_img, factor):

    hsv = rgb2hsv(rgb_img)
    h = hsv[...,0]
    s = hsv[...,1]
    v = hsv[...,2]

    s = np.clip(s * factor, 0.0, 1.0)  # increase saturation by factor and prevent overflow
    hsv_boost = np.stack([h, s, v], axis=-1)  # rebuild HSV image with boosted S

    rgb_boost = hsv2rgb(hsv_boost)  # back to RGB for display/saving
    return np.clip(rgb_boost, 0.0, 1.0)  # ensure valid output range
