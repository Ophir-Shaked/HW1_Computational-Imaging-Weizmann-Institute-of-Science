

import numpy as np
from skimage import io
from config import RAW_TIFF_PATH


def load_raw_and_report(path=None):

    if path is None:
        path = RAW_TIFF_PATH

    # Read TIFF (2D array of unsigned integers)
    img = io.imread(path)

    # Basic info for the report
    height, width = img.shape
    dtype = img.dtype

    # convert max_val to float BEFORE adding 1
    # to avoid uint16 overflow (65535 + 1 -> 0)
    max_val = float(img.max())

    bits_per_pixel = int(np.ceil(np.log2(max_val + 1.0)))

    print(" Python initials")
    print("Path :", path)
    print("Width :", width)
    print("Height:", height)
    print("dtype :", dtype)
    print("Max pixel value      :", max_val)
    print("Estimated bits/pixel :", bits_per_pixel)


    img_float = img.astype(np.float64)

    return img_float, height, width, bits_per_pixel


def linearize(raw_img, black_level, white_level):

    # Shift and scale
    lin_img = (raw_img - black_level) / (white_level - black_level)

    # Clip negative values to 0 and >1 values to 1
    lin_img = np.clip(lin_img, 0.0, 1.0)

    return lin_img
