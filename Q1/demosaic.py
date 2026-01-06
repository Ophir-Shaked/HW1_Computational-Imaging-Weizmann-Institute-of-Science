import numpy as np
from scipy.interpolate import RectBivariateSpline


def _subsample_grid(img, row_off, col_off):

    h, w = img.shape
    y_s = np.arange(row_off, h, 2)
    x_s = np.arange(col_off, w, 2)
    sub = img[row_off:h:2, col_off:w:2]
    return x_s, y_s, sub


def demosaic_bilinear(bayer_img, pattern):

    h, w = bayer_img.shape
    x_full = np.arange(w)
    y_full = np.arange(h)

    # Define offsets inside the 2x2 Bayer tile for each pattern
    # (row_off, col_off)
    if pattern == "rggb":
        offs = {
            "R":  (0, 0),
            "G1": (0, 1),
            "G2": (1, 0),
            "B":  (1, 1),
        }
    elif pattern == "grbg":
        offs = {
            "G1": (0, 0),
            "R":  (0, 1),
            "B":  (1, 0),
            "G2": (1, 1),
        }
    elif pattern == "bggr":
        offs = {
            "B":  (0, 0),
            "G1": (0, 1),
            "G2": (1, 0),
            "R":  (1, 1),
        }
    elif pattern == "gbrg":
        # Row 0: G B
        # Row 1: R G
        offs = {
            "G1": (0, 0),
            "B":  (0, 1),
            "R":  (1, 0),
            "G2": (1, 1),
        }
    else:
        raise ValueError("Unknown Bayer pattern: {}".format(pattern))

    #  R channel
    x_r, y_r, sub_r = _subsample_grid(bayer_img, *offs["R"])
    spline_r = RectBivariateSpline(y_r, x_r, sub_r, kx=1, ky=1)
    R_full = spline_r(y_full, x_full)  # shape (h, w)

    #  G channel (two grids: G1 and G2, then average)
    x_g1, y_g1, sub_g1 = _subsample_grid(bayer_img, *offs["G1"])
    x_g2, y_g2, sub_g2 = _subsample_grid(bayer_img, *offs["G2"])

    spline_g1 = RectBivariateSpline(y_g1, x_g1, sub_g1, kx=1, ky=1)
    spline_g2 = RectBivariateSpline(y_g2, x_g2, sub_g2, kx=1, ky=1)

    G1_full = spline_g1(y_full, x_full)
    G2_full = spline_g2(y_full, x_full)
    G_full = 0.5 * (G1_full + G2_full)

    #  B channel
    x_b, y_b, sub_b = _subsample_grid(bayer_img, *offs["B"])
    spline_b = RectBivariateSpline(y_b, x_b, sub_b, kx=1, ky=1)
    B_full = spline_b(y_full, x_full)

    # Stack into RGB image (no clipping here)
    rgb = np.dstack((R_full, G_full, B_full))

    return rgb
