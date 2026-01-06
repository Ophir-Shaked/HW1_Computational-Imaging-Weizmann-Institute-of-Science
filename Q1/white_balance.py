import numpy as np
from config import R_SCALE, G_SCALE, B_SCALE



#   Bayer-based white balance


def get_channel_pixels(bayer_img, pattern):
    """Return R, G, B pixel arrays from a Bayer image for a given pattern."""
    if pattern == "rggb":
        R = bayer_img[0::2, 0::2]
        G1 = bayer_img[0::2, 1::2]
        G2 = bayer_img[1::2, 0::2]
        B = bayer_img[1::2, 1::2]
    elif pattern == "grbg":
        G1 = bayer_img[0::2, 0::2]
        R = bayer_img[0::2, 1::2]
        B = bayer_img[1::2, 0::2]
        G2 = bayer_img[1::2, 1::2]
    elif pattern == "bggr":
        B = bayer_img[0::2, 0::2]
        G1 = bayer_img[0::2, 1::2]
        G2 = bayer_img[1::2, 0::2]
        R = bayer_img[1::2, 1::2]
    elif pattern == "gbrg":
        G1 = bayer_img[0::2, 0::2]
        B = bayer_img[0::2, 1::2]
        R = bayer_img[1::2, 0::2]
        G2 = bayer_img[1::2, 1::2]
    else:
        raise ValueError("Unknown pattern: {}".format(pattern))

    G = np.concatenate([G1.ravel(), G2.ravel()])
    return R, G, B


def apply_white_balance_to_bayer(bayer_img, pattern, r_gain, g_gain, b_gain):
    """Apply scalar gains to the Bayer mosaic according to the CFA pattern."""
    wb_img = bayer_img.astype(np.float64).copy()

    if pattern == "rggb":
        wb_img[0::2, 0::2] *= r_gain
        wb_img[0::2, 1::2] *= g_gain
        wb_img[1::2, 0::2] *= g_gain
        wb_img[1::2, 1::2] *= b_gain
    elif pattern == "grbg":
        wb_img[0::2, 0::2] *= g_gain
        wb_img[0::2, 1::2] *= r_gain
        wb_img[1::2, 0::2] *= b_gain
        wb_img[1::2, 1::2] *= g_gain
    elif pattern == "bggr":
        wb_img[0::2, 0::2] *= b_gain
        wb_img[0::2, 1::2] *= g_gain
        wb_img[1::2, 0::2] *= g_gain
        wb_img[1::2, 1::2] *= r_gain
    elif pattern == "gbrg":
        wb_img[0::2, 0::2] *= g_gain
        wb_img[0::2, 1::2] *= b_gain
        wb_img[1::2, 0::2] *= r_gain
        wb_img[1::2, 1::2] *= g_gain

    return np.clip(wb_img, 0.0, 1.0)


def camera_white_balance_bayer(bayer_img, pattern):
    """Apply given camera multipliers (from dcraw) on the Bayer image."""
    return apply_white_balance_to_bayer(
        bayer_img, pattern, R_SCALE, G_SCALE, B_SCALE
    )


def gray_world_white_balance_bayer(bayer_img, pattern):
    """Gray World on Bayer: equalize the MEAN of R,G,B channels."""
    R, G, B = get_channel_pixels(bayer_img, pattern)

    mean_r = np.mean(R)
    mean_g = np.mean(G)
    mean_b = np.mean(B)

    overall_mean = (mean_r + mean_g + mean_b) / 3.0

    r_gain = overall_mean / mean_r if mean_r > 0 else 1.0
    g_gain = overall_mean / mean_g if mean_g > 0 else 1.0
    b_gain = overall_mean / mean_b if mean_b > 0 else 1.0

    return apply_white_balance_to_bayer(bayer_img, pattern,
                                        r_gain, g_gain, b_gain)


def white_world_white_balance_bayer(bayer_img, pattern):

    R, G, B = get_channel_pixels(bayer_img, pattern)

    max_r = float(np.max(R))
    max_g = float(np.max(G))
    max_b = float(np.max(B))

    if max_g <= 0:
        return bayer_img.astype(np.float64).copy()


    r_gain = (max_g / max_r) if max_r > 0 else 1.0
    g_gain = 1.0
    b_gain = (max_g / max_b) if max_b > 0 else 1.0

    return apply_white_balance_to_bayer(bayer_img, pattern,
                                        r_gain, g_gain, b_gain)


#   RGB-based white balance


def gray_world_white_balance_rgb(rgb_img):
    """Gray World on RGB image."""
    rgb_wb = rgb_img.astype(np.float64).copy()

    R = rgb_wb[:, :, 0]
    G = rgb_wb[:, :, 1]
    B = rgb_wb[:, :, 2]

    mean_r = np.mean(R)
    mean_g = np.mean(G)
    mean_b = np.mean(B)

    overall_mean = (mean_r + mean_g + mean_b) / 3.0

    r_gain = overall_mean / mean_r if mean_r > 0 else 1.0
    g_gain = overall_mean / mean_g if mean_g > 0 else 1.0
    b_gain = overall_mean / mean_b if mean_b > 0 else 1.0

    rgb_wb[:, :, 0] *= r_gain
    rgb_wb[:, :, 1] *= g_gain
    rgb_wb[:, :, 2] *= b_gain

    return np.clip(rgb_wb, 0.0, 1.0)


def white_world_white_balance_rgb(rgb_img):

    rgb_wb = rgb_img.astype(np.float64).copy()

    # Sanity check: must be H x W x 3
    if rgb_wb.ndim != 3 or rgb_wb.shape[2] != 3:
        return np.clip(rgb_wb, 0.0, 1.0)

    # per-pixel maximum over the 3 channels
    per_pixel_max = np.max(rgb_wb, axis=2)

    # global maximum over the entire image
    global_max = float(np.max(per_pixel_max))
    if global_max <= 0.0:
        # image is all zeros or invalid – nothing to do
        return np.clip(rgb_wb, 0.0, 1.0)

    # index of the "whitest" pixel: where per_pixel_max is maximal
    y, x = np.unravel_index(np.argmax(per_pixel_max), per_pixel_max.shape)

    # R,G,B of that pixel
    Rw = float(rgb_wb[y, x, 0])
    Gw = float(rgb_wb[y, x, 1])
    Bw = float(rgb_wb[y, x, 2])

    # avoid division by zero
    eps = 1e-8
    r_gain = 1.0 / max(Rw, eps)
    g_gain = 1.0 / max(Gw, eps)
    b_gain = 1.0 / max(Bw, eps)

    # apply gains to the whole image
    rgb_wb[:, :, 0] *= r_gain
    rgb_wb[:, :, 1] *= g_gain
    rgb_wb[:, :, 2] *= b_gain

    return np.clip(rgb_wb, 0.0, 1.0)



def camera_white_balance_rgb(rgb_img):
    """Apply camera multipliers to an RGB image."""
    rgb_wb = rgb_img.astype(np.float64).copy()

    rgb_wb[:, :, 0] *= R_SCALE
    rgb_wb[:, :, 1] *= G_SCALE
    rgb_wb[:, :, 2] *= B_SCALE

    return np.clip(rgb_wb, 0.0, 1.0)
