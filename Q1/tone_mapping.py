import numpy as np


def stretch_histogram(rgb_img, low_percent, high_percent):

    flat = rgb_img.reshape(-1)

    p_low = np.percentile(flat, low_percent)
    p_high = np.percentile(flat, high_percent)

    stretched = (rgb_img - p_low) / (p_high - p_low)

    stretched = np.clip(stretched, 0.0, 1.0)

    return stretched


def gamma_encode(rgb_img, gamma):

    return np.power(rgb_img, 1.0 / gamma)
