import os
from skimage.io import imsave
import numpy as np
from config import OUTPUT_DIR


def save_png_uint8(path, img_float):
    img8 = (img_float * 255).clip(0,255).astype(np.uint8)
    imsave(path, img8)


def save_jpeg_uint8(path, img_float, quality):
    img8 = (img_float * 255).clip(0,255).astype(np.uint8)
    imsave(path, img8, quality=quality)


def save_jpeg(name, img, quality):
    # wrapper for compatibility with main.py
    path = os.path.join(OUTPUT_DIR, name)
    save_jpeg_uint8(path, img, quality)
    print("Saved JPEG:", path)


def file_size(path):
    return os.path.getsize(path)
