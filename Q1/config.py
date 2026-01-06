"""Global configuration for the RAW pipeline """

import os


# Input Bayer TIFF produced by:
#   dcraw -4 -D -T campus.NEF
RAW_TIFF_PATH = "campus.tiff"

# Directory where all output images / figures will be saved.
OUTPUT_DIR = "outputs"


# These come from running:
#   dcraw -4 -d -v -w campus.NEF

#   multipliers 1.667969 1.000000 1.445313 1.000000

BLACK_LEVEL = 252.0
WHITE_LEVEL = 4095.0


R_SCALE = 1.667969
G_SCALE = 1.0
B_SCALE = 1.445313




# Gamma used for display encoding (approximate sRGB gamma).
DEFAULT_GAMMA = 2.2

# Percentiles for brightness stretching (global, on all channels).
LOW_PERCENT = 5.0
HIGH_PERCENT = 95.0


def ensure_output_dir():
    """Create OUTPUT_DIR if it does not already exist."""
    if not os.path.isdir(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
