import os
import numpy as np

from config import (
    RAW_TIFF_PATH,
    OUTPUT_DIR,
    BLACK_LEVEL,
    WHITE_LEVEL,
    LOW_PERCENT,
    HIGH_PERCENT,
    DEFAULT_GAMMA,
    ensure_output_dir,
)
from raw_io import load_raw_and_report, linearize
from bayer import estimate_bayer_pattern
from demosaic import demosaic_bilinear
from white_balance import (
    camera_white_balance_bayer,
    gray_world_white_balance_bayer,
    white_world_white_balance_bayer,
    camera_white_balance_rgb,
    gray_world_white_balance_rgb,
    white_world_white_balance_rgb,
)
from tone_mapping import stretch_histogram, gamma_encode
from plots import save_histogram, save_side_by_side
from saturation import boost_saturation
from compression import save_png_uint8, save_jpeg_uint8, file_size


def save_png(name, img_float):

    ensure_output_dir()
    path = os.path.join(OUTPUT_DIR, name)
    img_clipped = np.clip(img_float, 0.0, 1.0)
    save_png_uint8(path, img_clipped)
    print("Saved PNG:", path)
    return path


def save_jpeg(name, img_float, quality=95):

    ensure_output_dir()
    path = os.path.join(OUTPUT_DIR, name)
    img_clipped = np.clip(img_float, 0.0, 1.0)
    save_jpeg_uint8(path, img_clipped, quality=quality)
    print(f"Saved JPEG (quality {quality}):", path)
    return path


def main():
    #  Load RAW and print metadata
    print(" Loading RAW and reporting metadata")
    raw_img, height, width, bits_per_pixel = load_raw_and_report(RAW_TIFF_PATH)

    #  Linearization
    print("\n Linearizing RAW values")
    lin_img = linearize(raw_img, BLACK_LEVEL, WHITE_LEVEL)

    #  Bayer pattern estimation
    print("\n Estimating Bayer pattern")
    best_pattern = estimate_bayer_pattern(lin_img)
    print("Chosen Bayer pattern:", best_pattern)

    # Visualize all Bayer patterns for comparison (for report)
    print("\n Visualizing all Bayer patterns for comparison")
    patterns_to_test = ["rggb", "bggr", "grbg", "gbrg"]
    for test_pattern in patterns_to_test:
        print(f"Processing pattern: {test_pattern}")
        # Apply camera white balance with this pattern
        wb_test = camera_white_balance_bayer(lin_img, test_pattern)
        # Demosaic with this pattern
        rgb_test = demosaic_bilinear(wb_test, test_pattern)
        # Apply brightness and gamma to make it visible
        stretched_test = stretch_histogram(rgb_test, LOW_PERCENT, HIGH_PERCENT)
        gamma_test = gamma_encode(stretched_test, DEFAULT_GAMMA)
        # Save the result
        save_png(f"bayer_pattern_{test_pattern}.png", gamma_test)

    # White balance before demosaicing

    print(" White balance before demosaicing (WB on Bayer pattern)")


    wb_camera_bayer = camera_white_balance_bayer(lin_img, best_pattern)
    wb_gray_bayer = gray_world_white_balance_bayer(lin_img, best_pattern)
    wb_white_bayer = white_world_white_balance_bayer(lin_img, best_pattern)

    #  Demosaicing after white balance
    print("\n Demosaicing from Bayer to RGB")
    rgb_camera = demosaic_bilinear(wb_camera_bayer, best_pattern)
    rgb_gray = demosaic_bilinear(wb_gray_bayer, best_pattern)
    rgb_white = demosaic_bilinear(wb_white_bayer, best_pattern)

    # Save a reference image and histogram before brightness and gamma
    save_png("before_brightness_camera.png", rgb_camera)
    save_histogram(rgb_camera, "hist_before_brightness.png")

    # Percentile values for report (before brightness stretch, before gamma)
    def get_percentiles(img):
        flat = img.reshape(-1)
        lo = np.percentile(flat, LOW_PERCENT)
        hi = np.percentile(flat, HIGH_PERCENT)
        return lo, hi

    lo_gray, hi_gray = get_percentiles(rgb_gray)
    lo_white, hi_white = get_percentiles(rgb_white)
    lo_camera, hi_camera = get_percentiles(rgb_camera)

    print("\nPercentile values per WB method before brightness stretch")
    print(f"Gray-world  : lo {lo_gray:.4f}, hi {hi_gray:.4f}")
    print(f"White-world : lo {lo_white:.4f}, hi {hi_white:.4f}")
    print(f"Camera-WB   : lo {lo_camera:.4f}, hi {hi_camera:.4f}")

    #  Brightness adjustment (histogram stretching)
    print("\n Brightness stretch using low and high percentiles")
    stretched_camera = stretch_histogram(rgb_camera, LOW_PERCENT, HIGH_PERCENT)
    stretched_gray = stretch_histogram(rgb_gray, LOW_PERCENT, HIGH_PERCENT)
    stretched_white = stretch_histogram(rgb_white, LOW_PERCENT, HIGH_PERCENT)

    # Save image after brightness stretch, before gamma
    save_png("before_gamma_camera.png", stretched_camera)

    #  Gamma encoding (non-linear)
    print("\n Gamma encoding")
    gamma_camera = gamma_encode(stretched_camera, DEFAULT_GAMMA)
    gamma_gray = gamma_encode(stretched_gray, DEFAULT_GAMMA)
    gamma_white = gamma_encode(stretched_white, DEFAULT_GAMMA)

    # Save after-gamma image and histogram
    save_png("after_gamma_camera.png", gamma_camera)
    save_histogram(gamma_camera, "hist_after_camera.png")

    # Create before and after gamma comparison for report
    save_side_by_side(
        stretched_camera,
        gamma_camera,
        "comparison_before_after_gamma.png",
        title1="Before Gamma Encoding",
        title2="After Gamma Encoding",
    )




    rgb_no_wb = demosaic_bilinear(lin_img, best_pattern)

    # Now apply white balance to the RGB image
    print("Applying white balance to RGB image")
    rgb_camera_after = camera_white_balance_rgb(rgb_no_wb)
    rgb_gray_after = gray_world_white_balance_rgb(rgb_no_wb)
    rgb_white_after = white_world_white_balance_rgb(rgb_no_wb)

    # Continue with brightness and gamma
    print("\n Brightness stretch after WB on RGB")
    stretched_camera_after = stretch_histogram(
        rgb_camera_after, LOW_PERCENT, HIGH_PERCENT
    )
    stretched_gray_after = stretch_histogram(rgb_gray_after, LOW_PERCENT, HIGH_PERCENT)
    stretched_white_after = stretch_histogram(
        rgb_white_after, LOW_PERCENT, HIGH_PERCENT
    )

    print("\n Gamma encoding after WB on RGB")
    gamma_camera_after = gamma_encode(stretched_camera_after, DEFAULT_GAMMA)
    gamma_gray_after = gamma_encode(stretched_gray_after, DEFAULT_GAMMA)
    gamma_white_after = gamma_encode(stretched_white_after, DEFAULT_GAMMA)

    # Save final images - WB after demosaicing
    save_png("final_camera.png", gamma_camera_after)
    save_png("final_gray_world.png", gamma_gray_after)
    save_png("final_white_world.png", gamma_white_after)

    # Comparison
    print("Comparison: WB before and after demosaicing")


    # Create comparison images
    save_side_by_side(
        gamma_gray,
        gamma_gray_after,
        "comparison_gray_world_before_after.png",
        title1="Gray World WB Before Demosaic",
        title2="Gray World WB After Demosaic",
    )

    save_side_by_side(
        gamma_white,
        gamma_white_after,
        "comparison_white_world_before_after.png",
        title1="White World WB Before Demosaic",
        title2="White World WB After Demosaic",
    )

    # Compression
    print("\n Compression experiments for PNG and JPEG")
    base_img = gamma_camera  # final camera-WB image

    png_path = save_png("compressed_base.png", base_img)
    jpeg95_path = save_jpeg("compressed_q95.jpg", base_img, quality=95)

    size_png = file_size(png_path)
    size_j95 = file_size(jpeg95_path)
    ratio_95 = size_png / size_j95 if size_j95 > 0 else float("inf")
    print(f"PNG size       : {size_png:,d} bytes")
    print(f"JPEG q95 size  : {size_j95:,d} bytes")
    print(f"Compression ratio for PNG and JPEG q95: {ratio_95:.2f}")

    # Lowest acceptable JPEG quality
    q_low = 85
    jpeg_low_path = save_jpeg("compressed_qLOW.jpg", base_img, quality=q_low)
    size_jlow = file_size(jpeg_low_path)
    ratio_low = size_png / size_jlow if size_jlow > 0 else float("inf")
    print(f"JPEG quality {q_low} size : {size_jlow:,d} bytes")
    print(
        f"Compression ratio for PNG and JPEG quality {q_low}: {ratio_low:.2f}"
    )

    # Saturation
    print("\n Saturation boost experiments for Problem 1.2")
    save_png("saturation_before.png", base_img)

    factors = [1.2, 1.4, 1.6, 2.0]
    for f in factors:
        sat_img = boost_saturation(base_img, f)
        save_png(f"saturation_boost_{f:.1f}.png", sat_img)

    # Summary
    print(" Summary")

    print(f"  Resolution : {width} x {height}")
    print(f"  Bit depth  : {bits_per_pixel}")
    print(f"  Bayer pattern : {best_pattern}")
    print("  Output directory :", OUTPUT_DIR)


if __name__ == "__main__":
    main()
