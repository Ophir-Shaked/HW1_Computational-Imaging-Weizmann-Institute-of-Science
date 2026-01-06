README — HW1: RAW Image Processing Pipeline

Course: Computational Imaging
Assignment: HW1 — Problem 1.1

This project implements the full image formation and development pipeline, starting from a RAW sensor measurement and ending with a display-ready RGB image, as required in Homework 1 of the Computational Imaging course at the Weizmann Institute of Science.

The pipeline begins with loading the RAW sensor data (campus.NEF) and converting it into a linear intensity representation that preserves the original sensor measurements. The Bayer pattern of the image sensor is then detected, defining how color information is spatially sampled across the sensor grid.

Next, the system performs demosaicing, reconstructing a full-resolution RGB image from the sparsely sampled Bayer data. Several white balance methods are applied to correct color bias introduced by the scene illumination, followed by histogram stretching to improve contrast and better utilize the available dynamic range.

The image is then processed using gamma encoding, mapping linear intensities into a perceptually uniform domain suitable for display. Additional post-processing stages include saturation adjustment for color enhancement and JPEG compression for efficient storage and visualization.

Together, these stages form a complete RAW-to-RGB image development pipeline that reflects the physical and computational processes used in real-world digital imaging systems.

All generated images are automatically saved to the outputs/ directory.

1. Code Files Included
main.py
raw_io.py
bayer.py
white_balance.py
demosaic.py
tone_mapping.py
saturation.py
plots.py
compression.py
config.py
README.md


Each module implements one stage of the ISP pipeline.

2. Required External Tools

The assignment specifies using dcraw to obtain RAW metadata and generate a .tiff.
Install it and run the following commands in order:

Step 1 — Metadata extraction (DO NOT use this TIFF)
dcraw -4 -d -v -w -T campus.NEF


Record the printed values:

BLACK_LEVEL

WHITE_LEVEL

R_SCALE, G_SCALE, B_SCALE

These must appear in your report and in config.py.

Step 2 — Produce the TIFF used by the pipeline
dcraw -4 -D -T campus.NEF


This creates campus.tiff — the input to the Python code.

3. Installation
pip install numpy scipy scikit-image matplotlib


No additional packages are required.

4. Configuration

Open config.py and fill in the recorded values:

RAW_TIFF_PATH = "campus.tiff"

BLACK_LEVEL = <value>
WHITE_LEVEL = <value>

R_SCALE = <value>
G_SCALE = <value>
B_SCALE = <value>

DEFAULT_GAMMA = 2.2  # as required
LOW_PERCENT  = 5.0   # recommended
HIGH_PERCENT = 95.0


OUTPUT_DIR = "outputs" is created automatically.

5. Running the Pipeline
python main.py


The script prints progress markers for each required stage and saves all images.

6. Pipeline Description (exactly as required in the assignment)
1) Python initials

Load the TIFF using skimage.io.imread

Print:

Image width, height

Bits per pixel (derived from max value)

Original data type

Convert to double precision (float64)

2) Linearization

Normalize RAW sensor values to [0,1]:

(img - BLACK_LEVEL) / (WHITE_LEVEL - BLACK_LEVEL)


Clip to the valid range.

3) Bayer Pattern Identification

Test the four legal CFA patterns:

rggb, grbg, bggr, gbrg


Select the correct one by comparing channel statistics.
Save a preview image for each pattern to visually justify the choice.

4) White Balancing

Implement all three algorithms required in the assignment:

Method	Purpose	Notes
White-World	Assumes brightest pixel is white	Equalizes max channel
Gray-World	Assumes world average is gray	Equalizes means
Camera WB	Uses scales from dcraw	Camera-specific recovery

All are applied before demosaicing (mandatory).
A second application after demosaicing is included for comparison.

5) Demosaicing

Perform bilinear interpolation to convert the mosaiced image into RGB.

6) Brightness Adjustment (Histogram Stretch)

Find two percentiles:

LOW_PERCENT  (default 5%)
HIGH_PERCENT (default 95%)


Rescale intensities so that these values become 0 and 1 respectively.

7) Gamma Encoding (Display Mapping)

Apply:

I_out = I_in^(1/gamma)


Generate:

Image before gamma

Image after gamma

Histogram comparison

8) JPEG Compression (Problem 1.2 — Part A)

Save:

PNG reference

JPEG at quality 95

JPEG at lowest acceptable quality

Compute compression ratios and report them.

9) Saturation Boost (Problem 1.2 — Part B)

Convert RGB to HSV, scale saturation, convert back.

Generate at least 4 boosted versions for different factors.

7. Output Files Produced

After running main.py, the folder:

outputs/


contains:

Bayer pattern preview images (4)

White balance results:

White-world

Gray-world

Camera WB

(Before and after demosaicing)

Histograms before/after stretching and gamma

Gamma comparison images

PNG + JPEG compression outputs

Saturation boosted images

