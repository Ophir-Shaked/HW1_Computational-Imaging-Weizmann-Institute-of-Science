import numpy as np


def channel_means(bayer_img, pattern):
    img = bayer_img  # work on the original RAW

    # Each pattern defines where R,G,B appear in a 2x2 repeating block
    if pattern == "rggb":
        R = img[0::2, 0::2]  # even rows, even cols → red
        G1 = img[0::2, 1::2]  # green position #1
        G2 = img[1::2, 0::2]  # green position #2
        B = img[1::2, 1::2]  # blue

    elif pattern == "grbg":
        G1 = img[0::2, 0::2]  # top-left is green in this layout
        R = img[0::2, 1::2]
        B = img[1::2, 0::2]
        G2 = img[1::2, 1::2]

    elif pattern == "bggr":
        B = img[0::2, 0::2]  # blue starts in top-left here
        G1 = img[0::2, 1::2]
        G2 = img[1::2, 0::2]
        R = img[1::2, 1::2]


    elif pattern == "gbrg":
        G1 = img[0::2, 0::2]  # top-left is green
        B = img[0::2, 1::2]  # top-right is blue
        R = img[1::2, 0::2]  # bottom-left is red
        G2 = img[1::2, 1::2]  # bottom-right is green

    else:
        raise ValueError("Unknown Bayer pattern: {}".format(pattern))

    # Two separate green positions must be merged before computing a single mean
    G = np.concatenate([G1.ravel(), G2.ravel()])

    mean_r = float(np.mean(R))
    mean_g = float(np.mean(G))
    mean_b = float(np.mean(B))

    return mean_r, mean_g, mean_b


def estimate_bayer_pattern(bayer_img):

    patterns = ["rggb", "grbg", "bggr", "gbrg"]  # only valid CFA permutations

    best_pattern = None
    best_score = None

    print("Bayer pattern check")
    for p in patterns:
        mean_r, mean_g, mean_b = channel_means(bayer_img, p)


        score = mean_r - mean_b

        print(
            f"{p:4s}  mean R={mean_r:.4f}, "
            f"G={mean_g:.4f}, B={mean_b:.4f}, score(R-B)={score:.4f}"
        )

        # pick the pattern with the highest score
        if best_score is None or score > best_score:
            best_score = score
            best_pattern = p

    print("Chosen Bayer pattern:", best_pattern)
    return best_pattern
