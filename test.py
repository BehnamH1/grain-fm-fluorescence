"""
Test a trained U-Net model on the test patches with the grain pixel error.

The output image of the model is compared with the label image pixel by pixel.
Grain pixels are the kernel pixels of the label image, FM or wheat, and the
background is excluded. A grain pixel is in error when it is FM in one image and
not in the other, so the measure counts both missed FM and wheat marked as FM.
The grain pixel error is the pixels in error over all grain pixels, pooled over
the test patches, in percent.

The label images come from the UV glow of the stained kernels, not from tracing
by hand, so they are not exact, and a perfect match is not possible.

    python test.py                                            model and split of the paper (13.13%)
    python test.py --model outputs/checkpoints/best_model.pth --split outputs/split.csv

Output (outputs/test/): test_results.csv, test_summary.txt
"""
import argparse
import csv
import os

import cv2

from model import grain_pixel_error, load_model, predict_image

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "datasets", "labeled")


def test_model(model, names, out_dir):
    """Grain pixel error of the model on the named patches; writes the results to out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    rows, wrong, grain = [], 0, 0
    for n in names:
        out = predict_image(model, cv2.imread(os.path.join(LAB, "input_a", n)))
        label = cv2.imread(os.path.join(LAB, "label", n))
        e, g = grain_pixel_error(out, label)
        wrong, grain = wrong + e, grain + g
        rows.append([n, g, e, round(100 * e / max(g, 1), 2)])
    with open(os.path.join(out_dir, "test_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "grain_pixels", "pixels_in_error", "grain_pixel_error_pct"])
        w.writerows(rows)
    msg = f"test set, {len(rows)} patches: grain pixel error {100 * wrong / grain:.2f}%"
    open(os.path.join(out_dir, "test_summary.txt"), "w").write(msg + "\n")
    print(msg)
    return 100 * wrong / grain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "models", "unet_best_model.pth"))
    ap.add_argument("--split", default=os.path.join(LAB, "paper_split.csv"),
                    help="split file with columns image and split (default: the split of the paper)")
    args = ap.parse_args()
    test = sorted(r["image"] for r in csv.DictReader(open(args.split)) if r["split"] == "test")
    test_model(load_model(args.model), test, os.path.join(HERE, "outputs", "test"))


if __name__ == "__main__":
    main()
