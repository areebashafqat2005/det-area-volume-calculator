"""
Image Area Calculator
---------------------
Give it a picture of a shape (a plot sketch, a map cutout, a drawing on paper)
and it returns the area, using determinants (shoelace formula).

Pipeline:
  1. Load image -> grayscale -> threshold (separate shape from background)
  2. Find the outline of the biggest shape
  3. Simplify the outline to its corner points
  4. Area in pixels = sum of 2x2 determinants of consecutive corners / 2
  5. Convert pixels -> real units using a known scale

Usage:
  python image_area.py plot.png --width-m 100
      (the full image width represents 100 metres)
  python image_area.py plot.png --m-per-px 0.05
      (each pixel is 0.05 metres)
  python image_area.py plot.png
      (no scale given: prints pixel area only)

Requires: numpy, opencv-python-headless
"""

import argparse
import sys

import cv2
import numpy as np


def polygon_area(points):
    """Shoelace formula: half the sum of 2x2 determinants of consecutive corners."""
    pts = np.array(points, dtype=float)
    total = 0.0
    for i in range(len(pts)):
        pair = np.array([pts[i], pts[(i + 1) % len(pts)]])
        total += np.linalg.det(pair)
    return abs(total) / 2


def find_corners(img, epsilon_frac=0.01):
    """Return (corner points, annotated image) for the largest shape."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Otsu picks the threshold automatically
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # We want the shape to be white. If the border is mostly white, the shape is dark: invert.
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    if border.mean() > 127:
        mask = cv2.bitwise_not(mask)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No shape found. Try a clearer image with good contrast.")
    biggest = max(contours, key=cv2.contourArea)

    # Reduce the smooth outline to straight-edged corners
    eps = epsilon_frac * cv2.arcLength(biggest, True)
    corners = cv2.approxPolyDP(biggest, eps, True).reshape(-1, 2)

    annotated = img.copy()
    cv2.polylines(annotated, [corners.reshape(-1, 1, 2)], True, (0, 0, 255), 3)
    for i, (x, y) in enumerate(corners):
        cv2.circle(annotated, (int(x), int(y)), 8, (0, 160, 0), -1)
        cv2.putText(annotated, str(i + 1), (int(x) + 10, int(y) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    return corners, annotated


def main():
    ap = argparse.ArgumentParser(description="Compute shape area from an image.")
    ap.add_argument("image", help="path to the image")
    ap.add_argument("--width-m", type=float,
                    help="real-world width (metres) of the whole image")
    ap.add_argument("--m-per-px", type=float, help="metres per pixel")
    ap.add_argument("--out", default="annotated.png", help="output image path")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"Could not read image: {args.image}")

    corners, annotated = find_corners(img)
    cv2.imwrite(args.out, annotated)

    area_px = polygon_area(corners)
    print(f"Corners found: {len(corners)}")
    print(f"Corner coordinates (px): {corners.tolist()}")
    print(f"Area: {area_px:,.0f} pixels^2")

    scale = args.m_per_px
    if scale is None and args.width_m:
        scale = args.width_m / img.shape[1]
    if scale:
        area_m2 = area_px * scale ** 2          # area scales with the SQUARE of length
        print(f"Scale: {scale:.5f} m/px")
        print(f"Area: {area_m2:,.1f} m^2 = {area_m2 / 4046.86:.4f} acres "
              f"= {area_m2 / 505.857:.2f} marla")
    else:
        print("No scale given, so only pixel area is shown (use --width-m or --m-per-px).")
    print(f"Annotated image saved to {args.out}")


if __name__ == "__main__":
    main()
