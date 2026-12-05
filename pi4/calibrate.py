#!/usr/bin/env python3
# =====================================================
# Author: Stephen Newcomb
# Date: 2026-10-12
# Last Updated: 2026-10-12
#
# Program Description:
#     Camera calibration for the wide-angle lens from photos of
# a ChArUco board. Writes the camera matrix + distortion to
# ~/mvm/calib, plus one undistorted photo as a visual check.
#
# Additional notes:
#     python3 calibrate.py ~/cal (a folder of .jpg photos of the
# board). The files in pi4/calib came from 25 photos.
# =====================================================

import glob
import os
import sys

import cv2
import numpy as np

PHOTO_DIR = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/cal")
OUT_DIR = os.path.expanduser("~/mvm/calib")
SQUARE_M, MARKER_M = 0.025, 0.018
MIN_CORNERS = 12
GRID_X, GRID_Y = 6, 4

# 5x5 dict so the board ids never clash with the 4x4 car / floor markers
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
board = cv2.aruco.CharucoBoard((7, 9), SQUARE_M, MARKER_M, dictionary)
params = cv2.aruco.DetectorParameters()
params.minMarkerPerimeterRate = 0.01
detector = cv2.aruco.CharucoDetector(board, cv2.aruco.CharucoParameters(), params)


def main():
    paths = sorted(glob.glob(os.path.join(PHOTO_DIR, "*.jpg")))
    if not paths:
        sys.exit(f"No .jpg files in {PHOTO_DIR}")

    obj_pts, img_pts, used = [], [], []
    size = None
    coverage = np.zeros((GRID_Y, GRID_X), int)

    print(f"Checking {len(paths)} photos in {PHOTO_DIR}\n")
    for p in paths:
        gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"  {os.path.basename(p):14s} unreadable, skipped")
            continue
        h, w = gray.shape
        if size is None:
            size = (w, h)
        elif size != (w, h):
            print(f"  {os.path.basename(p):14s} different size {w}x{h}, skipped")
            continue

        corners, ids, _, _ = detector.detectBoard(gray)
        n = 0 if ids is None else len(ids)
        if n < MIN_CORNERS:
            print(f"  {os.path.basename(p):14s} {n:2d}/48 corners  -> skipped")
            continue

        op, ip = board.matchImagePoints(corners, ids)
        obj_pts.append(op)
        img_pts.append(ip)
        used.append(p)
        for x, y in corners.reshape(-1, 2):
            coverage[min(int(y / h * GRID_Y), GRID_Y - 1),
                     min(int(x / w * GRID_X), GRID_X - 1)] += 1
        print(f"  {os.path.basename(p):14s} {n:2d}/48 corners  ok")

    print(f"\nUsable photos: {len(used)}")
    if len(used) < 10:
        sys.exit("Need at least 10 usable photos. Take more and rerun.")

    flags = cv2.CALIB_RATIONAL_MODEL
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_pts, img_pts, size, None, None, flags=flags)

    print("\nPer-photo error (pixels):")
    worst = []
    for p, op, ip, rv, tv in zip(used, obj_pts, img_pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(op, rv, tv, K, dist)
        diff = proj.reshape(-1, 2) - ip.reshape(-1, 2)
        err = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))
        worst.append((err, os.path.basename(p)))
    for err, name in sorted(worst, reverse=True)[:5]:
        print(f"  {name:14s} {err:.2f}")

    print(f"\nOverall error (RMS): {rms:.3f} px  "
          f"({'good' if rms < 1.0 else 'OK' if rms < 2.0 else 'high - retake'})")

    print("\nCoverage (board corners seen per area of the frame; 0 = gap):")
    for row in coverage:
        print("  " + " ".join(f"{v:4d}" for v in row))
    gaps = int((coverage == 0).sum())
    if gaps:
        print(f"  {gaps} empty area(s): take a few more shots there for best accuracy.")

    os.makedirs(OUT_DIR, exist_ok=True)
    w, h = size
    save(os.path.join(OUT_DIR, f"camera_{w}x{h}.yaml"), K, dist, size, rms, len(used))
    K_half = K.copy()
    K_half[:2] *= 0.5
    save(os.path.join(OUT_DIR, f"camera_{w // 2}x{h // 2}.yaml"),
         K_half, dist, (w // 2, h // 2), rms, len(used))

    img = cv2.imread(used[0])
    newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, size, 0)
    cv2.imwrite(os.path.join(OUT_DIR, "undistort_check.jpg"),
                cv2.resize(cv2.undistort(img, K, dist, None, newK), (w // 2, h // 2)))

    print(f"\nSaved to {OUT_DIR}:")
    for f in sorted(os.listdir(OUT_DIR)):
        print("  " + f)


def save(path, K, dist, size, rms, n):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_WRITE)
    fs.write("image_width", size[0])
    fs.write("image_height", size[1])
    fs.write("camera_matrix", K)
    fs.write("dist_coeffs", dist)
    fs.write("rms_px", rms)
    fs.write("photos_used", n)
    fs.write("lens_position", 0.33)
    fs.release()


if __name__ == "__main__":
    main()
