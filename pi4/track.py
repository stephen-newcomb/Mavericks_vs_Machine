#!/usr/bin/env python3
# =====================================================
# Author: Stephen Newcomb
# Date: 2026-10-12
# Last Updated: 2026-10-25
#
# Program Description:
#     Live tracker on the pi4 ceiling camera (Camera Module 3
# Wide NoIR + 940 nm IR light): finds the ArUco markers on both
# cars and the floor, converts pixels to floor meters, finds the
# reflective tape on the Nerf blaster (aim direction), and
# publishes it all to the pi3 over ZeroMQ.
#
# Additional notes:
#     Run python3 track.py --setup once (cars parked, IR on) to
# learn the floor, then python3 track.py --pub. Reads the
# calibration from ~/mvm/calib/ (copies in pi4/calib).
# =====================================================

import argparse
import json
import math
import os
import time

import cv2
import numpy as np

CALIB = os.path.expanduser("~/mvm/calib/camera_2304x1296.yaml")
FLOOR = os.path.expanduser("~/mvm/calib/floor.yaml")
SNAP_DIR = os.path.expanduser("~/mvm/logs")
W, H = 2304, 1296
EXPOSURE_US, GAIN, LENS_POS = 3000, 8.0, 0.33
FLOOR_IDS, FLOOR_SIZE = range(10, 16), 0.18
CARS = {0: "Machine", 1: "Mavericks"}
CAR_SIZE = 0.12
PUB_PORT = 5556

aruco = cv2.aruco
# ARUCO MARKERS (DICT 4X4_50): 0 = MACHINE, 1 = MAVERICKS, 10-15 = FLOOR
detector = aruco.ArucoDetector(aruco.getPredefinedDictionary(aruco.DICT_4X4_50),
                               aruco.DetectorParameters())


def load_calib():
    fs = cv2.FileStorage(CALIB, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise SystemExit(f"Missing {CALIB}. Run calibrate.py first.")
    return fs.getNode("camera_matrix").mat(), fs.getNode("dist_coeffs").mat()


def square_obj(size):
    s = size / 2
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float32)


def marker_pose(corners, size, K, dist):
    ok, rv, tv = cv2.solvePnP(square_obj(size), corners.reshape(4, 2), K, dist,
                              flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return (cv2.Rodrigues(rv)[0], tv.reshape(3)) if ok else (None, None)


def detect(gray):
    corners, ids, _ = detector.detectMarkers(gray)
    return {} if ids is None else {int(i): c for i, c in zip(ids.ravel(), corners)}


# subpixel corners, otherwise the pose erors add up at the far end of the garage
SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.01)
ROI = 180
FULL_SEARCH_EVERY, FULL_SEARCH_EVERY_LOST, LOST_AFTER = 3, 40, 1.0
MACHINE = 0


def full_search_due(n, now, seen_t, last):
    missing = [cid for cid in CARS if cid not in last]
    if not missing:
        return False
    recent = any(cid == MACHINE or now - seen_t[cid] < LOST_AFTER for cid in missing)
    return n % (FULL_SEARCH_EVERY if recent else FULL_SEARCH_EVERY_LOST) == 0


def find_cars(gray, small, last, full_search):
    found = {}
    for cid, (cx, cy) in last.items():
        x0, y0 = max(0, int(cx) - ROI), max(0, int(cy) - ROI)
        crop = gray[y0:y0 + 2 * ROI, x0:x0 + 2 * ROI]
        hit = detect(crop).get(cid)
        if hit is not None:
            found[cid] = hit + np.array([x0, y0], np.float32)
    if full_search and any(c not in found for c in CARS):
        for cid, c in detect(small).items():
            if cid in CARS and cid not in found:
                pts = (c.reshape(4, 1, 2) * 2).astype(np.float32)
                cv2.cornerSubPix(gray, pts, (5, 5), (-1, -1), SUBPIX)
                found[cid] = pts.reshape(1, 4, 2)
    return found


# --setup: floor markers -> camera-to-floor transform (floor.yaml)
def setup_floor(frames, K, dist):
    pts, seen = [], {}
    for gray in frames:
        for mid, c in detect(gray).items():
            if mid in FLOOR_IDS:
                R, t = marker_pose(c, FLOOR_SIZE, K, dist)
                if R is not None:
                    seen.setdefault(mid, []).append(t)
                    pts += [R @ p + t for p in square_obj(FLOOR_SIZE)]
    if len(seen) < 3:
        raise SystemExit(f"Saw floor markers {sorted(seen)}; need at least 3. "
                         "Check they're uncovered and the IR light is on.")
    pts = np.array(pts)
    centroid = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - centroid)
    n = vt[2] if vt[2][2] < 0 else -vt[2]
    origin_id = min(seen)
    origin = np.mean(seen[origin_id], 0)
    origin -= n * np.dot(origin - centroid, n)
    x = np.array([1.0, 0, 0]) - n * n[0]
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    R_fc = np.vstack([x, y, n])
    height = abs(np.dot(-centroid, n))
    resid = np.abs((pts - centroid) @ n)

    fs = cv2.FileStorage(FLOOR, cv2.FILE_STORAGE_WRITE)
    fs.write("R_floor_from_cam", R_fc)
    fs.write("origin_cam", origin.reshape(3, 1))
    fs.write("origin_marker", origin_id)
    fs.write("camera_height_m", float(height))
    fs.release()

    print(f"Floor markers seen: {sorted(seen)}  (origin = marker {origin_id})")
    print(f"Camera height above floor: {height:.2f} m ({height / 0.3048:.1f} ft)")
    print(f"Floor flatness (max corner off-plane): {resid.max() * 100:.1f} cm")
    for mid in sorted(seen):
        p = R_fc @ (np.mean(seen[mid], 0) - origin)
        print(f"  marker {mid}: x={p[0]:+.2f} m  y={p[1]:+.2f} m")
    print(f"Saved {FLOOR}")


def pixel_to_floor(px, K, dist, R_fc, origin, height):
    n = cv2.undistortPoints(np.array([[px]], np.float32), K, dist).reshape(2)
    d = R_fc @ np.array([n[0], n[1], 1.0])
    c = R_fc @ (-origin)
    lam = (height - c[2]) / d[2]
    return c + lam * d


def load_floor():
    fs = cv2.FileStorage(FLOOR, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise SystemExit(f"Missing {FLOOR}. Run: python3 track.py --setup")
    return fs.getNode("R_floor_from_cam").mat(), fs.getNode("origin_cam").mat().reshape(3)


# NERF BLASTER = RETROREFLECTIVE TAPE, BRIGHT BLOBS UNDER THE IR LIGHT
BLOB_CONTRAST = 150
BLASTER_HEIGHT = 0.6
SHOOTER_SIDE = "top"


def bright_blobs(small, markers):
    diff = cv2.subtract(small, cv2.blur(small, (31, 31)))
    _, th = cv2.threshold(diff, BLOB_CONTRAST, 255, cv2.THRESH_BINARY)
    for c in markers.values():
        q = c.reshape(4, 2) / 2
        q = q.mean(0) + (q - q.mean(0)) * 1.8
        cv2.fillConvexPoly(th, q.astype(np.int32), 0)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        a = cv2.countNonZero(th[y:y + h, x:x + w])
        if 2 <= a <= 400:
            peak = int(diff[y:y + h, x:x + w].max())
            out.append((a, ((x + w / 2) * 2, (y + h / 2) * 2), peak))
    return sorted(out, key=lambda b: (b[0], b[2]), reverse=True)


def frame_source(args):
    if args.image:
        img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise SystemExit(f"Can't read {args.image}")
        img = cv2.resize(img, (W, H))
        while True:
            yield img
    from picamera2 import Picamera2
    cam = Picamera2()
    cam.configure(cam.create_video_configuration(
        main={"size": (W, H), "format": "YUV420"}, buffer_count=4))
    cam.set_controls({"AeEnable": False, "ExposureTime": EXPOSURE_US,
                      "AnalogueGain": GAIN, "AfMode": 0, "LensPosition": LENS_POS})
    cam.start()
    time.sleep(0.5)
    try:
        while True:
            yield cam.capture_array("main")[:H, :W]
    finally:
        cam.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", action="store_true")
    ap.add_argument("--snap", action="store_true")
    ap.add_argument("--image")
    ap.add_argument("--debug", action="store_true", help="show bright-spot strengths")
    ap.add_argument("--log", action="store_true", help="save every frame to ~/mvm/logs/run_<time>.csv")
    ap.add_argument("--pub", nargs="?", const=PUB_PORT, type=int, metavar="PORT",
                    help=f"publish every frame as JSON on this ZeroMQ PUB port (default {PUB_PORT})")
    args = ap.parse_args()

    K, dist = load_calib()
    frames = frame_source(args)

    if args.setup:
        setup_floor([next(frames) for _ in range(10)], K, dist)
        return

    R_fc, origin = load_floor()
    print("Learning fixed bright spots for 1 s - keep the blaster out of view...")
    seen = []
    for _ in range(1 if args.image else 30):
        f = next(frames)
        f_cars = {k: v for k, v in detect(f).items() if k in CARS}
        f_small = cv2.resize(f, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
        seen += [p for _, p, _ in bright_blobs(f_small, f_cars)]
    static = []
    need = 1 if args.image else 10
    for p in seen:
        if all(math.dist(p, s) > 15 for s in static) and \
                sum(math.dist(p, q) <= 15 for q in seen) >= need:
            static.append(p)
    print(f"Ignoring {len(static)} fixed bright spots (cone collars etc.)")
    print("Tracking. Ctrl+C to stop.\n")

    log = None
    if args.log:
        os.makedirs(SNAP_DIR, exist_ok=True)
        path = os.path.join(SNAP_DIR, time.strftime("run_%Y%m%d_%H%M%S.csv"))
        log = open(path, "w", buffering=1)
        log.write("t,fps,m_x,m_y,m_hdg,v_x,v_y,v_hdg,b_x,b_y,b_aim,b_dots\n")
        print(f"Logging to {path}")

    pub = None
    if args.pub:
        import zmq
        # telemetry to the pi3, one json message per frame
        pub = zmq.Context.instance().socket(zmq.PUB)
        pub.setsockopt(zmq.SNDHWM, 4)
        pub.bind(f"tcp://*:{args.pub}")
        print(f"Publishing telemetry on port {args.pub}")

    last, n, fps = {}, 0, 0.0
    t_start = time.time()
    seen_t = {cid: t_start for cid in CARS}
    t_prev = last_print = last_snap = time.time()
    for gray in frames:
        small = cv2.resize(gray, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
        t_frame = time.time()
        cars = find_cars(gray, small, last, full_search=(
            n % FULL_SEARCH_EVERY == 0 if args.image else full_search_due(n, t_frame, seen_t, last)))
        last = {cid: c.reshape(4, 2).mean(0) for cid, c in cars.items()}
        n += 1
        now = time.time()
        for cid in cars:
            seen_t[cid] = now
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if n > 1 else 0.0
        t_prev = now

        out, row, tel = [], {}, {}
        for cid, name in CARS.items():
            if cid in cars:
                R, t = marker_pose(cars[cid], CAR_SIZE, K, dist)
                p = R_fc @ (t - origin)
                fwd = R_fc @ R @ np.array([0, 1.0, 0])
                hdg = math.degrees(math.atan2(fwd[1], fwd[0]))
                out.append(f"{name}: x={p[0]:+.2f} y={p[1]:+.2f} hdg={hdg:+4.0f}°")
                row[cid] = f"{p[0]:.3f},{p[1]:.3f},{hdg:.1f}"
                tel[cid] = [round(float(p[0]), 4), round(float(p[1]), 4), round(hdg, 2)]
            else:
                out.append(f"{name}: --")
        blobs = [b for b in bright_blobs(small, cars)
                 if all(math.dist(b[1], s) > 15 for s in static)]
        if len(blobs) >= 2:
            (_, p1, _), (_, p2, _) = sorted(blobs[:2], key=lambda b: b[1][1],
                                            reverse=(SHOOTER_SIDE == "top"))
            m = pixel_to_floor(p1, K, dist, R_fc, origin, BLASTER_HEIGHT)
            r = pixel_to_floor(p2, K, dist, R_fc, origin, BLASTER_HEIGHT)
            aim = math.degrees(math.atan2(m[1] - r[1], m[0] - r[0]))
            out.append(f"Blaster: x={m[0]:+.2f} y={m[1]:+.2f} aim={aim:+4.0f}°")
            row["b"] = f"{m[0]:.3f},{m[1]:.3f},{aim:.1f}"
            tel["b"] = [round(float(m[0]), 4), round(float(m[1]), 4), round(aim, 2)]
        else:
            out.append(f"Blaster: -- ({len(blobs)} dot{'s' * (len(blobs) != 1)})")
        if args.debug:
            out.append("spots(area,contrast)=" + " ".join(
                f"{a},{c}" for a, _, c in blobs[:4]))

        if pub:
            pub.send_string(json.dumps({"n": n, "t": now, "m": tel.get(0), "v": tel.get(1),
                                        "b": tel.get("b")}))
        if log:
            log.write(f"{now - t_start:.3f},{fps:.1f},{row.get(0, ',,')},{row.get(1, ',,')},"
                      f"{row.get('b', ',,')},{len(blobs)}\n")

        if now - last_print >= 0.5 or args.image:
            print(f"[{fps:4.1f} fps]  " + "  |  ".join(out), flush=True)
            last_print = now
        if args.snap and now - last_snap >= 2:
            os.makedirs(SNAP_DIR, exist_ok=True)
            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            if cars:
                aruco.drawDetectedMarkers(vis, list(cars.values()),
                                          np.array(list(cars))[:, None])
            for _, p, _ in blobs[:2]:
                cv2.circle(vis, (int(p[0]), int(p[1])), 20, (0, 0, 255), 3)
            cv2.imwrite(os.path.join(SNAP_DIR, "track_snap.jpg"), vis)
            last_snap = now
        if args.image:
            break

if __name__ == "__main__":
    main()
