#!/opt/axol/uv/tools/almond-axol/bin/python
"""Find ArUco tags (DICT_4X4_50, IDs 1 and 2) with Axol's ZED cameras.

Only reads cameras. It never moves the arms. Run on the robot:

    ~/106A_Cal/find_aruco.py                     # all cameras, look for 5 s
    ~/106A_Cal/find_aruco.py --live              # keep looking, Ctrl+C to stop
    ~/106A_Cal/find_aruco.py --camera overhead   # one camera (name or serial)
    ~/106A_Cal/find_aruco.py --size 0.05         # also print position (m); 0.05 = 5 cm tag

--size is the edge of the tag's black square, in metres. Position is in the
camera frame: x right, y down, z away from the lens.

Stereo cameras (the overhead ZED X Mini) also measure each tag's position from
stereo depth, with no --size needed: the median 3D point over the tag's face,
in the left lens's frame. --depth-mode picks the ZED depth model.
Annotated pictures are saved in ~/106A_Cal/aruco_out/. Camera names come from
~/teleop.json; the serial is always printed too.
"""

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyzed.sl as sl

OUT = Path(__file__).resolve().parent / "aruco_out"
try:  # overhead camera -> robot frame, if calibrated
    from camera_robot import to_robot
except (OSError, ValueError, KeyError):
    to_robot = None
try:  # robot z = 0 height above the floor, from mount_calib.py
    FLOOR = json.loads((Path(__file__).resolve().parent / "camera_to_robot.json")
                       .read_text())["floor"]["robot_origin_above_floor_m"]
except (OSError, ValueError, KeyError):
    FLOOR = None
CAMERAS = Path.home() / "teleop.json"
WARMUP_FRAMES = 25  # auto-exposure settles


def camera_names():
    try:
        serials = json.loads(CAMERAS.read_text())["cameras"]
        return {int(s): name for name, s in serials.items() if s}
    except (OSError, ValueError, KeyError):
        return {}


class Camera:
    def __init__(self, serial, name, resolution, stereo=False, depth_mode="NEURAL"):
        """stereo: a ZED X / X Mini (two lenses); the left lens is used."""
        self.serial, self.name, self.stereo = serial, name, stereo
        self.frames, self.mat = 0, sl.Mat()
        params = sl.InitParameters() if stereo else sl.InitParametersOne()
        params.set_from_serial_number(serial)
        params.camera_resolution = getattr(sl.RESOLUTION, resolution)
        params.camera_fps = 30
        params.async_grab_camera_recovery = True
        if stereo:
            params.depth_mode = getattr(sl.DEPTH_MODE, depth_mode)
            params.coordinate_units = sl.UNIT.METER
            params.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE  # x right, y down, z out
            self.xyz = sl.Mat()
        self.cloud = None
        self.zed = sl.Camera() if stereo else sl.CameraOne()
        err = self.zed.open(params)
        if err != sl.ERROR_CODE.SUCCESS:
            raise ConnectionError(err)
        c = self.zed.get_camera_information().camera_configuration.calibration_parameters
        if stereo:
            c = c.left_cam
        # retrieve_image() is rectified, so distortion is zero.
        self.K = np.array([[c.fx, 0, c.cx], [0, c.fy, c.cy], [0, 0, 1]], float)

    def read(self):
        if self.zed.grab() != sl.ERROR_CODE.SUCCESS:
            return None
        self.frames += 1
        if self.frames <= WARMUP_FRAMES:
            return None
        got = (self.zed.retrieve_image(self.mat, sl.VIEW.LEFT) if self.stereo
               else self.zed.retrieve_image(self.mat))
        if got != sl.ERROR_CODE.SUCCESS:
            return None
        if self.stereo:
            ok = self.zed.retrieve_measure(self.xyz, sl.MEASURE.XYZ) == sl.ERROR_CODE.SUCCESS
            self.cloud = self.xyz.get_data()[:, :, :3].copy() if ok else None
        return cv2.cvtColor(self.mat.get_data(), cv2.COLOR_BGRA2BGR)


def stereo_position(cloud, corners):
    """Median XYZ (m) of the stereo points inside the tag, and how many there were."""
    h, w = cloud.shape[:2]
    x0, y0 = np.floor(corners.min(0)).astype(int).clip(0, [w - 1, h - 1])
    x1, y1 = np.ceil(corners.max(0)).astype(int).clip(0, [w - 1, h - 1])
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    cv2.fillConvexPoly(mask, np.round(corners - [x0, y0]).astype(np.int32), 1)
    pts = cloud[y0:y1 + 1, x0:x1 + 1][mask.astype(bool)]
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) < 5:
        return None, len(pts)
    return np.median(pts, axis=0), len(pts)


def tag_position(corners, size, K):
    h = size / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
    ok, _, t = cv2.solvePnP(obj, corners, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return t.ravel() if ok else None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ids", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--camera", help="camera name or serial (default: all)")
    ap.add_argument("--size", type=float, help="tag edge length in metres")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--scale", type=float, default=2.0, help="enlarge before detecting")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--depth-mode", default="NEURAL",
                    choices=["NEURAL", "NEURAL_LIGHT", "NEURAL_PLUS", "ULTRA", "QUALITY",
                             "PERFORMANCE"], help="ZED stereo depth model (default NEURAL)")
    ap.add_argument("--resolution", choices=["SVGA", "HD1080", "HD1200"], default="HD1200")
    args = ap.parse_args()
    if args.scale <= 0:
        ap.error("--scale must be positive")
    if args.size is not None and args.size <= 0:
        ap.error("--size must be positive")

    def stop(*_):  # SIGTERM closes the cameras too
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)

    names = camera_names()
    # Mono ZED X One cameras, plus stereo ZED X / X Mini (e.g. the overhead).
    stereo = {int(d.serial_number) for d in sl.Camera.get_device_list()}
    serials = sorted({int(d.serial_number) for d in sl.CameraOne.get_device_list()} | stereo)
    if len(names) and stereo and "overhead" not in {names.get(s) for s in serials}:
        # teleop.json may still list an old overhead serial; a lone stereo camera is it.
        if len(stereo) == 1:
            names[next(iter(stereo))] = "overhead"
    if args.camera:
        serials = [s for s in serials if args.camera in (str(s), names.get(s))]
    if not serials:
        sys.exit("No matching camera found. Check the cables and zed_x_daemon.")

    # Small tags: accept tiny outlines, and detect on an enlarged image.
    detector_params = cv2.aruco.DetectorParameters()
    detector_params.minMarkerPerimeterRate = 0.015
    detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
        detector_params,
    )
    OUT.mkdir(exist_ok=True)
    # seen: id -> {camera: frames it was detected in}. A count of 1 or 2 may be
    # a misread; a tag really in view is seen in most frames.
    cams, seen, last_print, pictures, stereo_hits = [], {}, {}, {}, {}
    try:
        for s in serials:
            label = f"{names.get(s, 'camera')} ({s})"
            try:
                cams.append(Camera(s, names.get(s, "camera"), args.resolution, s in stereo,
                                   args.depth_mode))
                print(f"Opened {label}", flush=True)
            except ConnectionError as e:
                print(f"Could not open {label}: {e}. Is teleop or the panel using it?")
        if not cams:
            sys.exit(1)
        print(f"Looking for IDs {args.ids}...", flush=True)
        end = time.monotonic() + args.seconds
        deadline = time.monotonic() + args.seconds + 15  # cap if frames never come
        ready = False
        while args.live or time.monotonic() < (end if ready else deadline):
            for cam in cams:
                img = cam.read()
                if img is None:
                    continue
                if not ready:
                    ready, end = True, time.monotonic() + args.seconds
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                if args.scale != 1:
                    gray = cv2.resize(gray, None, fx=args.scale, fy=args.scale,
                                      interpolation=cv2.INTER_CUBIC)
                corners, ids, _ = detector.detectMarkers(gray)
                hits = []
                for c, i in zip(corners, [] if ids is None else ids.ravel()):
                    i = int(i)
                    c = (c.reshape(4, 2) + 0.5) / args.scale - 0.5
                    if i not in args.ids:
                        continue
                    hits.append((i, c))
                    key = f"{cam.name} ({cam.serial})"
                    counts = seen.setdefault(i, {})
                    counts[key] = counts.get(key, 0) + 1
                    xyz = None
                    if cam.cloud is not None:
                        xyz, npts = stereo_position(cam.cloud, c)
                        if xyz is not None:
                            stereo_hits.setdefault((i, key), []).append(xyz)
                    now = time.monotonic()
                    if now - last_print.get((cam.serial, i), -9) < 0.5:
                        continue
                    last_print[cam.serial, i] = now
                    u, v = c.mean(axis=0)
                    line = f"ID {i}  {cam.name} ({cam.serial})  pixel ({u:.0f}, {v:.0f})"
                    if xyz is not None:
                        line += (f"  stereo x {xyz[0]:+.3f} y {xyz[1]:+.3f} z {xyz[2]:+.3f} m"
                                 f"  distance {np.linalg.norm(xyz):.3f} m ({npts} pts)")
                    elif cam.stereo:
                        line += "  stereo: no depth on the tag"
                    if args.size:
                        t = tag_position(c.astype(float), args.size, cam.K)
                        if t is not None:
                            line += (f"  tag-size x {t[0]:+.3f} y {t[1]:+.3f} z {t[2]:+.3f} m"
                                     f"  distance {np.linalg.norm(t):.3f} m")
                    print(line, flush=True)
                # Keep the frame with the most target tags.
                best = pictures.get(cam.serial)
                if best is None or len(hits) >= best[0]:
                    if hits:
                        cv2.aruco.drawDetectedMarkers(
                            img, [c.reshape(1, 4, 2).astype(np.float32) for _, c in hits],
                            np.array([[i] for i, _ in hits]),
                        )
                    pictures[cam.serial] = (len(hits), cam.name, img)
    except KeyboardInterrupt:
        print()
    finally:
        for cam in cams:
            cam.zed.close()

    for serial, (_, name, img) in pictures.items():
        path = OUT / f"{name}_{serial}.jpg"
        cv2.imwrite(str(path), img)
        print(f"Saved {path}")
    for cam in cams:
        if cam.serial not in pictures:
            print(f"No frames from {cam.name} ({cam.serial})")
    for i in args.ids:
        print(f"ID {i}: " + (", ".join(f"{k} x{n}" for k, n in seen[i].items()) if i in seen else "NOT FOUND"))
    for (i, key), xs in sorted(stereo_hits.items()):
        xs = np.array(xs)
        m, sd = np.median(xs, 0), xs.std(0) * 1000
        print(f"ID {i} stereo, {key}: x {m[0]:+.3f} y {m[1]:+.3f} z {m[2]:+.3f} m  "
              f"distance {np.linalg.norm(m):.3f} m  (median of {len(xs)} frames, "
              f"spread {sd.max():.0f} mm)")
        if to_robot is not None and key.startswith("overhead"):
            r = to_robot(m)
            print(f"ID {i} robot frame: forward {r[0]:.3f}  left {r[1]:+.3f}  up {r[2]:.3f} m"
                  + (f"  ({r[2] + FLOOR:.3f} m above the floor)" if FLOOR is not None else ""))
    return 0 if all(i in seen for i in args.ids) else 2


if __name__ == "__main__":
    sys.exit(main())
