#!/opt/axol/uv/tools/almond-axol/bin/python
"""Build camera_to_robot.json for the overhead ZED X Mini from the mount measurements.

No camera or arms needed. Writes p_robot = R @ p_cam + t, where p_cam is in the
LEFT lens optical frame (x right, y down, z forward; what find_aruco.py's stereo
XYZ is in) and p_robot is the ArmKinematics frame (x forward, y left, z up).

Mount (measured 6 Dec 2026):
  * The mount's lower end sits on the torso top, on the midline, MOUNT_BACK
    behind the torso's front face.
  * The mount rises MOUNT_LEN forward-and-up at MOUNT_ANGLE.
  * The camera's back face lies on the mount plate, so it looks MOUNT_ANGLE
    below horizontal, and its top-back edge is at the mount's upper end.

Camera geometry is the ZED SDK's (zed-ros2-description, zed_macro.urdf.xacro,
model zedxm), in camera_link = the bottom screw hole (x forward, y left, z up):
  camera_center = (0, 0, height/2 = 0.016)
  left lens     = camera_center + (optical_offset_x = -0.005, +baseline/2, 0)
  right lens    = camera_center + (-0.005, -baseline/2, 0)
Body faces, from Stereolabs' zedxm.stl in the same frame: back x = -0.0212,
front x = +0.0150, top z = 0.0318, bottom z = 0 (the GMSL connector sticks
out to x = -0.0319 but is not the face).
"""
import datetime
import json
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "camera_to_robot.json"

# Torso (s1 mesh in axol_ox_cart.urdf, midline slice), robot frame, m
TORSO_FRONT_X = 0.052
TORSO_TOP_Z = 0.9211
# Floor: torso top 1.234 m above the stand, stand on 0.134 m wheels (tape, 6 Dec)
TORSO_TOP_ABOVE_FLOOR = 1.234 + 0.134
ORIGIN_ABOVE_FLOOR = TORSO_TOP_ABOVE_FLOOR - TORSO_TOP_Z  # robot z = 0, 0.447 m
SHOULDER_Z = 0.86  # shoulder pivots, robot frame (axol_table.py's 0.60 = 0.86 - 0.26)
# Mount measurements
MOUNT_BACK = 0.027
MOUNT_LEN = 0.100
MOUNT_ANGLE = np.radians(44.0)  # camera tilt below horizontal (6 Dec: 44 deg)
# ZED SDK zedxm values (camera_link frame)
HEIGHT, BASELINE, OPTICAL_OFFSET_X = 0.032, 0.05, -0.005
BACK_X, TOP_Z = -0.0212, 0.0318  # body faces from zedxm.stl


def build():
    c, s = np.cos(MOUNT_ANGLE), np.sin(MOUNT_ANGLE)
    corner = np.array([TORSO_FRONT_X - MOUNT_BACK + MOUNT_LEN * c, 0.0,
                       TORSO_TOP_Z + MOUNT_LEN * s])  # camera top-back edge, midline
    # Camera body axes in the robot frame: forward = tilted down by the mount angle.
    fwd, left, up = np.array([c, 0, -s]), np.array([0, 1.0, 0]), np.array([s, 0, c])
    body = np.column_stack([fwd, left, up])
    link = corner - body @ np.array([BACK_X, 0, TOP_Z])  # camera_link (screw hole)
    lens = {k: link + body @ np.array([OPTICAL_OFFSET_X, sy * BASELINE / 2, HEIGHT / 2])
            for k, sy in (("left", 1), ("right", -1))}
    optical = np.column_stack([-left, -up, fwd])  # x right, y down, z forward
    return corner, link, lens, optical


def main():
    corner, link, lens, R = build()
    np.set_printoptions(precision=4, suppress=True)
    print(f"camera top-back edge  {corner}")
    print(f"camera_link (screw)   {link}")
    print(f"left lens             {lens['left']}")
    print(f"right lens            {lens['right']}")
    print(f"left lens {lens['left'][2] + ORIGIN_ABOVE_FLOOR:.4f} m above the floor, "
          f"{lens['left'][0] - TORSO_FRONT_X:.4f} m forward of the torso front edge")
    print(f"R (left optical -> robot)\n{R}")
    if OUT.exists():
        old = json.loads(OUT.read_text())
        backup = HERE / f"camera_to_robot_{old.get('time', 'old')[:10]}.json"
        if not backup.exists():
            shutil.copy(OUT, backup)
            print(f"Backed up the old calibration to {backup}")
        print(f"left lens moved {np.subtract(lens['left'], old['t'])} m from the old one")
    OUT.write_text(json.dumps({
        "camera_serial": 59358031,
        "camera_frame": "overhead ZED X Mini LEFT lens, optical (x right, y down, z forward), "
                        "metres; the frame find_aruco.py stereo positions are in",
        "robot_frame": "almond_axol ArmKinematics frame (torso root of axol_ox_cart.urdf): "
                       "x forward, y left, z up, metres",
        "R": R.tolist(), "t": lens["left"].tolist(),
        "right_lens_t": lens["right"].tolist(),
        "method": {
            "mount": f"lower end on the torso top (z {TORSO_TOP_Z}), midline, {MOUNT_BACK * 1000:.0f} mm "
                     f"behind the front face (x {TORSO_FRONT_X}); rises {MOUNT_LEN * 100:.0f} cm at "
                     f"{np.degrees(MOUNT_ANGLE):.0f} deg; camera top-back edge at its upper end",
            "tilt": f"camera back face on the mount plate: {np.degrees(MOUNT_ANGLE):.0f} deg down, "
                    "roll 0, yaw 0 (assumed, not measured)",
            "lens": "ZED SDK zedxm URDF: lens 16 mm above the screw hole, 5 mm behind it, "
                    "+-25 mm; body faces from zedxm.stl. Factory baseline 49.91 mm",
            "script": "mount_calib.py",
        },
        "floor": {
            "torso_top_above_floor_m": TORSO_TOP_ABOVE_FLOOR,
            "robot_origin_above_floor_m": ORIGIN_ABOVE_FLOOR,
            "shoulders_above_floor_m": SHOULDER_Z + ORIGIN_ABOVE_FLOOR,
            "left_lens_above_floor_m": float(lens["left"][2] + ORIGIN_ABOVE_FLOOR),
            "note": "floor height = robot z + robot_origin_above_floor_m",
        },
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
    }, indent=1))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
