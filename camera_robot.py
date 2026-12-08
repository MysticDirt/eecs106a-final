"""Overhead camera (left lens, stereo frame of find_aruco.py) -> robot frame.

    from camera_robot import to_robot
    p = to_robot([x, y, z])   # metres, camera -> ArmKinematics frame (fwd, left, up)
"""
import json
from pathlib import Path

import numpy as np

_D = json.loads((Path(__file__).resolve().parent / "camera_to_robot.json").read_text())
R, T = np.array(_D["R"]), np.array(_D["t"])


def to_robot(p_cam):
    return R @ np.asarray(p_cam, float) + T
