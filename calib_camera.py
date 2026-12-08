#!/opt/axol/uv/tools/almond-axol/bin/python
"""Calibrate the overhead stereo camera to the robot by touching ArUco tags.

Moves only by hand: the RIGHT arm is made weightless with its gripper closed,
the LEFT arm holds rigidly where it is. Can start from any pose the arms are
already holding (e.g. the table hover): holding joints are attached, not reset.

For each point:
  m      measure the tags with the camera. Keep the hand clear of the tags.
  1 / 2  touch the closed fingertips to the CENTRE of tag 1 / tag 2, then type
         the ID. Pairs the fingertip position with the last measurement.
Move the battery (tag 1) to a new spot, spread over the work area and at a few
heights if you can, and repeat. 4 points minimum, 6 to 10 is better.
  u      undo the last point
  fit    fit and save camera_to_robot.json (keeps going; fit again any time)
  done   hold both arms where they are and exit (motors stay powered, holding)

Ctrl+C also holds and exits.
"""

import argparse
import asyncio
import datetime
import json
import signal
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from find_aruco import Camera, stereo_position

HERE = Path(__file__).resolve().parent
OUT = HERE / "camera_to_robot.json"
OVERHEAD = 59358031
RATE = 100.0
CLOSED = 0.0
TRACK_LIMIT_DEG = 10.0  # left arm drifting this far from its hold = something wrong


class Stopped(RuntimeError):
    pass


def kabsch(cam, rob, scale=False):
    """R, t (and s) minimising |s R cam + t - rob|."""
    mc, mr = cam.mean(0), rob.mean(0)
    A, B = cam - mc, rob - mr
    U, S, Vt = np.linalg.svd(A.T @ B)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    s = (S * np.diag(D)).sum() / (A ** 2).sum() if scale else 1.0
    return R, mr - s * R @ mc, s


class TagMeter:
    def __init__(self, depth_mode):
        self.cam = Camera(OVERHEAD, "overhead", "HD1200", stereo=True, depth_mode=depth_mode)
        p = cv2.aruco.DetectorParameters()
        p.minMarkerPerimeterRate = 0.015
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)

    def measure(self, frames=40, ids=(1, 2)):
        """{id: (median xyz, frames seen, spread mm)} over `frames` good frames."""
        seen, got, tries = {}, 0, 0
        while got < frames and tries < frames * 4:
            tries += 1
            img = self.cam.read()
            if img is None or self.cam.cloud is None:
                continue
            got += 1
            g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=2, fy=2,
                           interpolation=cv2.INTER_CUBIC)
            corners, found, _ = self.det.detectMarkers(g)
            for c, i in zip(corners, [] if found is None else found.ravel()):
                if int(i) in ids:
                    xyz, _ = stereo_position(self.cam.cloud, (c.reshape(4, 2) + 0.5) / 2 - 0.5)
                    if xyz is not None:
                        seen.setdefault(int(i), []).append(xyz)
        out = {}
        for i, xs in seen.items():
            xs = np.array(xs)
            out[i] = (np.median(xs, 0), len(xs), xs.std(0).max() * 1000)
        return out, got

    def close(self):
        self.cam.zed.close()


def fit_and_save(pairs):
    cam = np.array([p["camera"] for p in pairs])
    rob = np.array([p["robot"] for p in pairs])
    R, t, _ = kabsch(cam, rob)
    res = np.linalg.norm(cam @ R.T + t - rob, axis=1)
    _, _, s = kabsch(cam, rob, scale=True)
    rms = float(np.sqrt((res ** 2).mean()))
    print(f"Fit on {len(pairs)} points: RMS {rms * 1000:.1f} mm, worst {res.max() * 1000:.1f} mm")
    for k, (p, r) in enumerate(zip(pairs, res)):
        print(f"  {k + 1:2d}  tag {p['tag']}  robot {np.round(p['robot'], 3)}  error {r * 1000:5.1f} mm")
    print(f"  best-fit stereo scale {s:.3f} (1.000 = stereo depth exactly right)")
    cam_in_robot = t
    down = R @ np.array([0, 0, 1.0])
    print(f"  camera at forward {t[0]:+.3f} left {t[1]:+.3f} up {t[2]:+.3f} m from the robot origin, "
          f"looking {np.degrees(np.arccos(np.clip(-down[2], -1, 1))):.0f} deg from straight down")
    if len(pairs) < 4:
        print("  Need at least 4 points before this is usable.")
    OUT.write_text(json.dumps({
        "camera_serial": OVERHEAD, "frame": "camera left lens (x right, y down, z out), metres",
        "robot_frame": "almond_axol ArmKinematics world frame, metres",
        "R": R.tolist(), "t": t.tolist(), "rms_m": rms, "max_m": float(res.max()),
        "stereo_scale": float(s), "points": pairs,
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
    }, indent=1))
    print(f"Saved {OUT}")
    del cam_in_robot


async def main(a):
    if subprocess.run(["pgrep", "-f", "axol-rt serve"], capture_output=True).returncode == 0:
        sys.exit("Another program is driving the arms. Stop it first (its motors stay holding).")
    from almond_axol.kinematics.arm_ik import ArmKinematics
    from almond_axol.robot import Axol

    kin = ArmKinematics()
    ri, li = kin.indices("right"), kin.indices("left")

    def tip(left7, right7):
        q = np.zeros(14)
        q[li], q[ri] = left7, right7
        return np.asarray(kin.tip(q, "right")[0], float)

    print("Opening the overhead camera...", flush=True)
    meter = TagMeter(a.depth_mode)
    print("The RIGHT arm will go weightless with its gripper closed. The LEFT arm holds.")
    print("Right gripper EMPTY? Ready to support the right arm?")
    if input("Type yes to connect: ").strip() != "yes":
        meter.close()
        return

    robot = Axol()
    loop = asyncio.get_running_loop()
    lines, stop = asyncio.Queue(), asyncio.Event()
    pairs, last = [], None
    if OUT.exists() and a.resume:
        pairs = json.loads(OUT.read_text())["points"]
        print(f"Resumed {len(pairs)} points from {OUT}")

    def on_line():
        line = sys.stdin.readline()
        if line:
            lines.put_nowait(line.strip())
        else:
            loop.remove_reader(sys.stdin)
            stop.set()

    connected = False
    try:
        await robot.enable()
        connected = True
        if robot.left is None or robot.right is None:
            raise Stopped("both arms must be connected")
        loop.add_signal_handler(signal.SIGINT, stop.set)
        loop.add_reader(sys.stdin, on_line)
        left_hold = robot.left.positions[:7].copy()
        robot.reset_gravity_hold()

        async def tick():
            if robot.limp or robot.fault:
                raise Stopped(f"robot stopped tracking: {robot.limp or robot.fault}")
            drift = np.degrees(np.abs(robot.left.positions[:7] - left_hold)).max()
            if not np.isfinite(drift) or drift > TRACK_LIMIT_DEG:
                raise Stopped(f"left arm moved {drift:.0f} deg from its hold")
            await asyncio.gather(
                robot.left.gravity_compensate(0.5, set(), None),  # all joints held
                robot.right.gravity_compensate(0.5, None, CLOSED))  # all joints free
            await asyncio.sleep(1 / RATE)

        print(__doc__.split("For each point:")[1].split("Ctrl+C")[0], flush=True)
        print("Right arm weightless, gripper closing.", flush=True)
        while not stop.is_set():
            await tick()
            if lines.empty():
                continue
            cmd = lines.get_nowait().lower()
            if cmd == "m":
                task = asyncio.create_task(asyncio.to_thread(meter.measure))
                while not task.done():
                    await tick()
                tags, frames = task.result()
                if not tags:
                    print(f"No tags seen in {frames} frames. Hand in the way?")
                    continue
                last = tags
                for i, (xyz, n, sd) in sorted(tags.items()):
                    flag = "" if n >= 10 and sd < 5 else "   UNRELIABLE, measure again"
                    print(f"  tag {i}: camera {np.round(xyz, 3)}  {n}/{frames} frames, "
                          f"spread {sd:.1f} mm{flag}")
                print("Now touch the fingertips to a tag centre and type its ID.", flush=True)
            elif cmd in ("1", "2"):
                i = int(cmd)
                if last is None or i not in last:
                    print(f"Measure first (m): tag {i} has no camera reading.")
                    continue
                xyz, n, sd = last[i]
                if n < 10 or sd >= 5:
                    print("That camera reading was unreliable. Measure again (m).")
                    continue
                p = tip(robot.left.positions[:7], robot.right.positions[:7])
                pairs.append({"tag": i, "camera": xyz.tolist(), "robot": p.tolist()})
                del last[i]
                print(f"Point {len(pairs)}: tag {i}, fingertips at forward {p[0]:+.3f} "
                      f"left {p[1]:+.3f} up {p[2]:+.3f} m", flush=True)
                if len(pairs) >= 3:
                    fit_and_save(pairs)
                print("Move the battery somewhere new, hand clear, then m.", flush=True)
            elif cmd == "u":
                if pairs:
                    print(f"Removed point {len(pairs)}.")
                    pairs.pop()
            elif cmd == "fit":
                if len(pairs) < 3:
                    print("Need at least 3 points.")
                else:
                    fit_and_save(pairs)
            elif cmd == "done":
                break
            elif cmd:
                print("Commands: m, 1, 2, u, fit, done")
    except Stopped as e:
        print(f"Stopped: {e}.")
    finally:
        if connected:
            # Hold where the arms are, so they stay up after the script exits.
            hold_l = robot.left.positions.copy()
            hold_r = robot.right.positions.copy()
            robot.reset_command_state()
            for _ in range(int(0.5 * RATE)):
                await robot.motion_control(left=hold_l, right=hold_r)
                await asyncio.sleep(1 / RATE)
            await robot.disconnect()
            print("Holding. Disconnected with the motors STILL POWERED and holding.")
        meter.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depth-mode", default="NEURAL")
    ap.add_argument("--resume", action="store_true", help="keep points from the last run")
    asyncio.run(main(ap.parse_args()))
