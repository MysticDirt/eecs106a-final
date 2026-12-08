#!/opt/axol/uv/tools/almond-axol/bin/python
"""Camera-guided pick of the battery (ArUco tag 1) with the RIGHT arm. REAL ROBOT.

Starts from wherever the arms are already holding (e.g. the table hover from
axol_table.py): holding joints are attached, never reset. The left arm holds.

1. The overhead camera finds tag 1 and the battery's top face (stereo depth),
   giving its centre, top height and which way its 6.2 cm width runs.
2. Plans: open gripper, move to 10 cm above the battery, fingers straight down
   and closing across the width, then straight down until the grasp point is
   3.04 cm (1 in + 0.5 cm) below the top, close, and straight back up 10 cm.
3. Type go. It stops 10 cm above the battery and saves a camera picture
   (aruco_out/pregrasp.jpg). Type go again to descend, or abort to stay there.
4. After the lift it holds the battery. Type done to exit with the motors
   holding (the next script attaches), or open to release it.

    ~/106A_Cal/pick_battery.py --plan-only     # measure and plan, nothing moves

Only the robot's body is collision-checked. The table is kept clear only by
holding the hand above the battery top until the final straight descent.
"""

import argparse
import asyncio
import math
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from camera_robot import to_robot, R as R_CAM, T as T_CAM
from find_aruco import Camera, stereo_position
from pick_right import Runner, Stopped, smooth, TRACK_TOL_DEG

HERE = Path(__file__).resolve().parent
OVERHEAD = 59358031
RATE = 100.0
OPEN, CLOSED = 1.0, 0.0
CLOSE_S = 1.5
EMPTY_GRIP = 0.03
LENGTH, WIDTH, HEIGHT = 0.0985, 0.062, 0.043
GRIP_DEPTH = 0.0304   # grasp point below the battery top (1 in + 0.5 cm)
ABOVE = 0.10          # pre-grasp and lift height above the top
TABLE_CLEAR = 0.05    # fingertips stay this far above the battery top in transit
FINGER_BELOW_TIP = 0.0045  # finger ends extend this far below the tip point
TRANSIT_SPEED_X = 2.0  # the move above the battery runs at this x --speed


class PlanError(RuntimeError):
    pass


# ---------------------------------------------------------------- perception
def measure(frames=15):
    """Battery from the overhead camera, in the robot frame."""
    cam = Camera(OVERHEAD, "overhead", "HD1200", stereo=True)
    p = cv2.aruco.DetectorParameters()
    p.minMarkerPerimeterRate = 0.015
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)
    tags, clouds, img_last, tries = [], [], None, 0
    try:
        while len(clouds) < frames and tries < frames * 6:
            tries += 1
            img = cam.read()
            if img is None or cam.cloud is None:
                continue
            clouds.append(cam.cloud)
            img_last = img
            g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=2, fy=2,
                           interpolation=cv2.INTER_CUBIC)
            corners, ids, _ = det.detectMarkers(g)
            for c, i in zip(corners, [] if ids is None else ids.ravel()):
                if int(i) == 1:
                    xyz, _ = stereo_position(cam.cloud, (c.reshape(4, 2) + 0.5) / 2 - 0.5)
                    if xyz is not None:
                        tags.append(xyz)
    finally:
        cam.zed.close()
    if len(tags) < max(5, frames // 2):
        raise PlanError(f"tag 1 seen in only {len(tags)} of {len(clouds)} frames")
    tag = to_robot(np.median(tags, 0))
    cloud = np.nanmedian(np.stack(clouds), 0).reshape(-1, 3)
    cloud = cloud[np.isfinite(cloud).all(1)] @ R_CAM.T + T_CAM

    # Top face: points at the tag's height within the battery's footprint.
    near = np.linalg.norm(cloud[:, :2] - tag[:2], axis=1) < 0.075
    top_pts = cloud[near & (np.abs(cloud[:, 2] - tag[2]) < 0.008)]
    if len(top_pts) < 200:
        raise PlanError(f"only {len(top_pts)} stereo points on the battery top")
    xy = top_pts[:, :2]
    m = xy.mean(0)
    _, _, vt = np.linalg.svd(xy - m, full_matrices=False)
    length_dir = vt[0] / np.linalg.norm(vt[0])
    width_dir = np.array([-length_dir[1], length_dir[0]])
    a, b = (xy - m) @ length_dir, (xy - m) @ width_dir
    lo_a, hi_a = np.percentile(a, [1, 99])
    lo_b, hi_b = np.percentile(b, [1, 99])
    ext = (hi_a - lo_a, hi_b - lo_b)
    centre = m + length_dir * (lo_a + hi_a) / 2 + width_dir * (lo_b + hi_b) / 2
    shape_ok = abs(ext[0] - LENGTH) < 0.02 and abs(ext[1] - WIDTH) < 0.02
    off = np.linalg.norm(centre - tag[:2])
    if not shape_ok or off > 0.015:
        # Fall back to the tag centre; the direction still comes from the face.
        centre = tag[:2]
    return dict(tag=tag, centre=centre, top=float(np.median(top_pts[:, 2])),
                width_dir=width_dir, extent=ext, shape_ok=shape_ok,
                centre_off=off, image=img_last)


# ---------------------------------------------------------------- planning
class Planner:
    def __init__(self, wrist3_margin_deg=0.0):
        from almond_axol.kinematics.arm_ik import ArmKinematics
        self.kin = ArmKinematics()
        self.r, self.l = self.kin.indices("right"), self.kin.indices("left")
        # WRIST_3's real stops, before any margin.
        arm = self.kin._arms["right"]
        self.w3_lo, self.w3_hi = float(arm.lower[6]), float(arm.upper[6])
        if wrist3_margin_deg:
            # Keep the gripper spin off its stops. A wrist left at a stop makes
            # the next script's start-up fail ("Cannot tell which end stop
            # WRIST_3 was zeroed at"), so the IK may not use the last few degrees.
            m = math.radians(wrist3_margin_deg)
            arm.lower[6] = self.w3_lo + m
            arm.upper[6] = self.w3_hi - m

    def full(self, left, right):
        q = np.zeros(14)
        q[self.l], q[self.r] = left, right
        return q

    def tip(self, left, right):
        p, rot = self.kin.tip(self.full(left, right), "right")
        return np.asarray(p, float), np.asarray(rot, float)

    def grasp_rot(self, width_dir, current_rot, flip=False):
        """Fingers straight down (tip z up), closing (tip x) across the width.
        flip: the same grasp turned 180 deg (the gripper is symmetric)."""
        x = np.array([width_dir[0], width_dir[1], 0.0])
        if x @ current_rot[:, 0] < 0:  # the gripper is symmetric: turn the least
            x = -x
        if flip:
            x = -x
        z = np.array([0, 0, 1.0])
        return np.column_stack([x, np.cross(z, x), z])

    def solve(self, q, pos, rot, what):
        s = self.kin.solve(q, "right", (np.asarray(pos, float), rot))
        if s.position_error > 2e-3 or s.orientation_error > math.radians(2):
            raise PlanError(f"{what} is out of reach ({s.position_error * 1000:.0f} mm, "
                            f"{math.degrees(s.orientation_error):.0f} deg off)")
        return np.asarray(s.q, float)

    def retime(self, start, knots, vmax):
        knots = np.vstack([start, knots])
        grid = np.linspace(0, 1, len(knots))
        n = 50
        while True:
            u = smooth(np.arange(1, n + 1) / n)
            seg = np.stack([np.interp(u, grid, knots[:, j]) for j in range(7)], 1)
            peak = np.abs(np.diff(np.vstack([start, seg]), axis=0)).max() * RATE
            if peak <= vmax:
                return seg
            n = math.ceil(n * max(peak / vmax, 1.02))

    def line(self, left, q7, pos, rot, dz, step, vmax, what):
        """Straight vertical move of dz, hand orientation fixed."""
        q, knots = self.full(left, q7), []
        steps = max(2, math.ceil(abs(dz) / step))
        for z in np.linspace(0, dz, steps + 1)[1:]:
            q = self.solve(q, pos + [0, 0, z], rot, f"{what} at {z * 100:+.1f} cm")
            knots.append(q[self.r])
        return self.retime(q7, np.array(knots), vmax)

    def plan(self, left, right, b, speed_deg, descend_mps, shift=0.0, lead=None):
        """Plan both grasp directions (the gripper is symmetric) and keep the
        one whose WRIST_3 stays farthest from its stops.
        shift, lead: grasp shift m along the battery's length toward the end
        that will LEAD when slid along the horizontal direction lead (the
        drone's slide axis, place_battery's s), given place_battery keeps the
        hand's turn smallest. The result's grip_offset is the battery centre
        in the hand (tip) frame, for place_battery.Planner.plan."""
        best, last_error = None, None
        for flip in (False, True):
            try:
                p = self._plan(left, right, b, speed_deg, descend_mps, flip, shift, lead)
            except PlanError as e:
                last_error = e
                continue
            w3 = np.concatenate([p[k][:, 6] for k in ("transit", "down", "up")])
            p["wrist3_margin"] = float(min(w3.min() - self.w3_lo, self.w3_hi - w3.max()))
            if best is None or p["wrist3_margin"] > best["wrist3_margin"]:
                best = p
        if best is None:
            raise last_error
        return best

    def _plan(self, left, right, b, speed_deg, descend_mps, flip, shift=0.0, lead=None):
        vmax = math.radians(speed_deg)
        self.kin.set_gripper(OPEN, OPEN)
        floor = np.minimum(self.kin.clearances(self.full(left, right)), 0) - 2e-3
        _, rot_now = self.tip(left, right)
        rot = self.grasp_rot(b["width_dir"], rot_now, flip)
        centre = np.array([b["centre"][0], b["centre"][1], 0.0])
        c = centre
        if shift and lead is not None:
            # place_battery turns the hand's x to +-(z x s), whichever is
            # closer; sign k: with it, the leading end (+s) is -k along tip y.
            k = 1.0 if rot[:, 0] @ np.cross([0, 0, 1.0], [lead[0], lead[1], 0.0]) >= 0 else -1.0
            c = centre - shift * k * rot[:, 1] * np.array([1.0, 1.0, 0.0])
        pre = c + [0, 0, b["top"] + ABOVE]
        # Grasp height: b["grasp_z"] if the caller fixes it (find_battery: from
        # the table plane), else GRIP_DEPTH below the measured top.
        grasp = c + [0, 0, b.get("grasp_z", b["top"] - GRIP_DEPTH)]

        # Straight line for the hand, turning smoothly, from where it is to above
        # the battery. The hand never goes below the lower of its two ends.
        from scipy.spatial.transform import Rotation, Slerp
        p0, r0 = self.tip(left, right)
        slerp = Slerp([0, 1], Rotation.from_matrix([r0, rot]))
        steps = max(20, math.ceil(np.linalg.norm(pre - p0) / 0.01))
        q, knots = self.full(left, right), []
        for s in np.linspace(0, 1, steps + 1)[1:]:
            q = self.solve(q, p0 + s * (pre - p0), slerp([s]).as_matrix()[0],
                           f"the move above the battery ({s * 100:.0f}%)")
            knots.append(q[self.r])
        transit = self.retime(right, np.array(knots), TRANSIT_SPEED_X * vmax)

        # Descent speed in joint terms: cap by a Cartesian speed via sample count.
        down = self.line(left, transit[-1], pre, rot, grasp[2] - pre[2], 0.004,
                         vmax, "descent")
        down = self._slow(transit[-1], down, abs(grasp[2] - pre[2]) / descend_mps)
        up = self.line(left, down[-1], grasp, rot, pre[2] - grasp[2], 0.004, vmax, "lift")
        up = self._slow(down[-1], up, abs(grasp[2] - pre[2]) / (2 * descend_mps))

        start_tip = self.tip(left, right)[0]
        z_transit = min(start_tip[2], pre[2], b["top"] + TABLE_CLEAR + 0.03) - 0.03
        prev = np.array(right)
        for name, seg in (("move above the battery", transit), ("descent", down), ("lift", up)):
            for q7 in seg:
                lim = TRANSIT_SPEED_X * vmax if seg is transit else vmax
                if np.abs(q7 - prev).max() * RATE > 2.2 * lim:
                    raise PlanError(f"{name}: a joint would jump")
                prev = q7
                if np.any(self.kin.clearances(self.full(left, q7)) < floor):
                    raise PlanError(f"{name}: too close to the robot's body")
                if seg is transit and self.tip(left, q7)[0][2] < z_transit:
                    raise PlanError(f"{name}: the hand would dip too low over the table")
        table = b.get("table_z", b["top"] - HEIGHT)
        finger_low = grasp[2] - FINGER_BELOW_TIP
        if finger_low < table + 0.005:
            raise PlanError("the fingers would reach the table")
        return dict(transit=transit, down=down, up=up, pre=pre, grasp=grasp, rot=rot,
                    finger_above_table=finger_low - table,
                    bottom_below_tip=float(grasp[2] - table),
                    grip_offset=rot.T @ (centre - np.array([c[0], c[1], 0.0])))

    @staticmethod
    def _slow(start, seg, min_s):
        n = max(len(seg), math.ceil(min_s * RATE))
        if n == len(seg):
            return seg
        grid = np.linspace(0, 1, len(seg) + 1)
        knots = np.vstack([start, seg])
        u = smooth(np.arange(1, n + 1) / n)
        return np.stack([np.interp(u, grid, knots[:, j]) for j in range(7)], 1)


def report(b, plan):
    t, c = b["tag"], b["centre"]
    print(f"Battery: tag at forward {t[0]:.3f} left {t[1]:+.3f} up {t[2]:.3f} m; top {b['top']:.3f} m")
    print(f"  top face {b['extent'][0] * 100:.1f} x {b['extent'][1] * 100:.1f} cm seen "
          f"(expect {LENGTH * 100:.1f} x {WIDTH * 100:.1f}); "
          f"{'face centre' if b['shape_ok'] and b['centre_off'] <= 0.015 else 'TAG centre (face unclear)'} used, "
          f"face vs tag {b['centre_off'] * 1000:.0f} mm")
    w = b["width_dir"]
    print(f"  width runs {math.degrees(math.atan2(w[1], w[0])):.0f} deg from forward; "
          f"grasp centre forward {c[0]:.3f} left {c[1]:+.3f}")
    if plan:
        print(f"  grasp point {plan['grasp'][2]:.3f} m ({GRIP_DEPTH * 100:.2f} cm below the top), finger ends "
              f"{plan['finger_above_table'] * 100:.1f} cm above the table")
        print(f"  gripper spin (WRIST_3) stays {math.degrees(plan['wrist3_margin']):.0f} deg "
              f"or more from its stops (the next script needs 3)")
        secs = (len(plan["transit"]) + len(plan["down"]) + len(plan["up"])) / RATE
        print(f"  motion {secs:.0f} s + gripper and pauses")


# ---------------------------------------------------------------- robot
async def run(a, planner, b):
    if subprocess.run(["pgrep", "-f", "axol-rt serve"], capture_output=True).returncode == 0:
        sys.exit("Another program is driving the arms. Stop it first (its motors stay holding).")
    from almond_axol.robot import Axol

    robot = Axol()
    loop = asyncio.get_running_loop()
    lines, stop = asyncio.Queue(), asyncio.Event()
    connected = False

    def on_line():
        line = sys.stdin.readline()
        if line:
            lines.put_nowait(line.strip())
        else:
            loop.remove_reader(sys.stdin)
            stop.set()

    runner = None
    try:
        await robot.enable()
        connected = True
        if robot.left is None or robot.right is None:
            raise Stopped("both arms must be connected")
        loop.add_signal_handler(signal.SIGINT, stop.set)
        loop.add_reader(sys.stdin, on_line)
        left8, right8 = robot.left.positions.copy(), robot.right.positions.copy()
        robot.reset_command_state()
        runner = Runner(robot, left8, True)
        runner.stop = stop
        runner.q, runner.grip = right8[:7].astype(float), float(right8[7])

        async def wait(prompt):
            print(prompt, flush=True)
            while lines.empty():
                await runner.send(runner.q, runner.grip)
            return lines.get_nowait().lower()

        task = asyncio.create_task(asyncio.to_thread(
            planner.plan, left8[:7].astype(float), right8[:7].astype(float), b,
            a.speed, a.descend))
        while not task.done():
            await runner.send(runner.q, runner.grip)
        try:
            plan = task.result()
        except PlanError as e:
            raise Stopped(f"no safe plan: {e}")
        report(b, plan)
        if await wait("Holding. Area clear, e-stop in reach? Type go to move above the battery.") != "go":
            raise Stopped("not confirmed")

        print("-> Open gripper", flush=True)
        g0 = runner.grip
        for i in range(1, int(CLOSE_S * RATE) + 1):
            await runner.send(runner.q, g0 + (OPEN - g0) * i / (CLOSE_S * RATE))
        print("-> Move above the battery", flush=True)
        for q in plan["transit"]:
            await runner.send(q, OPEN)
        await runner.hold(0.8)

        shot = await asyncio.to_thread(snapshot)
        print(f"Saved {shot}. Check the fingers straddle the battery's width.", flush=True)
        if await wait("Type go to descend and grip, or abort to stay here.") != "go":
            raise Stopped("aborted above the battery")

        print("-> Descend", flush=True)
        for q in plan["down"]:
            await runner.send(q, OPEN)
        await runner.hold(0.5)
        print("-> Close gripper", flush=True)
        for i in range(1, int(CLOSE_S * RATE) + 1):
            await runner.send(runner.q, OPEN + (CLOSED - OPEN) * i / (CLOSE_S * RATE))
        await runner.hold(0.7)
        g = float(robot.right.positions[7])
        print(f"   gripper stopped at {g:.2f} (0 closed, 1 open)", flush=True)
        if g < EMPTY_GRIP:
            raise Stopped("nothing in the gripper. Holding at the bottom, gripper closed")
        if a.mass:
            robot.set_payload("right", a.mass, (0.0, 0.0, -0.145))
        print("-> Lift", flush=True)
        for q in plan["up"]:
            await runner.send(q, CLOSED)
        await runner.hold(0.5)
        print("Holding the battery 10 cm above where it was.", flush=True)
        while True:
            cmd = await wait("Commands: done (exit, motors holding), open (release here).")
            if cmd == "done":
                break
            if cmd == "open":
                for i in range(1, int(CLOSE_S * RATE) + 1):
                    await runner.send(runner.q, OPEN * i / (CLOSE_S * RATE))
                robot.set_payload("right", 0.0)
    except Stopped as e:
        print(f"Stopped: {e}.", flush=True)
    finally:
        if connected:
            hold_l = robot.left.positions.copy()
            hold_r = robot.right.positions.copy()
            if runner is not None and runner.q is not None:
                if np.degrees(np.abs(hold_r[:7] - runner.q)).max() < TRACK_TOL_DEG:
                    hold_r[:7] = runner.q
                hold_l[:] = runner.left8
                hold_r[7] = runner.grip
            robot.reset_command_state()
            for _ in range(int(0.5 * RATE)):
                await robot.motion_control(left=hold_l.astype(np.float32),
                                           right=hold_r.astype(np.float32))
                await asyncio.sleep(1 / RATE)
            await robot.disconnect()
            print("Disconnected. Motors STILL POWERED and holding.", flush=True)


def hover_pose():
    """(left7, right7) of axol_table.py's working hover with its default table."""
    from importlib.util import find_spec
    import axol_table as at
    path = Path(find_spec("almond_axol").origin).parent / "kinematics" / "urdf" / "axol_standalone.urdf"
    out = []
    for side in ("left", "right"):
        arm = at.Arm(path, side)
        out.append(np.asarray(at.make_plan(arm, 0.10, 0.74 - 1.307, .035, .04)[-1][-1], float))
    return out


def snapshot():
    cam = Camera(OVERHEAD, "overhead", "HD1200", stereo=True)
    try:
        t0, img = time.monotonic(), None
        while img is None and time.monotonic() - t0 < 30:
            img = cam.read()
    finally:
        cam.zed.close()
    path = HERE / "aruco_out" / "pregrasp.jpg"
    if img is not None:
        cv2.imwrite(str(path), img)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speed", type=float, default=24.0, help="peak joint speed, deg/s (1-30, default 24)")
    ap.add_argument("--descend", type=float, default=0.04, help="descent speed, m/s (default 0.04; the lift is twice this)")
    ap.add_argument("--mass", type=float, default=0.0, help="battery mass, kg (0-1)")
    ap.add_argument("--plan-only", action="store_true", help="measure and plan; nothing moves")
    a = ap.parse_args()
    if not 1 <= a.speed <= 30 or not 0.005 <= a.descend <= 0.05 or not 0 <= a.mass <= 1:
        ap.error("--speed 1-30, --descend 0.005-0.05, --mass 0-1")
    print("Measuring the battery with the overhead camera...", flush=True)
    try:
        b = measure()
    except PlanError as e:
        sys.exit(f"Could not locate the battery: {e}")
    cv2.imwrite(str(HERE / "aruco_out" / "battery_seen.jpg"), b.pop("image"))
    planner = Planner(wrist3_margin_deg=15)
    if a.plan_only:
        left, right = hover_pose()
        print("Plan-only: planning from the table hover (axol_table.py defaults).")
        try:
            plan = planner.plan(left, right, b, a.speed, a.descend)
        except PlanError as e:
            report(b, None)
            sys.exit(f"No safe plan: {e}")
        report(b, plan)
        return
    asyncio.run(run(a, planner, b))


if __name__ == "__main__":
    main()
