#!/opt/axol/uv/tools/almond-axol/bin/python
"""Slide the held battery into the drone's bay and let it drop in. REAL ROBOT.

Run after pick_battery.py, with the battery held in the RIGHT gripper
(grasped across its 6.2 cm width, pick_battery.GRIP_DEPTH below its top). Attaches to the
holding arms; the left arm holds.

1. The overhead camera finds tag 2 on the drone: its centre, height and how the
   drone is turned (from the tag's edges). The slide runs along the drone's
   axis toward the robot's left.
2. Plans: rise, carry the battery (length along the drone) with its bottom 3 cm
   above the highest point near the drone, to where its leading edge is
   --overhang past the drone's short edge (--short-edge right of the tag);
   lower until its bottom is --bottom-above-table (8.05 cm) above the table
   (--table-z); slide until its leading
   edge is --edge-offset to the robot's right of the tag; then lower it straight
   down --release-drop (1 cm) while pitching the hand --rotation deg (+5) about
   the grasp point, both together (negative: the leading edge, the end that
   went into the bay first, dips; positive: it rises); stop.
3. go: moves, slides and lowers. It stops and saves aruco_out/preplace.jpg.
4. go: opens the gripper (the battery drops in) and lifts the hand 5 cm.
   abort keeps holding the battery there.
Then press it home with press_battery.py.
"""

import argparse
import asyncio
import math
import signal
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from camera_robot import to_robot, R as R_CAM, T as T_CAM
from find_aruco import Camera, stereo_position
import pick_battery as pb
from pick_right import Runner, Stopped, TRACK_TOL_DEG

HERE = Path(__file__).resolve().parent
OVERHEAD = pb.OVERHEAD
RATE = pb.RATE
OPEN, CLOSED, CLOSE_S, EMPTY_GRIP = pb.OPEN, pb.CLOSED, pb.CLOSE_S, pb.EMPTY_GRIP
LENGTH, WIDTH, HEIGHT, GRIP_DEPTH = pb.LENGTH, pb.WIDTH, pb.HEIGHT, pb.GRIP_DEPTH
BOTTOM_BELOW_TIP = HEIGHT - GRIP_DEPTH   # battery bottom below the grasp point
SLIDE_DIR = np.array([0.0, 1.0, 0.0])    # toward the robot's left
ABOVE = 0.06                             # approach height above the slide height
CARRY_SPEED_X = 2.0  # the carry to the drone runs at this x --speed
YAW_OFFSET_DEG = 3.0                     # extra hand yaw over the drone, deg (+ = CCW from above)
PlanError = pb.PlanError


def measure(a):
    """Drone pose from tag 2 (centre, height, yaw) plus the highest point on it."""
    cam = Camera(OVERHEAD, "overhead", "HD1200", stereo=True)
    p = cv2.aruco.DetectorParameters()
    p.minMarkerPerimeterRate = 0.015
    p.perspectiveRemovePixelPerCell = 8          # the tag is ~35 px: read each cell finer
    p.perspectiveRemoveIgnoredMarginPerCell = 0.2
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)
    tags, yaws, clouds, img_last, tries, seen = [], [], [], None, 0, []
    try:
        while len(clouds) < 15 and tries < 90:
            tries += 1
            img = cam.read()
            if img is None or cam.cloud is None:
                continue
            clouds.append(cam.cloud)
            img_last = img
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            found = []
            for scale in (1, 2):  # full size first; enlarge only if that misses it
                g = gray if scale == 1 else cv2.resize(gray, None, fx=scale, fy=scale,
                                                       interpolation=cv2.INTER_CUBIC)
                corners, ids, _ = det.detectMarkers(g)
                found = [(c.reshape(4, 2) + 0.5) / scale - 0.5
                         for c, i in zip(corners, [] if ids is None else ids.ravel()) if int(i) == 2]
                if found:
                    break
            for c in found[:1]:
                seen.append(c)
                xyz, _ = stereo_position(cam.cloud, c)
                if xyz is not None:
                    tags.append(to_robot(xyz))
        K = cam.K
    finally:
        cam.zed.close()
    if len(seen) < 7:
        raise PlanError(f"tag 2 detected in only {len(seen)} of {len(clouds)} frames")
    if tags:
        z = float(np.median(np.array(tags)[:, 2]))
        how = f"stereo depth on {len(tags)} frames"
    else:  # no depth on the tag: its printed size (20 mm) gives the distance
        h = 0.01
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
        zs = []
        for c in seen:
            ok, _, tv = cv2.solvePnP(obj, c.astype(float), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                zs.append(to_robot(tv.ravel())[2])
        z = float(np.median(zs))
        how = "tag size (no stereo depth on the tag)"
    # Corners on the tag's horizontal plane at height z: centre and edge yaw.
    centres = []
    for c in seen:
        pts = []
        for u, v in c:
            d = R_CAM @ np.linalg.solve(K, [u, v, 1.0])
            pts.append(T_CAM + d * (z - T_CAM[2]) / d[2])
        centres.append(np.mean(pts, 0))
        for j in range(4):
            e = pts[(j + 1) % 4] - pts[j]
            yaws.append((math.atan2(e[1], e[0]) + math.pi / 4) % (math.pi / 2) - math.pi / 4)
    tag = np.median(centres, 0)
    yaw = float(np.median(yaws))
    print(f"  tag 2 in {len(seen)} of {len(clouds)} frames; height from {how}", flush=True)
    s = np.array([-math.sin(yaw), math.cos(yaw), 0.0])  # the drone's "robot-left" axis
    end_centre = tag - s * (a.edge_offset + LENGTH / 2)            # leading edge --edge-offset right of tag
    start_centre = tag - s * (a.short_edge - a.overhang + LENGTH / 2)
    cloud = np.nanmedian(np.stack(clouds), 0).reshape(-1, 3)
    cloud = cloud[np.isfinite(cloud).all(1)] @ R_CAM.T + T_CAM
    # The drone only: within 15 cm of the tag and at most 6 cm above it (not the arm).
    near = (np.linalg.norm(cloud[:, :2] - tag[:2], axis=1) < 0.15) & (cloud[:, 2] < tag[2] + 0.06)
    if near.sum() < 300:
        raise PlanError(f"only {near.sum()} stereo points on and around the drone")
    highest = float(np.percentile(cloud[near, 2], 99.5))
    return dict(tag=tag, yaw=yaw, s=s, start=start_centre, end=end_centre,
                bottom=a.table_z + a.bottom_above_table, highest=highest, image=img_last,
                table=a.table_z)


class Planner(pb.Planner):
    def move(self, left, q7, p_from, p_to, rot_from, rot_to, step, vmax, what):
        """Straight line for the hand, turning smoothly (rot_from -> rot_to)."""
        from scipy.spatial.transform import Rotation, Slerp
        slerp = Slerp([0, 1], Rotation.from_matrix([rot_from, rot_to]))
        n = max(10, math.ceil(np.linalg.norm(p_to - p_from) / step))
        q, knots = self.full(left, q7), []
        for s in np.linspace(0, 1, n + 1)[1:]:
            q = self.solve(q, p_from + s * (p_to - p_from), slerp([s]).as_matrix()[0],
                           f"{what} ({s * 100:.0f}%)")
            knots.append(q[self.r])
        return self.retime(q7, np.array(knots), vmax)

    def plan(self, left, right, m, speed_deg, slide_mps, lower_mps=None, drop_m=0.01,
             pitch_deg=0.0, yaw_deg=YAW_OFFSET_DEG, grip_offset=None,
             bottom_below_tip=None):
        """grip_offset: the battery centre in the hand (tip) frame, from
        pick_battery's plan; None = gripped at its centre. The battery still
        goes to the same place; the hand's path moves by the offset.
        bottom_below_tip: how far the battery's bottom is below the grasp point
        (pick_battery's plan gives it); None = BOTTOM_BELOW_TIP."""
        bbt = BOTTOM_BELOW_TIP if bottom_below_tip is None else float(bottom_below_tip)
        lower_mps = lower_mps or slide_mps
        vmax = math.radians(speed_deg)
        self.kin.set_gripper(CLOSED, CLOSED)
        floor = np.minimum(self.kin.clearances(self.full(left, right)), 0) - 2e-3
        p0, r0 = self.tip(left, right)
        # Fingers down, closing across the width; the length runs along the drone.
        rot = self.grasp_rot(np.cross([0, 0, 1.0], m["s"])[:2], r0)
        # Extra yaw (about the robot's up axis, + = counter-clockwise seen from
        # above) for the lower, slide and release; the carry turns into it.
        from scipy.spatial.transform import Rotation
        yaw_turn = Rotation.from_rotvec([0, 0, math.radians(yaw_deg)]).as_matrix()
        rot = yaw_turn @ rot
        z = m["bottom"] + bbt
        # Hand x/y = battery centre - the offset (as it is turned for the slide).
        off = np.zeros(2) if grip_offset is None else (rot @ np.asarray(grip_offset, float))[:2]
        start = np.r_[m["start"][:2] - off, z]
        end = np.r_[m["end"][:2] - off, z]
        carry_z = max(m["highest"] + 0.03 + bbt, z + 0.03)
        above = np.r_[start[:2], carry_z]
        up = np.r_[p0[:2], max(p0[2], carry_z)]

        rise = self.move(left, right, p0, up, r0, r0, 0.005, vmax, "rise")
        transit = self.move(left, rise[-1], up, above, r0, rot, 0.01, CARRY_SPEED_X * vmax,
                            "carry to the drone")
        down = self.move(left, transit[-1], above, start, rot, rot, 0.004, vmax, "lower")
        down = self._slow(transit[-1], down, (above[2] - start[2]) / lower_mps)
        slide = self.move(left, down[-1], start, end, rot, rot, 0.004, vmax, "slide")
        slide = self._slow(down[-1], slide, np.linalg.norm(end - start) / slide_mps)
        # Before the release: straight down drop_m and, at the same time, pitch
        # the hand pitch_deg about the grasp point (about the battery's width
        # axis). Negative: the leading edge (+s, into the bay first) dips.
        axis = yaw_turn @ np.cross([0, 0, 1.0], m["s"])
        axis /= np.linalg.norm(axis)
        turn = Rotation.from_rotvec(axis * math.radians(pitch_deg)).as_matrix()
        if (turn @ m["s"])[2] * pitch_deg < 0:
            turn = turn.T
        rot_d = turn @ rot
        low = end - [0, 0, drop_m]
        drop = self.move(left, slide[-1], end, low, rot, rot_d, 0.001, vmax, "lower before release")
        # Twice the lowering speed, but the pitch no faster than about 5 deg/s.
        drop = self._slow(slide[-1], drop, max(drop_m / (2 * lower_mps), abs(pitch_deg) / 5.0))
        # After the release: up to 5 cm above the slide height (as before the drop),
        # so the fingertips end where press_battery.py --here starts its press.
        lift = self.move(left, drop[-1], low, end + [0, 0, 0.05], rot_d, rot_d, 0.004, vmax, "lift")

        prev = np.array(right)
        for name, seg in (("rise", rise), ("carry", transit), ("lower", down),
                          ("slide", slide), ("drop", drop), ("lift", lift)):
            for q7 in seg:
                lim = CARRY_SPEED_X * vmax if seg is transit else vmax
                if np.abs(q7 - prev).max() * RATE > 2.2 * lim:
                    raise PlanError(f"{name}: a joint would jump")
                prev = q7
                if np.any(self.kin.clearances(self.full(left, q7)) < floor):
                    raise PlanError(f"{name}: too close to the robot's body")
        return dict(rise=rise, transit=transit, down=down, slide=slide, drop=drop, lift=lift,
                    start=start, end=end, rot=rot, carry_z=carry_z, drop_m=drop_m,
                    pitch=pitch_deg, hand_offset=off, bottom_below_tip=bbt, lead_dz=(rot_d @ rot.T @ m["s"])[2] * LENGTH / 2,
                    drop_s=len(drop) / RATE)


def report(m, plan, _unused=None):
    t = m["tag"]
    print(f"Drone: tag 2 at forward {t[0]:.3f} left {t[1]:+.3f} up {t[2]:.3f} m, "
          f"turned {math.degrees(m['yaw']):+.1f} deg; highest point near it {m['highest']:.3f} m")
    b = m["bottom"]
    print(f"  slide height: battery bottom {b:.3f} m = {(b - m['table']) * 100:.1f} cm above the table "
          f"({(t[2] - b) * 100:.1f} cm below the tag); tag "
          f"{(t[2] - m['table']) * 100:.1f} cm above the table")
    s, e = m["start"], m["end"]
    print(f"  battery centre from forward {s[0]:.3f} left {s[1]:+.3f} to forward {e[0]:.3f} "
          f"left {e[1]:+.3f} ({np.linalg.norm(e[:2] - s[:2]) * 100:.1f} cm slide)")
    if plan:
        print(f"  carried with the bottom {(plan['carry_z'] - plan['bottom_below_tip'] - m['highest']) * 100:.0f} cm "
              f"above the highest point near the drone")
        secs = sum(len(plan[k]) for k in ("rise", "transit", "down", "slide")) / RATE
        print(f"  {secs:.0f} s to the end of the slide")
        if plan.get("drop_m"):
            print(f"  then down {plan['drop_m'] * 100:.1f} cm: battery bottom "
                  f"{(m['bottom'] - plan['drop_m'] - m['table']) * 100:.2f} cm above the table")
        if plan.get("pitch"):
            print(f"  ... pitching {plan['pitch']:+.0f} deg at the same time ({plan['drop_s']:.1f} s): "
                  f"the leading edge moves {plan['lead_dz'] * 1000:+.0f} mm more, "
                  f"the trailing edge {-plan['lead_dz'] * 1000:+.0f} mm")
        print("  then release and lift")


async def run(a, planner, m):
    if subprocess.run(["pgrep", "-f", "axol-rt serve"], capture_output=True).returncode == 0:
        sys.exit("Another program is driving the arms. Stop it first (its motors stay holding).")
    from almond_axol.robot import Axol

    robot = Axol()
    loop = asyncio.get_running_loop()
    lines, stop = asyncio.Queue(), asyncio.Event()
    connected, runner = False, None

    def on_line():
        line = sys.stdin.readline()
        if line:
            lines.put_nowait(line.strip())
        else:
            loop.remove_reader(sys.stdin)
            stop.set()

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
        runner.q, runner.grip = right8[:7].astype(float), CLOSED
        g = float(right8[7])
        if g < EMPTY_GRIP:
            raise Stopped(f"the right gripper is closed ({g:.2f}): no battery held")
        print(f"Right gripper at {g:.2f}: holding something.", flush=True)

        async def wait(prompt):
            print(prompt, flush=True)
            while lines.empty():
                await runner.send(runner.q, runner.grip)
            return lines.get_nowait().lower()

        if m is None:
            # The arm hides the drone: lift 8 cm and move 20 cm to the robot's
            # right first, then measure.
            l7, r7 = left8[:7].astype(float), right8[:7].astype(float)
            p0, r0 = planner.tip(l7, r7)
            planner.kin.set_gripper(CLOSED, CLOSED)
            floor = np.minimum(planner.kin.clearances(planner.full(l7, r7)), 0) - 2e-3
            vmax = math.radians(a.speed)
            back = np.empty((0, 7))
            if a.back_out > 0:
                # Slide back out along the drone's axis first (the bay may overhang).
                yaw = math.radians(a.back_yaw)
                d = -a.back_out * np.array([-math.sin(yaw), math.cos(yaw), 0.0])
                back = planner.move(l7, r7, p0, p0 + d, r0, r0, 0.004, vmax, "slide back out")
                back = planner._slow(r7, back, a.back_out / a.lower_speed)
                p0 = p0 + d
            r_start = back[-1] if len(back) else r7
            up = planner.move(l7, r_start, p0, p0 + [0, 0, 0.08], r0, r0, 0.005, vmax, "lift for a view")
            aside = planner.move(l7, up[-1], p0 + [0, 0, 0.08], p0 + [0, -0.20, 0.08], r0, r0,
                                 0.01, vmax, "move aside")
            prev = r7
            for q7 in np.vstack([back, up, aside]):
                if np.abs(q7 - prev).max() * RATE > 2.2 * vmax:
                    raise Stopped("move aside: a joint would jump")
                prev = q7
                if np.any(planner.kin.clearances(planner.full(l7, q7)) < floor):
                    raise Stopped("move aside: too close to the robot's body")
            if await wait(("The arm hides the drone. Type go to " + (
                    f"slide the battery {a.back_out * 100:.0f} cm back out, then " if a.back_out else "")
                    + "lift it 8 cm and move it 20 cm to the robot's right for a clear view.")) != "go":
                raise Stopped("not confirmed")
            if len(back):
                print("-> Slide back out", flush=True)
                for q in back:
                    await runner.send(q, CLOSED)
                await runner.hold(0.3)
            print("-> Move aside", flush=True)
            for q in np.vstack([up, aside]):
                await runner.send(q, CLOSED)
            await runner.hold(0.5)
            print("Measuring the drone...", flush=True)
            task = asyncio.create_task(asyncio.to_thread(measure, a))
            while not task.done():
                await runner.send(runner.q, runner.grip)
            try:
                m = task.result()
            except PlanError as e:
                raise Stopped(f"could not locate the drone: {e}")
            cv2.imwrite(str(HERE / "aruco_out" / "drone_seen.jpg"), m.pop("image"))
            right8 = right8.copy()
            right8[:7] = runner.q
        task = asyncio.create_task(asyncio.to_thread(
            planner.plan, left8[:7].astype(float), right8[:7].astype(float), m,
            a.speed, a.slide_speed, a.lower_speed, a.release_drop, a.rotation))
        while not task.done():
            await runner.send(runner.q, runner.grip)
        try:
            plan = task.result()
        except PlanError as e:
            raise Stopped(f"no safe plan: {e}")
        report(m, plan, a.clear)
        if await wait("Holding. Area clear? Type go to carry the battery to the drone and slide it in.") != "go":
            raise Stopped("not confirmed")
        for name, key in (("Rise", "rise"), ("Carry to the drone", "transit"), ("Lower", "down"),
                          ("Slide", "slide"), (f"Down {a.release_drop * 100:.1f} cm, pitch {a.rotation:+.0f} deg", "drop")):
            print(f"-> {name}", flush=True)
            for q in plan[key]:
                await runner.send(q, CLOSED)
            await runner.hold(0.4)
        shot = await asyncio.to_thread(pb.snapshot)
        Path(shot).rename(HERE / "aruco_out" / "preplace.jpg")
        print(f"Saved {HERE / 'aruco_out' / 'preplace.jpg'}.", flush=True)
        if await wait("Over the bay. Type go to release (it drops in), or abort to keep holding.") != "go":
            raise Stopped("not released")
        print("-> Release", flush=True)
        for i in range(1, int(CLOSE_S * RATE) + 1):
            await runner.send(runner.q, OPEN * i / (CLOSE_S * RATE))
        robot.set_payload("right", 0.0)
        await runner.hold(0.5)
        print("-> Lift", flush=True)
        for q in plan["lift"]:
            await runner.send(q, OPEN)
        await runner.hold(0.5)
        print("Released. Hand 5 cm up. Next: press_battery.py --here", flush=True)
        while await wait("Type done to exit (motors holding).") != "done":
            pass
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


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edge-offset", type=float, default=0.0104,
                    help="final leading edge, m to the robot's right of tag 2 along the drone (default 0.0104 = 1 in - 1.5 cm)")
    ap.add_argument("--rotation", type=float, default=5.0,
                    help="pitch the battery this many deg while lowering it --release-drop before "
                         "the release (negative: the leading edge dips; 0: none; -20 to 20, default +5)")
    ap.add_argument("--release-drop", type=float, default=0.01,
                    help="before releasing, lower the battery straight down this far, m (0-0.02, default 0.01)")
    ap.add_argument("--short-edge", type=float, default=0.125,
                    help="drone's short edge, m to the robot's right of tag 2 (default 0.125)")
    ap.add_argument("--overhang", type=float, default=0.02,
                    help="leading edge this far over the short edge when lowering (default 0.02)")
    ap.add_argument("--below-tag", type=float, default=0.01, help=argparse.SUPPRESS)
    ap.add_argument("--bottom-above-table", type=float, default=0.0805,
                    help="battery bottom above the table at the end of the first lowering and "
                         "while sliding, m (default 0.0805)")
    ap.add_argument("--table-z", type=float, default=0.293,
                    help="table top in the robot frame, for the printout (battery top 0.329 - 4.3 cm)")
    ap.add_argument("--clear", type=float, default=0.0, help=argparse.SUPPRESS)
    ap.add_argument("--speed", type=float, default=12.0, help="peak joint speed, deg/s")
    ap.add_argument("--slide-speed", type=float, default=0.045, help="slide speed into the bay, m/s (default 0.045)")
    ap.add_argument("--lower-speed", type=float, default=0.015,
                    help="lowering and back-out speed, m/s (default 0.015)")
    ap.add_argument("--measure-only", action="store_true", help="measure the drone; nothing moves")
    ap.add_argument("--back-out", type=float, default=0.0,
                    help="with --move-aside: first slide back this far (m) along the drone's axis")
    ap.add_argument("--back-yaw", type=float, default=0.0,
                    help="the drone's turn for --back-out, deg (as printed by the last run)")
    ap.add_argument("--move-aside", action="store_true",
                    help="first lift the battery 8 cm and move it 20 cm right so the camera sees the drone")
    a = ap.parse_args()
    if not (0 <= a.edge_offset <= 0.1 and 0.05 <= a.short_edge <= 0.25 and 0 <= a.overhang <= 0.08
            and 0.05 <= a.bottom_above_table <= 0.12 and 1 <= a.speed <= 20 and 0.005 <= a.slide_speed <= 0.06
            and 0.005 <= a.lower_speed <= 0.04 and 0 <= a.release_drop <= 0.02
            and -20 <= a.rotation <= 20):
        ap.error("an option is out of range")
    m = None
    if a.measure_only or not a.move_aside:
        print("Measuring the drone with the overhead camera...", flush=True)
        try:
            m = measure(a)
        except PlanError as e:
            sys.exit(f"Could not locate the drone: {e}")
        cv2.imwrite(str(HERE / "aruco_out" / "drone_seen.jpg"), m.pop("image"))
    if a.measure_only:
        report(m, None, a.clear)
        return
    asyncio.run(run(a, Planner(), m))


if __name__ == "__main__":
    main()
