#!/opt/axol/uv/tools/almond-axol/bin/python
"""battery_task_fast.py, plus: after the press both arms go back to where they
started AT THE SAME TIME, each its own way out (the left: open, back out along
its way in; the right: straight up, then to its start). If the plan check finds
the two ways out too close at some timing, the left goes first, as before.

battery_task.py, faster: the LEFT hand reaches for and grips the drone WHILE
the right hand picks the battery (when the plan check finds the two paths clear
of each other at every pairing; otherwise one after the other, as in
battery_task.py), and the press comes down and ramps up faster (--press-speed,
--press-ramp: 2x press_battery.py). Everything else is battery_task.py.

Pick the battery, place it in the drone's bay, press it home, go to the
table hover. One command, one prompt (ok before the press). REAL ROBOT. Keep the e-stop in reach.

    ~/106A_Cal/battery_task_fast2.py --plan-only   # cameras + every plan, nothing moves
    ~/106A_Cal/battery_task_fast2.py               # the whole task

Start with the arms holding at the table hover (axol_table.py --execute), the
right gripper empty, the drone clamped. It runs in order:

  1. Cameras: finds the battery WITHOUT a tag (find_battery.py: stereo point
     cloud, table plane, search box) and the drone (tag 2) before anything moves.
     Tag 2's height is measured here, once, and kept for the whole task.
  2. Plans EVERY move up front (pick, left grip, place, press path, left release,
     move to the table hover) and checks each one is within reach, clear of the
     robot's body, has no joint jumps and keeps off the table. If any check
     fails, nothing moves.
  3. 5 s countdown (Ctrl+C to cancel), then without stopping:
     pick_battery.py   open, above the battery, descend, grip, lift 10 cm
     left_hold.py      LEFT hand (right holds the battery up): open, above the
                       drone, down, in from the side, close on the drone's tip.
                       Waits until it has closed on something; empty: stop.
     re-check          tag 2 again, ORIENTATION ONLY (the arm is in the point
                       cloud now): the height and position from step 1 are kept,
                       the drone's axis is updated and the place, press and
                       hover moves are planned again from here.
     place_battery.py  rise, carry, lower, slide into the bay, lower 1 cm while
                       pitching --rotation deg (+5), release, lift 5 cm
     -- waits, holding, for you to type ok (anything else: stop and hold) --
     press_battery.py --here   close the gripper, press to the force limit,
                       unload, lift
     left_hold.py      LEFT hand: open, back out the way it came, to its start
     press_battery.py  both arms to the table hover
  4. Exits with the motors holding.

The steps run the code of those scripts (imported, so a fix there applies
here). Their run-time checks stay: tracking error, empty gripper after the grasp,
the press's force and sideways limits. Any of them, or Ctrl+C, stops the robot
where it is and exits holding.
"""

import argparse
import asyncio
from collections import deque
import math
import signal
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

import find_battery as fb
import left_hold as lh
import pick_battery as pb
import place_battery as pl
import press_battery as pr
from camera_robot import R as R_CAM, T as T_CAM
from find_aruco import Camera
from pick_right import Runner, Stopped, TRACK_TOL_DEG

HERE = Path(__file__).resolve().parent
RATE = pb.RATE
OPEN, CLOSED, CLOSE_S = pb.OPEN, pb.CLOSED, pb.CLOSE_S
FAIL = (Stopped, pr.Stopped, pb.PlanError, lh.PlanError, lh.Stopped)
HAND_JOINT = 6             # capsules riding the last wrist joint: the hand and fingers
RECHECK_MAX_DEG = 10.0
NEAR_M = 0.30              # together_check: farther apart than this everywhere, no full check     # drone axis turned more than this after the left grip: stop


# ---------------------------------------------------------------- planning
@contextmanager
def hands_may_touch(kin):
    """Within: no clearance kept between the LEFT HAND and the RIGHT HAND (the
    capsules riding each arm's last joint: hand body and fingers). Every other
    pair (arm against arm, arm against body) keeps its floor. The capsules are
    padded, and with the left hand gripping the drone 3 cm past the bay the
    right hand's slide, release, lift and press run inside them."""
    hl = kin._arms["left"].cap_joint == HAND_JOINT
    hr = kin._arms["right"].cap_joint == HAND_JOINT
    n_left = len(hl)
    arm = ~np.asarray(kin.body_pairs, bool)
    i, j = kin._pair_i, kin._pair_j
    mask = np.zeros(len(i), bool)
    mask[arm] = hl[i[arm]] & hr[j[arm] - n_left]
    saved = kin.floors.copy()
    kin.floors = saved.copy()
    kin.floors[mask] = -1.0
    try:
        yield
    finally:
        kin.floors = saved


def _step(what, fn, *args):
    try:
        return fn(*args)
    except FAIL as e:
        raise pb.PlanError(f"{what}: {e}") from None


def left_args(a):
    """left_hold.py's options, at --left-speed / --left-in-speed (2x its own)."""
    from types import SimpleNamespace
    return SimpleNamespace(from_bay=a.from_bay, below_tag=a.below_tag, tilt=None,
                           sight_margin=0.015, backoff=0.08, via=0.08,
                           speed=a.left_speed, in_speed=a.left_in_speed)


def release_check(kin, left, left_start, right7):
    """The left hand's way out (open, back along its way in, to its start) is
    clear of the robot's body and the right arm, wherever the press left it."""
    il, ir = kin.indices("left"), kin.indices("right")
    kin.set_gripper(OPEN, CLOSED)

    def full(l7):
        q = np.zeros(14)
        q[il], q[ir] = l7, right7
        return q

    floor = np.minimum(kin.clearances(full(left["q"])), 0) - 2e-3
    seg = np.vstack([left["up"], left["back"]])
    for k, ql in enumerate(seg):
        if k % 3 and k != len(seg) - 1:
            continue
        if np.any(kin.clearances(full(ql)) < floor):
            raise pb.PlanError("the left hand's way out comes too close to the right arm or the body")
    if np.degrees(np.abs(seg[-1] - left_start)).max() > 0.5:
        raise pb.PlanError("the left hand's way out does not end at its start")


def approach_check(kin, left7, right_from, place):
    """Before the slide (rise, carry, lower) the right arm keeps the usual
    clearance from the left, hands included."""
    il, ir = kin.indices("left"), kin.indices("right")
    kin.set_gripper(CLOSED, CLOSED)
    q = np.zeros(14)
    q[il], q[ir] = left7, right_from
    floor = np.minimum(kin.clearances(q), 0) - 2e-3
    for key, what in (("rise", "rise"), ("transit", "carry"), ("down", "lower")):
        seg = place[key]
        for k, qr in enumerate(seg):
            if k % 3 and k != len(seg) - 1:
                continue
            q[ir] = qr
            if np.any(kin.clearances(q) < floor):
                raise pb.PlanError(f"place: the {what} comes too close to the left arm or the body")


def plan_rest(a, place_pl, kin, m, hover, pick, left, left_start, right_from):
    """Place, press, left release, table hover: the right arm from right_from,
    the left hand gripping the drone (left['q']). From the slide on the two
    hands are not kept apart (hands_may_touch)."""
    lq = left["q"]
    # The hands may come together from the slide on (slide, release, lift,
    # press, the left hand's way out); the rest is checked as usual.
    with hands_may_touch(place_pl.kin):
        place = _step("place", place_pl.plan, lq, right_from, m, a.place_speed,
                      a.slide_speed, a.lower_speed, a.release_drop, a.rotation,
                      pl.YAW_OFFSET_DEG, pick["grip_offset"], pick["bottom_below_tip"])
    approach_check(kin, lq, right_from, place)
    press_start = place["lift"][-1]
    with hands_may_touch(kin):
        path = _step("press", pr.DownPath, kin, lq, press_start,
                     pr.MAX_APPROACH + a.max_press + pr.RUN_PAST,
                     pr.MIN_APPROACH + a.max_press + pr.RUN_PAST)
        _step("left release", release_check, kin, left, left_start, path.at(0.0))
    traj = _step("move to the table hover", pr.hover_path, kin, left_start, path.at(0.0), hover)
    with hands_may_touch(kin):  # the hands start the way out next to each other
        apart = out_check(kin, left, traj, path.at(0.0))
    return dict(place=place, path=path, hover=traj, out_together=apart is None, out_apart=apart)


def out_ticks(left, traj):
    """Both ways out at once, tick by tick: (left7, left grip, right7). The
    left opens, then backs out along its way in; the right follows traj (to its
    start); whichever finishes first holds there."""
    n = int(CLOSE_S * RATE)
    lq = [(left["q"], CLOSED + (OPEN - CLOSED) * i / n) for i in range(1, n + 1)]
    lq += [(q, OPEN) for q in np.vstack([left["up"], left["back"]])]
    rq = traj[:, 7:]
    return [(lq[min(k, len(lq) - 1)][0], lq[min(k, len(lq) - 1)][1], rq[min(k, len(rq) - 1)])
            for k in range(max(len(lq), len(rq)))]


def out_check(kin, left, traj, right0, every=8, pad=0.01):
    """Every pose of the left's way out against every pose of the right's:
    None if each pairing keeps the usual clearance, else the reason."""
    il, ir = kin.indices("left"), kin.indices("right")
    kin.set_gripper(OPEN, CLOSED)
    q = np.zeros(14)
    q[il], q[ir] = left["q"], right0
    c0 = kin.clearances(q)
    # pad for motion between samples; a pair already closer at the start may
    # not get closer than that (less 1 mm)
    thr = np.minimum(np.minimum(c0, 0) - 2e-3 + pad, c0 - 1e-3)

    def thin(seg):
        seg = np.asarray(seg, float)
        return np.vstack([seg[::every], seg[-1:]])

    L = thin(np.vstack([[left["q"]], left["up"], left["back"]]))
    R = thin(traj[:, 7:])
    for ql in L:
        q[il] = ql
        for qr in R:
            q[ir] = qr
            if np.any(kin.clearances(q) < thr):
                return "the two ways out come too close at some timing"
    return None


def together_check(kin, pick, left, left7, right7, every=8, pad=0.01):
    """Can the left hand's way to the drone run WHILE the right picks? Every
    pose of the left path (start, above the drone, down and in) against every
    pose of the right's pick (above the battery, down, lift), whatever the
    timing: each pairing keeps the usual clearance. Returns None or the reason."""
    il, ir = kin.indices("left"), kin.indices("right")
    kin.set_gripper(OPEN, OPEN)
    q = np.zeros(14)
    q[il], q[ir] = left7, right7
    floor = np.minimum(kin.clearances(q), 0) - 2e-3 + pad  # pad: motion between samples

    def thin(seg):
        seg = np.asarray(seg, float)
        return np.vstack([seg[::every], seg[-1:]])

    L = thin(np.vstack([[left7], left["transit"], left["down"]]))
    R = thin(np.vstack([[right7], pick["transit"], pick["down"], pick["up"]]))

    def points(seg, side):  # joint origins, tip, and capsule ends: (n, k, 3)
        out = []
        for qs in seg:
            f = kin.frames(qs, side)
            out.append(np.vstack([f.origins, f.tip[0][None], f.cap_a, f.cap_b]))
        return np.asarray(out)

    PL, PR = points(L, "left"), points(R, "right")
    # Only pairings with some point of each arm within NEAR_M need the full check.
    for a_, ql in enumerate(L):
        d = np.linalg.norm(PL[a_][None, :, None, :] - PR[:, None, :, :], axis=-1).min(axis=(1, 2))
        q[il] = ql
        for b_ in np.flatnonzero(d < NEAR_M):
            q[ir] = R[b_]
            if np.any(kin.clearances(q) < floor):
                return "the two arms' paths come too close at some timing"
    return None


def left_ticks(left, left7, grip0):
    """The left hand's grip, tick by tick: open, above the drone, down and in,
    close (as left_hold.py / battery_task.py)."""
    n = int(CLOSE_S * RATE)
    t = [(left7, grip0 + (OPEN - grip0) * i / n) for i in range(1, n + 1)]
    t += [(q, OPEN) for q in left["transit"]]
    t += [(left["transit"][-1], OPEN)] * int(0.5 * RATE)
    t += [(q, OPEN) for q in left["down"]]
    q_g = left["down"][-1]
    t += [(q_g, OPEN)] * int(0.5 * RATE)
    t += [(q_g, OPEN + (CLOSED - OPEN) * i / n) for i in range(1, n + 1)]
    t += [(q_g, CLOSED)] * int(0.7 * RATE)
    return t


def plan_all(a, pick_pl, place_pl, left_pl, kin, b, m, ml, site, hover, left7, right7):
    """Every move, from the arms' current joints. Raises on any failed check."""
    pick = _step("pick", pick_pl.plan, left7, right7, b, a.speed, a.descend,
                 a.grip_shift, m["s"])
    # The left hand grips while the right holds the battery up (pick["up"][-1]).
    left, n_reach, n_tried = _step("left grip", left_pl.plan, ml, site, left7,
                                   pick["up"][-1], left_args(a))
    rest = plan_rest(a, place_pl, kin, m, hover, pick, left, left7, pick["up"][-1])
    apart = together_check(kin, pick, left, left7, right7)
    return dict(pick=pick, left=left, left_n=(n_reach, n_tried), together=apart is None,
                apart=apart, **rest)


def recheck_yaw(m, a, frames=15, need=5):
    """Tag 2 again, for the drone's ORIENTATION only: its corners are put on
    the plane at the height measured at the start (no point cloud: the left arm
    is in it now). Returns a copy of m with yaw, s, start and end updated; the
    tag's position and height are kept. Also the shift seen (m) and an image."""
    p = cv2.aruco.DetectorParameters()
    p.minMarkerPerimeterRate = 0.015
    p.perspectiveRemovePixelPerCell = 8          # the tag is ~35 px: read each cell finer
    p.perspectiveRemoveIgnoredMarginPerCell = 0.2
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)
    cam = Camera(pb.OVERHEAD, "overhead", "HD1200", stereo=True)
    seen, img, tries = [], None, 0
    try:
        while len(seen) < frames and tries < frames * 4:
            tries += 1
            im = cam.read()
            if im is None:
                continue
            img = im
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            for sc in (1, 2):
                g = gray if sc == 1 else cv2.resize(gray, None, fx=sc, fy=sc,
                                                    interpolation=cv2.INTER_CUBIC)
                cs, ids, _ = det.detectMarkers(g)
                found = [(c.reshape(4, 2) + 0.5) / sc - 0.5
                         for c, i in zip(cs, [] if ids is None else ids.ravel()) if int(i) == 2]
                if found:
                    seen.append(found[0])
                    break
        K = cam.K
    finally:
        cam.zed.close()
    if len(seen) < need:
        raise pb.PlanError(f"orientation re-check: tag 2 seen in only {len(seen)} of {tries} frames")
    z = float(m["tag"][2])                      # the height from the start, kept
    yaws, cen = [], []
    for c in seen:
        P = []
        for u, v in c:
            d = R_CAM @ np.linalg.solve(K, [u, v, 1.0])
            P.append(T_CAM + d * (z - T_CAM[2]) / d[2])
        cen.append(np.mean(P, 0))
        for j in range(4):
            e = P[(j + 1) % 4] - P[j]
            yaws.append((math.atan2(e[1], e[0]) + math.pi / 4) % (math.pi / 2) - math.pi / 4)
    yaw = float(np.median(yaws))
    shift = np.median(cen, 0)[:2] - m["tag"][:2]
    s = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    tag = np.asarray(m["tag"], float)
    m2 = dict(m, yaw=yaw, s=s,
              end=tag - s * (a.edge_offset + pl.LENGTH / 2),
              start=tag - s * (a.short_edge - a.overhang + pl.LENGTH / 2))
    return m2, shift, len(seen), img


def report(b, m, p, ml=None, site=None, a=None):
    print("\n=== Pick ===")
    fb.report_notag(b, p["pick"])
    g = p["pick"]["grasp"][:2] - b["centre"]
    if np.linalg.norm(g) > 1e-4:
        print(f"  grip {np.linalg.norm(g) * 100:.1f} cm off centre toward the end that goes into the bay "
              f"first: grasp at forward {p['pick']['grasp'][0]:.3f} left {p['pick']['grasp'][1]:+.3f} "
              f"(battery still ends in the same place; the hand moves {np.linalg.norm(g) * 100:.1f} cm further along the slide)")
    if ml is not None:
        print("=== Left hand grips the drone (left_hold.py) ===")
        lh.report(ml, site, p["left"], *p["left_n"], left_args(a))
    print("=== Place ===")
    pl.report(m, p["place"])
    print("=== Press ===")
    print(f"  straight down from 5 cm above the bay, hand {p['path'].tilt:.0f} deg from vertical, "
          f"path {p['path'].s[-1] * 100:.1f} cm deep: contact must come within "
          f"{(p['path'].s[-1] - pr.RUN_PAST) * 100:.1f} cm")
    print("  left hand grips the drone " + ("WHILE the right picks the battery" if p["together"]
          else f"AFTER the pick ({p['apart']})"))
    print(f"  press: down {pr.SPEED * 1000:.0f} mm/s, force ramp {pr.RAMP_N_S:.0f} N/s")
    print("  after the press both arms go back to their start " + ("AT THE SAME TIME"
          if p["out_together"] else f"one after the other ({p['out_apart']})"))
    print(f"  then the left hand opens and backs out ({len(p['left']['up']) / RATE:.1f} + "
          f"{len(p['left']['back']) / RATE:.0f} s), then {len(p['hover']) / RATE:.0f} s to the "
          f"table hover\n", flush=True)


# ---------------------------------------------------------------- robot
async def run(a, pick_pl, place_pl, left_pl, kin, b, m, ml, site, hover):
    if subprocess.run(["pgrep", "-f", "axol-rt serve"], capture_output=True).returncode == 0:
        sys.exit("Another program is driving the arms. Stop it first (its motors stay holding).")
    from almond_axol.constants import ARM_JOINTS
    from almond_axol.robot import Axol

    robot = Axol()
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    lines = asyncio.Queue()
    connected, runner, press = False, None, None
    direct = None        # once the press starts: (left8, grip) held on a stop
    done = False

    async def hold_while(fn, *args):
        task = asyncio.create_task(asyncio.to_thread(fn, *args))
        while not task.done():
            await runner.send(runner.q, runner.grip)
        return task.result()

    def left_tracking(cmd7):
        err = np.degrees(np.abs(np.asarray(robot.left.positions[:7], float) - cmd7))
        if not np.isfinite(err).all() or err.max() > TRACK_TOL_DEG:
            raise Stopped(f"left arm tracking error {err.max():.1f} deg")

    async def lsend(q7, grip):
        """One tick: the left arm to q7/grip, the right arm holding."""
        left_tracking(runner.left8[:7].astype(float))
        runner.left8 = np.append(q7, grip).astype(np.float32)
        await runner.send(runner.q, runner.grip)

    async def lgripper(target):
        q7, g0 = runner.left8[:7].astype(float), float(runner.left8[7])
        n = int(CLOSE_S * RATE)
        for i in range(1, n + 1):
            await lsend(q7, g0 + (target - g0) * i / n)

    try:
        await robot.enable()
        connected = True
        if robot.left is None or robot.right is None:
            raise Stopped("both arms must be connected")
        loop.add_signal_handler(signal.SIGINT, stop.set)

        def on_line():
            line = sys.stdin.readline()
            if line:
                lines.put_nowait(line.strip().lower())
            else:
                loop.remove_reader(sys.stdin)
                stop.set()

        loop.add_reader(sys.stdin, on_line)
        left8, right8 = robot.left.positions.copy(), robot.right.positions.copy()
        robot.reset_command_state()
        runner = Runner(robot, left8, True)
        runner.stop = stop
        runner.q, runner.grip = right8[:7].astype(float), float(right8[7])
        l7 = left8[:7].astype(float)
        hover = (l7.copy(), right8[:7].astype(float))  # back to where each arm started

        lsched = deque()
        right_send = runner.send

        async def send_both(q, grip):
            """The right's tick; the left takes its next scheduled tick with it."""
            if lsched:
                q7, g = lsched.popleft()
                left_tracking(runner.left8[:7].astype(float))
                runner.left8 = np.append(q7, g).astype(np.float32)
            await right_send(q, grip)

        runner.send = send_both

        print("Planning every move from here (holding)...", flush=True)
        try:
            p = await hold_while(plan_all, a, pick_pl, place_pl, left_pl, kin, b, m, ml, site,
                                 hover, l7, right8[:7].astype(float))
        except pb.PlanError as e:
            raise Stopped(f"no safe plan, nothing moved. {e}")
        report(b, m, p, ml, site, a)
        await hold_while(lh.plan_picture, left_pl, ml, p["left"], HERE / "aruco_out" / "left_hold_plan.jpg")
        for s in range(5, 0, -1):
            print(f"Starting in {s} s (Ctrl+C to cancel)...", flush=True)
            await runner.hold(1.0)

        # ------------------------------------------------ 1. pick (pick_battery.py)
        pick = p["pick"]
        if p["together"]:
            lsched.extend(left_ticks(p["left"], l7, float(runner.left8[7])))
            print("== PICK (the left hand grips the drone at the same time) ==", flush=True)
        print("== PICK ==\n-> Open gripper", flush=True)
        g0 = runner.grip
        for i in range(1, int(CLOSE_S * RATE) + 1):
            await runner.send(runner.q, g0 + (OPEN - g0) * i / (CLOSE_S * RATE))
        print("-> Move above the battery", flush=True)
        for q in pick["transit"]:
            await runner.send(q, OPEN)
        await runner.hold(0.8)
        shot = await hold_while(pb.snapshot)
        print(f"   saved {shot}", flush=True)
        print("-> Descend", flush=True)
        for q in pick["down"]:
            await runner.send(q, OPEN)
        await runner.hold(0.5)
        print("-> Close gripper", flush=True)
        for i in range(1, int(CLOSE_S * RATE) + 1):
            await runner.send(runner.q, OPEN + (CLOSED - OPEN) * i / (CLOSE_S * RATE))
        await runner.hold(0.7)
        g = float(robot.right.positions[7])
        print(f"   gripper stopped at {g:.2f} (0 closed, 1 open)", flush=True)
        if g < pb.EMPTY_GRIP:
            raise Stopped("nothing in the gripper. Holding at the bottom, gripper closed")
        if a.mass:
            robot.set_payload("right", a.mass, (0.0, 0.0, -0.145))
        print("-> Lift", flush=True)
        for q in pick["up"]:
            await runner.send(q, CLOSED)
        await runner.hold(0.5)

        # ------------------------------------------------ 1b. left hand grips the drone (left_hold.py)
        left = p["left"]
        if not p["together"]:
            print("== LEFT HAND: grip the drone ==", flush=True)
            lsched.extend(left_ticks(left, l7, float(runner.left8[7])))
        elif lsched:
            print(f"-> Waiting for the left hand ({len(lsched) / RATE:.1f} s)", flush=True)
        while lsched:  # the right holds while the left finishes
            await runner.send(runner.q, runner.grip)
        g = float(robot.left.positions[7])
        print(f"   left gripper stopped at {g:.2f} (0 closed, 1 open)", flush=True)
        if g < lh.EMPTY_GRIP:
            raise Stopped("nothing in the left gripper. Holding here, both grippers as they are")

        # ------------------------------------------------ 1c. orientation re-check (tag 2)
        print("-> Re-check the drone's orientation (tag 2; height and position kept)", flush=True)
        m2, shift, n_seen, img = await hold_while(recheck_yaw, m, a)
        if img is not None:
            cv2.imwrite(str(HERE / "aruco_out" / "left_grip.jpg"), img)
        dyaw = math.degrees(m2["yaw"] - m["yaw"])
        print(f"   tag 2 in {n_seen} frames: axis {math.degrees(m2['yaw']):+.2f} deg "
              f"({dyaw:+.2f} deg from the start); the tag looks {np.linalg.norm(shift) * 1000:.1f} mm "
              f"from where it was (not used)", flush=True)
        if abs(dyaw) > RECHECK_MAX_DEG:
            raise Stopped(f"the drone turned {dyaw:+.1f} deg (limit {RECHECK_MAX_DEG:.0f}). "
                          "Holding: left gripping the drone, right holding the battery")
        m = m2
        print("   planning place, press and hover again (holding)...", flush=True)
        rest = await hold_while(plan_rest, a, place_pl, kin, m, hover, pick, left, l7,
                                runner.q.copy())
        p.update(rest)
        print("=== Place (re-planned) ===")
        pl.report(m, p["place"])

        # ------------------------------------------------ 2. place (place_battery.py)
        place = p["place"]
        print("== PLACE ==", flush=True)
        for name, key in (("Rise", "rise"), ("Carry to the drone", "transit"), ("Lower", "down"),
                          ("Slide", "slide"), (f"Down {a.release_drop * 100:.1f} cm, pitch {a.rotation:+.0f} deg", "drop")):
            print(f"-> {name}", flush=True)
            for q in place[key]:
                await runner.send(q, CLOSED)
            await runner.hold(0.4)
        shot = await hold_while(pb.snapshot)
        Path(shot).rename(HERE / "aruco_out" / "preplace.jpg")
        print(f"   saved {HERE / 'aruco_out' / 'preplace.jpg'}", flush=True)
        print("-> Release", flush=True)
        for i in range(1, int(CLOSE_S * RATE) + 1):
            await runner.send(runner.q, OPEN * i / (CLOSE_S * RATE))
        robot.set_payload("right", 0.0)
        await runner.hold(0.5)
        print("-> Lift", flush=True)
        for q in place["lift"]:
            await runner.send(q, OPEN)
        await runner.hold(0.5)

        # ------------------------------------------------ ok before the press
        while not lines.empty():
            lines.get_nowait()  # ignore anything typed earlier
        print("Placed. Holding. Check the battery is in the bay, then type ok to press "
              "(anything else stops here, holding).", flush=True)
        while lines.empty():
            await runner.send(runner.q, runner.grip)
        if lines.get_nowait() != "ok":
            raise Stopped("press not confirmed")

        # ------------------------------------------------ 3. press (press_battery.py --here)
        print("== PRESS ==", flush=True)
        path = p["path"]
        cfg = robot.right._arm_config  # the gains actually in use
        gains = [getattr(cfg, j.value).kp for j in ARM_JOINTS]
        friction = [abs(getattr(cfg, j.value).friction.fc) for j in ARM_JOINTS]
        calib = pr.load_calib()
        if not calib["scaled"]:
            print("   note: force is NOT calibrated against a scale yet", flush=True)
        left8 = runner.left8.copy()
        start8 = np.append(runner.q, OPEN).astype(np.float32)
        direct = [left8, OPEN]
        press = pr.Press(robot, path, left8, start8, gains, friction, calib["scale"],
                         a.max_force, a, stop)
        robot.set_spring_caps(press.caps())
        print("-> Close gripper", flush=True)
        await press.close()
        direct[1] = CLOSED
        print("-> Down", flush=True)
        await press.approach()
        print(f"-> Press (limit {a.max_force:.0f} N)", flush=True)
        result = await press.press()
        await press.retreat()
        print(f"   peak force {press.peak:.1f} N", flush=True)
        press.save_log(result)
        press = None

        robot.set_spring_caps(None)  # full torque for the moves and the hold
        traj = p["hover"]
        if p["out_together"]:
            # ------------------------------------------------ 4. both back to their start, together
            print("-> Both arms back to their start (left opens and backs out, right up and over)",
                  flush=True)
            for k, (ql, gl, qr) in enumerate(out_ticks(left, traj)):
                if stop.is_set():
                    raise Stopped("Ctrl+C")
                if robot.limp or robot.fault:
                    raise Stopped(f"robot stopped tracking: {robot.limp or robot.fault}")
                direct[0] = np.append(ql, gl).astype(np.float32)
                await robot.motion_control(left=direct[0],
                                           right=np.append(qr, CLOSED).astype(np.float32))
                await asyncio.sleep(1 / RATE)
                if k % 5 == 0:
                    ml, mr = robot.left.positions, robot.right.positions
                    lag = np.degrees(np.abs(np.r_[ml[:7], mr[:7]] - np.r_[ql, qr])).max()
                    if not np.isfinite(lag) or lag > pr.HOVER_TRACK_DEG:
                        raise Stopped(f"a joint lagged {lag:.0f} deg on the way back")
            done = True
            print("DONE: battery placed and pressed, arms back at their start.", flush=True)
            return

        # ------------------------------------------------ 4a. left hand lets go (left_hold.py release)
        r_hold = np.append(path.at(0.0), CLOSED).astype(np.float32)

        async def direct_left(q7, grip):
            if stop.is_set():
                raise Stopped("Ctrl+C")
            if robot.limp or robot.fault:
                raise Stopped(f"robot stopped tracking: {robot.limp or robot.fault}")
            left_tracking(np.asarray(direct[0][:7], float))
            direct[0] = np.append(q7, grip).astype(np.float32)
            await robot.motion_control(left=direct[0], right=r_hold)
            await asyncio.sleep(1 / RATE)

        print("-> Open left gripper", flush=True)
        q_l = left8[:7].astype(float)
        for i in range(1, int(CLOSE_S * RATE) + 1):
            await direct_left(q_l, CLOSED + (OPEN - CLOSED) * i / (CLOSE_S * RATE))
        print("-> Left hand backs out", flush=True)
        for q in np.vstack([left["up"], left["back"]]):
            await direct_left(q, OPEN)
        for _ in range(int(0.5 * RATE)):
            await direct_left(direct[0][:7], OPEN)
        left8 = direct[0].copy()

        # ------------------------------------------------ 4b. back to the start (press_battery.py hover path)
        print("-> Right arm back to its start", flush=True)
        lg = np.float32(left8[7])
        for k, row in enumerate(traj):
            if stop.is_set():
                raise Stopped("Ctrl+C")
            if robot.limp or robot.fault:
                raise Stopped(f"robot stopped tracking: {robot.limp or robot.fault}")
            await robot.motion_control(left=np.append(row[:7], lg).astype(np.float32),
                                       right=np.append(row[7:], CLOSED).astype(np.float32))
            await asyncio.sleep(1 / RATE)
            if k % 5 == 0:
                ml, mr = robot.left.positions, robot.right.positions
                lag = np.degrees(np.abs(np.r_[ml[:7], mr[:7]] - row)).max()
                if not np.isfinite(lag) or lag > pr.HOVER_TRACK_DEG:
                    raise Stopped(f"a joint lagged {lag:.0f} deg on the way to the hover")
        direct = [np.append(traj[-1][:7], lg).astype(np.float32), CLOSED]
        done = True
        print("DONE: battery placed and pressed, arms at the table hover.", flush=True)
    except FAIL as e:
        print(f"Stopped: {e}.", flush=True)
    finally:
        if connected:
            hold_l = robot.left.positions.copy()
            hold_r = robot.right.positions.copy()
            if direct is not None:
                # Press or later: hold where the hand IS (takes any push off).
                if done:
                    hold_r[:7] = traj[-1][7:]
                hold_l[:] = direct[0]
                hold_r[7] = direct[1]
            elif runner is not None and runner.q is not None:
                if np.degrees(np.abs(hold_r[:7] - runner.q)).max() < TRACK_TOL_DEG:
                    hold_r[:7] = runner.q
                hold_l[:] = runner.left8
                hold_r[7] = runner.grip
            robot.reset_command_state()
            for _ in range(int(0.5 * RATE)):
                await robot.motion_control(left=hold_l.astype(np.float32),
                                           right=hold_r.astype(np.float32))
                await asyncio.sleep(1 / RATE)
            if press is not None:
                press.save_log("stopped")
            if direct is not None:
                robot.set_spring_caps(None)
                for _ in range(int(0.5 * RATE)):
                    await robot.motion_control(left=hold_l.astype(np.float32),
                                               right=hold_r.astype(np.float32))
                    await asyncio.sleep(1 / RATE)
            await robot.disconnect()
            print("Disconnected. Motors STILL POWERED and holding.", flush=True)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("pick (pick_battery.py)")
    g.add_argument("--speed", type=float, default=24.0, help="peak joint speed, deg/s (default 24)")
    g.add_argument("--descend", type=float, default=0.04, help="descent speed, m/s (default 0.04)")
    g.add_argument("--mass", type=float, default=0.0, help="battery mass, kg (0-1)")
    g = ap.add_argument_group("left hand (left_hold.py)")
    g.add_argument("--from-bay", type=float, default=0.03,
                   help="left grip this far past the bay's end, toward the tip, m (default 0.03)")
    g.add_argument("--below-tag", type=float, default=0.03,
                   help="left finger ends this far below tag 2's height, m (default 0.03)")
    g.add_argument("--left-speed", type=float, default=30.0,
                   help="left arm peak joint speed, deg/s (default 30: 2x left_hold.py)")
    g.add_argument("--left-in-speed", type=float, default=0.04,
                   help="left hand's straight moves, m/s (default 0.04: 2x left_hold.py)")
    g = ap.add_argument_group("place (place_battery.py)")
    g.add_argument("--place-speed", type=float, default=12.0, help="peak joint speed, deg/s (default 12)")
    g.add_argument("--edge-offset", type=float, default=0.0104)
    g.add_argument("--release-drop", type=float, default=0.01)
    g.add_argument("--grip-shift", type=float, default=0.015,
                   help="grip the battery this far (m) off its centre toward the end that goes into "
                        "the bay first; the battery still ends in the same place (0-0.03, default 0.015)")
    g.add_argument("--rotation", type=float, default=5.0,
                   help="pitch while lowering --release-drop, deg (negative: the leading edge "
                        "dips; 0: none; -20 to 20, default +5)")
    g.add_argument("--short-edge", type=float, default=0.125)
    g.add_argument("--overhang", type=float, default=0.02)
    g.add_argument("--bottom-above-table", type=float, default=0.0805)
    g.add_argument("--table-z", type=float, default=0.293)
    g.add_argument("--slide-speed", type=float, default=0.045)
    g.add_argument("--lower-speed", type=float, default=0.015)
    g = ap.add_argument_group("press (press_battery.py)")
    g.add_argument("--max-force", type=float, default=pr.PRESS_N,
                   help=f"force limit, N (default {pr.PRESS_N:.0f}, at most {pr.HARD_MAX_N:.0f})")
    g.add_argument("--max-press", type=float, default=0.03, help="path planned past contact, m")
    g.add_argument("--press-speed", type=float, default=2 * pr.SPEED,
                   help=f"down before contact (and 2x that back up), m/s (default {2 * pr.SPEED:.3f}: "
                        "2x press_battery.py)")
    g.add_argument("--press-ramp", type=float, default=2 * pr.RAMP_N_S,
                   help=f"force ramp, N/s (default {2 * pr.RAMP_N_S:.0f}: 2x press_battery.py)")
    ap.add_argument("--plan-only", action="store_true",
                    help="cameras and every plan from the table hover; nothing moves")
    a = ap.parse_args()
    if not (1 <= a.speed <= 30 and 0.005 <= a.descend <= 0.05 and 0 <= a.mass <= 1):
        ap.error("--speed 1-30, --descend 0.005-0.05, --mass 0-1")
    if not (0 <= a.edge_offset <= 0.1 and 0.05 <= a.short_edge <= 0.25 and 0 <= a.overhang <= 0.08
            and 0.05 <= a.bottom_above_table <= 0.12 and 1 <= a.place_speed <= 20
            and 0.005 <= a.slide_speed <= 0.06 and 0.005 <= a.lower_speed <= 0.04
            and 0 <= a.release_drop <= 0.02 and -20 <= a.rotation <= 20
            and 0 <= a.grip_shift <= 0.03):
        ap.error("a place option is out of range")
    if not (0.02 <= a.from_bay <= 0.08 and 0.0 <= a.below_tag <= 0.06
            and 1 <= a.left_speed <= 40 and 0.005 <= a.left_in_speed <= 0.06):
        ap.error("a left-hand option is out of range")
    if not (5 <= a.max_force <= pr.HARD_MAX_N and 0.002 <= a.max_press <= 0.03):
        ap.error(f"--max-force 5-{pr.HARD_MAX_N:.0f}, --max-press 0.002-0.03")
    if not (0.002 <= a.press_speed <= 0.015 and 1 <= a.press_ramp <= 12):
        ap.error("--press-speed 0.002-0.015, --press-ramp 1-12")
    pr.SPEED, pr.RAMP_N_S = a.press_speed, a.press_ramp  # read by press_battery's Press

    print("Measuring the battery with the overhead camera (no tag, find_battery.py)...", flush=True)
    try:
        f = fb.measure()
    except RuntimeError as e:
        sys.exit(f"Could not locate the battery: {e}")
    if not f["shape_ok"]:
        sys.exit("Could not locate the battery: the shape found does not match it "
                 "(see aruco_out/battery_found.jpg)")
    # Fixed grasp height: fingertips fb.TIP_ABOVE_TABLE (1.5 cm) above the table
    # plane (RANSAC) under the battery, whatever its top measures.
    b = dict(centre=np.asarray(f["centre"], float), top=float(f["top"]),
             width_dir=np.asarray(f["width_dir"], float), extent=f["extent"],
             table_z=f["table_z"], grasp_z=f["table_z"] + fb.TIP_ABOVE_TABLE + pb.FINGER_BELOW_TIP)
    print("Measuring the drone with the overhead camera...", flush=True)
    try:
        m = pl.measure(a)
    except pb.PlanError as e:
        sys.exit(f"Could not locate the drone: {e}")
    cv2.imwrite(str(HERE / "aruco_out" / "drone_seen.jpg"), m.pop("image"))
    print("Measuring the drone for the left hand (left_hold.py)...", flush=True)
    try:
        ml = lh.measure_drone()
        site = lh.grip_site(ml, a.from_bay, a.below_tag)
    except lh.PlanError as e:
        sys.exit(f"Could not measure the drone for the left hand: {e}")

    print("Loading the planners and the table hover...", flush=True)
    pick_pl = pb.Planner(wrist3_margin_deg=15)
    place_pl = pl.Planner()
    left_pl = lh.Planner()
    from almond_axol.kinematics.arm_ik import ArmKinematics
    kin = ArmKinematics()
    hover = pr.table_hover()

    if a.plan_only:
        left, right = hover
        print("Plan-only: planning from the table hover (axol_table.py defaults).", flush=True)
        try:
            p = plan_all(a, pick_pl, place_pl, left_pl, kin, b, m, ml, site, hover, left, right)
        except pb.PlanError as e:
            sys.exit(f"No safe plan: {e}")
        report(b, m, p, ml, site, a)
        lh.plan_picture(left_pl, ml, p["left"], HERE / "aruco_out" / "left_hold_plan.jpg")
        print("All plans pass. Nothing moved.")
        return
    asyncio.run(run(a, pick_pl, place_pl, left_pl, kin, b, m, ml, site, hover))


if __name__ == "__main__":
    main()
