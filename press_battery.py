#!/home/user/axol/.venv/bin/python
"""Press a battery straight down with the closed right gripper up to 30 N.
REAL ROBOT. Keep the e-stop in reach.

    ~/106A_Cal/press_battery.py --calibrate   # 1. press a kitchen scale, type its readings
    ~/106A_Cal/press_battery.py               # 2. press to 30 N (--max-force to change)

Start with both arms HANGING AT REST and the grippers EMPTY: bring-up resets the
motors (about 2.5 s without torque) and sweeps both grippers closed and open.
Then guide the right hand straight above the battery, fingertips pointing down
and at least 2 cm ABOVE it (any height the arm can reach straight down from, up
to 20 cm), and press Enter. The first 1.5 cm must be free air: the script uses
it to zero the force reading.

It moves down slowly, finds contact, ramps up a vertical force to the force
limit (30 N), holds it 0.5 s, then unloads and lifts. No click detection and
no travel limit: only the force decides. Ctrl+C unloads and holds.

There is no force sensor. Force is estimated from motor torque, so joint friction
limits it to a few newtons. The drone must be supported and unable to slide.
Results are kept in ~/106A_Cal/press_calibration.json, recordings in ~/106A_Cal/press_logs/.
"""

import argparse
import asyncio
import csv
import json
import math
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from almond_axol.constants import ARM_JOINTS
from almond_axol.kinematics.arm_ik import ArmKinematics

RATE = 100.0
CALIB = Path(__file__).resolve().parent / "press_calibration.json"
LOGS = Path(__file__).resolve().parent / "press_logs"

HARD_MAX_N = 50.0  # no setting goes above this
PRESS_N = 30.0  # default force limit
SCALE_LEVELS_N = (5.0, 10.0, 15.0)

SPEED = 0.005  # m/s down, before contact
TARE_FROM, TARE_TO = 0.006, 0.012  # free-air travel (m) used to zero the force
TARE_MAX_DRIFT_N = 2.5
CONTACT_N, CONTACT_TICKS = 3.0, 6
RAMP_N_S = 4.0
FOLLOW_SPEED = 0.003  # m/s, how fast the reference follows the battery down
MAX_APPROACH = 0.20  # m down before contact must have happened, if the arm reaches
MIN_APPROACH = 0.02  # the straight-down path must reach at least this far before contact
RUN_PAST = 0.005  # m of path planned below the travel limits
LATERAL_M = 0.012  # stop if the hand slides sideways this far
CMD_OVER_N = 8.0  # commanded push may exceed the estimate by this much (friction)
HANGING_Z = 0.06
HOVER_SPEED_DEG = 20.0  # peak joint speed on the way to the table hover, deg/s
HOVER_RISE_STEP = 0.005  # m between IK points on the straight rise
HOVER_TRACK_DEG = 5.0  # stop if a joint lags its command by more than this


class Stopped(RuntimeError):
    pass


def load_calib():
    try:
        d = json.loads(CALIB.read_text())
        s = float(d.get("scale", 1.0))
        clicks = [float(x) for x in d.get("seated_peaks_n", [])]
        if 0.4 <= s <= 2.5 and all(0 < x <= 2 * HARD_MAX_N for x in clicks):
            return {"scale": s, "scaled": bool(d.get("scaled")), "seated_peaks_n": clicks}
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return {"scale": 1.0, "scaled": False, "seated_peaks_n": []}


def save_calib(c):
    CALIB.write_text(json.dumps(c, indent=2) + "\n")


class DownPath:
    """Joint path straight down from the start, fixed hand orientation."""

    def __init__(self, kin, left, right, depth, min_depth=None):
        """Plans up to depth; stops early where the arm can't go on, as long as
        it got at least min_depth (default: all of depth)."""
        self.kin = kin
        q = np.zeros(14)
        q[kin.indices("left")], q[kin.indices("right")] = left, right
        idx = kin.indices("right")
        kin.set_gripper(1.0, 0.0)
        pos, rot = kin.tip(q, "right")
        tilt = math.degrees(math.acos(np.clip(rot[2, 2], -1, 1)))
        if tilt > 25:
            raise Stopped(f"the fingers are {tilt:.0f} deg from straight down (limit 25)")
        self.start, self.rot, self.tilt = np.array(pos), np.array(rot), tilt
        floor = np.minimum(kin.clearances(q), 0) - 2e-3
        n = math.ceil(depth / 0.002) + 1
        self.s = np.linspace(0, depth, n)
        min_depth = depth if min_depth is None else min_depth
        rows = [q[idx].copy()]
        for s in self.s[1:]:
            r = kin.solve(q, "right", (pos - [0, 0, s], rot))
            problem = None
            if r.position_error > 1e-3 or r.orientation_error > math.radians(2):
                problem = f"the arm can't reach {s * 100:.1f} cm down from here"
            else:
                q_new = np.asarray(r.q, float)
                if np.any(kin.clearances(q_new) < floor):
                    problem = "the arm would come too close to the robot's body"
                elif np.abs(q_new[idx] - rows[-1]).max() > 0.05:
                    problem = "a joint would jump on the way down"
            if problem:
                if self.s[len(rows) - 1] < min_depth:  # deepest point planned
                    raise Stopped(problem)
                break
            q = q_new
            rows.append(q[idx].copy())
        self.q = np.array(rows)
        self.s = self.s[:len(rows)]

    def at(self, s):
        return np.array([np.interp(s, self.s, self.q[:, j]) for j in range(7)])

    def tip(self, q7):
        f = self.kin.frames(np.asarray(q7, float), "right")
        return f.tip[0], f.jacobian(f.tip[0])[:3]


def table_hover():
    """(left7, right7) of axol_table.py's working hover with its default table."""
    import axol_table as at
    from importlib.util import find_spec
    urdf = (Path(find_spec("almond_axol").origin).parent / "kinematics" / "urdf"
            / "axol_standalone.urdf")
    return [np.asarray(at.make_plan(at.Arm(urdf, side), 0.10, 0.74 - 1.307, .035, .04)[-1][-1],
                       float) for side in ("left", "right")]


def _quintic(t):
    return t ** 3 * (10 - 15 * t + 6 * t * t)


def hover_path(kin, left7, right7, hover):
    """Both arms from where they are to the table hover. The right hand goes
    straight up (orientation fixed) to the hover height, then in a straight
    line to the hover, turning smoothly; the left arm moves to its hover by
    joint interpolation at the same time. Checked against the robot's body and
    against dipping. Returns an (n, 14) array [left7, right7] per 1/RATE tick."""
    from scipy.spatial.transform import Rotation, Slerp
    hl, hr = (np.asarray(x, float) for x in hover)
    il, ir = kin.indices("left"), kin.indices("right")
    kin.set_gripper(1.0, 0.0)

    def full(l7, r7):
        q = np.zeros(14)
        q[il], q[ir] = l7, r7
        return q

    def solve(q, pos, rot, what):
        r = kin.solve(q, "right", (pos, rot))
        if r.position_error > 2e-3 or r.orientation_error > math.radians(2):
            raise Stopped(f"the arm can't {what}")
        return np.asarray(r.q, float)

    q0 = full(left7, right7)
    floor = np.minimum(kin.clearances(q0), 0) - 2e-3
    p0, r0 = (np.asarray(x, float) for x in kin.tip(q0, "right"))
    ph, rh = (np.asarray(x, float) for x in kin.tip(full(hl, hr), "right"))

    # 1. Straight up toward the hover height (never down), as far as the arm
    # can with the hand's orientation fixed; at least 1 cm.
    knots, q = [np.r_[left7, right7]], q0
    rise, done = max(0.0, ph[2] - p0[2]), 0.0
    for dz in np.linspace(0, rise, math.ceil(rise / HOVER_RISE_STEP) + 1)[1:]:
        try:
            q = solve(q, p0 + [0, 0, dz], r0, f"rise {dz * 100:.1f} cm straight up from here")
        except Stopped:
            if done < min(0.01, rise):
                raise
            break
        knots.append(np.r_[left7, q[ir]])
        done = dz
    # 2. Straight line to the hover tip pose, turning smoothly; left arm along.
    pu = p0 + [0, 0, done]
    slerp = Slerp([0, 1], Rotation.from_matrix([r0, rh]))
    n = max(30, math.ceil(np.linalg.norm(ph - pu) / 0.01))
    for u in np.linspace(0, 1, n + 1)[1:]:
        q = solve(q, pu + u * (ph - pu), slerp([u]).as_matrix()[0],
                  f"reach the table hover ({u * 100:.0f}%)")
        knots.append(np.r_[left7 + u * (hl - left7), q[ir]])
    # 3. Same hand pose, settle into axol_table.py's exact joint angles.
    knots.append(np.r_[hl, hr])
    knots = np.array(knots)

    # Time it by joint distance: quintic, peak joint speed HOVER_SPEED_DEG.
    vmax = math.radians(HOVER_SPEED_DEG) / RATE
    dist = np.r_[0, np.cumsum(np.abs(np.diff(knots, axis=0)).max(1))]
    if dist[-1] < 1e-6:
        return knots[-1:]
    steps = max(50, math.ceil(1.875 * dist[-1] / vmax))
    while True:
        u = _quintic(np.arange(1, steps + 1) / steps) * dist[-1]
        traj = np.stack([np.interp(u, dist, knots[:, j]) for j in range(14)], 1)
        peak = np.abs(np.diff(np.vstack([knots[0], traj]), axis=0)).max()
        if peak <= vmax:
            break
        steps = math.ceil(steps * max(peak / vmax, 1.02))

    # Check: body clearance; no hand drops more than 3 cm below the lower of
    # its start and its hover height.
    low = {"left": min(float(np.asarray(kin.tip(q0, "left")[0])[2]),
                       float(np.asarray(kin.tip(full(hl, hr), "left")[0])[2])) - 0.03,
           "right": min(p0[2], ph[2]) - 0.03}
    for k, row in enumerate(traj):
        if k % 5 and k != len(traj) - 1:
            continue
        q = full(row[:7], row[7:])
        if np.any(kin.clearances(q) < floor):
            raise Stopped("the move to the table hover would come too close to the robot's body")
        for side in ("left", "right"):
            z = float(np.asarray(kin.tip(q, side)[0])[2])
            if z < low[side]:
                raise Stopped(f"the {side} hand would dip {(low[side] + 0.03 - z) * 100:.1f} cm "
                              f"at {k / len(traj) * 100:.0f}% of the way to the table hover")
    return traj


def force_up(jac, torque, weight):
    """Upward force (N) on the fingertips from 7 joint torques. 3-D weighted fit,
    so sideways contact does not read as vertical force."""
    a = -jac.T * weight[:, None]
    f, *_ = np.linalg.lstsq(a, torque * weight, rcond=None)
    return float(f[2])


class Press:
    """Runs on anything with motion_control, .right.positions and torque_residuals()."""

    def __init__(self, robot, path, left8, start8, gains, friction, scale, limit, args, stop):
        self.robot, self.path, self.stop, self.a = robot, path, stop, args
        self.left8 = np.array(left8, np.float32)
        self.right0 = np.array(start8, float)
        self.kp = np.asarray(gains, float)
        self.weight = 1.0 / np.maximum(np.asarray(friction, float), 0.1)
        self.friction = np.asarray(friction, float)
        self.scale, self.limit = scale, limit
        self.r0 = np.zeros(7)
        self.lag = np.zeros(3)
        self.f = self.s = self.peak = self.cmd_n = 0.0
        self.ref = 0.0
        self.log, self.t0 = [], time.monotonic()
        self.phase = "start"
        self._filt = None

    def caps(self):
        """Core-enforced torque caps: bound the push even if this script hangs."""
        jz = np.max([np.abs(self.path.tip(q)[1][2]) for q in self.path.q[::5]], axis=0)
        push = (self.limit + CMD_OVER_N) / self.scale
        return {j: float(jz[i] * push + 1.5 * self.friction[i] + 1.0)
                for i, j in enumerate(ARM_JOINTS)}

    def read(self):
        if self.robot.limp or self.robot.fault:
            raise Stopped(f"robot stopped tracking: {self.robot.limp or self.robot.fault}")
        q = np.asarray(self.robot.right.positions[:7], float)
        r = np.asarray(self.robot.torque_residuals()[1], float)
        if not (np.isfinite(q).all() and np.isfinite(r).all()):
            raise Stopped("bad feedback")
        tip, jac = self.path.tip(q)
        # ~8 Hz low-pass on torque.
        self._filt = r if self._filt is None else self._filt + 0.4 * (r - self._filt)
        self.f = self.scale * force_up(jac, self._filt - self.r0, self.weight)
        rel = tip - self.path.start
        self.s = -(rel[2] - self.lag[2])
        side = math.hypot(*(rel[:2] - self.lag[:2]))
        return q, tip, jac, side

    async def tick(self, cmd7, grip=0.0, guard=True):
        if self.stop.is_set():
            raise Stopped("Ctrl+C")
        await self.robot.motion_control(
            left=self.left8, right=np.append(cmd7, grip).astype(np.float32))
        await asyncio.sleep(1 / RATE)
        q, tip, jac, side = self.read()
        self.log.append((time.monotonic() - self.t0, self.phase, self.ref, self.s,
                         self.cmd_n, self.f, side))
        if guard and side > LATERAL_M:
            raise Stopped(f"the hand slid {side * 1000:.0f} mm sideways")
        if guard and self.f > self.limit + 6:
            raise Stopped(f"force {self.f:.0f} N is over the {self.limit:.0f} N limit")
        return q, tip, jac

    def push(self, jac):
        """Joint offset whose spring torque is a purely vertical push of cmd_n."""
        return jac[2] * (-self.cmd_n) / self.kp

    async def close(self):
        self.phase = "close"
        n = int(1.5 * RATE)
        for i in range(1, n + 1):
            await self.tick(self.right0[:7], 1 - i / n, guard=False)
        for _ in range(int(0.7 * RATE)):
            await self.tick(self.right0[:7], guard=False)

    async def approach(self):
        self.phase = "approach"
        tare, hits, taring = [], 0, True
        while True:
            self.ref += SPEED / RATE
            # No travel limit after contact, so the whole planned path may be
            # used to find the battery (the press then pushes from where it is).
            reach = self.path.s[-1] - RUN_PAST
            if self.ref > reach:
                raise Stopped(f"no contact within {reach * 100:.1f} cm (as far as the arm "
                              "reaches straight down). Start closer")
            q, tip, jac = await self.tick(self.path.at(self.ref), guard=not taring)
            if taring:
                # Cheap alarm before the force is zeroed.
                raw = self.scale * force_up(jac, self._filt, self.weight)
                if len(tare) and abs(raw - tare[0][2]) > 8:
                    raise Stopped("touched something in the first 1.2 cm. Start higher")
                if self.ref >= TARE_FROM:
                    tare.append((self._filt.copy(),
                                 tip - (self.path.start - [0, 0, self.ref]), raw))
                if self.ref >= TARE_TO:
                    third = len(tare) // 3
                    a = np.mean([t[2] for t in tare[:third]])
                    b = np.mean([t[2] for t in tare[-third:]])
                    if abs(b - a) > TARE_MAX_DRIFT_N:
                        raise Stopped(f"force drifted {b - a:+.1f} N in free air. Start higher "
                                      "and make sure nothing touches the arm")
                    self.r0 = np.mean([t[0] for t in tare], axis=0)
                    self.lag = np.mean([t[1] for t in tare], axis=0)
                    self.noise = float(np.std([t[2] for t in tare]))
                    print(f"   force zeroed in free air (noise {self.noise:.2f} N)", flush=True)
                    taring = False
                continue
            hits = hits + 1 if self.f > CONTACT_N else 0
            if hits >= CONTACT_TICKS:
                self.contact = self.s
                self.ref = self.s
                self.cmd_n = max(self.f, 0.0) / self.scale
                print(f"   contact {self.s * 1000:.1f} mm down", flush=True)
                return

    async def step_push(self, ramp):
        """One tick of vertical force, letting the reference follow the battery down."""
        self.cmd_n = min(max(self.cmd_n + ramp / self.scale / RATE, 0.0),
                         (self.limit + CMD_OVER_N) / self.scale)
        self.ref += min(max(self.s - self.ref, 0.0), FOLLOW_SPEED / RATE)
        q_ref = self.path.at(self.ref)
        await self.tick(q_ref + self.push(self.path.tip(q_ref)[1]))
        self.peak = max(self.peak, self.f)

    async def press(self):
        """Ramp up to the force limit, hold it 0.5 s. Returns 'limit'."""
        self.phase = "press"
        while True:
            await self.step_push(RAMP_N_S)
            if self.f >= self.limit or self.cmd_n * self.scale >= self.limit + CMD_OVER_N:
                for _ in range(int(0.5 * RATE)):
                    await self.step_push(0.0)
                return "limit"

    async def retreat(self):
        self.phase = "unload"
        n, f0 = int(0.3 * RATE), self.cmd_n
        for i in range(1, n + 1):
            self.cmd_n = f0 * (1 - i / n)
            q_ref = self.path.at(self.ref)
            await self.tick(q_ref + self.push(self.path.tip(q_ref)[1]), guard=False)
        self.phase = "lift"
        while self.ref > 0:
            self.ref = max(0.0, self.ref - 2 * SPEED / RATE)
            await self.tick(self.path.at(self.ref), guard=False)

    def save_log(self, result):
        LOGS.mkdir(exist_ok=True)
        path = LOGS / time.strftime(f"%Y%m%d_%H%M%S_{result}.csv")
        with path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow("t_s phase ref_m travel_m commanded_n force_n sideways_m".split())
            w.writerows([(f"{v:.5f}" if isinstance(v, float) else v) for v in row]
                        for row in self.log)
        print(f"   recording: {path}")


async def calibrate(p, ask, calib):
    await p.approach()
    p.phase = "calibrate"
    pairs = []
    for level in SCALE_LEVELS_N:
        while p.f < level and p.cmd_n < level + CMD_OVER_N:
            await p.step_push(RAMP_N_S)
        for _ in range(int(1.5 * RATE)):
            await p.step_push(0.0)
        seen = []

        async def keep():
            await p.step_push(0.0)
            seen.append(p.f)

        while True:
            text = await ask("   Scale reading in GRAMS (or skip):", keep, False)
            if text == "skip":
                break
            try:
                grams = float(text)
                if 50 <= grams <= 6000:
                    pairs.append((float(np.mean(seen[-100:])), grams * 9.81e-3))
                    print(f"   estimated {pairs[-1][0]:.1f} N, scale {pairs[-1][1]:.1f} N")
                    break
            except ValueError:
                pass
            print("   Type a number from 50 to 6000.")
    await p.retreat()
    if len(pairs) < 2:
        print("Not saved: at least two readings are needed.")
        return
    est, true = np.array(pairs).T
    scale = float(est @ true / (est @ est))
    err = np.abs(scale * est - true).max()
    if not 0.4 <= scale <= 2.5:
        print(f"Not saved: factor {scale:.2f} is implausible. Check the readings are grams.")
        return
    calib.update(scale=scale, scaled=True, seated_peaks_n=[])
    save_calib(calib)
    print(f"Saved: force factor {scale:.2f}, worst error {err:.1f} N. Next: press without --calibrate")


def force_limit(a, calib):
    if a.calibrate:
        return max(SCALE_LEVELS_N) + 6
    return a.max_force if a.max_force is not None else PRESS_N


async def real(a):
    if subprocess.run(["pgrep", "-f", "axol-rt serve"], capture_output=True).returncode == 0:
        sys.exit("Another program (gravity-comp, pick_right...) is driving the arms. "
                 "Bring the arms to rest and stop it first.")
    calib = load_calib()
    limit = force_limit(a, calib)
    if not calib["scaled"] and not a.calibrate:
        print("Note: force is NOT calibrated against a scale yet (--calibrate).")
    print(f"Force limit {limit:.0f} N (no travel limit).")
    hover = None
    if not a.calibrate:
        print("Computing the table hover (axol_table.py defaults)...", flush=True)
        hover = table_hover()

    from almond_axol.robot import Axol

    kin = ArmKinematics()
    print(("Arms holding where they are (--here), right hand above the battery, pointing down"
           if a.here else "Arms hanging at rest, grippers EMPTY")
          + ", drone supported, e-stop in reach?")
    if input("Type yes to power the arms: ").strip() != "yes":
        return
    robot = Axol()
    loop = asyncio.get_running_loop()
    lines, stop = asyncio.Queue(), asyncio.Event()
    powered, grip, left8 = False, 0.0, None

    async def ask(prompt, tick, pace=True):
        while not lines.empty():
            lines.get_nowait()
        print(prompt, flush=True)
        while lines.empty():
            await tick()
            if pace:
                await asyncio.sleep(1 / RATE)
            if stop.is_set():
                raise Stopped("Ctrl+C")
        return lines.get_nowait()

    def on_line():
        line = sys.stdin.readline()
        if line:
            lines.put_nowait(line.strip())
        else:
            loop.remove_reader(sys.stdin)
            stop.set()

    def measured():
        return robot.left.positions.copy(), robot.right.positions.copy()

    async def weightless():
        await robot.gravity_compensate(kd=0.5, gripper_targets=(None, grip))

    try:
        await robot.enable()
        powered = True
        if robot.left is None or robot.right is None:
            raise Stopped("both arms must be connected")
        loop.add_signal_handler(signal.SIGINT, stop.set)
        loop.add_reader(sys.stdin, on_line)
        cfg = robot.right._arm_config  # the gains actually in use
        gains = [getattr(cfg, j.value).kp for j in ARM_JOINTS]
        friction = [abs(getattr(cfg, j.value).friction.fc) for j in ARM_JOINTS]

        here = a.here
        while True:  # one press per pass
            press = None
            try:
                robot.set_spring_caps(None)
                robot.reset_gravity_hold()
                grip = 1.0
                while True:
                    if here:
                        # Press from where the arm is already holding (e.g. after
                        # place_battery.py lifted off the battery): no guiding.
                        here = False
                        print("Planning the press from where the hand is now.", flush=True)
                    else:
                        await ask("Weightless. Guide the fingertips 2 cm or more above the "
                                  + ("scale" if a.calibrate else "battery")
                                  + ", pointing down, then press Enter.", weightless)
                    left8, right8 = measured()
                    right8[7] = 1.0
                    robot.reset_command_state()
                    task = asyncio.create_task(asyncio.to_thread(
                        DownPath, kin, left8[:7].astype(float), right8[:7].astype(float),
                        MAX_APPROACH + a.max_press + RUN_PAST,
                        MIN_APPROACH + a.max_press + RUN_PAST))
                    while not task.done():
                        await robot.motion_control(left=left8, right=right8)
                        await asyncio.sleep(1 / RATE)
                    try:
                        path = task.result()
                        break
                    except Stopped as e:
                        print(f"Can't press from here: {e}. Move the hand and try again.")
                        robot.reset_gravity_hold()
                print(f"   hand {path.tilt:.0f} deg from straight down")
                p = Press(robot, path, left8, right8, gains, friction,
                          calib["scale"], limit, a, stop)

                async def hold():
                    await robot.motion_control(left=left8, right=right8)

                if await ask("Holding. Hands clear? Type go to close the gripper and press.",
                             hold) != "go":
                    raise Stopped("not confirmed")
                press = p
                robot.set_spring_caps(p.caps())
                print("-> Close gripper", flush=True)
                await p.close()
                grip = 0.0
                print("-> Down", flush=True)
                if a.calibrate:
                    await calibrate(p, ask, calib)
                    result = "calibrate"
                else:
                    await p.approach()
                    print("-> Press", flush=True)
                    result = await p.press()
                    await p.retreat()
                    print(f"   peak force {p.peak:.1f} N (limit {limit:.0f} N)")
                p.save_log(result)
                press = None
                rest = p.path.at(0.0)

                async def keep():
                    await robot.motion_control(
                        left=left8, right=np.append(rest, 0.0).astype(np.float32))

                if hover is not None:
                    robot.set_spring_caps(None)  # full torque for the move and the hold
                    task = asyncio.create_task(asyncio.to_thread(
                        hover_path, kin, left8[:7].astype(float), rest, hover))
                    while not task.done():
                        await keep()
                        await asyncio.sleep(1 / RATE)
                    traj = task.result()  # Stopped: holds here, as for any stop
                    if await ask(f"Pressed. Type go to move both arms to the table hover "
                                 f"({len(traj) / RATE:.0f} s) and exit holding there.",
                                 keep) != "go":
                        raise Stopped("not moved to the table hover")
                    print("-> Table hover", flush=True)
                    lg = np.float32(left8[7])
                    for k, row in enumerate(traj):
                        if stop.is_set():
                            raise Stopped("Ctrl+C")
                        if robot.limp or robot.fault:
                            raise Stopped(f"robot stopped tracking: {robot.limp or robot.fault}")
                        await robot.motion_control(left=np.append(row[:7], lg).astype(np.float32),
                                                   right=np.append(row[7:], 0.0).astype(np.float32))
                        await asyncio.sleep(1 / RATE)
                        if k % 5 == 0:
                            ml, mr = measured()
                            lag = np.degrees(np.abs(np.r_[ml[:7], mr[:7]] - row)).max()
                            if not np.isfinite(lag) or lag > HOVER_TRACK_DEG:
                                raise Stopped(f"a joint lagged {lag:.0f} deg on the way to the hover")
                    end_l = np.append(traj[-1][:7], lg).astype(np.float32)
                    end_r = np.append(traj[-1][7:], 0.0).astype(np.float32)
                    for _ in range(int(1.0 * RATE)):
                        await robot.motion_control(left=end_l, right=end_r)
                        await asyncio.sleep(1 / RATE)
                    print("At the table hover. Exiting with the motors holding.", flush=True)
                    return

                if await ask("Holding above. SUPPORT the arms, then type free to make them "
                             "weightless.", keep) != "free":
                    while await ask("Type free when the arms are supported.", keep) != "free":
                        pass
            except Stopped as e:
                stop.clear()
                print(f"Stopped: {e}. Unloading and holding.", flush=True)
                # Holding the measured pose takes the push off.
                hl, hr = measured()
                if left8 is not None:
                    hl = left8
                hr[7] = grip
                robot.reset_command_state()

                async def keep_still():
                    await robot.motion_control(left=hl, right=hr)

                for _ in range(20):
                    await keep_still()
                    await asyncio.sleep(1 / RATE)
                if press is not None:
                    press.save_log("stopped")
                while await ask("Holding. SUPPORT the arms, then type free to make them "
                                "weightless.", keep_still) != "free":
                    pass
            robot.set_spring_caps(None)
            robot.reset_gravity_hold()
            while True:
                cmd = await ask("Weightless. Type again (another press), or off (arms must be "
                                "hanging at rest).", weightless)
                if cmd == "again":
                    break
                if cmd == "off":
                    q = np.zeros(14)
                    ql, qr = measured()
                    q[kin.indices("left")], q[kin.indices("right")] = ql[:7], qr[:7]
                    if any(kin.tip(q, s)[0][2] >= HANGING_Z for s in ("left", "right")):
                        print("The arms are not hanging at rest. They would fall. "
                              "Lower them first.")
                        continue
                    await robot.disable()
                    powered = False
                    print("Off.")
                    return
    except Stopped as e:
        print(f"Stopped: {e}.")
    finally:
        if powered:
            await robot.disconnect()  # never drops the arms
            print("Disconnected. The motors are STILL POWERED. SUPPORT the arms before "
                  "running `axol gravity-comp` to bring them to rest.")


def build_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", action="store_true", help="force against a kitchen scale")
    ap.add_argument("--max-force", type=float,
                    help=f"force limit, N (default {PRESS_N:.0f}, at most {HARD_MAX_N:.0f})")
    ap.add_argument("--max-press", type=float, default=0.03,
                    help="path planned this far past contact, m (not a stop: only the force stops the press)")
    ap.add_argument("--here", action="store_true",
                    help="first press from where the arms are already holding (no guiding)")
    return ap


def main():
    ap = build_args()
    a = ap.parse_args()
    if a.max_force is not None and not 5 <= a.max_force <= HARD_MAX_N:
        ap.error(f"--max-force must be 5 to {HARD_MAX_N:.0f}")
    if not 0.002 <= a.max_press <= 0.03:
        ap.error("--max-press must be 0.002 to 0.03 m")
    asyncio.run(real(a))


if __name__ == "__main__":
    main()
