#!/home/user/axol/.venv/bin/python
"""Right arm: pick up from wherever you guide it, move to Pose 2. REAL ROBOT.

Preview first with ~/106A_Cal/pick_right_sim.py. Then, with the e-stop in reach:

    ~/106A_Cal/pick_right.py --plan-only      # check the path, nothing moves
    ~/106A_Cal/pick_right.py --allow-empty    # full motion with nothing in the gripper
    ~/106A_Cal/pick_right.py                  # the real pick

Start with both arms HANGING AT REST and the grippers EMPTY: bring-up resets the
motors (about 2.5 s without torque) and sweeps both grippers closed and open.
The script then makes the arms weightless. Guide the right arm to any pose with
the gripper around the object and press Enter. It closes, lifts and moves to
Pose 2, then holds the object. Type open there (or use --release) to let go.
Ctrl+C stops the motion and holds the arms.

The table and other objects are NOT modelled. Only the robot's own body is.
"""

import argparse
import asyncio
import json
import math
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np

from almond_axol.kinematics.arm_ik import ArmKinematics

# Joint angles (rad): shoulder_1..3, elbow, wrist_1..3. Converted from the raw
# motor angles that motor.info / telemetry report to the SDK's joint frame.
# POSE1 and LEFT are only the fallback for previews: the robot starts anywhere.
POSE1 = np.array([-1.1717, 0.3230, 2.2148, -0.8047, -1.0437, 0.7089, 0.5032])
POSE2 = np.array([-1.3182, -0.0297, 2.2141, -0.9416, -1.4715, 0.4464, 0.8862])
LEFT = np.array([0.0163, 0.0823, 0.4105, 0.0486, 0.7164, 0.0976, 0.0755])

RATE = 100.0
OPEN, CLOSED = 1.0, 0.0
CLOSE_S = 1.5
START_FILE = Path(__file__).resolve().parent / "pick_start.json"  # last free-driven start, for the sim
TRACK_TOL_DEG = 5.0
HANGING_Z = 0.06  # fingertip height (m) below which an arm counts as hanging; rest is 0.00
EMPTY_GRIP = 0.03  # closed further than this means nothing was grasped


class PlanError(RuntimeError):
    pass


class Stopped(RuntimeError):
    pass


def saved_start():
    """(left, right) joints of the last free-driven start, else the fallback."""
    try:
        d = json.loads(START_FILE.read_text())
        left, right = (np.array(d[k], float) for k in ("left", "right"))
        if left.shape == right.shape == (7,) and np.isfinite([left, right]).all():
            return left, right
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return LEFT, POSE1


def smooth(u):
    return u * u * (3 - 2 * u)


class Planner:
    def __init__(self):
        self.kin = ArmKinematics()
        self.r = self.kin.indices("right")
        self.l = self.kin.indices("left")

    def full(self, left, right):
        q = np.zeros(14)
        q[self.l], q[self.r] = left, right
        return q

    def tip(self, left, right):
        return self.kin.tip(self.full(left, right), "right")

    def plan(self, left, start, lift, speed_deg):
        """[(name, (N, 7) right-arm joints at RATE)] for the lift and the move."""
        vmax = math.radians(speed_deg)
        self.kin.set_gripper(OPEN, OPEN)  # widest fingers, for clearance
        floor = np.minimum(self.kin.clearances(self.full(left, start)), 0) - 2e-3

        # 1. Straight up, hand orientation fixed.
        pos, rot = self.tip(left, start)
        knots, q = [np.array(start)], self.full(left, start)
        for z in np.linspace(0, lift, 41)[1:]:
            s = self.kin.solve(q, "right", (pos + [0, 0, z], rot))
            if s.position_error > 2e-3 or s.orientation_error > math.radians(2):
                raise PlanError(f"can't lift past {z * 100:.1f} cm from here")
            q = np.asarray(s.q, float)
            knots.append(q[self.r])
        knots = np.array(knots)
        grid = np.linspace(0, 1, len(knots))
        n = 100
        while True:
            u = smooth(np.arange(1, n + 1) / n)
            up = np.stack([np.interp(u, grid, knots[:, j]) for j in range(7)], 1)
            peak = np.abs(np.diff(np.vstack([start, up]), axis=0)).max() * RATE
            if peak <= vmax:
                break
            n = math.ceil(n * max(peak / vmax, 1.02))

        # 2. To Pose 2, kept clear of the body and the other arm.
        dist = np.abs(POSE2 - up[-1]).max()
        n = max(100, math.ceil(1.5 * dist / vmax * RATE))
        path = self.kin.path(self.full(left, up[-1]), self.full(left, POSE2), n)
        for p in path:
            if np.abs(p[self.l] - left).max() > 1e-3:
                raise PlanError("the move to Pose 2 needs the left arm out of the way")
        over = np.array([p[self.r] for p in path], float)
        if np.abs(over[-1] - POSE2).max() > 1e-3:
            raise PlanError("no clear path to Pose 2")
        over[-1] = POSE2

        # Checks on every sample.
        z_min = min(pos[2] + lift, self.tip(left, POSE2)[0][2]) - 0.02
        prev = np.array(start)
        for name, seg in (("lift", up), ("move to Pose 2", over)):
            for q7 in seg:
                if np.abs(q7 - prev).max() * RATE > 2.2 * vmax:
                    raise PlanError(f"{name}: a joint would jump")
                prev = q7
                if np.any(self.kin.clearances(self.full(left, q7)) < floor):
                    raise PlanError(f"{name}: too close to the robot's body")
                if seg is over and self.tip(left, q7)[0][2] < z_min:
                    raise PlanError(f"{name}: the hand would dip too low")
        return [("Lift", up), ("Move to Pose 2", over)]

    def describe(self, left, start, phases):
        for name, q in (("start", start), ("top of lift", phases[0][1][-1]), ("Pose 2", POSE2)):
            p, rot = self.tip(left, q)
            tilt = math.degrees(math.acos(np.clip(rot[2, 2], -1, 1)))
            print(f"  {name:12s} fingertips x {p[0]:+.3f} y {p[1]:+.3f} z {p[2]:+.3f} m, "
                  f"{tilt:.0f} deg from straight down")
        print(f"  motion time  {CLOSE_S + sum(len(s) for _, s in phases) / RATE:.1f} s + pauses")


class Runner:
    """Streams to a Sim or the real Axol. `check` runs on real feedback."""

    def __init__(self, robot, left8, real):
        self.robot, self.left8, self.real = robot, np.array(left8, np.float32), real
        self.stop = asyncio.Event()
        self.q, self.grip = None, OPEN
        self.on_grip = lambda g: None

    async def send(self, q, grip):
        if self.stop.is_set():
            raise Stopped("Ctrl+C")
        if self.real:
            if self.robot.limp or self.robot.fault:
                raise Stopped(f"robot stopped tracking: {self.robot.limp or self.robot.fault}")
            actual = self.robot.right.positions[:7]
            if self.q is not None:
                err = np.degrees(np.abs(actual - self.q))
                if not np.isfinite(err).all() or err.max() > TRACK_TOL_DEG:
                    raise Stopped(f"tracking error {err.max():.1f} deg")
        self.q, self.grip = np.array(q, float), grip
        await self.robot.motion_control(
            left=self.left8, right=np.append(q, grip).astype(np.float32))
        self.on_grip(grip)
        await asyncio.sleep(1 / RATE)

    async def hold(self, seconds):
        for _ in range(int(seconds * RATE)):
            await self.send(self.q, self.grip)

    async def run(self, start, phases, mass=0.0, allow_empty=True):
        self.q = np.array(start, float)
        self.grip = OPEN
        await self.hold(1.0)
        print("-> Close gripper", flush=True)
        n = int(CLOSE_S * RATE)
        for i in range(1, n + 1):
            await self.send(start, OPEN + (CLOSED - OPEN) * i / n)
        await self.hold(1.0)
        if self.real:
            g = float(self.robot.right.positions[7])
            print(f"   gripper stopped at {g:.2f} (0 closed, 1 open)")
            if g < EMPTY_GRIP and not allow_empty:
                raise Stopped("nothing in the gripper")
            if mass:
                self.robot.set_payload("right", mass, (0.0, 0.0, -0.145))
        for name, seg in phases:
            print(f"-> {name}", flush=True)
            for q in seg:
                await self.send(q, CLOSED)
            await self.hold(0.5)
        print("At Pose 2, gripper closed.", flush=True)


def arguments(doc):
    ap = argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lift", type=float, default=0.10, help="lift height, m (default 0.10)")
    ap.add_argument("--speed", type=float, default=12.0, help="peak joint speed, deg/s")
    return ap


def parse(ap):
    a = ap.parse_args()
    if not 0.01 <= a.lift <= 0.25:
        ap.error("--lift must be 0.01 to 0.25 m")
    if not 1 <= a.speed <= 30:
        ap.error("--speed must be 1 to 30 deg/s")
    return a


async def real(a, planner):
    if subprocess.run(["pgrep", "-f", "axol-rt serve"], capture_output=True).returncode == 0:
        sys.exit("Another program (gravity-comp, teleop...) is driving the arms. "
                 "Bring the arms to rest and stop it first.")
    from almond_axol.robot import Axol

    print("Arms hanging at rest, grippers EMPTY, e-stop in reach?")
    if input("Type yes to power the arms: ").strip() != "yes":
        return
    robot = Axol()
    loop = asyncio.get_running_loop()
    lines, stop = asyncio.Queue(), asyncio.Event()
    powered = False

    async def enter(prompt, tick):
        """Keep `tick` running until a line is typed."""
        print(prompt, flush=True)
        while lines.empty():
            await tick()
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

    try:
        await robot.enable()
        powered = True
        if robot.left is None or robot.right is None:
            raise Stopped("both arms must be connected")
        loop.add_signal_handler(signal.SIGINT, stop.set)
        loop.add_reader(sys.stdin, on_line)

        async def weightless(grip):
            await robot.gravity_compensate(kd=0.5, gripper_targets=(None, grip))

        def measured():
            return robot.left.positions.copy(), robot.right.positions.copy()

        async def keep(pose=None):
            await robot.motion_control(left=pose[0], right=pose[1])

        runner, grip_now = None, OPEN
        try:
            robot.reset_gravity_hold()
            while True:
                await enter("Weightless. Guide the right arm to the object, gripper around "
                            "it, then press Enter.", lambda: weightless(OPEN))
                left8, right8 = measured()
                # Keep both arms held while the plan is computed.
                right8[7] = OPEN
                robot.reset_command_state()
                task = asyncio.create_task(asyncio.to_thread(
                    planner.plan, left8[:7].astype(float), right8[:7].astype(float),
                    a.lift, a.speed))
                while not task.done():
                    await keep((left8, right8))
                    await asyncio.sleep(1 / RATE)
                    if stop.is_set():
                        raise Stopped("Ctrl+C")
                try:
                    phases = task.result()
                except PlanError as e:
                    print(f"No safe plan: {e}. Try again.")
                    robot.reset_gravity_hold()
                    continue
                break
            START_FILE.write_text(json.dumps(
                {"left": left8[:7].tolist(), "right": right8[:7].tolist()}))
            planner.describe(left8[:7], right8[:7], phases)
            if await enter("Holding. Hands clear? Type go to run.",
                           lambda: keep((left8, right8))) != "go":
                raise Stopped("not confirmed")
            runner = Runner(robot, left8, True)
            runner.stop = stop
            await runner.run(right8[:7].astype(float), phases, a.mass, a.allow_empty)
            if a.release:
                print("-> Release", flush=True)
                for i in range(1, int(CLOSE_S * RATE) + 1):
                    await runner.send(POSE2, OPEN * i / (CLOSE_S * RATE))
                robot.set_payload("right", 0.0)
                await runner.hold(1.0)
        except Stopped as e:
            print(f"Stopped: {e}. Holding.")
            stop.clear()
        if runner is not None:
            grip_now = runner.grip

        # Hold, then weightless, then off. A second Ctrl+C leaves the arms holding.
        hold = measured()
        if runner is not None and runner.q is not None:
            # On a tracking error hold where the arm is, not where it was sent.
            if np.degrees(np.abs(hold[1][:7] - runner.q)).max() < TRACK_TOL_DEG:
                hold[1][:7] = runner.q
            hold[0][:] = runner.left8
        hold[1][7] = grip_now
        robot.reset_command_state()
        while True:
            cmd = await enter("Holding. Type open to release the object (it drops if nothing is "
                              "under it), or SUPPORT the arms and type free to make them "
                              "weightless.", lambda: keep(hold))
            if cmd == "open":
                grip_now = hold[1][7] = OPEN
                robot.set_payload("right", 0.0)
            elif cmd == "free":
                break
        robot.reset_gravity_hold()
        while True:
            cmd = await enter("Weightless. Commands: open (release object), close, "
                              "off (arms must be hanging at rest).",
                              lambda: weightless(grip_now))
            if cmd == "open":
                grip_now = OPEN
                robot.set_payload("right", 0.0)
            elif cmd == "close":
                grip_now = CLOSED
            elif cmd == "off":
                left8, right8 = measured()
                hanging = all(planner.kin.tip(planner.full(left8[:7], right8[:7]), s)[0][2] < HANGING_Z
                              for s in ("left", "right"))
                if not hanging:
                    print("The arms are not hanging at rest. They would fall. Lower them first.")
                    continue
                await robot.disable()
                powered = False
                print("Off.")
                return
    except Stopped as e:
        print(f"Stopped: {e}.")
    finally:
        if powered:
            await robot.disconnect()  # leaves the motors as they are, never drops the arms
            print("Disconnected. The motors are STILL POWERED. SUPPORT the arms before "
                  "running `axol gravity-comp` to bring them to rest.")


def main():
    ap = arguments(__doc__)
    ap.add_argument("--mass", type=float, default=0.0, help="object mass, kg (helps the arm not sag)")
    ap.add_argument("--allow-empty", action="store_true", help="run with nothing grasped")
    ap.add_argument("--release", action="store_true", help="open the gripper at Pose 2")
    ap.add_argument("--plan-only", action="store_true", help="plan from the last start")
    a = parse(ap)
    if not 0 <= a.mass <= 2:
        ap.error("--mass must be 0 to 2 kg")
    planner = Planner()
    if not a.plan_only:
        asyncio.run(real(a, planner))
        return
    left, start = saved_start()
    try:
        phases = planner.plan(left, start, a.lift, a.speed)
    except PlanError as e:
        sys.exit(f"No safe plan: {e}")
    planner.describe(left, start, phases)


if __name__ == "__main__":
    main()
