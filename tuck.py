#!/opt/axol/uv/tools/almond-axol/bin/python
"""Bring both arms back to the tuck pose (axol_table.py's working hover). REAL ROBOT.

Use it to recover after a failed run. It attaches to arms that are already
holding (never resets them, so nothing drops) and keeps each gripper as it is,
so a held battery stays held. Pass --open to open both grippers at the end.

1. Each hand that is below its tuck height first rises straight up to it.
2. Each hand then moves in a straight line to its tuck position, turning
   smoothly, and the joints settle into the tuck angles. Checked against the
   robot's body; no hand dips below where it started or ended (minus 2 cm).
3. Type go to move. It holds at the tuck pose; type done to exit (motors
   stay powered and holding). Ctrl+C stops and holds.

    ~/106A_Cal/tuck.py --save      # recompute the pose from axol_table.py's defaults
    ~/106A_Cal/tuck.py             # move to it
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

HERE = Path(__file__).resolve().parent
POSE_FILE = HERE / "tuck_pose.json"
RATE = 100.0
TRACK_TOL_DEG = 5.0


class Stopped(RuntimeError):
    pass


def save_pose():
    from pick_battery import hover_pose
    left, right = hover_pose()
    POSE_FILE.write_text(json.dumps({
        "left": left.tolist(), "right": right.tolist(),
        "source": "axol_table.py working hover: table 0.64 m, shoulders 1.24 m, edge 0.10 m",
    }, indent=1))
    print(f"Saved {POSE_FILE}")


def smooth(u):
    return u * u * (3 - 2 * u)


class Planner:
    def __init__(self):
        from almond_axol.kinematics.arm_ik import ArmKinematics
        self.kin = ArmKinematics()
        self.ix = {s: self.kin.indices(s) for s in ("left", "right")}

    def full(self, left, right):
        q = np.zeros(14)
        q[self.ix["left"]], q[self.ix["right"]] = left, right
        return q

    def plan(self, q0, q1, speed_deg):
        """(N, 14) samples at RATE from q0 to q1 (both arms)."""
        vmax = math.radians(speed_deg)
        self.kin.set_gripper(1.0, 1.0)
        floor = np.minimum(self.kin.clearances(q0), 0) - 2e-3
        knots = [q0]
        # 1. Rise: any hand below its tuck height goes straight up first.
        q = q0.copy()
        targets = {s: np.asarray(self.kin.tip(q1, s)[0], float) for s in ("left", "right")}
        for side in ("left", "right"):
            p, rot = (np.asarray(v, float) for v in self.kin.tip(q, side))
            dz = targets[side][2] - p[2]
            if dz <= 0.005:
                continue
            for z in np.linspace(0, dz, max(2, math.ceil(dz / 0.005)) + 1)[1:]:
                s = self.kin.solve(q, side, (p + [0, 0, z], rot))
                if s.position_error > 2e-3 or s.orientation_error > math.radians(2):
                    raise Stopped(f"the {side} hand can't rise past {z * 100:.1f} cm from here")
                q = np.asarray(s.q, float)
                knots.append(q)
        rise = self._retime(np.array(knots), vmax) if len(knots) > 1 else np.empty((0, 14))
        start = rise[-1] if len(rise) else q0
        # 2. Each hand moves in a straight line (turning smoothly) to its tuck
        #    position, then the joints settle into the exact tuck angles.
        from scipy.spatial.transform import Rotation, Slerp
        q, knots = start.copy(), [start.copy()]
        ends = {}
        for side in ("left", "right"):
            pa, ra = (np.asarray(v, float) for v in self.kin.tip(start, side))
            pb, rb = (np.asarray(v, float) for v in self.kin.tip(q1, side))
            ends[side] = (pa, ra, pb, Slerp([0, 1], Rotation.from_matrix([ra, rb])))
        far = max(np.linalg.norm(e[2] - e[0]) for e in ends.values())
        steps = max(10, math.ceil(far / 0.01))
        for u in np.linspace(0, 1, steps + 1)[1:]:
            for side, (pa, ra, pb, sl) in ends.items():
                if np.linalg.norm(pb - pa) < 1e-3 and np.abs(q[self.ix[side]] - q1[self.ix[side]]).max() < 1e-3:
                    continue
                s = self.kin.solve(q, side, (pa + u * (pb - pa), sl([u]).as_matrix()[0]))
                if s.position_error > 2e-3 or s.orientation_error > math.radians(2):
                    raise Stopped(f"the {side} hand can't follow a straight line to tuck "
                                  f"({u * 100:.0f}%)")
                q = np.asarray(s.q, float)
            knots.append(q.copy())
        knots.append(q1)
        path = self._retime(np.array(knots), vmax)
        out = np.vstack([rise, path]) if len(rise) else path
        z_min = {s: min(np.asarray(self.kin.tip(start, s)[0])[2], targets[s][2]) - 0.02
                 for s in ("left", "right")}
        prev = q0
        for k, q in enumerate(out):
            if np.abs(q - prev).max() * RATE > 2.2 * vmax:
                raise Stopped("a joint would jump")
            prev = q
            if np.any(self.kin.clearances(q) < floor):
                raise Stopped("too close to the robot's body")
            if k >= len(rise):
                for s in ("left", "right"):
                    if self.kin.tip(q, s)[0][2] < z_min[s]:
                        raise Stopped(f"the {s} hand would dip on the way")
        return out

    def _retime(self, knots, vmax):
        grid = np.linspace(0, 1, len(knots))
        n = 50
        while True:
            u = smooth(np.arange(1, n + 1) / n)
            seg = np.stack([np.interp(u, grid, knots[:, j]) for j in range(14)], 1)
            peak = np.abs(np.diff(np.vstack([knots[0], seg]), axis=0)).max() * RATE
            if peak <= vmax:
                return seg
            n = math.ceil(n * max(peak / vmax, 1.02))


async def run(a, planner, tuck):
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

    try:
        await robot.enable()
        connected = True
        if robot.left is None or robot.right is None:
            raise Stopped("both arms must be connected")
        loop.add_signal_handler(signal.SIGINT, stop.set)
        loop.add_reader(sys.stdin, on_line)
        l8, r8 = robot.left.positions.copy(), robot.right.positions.copy()
        grips = [float(l8[7]), float(r8[7])]
        robot.reset_command_state()
        li, ri = planner.ix["left"], planner.ix["right"]
        cmd = planner.full(l8[:7], r8[:7])

        async def send(q, g=None):
            nonlocal cmd
            if stop.is_set():
                raise Stopped("Ctrl+C")
            if robot.limp or robot.fault:
                raise Stopped(f"robot stopped tracking: {robot.limp or robot.fault}")
            actual = np.r_[robot.left.positions[:7], robot.right.positions[:7]]
            err = np.degrees(np.abs(actual - np.r_[cmd[li], cmd[ri]]))
            if not np.isfinite(err).all() or err.max() > TRACK_TOL_DEG:
                raise Stopped(f"tracking error {err.max():.1f} deg")
            cmd = np.array(q, float)
            g = g or grips
            await robot.motion_control(
                left=np.append(cmd[li], g[0]).astype(np.float32),
                right=np.append(cmd[ri], g[1]).astype(np.float32))
            await asyncio.sleep(1 / RATE)

        async def wait(prompt):
            print(prompt, flush=True)
            while lines.empty():
                await send(cmd)
            return lines.get_nowait().lower()

        q0 = cmd.copy()
        q1 = planner.full(tuck[0], tuck[1])
        task = asyncio.create_task(asyncio.to_thread(planner.plan, q0, q1, a.speed))
        while not task.done():
            await send(cmd)
        path = task.result()
        for s in ("left", "right"):
            p0 = np.asarray(planner.kin.tip(q0, s)[0])
            p1 = np.asarray(planner.kin.tip(q1, s)[0])
            print(f"  {s:5s} hand: from forward {p0[0]:.3f} left {p0[1]:+.3f} up {p0[2]:.3f} "
                  f"to forward {p1[0]:.3f} left {p1[1]:+.3f} up {p1[2]:.3f} m")
        print(f"  {len(path) / RATE:.0f} s. Grippers stay at {grips[0]:.2f} / {grips[1]:.2f}.")
        if await wait("Holding. Area clear? Type go to move both arms to the tuck pose.") != "go":
            raise Stopped("not confirmed")
        print("-> Tuck", flush=True)
        for q in path:
            await send(q)
        if a.open:
            print("-> Open grippers", flush=True)
            n = int(1.5 * RATE)
            g0 = list(grips)
            for i in range(1, n + 1):
                grips = [g0[k] + (1.0 - g0[k]) * i / n for k in range(2)]
                await send(cmd, grips)
        print("At the tuck pose.", flush=True)
        while await wait("Type done to exit (motors holding).") != "done":
            pass
    except Stopped as e:
        print(f"Stopped: {e}.", flush=True)
    finally:
        if connected:
            hl, hr = robot.left.positions.copy(), robot.right.positions.copy()
            robot.reset_command_state()
            for _ in range(int(0.5 * RATE)):
                await robot.motion_control(left=hl.astype(np.float32), right=hr.astype(np.float32))
                await asyncio.sleep(1 / RATE)
            await robot.disconnect()
            print("Disconnected. Motors STILL POWERED and holding.", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", action="store_true", help="recompute and save the tuck pose")
    ap.add_argument("--speed", type=float, default=12.0, help="peak joint speed, deg/s (1-20)")
    ap.add_argument("--open", action="store_true", help="open both grippers at the end")
    a = ap.parse_args()
    if a.save or not POSE_FILE.exists():
        save_pose()
        if a.save:
            return
    if not 1 <= a.speed <= 20:
        ap.error("--speed must be 1 to 20")
    if subprocess.run(["pgrep", "-f", "axol-rt serve"], capture_output=True).returncode == 0:
        sys.exit("Another program is driving the arms. Stop it first (its motors stay holding).")
    d = json.loads(POSE_FILE.read_text())
    asyncio.run(run(a, Planner(), (np.array(d["left"]), np.array(d["right"]))))


if __name__ == "__main__":
    main()
