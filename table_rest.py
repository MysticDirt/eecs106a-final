"""Reach Axol's hands out over a table without hitting the table edge.

Raising a hanging arm straight forward would swing the hand up through the
table's near edge. This script lifts the hands clear first:

  1. Swing back:     both arms swing back from rest, which lifts the hands.
  2. Raise elbows:   the elbows bend so the forearms and hands come up in
                     front, still behind the table edge.
  3. Move forward:   the hands travel out over the table, above it.
  4. Lower:          the hands come down to hover just above the tabletop.

The table is set with three numbers:

  TABLE_HEIGHT_M     tabletop height above the floor (m)
  SHOULDER_HEIGHT_M  height of the shoulder_1 axis above the floor (m), the
                     joint where the arm meets the shoulder bar
  TABLE_EDGE_M       how far the table's near edge is IN FRONT of the
                     shoulder_1 axis (m), measured horizontally

Every waypoint is checked against that table before anything moves. If the
table can't be reached from where the robot stands, the script says so and
exits without moving.

Press Enter (or Ctrl+C) once the hands are over the table and the arms
retrace the same path back to rest. Ctrl+C during a move also retraces back
to rest.

Run from ~/axol:
    uv run python ~/106A_Cal/table_rest.py --plan-only           # check the path only
    uv run python ~/106A_Cal/table_rest.py --sim                 # browser sim, port 8002
    uv run python ~/106A_Cal/table_rest.py                       # real robot
    uv run python ~/106A_Cal/table_rest.py --table 0.72 --shoulder 1.48 --edge 0.25
"""

from __future__ import annotations

import argparse
import asyncio
import math
import signal
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares

from almond_axol.constants import urdf_path

# ---------------------------------------------------------------------------
# Table parameters (metres). Override with --table / --shoulder / --edge.
# ---------------------------------------------------------------------------
TABLE_HEIGHT_M = 0.70  # tabletop above the floor
SHOULDER_HEIGHT_M = 1.50  # shoulder_1 axis above the floor
TABLE_EDGE_M = 0.30  # near edge is this far in front of the shoulder_1 axis

# ---------------------------------------------------------------------------
# Motion tuning
# ---------------------------------------------------------------------------
REACH_OVER_M = 0.10  # gripper tips end this far past the table edge
HOVER_M = 0.05  # gap between the tabletop and the lowest part of the hands
CLEAR_M = 0.08  # extra height while the hands move out over the table
FOREARM_RADIUS_M = 0.05  # forearm centre line to its underside
HAND_RADIUS_M = 0.045  # gripper centre line to its underside
SWING_BACK_DEG = 30.0  # step 1: how far the hanging arms swing back
RAISE_ELBOW_DEG = 90.0  # step 2: how far the elbows bend

# Durations (s) of each step
SWING_BACK_S = 2.0
RAISE_S = 2.5
MOVE_S = 3.0
LOWER_S = 1.5
RATE_HZ = 100.0
MAX_JOINT_SPEED_DEG_S = 60.0  # steps are slowed down if any joint would go faster

REST_TOLERANCE_RAD = 0.25  # real robot must start within this of rest


# ---------------------------------------------------------------------------
# Forward kinematics from the bundled URDF (numpy only, no JAX start-up)
# ---------------------------------------------------------------------------
def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _axis_angle(axis: np.ndarray, q: float) -> np.ndarray:
    x, y, z = axis / np.linalg.norm(axis)
    c, s, C = math.cos(q), math.sin(q), 1 - math.cos(q)
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ]
    )


class ArmFK:
    """FK for one arm's 7 joints, returning key points in the shoulder frame.

    Shoulder frame: origin on the shoulder_1 axis, +x forward, +y left, +z up.
    """

    SUFFIXES = ["s1_0", "s2_0", "s3_0", "e1_0", "e2_0", "w1_0", "w2_0"]

    def __init__(self, side: str) -> None:
        root = ET.parse(urdf_path()).getroot()
        joints = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = np.array([float(v) for v in o.get("xyz", "0 0 0").split()])
            rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
            a = j.find("axis")
            axis = (
                np.array([float(v) for v in a.get("xyz").split()])
                if a is not None
                else np.array([0.0, 0.0, 1.0])
            )
            lim = j.find("limit")
            joints[j.find("child").get("link")] = dict(
                name=j.get("name"),
                child=j.find("child").get("link"),
                parent=j.find("parent").get("link"),
                T=self._T(_rpy(*rpy), xyz),
                axis=axis,
                type=j.get("type"),
                lim=(float(lim.get("lower")), float(lim.get("upper")))
                if lim is not None
                else None,
            )
        # Walk from the gripper link up to the world root.
        chain, link = [], f"{side}_gripper"
        while link in joints:
            chain.append(joints[link])
            link = joints[link]["parent"]
        self.chain = chain[::-1]
        names = [f"{side}_{s}" for s in self.SUFFIXES]
        self.limits = np.array(
            [[jt["lim"] for jt in self.chain if jt["name"] == n][0] for n in names]
        )
        self._index = {n: i for i, n in enumerate(names)}

        q0 = np.zeros(7)
        pts = self._frames(q0)
        self.origin = pts[f"{side}_s2"][:3, 3].copy()  # shoulder_1 joint position
        self.side = side

    @staticmethod
    def _T(R: np.ndarray, p: np.ndarray) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        return T

    def _frames(self, q: np.ndarray) -> dict[str, np.ndarray]:
        T = np.eye(4)
        out = {}
        for jt in self.chain:
            T = T @ jt["T"]
            if jt["type"] == "revolute":
                T = T @ self._T(
                    _axis_angle(jt["axis"], q[self._index[jt["name"]]]), np.zeros(3)
                )
            out[jt["child"]] = T.copy()
        return out

    def points(self, q: np.ndarray) -> dict[str, np.ndarray]:
        """Key points (shoulder frame) for joint vector ``q`` (7 or 8 long)."""
        f = self._frames(np.asarray(q, dtype=float)[:7])
        s = self.side

        def p(link: str, local=(0.0, 0.0, 0.0)) -> np.ndarray:
            return (f[link] @ np.array([*local, 1.0]))[:3] - self.origin

        return {
            "elbow": p(f"{s}_e2"),  # elbow joint
            "fa0": p(f"{s}_w0"),  # start of forearm tube (after the forearm roll)
            "fa1": p(f"{s}_w1"),  # end of forearm tube (wrist)
            "hand0": p(f"{s}_w2"),
            "hand1": p(f"{s}_gripper", (0.0, 0.0, -0.11)),  # gripper tip area
        }


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------
class Planner:
    """Builds the joint path for one arm. The arm moves in its own vertical
    plane (shoulder_1 and elbow only); the wrists stay straight."""

    PLANAR = (0, 3)  # shoulder_1 and elbow

    def __init__(self, side: str, drop: float, edge: float) -> None:
        self.fk = ArmFK(side)
        self.sign = 1.0 if side == "left" else -1.0  # left and right are mirrored
        self.table_z = -drop
        self.edge_x = edge

    # -- IK ----------------------------------------------------------------
    def solve_tip(self, seed: np.ndarray, x: float, z: float) -> np.ndarray:
        """Joints putting the gripper tip at (x, z) in the shoulder frame."""
        idx = list(self.PLANAR)
        lo, hi = self.fk.limits[idx].T

        def residual(v: np.ndarray) -> np.ndarray:
            q = seed.copy()
            q[idx] = v
            tip = self.fk.points(q)["hand1"]
            return np.array(
                [(tip[0] - x) * 10.0, (tip[2] - z) * 10.0, *(0.01 * (v - seed[idx]))]
            )

        x0 = np.clip(seed[idx], lo + 1e-6, hi - 1e-6)
        res = least_squares(residual, x0, bounds=(lo, hi), xtol=1e-10, ftol=1e-10)
        q = seed.copy()
        q[idx] = res.x
        tip = self.fk.points(q)["hand1"]
        miss = math.hypot(tip[0] - x, tip[2] - z)
        if miss > 0.01:
            raise PlanError(
                f"The hands can't reach {x - self.edge_x:+.2f} m past the table edge at "
                f"{z - self.table_z:.2f} m above the tabletop (short by "
                f"{miss * 100:.0f} cm). Reduce REACH_OVER_M, move Axol closer to the "
                "table, or lower the shoulders."
            )
        return q

    # -- Path --------------------------------------------------------------
    def plan(self) -> list[tuple[str, list[np.ndarray], float]]:
        """Return the phases as (name, joint waypoints, duration)."""
        rest = np.zeros(7)
        try:
            self._check_pose(rest, "rest")
        except PlanError:
            raise PlanError(
                "The hanging arms are already touching the table. Move Axol back from the table."
            ) from None

        # Final pose: gripper tips REACH_OVER_M past the edge, with the lowest
        # part of the arm that is over the table HOVER_M above it.
        tip_x = self.edge_x + REACH_OVER_M
        tip_z = self.table_z + HOVER_M + HAND_RADIUS_M
        seed = rest.copy()
        seed[0] = math.radians(40) * self.sign
        seed[3] = math.radians(20) * self.sign
        final = self.solve_tip(seed, tip_x, tip_z)
        for _ in range(4):
            tip_z += self.table_z + HOVER_M - self._lowest_over_table(final)
            final = self.solve_tip(final, tip_x, tip_z)
        above = self.solve_tip(final, tip_x, tip_z + CLEAR_M)

        # 1. Swing back: the hanging arms swing back, which lifts the hands.
        back = rest.copy()
        back[0] = math.radians(-SWING_BACK_DEG) * self.sign
        swing = _lerp_path(rest, back, 20)

        # 2. Raise elbows: bend the elbows so the forearms and hands come up
        #    in front, still behind the table edge.
        raised = back.copy()
        raised[3] = math.radians(RAISE_ELBOW_DEG) * self.sign
        raise_up = _lerp_path(back, raised, 30)

        # 3. Move forward: the hands travel in a straight line out over the
        #    table, CLEAR_M above their final height.
        start_tip = self.fk.points(raised)["hand1"]
        end_tip = self.fk.points(above)["hand1"]
        forward, q = [], raised
        for t in np.linspace(0.0, 1.0, 50)[1:]:
            p = start_tip + t * (end_tip - start_tip)
            q = self.solve_tip(q, p[0], p[2])
            forward.append(q)

        # 4. Lower to hover just above the tabletop.
        lower = []
        for z in np.linspace(tip_z + CLEAR_M, tip_z, 12)[1:]:
            q = self.solve_tip(q, tip_x, z)
            lower.append(q)

        phases = [
            ("Swing back", swing, SWING_BACK_S),
            ("Raise elbows", raise_up, RAISE_S),
            ("Move forward", forward, MOVE_S),
            ("Lower to hover", lower, LOWER_S),
        ]
        self.check(phases)
        return phases

    # -- Table collision check ------------------------------------------------
    def check(self, phases) -> None:
        """Raise PlanError if any sampled point of the arm enters the table."""
        prev = np.zeros(7)
        for name, path, _ in phases:
            for q in path:
                for k in np.linspace(0, 1, 5)[1:]:
                    self._check_pose(prev + k * (q - prev), name)
                prev = q

    def _segments(self, q: np.ndarray):
        pt = self.fk.points(q)
        return [
            ("elbow", pt["elbow"], pt["fa0"], FOREARM_RADIUS_M),
            ("forearm", pt["fa0"], pt["fa1"], FOREARM_RADIUS_M),
            ("wrist", pt["fa1"], pt["hand0"], HAND_RADIUS_M),
            ("hand", pt["hand0"], pt["hand1"], HAND_RADIUS_M),
        ]

    def _sample(self, q: np.ndarray):
        for label, a, b, r in self._segments(q):
            for t in np.linspace(0, 1, 8):
                yield label, a + t * (b - a), r

    def _lowest_over_table(self, q: np.ndarray) -> float:
        """Lowest underside of any part of the arm that is over the table."""
        under = [p[2] - r for _, p, r in self._sample(q) if p[0] > self.edge_x - r]
        return min(under) if under else math.inf

    def _check_pose(self, q: np.ndarray, name: str) -> None:
        for label, p, r in self._sample(q):
            if p[0] > self.edge_x - r and p[2] - r < self.table_z + 0.005:
                raise PlanError(
                    f"{self.fk.side} {label} would hit the table during '{name}' "
                    f"({p[0] - self.edge_x:+.2f} m from the edge, "
                    f"{p[2] - r - self.table_z:+.2f} m from the tabletop). "
                    "Try a larger SWING_BACK_DEG or RAISE_ELBOW_DEG, or move Axol "
                    "back from the table."
                )


class PlanError(RuntimeError):
    pass


def _lerp_path(a: np.ndarray, b: np.ndarray, n: int) -> list[np.ndarray]:
    return [a + (b - a) * t for t in np.linspace(0, 1, n)[1:]]


def _resample(
    path: list[np.ndarray], start: np.ndarray, seconds: float
) -> list[np.ndarray]:
    """Time-parameterize a waypoint path with a smooth start and stop."""
    pts = np.array([start, *path])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return [pts[-1]] * max(1, int(seconds * RATE_HZ))
    s /= s[-1]
    steps = max(1, int(seconds * RATE_HZ))
    out = []
    for i in range(1, steps + 1):
        u = 0.5 - 0.5 * math.cos(math.pi * i / steps)
        out.append(np.array([np.interp(u, s, pts[:, j]) for j in range(pts.shape[1])]))
    return out


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
def build_trajectory(drop: float, edge: float) -> list[tuple[str, np.ndarray]]:
    """Return a 100 Hz list of (phase name, (2, 7) joints) samples."""
    plans = {side: Planner(side, drop, edge).plan() for side in ("left", "right")}
    traj = []
    cur = {"left": np.zeros(7), "right": np.zeros(7)}
    for i, (name, _, secs) in enumerate(plans["left"]):
        both = {}
        # Stretch the step until no joint on either arm exceeds the speed cap.
        max_step = math.radians(MAX_JOINT_SPEED_DEG_S) / RATE_HZ
        while True:
            for side in ("left", "right"):
                both[side] = _resample(plans[side][i][1], cur[side], secs)
            steps = [np.abs(np.diff([cur[sd], *both[sd]], axis=0)).max() for sd in both]
            if max(steps) <= max_step:
                break
            secs *= max(steps) / max_step * 1.05
        for side in ("left", "right"):
            cur[side] = both[side][-1]
        for ql, qr in zip(both["left"], both["right"]):
            traj.append((name, np.stack([ql, qr])))
    return traj


def _with_gripper(q7: np.ndarray, grip: float) -> np.ndarray:
    return np.append(q7, grip).astype(np.float32)


async def run(robot, traj, grip_l: float, grip_r: float, stop: asyncio.Event) -> None:
    dt = 1.0 / RATE_HZ

    async def send(q: np.ndarray) -> None:
        await robot.motion_control(
            left=_with_gripper(q[0], grip_l), right=_with_gripper(q[1], grip_r)
        )

    loop = asyncio.get_running_loop()
    phase, i = None, 0
    t_next = loop.time()
    while i < len(traj):
        if stop.is_set():
            print("Stopped. Returning to rest along the same path.")
            break
        name, q = traj[i]
        if name != phase:
            print(f"-> {name}")
            phase = name
        await send(q)
        i += 1
        t_next += dt
        await asyncio.sleep(max(0.0, t_next - loop.time()))
    else:
        print("Hands are over the table. Press Enter (or Ctrl+C) to return to rest.")
        stop.clear()
        waiter = asyncio.ensure_future(asyncio.to_thread(sys.stdin.readline))
        stopper = asyncio.ensure_future(stop.wait())
        await asyncio.wait([waiter, stopper], return_when=asyncio.FIRST_COMPLETED)
        stopper.cancel()
        print("-> Returning to rest")

    # Retrace back to rest from wherever we got to.
    t_next = loop.time()
    for _, q in reversed(traj[:i]):
        await send(q)
        t_next += dt
        await asyncio.sleep(max(0.0, t_next - loop.time()))
    await send(np.zeros((2, 7)))
    print("At rest.")


async def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--table",
        type=float,
        default=TABLE_HEIGHT_M,
        help="tabletop height above the floor (m)",
    )
    ap.add_argument(
        "--shoulder",
        type=float,
        default=SHOULDER_HEIGHT_M,
        help="shoulder_1 axis height above the floor (m)",
    )
    ap.add_argument(
        "--edge",
        type=float,
        default=TABLE_EDGE_M,
        help="table edge in front of the shoulder axis (m)",
    )
    ap.add_argument(
        "--sim", action="store_true", help="run in the browser sim instead of the robot"
    )
    ap.add_argument(
        "--plan-only",
        action="store_true",
        help="check the path and exit without moving",
    )
    args = ap.parse_args()

    if args.shoulder is None:
        sys.exit(
            "Not moving: set SHOULDER_HEIGHT_M at the top of the script (or pass --shoulder) "
            "to the measured height of the shoulder joint above the floor."
        )
    drop = args.shoulder - args.table
    try:
        traj = build_trajectory(drop, args.edge)
    except PlanError as e:
        sys.exit(
            f"Not moving: {e}\n(Table {args.table:.2f} m, shoulders {args.shoulder:.2f} m: "
            f"tabletop {drop:.2f} m below the shoulders, edge {args.edge:.2f} m in front.)"
        )
    print(
        f"Path OK: table {args.table:.2f} m, shoulders {args.shoulder:.2f} m "
        f"({drop:.2f} m above the tabletop), edge {args.edge:.2f} m in front "
        f"({len(traj) / RATE_HZ:.1f} s)."
    )
    if args.plan_only:
        return

    stop = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGINT, stop.set)

    if args.sim:
        from almond_axol.robot import Sim

        async with Sim() as sim:
            print("Viewer: http://localhost:8002")
            await sim.motion_control(
                left=np.zeros(8, np.float32), right=np.zeros(8, np.float32)
            )
            await asyncio.sleep(3.0)  # let the viewer come up
            await run(sim, traj, 0.0, 0.0, stop)
            await asyncio.sleep(1.0)
        return

    from almond_axol.robot import Axol

    async with Axol() as axol:
        left, right = await axol.get_positions()
        if left is None or right is None:
            sys.exit("Both arms must be connected.")
        worst = max(np.abs(left[:7]).max(), np.abs(right[:7]).max())
        if worst > REST_TOLERANCE_RAD:
            print(
                f"Arms are {math.degrees(worst):.0f} deg from rest. Move them to rest first "
                "(arms hanging straight down), then run this again."
            )
            await axol.motion_control(left=left, right=right)
            return
        # Ease from the measured pose to exact rest.
        start = np.stack([left[:7], right[:7]])
        steps = int(1.0 * RATE_HZ)
        for k in range(1, steps + 1):
            q = start * (1 - k / steps)
            await axol.motion_control(
                left=_with_gripper(q[0], left[7]), right=_with_gripper(q[1], right[7])
            )
            await asyncio.sleep(1.0 / RATE_HZ)
        await run(axol, traj, float(left[7]), float(right[7]), stop)


if __name__ == "__main__":
    asyncio.run(main())
