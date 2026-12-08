#!/opt/axol/uv/tools/almond-axol/bin/python
"""Move Axol's two unloaded grippers into a working hover above a level table.

Units: metres. Height is relative to the shoulder-pivot horizontal plane
(negative below the shoulders). Distance is forward from the vertical plane
through the shoulder pivots to the near edge. The tabletop extends forward.
For floor measurements also pass --shoulder-height, measured from the same floor.

Default: calculate and check the trajectory offline. --plot draws the sweep.
--execute uses the installed Almond SDK and requires the arms near their
standard hanging rest pose. For stock parallel grippers and fixed base/lift.
The grippers remain at their starting openings. The final pose is held above the
table. Ensure the sideways and rear sweep is clear before using --execute.
"""

import argparse
import asyncio
import math
import time
import xml.etree.ElementTree as ET
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

MOUNTS = dict(standalone="axol_standalone", owl="axol_owl",
              ox_cart="axol_ox_cart", mobile="axol_jelly", classic="axol")
JOINTS = ("s1_0", "s2_0", "s3_0", "e1_0", "e2_0", "w1_0", "w2_0")
STAGES = ("Swing shoulders back and fold elbows", "Move forward above the edge", "Settle into working hover")
TIP_OFFSET = np.array([0., 0., -.145])  # Almond's GRIPPER_TIP_OFFSET, in gripper coordinates
REST = np.deg2rad([-9, 0, 0, 18, 0, 0, -9])
# Model frame rooted midway between shoulder axes: forward, left, up.
WORLD = np.eye(4)
WORLD[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
WORLD[2, 3] = -0.06


def numbers(element, field, default="0 0 0"):
    return np.fromstring(element.get(field, default), sep=" ")


def origin(element):
    out = np.eye(4)
    if element is not None:
        out[:3, :3] = Rotation.from_euler("xyz", numbers(element, "rpy")).as_matrix()
        out[:3, 3] = numbers(element, "xyz")
    return out


def transform(points, frame):
    return points @ frame[:3, :3].T + frame[:3, 3]


def mesh_points(path):
    # Binary STL as shipped in Almond's SDK. Hulls conservatively enclose detail.
    dtype = np.dtype([("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("attr", "<u2")])
    raw = path.read_bytes()
    count = int.from_bytes(raw[80:84], "little")
    if len(raw) != 84 + count * 50:
        raise ValueError(f"Expected binary STL at {path}")
    return np.frombuffer(raw, dtype, offset=84)["points"].reshape(-1, 3)


class Arm:
    def __init__(self, path, side):
        xml = ET.parse(path)
        self.side = side
        self.sign = 1 if side == "left" else -1
        prefix = side + "_"
        by_parent = {}
        for j in xml.findall("joint"):
            by_parent.setdefault(j.find("parent").get("link"), []).append(j)
        self.joints, self.hulls = [], {}
        self.lo, self.hi = np.zeros(7), np.zeros(7)

        def visit(parent):
            for j in by_parent.get(parent, []):
                child = j.find("child").get("link")
                if not child.startswith(prefix):
                    continue
                name = j.get("name").removeprefix(prefix)
                axis_node = j.find("axis")
                axis = numbers(axis_node, "xyz") if axis_node is not None else np.zeros(3)
                index = JOINTS.index(name) if name in JOINTS else None
                base = origin(j.find("origin"))
                limit = j.find("limit")
                if index is not None:
                    self.lo[index], self.hi[index] = float(limit.get("lower")), float(limit.get("upper"))
                self.joints.append((parent, child, base, axis, index))
                verts = []
                for c in xml.findall(f"./link[@name='{child}']/collision"):
                    mesh = c.find("geometry/mesh")
                    if mesh is None:
                        raise ValueError(f"Unsupported geometry on {child}")
                    filename = mesh.get("filename").removeprefix("package://assembly/")
                    pts = mesh_points(path.parent / filename) * numbers(mesh, "scale", "1 1 1")
                    pts = transform(pts, origin(c.find("origin")))
                    if j.get("type") == "prismatic":
                        # Bound finger geometry over its entire stroke.
                        pts = np.vstack([pts + axis * float(limit.get(k)) for k in ("lower", "upper")])
                    verts.append(pts)
                if verts:
                    pts = np.unique(np.vstack(verts), axis=0)
                    hull = ConvexHull(pts)
                    verts_ix, tri = np.unique(hull.simplices, return_inverse=True)
                    tri = tri.reshape(-1, 3)
                    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
                    self.hulls[child] = (pts[verts_ix], np.unique(np.sort(edges, axis=1), axis=0))
                visit(child)

        visit("s1")
        if len([j for j in self.joints if j[-1] is not None]) != 7:
            raise ValueError("Expected the seven Axol arm joints")

    def frames(self, q):
        frames = {"s1": WORLD}
        for parent, child, base, axis, index in self.joints:
            tf = frames[parent] @ base
            if index is not None:
                tf[:3, :3] = tf[:3, :3] @ Rotation.from_rotvec(axis * q[index]).as_matrix()
            frames[child] = tf
        return frames

    def sections(self, frames, edge, bounds=None):
        """Height interval per convex link past a given vertical edge plane."""
        bottoms = {}
        for name, (points, edges) in self.hulls.items():
            p = transform(points, frames[name])
            if (self.sign * p[:, 1]).min() < .015:
                raise ValueError(f"{name} approaches the opposite arm's workspace")
            if bounds is not None:
                bounds[0] = np.minimum(bounds[0], p.min(axis=0))
                bounds[1] = np.maximum(bounds[1], p.max(axis=0))
            inside = p[:, 0] >= edge
            if not inside.any():
                continue
            heights = p[inside, 2]
            if not inside.all():
                a, b = edges[inside[edges[:, 0]] != inside[edges[:, 1]]].T
                frac = (edge - p[a, 0]) / (p[b, 0] - p[a, 0])
                heights = np.r_[heights, p[a, 2] + frac * (p[b, 2] - p[a, 2])]
            bottoms[name.removeprefix(self.side + "_")] = (heights.min(), heights.max())
        return bottoms

    def tip(self, frames):
        """Center between the fingertips in the shoulder-midpoint frame."""
        return transform(TIP_OFFSET, frames[self.side + "_gripper"])

    def work_pose(self, edge, top, inset, hover, guess):
        # The target belongs to the hand. Elbow height and forearm angle are free.
        goal = np.array([edge + inset, self.sign * .24, top + hover])
        preferred = self.sign * np.deg2rad([10, -18, 0, 65, 0, 0, -28])
        down_forward = np.array([.45, 0, -.893])
        def residual(q):
            frames = self.frames(q)
            tool_axis = -frames[self.side + "_gripper"][:3, 2]
            return np.r_[self.tip(frames) - goal, .035 * (tool_axis - down_forward),
                         .009 * (q - preferred)]

        lo, hi = self.lo.copy(), self.hi.copy()
        # Use the outward elbow branch, with a small margin from joint stops.
        if self.sign > 0:
            hi[1], lo[3] = 0., max(0., lo[3])
        else:
            lo[1], hi[3] = 0., min(0., hi[3])
        lo += .02
        hi -= .02
        result = least_squares(residual, np.clip(guess, lo, hi), bounds=(lo, hi),
                               max_nfev=160)
        frames = self.frames(result.x)
        error = self.tip(frames) - goal
        if np.max(np.abs(error)) > .02:
            raise ValueError(f"{self.side} gripper cannot reach a working hover for these measurements")
        return result.x


def check_stage(arm, knots, phase, edge, top, clearance, thickness, bounds=None):
    for a, b in zip(knots, knots[1:]):
        n = max(2, math.ceil(np.abs(b - a).max() / np.deg2rad(0.25)) + 1)
        for q in np.linspace(a, b, n):
            if np.any(q < arm.lo) or np.any(q > arm.hi):
                raise ValueError(f"{arm.side}: joint limit in {STAGES[phase]}")
            frames = arm.frames(q)
            # Expand the table by the clearance during the edge crossing.
            margin = clearance
            sections = arm.sections(frames, edge - margin, bounds)
            for link, (bottom, highest) in sections.items():
                # Fingers may start under the lip and swing back beneath it.
                below = phase == 0 and highest < top - thickness - margin
                if not below and bottom < top + margin - 0.0002:
                    raise ValueError(f"{arm.side} {link} lacks clearance during '{STAGES[phase]}'")


def make_plan(arm, edge, top, clearance, thickness, bounds=None):
    s = arm.sign
    rest = REST * s
    # One smooth motion: s1 swings back while e1 folds, at the same time. s2
    # stays near zero, so the arms never swing out sideways.
    # Candidates are tried in order; the first clear one is used.
    tucks = ([-65, -6, 0, 100, 0, 0, -15], [-60, -6, 0, 100, 0, 0, -15],
             [-65, -6, 0, 90, 0, 0, -15], [-65, -6, 0, 110, 0, 0, -15])
    guess = np.deg2rad([10, -18, 0, 65, 0, 0, -28]) * s
    last_error = None
    # Final hover as before: 6 cm inside and 18 cm above the surface. The
    # others are fallbacks for tables where it is not reachable.
    for inset, height in ((.06, .18), (.06, .14), (.08, .10)):
        hover = max(height, clearance + .06)
        try:
            work = arm.work_pose(edge, top, inset, hover, guess)
            approach = arm.work_pose(edge, top, inset, hover + .075, work)
        except ValueError as exc:
            last_error = exc
            continue
        for tuck in tucks:
            tucked = np.deg2rad(tuck) * s
            stages = [[rest, tucked], [tucked, approach], [approach, work]]
            trial_bounds = None if bounds is None else bounds.copy()
            try:
                for phase, knots in enumerate(stages):
                    check_stage(arm, knots, phase, edge, top, clearance,
                                thickness, trial_bounds)
            except ValueError as exc:
                last_error = exc
                continue
            if bounds is not None:
                bounds[:] = trial_bounds
            return stages
    raise ValueError(f"No clear working approach found: {last_error}")


def plot_plan(arms, plans, edge, top, thickness):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for arm, stages in zip(arms, plans):
        for i, knots in enumerate(stages):
            for k, q in enumerate(np.linspace(knots[0], knots[-1], 8)):
                f = arm.frames(q)
                joints = [f[arm.side + "_" + n][:3, 3] for n in ("s2", "e2", "w0", "w2", "gripper")]
                p = np.vstack(joints + [arm.tip(f)])
                for ax, col in zip(axes, (0, 1)):
                    ax.plot(p[:, col], p[:, 2], color=f"C{i}", alpha=1 if k == 7 else .10,
                            label=STAGES[i] if k == 7 and arm.side == "left" and col == 0 else None)
    axes[0].fill_between([edge, edge + .7], top - thickness, top, color="gray", alpha=.2)
    axes[0].legend(fontsize=8)
    for ax, name in zip(axes, ("Forward", "Left")):
        ax.set(xlabel=name + " (m)", ylabel="Height relative to shoulders (m)", aspect="equal")
        ax.grid(alpha=.25)
    fig.tight_layout()
    if plt.get_backend().lower() == "agg":
        # No display (e.g. over SSH): save the figure instead of silently doing nothing.
        out = Path(__file__).resolve().parent / "axol_table_plot.png"
        fig.savefig(out, dpi=130)
        print(f"No display available; plot saved to {out}", flush=True)
    else:
        plt.show()


async def execute(arms, plans, edge, top, clearance, thickness):
    from almond_axol.robot import Axol
    robot = Axol()
    await robot.enable()
    try:
        measured = np.array(await robot.get_positions(), dtype=float)
        starts = np.array([plan[0][0] for plan in plans])
        if measured.shape != (2, 8) or not np.isfinite(measured).all():
            raise ValueError("Missing arm feedback")
        if np.abs(measured[:, :7] - starts).max() > np.deg2rad(22):
            names = [n[:-2] for n in JOINTS]  # s1 s2 s3 e1 e2 w1 w2
            off = np.rad2deg(measured[:, :7] - starts)
            print("Joint angles (deg): measured vs expected rest; * = more than 22 deg off", flush=True)
            for i, side in enumerate(("left", "right")):
                for j, name in enumerate(names):
                    flag = " *" if abs(off[i, j]) > 22 else ""
                    print(f"  {side:5s} {name:10s} {np.rad2deg(measured[i, j]):+7.1f} "
                          f"vs {np.rad2deg(starts[i, j]):+7.1f}  (off {off[i, j]:+6.1f}){flag}", flush=True)
            raise ValueError("Start with both arms hanging near the standard rest pose")
        grips = measured[:, 7:8].copy()
        async def send(q):
            if robot.limp is not None:
                raise RuntimeError(f"Axol stopped tracking: {robot.limp}")
            cmd = np.column_stack((q, grips))
            await robot.motion_control(left=cmd[0], right=cmd[1])

        # The hardware plan starts at feedback. Never home the arms next to the table.
        def check_entry():
            for index, (arm, plan) in enumerate(zip(arms, plans)):
                plan[0][0] = measured[index, :7].copy()
                check_stage(arm, plan[0], 0, edge, top, clearance, thickness)

        preflight = asyncio.create_task(asyncio.to_thread(check_entry))
        while not preflight.done():
            await send(measured[:, :7])
            await asyncio.sleep(.01)
        await preflight

        for phase, name in enumerate(STAGES):
            print(name, flush=True)
            path = np.stack([plan[phase] for plan in plans], axis=1)
            for a, b in zip(path, path[1:]):
                speed = np.deg2rad(12 if phase == len(STAGES) - 1 else 24)  # peak joint speed, deg/s
                duration = max(.18, 1.875 * np.max(np.abs(b - a)) / speed)
                ticks = math.ceil(duration * 100)
                for i in range(1, ticks + 1):
                    t = i / ticks
                    target = a + (b - a) * (t**3 * (10 - 15*t + 6*t*t))
                    if i % 5 == 0 or i == ticks:
                        actual = np.asarray(await robot.get_positions())[:, :7]
                        if not np.isfinite(actual).all() or np.abs(actual - target).max() > np.deg2rad(3):
                            raise RuntimeError("Tracking error; stopping the trajectory")
                    await send(target)
                    await asyncio.sleep(.01)
                # Both arms must reach this knot before the next move begins.
                deadline = time.monotonic() + 2
                while True:
                    actual = np.asarray(await robot.get_positions())[:, :7]
                    if np.isfinite(actual).all() and np.abs(actual - b).max() < np.deg2rad(.9):
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError("A joint did not settle at its target")
                    await send(b)
                    await asyncio.sleep(.01)
        print("At the working hover. Holding position. Ctrl-C ends streaming.", flush=True)
        while True:
            await send(path[-1])
            await asyncio.sleep(.01)
    finally:
        # SDK preserving disconnect: no blind home move or deliberate torque-off.
        await robot.disconnect()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table-height", type=float, default=0.74, help="m relative to shoulder pivots, or from the floor with --shoulder-height (default 0.74 from the floor)")
    p.add_argument("--shoulder-height", type=float, default=1.307, help="pivot height in m when table height is measured from the floor (default 1.307 = torso top 1.368 - 0.061; pass 0 to give --table-height relative to the shoulders)")
    p.add_argument("--thickness", type=float, default=.04, help="tabletop plus apron depth below top in m (default .04)")
    p.add_argument("--table-distance", type=float, default=0.10, help="m forward from shoulder pivots (default 0.10)")
    p.add_argument("--clearance", type=float, default=.035, help="edge-crossing allowance in m (default .035)")
    p.add_argument("--mount", choices=MOUNTS, default="standalone")
    p.add_argument("--plot", action="store_true", help="open side/front views after planning")
    p.add_argument("--execute", action="store_true", help="stream the checked plan to real hardware")
    args = p.parse_args()
    if not all(map(math.isfinite, [args.table_height, args.shoulder_height, args.table_distance, args.clearance, args.thickness])):
        p.error("Measurements must be finite")
    if args.table_distance <= 0 or args.clearance <= 0 or args.thickness <= 0:
        p.error("Distance, clearance and thickness must be positive")
    sdk = find_spec("almond_axol")
    if sdk is None:
        p.error("Run in the Almond SDK Python environment (almond-axol 0.2.42)")
    path = Path(sdk.origin).parent / "kinematics" / "urdf" / (MOUNTS[args.mount] + ".urdf")
    arms = [Arm(path, s) for s in ("left", "right")]
    top = args.table_height - args.shoulder_height
    bounds = np.array([[np.inf]*3, [-np.inf]*3])
    plans = [make_plan(a, args.table_distance, top, args.clearance, args.thickness, bounds) for a in arms]
    print(f"Both paths checked. Edge {args.table_distance:.3f} m, top {top:+.3f} m, "
          f"crossing allowance {args.clearance * 1000:.0f} mm.", flush=True)
    print(f"Modeled sweep from shoulder midpoint: {bounds[1,1]:.2f} m left, "
          f"{-bounds[0,1]:.2f} m right, {-bounds[0,0]:.2f} m behind.")
    for arm, plan in zip(arms, plans):
        tip = arm.tip(arm.frames(plan[-1][-1]))
        print(f"{arm.side.capitalize()} fingertip center: {(tip[0]-args.table_distance)*100:.1f} cm "
              f"past the near edge, {(tip[2]-top)*100:.1f} cm above the tabletop.")
    if args.plot:
        plot_plan(arms, plans, args.table_distance, top, args.thickness)
    if args.execute:
        asyncio.run(execute(arms, plans, args.table_distance, top, args.clearance, args.thickness))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Streaming ended. The motors may still be energized.")
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc))
