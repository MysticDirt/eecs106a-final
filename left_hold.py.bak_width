#!/opt/axol/uv/tools/almond-axol/bin/python
"""LEFT hand holds the drone still (test of the left hand only). REAL ROBOT.

The left hand grips the drone's end beyond the battery bay (the robot-left
end, away from where the battery slides in), so the drone cannot move while
the right hand slides the battery in. Nothing else moves: the right arm holds
where it is.

    ~/106A_Cal/left_hold.py --plan-only   # camera + plan + picture; nothing moves
    ~/106A_Cal/left_hold.py               # measure, plan, grip the drone

Start with both arms holding at the table hover (axol_table.py --execute).

1. Camera: tag 2 gives the drone's position and axis s (the slide direction,
   toward the robot's left). The bay's end is where place_battery.py stops
   the battery's leading edge (--edge-offset, 1.04 cm right of the tag). The
   grip centre is --from-bay (3 cm) past it along s, toward the drone's tip,
   centred across the drone's body as the point cloud sees it there. Height:
   the finger ends go --below-tag (3 cm) below tag 2's height, measured as
   place_battery.py does (stereo depth on the tag; its printed size if no
   depth). The body's width there must fit the open gripper.
2. Plan: fingers close across the drone's width. The hand comes in from the
   side: its wrist leans toward the robot's left, away from the bay and the
   camera's view (45 deg first, then 35-60; about the closing axis), and several
   arm configurations are tried. Every one must keep the left arm's capsules
   --sight-margin (1.5 cm) clear of the camera's lines of sight to tag 2 and
   to the bay, so the camera still sees them while it holds. Of those, the
   one with the elbow and wrist farthest to the robot's left is used.
   Path: joint move to --via (8 cm) straight above a pre-grip pose --backoff
   (8 cm) out along the hand's axis; straight down to it; straight in.
   The plan's picture: aruco_out/left_hold_plan.jpg (arm capsules in red).
3. go: opens the left gripper, moves above the drone, saves
   aruco_out/left_pregrip.jpg. go: in, close, then measures the drone again and
   prints how far the grip moved it, and whether tag 2 is still seen.
4. Commands: measure (again), release (open, back out, return to the start),
   done (exit with the motors holding the drone).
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

from camera_robot import R as R_CAM, T as T_CAM
from find_aruco import Camera, stereo_position
import find_battery as fb
import pick_battery as pb

HERE = Path(__file__).resolve().parent
OUT = HERE / "aruco_out"
OVERHEAD = 59358031
RATE = 100.0
OPEN, CLOSED, CLOSE_S = 1.0, 0.0, 1.5
EMPTY_GRIP = 0.03          # gripper reading below this after closing: nothing held
TRACK_TOL_DEG = 5.0
MAX_OPENING = 0.10         # fingers fully open
EDGE_OFFSET = 0.0104       # place_battery: the battery's leading edge stops this far right of tag 2
SHORT_EDGE = 0.125         # place_battery: the drone's short edge, right of tag 2
TILTS_DEG = (45, 35, 55, 30, 60)   # from the side, toward the robot's left; 45 first
SEEDS = 24                 # extra random arm configurations tried per lean


class PlanError(RuntimeError):
    pass


class Stopped(RuntimeError):
    pass


# ---------------------------------------------------------------- perception
def to_robot(p):
    return np.asarray(p, float) @ R_CAM.T + T_CAM


def to_pixel(p_robot, K):
    c = (np.asarray(p_robot, float) - T_CAM) @ R_CAM
    uv = c @ K.T
    return uv[..., :2] / uv[..., 2:3]


def measure_drone(frames=30, need=5):
    """Tag 2 (centre, height, axis) plus the cloud and table plane around it."""
    p = cv2.aruco.DetectorParameters()
    p.minMarkerPerimeterRate = 0.015
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)
    cam = Camera(OVERHEAD, "overhead", "HD1200", stereo=True)
    clouds, seen, tz, img, tries = [], [], [], None, 0
    try:
        while len(clouds) < frames and tries < frames * 4:
            tries += 1
            im = cam.read()
            if im is None or cam.cloud is None:
                continue
            clouds.append(cam.cloud)
            img = im
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            found = []
            for sc in (1, 2):
                g = gray if sc == 1 else cv2.resize(gray, None, fx=sc, fy=sc,
                                                    interpolation=cv2.INTER_CUBIC)
                cs, ids, _ = det.detectMarkers(g)
                found = [(c.reshape(4, 2) + 0.5) / sc - 0.5
                         for c, i in zip(cs, [] if ids is None else ids.ravel()) if int(i) == 2]
                if found:
                    break
            for c in found[:1]:
                seen.append(c)
                xyz, _ = stereo_position(cam.cloud, c)
                if xyz is not None:
                    tz.append(to_robot(xyz)[2])
        K = cam.K
    finally:
        cam.zed.close()
    if len(seen) < need:
        raise PlanError(f"tag 2 seen in only {len(seen)} of {len(clouds)} frames")
    if tz:
        z, z_how = float(np.median(tz)), f"stereo depth on {len(tz)} frames"
    else:  # no depth on the tag: its printed size (20 mm) gives the distance (as place_battery.py)
        h = 0.01
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
        zs = []
        for c in seen:
            ok, _, tv = cv2.solvePnP(obj, c.astype(float), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                zs.append(to_robot(tv.ravel())[2])
        if not zs:
            raise PlanError("no height for tag 2 (no stereo depth, size fit failed)")
        z, z_how = float(np.median(zs)), "tag size (no stereo depth on the tag)"
    cen, yaws = [], []
    for c in seen:
        P = []
        for u, v in c:
            d = R_CAM @ np.linalg.solve(K, [u, v, 1.0])
            P.append(T_CAM + d * (z - T_CAM[2]) / d[2])
        cen.append(np.mean(P, 0))
        for j in range(4):
            e = P[(j + 1) % 4] - P[j]
            yaws.append((math.atan2(e[1], e[0]) + math.pi / 4) % (math.pi / 2) - math.pi / 4)
    tag = np.median(cen, 0)
    yaw = float(np.median(yaws))
    s = np.array([-math.sin(yaw), math.cos(yaw)])   # along the drone, toward the robot's left
    w = np.array([s[1], -s[0]])                      # across the drone
    cloud = np.nanmedian(np.stack(clouds), 0).reshape(-1, 3)
    cloud = to_robot(cloud[np.isfinite(cloud).all(1)])
    r = np.linalg.norm(cloud[:, :2] - tag[:2], axis=1)
    ring = cloud[(r > 0.20) & (r < 0.40) & (cloud[:, 2] < z)]
    n, d, _ = fb.fit_table(ring, np.random.default_rng(0))
    return dict(tag=tag, yaw=yaw, s=s, w=w, z=z, z_how=z_how, cloud=cloud[r < 0.30], n=n, d=d,
                img=img, K=K, seen=len(seen), frames=len(clouds))


def table_z(m, xy):
    n, d = m["n"], m["d"]
    return float((-d - n[0] * xy[0] - n[1] * xy[1]) / n[2])


def grip_site(m, from_bay, below_tag):
    """Grip centre on the drone, its top, width and the table under it. The
    finger ends go below_tag under tag 2's height."""
    tag, s, w = m["tag"][:2], m["s"], m["w"]
    pts = m["cloud"]
    h = pts @ m["n"] + m["d"]
    rel = pts[:, :2] - tag
    a, b = rel @ s, rel @ w
    body = (h > 0.02) & (h < 0.15) & (np.abs(b) < 0.10)
    s_g = -EDGE_OFFSET + from_bay
    sl = body & (np.abs(a - s_g) < 0.005)  # a 1 cm slice: the front arms start 1.5 cm nearer the tag
    if sl.sum() < 50:
        raise PlanError(f"only {sl.sum()} points on the drone {from_bay * 100:.1f} cm past the bay")
    lo, hi = np.percentile(b[sl], [5, 95])
    xy = tag + s * s_g + w * (lo + hi) / 2
    tz = table_z(m, xy)
    top = tz + float(np.percentile(h[sl], 95))
    prof = []
    for s0 in np.arange(-0.03, 0.085, 0.01):
        k = body & (a >= s0) & (a < s0 + 0.01)
        if k.sum() >= 30:
            l2, h2 = np.percentile(b[k], [5, 95])
            prof.append((s0, h2 - l2, float(np.percentile(h[k], 95))))
        else:
            prof.append((s0, None, None))
    finger_z = m["z"] - below_tag
    return dict(xy=xy, top=top, width=float(hi - lo), table=tz, s_g=s_g, finger_z=finger_z,
                grip_z=finger_z + pb.FINGER_BELOW_TIP, profile=prof)


def sight_targets(m):
    """Points the camera must keep seeing: tag 2's corners and the bay."""
    tag, s, w, z = m["tag"][:2], m["s"], m["w"], m["z"]
    pts = [np.r_[tag + s * a + w * b, z] for a in (-0.012, 0.012) for b in (-0.012, 0.012)]
    tz = table_z(m, tag)
    for a in np.linspace(-SHORT_EDGE, -EDGE_OFFSET, 6):
        for b in (-0.03, 0.0, 0.03):
            for hgt in (0.06, 0.08):
                pts.append(np.r_[tag + s * a + w * b, tz + hgt])
    return np.array(pts)


# ---------------------------------------------------------------- geometry
def seg_dist(p1, q1, p2, q2):
    """Shortest distance between segments p1-q1 and p2-q2."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c, b = d1 @ r, d1 @ d2
    den = a * e - b * b
    s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
    t = (b * s + f) / e if e > 1e-12 else 0.0
    if t < 0:
        t, s = 0.0, np.clip(-c / a, 0, 1) if a > 1e-12 else 0.0
    elif t > 1:
        t, s = 1.0, np.clip((b - c) / a, 0, 1) if a > 1e-12 else 0.0
    return float(np.linalg.norm(p1 + d1 * s - (p2 + d2 * t)))


def arm_capsules(kin, q7):
    f = kin.frames(np.asarray(q7, float), "left")
    ca, cb = np.asarray(f.cap_a), np.asarray(f.cap_b)
    r = np.asarray(kin._radius[:len(ca)], float).copy()
    r[-2:] = np.minimum(r[-2:], 0.02)   # finger capsules are padded for collisions
    return ca, cb, r


def sight_clearance(kin, q7, targets):
    """Smallest gap (m) between the left arm and the camera's view of the targets."""
    ca, cb, r = arm_capsules(kin, q7)
    best = np.inf
    for t in targets:
        # Stop the sight line 1 cm short of the target (the target's own surface).
        end = t + (T_CAM - t) / np.linalg.norm(T_CAM - t) * 0.01
        for a, b, rad in zip(ca, cb, r):
            best = min(best, seg_dist(T_CAM, end, a, b) - rad)
    return best


def quintic(t):
    return t ** 3 * (10 - 15 * t + 6 * t * t)


def timed(knots, vmax_deg):
    """Quintic in joint-path progress, peak joint speed vmax_deg."""
    knots = np.asarray(knots, float)
    vmax = math.radians(vmax_deg) / RATE
    dist = np.r_[0, np.cumsum(np.abs(np.diff(knots, axis=0)).max(1))]
    if dist[-1] < 1e-6:
        return knots[-1:]
    n = max(30, math.ceil(1.875 * dist[-1] / vmax))
    while True:
        u = quintic(np.arange(1, n + 1) / n) * dist[-1]
        traj = np.stack([np.interp(u, dist, knots[:, j]) for j in range(knots.shape[1])], 1)
        if np.abs(np.diff(np.vstack([knots[0], traj]), axis=0)).max() <= vmax:
            return traj
        n = math.ceil(n * 1.05)


# ---------------------------------------------------------------- planning
class Planner:
    def __init__(self):
        from almond_axol.kinematics.arm_ik import ArmKinematics
        self.kin = ArmKinematics()
        self.l, self.r = self.kin.indices("left"), self.kin.indices("right")
        arm = self.kin._arms["left"]
        self.lo, self.hi = np.asarray(arm.lower, float).copy(), np.asarray(arm.upper, float).copy()

    def full(self, left7, right7):
        q = np.zeros(14)
        q[self.l], q[self.r] = left7, right7
        return q

    def tip(self, left7, right7):
        p, rot = self.kin.tip(self.full(left7, right7), "left")
        return np.asarray(p, float), np.asarray(rot, float)

    def solve(self, q14, pos, rot):
        s = self.kin.solve(q14, "left", (np.asarray(pos, float), rot))
        if s.position_error > 2e-3 or s.orientation_error > math.radians(2):
            return None
        return np.asarray(s.q, float)

    @staticmethod
    def grip_rot(m, tilt_deg, sign):
        """Fingers in, closing across the drone (tip x = +-w); the hand's axis
        (tip z, toward the wrist) leans tilt_deg from vertical toward +s."""
        t = math.radians(tilt_deg)
        s3, w3 = np.r_[m["s"], 0.0], np.r_[m["w"], 0.0]
        z = math.cos(t) * np.array([0, 0, 1.0]) + math.sin(t) * s3
        x = sign * w3
        return np.column_stack([x, np.cross(z, x), z])

    def plan(self, m, site, left7, right7, a):
        kin = self.kin
        kin.set_gripper(OPEN, 0.0)
        q_now = self.full(left7, right7)
        floor = np.minimum(kin.clearances(q_now), 0) - 2e-3
        targets = sight_targets(m)
        grip = np.r_[site["xy"], site["grip_z"]]
        rng = np.random.default_rng(0)
        seeds = [np.asarray(left7, float)] + [
            np.clip(np.asarray(left7) + rng.normal(0, math.radians(35), 7), self.lo, self.hi)
            for _ in range(SEEDS)]
        cands, tried = [], 0
        for tilt in (a.tilt,) if a.tilt is not None else TILTS_DEG:
            for sign in (1.0, -1.0):
                rot = self.grip_rot(m, tilt, sign)
                for seed in seeds:
                    tried += 1
                    q = self.solve(self.full(seed, right7), grip, rot)
                    if q is None:
                        continue
                    ql = q[self.l]
                    jm = math.degrees(float(np.min(np.minimum(ql - self.lo, self.hi - ql))))
                    if jm < 8 or np.any(kin.clearances(q) < floor):
                        continue
                    sight = sight_clearance(kin, ql, targets)
                    f = kin.frames(ql, "left")
                    org = np.asarray(f.origins)
                    left_y = float(np.mean(org[2:, 1] - m["tag"][1]))  # elbow..wrist, left of the tag
                    cands.append(dict(q=ql, rot=rot, tilt=tilt, sight=sight, joint_margin=jm,
                                      left_y=left_y))
        ok = [c for c in cands if c["sight"] >= a.sight_margin]
        pref = a.tilt if a.tilt is not None else TILTS_DEG[0]
        if not ok:
            best_sight = max((c["sight"] for c in cands), default=None)
            raise PlanError(f"no arm pose keeps the camera's view clear ({len(cands)} reachable of "
                            f"{tried} tried; best gap "
                            + (f"{best_sight * 100:.1f} cm" if best_sight is not None else "none") + ")")
        # Closest to the preferred side angle; then far left; ties (1 cm) to the clearer view.
        ok.sort(key=lambda c: (-abs(c["tilt"] - pref), round(c["left_y"] / 0.01), c["sight"]),
                reverse=True)
        errors, per_tilt = [], {}
        for c in ok:   # up to 6 arm poses per lean, nearest the preferred lean first
            per_tilt[c["tilt"]] = per_tilt.get(c["tilt"], 0) + 1
            if per_tilt[c["tilt"]] > 6:
                continue
            try:
                return self._path(m, site, left7, right7, c, floor, a), len(cands), tried
            except PlanError as e:
                errors.append(str(e))
        raise PlanError("no clear path to the grip: " + "; ".join(sorted(set(errors))[:3]))

    def _path(self, m, site, left7, right7, c, floor, a):
        kin = self.kin
        rot, q_grip = c["rot"], c["q"]
        grip = np.r_[site["xy"], site["grip_z"]]
        axis = rot[:, 2]
        # Straight in along the hand's axis: plan it outward from the grip, so
        # it ends exactly on the chosen arm configuration.
        steps = max(10, math.ceil(a.backoff / 0.004))
        q, out = self.full(q_grip, right7), [q_grip]
        for k in range(1, steps + 1):
            q = self.solve(q, grip + axis * a.backoff * k / steps, rot)
            if q is None:
                raise PlanError("the straight move in is out of reach")
            out.append(q[self.l])
        pre_q = out[-1]
        # Above that, --via straight up: the joint move ends there, clear of the
        # drone, and the hand comes straight down to the pre-grip pose.
        pre = grip + axis * a.backoff
        vsteps = max(5, math.ceil(a.via / 0.005))
        for k in range(1, vsteps + 1):
            q = self.solve(q, pre + np.array([0, 0, a.via * k / vsteps]), rot)
            if q is None:
                raise PlanError("the straight move down to the pre-grip pose is out of reach")
            out.append(q[self.l])
        via_q = out[-1]
        inward = np.array(out[::-1])
        if np.abs(np.diff(inward, axis=0)).max() > 0.05:
            raise PlanError("a joint would jump on the way in")
        transit = timed([left7, via_q], a.speed)
        down = timed(inward, a.speed)
        n_min = math.ceil((a.backoff + a.via) / a.in_speed * RATE)
        if len(down) < n_min:  # slow the straight move to --in-speed
            u = quintic(np.arange(1, n_min + 1) / n_min) * (len(inward) - 1)
            down = np.stack([np.interp(u, np.arange(len(inward)), inward[:, j]) for j in range(7)], 1)
        # Checks: robot body (both arms); the hand never dips more than 3 cm
        # below its start and pre-grip heights, and stays 2 cm above the
        # drone's top while over it, until the straight move in.
        p0 = self.tip(left7, right7)[0]
        p_pre = self.tip(via_q, right7)[0]
        low = min(p0[2], p_pre[2]) - 0.03
        for name, seg in (("move to the drone", transit), ("move in", down)):
            for k, ql in enumerate(seg):
                if k % 3 and k != len(seg) - 1:
                    continue
                q = self.full(ql, right7)
                if np.any(kin.clearances(q) < floor):
                    raise PlanError(f"{name}: too close to the robot's body or the right arm")
                if seg is transit:
                    p = self.tip(ql, right7)[0]
                    if p[2] < low:
                        raise PlanError(f"{name}: the hand would dip")
                    if (np.linalg.norm(p[:2] - m["tag"][:2]) < 0.15
                            and p[2] < site["top"] + 0.02 and k < len(seg) - 1):
                        raise PlanError(f"{name}: the hand would pass too low over the drone")
        finger_low = site["grip_z"] - pb.FINGER_BELOW_TIP
        if finger_low < site["table"] + 0.01:
            raise PlanError("the fingers would reach the table")
        return dict(c, transit=transit, down=down, up=down[::-1], back=transit[::-1],
                    pre_q=pre_q, via_q=via_q, grip=grip, finger_above_table=finger_low - site["table"])


def report(m, site, plan, n_reach, n_tried, a):
    t = m["tag"]
    print(f"Drone: tag 2 at forward {t[0]:.3f} left {t[1]:+.3f} up {m['z']:.3f} m ({m['z_how']}), axis "
          f"{math.degrees(m['yaw']):+.1f} deg; tag seen in {m['seen']} of {m['frames']} frames")
    print(f"  grip {a.from_bay * 100:.1f} cm past the bay's end ({site['s_g'] * 100:+.1f} cm along the drone "
          f"from the tag): body {site['width'] * 100:.1f} cm wide, top {(site['top'] - site['table']) * 100:.1f} cm "
          f"above the table")
    print("  drone body along its axis (cm from the tag; + = away from the bay):")
    print("    " + "  ".join(f"{s0 * 100:+.0f}:{'-' if wd is None else f'{wd * 100:.1f}w/{ht * 100:.1f}h'}"
                             for s0, wd, ht in site["profile"]))
    if plan:
        print(f"  hand leans {plan['tilt']} deg toward the robot's left; arm {plan['left_y'] * 100:.0f} cm "
              f"left of the tag (elbow..wrist mean); camera view of tag 2 and the bay clear by "
              f"{plan['sight'] * 100:.1f} cm (needs {a.sight_margin * 100:.1f}); joints "
              f"{plan['joint_margin']:.0f} deg or more from their stops")
        print(f"  finger ends {(m['z'] - site['finger_z']) * 100:.1f} cm below tag 2, "
              f"{plan['finger_above_table'] * 100:.1f} cm above the table, "
              f"{(site['top'] - site['finger_z']) * 100:.1f} cm below the drone's top")
        print(f"  {n_reach} reachable arm poses of {n_tried} tried; motion "
              f"{len(plan['transit']) / RATE:.0f} s to above the drone + {len(plan['down']) / RATE:.1f} s down and in")


def plan_picture(planner, m, plan, path):
    img, K = m["img"].copy(), m["K"]
    over = img.copy()
    for t in sight_targets(m):
        cv2.circle(over, tuple(np.round(to_pixel(t, K)).astype(int)), 4, (0, 255, 0), -1)
    fx = K[0, 0]
    for q7, colour in ((plan["pre_q"], (0, 160, 255)), (plan["q"], (0, 0, 255))):
        ca, cb, r = arm_capsules(planner.kin, q7)
        for a_, b_, rad in zip(ca, cb, r):
            for u in np.linspace(0, 1, 12):
                p = a_ + (b_ - a_) * u
                depth = np.linalg.norm(p - T_CAM)
                cv2.circle(over, tuple(np.round(to_pixel(p, K)).astype(int)),
                           max(2, int(rad * fx / depth)), colour, -1)
    out = cv2.addWeighted(over, 0.45, img, 0.55, 0)
    cv2.imwrite(str(path), out)


def describe_change(before, after):
    d = (after["tag"][:2] - before["tag"][:2]) * 1000
    dyaw = math.degrees(after["yaw"] - before["yaw"])
    return (f"drone moved {np.linalg.norm(d):.1f} mm (forward {d[0]:+.1f}, left {d[1]:+.1f}), "
            f"turned {dyaw:+.2f} deg, height {(after['z'] - before['z']) * 1000:+.1f} mm; "
            f"tag 2 seen in {after['seen']} of {after['frames']} frames")


# ---------------------------------------------------------------- robot
async def run(a, planner):
    if subprocess.run(["pgrep", "-f", "axol-rt serve"], capture_output=True).returncode == 0:
        sys.exit("Another program is driving the arms. Stop it first (its motors stay holding).")
    from almond_axol.robot import Axol

    robot = Axol()
    loop = asyncio.get_running_loop()
    lines, stop = asyncio.Queue(), asyncio.Event()
    connected = False
    state = {}

    def on_line():
        line = sys.stdin.readline()
        if line:
            lines.put_nowait(line.strip().lower())
        else:
            loop.remove_reader(sys.stdin)
            stop.set()

    async def send(q7, grip):
        if stop.is_set():
            raise Stopped("Ctrl+C")
        if robot.limp or robot.fault:
            raise Stopped(f"robot stopped tracking: {robot.limp or robot.fault}")
        actual = np.asarray(robot.left.positions[:7], float)
        if state.get("q") is not None:
            err = np.degrees(np.abs(actual - state["q"]))
            if not np.isfinite(err).all() or err.max() > TRACK_TOL_DEG:
                raise Stopped(f"left arm tracking error {err.max():.1f} deg")
        state["q"], state["grip"] = np.asarray(q7, float), float(grip)
        await robot.motion_control(left=np.append(q7, grip).astype(np.float32),
                                   right=state["right8"].astype(np.float32))
        await asyncio.sleep(1 / RATE)

    async def hold(seconds):
        for _ in range(max(1, int(seconds * RATE))):
            await send(state["q"], state["grip"])

    async def hold_while(fn, *args):
        task = asyncio.create_task(asyncio.to_thread(fn, *args))
        while not task.done():
            await send(state["q"], state["grip"])
        return task.result()

    async def wait(prompt):
        while not lines.empty():
            lines.get_nowait()
        print(prompt, flush=True)
        while lines.empty():
            await send(state["q"], state["grip"])
        return lines.get_nowait()

    async def gripper(target):
        g0 = state["grip"]
        n = int(CLOSE_S * RATE)
        for i in range(1, n + 1):
            await send(state["q"], g0 + (target - g0) * i / n)

    try:
        await robot.enable()
        connected = True
        if robot.left is None or robot.right is None:
            raise Stopped("both arms must be connected")
        loop.add_signal_handler(signal.SIGINT, stop.set)
        loop.add_reader(sys.stdin, on_line)
        left8, right8 = robot.left.positions.copy(), robot.right.positions.copy()
        robot.reset_command_state()
        state.update(q=left8[:7].astype(float), grip=float(left8[7]), right8=right8.copy())
        start7 = left8[:7].astype(float)

        print("Measuring the drone (holding)...", flush=True)
        try:
            before = await hold_while(measure_drone)
            site = grip_site(before, a.from_bay, a.below_tag)
            if site["width"] >= MAX_OPENING:
                raise PlanError(f"the drone is {site['width'] * 100:.1f} cm wide there, wider than "
                                f"the open gripper ({MAX_OPENING * 100:.0f} cm)")
            print("Planning (holding)...", flush=True)
            plan, n_reach, n_tried = await hold_while(planner.plan, before, site, start7,
                                                      right8[:7].astype(float), a)
        except PlanError as e:
            raise Stopped(f"no safe plan, nothing moved: {e}")
        report(before, site, plan, n_reach, n_tried, a)
        await hold_while(plan_picture, planner, before, plan, OUT / "left_hold_plan.jpg")
        print(f"Picture: {OUT / 'left_hold_plan.jpg'} (left arm at the grip in red, pre-grip in orange; "
              "green: what the camera must see)", flush=True)
        if await wait("Holding. Area clear, e-stop in reach? Type go to open the left gripper and "
                      "move above the drone.") != "go":
            raise Stopped("not confirmed")

        print("-> Open left gripper", flush=True)
        await gripper(OPEN)
        print("-> Move above the drone", flush=True)
        for q in plan["transit"]:
            await send(q, OPEN)
        await hold(0.8)
        shot = await hold_while(pb.snapshot)
        Path(shot).rename(OUT / "left_pregrip.jpg")
        print(f"Saved {OUT / 'left_pregrip.jpg'}. Check the fingers straddle the drone's end.",
              flush=True)
        if await wait("Type go to move in and grip, or abort to stay here.") != "go":
            raise Stopped("aborted above the drone")

        print("-> Down to the pre-grip pose and in", flush=True)
        for q in plan["down"]:
            await send(q, OPEN)
        await hold(0.5)
        print("-> Close left gripper", flush=True)
        await gripper(CLOSED)
        await hold(0.7)
        g = float(robot.left.positions[7])
        print(f"   gripper stopped at {g:.2f} (0 closed, 1 open)", flush=True)
        if g < EMPTY_GRIP:
            raise Stopped("nothing in the left gripper. Holding here, gripper closed")

        print("Measuring the drone again (holding it)...", flush=True)
        try:
            after = await hold_while(measure_drone, 30, 1)
            print("   " + describe_change(before, after), flush=True)
        except PlanError as e:
            print(f"   could not measure the drone while holding it: {e}", flush=True)

        while True:
            cmd = await wait("Commands: measure (again), release (open, back out, return to the "
                             "start), done (exit, motors holding the drone).")
            if cmd == "done":
                break
            if cmd == "measure":
                try:
                    after = await hold_while(measure_drone, 30, 1)
                    print("   " + describe_change(before, after), flush=True)
                except PlanError as e:
                    print(f"   could not measure the drone: {e}", flush=True)
            elif cmd == "release":
                print("-> Open, back out, return to the start", flush=True)
                await gripper(OPEN)
                for q in plan["up"]:
                    await send(q, OPEN)
                for q in plan["back"]:
                    await send(q, OPEN)
                await hold(0.5)
                print("Back at the start, gripper open.", flush=True)
                break
    except Stopped as e:
        print(f"Stopped: {e}.", flush=True)
    finally:
        if connected:
            hold_l = robot.left.positions.copy()
            hold_r = state.get("right8", robot.right.positions.copy())
            if state.get("q") is not None:
                if np.degrees(np.abs(hold_l[:7] - state["q"])).max() < TRACK_TOL_DEG:
                    hold_l[:7] = state["q"]
                hold_l[7] = state["grip"]
            robot.reset_command_state()
            for _ in range(int(0.5 * RATE)):
                await robot.motion_control(left=hold_l.astype(np.float32),
                                           right=np.asarray(hold_r).astype(np.float32))
                await asyncio.sleep(1 / RATE)
            await robot.disconnect()
            print("Disconnected. Motors STILL POWERED and holding.", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-bay", type=float, default=0.03,
                    help="grip centre this far past the bay's end, toward the tip, m (default 0.03)")
    ap.add_argument("--below-tag", type=float, default=0.03,
                    help="finger ends this far below tag 2's height, m (default 0.03)")
    ap.add_argument("--tilt", type=float,
                    help="force this side lean (deg) instead of searching 45, 35, 55, 30, 60")
    ap.add_argument("--sight-margin", type=float, default=0.015,
                    help="left arm this far clear of the camera's view of tag 2 and the bay, m")
    ap.add_argument("--backoff", type=float, default=0.08,
                    help="pre-grip pose this far out along the hand's axis, m (default 0.08)")
    ap.add_argument("--via", type=float, default=0.08,
                    help="the joint move ends this far straight above the pre-grip pose, m (default 0.08)")
    ap.add_argument("--speed", type=float, default=15.0, help="peak joint speed, deg/s (default 15)")
    ap.add_argument("--in-speed", type=float, default=0.02, help="move-in speed, m/s (default 0.02)")
    ap.add_argument("--plan-only", action="store_true",
                    help="measure and plan from the table hover; nothing moves")
    a = ap.parse_args()
    if not (0.02 <= a.from_bay <= 0.08 and 0.0 <= a.below_tag <= 0.06 and 0.03 <= a.backoff <= 0.15 and 0 <= a.via <= 0.15
            and 1 <= a.speed <= 25 and 0.005 <= a.in_speed <= 0.04 and 0 <= a.sight_margin <= 0.1
            and (a.tilt is None or 0 <= a.tilt <= 70)):
        ap.error("an option is out of range")
    OUT.mkdir(exist_ok=True)
    print("Loading the planner...", flush=True)
    planner = Planner()
    if a.plan_only:
        print("Measuring the drone...", flush=True)
        try:
            m = measure_drone()
            site = grip_site(m, a.from_bay, a.below_tag)
        except PlanError as e:
            sys.exit(f"Could not measure the drone: {e}")
        if site["width"] >= MAX_OPENING:
            report(m, site, None, 0, 0, a)
            sys.exit(f"The drone is {site['width'] * 100:.1f} cm wide there, wider than the open "
                     f"gripper ({MAX_OPENING * 100:.0f} cm).")
        left, right = pb.hover_pose()
        print("Plan-only: planning from the table hover (axol_table.py defaults).", flush=True)
        t0 = time.monotonic()
        try:
            plan, n_reach, n_tried = planner.plan(m, site, left, right, a)
        except PlanError as e:
            report(m, site, None, 0, 0, a)
            sys.exit(f"No safe plan: {e}")
        report(m, site, plan, n_reach, n_tried, a)
        plan_picture(planner, m, plan, OUT / "left_hold_plan.jpg")
        print(f"Planned in {time.monotonic() - t0:.0f} s. Picture: {OUT / 'left_hold_plan.jpg'} "
              "(left arm at the grip in red, pre-grip in orange; green: what the camera must see)")
        return
    asyncio.run(run(a, planner))


if __name__ == "__main__":
    main()
