#!/opt/axol/uv/tools/almond-axol/bin/python
"""Find the battery pack with the overhead stereo camera alone, without the ArUco tag.

Run on the robot:

    ~/106A_Cal/find_battery.py               # measure only; nothing moves
    ~/106A_Cal/find_battery.py --plan-only   # measure and plan the pick; nothing moves
    ~/106A_Cal/find_battery.py --pick        # measure and PICK. REAL ROBOT.

--pick runs pick_battery.py's own planner and robot steps (imported, unchanged)
with this tag-free measurement: go -> above the battery (aruco_out/pregrasp.jpg),
go -> descend, grip, lift 10 cm; then done (exit holding) or open. It refuses
to pick if the battery's shape does not match.

1. Averages 15 stereo frames and moves the point cloud into the robot frame
   (camera_robot.py).
2. Fits the table plane (RANSAC, near-horizontal planes only).
3. Keeps points 1.5-10 cm above the table inside the search box (robot frame:
   25-50 cm forward, 11.5-45 cm to the robot's right; --roi), and groups them
   into blobs on a 4 mm grid.
4. Top face of each blob: its points more than 3.5 cm (4.3 - 0.8) above the
   table. Stereo depth on the plain top is noisy (it can look tilted by
   ~1.5 cm), so depth only CHOOSES these pixels: their x/y come from where each
   pixel's camera ray meets a plane parallel to the table at the face's median
   height. The battery is the blob whose face is closest to 9.85 x 6.2 cm and
   about 4.3 cm above the table.

If tag 1 is still on the battery, the tag-based centre is also measured and the
difference is printed, so the tag-free result can be checked.
The picture with the found outline and centre: aruco_out/battery_found.jpg
"""

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from camera_robot import R as R_CAM, T as T_CAM
from find_aruco import Camera, stereo_position
import pick_battery as pb

HERE = Path(__file__).resolve().parent
OVERHEAD = 59358031
LENGTH, WIDTH, HEIGHT = 0.0985, 0.062, 0.043
CELL = 0.004  # grid cell for grouping points (m)
# Search box, robot frame (m): forward min/max, left min/max (negative = right).
ROI = (0.25, 0.50, -0.45, -0.115)
TIP_ABOVE_TABLE = 0.015  # pick: fingertips this far above the table plane (fixed grasp height)
MIN_ABOVE, MAX_ABOVE = 0.015, 0.10  # battery points: this far above the table plane
TOP_BELOW, TOP_ABOVE = 0.008, 0.02  # top-face pixels: HEIGHT -0.8 cm to +2 cm above the table


def to_robot(p):
    return np.asarray(p) @ R_CAM.T + T_CAM


def to_pixel(p_robot, K):
    c = (np.asarray(p_robot) - T_CAM) @ R_CAM  # robot -> camera (R is orthonormal)
    uv = c @ K.T
    return uv[..., :2] / uv[..., 2:3]


def fit_table(pts, rng, iters=300, tol=0.006):
    """RANSAC plane with an upward normal. Returns (n, d) with n.p + d = height."""
    sample = pts[rng.choice(len(pts), min(len(pts), 60000), replace=False)]
    best, best_count = None, 0
    for _ in range(iters):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if n[2] < 0:
            n = -n
        if n[2] < np.cos(np.deg2rad(15)):  # the table is roughly level
            continue
        count = np.count_nonzero(np.abs(sample @ n - n @ a) < tol)
        if count > best_count:
            best, best_count = (n, -n @ a), count
    if best is None:
        raise RuntimeError("no table plane found")
    # Refine with a least-squares fit to the inliers.
    n, d = best
    inl = sample[np.abs(sample @ n + d) < tol]
    m = inl.mean(0)
    n = np.linalg.svd(inl - m, full_matrices=False)[2][2]
    if n[2] < 0:
        n = -n
    return n, -n @ m, len(inl) / len(sample)


def find(clouds, roi, K):
    cloud = np.nanmedian(np.stack(clouds), 0)
    h_img, w_img = cloud.shape[:2]
    flat = cloud.reshape(-1, 3)
    ok = np.isfinite(flat).all(1)
    pix = np.flatnonzero(ok)
    pts = to_robot(flat[ok])
    x0, x1, y0, y1 = roi
    inroi = (pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)
    pts, pix = pts[inroi], pix[inroi]
    if len(pts) < 5000:
        raise RuntimeError(f"only {len(pts)} stereo points in the search area")

    n, d, frac = fit_table(pts, np.random.default_rng(0))
    h = pts @ n + d
    up = (h > MIN_ABOVE) & (h < MAX_ABOVE)
    cand, ch, cpix = pts[up], h[up], pix[up]
    rays = np.c_[cpix % w_img, cpix // w_img, np.ones(len(cpix))] @ np.linalg.inv(K).T @ R_CAM.T

    # Group the raised points on a 2D grid (in the table's own x/y).
    ex = np.cross([0, 1, 0], n); ex /= np.linalg.norm(ex)
    ey = np.cross(n, ex)
    uv = np.c_[cand @ ex, cand @ ey]
    lo = uv.min(0)
    ij = np.floor((uv - lo) / CELL).astype(int)
    grid = np.zeros(ij.max(0) + 1, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    grid = ndimage.binary_closing(grid, iterations=1)
    labels, count = ndimage.label(grid, structure=np.ones((3, 3)))
    lab = labels[ij[:, 0], ij[:, 1]]

    blobs = []
    for k in range(1, count + 1):
        sel = lab == k
        if sel.sum() < 150:
            continue
        top = sel & (ch > HEIGHT - TOP_BELOW) & (ch < HEIGHT + TOP_ABOVE)
        if top.sum() < 100:
            continue
        top_h = float(np.median(ch[top]))
        # Each top pixel's ray meets the plane top_h above the table.
        t = (top_h - d - n @ T_CAM) / (rays[top] @ n)
        on = T_CAM + t[:, None] * rays[top]
        xy = np.c_[on @ ex, on @ ey]
        m = xy.mean(0)
        _, _, vt = np.linalg.svd(xy - m, full_matrices=False)
        a_dir = vt[0] / np.linalg.norm(vt[0])
        b_dir = np.array([-a_dir[1], a_dir[0]])
        a, b = (xy - m) @ a_dir, (xy - m) @ b_dir
        lo_a, hi_a = np.percentile(a, [1, 99])
        lo_b, hi_b = np.percentile(b, [1, 99])
        ext = (hi_a - lo_a, hi_b - lo_b)
        c2 = m + a_dir * (lo_a + hi_a) / 2 + b_dir * (lo_b + hi_b) / 2
        err = np.hypot(ext[0] - LENGTH, ext[1] - WIDTH) + abs(top_h - HEIGHT)
        blobs.append(dict(err=err, ext=ext, top_h=top_h, c2=c2, a_dir=a_dir, b_dir=b_dir,
                          n_pts=int(sel.sum())))
    if not blobs:
        raise RuntimeError("nothing standing on the table in the search area")
    blobs.sort(key=lambda b: b["err"])
    best = blobs[0]

    def lift(p2, height):  # table-plane coords + height -> robot frame
        base = p2[0] * ex + p2[1] * ey
        base = base - (base @ n + d) * n  # onto the plane
        return base + height * n

    corners2 = [best["c2"] + sa * best["a_dir"] * best["ext"][0] / 2
                + sb * best["b_dir"] * best["ext"][1] / 2
                for sa, sb in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    centre = lift(best["c2"], best["top_h"])
    w3 = best["b_dir"][0] * ex + best["b_dir"][1] * ey
    return dict(centre=centre[:2], top=float(centre[2]), width_dir=w3[:2] / np.linalg.norm(w3[:2]),
                extent=best["ext"], shape_ok=abs(best["ext"][0] - LENGTH) < 0.02
                and abs(best["ext"][1] - WIDTH) < 0.02 and abs(best["top_h"] - HEIGHT) < 0.015,
                table_z=float((-d - n[0] * centre[0] - n[1] * centre[1]) / n[2]),
                centre3=centre, corners3=[lift(c, best["top_h"]) for c in corners2],
                height=best["top_h"], table_frac=frac, others=blobs[1:4], err=best["err"])


def measure(frames=15, roi=ROI):
    """Battery from the overhead camera (no tag), robot frame. Prints what it
    found, saves aruco_out/battery_found.jpg; raises RuntimeError if not found.
    Returns a dict with centre (x, y), top, width_dir, extent, shape_ok, ..."""
    cam = Camera(OVERHEAD, "overhead", "HD1200", stereo=True)
    det_p = cv2.aruco.DetectorParameters()
    det_p.minMarkerPerimeterRate = 0.015
    det_p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), det_p)
    clouds, tags, img, tries = [], [], None, 0
    try:
        while len(clouds) < frames and tries < frames * 6:
            tries += 1
            frame = cam.read()
            if frame is None or cam.cloud is None:
                continue
            clouds.append(cam.cloud)
            img = frame
            g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=2, fy=2,
                           interpolation=cv2.INTER_CUBIC)
            corners, ids, _ = det.detectMarkers(g)
            for c, i in zip(corners, [] if ids is None else ids.ravel()):
                if int(i) == 1:
                    xyz, _ = stereo_position(cam.cloud, (c.reshape(4, 2) + 0.5) / 2 - 0.5)
                    if xyz is not None:
                        tags.append(xyz)
        K = cam.K
    finally:
        cam.zed.close()
    if len(clouds) < 3:
        raise RuntimeError("the camera gave too few frames")

    b = find(clouds, roi, K)
    c = b["centre3"]
    print(f"Battery (no tag): centre forward {c[0]:.3f} left {c[1]:+.3f} m, top {b['top']:.3f} m")
    print(f"  top face {b['extent'][0] * 100:.1f} x {b['extent'][1] * 100:.1f} cm "
          f"(expect {LENGTH * 100:.2f} x {WIDTH * 100:.1f}), {b['height'] * 100:.1f} cm above the table "
          f"(expect {HEIGHT * 100:.1f}) -> {'shape OK' if b['shape_ok'] else 'SHAPE DOES NOT MATCH'}")
    yaw = np.degrees(np.arctan2(b["width_dir"][1], b["width_dir"][0]))
    print(f"  width direction {yaw:+.1f} deg from forward; table plane holds {b['table_frac'] * 100:.0f}% of the area")
    for o in b["others"]:
        print(f"  next candidate: {o['ext'][0] * 100:.1f} x {o['ext'][1] * 100:.1f} cm, "
              f"{o['top_h'] * 100:.1f} cm high (score {o['err']:.3f}, best {b['err']:.3f})")

    tag = None
    if len(tags) >= 3:
        tag = to_robot(np.median(tags, 0))
        off = np.linalg.norm(c[:2] - tag[:2])
        print(f"Tag 1 (for checking): forward {tag[0]:.3f} left {tag[1]:+.3f} up {tag[2]:.3f} m; "
              f"tag-free centre is {off * 1000:.0f} mm from the tag centre, "
              f"top {(b['top'] - tag[2]) * 1000:+.0f} mm vs the tag")
    else:
        print("Tag 1 not seen, so there is no tag to compare with")

    out = img.copy()
    poly = np.round(to_pixel(np.array(b["corners3"]), K)).astype(np.int32)
    cv2.polylines(out, [poly], True, (0, 255, 0), 2, cv2.LINE_AA)
    cp = tuple(np.round(to_pixel(c, K)).astype(int))
    cv2.drawMarker(out, cp, (0, 0, 255), cv2.MARKER_CROSS, 28, 3, cv2.LINE_AA)
    cv2.putText(out, "stereo centre", (cp[0] + 18, cp[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, .8,
                (0, 0, 255), 2, cv2.LINE_AA)
    if tag is not None:
        tp = tuple(np.round(to_pixel(tag, K)).astype(int))
        cv2.circle(out, tp, 7, (255, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(out, "tag", (tp[0] + 12, tp[1] + 28), cv2.FONT_HERSHEY_SIMPLEX, .8,
                    (255, 0, 255), 2, cv2.LINE_AA)
    (HERE / "aruco_out").mkdir(exist_ok=True)
    path = HERE / "aruco_out" / "battery_found.jpg"
    cv2.imwrite(str(path), out)
    # A close-up crop around the battery, for checking by eye.
    x, y = cp
    crop = out[max(0, y - 220):y + 220, max(0, x - 300):x + 300]
    cv2.imwrite(str(HERE / "aruco_out" / "battery_found_zoom.jpg"),
                cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
    print(f"Picture: {path} (close-up: battery_found_zoom.jpg)")
    return b


def report_notag(b, plan):
    """pick_battery.report without the tag line (pick_battery.run calls it)."""
    c, w = b["centre"], b["width_dir"]
    print(f"Battery (no tag): centre forward {c[0]:.3f} left {c[1]:+.3f} m; top {b['top']:.3f} m; "
          f"top face {b['extent'][0] * 100:.1f} x {b['extent'][1] * 100:.1f} cm")
    print(f"  width runs {math.degrees(math.atan2(w[1], w[0])):.0f} deg from forward")
    if plan:
        print(f"  grasp point {plan['grasp'][2]:.3f} m ({(b['top'] - plan['grasp'][2]) * 100:.2f} cm below the top), "
              f"finger ends {plan['finger_above_table'] * 100:.1f} cm above the table")
        print(f"  gripper spin (WRIST_3) stays {math.degrees(plan['wrist3_margin']):.0f} deg "
              f"or more from its stops (the next script needs 3)")
        secs = (len(plan["transit"]) + len(plan["down"]) + len(plan["up"])) / pb.RATE
        print(f"  motion {secs:.0f} s + gripper and pauses")


def pick(args, b):
    import asyncio
    if not b["shape_ok"]:
        sys.exit("Not picking: the battery's shape does not match.")
    bb = dict(tag=np.r_[b["centre"], b["top"]], centre=np.asarray(b["centre"], float),
              top=b["top"], width_dir=np.asarray(b["width_dir"], float), extent=b["extent"],
              shape_ok=True, centre_off=0.0, table_z=b["table_z"],
              grasp_z=b["table_z"] + TIP_ABOVE_TABLE + pb.FINGER_BELOW_TIP)
    pb.report = report_notag  # pick_battery.run prints through it
    planner = pb.Planner(wrist3_margin_deg=15)
    if args.plan_only:
        left, right = pb.hover_pose()
        print("Plan-only: planning from the table hover (axol_table.py defaults).")
        try:
            plan = planner.plan(left, right, bb, args.speed, args.descend)
        except pb.PlanError as e:
            report_notag(bb, None)
            sys.exit(f"No safe plan: {e}")
        report_notag(bb, plan)
        return
    asyncio.run(pb.run(args, planner, bb))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, default=15)
    ap.add_argument("--roi", type=float, nargs=4, default=ROI,
                    metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
                    help="search box in the robot frame, m: forward min/max, left min/max "
                         "(negative = right; default 0.25 0.50 -0.45 -0.115)")
    g = ap.add_argument_group("pick (as pick_battery.py)")
    g.add_argument("--pick", action="store_true", help="after measuring, pick the battery. REAL ROBOT")
    g.add_argument("--plan-only", action="store_true", help="measure and plan the pick; nothing moves")
    g.add_argument("--speed", type=float, default=24.0, help="peak joint speed, deg/s (1-30, default 24)")
    g.add_argument("--descend", type=float, default=0.04,
                   help="descent speed, m/s (default 0.04; the lift is twice this)")
    g.add_argument("--mass", type=float, default=0.0, help="battery mass, kg (0-1)")
    args = ap.parse_args()
    if not 1 <= args.speed <= 30 or not 0.005 <= args.descend <= 0.05 or not 0 <= args.mass <= 1:
        ap.error("--speed 1-30, --descend 0.005-0.05, --mass 0-1")

    try:
        b = measure(args.frames, tuple(args.roi))
    except RuntimeError as exc:
        sys.exit(f"Battery not found: {exc}")
    if args.pick or args.plan_only:
        print()
        pick(args, b)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(f"Battery not found: {exc}")
