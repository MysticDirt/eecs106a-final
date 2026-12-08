#!/opt/axol/uv/tools/almond-axol/bin/python
"""Find the battery from the overhead stereo point cloud alone (no ArUco tag),
inside a box cut by four planes, and optionally pick it like pick_battery.py.

    ~/106A_Cal/battery_planes.py                  # one measurement; nothing moves
    ~/106A_Cal/battery_planes.py --repeat 5       # five, with a summary; nothing moves
    ~/106A_Cal/battery_planes.py --plan-only      # measure and plan the pick; nothing moves
    ~/106A_Cal/battery_planes.py --pick           # measure and PICK. REAL ROBOT.

--pick runs pick_battery.py's own planner and robot steps (imported, unchanged)
with this tag-free measurement: go -> above the battery (aruco_out/pregrasp.jpg),
go -> descend, grip, lift 10 cm; then done (exit holding) or open. It refuses
to pick if the top face does not match the battery's size.

Robot frame (ArmKinematics): x forward, y left, z up, metres.

1. Averages 15 stereo frames (per-pixel median) and moves the cloud into the
   robot frame (camera_to_robot.json).
2. Keeps the points inside the four planes:
     y < -0.115               (the plane 11.5 cm to the robot's right)
     0.25 < x < 0.50          (two planes 25 and 50 cm in front of the robot)
     z < table + 0.10         (the plane 10 cm above the table)
3. Drops the table: keeps points more than --min-above (1.5 cm) above the
   known table height (--table-z, default 0.293).
4. Groups the rest into blobs on a 4 mm grid. For each blob, its top face is
   its points within 8 mm of its top (90th percentile height). The battery is
   the blob whose top is about 4.3 cm above the table (within 1.5 cm) and whose
   top face is closest to 9.85 x 6.2 cm.
5. Same as pick_battery.py from here: the top face's main axis (PCA) is the
   length, the width is across it; the centre is the middle of the face's
   1-99 percentile extents.

If tag 1 is still on the battery, it is measured in the same frames and the
differences are printed, both to the tag centre and to pick_battery.py's own
tag-based result. Every measurement is appended to
aruco_out/battery_planes_log.csv; the picture is aruco_out/battery_planes.jpg.
"""

import argparse
import csv
import math
import sys
import time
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

# The four planes (robot frame, m).
Y_RIGHT = -0.115   # keep y below this (right of the robot)
X_NEAR, X_FAR = 0.25, 0.50
ABOVE_TABLE = 0.10  # keep z below table + this

CELL = 0.004       # grid cell for grouping (m)
TOP_BAND = 0.008   # top face: within this of the top height (m)


def to_robot(p):
    return np.asarray(p, float) @ R_CAM.T + T_CAM


def to_pixel(p_robot, K):
    c = (np.asarray(p_robot, float) - T_CAM) @ R_CAM  # robot -> camera
    uv = c @ K.T
    return uv[..., :2] / uv[..., 2:3]


def face_box(xy):
    """PCA + 1-99 percentile box of top-face points, as in pick_battery.py."""
    m = xy.mean(0)
    _, _, vt = np.linalg.svd(xy - m, full_matrices=False)
    length_dir = vt[0] / np.linalg.norm(vt[0])
    width_dir = np.array([-length_dir[1], length_dir[0]])
    a, b = (xy - m) @ length_dir, (xy - m) @ width_dir
    lo_a, hi_a = np.percentile(a, [1, 99])
    lo_b, hi_b = np.percentile(b, [1, 99])
    centre = m + length_dir * (lo_a + hi_a) / 2 + width_dir * (lo_b + hi_b) / 2
    return centre, length_dir, width_dir, (hi_a - lo_a, hi_b - lo_b)


def grab(cam, frames):
    """frames median clouds plus tag 1 (camera frame) seen in them."""
    p = cv2.aruco.DetectorParameters()
    p.minMarkerPerimeterRate = 0.015
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)
    clouds, tags, img, tries = [], [], None, 0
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
    if len(clouds) < 3:
        raise RuntimeError("the camera gave too few frames")
    return clouds, tags, img


def find(cloud_cam, table_z, min_above):
    """The battery from a median cloud (H x W x 3, camera frame)."""
    flat = cloud_cam.reshape(-1, 3)
    ok = np.isfinite(flat).all(1)
    pix = np.flatnonzero(ok)
    pts = to_robot(flat[ok])

    box = ((pts[:, 1] < Y_RIGHT) & (pts[:, 0] > X_NEAR) & (pts[:, 0] < X_FAR)
           & (pts[:, 2] < table_z + ABOVE_TABLE))
    pts, pix = pts[box], pix[box]
    if len(pts) < 2000:
        raise RuntimeError(f"only {len(pts)} stereo points inside the planes")
    # Table check: the most common height in the box (the table fills most of it).
    hist, edges = np.histogram(pts[:, 2], bins=np.arange(pts[:, 2].min(), pts[:, 2].max() + 0.002, 0.002))
    table_seen = float(edges[np.argmax(hist)] + 0.001)

    up = pts[:, 2] > table_z + min_above
    cand, cpix = pts[up], pix[up]
    if len(cand) < 200:
        raise RuntimeError(f"only {len(cand)} points above the table inside the planes")

    ij = np.floor((cand[:, :2] - cand[:, :2].min(0)) / CELL).astype(int)
    grid = np.zeros(ij.max(0) + 1, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    grid = ndimage.binary_closing(grid, iterations=1)
    labels, count = ndimage.label(grid, structure=np.ones((3, 3)))
    lab = labels[ij[:, 0], ij[:, 1]]
    blobs = []
    for k in range(1, count + 1):
        blob = lab == k
        if blob.sum() < 150:
            continue
        z = cand[blob, 2]
        top_h = float(np.percentile(z, 90))
        top_sel = np.zeros(len(cand), bool)
        top_sel[blob] = np.abs(z - top_h) < TOP_BAND
        if top_sel.sum() < 100:
            continue
        centre, length_dir, width_dir, ext = face_box(cand[top_sel, :2])
        top = float(np.median(cand[top_sel, 2]))
        height = top - table_z
        score = abs(ext[0] - LENGTH) + abs(ext[1] - WIDTH) + abs(height - HEIGHT)
        blobs.append(dict(score=score, height=height, blob=blob, top_sel=top_sel, centre=centre,
                          length_dir=length_dir, width_dir=width_dir, extent=ext, top=top))
    fits = [b for b in blobs if abs(b["height"] - HEIGHT) < 0.015]
    if not fits:
        seen = ", ".join(f"{b['height'] * 100:.1f} cm" for b in blobs) or "none"
        raise RuntimeError(f"no blob about {HEIGHT * 100:.1f} cm above the table "
                           f"(blob tops: {seen})")
    fits.sort(key=lambda b: b["score"])
    best = fits[0]
    others = [(int(b["blob"].sum()), b["height"], b["extent"]) for b in blobs if b is not best]
    blob, top_sel = best["blob"], best["top_sel"]
    top_pts = cand[top_sel]
    if len(top_pts) < 200:
        raise RuntimeError(f"only {len(top_pts)} points on the battery top")
    centre, length_dir, width_dir, ext = (best["centre"], best["length_dir"],
                                          best["width_dir"], best["extent"])
    top = best["top"]
    shape_ok = (abs(ext[0] - LENGTH) < 0.02 and abs(ext[1] - WIDTH) < 0.02
                and abs(top - table_z - HEIGHT) < 0.015)
    return dict(centre=centre, top=top, width_dir=width_dir, length_dir=length_dir,
                extent=ext, shape_ok=shape_ok, n_blob=int(blob.sum()), n_top=len(top_pts),
                others=others, table_seen=table_seen, top_pix=cpix[top_sel],
                blob_pix=cpix[blob])


def tag_method(cloud_cam, tag):
    """pick_battery.py's tag-based top face on the same cloud, for comparison."""
    cloud = cloud_cam.reshape(-1, 3)
    cloud = to_robot(cloud[np.isfinite(cloud).all(1)])
    near = np.linalg.norm(cloud[:, :2] - tag[:2], axis=1) < 0.075
    top_pts = cloud[near & (np.abs(cloud[:, 2] - tag[2]) < 0.008)]
    if len(top_pts) < 200:
        return None
    centre, _, width_dir, ext = face_box(top_pts[:, :2])
    shape_ok = abs(ext[0] - LENGTH) < 0.02 and abs(ext[1] - WIDTH) < 0.02
    off = np.linalg.norm(centre - tag[:2])
    used = centre if shape_ok and off <= 0.015 else tag[:2]
    return dict(centre=used, width_dir=width_dir, top=float(np.median(top_pts[:, 2])))


def angle_deg(v):
    return math.degrees(math.atan2(v[1], v[0]))


def axis_diff_deg(u, v):
    """Angle between two axes (sign-free), 0-90 deg."""
    d = abs(angle_deg(u) - angle_deg(v)) % 180
    return min(d, 180 - d)


def picture(img, K, cloud_shape, b, tag, path):
    out = img.copy()
    h, w = cloud_shape[:2]
    for pix, colour in ((b["blob_pix"], (255, 160, 0)), (b["top_pix"], (0, 255, 0))):
        ys, xs = np.divmod(pix, w)
        out[ys, xs] = (0.4 * out[ys, xs] + 0.6 * np.array(colour)).astype(np.uint8)
    c, ld, wd = b["centre"], b["length_dir"], b["width_dir"]
    L, W = b["extent"]
    corners = [np.r_[c + sa * ld * L / 2 + sb * wd * W / 2, b["top"]]
               for sa, sb in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    poly = np.round(to_pixel(np.array(corners), K)).astype(np.int32)
    cv2.polylines(out, [poly], True, (0, 255, 255), 2, cv2.LINE_AA)
    cp = tuple(np.round(to_pixel(np.r_[c, b["top"]], K)).astype(int))
    cv2.drawMarker(out, cp, (0, 0, 255), cv2.MARKER_CROSS, 28, 3, cv2.LINE_AA)
    grip = [np.r_[c + s * wd * 0.05, b["top"]] for s in (-1, 1)]
    gp = np.round(to_pixel(np.array(grip), K)).astype(int)
    cv2.line(out, tuple(gp[0]), tuple(gp[1]), (0, 0, 255), 2, cv2.LINE_AA)
    if tag is not None:
        tp = tuple(np.round(to_pixel(tag, K)).astype(int))
        cv2.circle(out, tp, 8, (255, 0, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), out)
    x, y = cp
    crop = out[max(0, y - 200):y + 200, max(0, x - 260):x + 260]
    zoom = path.with_name(path.stem + "_zoom.jpg")
    cv2.imwrite(str(zoom), cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
    return zoom


def report_notag(b, plan):
    """pick_battery.report without the tag line (pick_battery.run calls it)."""
    c, w = b["centre"], b["width_dir"]
    print(f"Battery (no tag): centre forward {c[0]:.3f} left {c[1]:+.3f} m; top {b['top']:.3f} m; "
          f"top face {b['extent'][0] * 100:.1f} x {b['extent'][1] * 100:.1f} cm")
    print(f"  width runs {angle_deg(w):.0f} deg from forward")
    if plan:
        print(f"  grasp point {plan['grasp'][2]:.3f} m ({pb.GRIP_DEPTH * 100:.2f} cm below the top), "
              f"finger ends {plan['finger_above_table'] * 100:.1f} cm above the table")
        print(f"  gripper spin (WRIST_3) stays {math.degrees(plan['wrist3_margin']):.0f} deg "
              f"or more from its stops (the next script needs 3)")
        secs = (len(plan["transit"]) + len(plan["down"]) + len(plan["up"])) / pb.RATE
        print(f"  motion {secs:.0f} s + gripper and pauses")


def pick(a, b):
    import asyncio
    if not b["shape_ok"]:
        sys.exit("Not picking: the top face does not match the battery's size.")
    bb = dict(tag=np.r_[b["centre"], b["top"]], centre=b["centre"], top=b["top"],
              width_dir=b["width_dir"], extent=b["extent"], shape_ok=True, centre_off=0.0)
    pb.report = report_notag  # pick_battery.run prints through it
    planner = pb.Planner(wrist3_margin_deg=15)
    if a.plan_only:
        left, right = pb.hover_pose()
        print("Plan-only: planning from the table hover (axol_table.py defaults).")
        try:
            plan = planner.plan(left, right, bb, a.speed, a.descend)
        except pb.PlanError as e:
            report_notag(bb, None)
            sys.exit(f"No safe plan: {e}")
        report_notag(bb, plan)
        return
    asyncio.run(pb.run(a, planner, bb))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table-z", type=float, default=0.293,
                    help="table top height in the robot frame, m (default 0.293)")
    ap.add_argument("--min-above", type=float, default=0.015,
                    help="points this far above the table count as the battery, m (default 0.015)")
    ap.add_argument("--frames", type=int, default=15, help="stereo frames per measurement")
    ap.add_argument("--repeat", type=int, default=1, help="measurements in a row (default 1)")
    ap.add_argument("--note", default="", help="text for the log, e.g. the battery's orientation")
    g = ap.add_argument_group("pick (as pick_battery.py)")
    g.add_argument("--pick", action="store_true", help="after measuring, pick the battery. REAL ROBOT")
    g.add_argument("--plan-only", action="store_true", help="measure and plan the pick; nothing moves")
    g.add_argument("--speed", type=float, default=24.0, help="peak joint speed, deg/s (1-30, default 24)")
    g.add_argument("--descend", type=float, default=0.04,
                   help="descent speed, m/s (default 0.04; the lift is twice this)")
    g.add_argument("--mass", type=float, default=0.0, help="battery mass, kg (0-1)")
    a = ap.parse_args()
    if not 1 <= a.speed <= 30 or not 0.005 <= a.descend <= 0.05 or not 0 <= a.mass <= 1:
        ap.error("--speed 1-30, --descend 0.005-0.05, --mass 0-1")
    if (a.pick or a.plan_only) and a.repeat != 1:
        ap.error("--pick and --plan-only measure once (no --repeat)")

    out_dir = HERE / "aruco_out"
    out_dir.mkdir(exist_ok=True)
    log = out_dir / "battery_planes_log.csv"
    new_log = not log.exists()
    rows = []
    cam = Camera(OVERHEAD, "overhead", "HD1200", stereo=True)
    try:
        for r in range(1, a.repeat + 1):
            clouds, tags, img = grab(cam, a.frames)
            cloud = np.nanmedian(np.stack(clouds), 0)
            b = find(cloud, a.table_z, a.min_above)
            c = b["centre"]
            print(f"\n[{r}/{a.repeat}] Battery (no tag): centre forward {c[0]:.4f} left {c[1]:+.4f} m, "
                  f"top {b['top']:.4f} m ({(b['top'] - a.table_z) * 100:.1f} cm above the table, "
                  f"expect {HEIGHT * 100:.1f})")
            print(f"  top face {b['extent'][0] * 100:.1f} x {b['extent'][1] * 100:.1f} cm "
                  f"(expect {LENGTH * 100:.2f} x {WIDTH * 100:.1f}) "
                  f"-> {'shape OK' if b['shape_ok'] else 'SHAPE DOES NOT MATCH'}; "
                  f"width runs {angle_deg(b['width_dir']):+.1f} deg from forward")
            print(f"  {b['n_blob']} points in the blob, {b['n_top']} on the top; "
                  f"table seen at {b['table_seen']:.3f} m (given {a.table_z:.3f})")
            for n, hgt, ext in b["others"][:4]:
                print(f"  not used: blob of {n} points, top {hgt * 100:.1f} cm above the table, "
                      f"{ext[0] * 100:.1f} x {ext[1] * 100:.1f} cm")

            row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), note=a.note,
                       x=c[0], y=c[1], top=b["top"], width_deg=angle_deg(b["width_dir"]),
                       len_cm=b["extent"][0] * 100, wid_cm=b["extent"][1] * 100,
                       shape_ok=b["shape_ok"], tag_x="", tag_y="", tag_z="",
                       d_tag_mm="", d_pick_mm="", d_angle_deg="")
            tag = None
            if len(tags) >= max(3, a.frames // 2):
                tag = to_robot(np.median(tags, 0))
                d_tag = np.linalg.norm(c - tag[:2]) * 1000
                dv = (c - tag[:2]) * 1000
                print(f"  tag 1: forward {tag[0]:.4f} left {tag[1]:+.4f} up {tag[2]:.4f} m "
                      f"-> no-tag centre is {d_tag:.1f} mm from the tag "
                      f"(forward {dv[0]:+.1f}, left {dv[1]:+.1f}), top {(b['top'] - tag[2]) * 1000:+.1f} mm")
                row.update(tag_x=tag[0], tag_y=tag[1], tag_z=tag[2], d_tag_mm=d_tag)
                pk = tag_method(cloud, tag)
                if pk is not None:
                    d_pick = np.linalg.norm(c - pk["centre"]) * 1000
                    d_ang = axis_diff_deg(b["width_dir"], pk["width_dir"])
                    print(f"  pick_battery.py (tag) grasp centre: forward {pk['centre'][0]:.4f} "
                          f"left {pk['centre'][1]:+.4f} -> {d_pick:.1f} mm apart, "
                          f"width direction {d_ang:.1f} deg apart")
                    row.update(d_pick_mm=d_pick, d_angle_deg=d_ang)
            else:
                print(f"  tag 1 seen in only {len(tags)} of {len(clouds)} frames: no comparison")
            rows.append(row)
            with log.open("a", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(row))
                if new_log:
                    wr.writeheader()
                    new_log = False
                wr.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in row.items()})
            zoom = picture(img, cam.K, cloud.shape, b, tag, out_dir / "battery_planes.jpg")
        print(f"\nPicture: {out_dir / 'battery_planes.jpg'} (close-up {zoom.name}); log: {log}")
    finally:
        cam.zed.close()

    if len(rows) > 1:
        xy = np.array([[r["x"], r["y"]] for r in rows])
        sd = xy.std(0) * 1000
        print(f"\nSummary of {len(rows)}: centre spread {sd[0]:.1f} mm forward, {sd[1]:.1f} mm left "
              f"(std); width direction {np.ptp([r['width_deg'] for r in rows]):.1f} deg range")
        for key, what in (("d_tag_mm", "to the tag"), ("d_pick_mm", "to pick_battery.py")):
            v = [r[key] for r in rows if r[key] != ""]
            if v:
                print(f"  distance {what}: mean {np.mean(v):.1f} mm, max {np.max(v):.1f} mm")
    if a.pick or a.plan_only:
        print()
        pick(a, b)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(f"Battery not found: {exc}")
