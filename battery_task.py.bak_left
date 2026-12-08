#!/opt/axol/uv/tools/almond-axol/bin/python
"""Pick the battery, place it in the drone's bay, press it home, go to the
table hover. One command, one prompt (ok before the press). REAL ROBOT. Keep the e-stop in reach.

    ~/106A_Cal/battery_task.py --plan-only   # cameras + every plan, nothing moves
    ~/106A_Cal/battery_task.py               # the whole task

Start with the arms holding at the table hover (axol_table.py --execute), the
right gripper empty, the drone clamped. It runs in order:

  1. Cameras: finds the battery WITHOUT a tag (find_battery.py: stereo point
     cloud, table plane, search box) and the drone (tag 2) before anything moves.
  2. Plans EVERY move up front (pick, place, press path, move to the table hover)
     and checks each one is within reach, clear of the robot's body, has no joint
     jumps and keeps off the table. If any check fails, nothing moves.
  3. 5 s countdown (Ctrl+C to cancel), then without stopping:
     pick_battery.py   open, above the battery, descend, grip, lift 10 cm
     place_battery.py  rise, carry, lower, slide into the bay, lower 1 cm while
                       pitching --rotation deg (+5), release, lift 5 cm
     -- waits, holding, for you to type ok (anything else: stop and hold) --
     press_battery.py --here   close the gripper, press to the force limit,
                       unload, lift, move both arms to the table hover
  4. Exits with the motors holding.

The steps run the code of those three scripts (imported, so a fix there applies
here). Their run-time checks stay: tracking error, empty gripper after the grasp,
the press's force and sideways limits. Any of them, or Ctrl+C, stops the robot
where it is and exits holding.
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

import find_battery as fb
import pick_battery as pb
import place_battery as pl
import press_battery as pr
from pick_right import Runner, Stopped, TRACK_TOL_DEG

HERE = Path(__file__).resolve().parent
RATE = pb.RATE
OPEN, CLOSED, CLOSE_S = pb.OPEN, pb.CLOSED, pb.CLOSE_S
FAIL = (Stopped, pr.Stopped, pb.PlanError)


# ---------------------------------------------------------------- planning
def plan_all(a, pick_pl, place_pl, kin, b, m, hover, left7, right7):
    """Every move, from the arms' current joints. Raises on any failed check."""
    def step(what, fn, *args):
        try:
            return fn(*args)
        except FAIL as e:
            raise pb.PlanError(f"{what}: {e}") from None

    pick = step("pick", pick_pl.plan, left7, right7, b, a.speed, a.descend,
                a.grip_shift, m["s"])
    place = step("place", place_pl.plan, left7, pick["up"][-1], m, a.place_speed,
                 a.slide_speed, a.lower_speed, a.release_drop, a.rotation,
                 pl.YAW_OFFSET_DEG, pick["grip_offset"], pick["bottom_below_tip"])
    press_start = place["lift"][-1]
    path = step("press", pr.DownPath, kin, left7, press_start,
                pr.MAX_APPROACH + a.max_press + pr.RUN_PAST,
                pr.MIN_APPROACH + a.max_press + pr.RUN_PAST)
    traj = step("move to the table hover", pr.hover_path, kin, left7, path.at(0.0), hover)
    return dict(pick=pick, place=place, path=path, hover=traj)


def report(b, m, p):
    print("\n=== Pick ===")
    fb.report_notag(b, p["pick"])
    g = p["pick"]["grasp"][:2] - b["centre"]
    if np.linalg.norm(g) > 1e-4:
        print(f"  grip {np.linalg.norm(g) * 100:.1f} cm off centre toward the end that goes into the bay "
              f"first: grasp at forward {p['pick']['grasp'][0]:.3f} left {p['pick']['grasp'][1]:+.3f} "
              f"(battery still ends in the same place; the hand moves {np.linalg.norm(g) * 100:.1f} cm further along the slide)")
    print("=== Place ===")
    pl.report(m, p["place"])
    print("=== Press ===")
    print(f"  straight down from 5 cm above the bay, hand {p['path'].tilt:.0f} deg from vertical, "
          f"path {p['path'].s[-1] * 100:.1f} cm deep: contact must come within "
          f"{(p['path'].s[-1] - pr.RUN_PAST) * 100:.1f} cm")
    print(f"  then {len(p['hover']) / RATE:.0f} s to the table hover\n", flush=True)


# ---------------------------------------------------------------- robot
async def run(a, pick_pl, place_pl, kin, b, m, hover):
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

        print("Planning every move from here (holding)...", flush=True)
        try:
            p = await hold_while(plan_all, a, pick_pl, place_pl, kin, b, m, hover,
                                 l7, right8[:7].astype(float))
        except pb.PlanError as e:
            raise Stopped(f"no safe plan, nothing moved. {e}")
        report(b, m, p)
        for s in range(5, 0, -1):
            print(f"Starting in {s} s (Ctrl+C to cancel)...", flush=True)
            await runner.hold(1.0)

        # ------------------------------------------------ 1. pick (pick_battery.py)
        pick = p["pick"]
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

        # ------------------------------------------------ 4. table hover (press_battery.py)
        robot.set_spring_caps(None)  # full torque for the move and the hold
        print("-> Table hover", flush=True)
        lg = np.float32(left8[7])
        traj = p["hover"]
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
    if not (5 <= a.max_force <= pr.HARD_MAX_N and 0.002 <= a.max_press <= 0.03):
        ap.error(f"--max-force 5-{pr.HARD_MAX_N:.0f}, --max-press 0.002-0.03")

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

    print("Loading the planners and the table hover...", flush=True)
    pick_pl = pb.Planner(wrist3_margin_deg=15)
    place_pl = pl.Planner()
    from almond_axol.kinematics.arm_ik import ArmKinematics
    kin = ArmKinematics()
    hover = pr.table_hover()

    if a.plan_only:
        left, right = hover
        print("Plan-only: planning from the table hover (axol_table.py defaults).", flush=True)
        try:
            p = plan_all(a, pick_pl, place_pl, kin, b, m, hover, left, right)
        except pb.PlanError as e:
            sys.exit(f"No safe plan: {e}")
        report(b, m, p)
        print("All plans pass. Nothing moved.")
        return
    asyncio.run(run(a, pick_pl, place_pl, kin, b, m, hover))


if __name__ == "__main__":
    main()
