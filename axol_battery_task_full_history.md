# Axol battery task: full project history and procedures

**Period covered:** 21 Nov 2026 to 8 Dec 2026 (all Claude Code sessions in this SSH account on the robot's Jetson / ZED Box)
**Folder:** `~/106A_Cal` (git repo, remote `MysticDirt/eecs106a-final`; commits `94ef210` "initial commit" on 8 Dec 00:45 and `1d30cb7` "faster" on 8 Dec 03:31)
**Final entry points:** `battery_task.py`, `battery_task_fast.py`, `battery_task_fast2.py`

This document records how the battery pick → place → press task was built, step by step, and what the final system does. Sections 1–3 give the setup. Section 4 is the session-by-session timeline. Sections 5–11 cover the final behaviour of every script, the calibration, how to run things, safety, troubleshooting, backups and open items.

Two older documents in this folder hold earlier snapshots: `axol_battery_task.md` (25 Nov) and `dec3.md` (3–4 Dec). Where they disagree with this file, this file is newer.

---

## Contents

1. [Hardware and software setup](#1-hardware-and-software-setup)
2. [Coordinate frames and fixed measurements](#2-coordinate-frames-and-fixed-measurements)
3. [The task in one paragraph](#3-the-task-in-one-paragraph)
4. [Timeline: every session](#4-timeline-every-session)
5. [Final scripts: behaviour and parameters](#5-final-scripts-behaviour-and-parameters)
6. [Perception algorithms in detail](#6-perception-algorithms-in-detail)
7. [Camera calibration procedure](#7-camera-calibration-procedure)
8. [How to run everything](#8-how-to-run-everything)
9. [Safety, stopping and recovery](#9-safety-stopping-and-recovery)
10. [Errors met and how they were fixed](#10-errors-met-and-how-they-were-fixed)
11. [Backup files index](#11-backup-files-index)
12. [Press log record](#12-press-log-record)
13. [Open issues and next steps](#13-open-issues-and-next-steps)

---

## 1. Hardware and software setup

| Item | Details |
|---|---|
| Robot | Almond **Axol**, two 7-DOF arms (joints `s1 s2 s3 e1 e2 w1 w2`, motors SHOULDER_1..WRIST_3), parallel grippers (0 = closed, 1 = open) |
| Computer | ZED Box (Jetson, Linux 5.15 tegra), host `GTW-ONX1-C19EY4Z1`, IP `192.168.3.72`, user `user` |
| Control stack | Quest → VRServer → IK → `Axol` (Python SDK) → `axol-rt` (Rust, 240 Hz) → CAN (`can_alm_axol_l/r`) |
| Service | `axol.service` runs `/opt/axol` (not a dev checkout) and serves the web panel on port 8001; the UI is `https://axol.almond.bot` (host `192.168.3.72`) |
| Python | **Always** `/opt/axol/uv/tools/almond-axol/bin/python`. It is the only interpreter with both `pyzed` and the robot SDK. Every script has it as its shebang, so run `./script.py` directly |
| Overhead camera | **ZED X Mini** stereo, SN **59358031**, HD1200 (1920×1200), NEURAL depth; rectified fx = fy ≈ 741.63, cx 1015.41, cy 556.23; baseline 49.91 mm |
| Wrist cameras | ZED X One GS: **307333599** (left wrist), **307243313** (right wrist) |
| Old overhead | ZED X One GS 304955444 (GMSL register-write errors in Nov; replaced, never had extrinsics) |
| Tags | ArUco `DICT_4X4_50`, 20 mm printed (stereo measures **18.2 mm**). **ID 1** on the battery (later removed; the battery is now found without a tag). **ID 2** on the drone, next to the battery bay |
| Battery | 9.85 × 6.2 × 4.3 cm (nominal). The camera reads the top at 4.7–5.1 cm above the table, so the real height may be ~4.7 cm |
| Table | 0.74 m above the floor = robot z **0.293 m** |
| Force sensing | No F/T sensor. Force is estimated from motor torque residuals (uncalibrated: `"scaled": false`) |

---

## 2. Coordinate frames and fixed measurements

**Robot frame** = `almond_axol` `ArmKinematics` root (torso root of `axol_ox_cart.urdf`): x forward, y left, z up, metres.

Landmarks (robot frame):
- shoulder_1 axes: x = 0, y = ±0.130, z = 0.860
- torso top z = 0.9211, torso front face x = +0.052, back x = −0.070
- robot origin is **0.447 m** above the floor; shoulders **1.307 m** above the floor; torso top 1.368 m above the floor (123.4 cm stand + 13.4 cm wheels)
- floor height = robot z + 0.447

**Camera frame** = ZED left lens optical frame (x right, y down, z forward). Points convert as `p_robot = R · p_cam + t` (`camera_robot.py`, from `camera_to_robot.json`).

Final calibration (6 Dec, 44° tilt):

```
R = [[ 0, -0.6947,  0.7193],
     [-1,  0,       0     ],
     [ 0, -0.7193, -0.6947]]
t = (0.0976, +0.025, 0.9679)      # left lens; right lens y = -0.025
left lens 1.415 m above the floor, 4.6 cm in front of the torso front face
```

Gripper tool point: `GRIPPER_TIP_OFFSET` (0, 0, −0.145) in gripper coordinates. The finger ends sit **0.45 cm** below that tip point (`FINGER_BELOW_TIP`).

---

## 3. The task in one paragraph

The overhead stereo camera finds the battery on the table (no tag: table-plane RANSAC + blobs) and the drone (tag 2). The **right** arm picks the battery at a fixed height above the table, 1.5 cm off-centre. The **left** arm grips the drone's tip, 3 cm past the bay, approaching from the side so it doesn't block the camera's view of tag 2. The camera re-checks the drone's orientation. The right arm carries the battery over the drone, lowers it to 8.05 cm (bottom above the table), slides it 4.5 cm/s into the bay along the drone's axis, drops 1 cm while pitching +5°, releases and lifts. After an `ok` from the operator, the right gripper closes and presses straight down to 30 N (estimated), holds 0.5 s and lifts. The left hand lets go and backs out, and both arms return to the table hover (or to their start poses, in `fast2`). The motors are left holding.

---

## 4. Timeline: every session

### Session 1: 21 Nov. `table_rest.py` and Quest SSH

**Ask:** bring both arms from hanging rest onto the table: swing back, raise the elbows, go forward, forearms on the table. Table height and distance as parameters.

**Built `table_rest.py`:**
- URDF forward kinematics, a planner, and a collision check against a table block, using cylinders for the forearm, wrist and gripper (from the URDF collision shapes)
- 60°/s cap, 12–14 s per run; Ctrl+C retraces back to rest; the start must be within 15° of rest

**Iterations:**
- First defaults: drop 0.20 m, edge 0.10 m from the shoulder_1 axis. The user's 0.7 / 0.3 m was unreachable, so the script switched to floor-based inputs (`SHOULDER_HEIGHT_M`).
- The user clarified: the **hands hover over** the table (not forearms on it), shoulders ~1.5 m → drop 0.80 m.
- Planar shoulder_1 + elbow planner; `REACH_OVER_M` 0.10 (max 12 cm); hover 5 cm; ~9 s.
- A 30° swing back is needed because the grippers hang 2 cm below the tabletop.

**Quest 3 SSH:** options were ttyd or Termux sideload. The host was unreachable because the guest Wi-Fi ("Foundry Robotics-Guest") has client isolation; suggested a hotspot or Tailscale.

### Session 2: 24 Nov. Cameras

- Three ZED X One GS on the ZED Box: 307333599, 307243313, 304955444 (i2c-10 port 3).
- The head camera 304955444 failed register writes (`zedx 10-0011`) → reseat the GMSL cable.
- Found a serial conflict between `settings.json` and `teleop.json`.
- Tools: `ZED_Explorer --all`; restart `nvargus-daemon` and `zed_x_daemon`; `snapshot_jpeg_inproc`.

### Session 3: 24–25 Nov. ArUco, first pick, press, folder

- Read `AGENTS.md` (stack overview; rules: the user runs motion; `axol.service` runs `/opt/axol`).
- **`find_aruco.py`:** DICT_4X4_50 IDs 1 and 2; `--live`, `--camera`, `--size`; outputs to `aruco_out/`. At first the tags were too small (9 px). Camera names come from `~/teleop.json`.
- The overhead was swapped to the **ZED X Mini** SN 59358031 (factory rectified intrinsics; no extrinsics yet).
- **`pick_right.py`** and **`pick_right_sim.py`** (3-D preview on port 8002):
  - right arm closes the gripper, lifts 10 cm (`--lift`) and goes to POSE2 at 12°/s
  - starts from free-drive and saves `pick_start.json`
  - `open` / `free` / `off`; `--allow-empty`, `--release`, `--mass`
  - stops if a joint is > 5° off; closing past 0.03 = empty
- **`press_battery.py` v1:**
  - force from motor torque residuals
  - modes: `--calibrate` (kitchen scale at 5/10/15 N, entered in grams); `--learn` (start at a 15 N limit, +5 N per try, "seated? y/n"); normal (limit = 1.2 × max learned, ≤ 50 N; min click = half the average)
  - algorithm: close the gripper on `go`; descend 5 mm/s; zero the force in free air (6–12 mm); contact = 3 N within 4.5 cm; ramp 4 N/s
  - **click** = hand drops ≥ 0.6 mm while force drops ≥ 0.6 N within 0.12 s
  - stops: force limit, 15 mm travel past contact, 12 mm sideways
  - logs go to `press_logs/*.csv`; calibration in `press_calibration.json`
- **Analysis of 6 real presses:** uncalibrated; only one click detected (~20.7 N); the limit crept up to 37.2 N (a design flaw in the "learn" rule); the loop ran at ~81 Hz, not 100. Recommended `--calibrate`, then `--max-force 25`.
- Wrote **`axol_battery_task.md`**.
- GitHub `MysticDirt/eecs106a-final` is private, with no access from the robot (deploy key suggested).
- **Created `~/106A_Cal`** and moved every script there (including `axol_table.py`, `sim_reach.py`, `sim_wave.py`, `table_rest.py`). All paths became `Path(__file__).parent`.

### Session 4: 3–4 Dec. Stereo, table hover, calibration v1, first real pick and place

- **`find_aruco.py` + stereo:**
  - ZED X Mini support (named "overhead"), NEURAL depth (the first run optimises for ~6 min)
  - the 3-D tag position is the median of the cloud over the tag face; `--depth-mode`
  - tag 1 glare fixed by the user; the tags are 20 mm
  - stereo vs size-based depth differ by 2.5–4%
- **`axol_table.py`:**
  - defaults table 0.64 m, shoulder 1.24 m, distance 0.10 m; plan only unless `--execute`
  - executed on the robot. The first try failed the rest check (22°; a right SHOULDER_3 360° wrap was auto-corrected). After gravity comp, the retry worked.
  - stages: swing back / raise elbows / forward / settle (6°/s); hover 18 cm above the table, 6 cm past the edge
- **`calib_camera.py`** (touch calibration with the arm weightless: keys `m/1/2/u/done`). Written, **never used**.
- **Camera pose v1:**
  - the URDF `head_camera_left_optical` (60° down) was wrong; a table-plane fit gave the camera 0.687 m above the table, **30.5° tilt**, roll < 1°
  - combined with tape measurements (back 2 in, front 1.5 in above the robot top, 3/8 in from the front edge, centred) → `camera_to_robot.json` + `camera_robot.py` (`to_robot()`)
  - lens at (0.075, 0.025, 0.971)
- **`pick_battery.py` v1:**
  - camera measures tag 1 and the top-face plane; grip axis across the 6.2 cm width; grip 1 in below the top
  - `go` → open + straight line to 10 cm above (`pregrasp.jpg`) → `go` → descend 2 cm/s → close → lift 10 cm
  - empty if < 0.03; stops on 5° joint drift
  - **first real pick succeeded** (23:25, gripper read 0.64 ≈ 57 mm)
- **`place_battery.py` v1 → v2:**
  - v1: carry the battery one length right of the bay, lower to 8 mm above the highest drone surface, slide left 2 cm/s; fixed an over-strict dip check (only check within 15 cm of the bay)
  - user spec: the battery bottom must be below tag 2 and parallel; the leading edge ends 1 in to the robot's right of tag 2; slide height 7.3–8.3 cm above the table; start over the drone's short edge 12.5 cm right of the tag
  - v2 flow: first `go` lifts 8 cm and moves 20 cm right (the arm hid tag 2) → measure the drone (tag 2 position + yaw from the edges + highest point in the footprint) → square the wrist to the drone yaw → carry 3 cm above the highest point → leading edge 2 cm past the short edge → lower → slide along the drone axis 1.5 cm/s for 8 cm → release on the 3rd `go`
  - tag detection fix: 2× upscale + sub-pixel corners
  - table z ≈ 0.286; the tag surface is ~10.7 cm above the table. Slide height went 7.8 → **8.3 cm**. Drone yaw was −10.6°.
  - added `--back-out` (slide back along the drone axis before the lift); lift after release 6 → 5 cm. The drone moved 4.4 cm / −5.5° on a back-out (the battery caught).
- **`press_battery.py --here`:** press from the currently held pose (no free-drive).
- **`tuck.py` + `tuck_pose.json`:**
  - tuck = the axol_table end hover (hands 0.16 m forward, ±0.24 m sideways, 0.44 m up)
  - rise straight up → straight-line Cartesian to the tuck → settle the joints; 2 cm dip check; keeps the gripper state; `--open`
  - ~184 s at 12°/s. Ran OK.
- Lesson: `pgrep -f` also matched the shells; send Ctrl+C only to the python PID.

### Session 5: 4 Dec 00:57. Gravity comp, `dec3.md`

- Explained `axol gravity-comp`: kp = 0 on free joints, kd 0.5, gravity feed-forward; `--right_channel null`, `--kd`, `--free_joints [WRIST_3]`, `--record`.
- Warnings seen: hub firmware update skipped (needs sudo); the right SHOULDER_3 360° wrap.
- Wrote **`dec3.md`**. Noted a bay inconsistency: "1 in left of the tag" vs "leading edge 1 in right of the tag"; the script uses the latter (`--edge-offset`).

### Sessions 6–8: 4 Dec. Q&A, real runs, WRIST_3

- **Web panel:** `sudo systemctl start axol` / `restart axol.service`. From the laptop, accept the cert at `https://192.168.3.72:8001/docs`, then open `https://axol.almond.bot` and connect to host 192.168.3.72. The dev copy `~/axol/.venv` has no `pyzed` ("pyzed is not installed").
- **CAN:**
  - "No motor responses (adapter RX wedged)" = arms unpowered or e-stop pressed
  - `axol can.setup` hub prompt `[a]xol` (press Enter)
  - `axol safety.stop/start/power-cycle`
  - hub firmware 1.00 is too old to update over USB → hold BOOTSEL and run `axol hub.flash`
- **`axol_table` refused** ("left w0 lacks clearance during 'Swing back'") → hang the arms straight or slightly back. Added a per-joint diagnostic print on rest-check failure (expected rest s1..w2 = −9, 0, 0, 18, 0, 0, −9°, mirrored, 22° tolerance).
- **`ImportError: Inf`:** system `python3` + scipy vs `~/.local` numpy 2.2.6 → fixed the `axol_table.py` shebang to the /opt/axol python.
- **Pick #2 missed:** the gripper closed to 0.02 next to the battery, 4–5 cm to the robot's right. The camera image had shifted ~100 px (mount wobble). The cause was calibration, not perception.
- **Pick #3 succeeded.** Then `place_battery` failed to connect: `MotorError` right **WRIST_3 at its end stop**. → **`wrist3_release.py`**: `CanBus("can_alm_axol_r")`, `make_driver(bus, 0x07, kt=1.0)`, `disable()` (Damiao CAN ID 7). It disables only that motor, so it can be turned by hand 10–20° off the stop; `--left` for the other arm.
- **Overhead stream:** a pyzed H264 stream on port 30000 (view with ZED_Explorer → Stream `192.168.3.72:30000`). Kill it before running camera scripts: only one program can open the ZED.
- **Ctrl+C semantics:** a flag is set; the next 10 ms command stops; `finally` holds 0.5 s in place; `disconnect()` leaves torque on.
- Explained the place path relative to tag 2 along the drone axis s (in Finglish): start centre 15.4 cm right of the tag, end centre 7.5 cm; bottom = table + 8.3 cm.

### Session 9: 6–7 Dec. Faster table hover, tagless finder, pick/place tuning

- **`axol_table.py` `make_plan` rewrite:**
  - the old "raise elbows" used s2 abduction and swept 1.06 m sideways
  - new stage 1 "Swing shoulders back and fold elbows": s1 −9 → −65° **together with** e1 18 → 100°, s2 ≈ −6°; then "Move forward above the edge"; then "Settle into working hover"
  - the sweep fell to 0.44 m; hardware OK
  - then **2× speed**: 24°/s peak (12°/s in the last stage), 25.3 → 12.6 s, 3° tracking stop
  - `--plot` now saves `axol_table_plot.png` without a display (`scp user@192.168.3.72:~/106A_Cal/axol_table_plot.png .`)
- **`find_battery.py` created:** tagless detection by RANSAC table + blobs + size score (see §6). It matched the tag within 5 mm.
- **`pick_battery.py`:**
  - **WRIST_3 fix:** plans both grasp directions (the gripper is symmetric) with the limits shrunk by 15°, and keeps the one farther from a stop (`Planner(wrist3_margin_deg=15)`)
  - `GRIP_DEPTH` 2.54 → **3.04 cm**
  - **2× speed:** `--speed 24`, `--descend 0.04`, lift 8 cm/s; 34.5 → 17.5 s
- **`place_battery.py`:**
  - bottom-above-table 0.083 → 0.088 → 0.0905
  - edge-offset 0.0254 → 0.0204 → 0.0154 → **0.0104** (slide 0.5 cm further each time)
  - slide 1.5 → 3 cm/s; new `--lower-speed` 1.5 cm/s for the lower and back-out
  - 10° release pitch added (later replaced)
- Someone changed the `axol_table` defaults to table 0.74 m / shoulder 1.307 m.

### Sessions 10–11: 6–7 Dec. Camera recalibration (new mount)

- Explained the full frame chain and found the `settings.json` serials wrong. Correct: overhead 59358031, left arm 307333599, right arm 307243313.
- **New mount spec (user):** start on the midline 27 mm behind the torso front face; a 10 cm plate rising at 45°; the camera's top-back edge sits at the upper end.
- Used the Stereolabs `zedxm` URDF/STL: `camera_link` = bottom screw hole; centre +16 mm z; left lens = centre + (−5, +25, 0) mm.
- Wrote **`mount_calib.py`** → `camera_to_robot.json`.
- Floor heights from the user's measurements (origin 0.447 m, shoulders 1.307 m, table 0.74 m → z 0.293). Tilt was set to **44°**. Backups: `camera_to_robot_2026-12-03.json` (old tape and plane-fit version), `camera_to_robot_2026-12-06.json` (45° version).
- Updated `axol_table` defaults to 0.74 / 1.307; `place --table-z` 0.286 → **0.293**; `find_aruco` prints the height above the floor.
- **Validation (66 frames):**
  - tag 1 read 0.798 m above the floor vs 0.783 expected (+1.5 cm) → the real tilt is probably ~45.5°
  - error table: 1° tilt ≈ 1 cm; 1° roll ≈ 7 mm between tags; 1° yaw ≈ 1.2 cm sideways; lens depth 9 mm; 1% stereo scale ≈ 8 mm
- Published a Claude Doc, "Overhead camera calibration (ZED X Mini) — 6 Dec 2026", plus a Markdown copy.

### Session 12: 7 Dec. Place/press iterations, `battery_task.py`, tagless pick, left hand

**place_battery:**
- `YAW_OFFSET_DEG = 3.0` (hand yawed +3° CCW over the drone)
- release pitch replaced by a straight **release drop**: 0.5 cm → at 2× the lower speed → **1.0 cm**
- slide **4.5 cm/s** (cap 6 cm/s)
- `CARRY_SPEED_X = 2.0`
- `--rotation` (pitch while dropping): default −5°, then **+5°** (leading edge up ~4 mm)
- bottom-above-table 0.0905 → **0.0805** (slide at 8.05 cm, after the drop 7.05 cm, 0.9 cm below the tag)

**press_battery:**
- removed the "start 2–4 cm above" condition: descends 0.5 cm/s until contact, up to 20 cm or as far as reachable (needs ≥ 1.2 cm of free air for zeroing)
- **removed click detection** (and `--learn`, `--click-mm`, `--click-drop`, `--min-click`): press to a fixed force, hold 0.5 s, unload, lift
- after the press, both arms go to the table hover (`hover_path`: rise straight up, straight-line Cartesian, settle to the axol_table joints; ≤ 20°/s)
- removed the travel limit; `--max-press` is only the planned depth after contact (3 cm)
- `PRESS_N` 25 → **30 N** (hard max 50)

**battery_task.py created (20:31):**
- the user asked to combine pick, place and press into one command with no `go`/`done` prompts, keeping the reach and safety checks
- it imports the other scripts' functions; cameras first; plans everything up front; nothing moves if any plan fails; 5 s countdown

**First full run (20:38):** pick OK (0.64), place OK including the release, press FAILED: "no contact within 6.1 cm".
- Cause: 3.5 cm of the 9.6 cm path was reserved for after contact. Fixed by using the whole path for the contact search.
- Added the operator prompt "Placed. Holding. Check the battery is in the bay, then type ok to press".

**pick_battery:**
- `TRANSIT_SPEED_X = 2.0` (move above the battery ~5.7 s)
- `--grip-shift 0.015`: grips 1.5 cm off-centre toward the end that enters the bay first. Place compensates, so the final battery position is unchanged.

**Battery finding:**
- `battery_planes.py` tried the user's fixed planes; `find_battery.py` "worked much better" and was chosen
- ROI tuned to forward 0.25–0.50, y −0.45…−0.115, 1.5–10 cm above the table
- `battery_task` switched to `find_battery.measure()` (no tag 1)
- **Tag 1 removed** → the shape read 8.4 × 4.0 (texture-less top). **Ray–plane XY fix:** top pixels are cast onto a plane at the median top height → 9.2 × 6.1, ±2 mm, ±0.5°
- **Fixed grasp height:** grasp z = RANSAC table + `TIP_ABOVE_TABLE` (0.02 → **0.015**) + 0.45 cm. `battery_task` passes `bottom_below_tip` from the pick plan to the place plan.

**Drone height study:**
- PnP with a 20 mm tag is 5.7 cm low and 35 mm off; tag 2 really measures 18.2 mm
- recommended: RANSAC table + 8.71 cm
- tag 2 detection was flaky (~19–35 px)

**`left_hold.py` started:**
- left hand grips the drone 4.5 cm past the bay, leaning up to 40° left, keeping 1.5 cm clear of the camera sightlines
- `MAX_OPENING` 0.088 → 0.10; added a `--via` waypoint

**Explanations given:**
- why the grip depth varied with battery orientation (side/edge points pulling the median down, arm sag, IK tolerance, flipped grasp)
- how `find_battery`'s RANSAC and blob scoring work (§6)

### Session 13 (parallel): 7 Dec 20:31–22:20

This was the session where `battery_task.py` was written. Its Q&A is folded into Session 12 and §6.

### Session 14: 8 Dec 00:34–02:12. Left hand final, combined task, fast versions

**`left_hold.py`:**
- grip **3 cm past the bay** (`--from-bay 0.03`)
- finger ends **3 cm below tag 2** (`--below-tag 0.03`)
- leans tried in order **45°, 35°, 55°, 30°, 60°**, up to 6 poses per lean
- a real run said "drone is 17.8 cm wide" (the sticks) → width measurement removed; `DRONE_WIDTH = 0.075` fixed; grip on tag 2's line

**`battery_task.py` + left hand:**
- order: pick → left grip (2× speed) → orientation re-check (tag 2 only) → place → `ok` → press → left release → hover
- the collision model had the right gripper body overlapping the left hand during the slide. The user chose to trust the real clearance: `hands_may_touch(kin)` disables **only left-hand vs right-hand** clearance from the slide on.

**Tag 2 detection 0–4 of 40 → 30 of 30:**
- the tag is ~35 px (~6 px per cell) with glare
- fix: `perspectiveRemovePixelPerCell = 8` and `perspectiveRemoveIgnoredMarginPerCell = 0.2` in `place_battery.measure`, `left_hold.measure_drone` and `battery_task.recheck_yaw`

**`battery_task_fast.py`:**
- the left hand grips the drone **while** the right picks; every pairing of poses is checked; motion 31 s vs 85 s
- the press runs at 2×: 10 mm/s and 8 N/s

**`battery_task_fast2.py`:** after the press, both arms go back to their **start poses at the same time**.

**Git:** commits `94ef210` and `1d30cb7`. Real presses were logged 01:12–03:43 (see §12).

### Session 15: 8 Dec 03:41. This document

---

## 5. Final scripts: behaviour and parameters

### 5.1 `battery_task.py` (main, sequential)

**Start state:** arms holding at the table hover (`axol_table.py --execute`), right gripper empty, drone clamped, overhead camera free.

1. **Cameras.**
   - Battery: `find_battery.measure()` (no tag). It refuses to move on a shape mismatch.
   - Drone: `place_battery.measure()` (tag 2: position, yaw and height, measured **once**).
   - Left hand: `left_hold.measure_drone()`.
2. **Plan everything** from the live arm pose: pick, left grip, place, press path, left release, table hover. Each plan is checked for reach, self/body clearance, joint jumps and table clearance. **Any failure → nothing moves.**
3. **5 s countdown** (Ctrl+C cancels), then:
   1. Pick (right): open, above the battery at `TRANSIT_SPEED_X`, descend, close, empty check, lift 10 cm.
   2. Left grip at 2× `left_hold` speed (30°/s, 4 cm/s straight moves). Waits for the gripper to close; if it closed on nothing, stops and holds.
   3. **Orientation re-check:** tag 2 again, yaw only (the arm is in the point cloud, so the height and position from step 1 are kept). Replans place, press and hover. Stops if the drone turned > 10°. Saves `aruco_out/left_grip.jpg`.
   4. Place: rise, carry (2×), lower, slide 4.5 cm/s, drop 1 cm while pitching +5°, release, lift 5 cm (hands may touch from the slide on).
   5. **Prompt:** "Placed. Holding. Check the battery is in the bay, then type ok to press". Anything else stops and holds.
   6. Press (`--here`): close the gripper, descend 5 mm/s, ramp 4 N/s to 30 N, hold 0.5 s, unload, lift.
   7. The left hand opens and backs out the way it came; both arms go to the table hover.
4. Exits with the motors **holding**.

Run-time checks: 5° tracking error on either arm, empty-gripper checks, the press's force and sideways (12 mm) limits, Ctrl+C.

**Options and defaults (also in `fast`/`fast2`):**

| Group | Option | Default |
|---|---|---|
| pick | `--speed` (°/s peak) | 24 |
| | `--descend` (m/s) | 0.04 |
| | `--mass` (kg payload) | 0 |
| left | `--from-bay` | 0.03 |
| | `--below-tag` | 0.03 |
| | `--left-speed` | 30 |
| | `--left-in-speed` | 0.04 |
| place | `--place-speed` | 12 |
| | `--edge-offset` | 0.0104 |
| | `--release-drop` | 0.01 |
| | `--grip-shift` | 0.015 |
| | `--rotation` (°) | +5 |
| | `--short-edge` | 0.125 |
| | `--overhang` | 0.02 |
| | `--bottom-above-table` | 0.0805 |
| | `--table-z` | 0.293 |
| | `--slide-speed` | 0.045 |
| | `--lower-speed` | 0.015 |
| press | `--max-force` | `pr.PRESS_N` = 30 |
| | `--max-press` | 0.03 |
| | `--press-speed`, `--press-ramp` | fast versions only: 0.010 m/s, 8 N/s |
| | `--plan-only` | cameras + plans, nothing moves |

Note: `battery_task*` has its **own** option defaults. Changing a default in `place_battery.py` does not change it here. Module constants (`GRIP_DEPTH`, `PRESS_N`, `YAW_OFFSET_DEG`, …) are shared, because they are imported.

### 5.2 `battery_task_fast.py`

The same as 5.1, plus:
- **Simultaneous left grip.** The left hand starts its grip when the right starts the pick. `together_check` tests every left pose against every right pick pose (every 8th tick, plus 1 cm pad). If they are clear, the moves run together; otherwise it falls back to sequential. The report says which.
  - planning takes ~18 s longer
  - motion 31 s vs 85 s
  - if the left finishes later, the right holds after its lift until the left has closed
- **2× press:** 10 mm/s down, 2× lift, 8 N/s ramp. Uses `--press-speed` and `--press-ramp`; `press_battery.py` itself is unchanged.

### 5.3 `battery_task_fast2.py` (latest)

The same as 5.2, plus: after the press, **both arms return to their start poses simultaneously**. The left opens and backs out along its way in; the right goes straight up, then over.
- every pairing of the two ways out is checked, with hand–hand clearance relaxed
- if anything is too close, the left goes first
- the pad bug from `fast` (pad never applied) was fixed here
- planning ~58 s

The report should say "after the press both arms go back to their start AT THE SAME TIME".

### 5.4 `pick_battery.py`

| Constant | Value | Meaning |
|---|---|---|
| `OVERHEAD` | 59358031 | camera |
| `GRIP_DEPTH` | 0.0304 | grasp point below the top (tag-based path) |
| `ABOVE` | 0.10 | pre-grasp and lift height above the top |
| `TABLE_CLEAR` | 0.05 | fingertips above the top in transit |
| `FINGER_BELOW_TIP` | 0.0045 | finger ends below the tip point |
| `TRANSIT_SPEED_X` | 2.0 | move above the battery at 2× `--speed` |
| `CLOSE_S` / `EMPTY_GRIP` | 1.5 s / 0.03 | close time / "nothing held" threshold |
| IK tolerance | 2 mm / 2° | |
| WRIST_3 margin | 15° | both grasp flips tried |

CLI: `--speed 24`, `--descend 0.04`, `--mass`, `--plan-only`.

Standalone, it uses **tag 1** (`measure()`); `battery_task` uses `find_battery` instead. Standalone flow: `go` → open + move above (`pregrasp.jpg`) → `go` → descend, grip, lift → `done`/`open`.

### 5.5 `find_battery.py`

| Item | Value |
|---|---|
| `ROI` | forward 0.25–0.50, y −0.45…−0.115 (robot's right) |
| Height window | 1.5–10 cm above the table |
| `CELL` | 4 mm grid |
| `TIP_ABOVE_TABLE` | 0.015 (fixed grasp: fingertip point 1.5 cm + 0.45 cm above the table plane) |

CLI: `--frames 15`, `--roi`, `--pick`, `--plan-only`, `--speed`, `--descend`, `--mass`.

Images: `aruco_out/battery_found.jpg` and `battery_found_zoom.jpg`.

### 5.6 `place_battery.py`

| Constant / option | Value |
|---|---|
| `SLIDE_DIR` | +y (toward the robot's left), rotated to the drone axis |
| `ABOVE` | 0.06 (approach above the slide height) |
| `CARRY_SPEED_X` | 2.0 |
| `YAW_OFFSET_DEG` | 3.0 |
| `BOTTOM_BELOW_TIP` | HEIGHT − GRIP_DEPTH (standalone only; `battery_task` passes the real value) |
| `--edge-offset` | 0.0104 (leading edge stops 1.04 cm right of tag 2) |
| `--rotation` | +5 |
| `--release-drop` | 0.01 |
| `--short-edge` | 0.125 |
| `--overhang` | 0.02 |
| `--bottom-above-table` | 0.0805 |
| `--table-z` | 0.293 |
| `--speed` | 12 |
| `--slide-speed` | 0.045 |
| `--lower-speed` | 0.015 |
| `--back-out`, `--back-yaw` | 0 |
| `--measure-only`, `--move-aside` | flags |

Unused: `--below-tag`, `--clear`.

The tag 2 detector uses `perspectiveRemovePixelPerCell = 8` and `perspectiveRemoveIgnoredMarginPerCell = 0.2`. It needs tag 2 in ≥ 7 of 15 frames.

Images: `preplace.jpg`, `drone_seen.jpg`.

### 5.7 `press_battery.py`

| Constant | Value |
|---|---|
| `PRESS_N` / `HARD_MAX_N` | 30 / 50 N |
| `SPEED` | 0.005 m/s before contact |
| `RAMP_N_S` | 4 N/s |
| `FOLLOW_SPEED` | 0.003 |
| `MAX_APPROACH` / `MIN_APPROACH` | 0.20 / 0.02 m |
| `LATERAL_M` | 0.012 (sideways stop) |
| `CMD_OVER_N` | 8 |
| `TARE_MAX_DRIFT_N` | 2.5 |
| `HOVER_SPEED_DEG` | 20 |
| `HOVER_RISE_STEP` | 0.005 |
| `HOVER_TRACK_DEG` | 5 |

CLI: `--calibrate`, `--max-force`, `--max-press 0.03`, `--here`.

Contact is force-only: if the battery isn't there, it will press the drone to 30 N, which is why `battery_task` asks for `ok` first. Each run logs `press_logs/<time>_<limit|stopped>.csv` with columns `t_s, phase, ref_m, travel_m, commanded_n, force_n, sideways_m`.

### 5.8 `left_hold.py`

| Constant / option | Value |
|---|---|
| `DRONE_WIDTH` | 0.075 (fixed) |
| `EDGE_OFFSET` / `SHORT_EDGE` | 0.0104 / 0.125 (mirrors place) |
| `TILTS_DEG` | (45, 35, 55, 30, 60) toward the robot's left |
| `SEEDS` | 24 random configurations per lean |
| `EMPTY_GRIP` | 0.03 |
| `TRACK_TOL_DEG` | 5 |
| `--from-bay` | 0.03 |
| `--below-tag` | 0.03 |
| `--tilt` | force one lean |
| `--sight-margin` | 0.015 |
| `--backoff` | 0.08 |
| `--via` | 0.08 |
| `--speed` | 15 |
| `--in-speed` | 0.02 |
| `--plan-only` | flag |

Path: joint move to the via point above the pre-grip → straight down → straight in along the hand axis → close → empty check.

Images: `aruco_out/left_hold_plan.jpg`, `left_pregrip.jpg`.

### 5.9 Support scripts

| Script | Purpose |
|---|---|
| `axol_table.py` | hanging rest → table hover; defaults `--table-height 0.74 --shoulder-height 1.307 --thickness 0.04 --table-distance 0.10 --clearance 0.035 --mount standalone`; `--execute`, `--plot` |
| `tuck.py` | rise and move back to the stored tuck (`tuck_pose.json`); `--save`, `--speed 12`, `--open` |
| `find_aruco.py` | tag finder and `Camera` class (used by all scripts); `--live`, `--camera`, `--size`, `--depth-mode` |
| `camera_robot.py` | loads `R`, `T` from `camera_to_robot.json`; `to_robot()` |
| `mount_calib.py` | computes `camera_to_robot.json` from the mount geometry |
| `wrist3_release.py` | disables one WRIST_3 motor to free it from an end stop (`--left`) |
| `battery_planes.py` | fixed-plane battery finder (alternative, not used by the task) |
| `calib_camera.py` | touch calibration (never used) |
| `pick_right.py`, `pick_right_sim.py` | early right-arm lift tests |
| `table_rest.py`, `sim_reach.py`, `sim_wave.py` | early prototypes |

---

## 6. Perception algorithms in detail

### 6.1 Common capture

The ZED X Mini runs at HD1200 with NEURAL depth. 25 warm-up frames are discarded. Then 15 organized XYZ clouds (H×W×3) are taken and a **per-pixel median** is computed over them. Points are moved into the robot frame with `R · p + t`.

### 6.2 Tag position (`find_aruco.stereo_position`)

- The tag polygon is filled (`fillConvexPoly`), and its 3-D position is the median cloud point inside it. No PnP is used: PnP with the 20 mm tag was ~3% (2–3 cm) off in depth.
- Detection runs at full size, then at 2× (corners rescaled `(c+0.5)/2−0.5`), with sub-pixel refinement and `minMarkerPerimeterRate = 0.015`.
- The tag must be seen in ≥ max(5, 15//2) = 7 frames.

### 6.3 Battery without a tag (`find_battery.measure`)

1. Crop to the ROI.
2. **RANSAC table:** at most 60,000 random points (seed 0), 300 tries, planes tilted > 15° rejected, 6 mm inlier band, least-squares refine. Needs ≥ 5,000 points. Prints the table share.
3. Keep points 1.5–10 cm above the table → 4 mm grid → `binary_closing` → 8-connected labels. Blobs with < 150 points are skipped.
4. Per blob: top = 90th-percentile height. Score = ‖(L, W) − (9.85, 6.2)‖ + |top − 4.3| cm. The lowest score wins. "Shape OK" (size within 2 cm, height within 1.5 cm) is required by `battery_task`.
5. **Ray–plane XY** (added after tag 1 was removed):
   - top face = all blob points > 3.5 cm above the table
   - each top-face pixel's ray `d = R K⁻¹ [u v 1]` is intersected with a plane parallel to the table at the median top height
   - SVD on those XY points gives the long axis; the 1st–99th percentiles give the size
6. Returns the centre, the width direction (the grip closes across the 6.2 cm), the top and the **table height under the battery** (for the fixed grasp height).

### 6.4 Battery with tag 1 (`pick_battery.measure`, standalone only)

- Points within 7.5 cm of the tag (horizontally) and within ±8 mm of the tag height; needs ≥ 200.
- PCA on XY → axes; 1–99% extents.
- Falls back to the tag centre if the size is > 2 cm off or the centre is > 1.5 cm from the tag.
- top = median height; grasp = top − 3.04 cm.
- Known weakness: side and edge points pull the median down, so the grip depth changes with orientation.

### 6.5 Drone (`place_battery.measure`)

- tag 2 height = stereo median on the tag
- XY = corner pixel rays intersected with the horizontal plane at that height
- yaw = median of edge angles, folded to ±45° (up to 60 edges)
- slide axis s = (−sin yaw, cos yaw, 0)
- highest point (99.5 percentile, ≥ 300 points) within the footprint
- 1° of yaw error ≈ 1.4 mm at the slide end
- In `battery_task`, the later re-check uses **yaw only** (the left arm is in the cloud then).

---

## 7. Camera calibration procedure

1. **Mount geometry** (`mount_calib.py`):
   - the lower end of the plate is on the torso top (z 0.9211) on the midline, 27 mm behind the front face (x 0.052)
   - the plate rises 10 cm at 44°; the camera's top-back edge is at its upper end
   - roll and yaw are assumed 0
2. **Camera geometry** from the Stereolabs `zedxm` URDF/STL:
   - lens 16 mm above the screw hole, 5 mm behind it, ±25 mm sideways
   - optical rotation (−90, 0, −90) → x right, y down, z forward
3. Run `./mount_calib.py`. It writes `camera_to_robot.json` with `R`, `t`, `right_lens_t`, a `method` note and a `floor` section. Back up the old file first (`camera_to_robot_<date>.json`).
4. **Validate:** run `./find_aruco.py` (overhead). It prints each tag's height above the floor. Tag 1 on the table should read table + tag thickness; it read +1.5 cm (→ the real tilt is likely ~45.5°).
5. **Sensitivity** (at ~0.7 m):

| Error | Effect |
|---|---|
| 1° tilt | ~1 cm height |
| 1° roll | ~7 mm between tags |
| 1° yaw | ~1.2 cm sideways |
| lens depth | 9 mm (SDK vs robot URDF) |
| 1% stereo scale | ~8 mm |

   Relative XY errors (battery vs drone) mostly cancel; absolute heights do not. That is why the grasp now uses the RANSAC table height and the place uses `--table-z`.
6. Older method (Dec 3, `camera_to_robot_2026-12-03.json`): tape measurements + table-plane fit (30.5° tilt) on the old mount.

---

## 8. How to run everything

### 8.1 Bring-up

```bash
# panel/service owns the robot; stop it before running scripts
sudo systemctl stop axol
axol can.setup                       # press Enter at the hub [a]xol prompt
# stop any ZED stream (port 30000) using the overhead camera
cd ~/106A_Cal
./find_aruco.py                      # optional: tags + heights above the floor
```

Hang the arms straight (rest s1..w2 ≈ −9, 0, 0, 18, 0, 0, −9°, within 22°).

```bash
./axol_table.py            # plan only; --plot saves axol_table_plot.png
./axol_table.py --execute  # to the table hover (~12.6 s), exits holding
```

### 8.2 The whole task

```bash
./battery_task_fast2.py --plan-only   # cameras + every plan; nothing moves
./battery_task_fast2.py               # real run; type ok after the place
# conservative alternatives:
./battery_task.py [--plan-only]
./battery_task_fast.py [--plan-only]
```

Things to check in the report: "shape OK" for the battery; tag 2 seen n/15; the left lean and camera clearance; "WHILE the right picks" (fast); the return mode (fast2). Keep the e-stop in reach, especially during the slide, because hand-vs-hand collision checking is off there.

**Do not** pipe a run with prompts through `| grep` or `| tee`: the prompt gets buffered and the script looks frozen. `--plan-only` can be piped.

### 8.3 Step-by-step (debugging)

```bash
./find_battery.py                     # tagless battery finder (camera only)
./find_battery.py --plan-only         # + pick plan
./find_battery.py --pick              # real pick with prompts
./pick_battery.py [--plan-only]       # tag-1 pick (needs tag 1)
./left_hold.py --plan-only            # left grip plan + left_hold_plan.jpg
./left_hold.py                        # go / go / measure / release / done
./place_battery.py --measure-only     # drone only
./place_battery.py                    # prompts at each stage
./press_battery.py --here             # press from the held pose
./press_battery.py --calibrate        # kitchen scale 5/10/15 N (not done yet)
./tuck.py [--open]                    # back to tuck
```

### 8.4 Orientation / depth test (from 7 Dec)

```bash
./pick_battery.py --plan-only 2>&1 | tee depth_aligned_1.txt
cp aruco_out/battery_seen.jpg aruco_out/seen_aligned_1.jpg
# turn the battery 90°, repeat as depth_perp_1.txt
grep -H "tag at\|top face\|grasp point" depth_*.txt
```

### 8.5 Web panel back on

```bash
sudo systemctl start axol      # or restart axol.service
```

From the laptop, accept the cert at `https://192.168.3.72:8001/docs`, then open `https://axol.almond.bot` and connect to host `192.168.3.72`.

---

## 9. Safety, stopping and recovery

| Action | Effect |
|---|---|
| **Ctrl+C** in a script | stops at the next 10 ms command, holds 0.5 s, disconnects; **motors stay powered and holding** ("client disconnected while armed … motors left holding") |
| **E-stop** | cuts power: **the arms drop**. Use for real danger |
| Stopping `axol gravity-comp` | cuts torque (arms fall); support the arms first |
| Only one program at a time | one controller per arm set, and one program per ZED camera |

**Recovery:**
- Arm stuck holding in a bad pose → `./tuck.py`, or gravity-comp and move it by hand.
- `MotorError … WRIST_3 at end stop` → `./wrist3_release.py` (or `--left`), turn the wrist 10–20° off the stop by hand, re-run.
- "No motor responses (adapter RX wedged)" → check power / e-stop, `axol safety.start`, `axol can.setup`.
- Hub firmware 1.00 "too old to update over USB" → hold BOOTSEL, `axol hub.flash` (otherwise harmless).
- Killing a script from another shell: send SIGINT to the **python PID only** (`pgrep -f` also matches the shells).

**Built-in guards:**
- plan-before-move (reach, self/body clearance, joint jumps, table clearance, WRIST_3 margin, camera sight-line clearance for the left arm)
- 5° tracking stop
- empty-gripper checks
- press force limit (≤ 50 N) and 12 mm sideways stop
- `ok` prompt before the press
- 10° drone-turn stop after the left grip

---

## 10. Errors met and how they were fixed

| Symptom | Cause | Fix |
|---|---|---|
| `axol_table` 0.7/0.3 m table unreachable (Nov 21) | wrong reference frame | floor-based inputs, shoulder height |
| Head camera register-write errors | GMSL cable | reseat; camera replaced by the ZED X Mini |
| Tags at 9 px, not detected | too small / far | stereo + 2× upscale + sub-pixel |
| Press limit crept to 37 N | "learn" rule (1.2 × max) | removed click/learn; fixed force limit |
| Rest check 22° fail; SHOULDER_3 360° wrap | arms not hanging straight | rehang; auto wrap fix; per-joint diagnostic |
| "left w0 lacks clearance during Swing back" | start pose | rehang arms straight or slightly back |
| `ImportError: Inf` | system python + user numpy 2.2.6 | /opt/axol python shebang |
| Pick missed 4–5 cm right | camera mount moved (~100 px) | recalibration (Dec 6) |
| `MotorError` WRIST_3 at end stop | IK drove wrist_3 to ±90° | `wrist3_release.py`; planner keeps 15° margin (both flips) |
| `go` prompt invisible | piped through `grep` (buffer) | never pipe interactive runs |
| Place dip check too strict | checked whole path | only within 15 cm of the bay |
| Drone moved on back-out | battery caught | back-out made optional (`--back-out 0`) |
| Slide shaky | bay contact, yaw error, slow-speed friction | 3 → 4.5 cm/s; separate lower speed |
| Press "no contact within 6.1 cm" | path depth reserved for after-contact | whole path used for the contact search |
| "right hand would dip on the way to the table hover" | joint-space move | `hover_path`: straight rise + Cartesian line |
| Shape mismatch 8.4 × 4.0 after tag 1 removed | texture-less top, noisy depth | ray–plane XY projection |
| Grip depth varies with battery orientation | median of side/edge points; arm sag | fixed grasp height from the RANSAC table |
| Tag 2 found 0–4 of 40 | ~35 px tag, 4 px/cell sampling, glare | `perspectiveRemovePixelPerCell = 8`, margin 0.2 → 30/30 |
| left_hold "drone 7.9 cm / 17.8 cm wide" | sticks/arms in the cloud | fixed `DRONE_WIDTH` 7.5 cm, grip on the tag 2 line; `MAX_OPENING` 0.10 |
| left_hold gave up early | only the 8 best poses (all 45°) tried | up to 6 poses per lean, all leans |
| Combined plan: slide blocked by the left hand | right gripper body ~9 cm past the fingertip in the model | `hands_may_touch` (hand–hand only, from the slide on) |
| `together_check` took 70 s | all pairings at every 4th tick | every 8th tick + 1 cm pad (18 s); pad bug fixed in fast2 |
| `RuntimeWarning: All-NaN slice` | pixels empty in all frames | harmless (dropped) |

---

## 11. Backup files index

Each `.bak_<tag>` is the file **before** the named change.

| File | Backups (oldest → newest, approximately) |
|---|---|
| `axol_table.py` | `bak_speed` (before 2× speed) |
| `pick_battery.py` | `bak_wrist3`, `bak_depth` (2.54 → 3.04), `bak_speed` (2×), `bak_transit`, `bak_shift` (grip shift), `bak_depth2` (fixed grasp height) |
| `place_battery.py` | `bak_0.083`, `bak_905`, `bak_slide` (edge offset), `bak_speed`, `bak_tilt` (pitch), `bak_yaw`, `bak_pitch` (→ drop), `bak_drop2`, `bak_drop10`, `bak_slide2` (4.5 cm/s), `bak_carry`, `bak_rotation`, `bak_shift`, `bak_pitch5`, `bak_depth2`, `bak_lower1` (0.0805), `bak_ppc` (tag detector) |
| `press_battery.py` | `bak_approach`, `bak_click`, `bak_hover`, `bak_travel`, `bak_hover2`, `bak_reach`, `bak_30n` |
| `find_battery.py` | `bak_pick`, `bak_roi`, `bak_ray`, `bak_depth2`, `bak_tip2` (0.02 → 0.015) |
| `battery_task.py` | `bak_ok`, `bak_findbat`, `bak_rotation`, `bak_shift`, `bak_pitch5`, `bak_depth2`, `bak_lower1`, `bak_left`, `bak_hands`, `bak_ppc` |
| `left_hold.py` | `bak_open`, `bak_via`, `bak_tag2`, `bak_width`, `bak_ppc` |
| `camera_to_robot.json` | `camera_to_robot_2026-12-03.json` (tape + plane fit), `camera_to_robot_2026-12-06.json` (45°) |

To restore: `cp place_battery.py.bak_lower1 place_battery.py`, or use git (`git log`, `git checkout <commit> -- <file>`).

---

## 12. Press log record

Peak estimated force per logged press (`press_logs/`). "limit" = reached the force limit; "stopped" = stopped before pressing (Ctrl+C or a check).

| Period | Runs | Peak force |
|---|---|---|
| 7 Dec 19:31–19:58 (click era / tests) | 6 | 37.7 (limit), 15.2 (click); 2 stopped mid-press at 32.9 and 33.8 N; 2 stopped before contact |
| 7 Dec 20:05–23:31 (25 N limit) | 21 limit + 2 stopped | 25.1–27.1 N |
| 8 Dec 01:12–03:43 (30 N limit; 02:06 on = fast 2× press, ~half the samples) | 10 limit + 1 stopped | 30.0–33.4 N |

The overshoot is 0–3.4 N above the limit. The force is **uncalibrated** (torque-residual estimate, `"scaled": false`).

---

## 13. Open issues and next steps

1. **Force calibration:** run `./press_battery.py --calibrate` with a kitchen scale (5/10/15 N). Until then, "30 N" is only an estimate.
2. **Camera tilt:** 44° is set, but validation suggests ~45.5° (tag 1 reads +1.5 cm). Measure the plate angle or fit the tilt from the table plane.
3. **Tag 2:** it is printed 20 mm but measures 18.2 mm. A larger (40–50 mm) matte tag would make detection and height solid. The detector fix (ppc 8) is applied only in place / left_hold / battery_task; `find_aruco.py`, `find_battery.py` and `pick_battery.py` still use the old settings.
4. **Drone height:** still the stereo median on tag 2. The proposed, more robust option is RANSAC table + 8.71 cm (not implemented).
5. **Battery height:** the camera reads 4.7–5.1 cm vs the nominal 4.3 cm. Measure with calipers; it affects the find score and the slide height.
6. **Hand-vs-hand collision checking is off** from the slide on in `battery_task*`. Watch the first runs closely.
7. **Standalone `place_battery.py`** still assumes `BOTTOM_BELOW_TIP = HEIGHT − GRIP_DEPTH` (the old tag-based grasp). Only `battery_task*` passes the true value from the fixed-height grasp.
8. **Left-hold reach:** drone positions near forward 0.50 m / left −0.05 m fail to plan ("hand would dip"); 0.40 m has only 1.6 cm camera clearance.
9. **`settings.json` camera serials** (panel) were wrong: overhead should be 59358031, left 307333599, right 307243313.
10. **Git:** `__pycache__` and `aruco_out/*.jpg` are committed. Consider a `.gitignore`. The robot has no push access without a deploy key.
