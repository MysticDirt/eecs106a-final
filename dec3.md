# Axol battery task: session notes, 3 December 2026

Notes from the 3 December session, the evening of 3–4 Dec. They are written so another person, or their Claude, can pick up the work. The background from 24–25 Nov is in `axol_battery_task.md` in this folder: the safety rules, the press algorithm and the earlier press results. Read that file first.

Everything runs on the robot's onboard computer (Jetson, user `user`). All scripts are in `/home/user/106A_Cal/`. They use the installed SDK Python, `/opt/axol/uv/tools/almond-axol/bin/python`, except `press_battery.py`, which uses `~/axol/.venv`.

## Goal

The **right arm** picks up the battery pack (ArUco tag 1), slides it into the drone's bay (the drone has tag 2), releases it and presses it home. The overhead camera guides every step.

## Where it stands

| Step | Script | Result on the real robot |
|---|---|---|
| Find tags (stereo depth) | `find_aruco.py` | **Works.** Both tags are found with about 1 mm frame-to-frame spread |
| Table hover | `axol_table.py --execute` | **Works**, as long as the arms start hanging at rest |
| Camera → robot frame | `camera_robot.py` + `camera_to_robot.json` | **Works.** Tag size checks agree to within about 1 mm |
| Pick battery | `pick_battery.py` | **Worked.** The battery was lifted 10 cm |
| Slide into the bay | `place_battery.py` | **Slide ran twice. Release was never tested** (aborted both times) |
| Press home | `press_battery.py --here` | **Never run.** `--here` is new and untested |
| Recovery to tuck | `tuck.py` | **Worked.** It lifted the battery out of the bay and went to tuck |

When the session ended, both arms were in `axol gravity-comp` at the tuck pose, with **the battery still held in the right gripper**.

## Physical setup and measurements

- **Overhead camera:** now a **ZED X Mini, serial 59358031**. This is a stereo camera. `~/teleop.json` still lists the old serial **304955444**; I left it alone. `find_aruco.py` treats the only stereo camera as `overhead` whatever that file says. The wrist cameras are 307243313 (right arm) and 307333599 (left arm).
- **ArUco tags:** DICT_4X4_50. **20 mm** edge, not 20 cm; stereo depth measured them at 1.8–1.9 cm. ID 1 is on the battery and ID 2 is on the drone.
- **Table:** 0.64 m above the floor. **Shoulders:** 1.24 m above the floor. **Table edge:** 0.10 m forward of the shoulders. These are now the defaults in `axol_table.py`.
- **Battery pack:** 9.85 cm long × 6.2 cm wide × 4.3 cm high.
- **Camera mount** (your tape measurements; "back" and "front" are the camera's bottom edges):
  - centred on top of the robot
  - back edge 2 in above the robot's top
  - front edge 1.5 in above the robot's top
  - back edge 3/8 in from the robot's front edge
  - so it's tilted about **30° down**; the URDF says 60°, so it was probably re-angled
- **Bay:**
  - Two instructions were given:
    - First: "the bay is 1 inch to the right (robot's left) of the tag centre"
    - Later, and this is what the script uses: **the battery's leading edge, the end facing the drone, ends 1 inch to the robot's right of tag 2** (`--edge-offset`)
  - The battery slides in across the drone's body toward the **robot's left**.
  - It must stay parallel to the bay, with its bottom **8.3 cm above the table** while sliding (the allowed window is 7.3–8.3 cm). That is below tag 2, which sits about 10.7 cm above the table.

## Run order

```bash
axol can.setup                                  # bring up the CAN bus if needed
~/106A_Cal/find_aruco.py                        # check that both tags are seen (cameras only)
# arms hanging at rest (use `axol gravity-comp` to lower them by hand, then stop it)
python3 ~/106A_Cal/axol_table.py --execute      # move to the table hover (= tuck pose)
~/106A_Cal/pick_battery.py                      # go → 10 cm above the battery; go → grasp and lift; done
~/106A_Cal/place_battery.py                     # go → move aside and measure the drone; go → carry and slide; go → release
~/106A_Cal/press_battery.py --here              # press from where the hand already is
~/106A_Cal/tuck.py                              # recovery: back to tuck, keeps any gripped battery (--open to release)
```

- Every motion script has a `--plan-only` option, or plans offline by default, and waits for `go` before moving.
- Scripts **attach to arms that are already holding without resetting them**, so you can chain them without dropping anything.
- Only one program can drive the arms at a time. Stop `gravity-comp`, teleop and `axol serve` sessions first. The scripts refuse to start if `axol-rt serve` is already running.
- **No brakes:** stopping gravity comp cuts torque. Lower the arms by hand first.

## What changed on 3 Dec

1. **`find_aruco.py`:** detects stereo cameras (it reads the left lens) and adds stereo-depth tag positions (median over the tag face across frames). The first run with the NEURAL depth mode takes several minutes while the ZED SDK optimizes the model; later runs start quickly.
2. **`axol_table.py`:** new defaults from the measurements above. It refuses `--execute` unless every joint is within 22° of the hanging rest pose.
3. **`calib_camera.py` (new, not used):** a touch calibration for the camera. We used the tape measurements instead.
4. **`camera_robot.py` / `camera_to_robot.json` (new):** `to_robot([x,y,z])` maps a point from the overhead left-lens frame to the arm kinematics frame (forward, left, up). Built from the mount measurements, the URDF and the ZED X Mini's dimensions. A table-plane fit agreed with the height to 9 mm.
5. **`pick_battery.py` (new):** finds tag 1 and the battery's top face with stereo. It grasps across the 6.2 cm width, 1 inch below the top, with the fingers closing about 1.3 cm above the table. It stops 10 cm above the battery for a picture check (`aruco_out/pregrasp.jpg`).
6. **`place_battery.py` (new):**
   - First it lifts the battery 8 cm and moves it 20 cm to the robot's right, because the arm otherwise hides tag 2.
   - It measures the drone's position and yaw from tag 2's edges (about −11° on one run, −5.5° on the next).
   - It squares the battery to the drone and carries it 3 cm above the drone's highest point.
   - It lowers the battery to `--bottom-above-table` (8.3 cm) and slides it toward the robot's left at about 2 cm/s.
   - It stops for a picture (`aruco_out/preplace.jpg`); on `go` it releases and lifts 5 cm.
7. **`press_battery.py --here` (new option):** plans the press from the hand's current pose instead of asking you to guide it. If that isn't possible, it falls back to guiding by hand.
8. **`tuck.py` + `tuck_pose.json` (new):** the tuck pose is `axol_table.py`'s hover (hands 0.16 m forward, ±0.24 m to the side, 0.44 m up). Each hand rises straight up, then moves in a straight line to tuck; the whole move takes about 3 minutes at 12°/s. It refuses any path where a hand dips more than 2 cm.

## Lessons from the real runs

- **The drone moves.** Backing the battery out of the bay dragged the drone 4.4 cm and turned it about 5°. The bay grips the battery's sides more tightly than the plan assumes. **Clamp or support the drone** before sliding or pressing (the press notes already require this).
- **The release has never been run.** Both slides were aborted at the release prompt: the first at 7.8 cm, before the height was changed to 8.3 cm, and the second because of the drone movement. Next, test the release, then `press_battery.py --here`.
- **The arm's shadow and occlusion:** the right arm hides tag 2 when it's near the drone. That's why `place_battery.py` moves aside before measuring.
- **Script output:** don't pipe a script's output through a buffering filter (`| grep`, `| head`). The interactive `go` prompt gets stuck in the buffer and the script looks frozen.
- **Startup warnings that are harmless:**
  - "hub firmware update skipped: sudo: a password is required"
  - "right SHOULDER_3 reads 360° off its zero" (an encoder wrap after a power cycle; it's corrected automatically)
- **Tag 1 detection:** tag 1 was missed until it was physically fixed (flattened or reprinted). If it disappears, check the tag before the code.

## Open items

- [ ] Test the release, then `press_battery.py --here`, end to end.
- [ ] Hold the drone in place.
- [ ] Update `~/teleop.json` with the overhead serial 59358031.
- [ ] The originals of `axol_table.py` and `press_battery.py` were backed up only in a temp folder that a reboot clears, so treat them as gone.
- [ ] Press force is still not calibrated against a scale (see `axol_battery_task.md`, section 8).
