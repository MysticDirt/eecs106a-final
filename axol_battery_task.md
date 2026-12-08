# Axol battery task: design decisions, commands and the press algorithm

Work done 24–25 November 2026 on the robot's onboard computer (192.168.3.72). All scripts and their saved files are in `/home/user/106A_Cal/`.

**Status**

| Script | Purpose | Tested on the real robot? |
|---|---|---|
| `find_aruco.py` | Find ArUco tags 1 and 2 | Yes, on the cameras. No tag found yet: too small in the image |
| `pick_right_sim.py` | Preview the pick in a browser | Not applicable (sim only) |
| `pick_right.py` | Pick an object and take it to Pose 2 | A start pose was saved on 25 Nov 00:08, so it got at least as far as planning. The outcome was not recorded |
| `press_battery.py` | Press a battery until it clicks | Yes. Six presses recorded (section 7) |

**Read first**

- The press force is **not calibrated against a scale yet** (`"scaled": false`). Every newton value from a real press is an estimate from motor torque.
- The learned limit is now **37.2 N**, and two of the three presses behind it never detected a click. See section 8.
- The arms have no brakes. Cutting torque makes them fall.

## Contents

1. Background
2. Safety rules for every script
3. ArUco tags
4. Pick: commands and design
5. Press: commands
6. Press: the algorithm
7. What the real presses showed
8. Known problems and next steps
9. Files

---

## 1. Background

### The stack in one paragraph

Python (the Almond Axol SDK) plans motion, computes gravity and streams joint targets. A Rust program, `axol-rt`, owns both CAN buses and runs the 240 Hz motor loop. The arms run **impedance control**: each joint behaves like a spring (`kp`) and damper (`kd`) around its target. Pushing harder therefore means moving a target further from where the joint is.

### Which Python to use

| Script | Interpreter | Why |
|---|---|---|
| `find_aruco.py` | `/opt/axol/uv/tools/almond-axol/bin/python` | It has the ZED library. The checkout's environment does not |
| The others | `/home/user/axol/.venv/bin/python` | The SDK checkout |

The first line of each script selects the right one. Run them directly, not with `uv run`. Never run a bare `uv sync` on this machine.

### Motor angles are not joint angles

`axol motor.info` and the raw telemetry report **motor** angles. The SDK commands **joint** angles (0 = arm hanging). The offset is different for every joint, so raw numbers must be converted. We converted both poses with the SDK's own offset functions.

| Joint (right arm) | Pose 1 motor | Pose 1 joint | Pose 2 motor | Pose 2 joint |
|---|---|---|---|---|
| shoulder_1 | -2.7425 | -1.1717 | -2.8890 | -1.3182 |
| shoulder_2 | 0.6721 | 0.3230 | 0.3194 | -0.0297 |
| shoulder_3 | 4.5710 | 2.2148 | 4.5703 | 2.2141 |
| elbow | 1.8133 | -0.8047 | 1.6764 | -0.9416 |
| wrist_1 | 1.3125 | -1.0437 | 0.8847 | -1.4715 |
| wrist_2 | -0.8619 | 0.7089 | -1.1244 | 0.4464 |
| wrist_3 | -1.0676 | 0.5032 | -0.6846 | 0.8862 |

All values in radians. Fingertip positions (forward, left, up), in metres:

- Pose 1: 0.454, -0.201, 0.312
- Pose 2: 0.450, +0.025, 0.397. It is 8.5 cm higher and 22.7 cm to the left.

The fingers point within about 6° of straight down in both.

### Arm calibration

`tune.factory` has not been run on this robot, so the arms use default gains and fallback friction. The shoulders are RMD-X8-P20-120.

| Right arm joint | kp (Nm/rad) | Friction (Nm) |
|---|---|---|
| shoulder_1 | 250 | 1.30 |
| shoulder_2 | 250 | 1.40 |
| shoulder_3 | 180 | 0.44 |
| elbow | 130 | 0.61 |
| wrist_1 | 180 | 0.52 |
| wrist_2 | 130 | 0.11 |
| wrist_3 | 130 | 0.12 |

---

## 2. Safety rules for every script

- Keep the e-stop in reach. It cuts motor power, so the arms fall.
- **Stopping `axol gravity-comp` also cuts torque.** Lower the arms to rest by hand first.
- Start with both arms **hanging at rest** and both grippers **empty**. Power-up removes torque for about 2.5 s, then closes and opens both grippers.
- Only one program may drive the arms. The scripts refuse to start while another one does.
- **Ctrl+C once** stops and holds. **Ctrl+C again** while it waits exits with the motors still powered. Support the arms before running `axol gravity-comp` to recover.
- `off` is refused unless both hands are within 6 cm of hanging height.
- Only the robot's own body is checked for collisions. The table, drone and laptop are not modelled.

---

## 3. ArUco tags

### Run it

```bash
~/106A_Cal/find_aruco.py                      # all cameras, 5 seconds
~/106A_Cal/find_aruco.py --live               # keep looking, Ctrl+C to stop
~/106A_Cal/find_aruco.py --camera left_arm    # one camera, by name or serial
~/106A_Cal/find_aruco.py --size 0.05          # also print position, for a 5 cm tag
```

It never moves the arms. Annotated pictures go to `~/106A_Cal/aruco_out/`.

### Design decisions

- Dictionary **DICT_4X4_50**, IDs **1 and 2**. Other IDs are ignored.
- The image is enlarged 2 times and small outlines are accepted, because our tags are small.
- It counts how many frames each tag was seen in. One or two sightings may be a misread.
- Position uses the camera's factory lens calibration and the SDK's rectified image (no distortion).
- Position is relative to the **camera**, not the robot.

### Findings

- The drone's tag was about 9 px wide, or 1.5 px per cell: too small to read. Aim for **25 px or more**.
- The overhead camera was later swapped to a **ZED X Mini** (stereo), serial `59358031`. The old one was a ZED X One GS, `304955444`.
- ZED X Mini rectified values at 1920×1200: fx = fy = 741.63, cx = 1015.41, cy = 556.23, about 50 mm between lenses.
- **`find_aruco.py` does not open the new camera.** It only supports mono cameras.
- No camera-to-robot calibration was found.
- `~/teleop.json` and `~/.almond/settings.json` both lack the new serial, and they disagree on overhead and right arm.

---

## 4. Pick: commands and design

### Run it

```bash
~/106A_Cal/pick_right_sim.py              # preview at http://192.168.3.72:8002
~/106A_Cal/pick_right.py --plan-only      # check a path, nothing moves
~/106A_Cal/pick_right.py --allow-empty    # full motion with no object. Do this first
~/106A_Cal/pick_right.py                  # the real pick
```

| Option | Default | Meaning |
|---|---|---|
| `--lift 0.15` | 0.10 m | Lift height, 0.01 to 0.25 |
| `--speed 8` | 12 deg/s | Target peak joint speed, 1 to 30 |
| `--mass 0.3` | 0 kg | Object weight, so the arm sags less |
| `--release` | off | Open the gripper at Pose 2 |
| `--allow-empty` | off | Continue even if nothing was grasped |

### Steps

1. Type `yes`. The arms power up and become weightless.
2. Guide the right hand around the object and press **Enter**. The arm holds and plans.
3. Let go, stand clear, type `go`.
4. It closes the gripper, lifts straight up, moves to Pose 2 and holds.
5. Type `open` to release the object, or support the arms and type `free`.
6. When weightless, lower the arms and type `off`.

### Design decisions

| Decision | Reason |
|---|---|
| Start from any free-driven pose | You asked to drop the Pose 1 check. Pose 1 is only the sim's fallback |
| Stay gripped at Pose 2 | Nothing drops by surprise. `--release` changes this |
| Lift 10 cm | You gave no distance. Higher than Pose 2, so the hand clears things on the way |
| Lift in a straight line, hand angle fixed | Pulls the object straight out |
| Then a joint-space move to Pose 2 | Kept clear of the body and left arm by the SDK planner |
| Plan everything before moving | A bad start is refused while the arm is still |
| Same planner for sim and robot | The preview shows the planned path. Each start is saved in `~/106A_Cal/pick_start.json` |
| Hold power at the end, then go weightless | The object and arm never fall on exit |

### Checks

- Refused: path out of reach, a joint jump, too close to the body, left arm in the way, or the hand dipping more than 2 cm below the lower of the lift top and Pose 2.
- While moving: stops if a joint is more than **5°** off target or the core stops tracking.
- After closing: stops if the gripper closed past **3%** open (nothing grasped).

---

## 5. Press: commands

### Run in this order

```bash
~/106A_Cal/press_battery.py --calibrate   # 1. correct the force using a kitchen scale
~/106A_Cal/press_battery.py --learn       # 2. find the force that seats the battery
~/106A_Cal/press_battery.py               # 3. normal use
```

### Steps in every mode

| You do | The robot does | Right gripper |
|---|---|---|
| Type `yes` | Powers up | Closes and opens |
| Guide the fingertips 2 to 4 cm above the target, pointing down | Weightless | Open |
| Press Enter | Holds, checks the path down | Open |
| Let go, type `go` | Closes, goes down, presses, unloads, lifts | **Closes by itself** |
| Support the arms, type `free` | Weightless | Closed |
| Type `again` | Ready for another press | Reopens |
| Lower the arms, type `off` | Torque off | No torque |

Aim the point **midway between the fingers**. That is where the closed tips meet. The drone must be supported so it cannot slide.

### `--calibrate`

- Put a kitchen scale (2.5 kg or more) at about the battery's height and zero it.
- The arm presses to about **5, 10 and 15 N** and keeps pressing while it waits. Type each reading in **grams**, or `skip`.
- It needs at least two readings. It fits one factor: `true force = factor × estimate`.
- Factors outside 0.4 to 2.5 are rejected.
- It **erases earlier `--learn` results**, because they used the old factor.

### `--learn`

- First limit: **15 N** (or 1.2 times the highest learned peak, if larger).
- After each press it asks if the battery is seated.
  - `y` saves that press's **peak force**, even if no click was detected.
  - `n` after reaching the limit offers **5 N more** for the next press. This lasts until you type `off`.
  - `n` after a detected click saves nothing.

### Normal

- Limit = **1.2 × the highest learned peak**, never above 50 N.
- A click only counts above **half the average learned peak**.
- `NO CLICK seen` means treat the battery as not seated.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--max-force 25` | learned | Force limit in N, 5 to 50. Replaces the learned limit. Not used by `--calibrate` |
| `--max-press 0.010` | 0.015 m | Travel limit after contact, 0.002 to 0.03 |
| `--click-mm 0.6` | 0.6 mm | Downward jump that counts as a click |
| `--click-drop 0.6` | 0.6 N | Force drop that counts as a click |
| `--min-click 12` | half the average (6 N before learning) | Ignore clicks below this force |

---

## 6. Press: the algorithm

The loop asks for 100 updates per second. On the robot it ran at about **81 per second** (section 7). Times and rates below are the design values. The real ones are about 20% slower.

### 6.1 Why not just command the hand down?

The arm is soft. At the pick poses, pushing 1 N straight down bends shoulder_1 enough to move the hand about **0.8 mm vertically and 1.0 mm sideways**. A simple downward command would slide the fingers across the battery.

So the press does not push by position. It holds a reference pose at the hand's current depth and adds a small joint offset whose spring torques produce a **purely vertical** force.

### 6.2 Plan the way down

On Enter, the path straight down is solved every 2 mm for **6.5 cm**: 4.5 cm approach, 1.5 cm press and 0.5 cm spare. The hand angle stays fixed. The start is refused if:

- the fingers are more than **25°** from straight down,
- any point is out of reach (more than 1 mm or 2° error),
- the arm would come too close to the body, or
- a joint would jump more than 0.05 rad between points.

Near the edge of reach, about 8 cm below the pick pose, the arm is almost straight. That is why the depth is limited.

### 6.3 Estimating the force

There is no force sensor. The estimate uses the torque each motor reports:

1. **Residual:** `r = measured torque − gravity model`, for 7 joints.
2. **Smooth:** low-pass filter (`0.4` new, `0.6` old), about 8 Hz.
3. **Subtract the zero** `r0` from 6.4. It contains friction and gravity-model error.
4. **Convert to force.** A force `f` on the fingertips appears in the joints as `r − r0 = −Jᵀ f`, where `J` is the fingertip position Jacobian.
5. **Solve for all three directions** by weighted least squares, then keep the vertical part. Solving only for vertical would read sideways contact as vertical force.
6. **Weights** are `1 / friction` for each joint, so low-friction joints count more.
7. **Multiply by the scale factor** from `--calibrate` (1.0 until then).

Positive means the battery pushes up on the hand.

### 6.4 Phase 1: close

The gripper closes over 1.5 s, then waits 0.7 s. The script does not check that it closed fully.

### 6.5 Phase 2: approach and zero

- Moves down at **5 mm/s**.
- Between **6 and 12 mm** of commanded travel it records the residuals in free air. Their mean becomes `r0`. The arm's sag and sideways offset are averaged too.
- Moving at the same speed and direction matters, because friction depends on direction.
- It aborts if, during zeroing,
  - the force changes by more than **2.5 N** from the first third to the last third, or
  - the force jumps more than **8 N**.

  Either usually means it started too close.
- **Contact** is an estimate above **3 N** for **6 updates in a row**.
- It aborts if there is no contact within **4.5 cm**.

### 6.6 Phase 3: push

At contact, the depth is stored and the commanded push starts at the estimated force. Every update:

1. **Ramp:** the commanded push `F` grows by **4 N per second**.
2. **Follow:** the reference depth moves down to the measured depth, at most **3 mm/s**, and never up. A fast click therefore outruns it, and the force drops.
3. **Offset:** for each joint, `Δq = −F × Jz / kp`, where `Jz` is the vertical row of `J`. The spring torque `kp × Δq` then equals the torque of a vertical push of `F`.
4. **Send** `reference pose + Δq`.
5. **Measure** depth and force, then check for a click and the limits.

The left arm holds still throughout.

### 6.7 What counts as a click

All three must be true within the last **12 updates** (0.12 s by design, about 0.15 s measured):

| Condition | Value |
|---|---|
| The hand moved down from its highest point in the window | at least **0.6 mm** |
| The force fell from its highest value in the window | at least **0.6 N**, or **3 × the free-air noise** if larger |
| The highest force in the window | at least the minimum click force (below) |

Minimum click force:

- Before learning: **6 N**
- After learning: **half the average** of the learned peaks
- Or `--min-click`

Why these conditions:

- When the latch gives way, the battery drops suddenly. The hand drops with it and the spring force relaxes.
- The **jump is the main signal**. The arm is so soft that a 1 to 2 mm click only costs 1 to 3 N, so the force drop only confirms it.
- Travel is measured from the highest hand position in the window, not from the force peak. The filtered force lags the jump by a couple of updates.
- The minimum force rejects the battery sliding down its rails before the latch.

### 6.8 When it stops pushing

| Trigger | Value | What happens |
|---|---|---|
| **Click** | section 6.7 | Unloads in 0.3 s, lifts |
| **Estimated force** | the limit | Holds up to 0.5 s in case it is still creeping in (a click still counts), then unloads and lifts |
| **Commanded push** | limit + **8 N** | Same as above. Covers friction hiding the real force |
| **Travel after contact** | **15 mm** | Stops, holds the measured pose, waits for you |
| **Sideways slide** | **12 mm** | Same |
| **Overshoot** | limit + **6 N** estimated | Same |
| **Core fault or limp, or bad feedback** | any | Stops |
| **Ctrl+C** | | Unloads, holds |

"Holds the measured pose" removes the push, because the target no longer leads the arm.

After a click, the script can only react after the jump. In simulation the force after the click stayed below the click force in every case.

**Backup limit in the realtime core.** Each joint's spring torque is capped at 240 Hz, even if Python hangs:

`cap = largest |Jz| on the path × (limit + 8 N) / scale + 1.5 × friction + 1 Nm`

For a 30 N limit, shoulder_1 is capped at about 20 to 21 Nm. The added friction and 1 Nm mean this is a coarse backup, above the normal limit.

### 6.9 Phase 4: unload and lift

- The push ramps to zero in **0.3 s**.
- The hand rises along the same path at **10 mm/s** to the start, then holds.

### 6.10 All constants

| Name in the script | Value |
|---|---|
| `SPEED` | 5 mm/s |
| `TARE_FROM`, `TARE_TO` | 6 mm, 12 mm |
| `TARE_MAX_DRIFT_N` | 2.5 N |
| `CONTACT_N`, `CONTACT_TICKS` | 3 N, 6 updates |
| `RAMP_N_S` | 4 N/s |
| `FOLLOW_SPEED` | 3 mm/s |
| `MAX_APPROACH` | 45 mm |
| `RUN_PAST` | 5 mm |
| `LATERAL_M` | 12 mm |
| `CMD_OVER_N` | 8 N |
| `LEARN_START_N`, `LEARN_STEP_N` | 15 N, 5 N |
| `LIMIT_MARGIN` | 1.2 |
| `HARD_MAX_N` | 50 N |

### 6.11 Simulation results

The simulator used the arm's real geometry and gains with a simple contact model. It did not model stick-slip friction.

| Test | Result |
|---|---|
| 30 clicks, 0.8 to 3 mm and 10 to 28 N | All detected |
| 10 presses with no click, 30 N limit | No false clicks, true peak about 30 N |
| Started too close | Refused, after pushing to about 13 N |
| Hand breaks through and slides | Stopped by the sideways limit (at 17 mm) |
| Torque estimate wrong by ±20 to 25% | `--calibrate` recovered the factor |

---

## 7. What the real presses showed

Six presses, 25 November 00:42 to 00:51. Force is **uncalibrated**. Depth is from contact to the end of the push. "Other jumps" are downward movements of 0.6 mm or more with a force drop of at least 0.6 N that did not stop the press, with the force at that moment.

| Time | Ended by | Peak force | Depth | Max sideways | Other jumps |
|---|---|---|---|---|---|
| 00:42 | Force limit | 16.0 N | 6.6 mm | 2.8 mm | 1.31 mm at 8 N |
| 00:44 | Force limit | 20.7 N | 8.3 mm | 3.3 mm | 1.70 mm at 11 N, 0.67 mm at 3 N |
| 00:45 | Force limit | 25.7 N | 11.1 mm | 4.6 mm | 1.70 mm at 12 N, 1.05 mm at 19 N |
| 00:46 | **Click** (1.14 mm, 2.7 N drop) | 20.7 N | 7.8 mm | 3.6 mm | none |
| 00:50 | Stopped, at 15.1 mm, so most likely the travel limit | 21.1 N | 15.1 mm | 9.0 mm | 3.34 mm at 5 N, 2.27 mm at 5 N |
| 00:51 | Force limit | 31.0 N | 10.7 mm | 2.7 mm | 1.32 mm at 25 N, 1.02 mm at 11 N |

Saved as seated: **25.71, 20.69 and 30.96 N**. They match the 00:45, 00:46 and 00:51 presses.

### What this tells us

- **Only one of the three seated presses detected a click.** The 00:45 and 00:51 presses ran to their limits. Their saved peaks are largely the limits themselves, not the click force.
- **The click may have been missed.** In 00:51 the 1.32 mm jump near 25 N dropped the force 0.97 N. In 00:45 the 1.05 mm jump near 19 N dropped it 1.70 N. Both pass the 0.6 mm and 0.6 N tests. The likely reason they were rejected is the `3 × noise` rule, since real noise is higher than simulated. The recordings don't store the noise value or your seated answers, so this is not confirmed.
- **Jumps also happen at low force** (3 to 12 N). They could be rails, stick-slip friction or the latch. The data alone can't say which.
- **Force error is several newtons.** In free air after zeroing, the estimate averaged +0.5 to +1.8 N with a spread of about 0.8 to 1.3 N, and reached 3.6 N. That is above the 3 N contact level (it must last 6 updates), so contact may be detected early. While lifting, with friction reversed, it read -3 to -7 N.
- **The loop ran at about 81 updates per second, not 100.** The real ramp was about 3.2 N/s and the approach about 4 mm/s.

---

## 8. Known problems and next steps

1. **Run `--calibrate`** before trusting any newton value. It also clears the learned peaks, which need redoing anyway.
2. **The limit can climb by itself.** The limit is 1.2 times the highest saved peak. A press that ends at the limit and is marked seated saves about that limit, so the next limit is 1.2 times higher. It is now 1.2 × 30.96 = **37.2 N**. Fix: save only the force at the click, and don't raise the limit from presses with no detected click.
3. **Until then, set the limit yourself**, for example `~/106A_Cal/press_battery.py --max-force 25`. The one detected click was at about 20.7 N (estimated).
4. **Retune the click rule on real data.** Replace the `3 × noise` rule, and record the noise and your seated answer with each press. Note by ear when the click happens.
5. **Fix the loop rate** so the timing matches the design.
6. **Consider running `tune.factory`** (about 1.5 h, moves the arms) for measured friction. It should improve the force estimate, but it also changes the gains, so recalibrate afterward.
7. **ArUco:** add ZED X Mini support, use bigger tags, and do a camera-to-robot calibration before using tags to guide the arm.
8. **Camera serials:** update `teleop.json` and the panel settings.

---

## 9. Files

| Path | Contents |
|---|---|
| `~/106A_Cal/find_aruco.py` | Tag finder |
| `~/106A_Cal/aruco_out/` | Annotated pictures |
| `~/106A_Cal/pick_right.py`, `~/106A_Cal/pick_right_sim.py` | Pick and its preview |
| `~/106A_Cal/pick_start.json` | Last free-driven pick start |
| `~/106A_Cal/press_battery.py` | Press |
| `~/106A_Cal/press_calibration.json` | Force factor and learned peaks. Delete it to start over |
| `~/106A_Cal/press_logs/*.csv` | One recording per press that got past `go` |

Columns in a press recording: time (s), phase, reference depth (m), measured depth (m), commanded push (N, before the scale factor), estimated force (N), sideways movement (m). The phases are `close`, `approach`, `press` or `calibrate`, `unload` and `lift`.
