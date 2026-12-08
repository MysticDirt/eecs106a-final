"""Raise Axol's left arm straight out in front, elbow bent 30 degrees. Sim only.

Run from ~/axol on the robot:
    uv run python ~/106A_Cal/sim_reach.py
Then open http://192.168.3.72:8002 on your laptop. Ctrl+C to stop.

The arm moves out over 3 s, holds 3 s, returns to rest over 3 s, and repeats.
The right arm stays at rest.
"""

import asyncio
import math

import numpy as np

from almond_axol.robot import Sim

# Joint order: SHOULDER_1, SHOULDER_2, SHOULDER_3, ELBOW, WRIST_1, WRIST_2, WRIST_3, GRIPPER
SHOULDER_1 = 0  # shoulder pitch: positive swings the arm forward
ELBOW = 3  # positive bends the forearm forward/up

REST = np.zeros(8, dtype=np.float32)
REACH = REST.copy()
REACH[SHOULDER_1] = math.radians(90)  # upper arm level, pointing forward
REACH[ELBOW] = math.radians(30)  # forearm bent up 30 degrees

MOVE_S = 3.0
HOLD_S = 3.0
RATE_HZ = 50.0


async def move(sim: Sim, start: np.ndarray, end: np.ndarray, seconds: float) -> None:
    steps = int(seconds * RATE_HZ)
    for i in range(1, steps + 1):
        a = 0.5 - 0.5 * math.cos(math.pi * i / steps)  # smooth start and stop
        await sim.motion_control(left=start + a * (end - start), right=REST)
        await asyncio.sleep(1.0 / RATE_HZ)


async def main() -> None:
    async with Sim() as sim:
        print("Viewer: http://192.168.3.72:8002  (Ctrl+C to stop)")
        await sim.motion_control(left=REST, right=REST)
        await asyncio.sleep(3.0)  # give the viewer time to come up

        while True:
            await move(sim, REST, REACH, MOVE_S)
            await asyncio.sleep(HOLD_S)
            await move(sim, REACH, REST, MOVE_S)
            await asyncio.sleep(1.0)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
