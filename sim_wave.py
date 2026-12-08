"""Move Axol's arms in the browser simulation. Nothing real moves.

Run from ~/axol on the robot:
    uv run python ~/106A_Cal/sim_wave.py
Then open http://192.168.3.72:8002 on your laptop.
"""

import asyncio
import math

import numpy as np

from almond_axol.robot import Sim

# Joint order: SHOULDER_1, SHOULDER_2, SHOULDER_3, ELBOW, WRIST_1, WRIST_2, WRIST_3, GRIPPER
SHOULDER_1, SHOULDER_2, ELBOW, WRIST_3, GRIPPER = 0, 1, 3, 6, 7

DURATION_S = 30.0
RATE_HZ = 50.0


async def main() -> None:
    async with Sim() as sim:
        print("Viewer: http://192.168.3.72:8002  (Ctrl+C to stop)")
        await asyncio.sleep(3.0)  # give the viewer time to come up

        t0 = asyncio.get_running_loop().time()
        while (t := asyncio.get_running_loop().time() - t0) < DURATION_S:
            s = math.sin(2 * math.pi * 0.25 * t)  # one cycle every 4 s

            left = np.zeros(8, dtype=np.float32)
            left[SHOULDER_1] = 0.4 * s
            left[ELBOW] = 0.6 + 0.4 * s
            left[WRIST_3] = 0.8 * s
            left[GRIPPER] = 0.5 + 0.5 * s  # 0 = closed, 1 = open

            right = left.copy()
            right[SHOULDER_1] = -left[SHOULDER_1]  # mirror the left arm

            await sim.motion_control(left=left, right=right)
            await asyncio.sleep(1.0 / RATE_HZ)

        print("Done.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
