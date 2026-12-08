#!/home/user/axol/.venv/bin/python
"""Browser preview of pick_right.py. Nothing real moves.

    ~/106A_Cal/pick_right_sim.py              # then open http://192.168.3.72:8002
    ~/106A_Cal/pick_right_sim.py --lift 0.15

Plays the pick from the last pose you free-drove to in pick_right.py (or a
built-in example before the first time). Repeats until Ctrl+C. The fingers don't move in the viewer: the gripper state
is shown as text at the top right.
"""

import asyncio
import signal

from almond_axol.robot import Sim
from pick_right import PlanError, Planner, Runner, Stopped, arguments, parse, saved_start
import numpy as np


async def main(a):
    planner = Planner()
    left, start = saved_start()
    try:
        phases = planner.plan(left, start, a.lift, a.speed)
    except PlanError as e:
        raise SystemExit(f"No safe plan: {e}")
    planner.describe(left, start, phases)
    async with Sim() as sim:
        runner = Runner(sim, np.append(left, 0.0), real=False)
        loop = asyncio.get_running_loop()
        for s in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(s, runner.stop.set)
        await sim.motion_control(left=np.append(left, 0.0), right=np.append(start, 1.0))
        await asyncio.sleep(3)
        label, shown = sim._server.gui.add_markdown("Gripper: OPEN"), [None]

        def show(g):
            text = "Gripper: " + ("CLOSED" if g < 0.02 else "OPEN" if g > 0.98 else "closing")
            if text != shown[0]:
                shown[0] = label.content = text

        runner.on_grip = show
        print("Viewer: http://192.168.3.72:8002  (Ctrl+C to stop)", flush=True)
        try:
            while True:
                await runner.run(start, phases)
                await runner.hold(3)
                if a.once:
                    break
                print("Restarting from the start", flush=True)
        except Stopped:
            print("Stopped.")


if __name__ == "__main__":
    ap = arguments(__doc__)
    ap.add_argument("--once", action="store_true", help="play once and exit")
    asyncio.run(main(parse(ap)))
