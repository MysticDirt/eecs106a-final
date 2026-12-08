#!/opt/axol/uv/tools/almond-axol/bin/python
"""Switch off ONE motor: the right arm's WRIST_3 (gripper spin, Damiao CAN ID 7).

Use it when a script refuses to start with "Cannot tell which end stop WRIST_3
was zeroed at": the gripper is parked against its spin stop. Every other motor
keeps holding, so the arm and anything in the gripper stay where they are.
With the fingers pointing down the spin axis is vertical, so the wrist does not
fall; it only becomes free to turn by hand.

    ~/106A_Cal/wrist3_release.py          # read, ask, then switch WRIST_3 off
    ~/106A_Cal/wrist3_release.py --left   # the left arm's WRIST_3 instead

Then turn the gripper 10-20 deg away from its stop (it only turns one way) and
run the next script (tuck.py, place_battery.py ...). Its start-up switches
WRIST_3 back on and attaches to the joints that are still holding.
"""
import argparse
import asyncio
import math
import subprocess
import sys

from almond_axol.motor.bus import CanBus
from almond_axol.motor.motor import make_driver

WRIST_3_ID = 0x07


async def main(side):
    channel = f"can_alm_axol_{side[0]}"
    async with CanBus(channel) as bus:
        m = make_driver(bus, WRIST_3_ID, kt=1.0)
        pos = await m.get_position()
        print(f"{side} WRIST_3 (id 7 on {channel}): motor position {math.degrees(pos):+.2f} deg")
        if input("Hold nothing but the gripper. Type off to switch ONLY this motor off: ").strip() != "off":
            print("Nothing changed.")
            return
        await m.disable()
        print(f"{side} WRIST_3 is off and free to turn. Every other motor is still holding.")
        print("Turn the gripper 10-20 deg away from its stop, then start the next script.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left", action="store_true", help="the left arm instead of the right")
    a = ap.parse_args()
    if subprocess.run(["pgrep", "-f", "axol-rt serve"], capture_output=True).returncode == 0:
        sys.exit("Another program is driving the arms. Stop it first.")
    asyncio.run(main("left" if a.left else "right"))
