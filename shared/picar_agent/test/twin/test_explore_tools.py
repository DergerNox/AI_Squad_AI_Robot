"""explore on the twin from different starting places, with colour-based vision.

    python3 test/twin/test_explore_tools.py <agent folder> [stops]
    EXPLORE_STARTS=1,4 python3 ...   only those starts
    EXPLORE_VISION=real python3 ...   the real model (as .env says) answers the picture questions

For each start: what explore did (drove on, turned, reversed), the time, the report it wrote, and
from Gazebo (for judging only: the tools never see it) the car's real path, how close its body
came to the walls and the objects, and how far it got from the start. A clearance of 0 means it
touched something. Reports go where PICAR_REPORTS says (the agent's default: ~/picar_reports).
"""
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

D = os.path.abspath(sys.argv[1])
sys.path.insert(0, D)
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
os.chdir(D)
import rclpy  # noqa: E402
from rai.communication.ros2 import ROS2Connector  # noqa: E402

import picar_tools as pt  # noqa: E402
from color_vision import ColourVision  # noqa: E402

STOPS = int(sys.argv[2]) if len(sys.argv) > 2 else 6
STARTS = [((0.0, 0.0, 0), "middle, facing the red box"),
          ((-0.8, -0.8, 45), "corner, facing the room"),
          ((1.1, 1.1, 90), "corner, facing a wall"),
          ((-1.1, 0.3, 180), "close to a wall"),
          ((0.2, -0.5, -60), "near the yellow box")]
WALL = 1.475                       # the walls' inner faces (centred at +-1.5 m, 5 cm thick)
# The car around its rear axle (the model's origin): the chassis -0.0375..0.1825 m; the wheels stick out
# sideways to +-0.0805 m (centres 0.135 m apart, 0.026 m wide), so the whole length counts that wide
REAR, FRONT, HALF_WIDTH = -0.0375, 0.1825, 0.0805


def gz(*args):
    return subprocess.run(["gz", *args], capture_output=True, text=True, timeout=15).stdout


NUMBER = r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?"


def pose(tries=5):
    """The car's true x, y and heading from Gazebo; gz sometimes answers with nothing: ask again."""
    for _ in range(tries):
        numbers = re.findall(NUMBER, gz("model", "-m", "picar", "-p").split("Pose")[-1])
        if len(numbers) >= 6:
            x, y, _, _, _, yaw = (float(v) for v in numbers[:6])
            return x, y, yaw
        time.sleep(0.2)
    raise ValueError("gz did not say where the car is")


def place(x, y, yaw_deg):
    """Puts the car there, 2 cm up so it drops onto the floor: once, placed at floor level after a run
    that ended near a wall, it did not move at all (2026-11-28)."""
    yaw = math.radians(yaw_deg)
    gz("service", "-s", "/world/picar_room/set_pose", "--reqtype", "gz.msgs.Pose", "--reptype",
       "gz.msgs.Boolean", "--timeout", "3000",
       "--req", f'name: "picar", position: {{x: {x}, y: {y}, z: 0.02}}, '
                f'orientation: {{z: {math.sin(yaw / 2):.6f}, w: {math.cos(yaw / 2):.6f}}}')
    time.sleep(2.0)


def outline(x, y, yaw, step=0.02):
    """Points along the car body's edge."""
    c, s = math.cos(yaw), math.sin(yaw)
    points = []
    for along in [REAR + i * step for i in range(int((FRONT - REAR) / step) + 1)] + [FRONT]:
        for side in (-HALF_WIDTH, HALF_WIDTH):
            points.append((x + along * c - side * s, y + along * s + side * c))
    for i in range(int(2 * HALF_WIDTH / step) + 1):
        side = -HALF_WIDTH + i * step
        for along in (REAR, FRONT):
            points.append((x + along * c - side * s, y + along * s + side * c))
    return points


def box_distance(px, py, cx, cy, half_x, half_y, turn=0.0):
    """From a point to a box's surface (0 inside)."""
    c, s = math.cos(-turn), math.sin(-turn)
    lx, ly = (px - cx) * c - (py - cy) * s, (px - cx) * s + (py - cy) * c
    dx, dy = max(abs(lx) - half_x, 0.0), max(abs(ly) - half_y, 0.0)
    return math.hypot(dx, dy)


OBSTACLES = {
    "walls": lambda px, py: max(0.0, WALL - max(abs(px), abs(py))),
    "red box": lambda px, py: box_distance(px, py, 1.0, 0.0, 0.1, 0.1),
    "blue cylinder": lambda px, py: max(0.0, math.hypot(px + 0.6, py - 0.8) - 0.1),
    "yellow box": lambda px, py: box_distance(px, py, 0.4, -0.9, 0.075, 0.15, 0.4),
}


class Watch(threading.Thread):
    """The car's real pose while explore runs, from Gazebo's pose stream (~50 a second; `gz model -p`
    takes ~2 s a call, too slow: a close pass could fall between two samples)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.poses = []
        self.stream = subprocess.Popen(["gz", "topic", "-e", "-t", "/world/picar_room/pose/info"],
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    def run(self):
        picar, values = False, {}
        for line in self.stream.stdout:
            line = line.strip()
            if line.startswith("name:"):
                picar, values = line == 'name: "picar"', {}
            elif picar and line[:2] in ("x:", "y:", "z:", "w:"):
                key = line[0] + str(sum(1 for k in values if k[0] == line[0]))   # x0 position, x1 orientation
                values[key] = float(line.split(":", 1)[1])
                if "w0" in values:   # position x y z, then orientation x y z w
                    yaw = 2 * math.atan2(values["z1"], values["w0"])
                    self.poses.append((values["x0"], values["y0"], yaw))
                    picar, values = False, {}

    def stop(self):
        self.stream.terminate()
        self.join(timeout=5)


def main():
    rclpy.init()
    connector = ROS2Connector()
    if os.environ.get("EXPLORE_VISION") == "real":
        from dotenv import load_dotenv
        from llm import VISION_TEMPERATURE, make_llm
        load_dotenv(os.path.join(D, ".env"))
        model, description = make_llm(temperature=VISION_TEMPERATURE)
        print(f"real model: {description}")

        class Counted:   # counts the questions, as ColourVision does
            calls = 0

            def invoke(self, *args, **kwargs):
                Counted.calls += 1
                return model.invoke(*args, **kwargs)
        vision = Counted()
    else:
        vision = ColourVision()
    memory = os.path.join(tempfile.mkdtemp(), "memory.json")
    tools, new_task, _ = pt.make_picar_tools(connector, vision, memory_file=memory)
    explore = next(t for t in tools if t.name == "explore")
    only = os.environ.get("EXPLORE_STARTS")   # e.g. "1,4": only those starts (counted from 1)
    starts = [STARTS[int(i) - 1] for i in only.split(",")] if only else STARTS
    for start, where in starts:
        place(*start)
        new_task("drive around and tell me what you see")
        watch = Watch()
        watch.start()
        began = time.time()
        text = explore.invoke({"name": "explore", "args": {"stops": STOPS}, "id": "1", "type": "tool_call"}).content
        took = time.time() - began
        watch.stop()
        poses = watch.poses or [pose()]
        closest = {name: min(min(f(px, py) for px, py in outline(*p)) for p in poses) for name, f in OBSTACLES.items()}
        nearest = min(OBSTACLES, key=closest.get)   # where the car was when it came closest to anything
        at = min(range(len(poses)), key=lambda i: min(OBSTACLES[nearest](px, py) for px, py in outline(*poses[i])))
        before = poses[max(0, at - 5)]
        moving = "backwards" if (math.cos(poses[at][2]) * (poses[at][0] - before[0])
                                 + math.sin(poses[at][2]) * (poses[at][1] - before[1])) < -0.005 else "forwards or turning"
        moves = re.findall(r"Then drove on [\d.]+ m|turned \d+ degrees \w+(?:, reversing first)?|backed up [\d.]+ m",
                           text)
        report = re.search(r"saved as (\S+\.html)", text)
        x, y, yaw = poses[-1]
        print(f"== {where}: start {start}, {took:.1f} s, {vision.calls} vision questions so far")
        print(f"   moves: {'; '.join(moves) or 'none'}")
        early = re.search(r"It stopped exploring early: (.{0,160})", text)
        if early:
            print(f"   stopped early: {early.group(1)}")
        print("   closest (m): " + ", ".join(f"{name} {d:.2f}" + (" TOUCHED" if d < 0.005 else "")
                                            for name, d in closest.items()))
        print(f"   closest to the {nearest} at x {poses[at][0]:+.2f} y {poses[at][1]:+.2f} heading "
              f"{math.degrees(poses[at][2]):+.0f} deg, moving {moving} (sample {at} of {len(poses)})")
        path = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(poses, poses[1:]))
        squares = {(math.floor(px / 0.5), math.floor(py / 0.5)) for px, py, _ in poses}
        print(f"   ended at x {x:+.2f} y {y:+.2f} heading {math.degrees(yaw):+.0f} deg, "
              f"{math.hypot(x - start[0], y - start[1]):.2f} m from the start; path {path:.2f} m, "
              f"{len(squares)} of the room's 36 squares of 0.5 m")
        print(f"   report: {report.group(1) if report else 'none'}")
    rclpy.shutdown()


if __name__ == "__main__":
    main()
