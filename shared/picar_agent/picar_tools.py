"""picar_tools.py: what the AI can do with the PiCar: its tools.

drive        drives forward or backward with a steering angle, then takes a picture
turn         turns the car by an angle (a drive at full steering), then takes a picture
look         points the camera and takes a picture
look_around  looks left, ahead and right for a target and says how far to turn to face it
explore      drives around, looks ahead, left and right at each stop, and lists what it saw
approach     drives to a target it can see in steps, looking and steering after each step
reached      notes that the car has arrived at one of the targets
remember     saves a fact for later tasks (in memory.json)

drive, turn and the camera go through picar_base (/picar/move and /picar/look),
so the SafetyGate still checks every move the AI makes. Questions about pictures
("is there a blue cylinder here?") are answered by the same AI model.

The car's own sensors and camera have the last word: reached only counts a target when
the safety system has stopped the car in front of it, or approach has seen it right in
front with the camera; drive and turn do not move the car while the camera sends no new
pictures, and do not drive forward into what the camera sees right in front (the distance sensor
does not hear soft things).

The parts the tools are made of:
  task_state.py    what the tools know about the task (TaskState)
  questions.py     what the vision model is asked, and how its answers are read
  picture_math.py  cut-outs, picture changes, turns and boxes, without the model
  eyes.py          the questions about pictures, and the first sighting of each target
  moves.py         driving, and telling the AI what happened
  approach.py      the approach tool's steps and its arrival rules
and car_client.py talks to the car, camera.py gets its pictures, car_config.py reads the
car's numbers, prompt.py tells the AI about the car, history.py keeps the conversation short.
"""

import json
import math
import os
import re
import time
from datetime import datetime

from langchain_core.tools import tool
from rai.communication.ros2 import ROS2Connector

from approach import (APPROACH_CLOSE_M, APPROACH_MAX_STEPS, LOOK_DOWN_DEG,  # noqa: F401 (the tests)
                      SIDE_OFFSET_DEG, Approach)
from camera import CAMERA_DOWN, CameraDown
from car_client import CarClient, clamp
from car_config import load_car, metres
from explore_report import ExploreReport
from eyes import Eyes
from odometry import ahead_probe, novelty, turn_probe
from moves import (CHECK_MOVED_M, ESTOP, MIN_MOVE_M, NO_ECHO, NO_FLOOR, NOT_MOVING, TURN_STUCK_MARK, Moves,
                   finished)
from picture_log import PictureLog
from picture_math import both, covered, cut_out, floor_distance, ground_point  # noqa: F401 (floor_distance: the tests too)
from questions import (CLOSE_UP, DESCRIBE, FLOOR, FREER, IN_FRONT, LOCATE, NAME_CROP, STANDING,  # noqa: F401
                       NAME_IT, SAME, boxes_in, names_target, no_target, says_no, word_forms)
from task_state import BACK_UP_M, TaskState

# Next to agent.py, from whichever folder the agent is started
MEMORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory.json")
DESCRIBE_PANS = ((0, "ahead"), (45, "to the left"), (-45, "to the right"))
# explore: "drive around and tell me what you saw" (Ferenc, 2026-11-25). Between its stops it drives
# on where the distance sensor sees the way free, else turns left; it never reverses.
EXPLORE_STEPS = 4         # stops when the user does not say
EXPLORE_MAX_STOPS = 8
EXPLORE_STEP_M = 0.5      # how far it drives on between stops, at most
# ... keeping this much free in front (sensor and camera): room for a forward 90 degree turn after it.
# A fixed 0.5 m step that needed 1 m free turned with 0.8-0.95 m free ahead and stayed away from the
# room's edges (twin, 2026-11-28).
EXPLORE_KEEP_M = 0.55
EXPLORE_MIN_STEP_M = 0.2  # a shorter way on: it turns instead
# Where it has been (its own odometry, at every stop): a turn or a drive whose way leads within
# EXPLORE_VISITED_M of a stop, EXPLORE_PROBE_M past its end, leads back. With stand-ins in the twin
# it turned ~270 degrees in a cramped spot and then drove back past where it started (2026-11-28).
EXPLORE_PROBE_M = 0.6
EXPLORE_VISITED_M = 0.6   # two turns of 90 the same way end ~0.57 m beside the old path: that is back
EXPLORE_TIE_M = 0.15      # the two sides lead this much apart from where it has been, or it is a tie
# A 90 degree turn sweeps forward and to its side: less empty floor than this in that side's picture,
# and it turns the other way (or backs out first if both are tight). In the twin a left turn from
# 0.75 m before a wall swept to 1 cm of the blue cylinder (2026-11-29).
EXPLORE_SIDE_M = 0.6
# From this many stops in a row with no way ahead, a turn backs out first: forward turns only went deeper
# into the corner by the door (real car, 2026-11-29: three right turns, from the door to the cables)
EXPLORE_CORNER_STOPS = 2
# Before every move explore compares the three ways it has just looked (Ferenc, 2026-11-30: "before each
# move look around where is best to go"): the empty floor the camera sees ahead, to the left and to the
# right, with the distance sensor ahead and where it has been. Until then it drove on whenever the way
# ahead was free, and looked at the sides only when it was not. While the way ahead is free, a side
# must show this much more empty floor to go there instead (the floor tables end at 1.5-1.9 m: open
# floor everywhere is a tie, and ahead wins).
EXPLORE_BETTER_M = 0.4


def choose_way(pose, visited, step, freer, turn_deg_per_m, rooms=None, side_deg=45.0):
    """Where explore goes from a stop: ("drive", "", "") on ahead; ("side", side, why): turn towards that
    side by side_deg, the angle its picture was taken at, and drive on into the floor seen there; or
    ("turn", side, why): turn EXPLORE_TURN_DEG that way.
    pose: its odometry; visited: where it stopped; step: how far the way ahead is free to drive (0:
    not free); freer(): asks the camera which side has more free floor ("left", "right" or "");
    rooms: the empty floor the camera saw {"ahead", "left", "right"} in metres (ahead: within the
    sensor's reading too; None or missing: no answer)."""
    rooms = rooms or {}
    away = {side: novelty(turn_probe(pose, angle, turn_deg_per_m, EXPLORE_PROBE_M), visited)
            for side, angle in (("left", EXPLORE_TURN_DEG), ("right", -EXPLORE_TURN_DEG))}
    newest = max(away, key=away.get)
    floor = {side: rooms.get(side) for side in ("left", "right")}
    if step:
        here = rooms.get("ahead")
        veer = {side: novelty(turn_probe(pose, angle, turn_deg_per_m, EXPLORE_PROBE_M), visited)
                for side, angle in (("left", side_deg), ("right", -side_deg))}
        better = [side for side, m in floor.items() if m is not None and here is not None
                  and m >= max(here + EXPLORE_BETTER_M, EXPLORE_SIDE_M) and veer[side] >= EXPLORE_VISITED_M]
        if better:
            side = max(better, key=lambda s: (floor[s], s == "left"))
            return "side", side, (f"The camera saw more empty floor to the {side} (about {floor[side]:.1f} m) "
                                  f"than ahead (about {here:.1f} m)")
        ahead = novelty(ahead_probe(pose, step + EXPLORE_PROBE_M), visited)
        if not ahead < EXPLORE_VISITED_M <= away[newest]:
            return "drive", "", ""
        return "turn", newest, "The way ahead was free but leads back to where it has been"
    if None not in floor.values() and abs(floor["left"] - floor["right"]) >= EXPLORE_TIE_M:
        side = max(floor, key=floor.get)   # measured: no need to ask which side looks freer
        why = f"the camera saw more empty floor to the {side}"
    else:
        side = freer()
        why = f"the {side} side looked freer"
    other = {"left": "right", "right": "left"}.get(side, "")
    if side and away[side] < EXPLORE_VISITED_M <= away[other]:
        why = f"{why}, but it leads back to where it has been"
        side = other
    elif side:
        pass
    elif abs(away["left"] - away["right"]) >= EXPLORE_TIE_M:
        side = newest
        why = f"it was not clear which side was freer, and the {side} side leads away from where it has been"
    else:
        side, why = "left", "it was not clear which side was freer"
    return "turn", side, f"The way ahead was not free and {why}"
EXPLORE_TURN_DEG = 90     # else it turns this far, towards the side with more free floor (left if unsure)
FLOOR_MIDDLE = (0.4, 0.6)  # a box of empty floor must reach across this part of the picture's width
# ... and start below this far down the picture: at tilt 0 the floor ends at the horizon, about 40 % down on
# the real car (its floor table), 50 % in the twin; a box from higher up is not of the floor
FLOOR_TOP_MIN = 0.3
DESCRIBE_LIMIT = 300      # characters of a description (a list of things; the real car's longest was ~200)
SIDES_JOIN = " | "        # between the descriptions of one stop: the things in one are separated by ";"
SEEN_LIMIT = 300          # characters of the fact explore saves for later tasks
SEEN_FACT = "Seen while exploring on"
# The facts go with every task, in the model's 8k context: after a day of explore runs there were five
# of these (2026-11-29). Facts saved with remember are not touched.
SEEN_FACTS_KEPT = 3
# Where a description's things end: "a white bed with a beige sheet is far, while a blue box ..."
# Where a thing's name ends and the rest of its clause starts: "a distant gray wall stretches across the
# background" (the real model on the twin, 2026-11-28)
# Not "line" or "can": nouns more often than verbs ("a faint white line", "a soda can"; real car, 2026-11-29)
THING_ENDS = re.compile(r"\s(?:is|are|lies|lie|sits|sit|rests|rest|stands|stand|hangs|hang|dominates|"
                        r"dominate|appears|appear|covers|cover|consists|consist|stretches|stretch|occupies|"
                        r"occupy|extends|extend|casts|cast|casting|fills|fill|leans|lean|runs|run|"
                        r"seems|seem|looks|look|takes|take|lying|sitting|standing|resting|leaning|hanging|"
                        r"placed|located|positioned|visible|suggesting|being|curves|curve|winds|wind|winding|"
                        r"closer|farther|further|nearer)\b")
# Not a thing but the rest of a clause: "... are grey and beige, respectively, and are farther away"
CLAUSE_WORDS = {"is", "are", "was", "were", "and", "while", "which", "that", "it", "they", "there", "both"}
ARTICLES = ("a", "an", "the", "some")
WHERE_WORDS = (r"(?:near|far|close|nearby|far away|far above|far below|above|below|mid-ground|midground|"
               r"in the (?:background|foreground|distance)|(?:near|on|close to) the(?: \w+)? floor)")
# Where a new thing starts: also at a comma before an article ("a black plastic bowl ..., a patterned
# white bucket ..."), but not at "a black, lumpy object"
THING_SPLIT = (r",?\s+while\s+|;\s*|,\s+and\s+|,\s+with\s+|\.\s+|,\s+(?=(?:" + "|".join(ARTICLES)
               + r")\s)")


def main_things(description):
    """The things a description names: "a white bed with a beige sheet is far, while a blue box
    and black clothes are near" -> ["a white bed with a beige sheet", "a blue box and black clothes"]."""
    things = []
    # sentences too: the university's qwen3.5:9b wrote "a white bed frame is far. a white sheet is far."
    for part in re.split(THING_SPLIT, description):
        part = re.sub(r"^(?:a\s+)?close-up\s+of\s+|^the\s+image\s+shows\s+|^there\s+(?:is|are)\s+", "",
                      part.strip(), flags=re.I)
        # where the name ends: the first clause word after a real word ("a standing lamp is far")
        cut = next((match.start() for match in THING_ENDS.finditer(part)
                    if any(word not in ARTICLES for word in part[:match.start()].lower().split())), len(part))
        thing = part[:cut].strip(" .,")
        thing = re.sub(r",\s*(?:likely|probably|possibly|perhaps|both|also|slightly)\b.*$", "", thing)
        thing = re.sub(rf"(?:,?\s+{WHERE_WORDS})+$", "", thing).strip(" .,")
        words = thing.lower().split()
        if (thing and thing not in ("nothing clear",) and words[0] not in CLAUSE_WORDS
                and any(word not in ARTICLES for word in words)
                and not re.fullmatch(WHERE_WORDS, thing.lower())):   # "no discernible objects; near"
            things.append(thing)
    return things


# Not worth listing as a thing seen: the room itself, and what the model could only call an object
# ("the floor", "a dark, textured object" in the real car's explore descriptions, 2026-11-25; "a dark
# brown shadow", "the background" from the real model in the twin, 2026-11-28)
PLAIN_WORDS = {"floor", "ground", "wall", "walls", "ceiling", "object", "objects", "thing", "things", "item",
               "items", "surface", "shape", "shadow", "shadows", "background", "baseboard", "scene", "sky",
               "area", "room", "space", "distance", "tones", "colours", "colors", "line", "lines", "edge",
               "edges", "crease", "corner", "variation", "variations"}
# One kind of thing under different names: "a white cord" and "a white cable" (real car, 2026-11-29)
SAME_KIND = {"cord": "cable", "cords": "cable", "wire": "cable", "wires": "cable", "cables": "cable"}


def worth_listing(thing):
    """False for "the floor", "the wall behind it" or "a dark brown object"; True for "a white cabinet
    with a dark knob". The thing's own word is the last one before what tells where it is."""
    head = re.split(r"\s+(?:with|on|in|of|from|behind|above|below|under|beside|near|across|against|at|far|"
                    r"close|next|in front)\b", thing.lower())[0]
    words = re.findall(r"[a-z]+", head)
    return bool(words) and words[-1] not in PLAIN_WORDS


def listable(thing):
    """The thing as listed among the things seen, "" if it is not worth it: each part of "X and Y" on
    its own ("a white radiator and a green wall" -> "a white radiator"; real car, 2026-11-25)."""
    # only where a new thing starts: not between colours ("a yellow and blue object" -> "a yellow")
    parts = re.split(r"\s+and\s+(?=(?:a|an|the|some)\s)", thing)
    return " and ".join(part for part in parts if worth_listing(part))


def thing_key(thing):
    """The same for "a red box", "the red boxes" and "red box": articles left out, words singular; also for
    "a tangle of white wires" and "a white cord" (SAME_KIND; "a tangle of", "a pile of", "single" left out)."""
    thing = re.sub(r"^(?:(?:a|an|the)\s+)?(?:tangle|pile|pair|set|bunch|heap|stack|coil)\s+of\s+", "", thing.lower())
    words = (SAME_KIND.get(word, word) for word in re.findall(r"[a-z]+", thing) if word not in ARTICLES + ("single",))
    return " ".join(min(word_forms(word), key=len) for word in words)


def things_seen(descriptions):
    """The things the descriptions name, each once and worth listing: "a white door" and "a white door
    with a silver handle" are one thing, listed with its details (real car, 2026-11-29)."""
    things = []
    head = lambda thing: thing_key(re.split(r"\s+with\s+", thing, maxsplit=1)[0])   # noqa: E731
    # "a blue folder and a black box" are two things (real car, 2026-11-29); "a tan blanket and grey
    # sandals" stays one (no article after "and": it may be colours, "a yellow and blue object")
    for description in descriptions:
        parts = (part for thing in main_things(description)
                 for part in re.split(r"\s+and\s+(?=(?:a|an|the|some)\s)", thing))
        for thing in (part if worth_listing(part) else "" for part in parts):
            same = next((i for i, seen in enumerate(things) if head(seen) == head(thing)), None) if thing else -1
            if same is None:
                things.append(thing)
            elif same >= 0 and " with " in thing and " with " not in things[same]:
                things[same] = thing
    return things


# From the turn that many in a row without looking, the AI is told to look instead: on the real car it
# turned 30 degrees about 25 times in a row, judging every picture itself, for 85 s (2026-11-25)
TURNS_BEFORE_NUDGE = 3
TURN_NUDGE = (" You have turned {n} times in a row without looking around: turning in small steps is slow. "
              "Call look_around (it looks left, ahead and right without moving the car){search}, or explore "
              "(it drives around and looks at every stop).")


# Before a forward drive the camera also looks down: at tilt 0 the floor within ~0.4 m of the bumper is below
# the picture, and the distance sensor's beam is narrow, so a thing beside the path was seen by neither (the
# twin's car drove its wheel into a cylinder there, 2026-11-29).
DOWN_TILT_DEG = -30
PATH_MARGIN_M = 0.04      # a thing this close beside the wheels' track counts as in the way
PATH_KEEP_M = 0.1         # the drive stops this far short of it
IN_THE_WAY = ("Did not move: looking down, the camera sees {what} on the floor about {d:.2f} m in front of the "
              "car, in its way (ahead or beside its wheels), where the distance sensor does not see it. Turn "
              "away from it, or back up {back:g} m (drive with distance_m {neg:g}) first.")


# What ends exploring early: the car cannot or should not move on
EXPLORE_ENDS = (ESTOP, NOT_MOVING.split(":")[0], TURN_STUCK_MARK, NO_ECHO.split(":")[0],
                CAMERA_DOWN, "picar_base did not answer")


def look_around_pans(max_pan):
    """Where look_around points the camera: ahead, left, right, and further out where the head
    turns that far. The twin's head turns to 90 degrees (pictures together about 240 degrees);
    the real car's only to about 50: asked for 90 it stopped there, and look_around told the
    AI to turn about 40 degrees too far (2026-11-20)."""
    if max_pan >= 75:
        return (0, 45, -45, min(90, max_pan), -min(90, max_pan))
    return (0, max_pan, -max_pan)


def load_memory(path=None):
    """The facts the AI saved with remember, from memory.json (or path)."""
    try:
        with open(path or MEMORY_FILE, encoding="utf-8") as f:
            facts = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []
    return facts if isinstance(facts, list) else []


def save_memory(memory, path=None):
    with open(path or MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(memory, f, indent=2, ensure_ascii=False)


def make_picar_tools(connector: ROS2Connector, vision=None, car=None, clock=None, memory_file=None,
                     picture_log=None, report=None):
    """Create the tools. They share one car client, which remembers where the camera points.

    vision: the chat model, used for short questions about pictures.
    car: the car's numbers (car_config.Car); None reads them from PICAR_CONFIG's file.
    clock: the time module (the default), or a stand-in for it in the tests.
    memory_file: where remember keeps its facts; None: MEMORY_FILE, next to agent.py.
    picture_log: where the run's pictures are kept (picture_log.PictureLog); None: as .env says.
    report: where explore writes what it saw (explore_report.ExploreReport); None: as .env says.
    Returns the tools, the function that starts a new task (with its text; start_task.finish(answer)
    hands it the AI's last answer), and the remembered facts.
    """
    car = car or load_car()
    client = CarClient(connector, car, clock or time)
    task = TaskState()
    memory_file = memory_file or MEMORY_FILE
    memory = load_memory(memory_file)   # facts kept between tasks and restarts
    pictures = picture_log or PictureLog.from_env()
    report = report or ExploreReport.from_env()
    task_text = {"now": ""}   # what the user asked, for the report
    eyes = Eyes(vision, task, pictures)
    moves = Moves(client, car, task, eyes, pictures)
    move, drove, picture_before, picture_with_notes = (
        moves.move, moves.drove, moves.picture_before, moves.picture_with_notes)
    ask_about, where_is = eyes.ask, eyes.where_is

    def start_task(text=""):
        task.new_task()
        pictures.start(text)
        report.forget()
        task_text["now"] = text

    def finish_task(answer):
        """The AI's answer at the end of the task: into the report explore wrote, if it wrote one."""
        report.add_summary(answer)
    start_task.task = task   # what the tools know about the task, for the tests
    start_task.finish = finish_task

    # The descriptions of look and drive hold the car's limits, so they are made here
    pan, tilt = car.max_pan_deg, car.max_tilt_deg

    @tool(response_format="content_and_artifact", description=f"""Point the camera and take a picture.

pan_deg: -{pan:.0f} to {pan:.0f}, positive turns the camera left.
tilt_deg: -{tilt:.0f} to {tilt:.0f}, positive looks up.
pan_deg 0 and tilt_deg 0 look straight ahead.""")
    def look(pan_deg: float = 0.0, tilt_deg: float = 0.0):
        task.turns = 0
        client.point_camera(pan_deg, tilt_deg)
        pan, tilt = client.pan, client.tilt
        text = f"Picture with the camera at pan {pan:.0f}, tilt {tilt:.0f}."
        if abs(pan) >= 10:
            side = "left" if pan > 0 else "right"
            text += (f" The camera points {abs(pan):.0f} degrees to the {side} of the car. If your"
                     f" target is in this picture, call turn with angle_deg {pan:.0f} before you drive.")
        picture = client.take_picture()
        pictures.save(picture, "look, shown to the AI", answer=text + task.status_note())
        return text + task.status_note(), picture

    def describe_around(label=""):
        """What the camera sees ahead, to the left and to the right: [(side, words, picture)]."""
        seen = []
        for pan, side in DESCRIBE_PANS:
            client.point_camera(pan, 0)
            picture = client.take_picture()
            answer = ask_about(picture, DESCRIBE, f"{label}camera {side}", limit=DESCRIBE_LIMIT)
            seen.append((side, answer or "nothing clear", picture))
        client.point_camera(0, 0)
        return seen

    def path_clear(label):
        """What the camera, looking down, sees in the car's way: (how far the car can drive before it, what
        it is); (inf, "") if nothing is in the way; None if the camera or the model gave no answer. The head
        stays looking down: the next move looks ahead first."""
        client.point_camera(0, DOWN_TILT_DEG)
        try:
            down = client.take_picture()
        except CameraDown:
            return None
        answer = ask_about(down, STANDING, label, limit=1500, echo=False)
        if not answer:
            return None
        band = car.width_m / 2 + PATH_MARGIN_M
        tilt = DOWN_TILT_DEG if car.down_tilt_deg is None else car.down_tilt_deg   # where it really points
        nearest, what = math.inf, ""
        for name, x1, _, x2, y2 in boxes_in(answer):
            # where it touches the floor: its box's bottom edge, from its left to its right end
            left = ground_point(y2, x1, tilt, car.camera_height_m, car.camera_fov_deg)
            right = ground_point(y2, x2, tilt, car.camera_height_m, car.camera_fov_deg)
            if left is None or right is None or right[1] < -band or left[1] > band:
                continue   # far away (above the horizon), or clear of the wheels
            ahead = max(0.0, left[0] - car.camera_to_front_m)
            if ahead < nearest:
                # the model copies the question's examples as its label ("furniture and chair legs, chair bases
                # and wheels", real car 2026-11-29): the first of them will do
                nearest, what = ahead, name.split(",")[0].strip() or "something"
        print(f"\n[{label}: " + (f"{what} in the way about {nearest:.2f} m ahead]" if what else "nothing in the way]"))
        return nearest - PATH_KEEP_M, what

    def free_floor_m(picture, label):
        """How far the floor straight ahead is empty, by the camera: the model's box of the empty floor,
        its top edge through the floor table; 0 if it sees no empty floor; None if the model did not
        answer (then the distance sensor alone guards the way)."""
        answer = ask_about(picture, FLOOR, label, limit=600, echo=False)
        if not answer:
            return None
        # Only floor across the middle of the picture counts: the car drives there. With a fluffy slipper
        # right in front of the lens the model boxed a corner of floor at the far right (real pictures,
        # 2026-11-25).
        boxes = [b for b in boxes_in(answer) if b[1] <= FLOOR_MIDDLE[0] and b[3] >= FLOOR_MIDDLE[1]]
        _, _, top, _, _ = max(boxes, key=lambda b: (b[3] - b[1]) * (b[4] - b[2])) if boxes else (0, 0, 1.0, 0, 0)
        if not boxes or top < FLOOR_TOP_MIN:
            # A box up into the top of the picture is not floor: with the camera pressed against a plastic bag
            # the model boxed the whole picture, "empty floor up to 0 %" (real car, 2026-11-30)
            print(f"\n[{label}: no empty floor" + (f" (its box reached {top:.0%} of the picture: not floor)]"
                                                   if boxes else "]"))
            return 0.0
        free = floor_distance(car.floor, top)
        print(f"\n[{label}: empty floor up to {top:.0%} of the picture, about {free:.2f} m]")
        return free

    def freer_side(left, right, label):
        """"left" or "right": the side whose picture has more free floor, asked in both orders;
        "" if the two answers do not agree."""
        def first_freer(a, b):
            answer = ask_about({"images": a["images"] + b["images"], "audios": []}, FREER, label)
            return {"first": True, "second": False}.get(answer.split()[0].strip(".,'\"") if answer else "")
        left_first, right_first = first_freer(left, right), first_freer(right, left)
        if left_first is True and right_first is False:
            return "left"
        if left_first is False and right_first is True:
            return "right"
        return ""

    @tool(response_format="content_and_artifact")
    def look_around(target: str):
        """Search for a target with the camera, without moving the car. The camera looks
        to the left, ahead and to the right, and you are told how far to turn to face it.

        target: what you are looking for, for example "blue cylinder".
        """
        task.turns = 0
        target = target.strip().lower()
        if no_target(target):
            seen = SIDES_JOIN.join(f"{side}: {words}" for side, words, _ in describe_around())
            text = ("No target was named, so the camera described what it sees: " + seen
                    + ". Do not drive: answer the user now, starting with DONE, with what you saw.")
            return text, client.take_picture()
        if target in task.reached:
            return (f"You already reached the {target}. Do not look for it again: look for"
                    f" the next target.{task.status_note()}", client.take_picture())
        if target != task.searched:
            task.misses = 0
        task.searched = target
        shots, seen = search_here(target)
        looked = ", ".join(str(p) for p in shots)
        task.misses = 0 if seen else task.misses + 1
        if not seen:
            # Without an end the AI turned and looked for minutes (real car, 2026-11-17). Until 2026-11-30
            # the next step was a blind turn of 120; now explore, which looks around before every move
            # (Ferenc: "or if it can't see the goal"). After explore has searched, give up.
            text = f"Looked around for the {target} with the camera at pan {looked}: not seen."
            task.last_search = (target, task.pose, shots)
            if task.misses < 4:
                text += (f" Call explore with target \"{target}\": before every move it looks around for the best"
                         f" way to go, and it looks for the {target} at every stop.")
            else:
                text += (f" It is not anywhere around the car: finish with DONE and tell the user you"
                         f" could not find the {target}.")
            return text + task.status_note(), shots[0]
        pan, where = min(seen, key=lambda s: s[1] in ("left", "right"))   # prefer the middle
        return f"Looked around for the {target}: {found_text(pan, where)}" + task.status_note(), shots[pan]

    def search_here(target, label=""):
        """Look for the target with the camera at look_around's pans (the car does not move):
        the pictures {pan: picture} and the sightings [(pan, where)]; stops at one in the middle."""
        shots, seen = {}, []
        for pan in look_around_pans(car.max_pan_deg):
            client.point_camera(pan, 0)
            shots[pan] = client.take_picture()
            where = where_is(shots[pan], target, f"{label}camera at pan {pan}")
            if where:
                seen.append((pan, where))
                if where == "middle":
                    break   # in the middle of a picture: good enough, stop looking
        client.point_camera(0, 0)
        task.just_seen = target if seen else ""
        return shots, seen

    def found_text(pan, where):
        """Where a sighting is, and what to do: turn to face it, then approach."""
        angle = pan + {"left": SIDE_OFFSET_DEG, "right": -SIDE_OFFSET_DEG}.get(where, 0)
        text = f"seen with the camera at pan {pan}, {where} of the picture"
        if abs(angle) < 10:
            return text + ", about straight ahead. Call approach to drive to it."
        side = "left" if angle > 0 else "right"
        return (text + f", about {abs(angle)} degrees to the {side} of the car. Call turn with angle_deg "
                f"{angle} to face it, then call approach.")

    @tool(response_format="content_and_artifact", description=f"""Drive, then take a picture straight ahead.

distance_m: metres to drive, positive forward, negative backward, at most {metres(car.max_drive_m)} per call.
steering_deg: -{car.max_steering_deg:.0f} to {car.max_steering_deg:.0f}, positive steers left.""")
    def drive(distance_m: float, steering_deg: float = 0.0):
        return drive_car(distance_m, steering_deg)

    def drive_car(distance_m, steering_deg=0.0, floor_m=None, clear=None):
        """drive's work. floor_m: how far the camera saw empty floor ahead, clear: what path_clear said, if
        they were just asked."""
        distance = clamp(distance_m, -car.max_drive_m, car.max_drive_m)
        steering = clamp(steering_deg, -car.max_steering_deg, car.max_steering_deg)
        client.require_camera()
        before = picture_before(distance)
        short = ""
        if distance >= CHECK_MOVED_M and before is not None:
            # The camera guards the way too: the distance sensor does not hear soft things, so a forward
            # drive stops the safety stop's distance short of what the camera sees standing on the floor
            if floor_m is None:
                floor_m = free_floor_m(before, "drive, free floor ahead")
            room = None if floor_m is None else floor_m - car.stop_distance_m
            if room is not None and room < MIN_MOVE_M:
                return picture_with_notes(NO_FLOOR.format(back=BACK_UP_M, neg=-BACK_UP_M))
            if room is not None and room < distance:
                short = (f" The camera saw empty floor for only about {floor_m:.1f} m ahead, so the car drove"
                         f" at most {room:.2f} m.")
                distance = room
            clear = clear or path_clear("drive, looking down")
            if clear is not None and clear[0] < MIN_MOVE_M:
                client.look_ahead()
                return picture_with_notes(IN_THE_WAY.format(what=clear[1], d=clear[0] + PATH_KEEP_M,
                                                            back=BACK_UP_M, neg=-BACK_UP_M))
            if clear is not None and clear[0] < distance:
                short += (f" Looking down, the camera saw {clear[1]} about {clear[0] + PATH_KEEP_M:.2f} m ahead in"
                          f" the car's way, so the car drove at most {clear[0]:.2f} m.")
                distance = clear[0]
        driven, stop, blocked = move(distance, steering)
        if blocked and abs(driven) < MIN_MOVE_M:
            text = (f"Did not move: something is {task.blocked_m:.2f} m in front of the bumper,"
                    " so driving forward does nothing.")
            if task.tries > 1:
                text += f" You have tried {task.tries} times."
        else:
            text = drove(driven, steering, stop) + short
        if abs(distance_m) > car.max_drive_m:
            text += f" {metres(car.max_drive_m)} m is the most per call."
        return picture_with_notes(text, before if finished(driven, stop) else None)

    @tool(response_format="content_and_artifact")
    def turn(angle_deg: float):
        """Turn the car by an angle, then take a picture straight ahead.

        angle_deg: -120 to 120, positive turns left, negative turns right. The car drives
        forward at full steering while it turns, so it also moves forward and to that side
        (when the camera sees something right in front, it first reverses a little).
        To face something you saw with the camera at pan P, call turn with angle_deg P.
        """
        text, picture, _ = turn_car(angle_deg)
        task.turns += 1
        if task.turns >= TURNS_BEFORE_NUDGE:
            searching = task.target_now()
            search = f" for the {searching}" if searching and searching not in task.reached else ""
            text += TURN_NUDGE.format(n=task.turns, search=search)
        return text, picture

    def turn_car(angle_deg, floor_m=None):
        """turn's work: its text, the picture and how far it reversed before turning forward (metres).
        floor_m: as drive_car's."""
        # The AI picks the angle; this turns it into a drive at full steering, forward: nothing
        # sees behind the car (until 2026-11-17 big turns went half forward, half reversing).
        angle = clamp(angle_deg, -120.0, 120.0)
        distance = abs(angle) / car.turn_deg_per_m
        steering = math.copysign(car.max_steering_deg, angle)
        client.require_camera()
        before = picture_before(distance)
        backed, first = 0.0, ""
        # Not right after backing up (reached and the stuck notes say "back up, then turn"): reversing
        # twice in a row bumped into things behind the car (2026-11-17). The safety stop still guards the
        # front, and the stuck check notices something soft.
        just_backed = task.last_move_m <= -(BACK_UP_M - MIN_MOVE_M)
        if before is not None and not just_backed:
            if floor_m is None:
                floor_m = free_floor_m(before, "turn, free floor ahead")
            if floor_m == 0.0:
                # The nose is in something the distance sensor does not hear (on the real car a plastic
                # bag, 2026-11-25): get out first. Reversing with the steering the other way turns the
                # car the same way. All the reversing of one turn stays within BACK_UP_M.
                back, stop, _ = move(-min(distance, BACK_UP_M), -steering)
                backed = abs(back)
                first = ("The camera saw no empty floor in front of the car (something the distance sensor does "
                         f"not hear), so it first reversed {backed:.2f} m with the steering the other way, which "
                         "turns the car the same way.")
                if stop:   # the emergency stop, picar_base did not answer, ...
                    return picture_with_notes(f"{first} {stop}") + (backed,)
                before = picture_before(distance - backed)
        rest = distance - backed
        if rest < MIN_MOVE_M:   # it turned all the way while reversing
            turned = math.copysign(backed * car.turn_deg_per_m, angle)
            return picture_with_notes(f"{first} The heading changed about {turned:+.0f} degrees (positive = "
                                      "left).") + (backed,)
        range_before = client.range_ahead()   # for the stuck check: did the sensor see the turn?
        driven, stop, blocked = move(rest, steering)
        left, may_reverse = rest - abs(driven), BACK_UP_M - backed
        if blocked and left >= MIN_MOVE_M and may_reverse >= MIN_MOVE_M and stop != ESTOP:
            # Reversing with the steering the other way turns the same way; not far, as
            # nothing sees behind the car
            back, stop, _ = move(-min(left, may_reverse), -steering)
            turned = math.copysign((backed + abs(driven) + abs(back)) * car.turn_deg_per_m, angle)
            how = ("Blocked in front, so I turned the rest while reversing." if left <= may_reverse else
                   f"Blocked in front, so I turned a little more while reversing ({BACK_UP_M:g} m: "
                   "nothing sees behind the car).")
            text = (f"{first} {how} The heading changed about {turned:+.0f} degrees (positive = left)."
                    f" {stop}").strip()
            return picture_with_notes(text) + (backed,)
        text = drove(driven, steering, stop)
        if backed:
            turned = math.copysign((backed + abs(driven)) * car.turn_deg_per_m, angle)
            text = f"{first} Then: {text} In all the heading changed about {turned:+.0f} degrees."
        return picture_with_notes(text, before if finished(driven, stop) else None,
                                  turn_deg=math.copysign(abs(driven) * car.turn_deg_per_m, angle),
                                  range_before=range_before) + (backed,)

    @tool(response_format="content_and_artifact")
    def explore(stops: int = EXPLORE_STEPS, target: str = ""):
        """Drive around and see what is there. At each stop the camera looks ahead, to the left
        and to the right, and before every move it compares the empty floor it saw there: it drives
        on up to 0.5 m ahead, or turns towards a side with much more empty floor and drives on
        there, or, where the way ahead is not free, turns 90 degrees towards the freer side. You get
        what the camera saw at every stop. With a target, it looks for that target at every stop
        instead, and stops as soon as it sees it.

        stops: how many places to look from, 1 to 8 (4 if the user did not say).
        target: what to look for, for example "red ball"; "" to just see what is there.
        """
        task.turns = 0
        stops = int(clamp(stops, 1, EXPLORE_MAX_STOPS))
        target = target.strip().lower()
        if no_target(target):
            # In the middle of a search, explore looks for that target: on the real car the AI called
            # explore without one while finding the black slipper, saw it in a description, and never
            # drove to it (2026-11-25)
            searching = task.target_now()
            target = searching if searching and searching not in task.reached else ""
        elif target in task.reached:
            return (f"You already reached the {target}. Do not look for it again: look for the next"
                    f" target.{task.status_note()}", client.take_picture())
        notes, ended = [], ""
        descriptions = []   # what the camera saw, for the things seen
        visits = []   # every stop, for the report: how the car got there, readings, the pictures
        visited = []  # where it stopped, by its own odometry
        blocked = 0   # stops in a row with no way ahead
        was_covered = False   # the camera saw nothing clear at the stop before, and the car backed up
        started = datetime.fromtimestamp((clock or time).time())
        for n in range(1, stops + 1):
            visited.append(task.pose[:2])
            if target:   # looking for the target here
                task.searched = target
                last = task.last_search
                if n == 1 and last and last[0] == target and last[1] == task.pose:
                    shots, found = last[2], []   # look_around has just looked here and not seen it
                else:
                    shots, found = search_here(target, f"explore, stop {n}, ")
                if found:
                    pan, where = min(found, key=lambda s: s[1] in ("left", "right"))
                    task.misses = 0
                    return (f"Explored for the {target}: at stop {n} it was {found_text(pan, where)}"
                            + task.status_note(), shots[pan])
                # for choosing where to go: the pictures nearest 45 degrees to each side, as describe_around
                # takes them (the twin's at 90 show mostly the car's own wheel and body: "no empty floor")
                left = min((p for p in shots if p > 0), key=lambda p: abs(p - DESCRIBE_PANS[1][0]))
                right = min((p for p in shots if p < 0), key=lambda p: abs(p - DESCRIBE_PANS[2][0]))
                side_deg = float(left)
                seen = [("ahead", "", shots[0]), ("to the left", "", shots[left]), ("to the right", "", shots[right])]
                notes.append(f"Stop {n}: not seen.")
            else:
                side_deg = min(float(DESCRIBE_PANS[1][0]), car.max_pan_deg)   # where describe_around looked
                seen = describe_around(f"explore, stop {n}, ")
                since = max((i for i, note in enumerate(notes) if note.startswith("Stop ")), default=-1) + 1
                visits.append({"how": " ".join(notes[since:]) or "Where it started.", "seen": seen})
                notes.append(f"Stop {n}: " + SIDES_JOIN.join(f"{side}: {words}" for side, words, _ in seen) + ".")
            ahead, floor_m, step = way_ahead(seen[0][2], f"explore, stop {n}, ") if n < stops else (
                client.range_ahead(), None, 0.0)
            blind = False
            if n < stops and covered(seen[0][2]):
                # Pressed into a plastic bag the camera saw nothing, and explore went on judging the floor and
                # driving by pictures of the bag (real car, 2026-11-30): back out once; still nothing: stop.
                # Nothing clear AND no empty floor: the twin's flat walls look like nothing clear even 1.5 m
                # away (2026-11-30), with the floor below them.
                if floor_m is None:
                    floor_m = free_floor_m(seen[0][2], f"explore, stop {n}, free floor ahead")
                blind = floor_m == 0.0
            if blind:
                if was_covered:
                    ended = (" It stopped exploring early: the camera still saw nothing clear after backing up"
                             " (something may cover it or be right against it).")
                    break
                text, _ = drive_car(-BACK_UP_M)
                notes.append("The camera saw nothing clear ahead (something covers it or is right against it), so it"
                             f" backed up {BACK_UP_M:g} m.")
                was_covered = True
                if any(end in text for end in EXPLORE_ENDS):
                    ended = f" It stopped exploring early: {text}"
                    break
                continue
            was_covered = False
            if not target:
                descriptions += [words for _, words, _ in seen]
            # where is best to go: the empty floor to each side too, before every move
            rooms = {"ahead": None if not step else ahead if floor_m is None else min(ahead, floor_m)}
            if n < stops:
                for side, _, picture in seen[1:]:
                    rooms[side.split()[-1]] = free_floor_m(picture, f"explore, stop {n}, free floor {side}")
            clear = None     # what the camera, looking down, sees in the way (asked only before driving on)
            if step:
                clear = path_clear(f"explore, stop {n}, looking down")
                if clear is not None and clear[0] < step:
                    notes.append(f"Looking down, the camera saw {clear[1]} about {clear[0] + PATH_KEEP_M:.2f} m "
                                 "ahead in the car's way.")
                    step = clear[0] if clear[0] >= EXPLORE_MIN_STEP_M else 0.0
            if visits and not target:
                visits[-1].update(range=ahead, floor=floor_m, sides={s: rooms.get(s) for s in ("left", "right")},
                                  in_the_way=(clear[1], clear[0] + PATH_KEEP_M) if clear and clear[1] else None)
            if n == stops:
                break
            try:
                if not step and floor_m is not None:   # the sensor did not hear it: something soft, or low
                    notes.append(f"The camera saw only about {floor_m:.1f} m of empty floor ahead.")
                pictures_now = {side: picture for side, _, picture in seen}
                way, side, lead = choose_way(
                    task.pose, visited, step, lambda: freer_side(pictures_now["to the left"], pictures_now["to the right"],
                                                                 f"explore, stop {n}, which side is freer"),
                    car.turn_deg_per_m, rooms, side_deg)
                blocked = 0 if step or way == "side" else blocked + 1
                if way == "drive":
                    text, _ = drive_car(step, floor_m=floor_m, clear=clear)
                    notes.append(f"Then drove on {step:.2g} m.")
                elif way == "side":
                    # Towards the floor the camera saw on that side; the way ahead is free, so a forward turn
                    text, after, backed = turn_car(side_deg if side == "left" else -side_deg, floor_m)
                    notes.append(f"{lead}, so it turned {side_deg:.0f} degrees {side}"
                                 + (", reversing first." if backed else "."))
                    if TURN_STUCK_MARK in text and not backed:
                        text, _ = drive_car(-BACK_UP_M)
                        notes.append(f"The turn was blocked by something the distance sensor does not hear, so "
                                     f"it backed up {BACK_UP_M:g} m.")
                    elif not any(end in text for end in EXPLORE_ENDS):
                        _, floor_now, step_now = way_ahead(after, f"explore, stop {n}, after the turn, ")
                        clear_now = path_clear(f"explore, stop {n}, after the turn, looking down") if step_now else None
                        if clear_now is not None and clear_now[0] < step_now:
                            step_now = clear_now[0] if clear_now[0] >= EXPLORE_MIN_STEP_M else 0.0
                        if step_now:
                            text, _ = drive_car(step_now, floor_m=floor_now, clear=clear_now)
                            notes.append(f"Then drove on {step_now:.2g} m.")
                else:
                    side, lead, turn_floor = check_turn_side(side, lead, rooms, floor_m)
                    if blocked >= EXPLORE_CORNER_STOPS and turn_floor != 0.0:
                        turn_floor = 0.0   # tells the turn to back out first (unless it has just backed up)
                        lead += "; there was no way ahead at the stop before either"
                    text, _, backed = turn_car(EXPLORE_TURN_DEG if side == "left" else -EXPLORE_TURN_DEG, turn_floor)
                    notes.append(f"{lead}, so it turned {EXPLORE_TURN_DEG} degrees {side}"
                                 + (", reversing first." if backed else "."))
                    if TURN_STUCK_MARK in text and not backed:
                        # Pushing against something the sensor does not hear: back out once and go on
                        text, _ = drive_car(-BACK_UP_M)
                        notes.append(f"The turn was blocked by something the distance sensor does not hear, so "
                                     f"it backed up {BACK_UP_M:g} m.")
            except CameraDown as error:
                text = str(error)
            if any(end in text for end in EXPLORE_ENDS):
                ended = f" It stopped exploring early: {text}"
                break
        stopped_at = sum(note.startswith("Stop") for note in notes)
        if target:
            task.misses = max(task.misses + 1, 4)   # searched around the room: look_around now says finish
            text = (f"Explored from {stopped_at} stops looking for the {target}: not seen. " + " ".join(notes)
                    + ended + f" Finish with DONE and tell the user you could not find the {target}.")
            return text + task.status_note(), client.take_picture()
        things = keep_seen(descriptions)
        path = report.write(task_text["now"], started, visits, things, ended.replace(" It stopped exploring early: ", ""))
        if path:
            print(f"\n[explore report: {path}]")
        text = (f"Explored from {stopped_at} stops. What the camera saw: " + " ".join(notes) + ended
                + " The main things are saved for later tasks."
                + (f" A report with the pictures is saved as {path}." if path else "")
                + " Now answer the user, starting with DONE, with"
                " a short summary of what you saw (the main things and where, not every detail).")
        return text + task.status_note(), client.take_picture()

    def way_ahead(picture, label):
        """How far explore can drive on from here: the distance reading, the camera's empty floor ahead
        (asked only when the sensor leaves room; None: not asked or no answer) and the step: what both
        leave free, keeping EXPLORE_KEEP_M for a turn after it (0: not free)."""
        reading = client.range_ahead()
        floor_m, step = None, 0.0
        if reading is not None and reading - EXPLORE_KEEP_M >= EXPLORE_MIN_STEP_M:
            floor_m = free_floor_m(picture, f"{label}free floor ahead")
            room = reading if floor_m is None else min(reading, floor_m)   # no answer: the sensor alone
            step = min(EXPLORE_STEP_M, room - EXPLORE_KEEP_M)
            step = step if step >= EXPLORE_MIN_STEP_M else 0.0
        return reading, floor_m, step

    def check_turn_side(side, lead, rooms, floor_m):
        """The side to turn to, why, and the floor ahead to tell the turn: the empty floor the camera saw on
        the side the turn sweeps into (rooms, asked at the stop); tight -> the other side if that has room;
        both tight -> it backs out first (the turn reverses first when told there is no floor ahead)."""
        other = "right" if side == "left" else "left"
        here = rooms.get(side)
        if here is None or here >= EXPLORE_SIDE_M:
            return side, lead, floor_m
        there = rooms.get(other)
        if there is not None and there >= EXPLORE_SIDE_M:
            return other, (f"{lead}; but the camera saw only about {here:.1f} m of empty floor to the {side}"), floor_m
        return side, (f"{lead}; the camera saw little empty floor on either side"), 0.0

    def keep_seen(descriptions):
        """Save what exploring saw as one fact for later tasks: the AI was asked to, wrote "I remember
        ..." in its answer and never called remember (real car, 2026-11-25). Returns the things."""
        things = things_seen(descriptions)
        if things:
            day = datetime.fromtimestamp((clock or time).time()).strftime("%Y-%m-%d")
            keep_fact(f"{SEEN_FACT} {day}: " + ", ".join(things))
        return things

    def keep_fact(fact):
        if fact.startswith(SEEN_FACT):   # only the newest explore summaries: each is up to 300 characters
            seen = [i for i, kept in enumerate(memory) if kept.startswith(SEEN_FACT)]
            for i in reversed(seen[:max(0, len(seen) - (SEEN_FACTS_KEPT - 1))]):
                del memory[i]
        memory.append(fact[:SEEN_LIMIT])
        del memory[:-20]   # keep the newest 20
        save_memory(memory, memory_file)

    @tool(response_format="content_and_artifact")
    def approach(target: str):
        """Drive to a target you can see, until the safety system stops the car right in
        front of it or the camera shows it right in front. It drives in steps, looks after
        every step and steers at the target, so it does not drive past it. Then call reached.

        target: what to drive to, for example "blue cylinder".
        """
        task.turns = 0
        return Approach(target.strip().lower(), client, car, task, eyes, moves).run()

    def forget_first_sightings(target):
        """A target reached: its first sighting is not needed any more; the last one: none are."""
        task.approaches = 0
        task.first_seen.pop(target, None)
        if not task.next_target:
            task.first_seen.clear()

    @tool
    def reached(target: str, next_target: str = ""):
        """Call this when the safety system has stopped the car right in front of one of
        the targets the user asked for, or when a tool says the camera shows it right in front.
        The car's sensors check that it is really there.

        target: what you have reached, for example "red box".
        next_target: the next target the user asked for, or "" if none is left.
        """
        target = target.strip().lower()
        if target in task.reached:
            return (f"You already reached the {target}. Do not drive to it again: back up, "
                    f"then call look_around for the next target.{task.progress_note()}")
        # Arrived means right in front of it: the safety stop says so, or approach's camera checks
        # (approach.py lists them). Not a guess of the AI's.
        if task.close_by_camera and target == task.close_by_camera:
            task.standing_at = target
            task.reached.append(target)
            task.next_target = next_target.strip().lower()
            forget_first_sightings(target)
            how = f"Noted: {target} (by the camera)."
            if not task.next_target:
                return f"{how}{task.progress_note()} If that was the last target, finish with DONE."
            return (f"{how}{task.progress_note()} Back up {BACK_UP_M:g} m from the {target} (drive "
                    f"with distance_m {-BACK_UP_M:g}), then call look_around for the {task.next_target}.")
        if task.blocked_m is None:
            return (f"Not reached yet: the safety system has not stopped the car, so the {target} "
                    f"is not right in front of it. Call approach for the {target}: it drives until "
                    f"the safety system stops the car in front of it, or until the camera shows it "
                    f"right in front. Then call reached again. If you cannot see the {target}, call "
                    f"look_around.{task.progress_note()}")
        # Stopped in front of something else? Turned down once; asked again here, it counts.
        if target == task.target_now() and says_no(task.seen) and not task.doubted:
            task.doubted = True
            return (f"Not reached yet: the camera check says the thing in front of the car is not "
                    f"the {target}: \"{task.seen}\". Back up, then call look_around for the "
                    f"{target}.{task.progress_note()}")
        task.standing_at = target   # until the car moves away
        task.reached.append(target)
        task.next_target = next_target.strip().lower()
        forget_first_sightings(target)
        if not task.next_target:
            return f"Noted: {target}.{task.progress_note()} If that was the last target, finish with DONE."
        return (f"Noted: {target}.{task.progress_note()} Back up {BACK_UP_M:g} m from the {target} (drive "
                f"with distance_m {-BACK_UP_M:g}), then call look_around for the {task.next_target}.")

    @tool
    def remember(fact: str):
        """Save one short fact for later tasks, for example where you found something."""
        keep_fact(fact)
        return "Saved."

    return [drive, turn, look, look_around, explore, approach, reached, remember], start_task, memory
