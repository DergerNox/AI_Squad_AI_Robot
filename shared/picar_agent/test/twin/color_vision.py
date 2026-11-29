"""A stand-in for the vision model in tests: answers the tools' picture questions by colour.

It sees the twin's red, blue and yellow objects exactly, and the twin's light wood floor (the
walls are grey), so a test measures how the tools drive, not how well a real model sees.
"""
import base64
import io

import re

import numpy as np
from PIL import Image

COLOURS = {
    "red": lambda r, g, b: (r > 60) & (r > 2 * g) & (r > 2 * b),
    "blue": lambda r, g, b: (b > 60) & (b > 1.6 * r) & (b > 1.3 * g),
    "yellow": lambda r, g, b: (r > 90) & (g > 90) & (b < 0.6 * np.minimum(r, g)),
}


def pixels(b64):
    if b64.startswith("data:"):
        b64 = b64.split(",", 1)[1]
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")).astype(int)


def mask_for(question, b64):
    colour = next((c for c in COLOURS if c in question.lower()), None)
    if colour is None:
        return None, None
    px = pixels(b64)
    return colour, COLOURS[colour](px[..., 0], px[..., 1], px[..., 2])


TWIN_OBJECTS = {"red": "red box", "blue": "blue cylinder", "yellow": "yellow box"}


def box(mask, label):
    """A bounding box around the mask's pixels, as qwen3-vl writes it (0 to 1000), or [] if
    there are too few of them."""
    if mask.sum() < 40:
        return "[]"
    rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    height, width = mask.shape
    x1, x2 = round(1000 * cols.min() / width), round(1000 * (cols.max() + 1) / width)
    y1, y2 = round(1000 * rows.min() / height), round(1000 * (rows.max() + 1) / height)
    return f'[{{"bbox_2d": [{x1}, {y1}, {x2}, {y2}], "label": "{label}"}}]'


def floor_mask(px):
    """The twin's light wood floor (shadows too): reddish brown, not grey (walls), not an object."""
    r, g, b = px[..., 0], px[..., 1], px[..., 2]
    return (r - b > 25) & (g - b > 10) & (r >= g) & ~COLOURS["red"](r, g, b) & ~COLOURS["yellow"](r, g, b)


def floor_top(px):
    """How far up the picture the empty floor reaches straight ahead, as a fraction from the top (1.0:
    none): in every column of the middle third, from the bottom up to the first thing on it (three
    pixels in a row that are not floor); the nearest thing counts."""
    height, width = px.shape[:2]
    floor = floor_mask(px)[:, width // 3: 2 * width // 3]
    blocked = ~floor[:-2] & ~floor[1:-1] & ~floor[2:]   # row i and the two below it are not floor
    top = 0.0
    for column in range(floor.shape[1]):
        rows = np.where(blocked[:, column])[0]
        top = max(top, (rows.max() + 3) / height if rows.size else 0.0)
    return min(top, 1.0)


def free_floor(b64):
    """picar_tools' FLOOR question: a box of the empty floor in front, from the bottom edge up to the
    first thing standing on it; [] if something reaches the bottom edge."""
    top = floor_top(pixels(b64))
    if top >= 0.99:
        return "[]"
    return f'[{{"bbox_2d": [0, {round(1000 * top)}, 1000, 1000], "label": "empty floor"}}]'


def freer(first, second):
    """picar_tools' FREER question: the picture with more empty floor in its lower half."""
    def floor_share(b64):
        px = pixels(b64)
        return floor_mask(px[px.shape[0] // 2:]).mean()
    return "first" if floor_share(first) >= floor_share(second) else "second"


def describe(b64):
    """picar_tools' DESCRIBE question, in the real model's way: "red box, near; white wall, far" (walls
    too: the real model lists them now and then). Near: the thing reaches below 80 % of the picture's
    height (about 0.6 m)."""
    px = pixels(b64)
    height = px.shape[0]
    things = []
    for colour, is_colour in COLOURS.items():
        mask = is_colour(px[..., 0], px[..., 1], px[..., 2])
        if mask.sum() >= 40:
            bottom = (np.where(mask.any(axis=1))[0].max() + 1) / height
            things.append(f"{TWIN_OBJECTS[colour]}, {'near' if bottom >= 0.8 else 'far'}")
    things.append(f"white wall, {'near' if floor_top(px) >= 0.8 else 'far'}")
    return "; ".join(things)


def standing(b64):
    """picar_tools' STANDING question (asked looking down): a box around each coloured object and one around
    any wall in sight (grey: neither floor nor an object)."""
    px = pixels(b64)
    boxes = []
    objects = np.zeros(px.shape[:2], bool)
    for colour, is_colour in COLOURS.items():
        mask = is_colour(px[..., 0], px[..., 1], px[..., 2])
        objects |= mask
        found = box(mask, TWIN_OBJECTS[colour])
        if found != "[]":
            boxes.append(found[1:-1])
    wall = ~floor_mask(px) & ~objects
    if wall.sum() >= 200:
        boxes.append(box(wall, "wall")[1:-1])
    return "[" + ", ".join(boxes) + "]"


def answer(question, images):
    """The answer to one picture question; images: the picture (base64), or a list of them (the
    question is about the last one; FREER compares the first and the last)."""
    images = images if isinstance(images, list) else [images]
    b64 = images[-1]
    if question.startswith("Locate the empty floor"):
        return free_floor(b64)
    if "a small robot car could bump into" in question:
        return standing(b64)
    if question.startswith("Both pictures are from") and "more empty floor" in question:
        return freer(images[0], images[-1])
    if "Name the main things" in question:
        return describe(b64)
    located = re.match(r"Locate the (\w+) ", question)
    if located:   # picar_tools.LOCATE: a box around the colour asked about
        colour = located.group(1)
        if colour not in COLOURS:
            return "[]"
        px = pixels(b64)
        return box(COLOURS[colour](px[..., 0], px[..., 1], px[..., 2]), TWIN_OBJECTS.get(colour, colour))
    named = re.search(r"What is the (\w+) thing", question)
    if named:   # naming a sighting (picar_tools.NAME_IT; its examples name other colours)
        return TWIN_OBJECTS.get(named.group(1), f"{named.group(1)} object")
    colour, mask = mask_for(question, b64)
    if mask is None:
        return "white wall"
    width = mask.shape[1]
    if "the same" in question and "Is it the" not in question:   # picar_tools.SAME: a cut-out
        return "yes" if mask.mean() > 0.08 else "no"
    if "Is it the" in question:   # what the car has stopped in front of
        middle = mask[:, width // 3: 2 * width // 3]
        return f"yes, {colour} object" if middle.mean() > 0.08 else "no, white wall"
    if mask.sum() < 40:
        return "no"
    cols = np.where(mask.any(axis=0))[0]
    centre = (cols.min() + cols.max()) / 2
    if centre < width / 3:
        return "left"
    if centre > 2 * width / 3:
        return "right"
    return "middle"


class ColourVision:
    """Has the same invoke() as a LangChain chat model, for make_picar_tools(vision=...)."""

    def __init__(self):
        self.calls = 0

    def invoke(self, messages, config=None):
        self.calls += 1
        message = messages[0]
        question = message.content if isinstance(message.content, str) else " ".join(
            part.get("text", "") for part in message.content if isinstance(part, dict))
        # with two pictures (a first sighting, then the picture now) the question is about the last
        return type("Answer", (), {"content": answer(question, list(message.images))})()
