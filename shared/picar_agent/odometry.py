"""odometry.py: where the car thinks it is, from its own moves, and where a turn would take it.

The car has no wheel encoders: the tools know how far each move went from its time and speed,
and how much it turned from the steering (car.turn_deg_per_m at full steering). Adding the moves
up gives a rough position (metres, x ahead and y to the left of where the task started) and
heading (degrees, positive = left). It drifts, but over one explore (a few metres) it is good
enough to tell "this turn leads back to where I have been" from "this one leads somewhere new".
Never Gazebo's or any outside position: only the car's own idea of how it moved.
"""

import math


def advance(pose, driven, turned_deg):
    """The pose (x, y, heading_deg) after driving `driven` metres (negative: reversing) along an
    arc that changed the heading by turned_deg."""
    x, y, heading = pose
    start, turn = math.radians(heading), math.radians(turned_deg)
    if abs(turn) < 1e-6:   # straight
        return x + driven * math.cos(start), y + driven * math.sin(start), heading
    radius = driven / turn
    return (x + radius * (math.sin(start + turn) - math.sin(start)),
            y - radius * (math.cos(start + turn) - math.cos(start)),
            heading + turned_deg)


def turn_probe(pose, angle_deg, turn_deg_per_m, probe_m):
    """Where the car would look after a forward turn by angle_deg: the end of the turn's arc and
    then probe_m further along the new heading."""
    end = advance(pose, abs(angle_deg) / turn_deg_per_m, angle_deg)
    return ahead_probe(end, probe_m)


def ahead_probe(pose, probe_m):
    """The point probe_m straight ahead."""
    x, y, heading = pose
    return x + probe_m * math.cos(math.radians(heading)), y + probe_m * math.sin(math.radians(heading))


def novelty(point, visited):
    """How far a point is from the nearest place the car has been (inf if it has been nowhere)."""
    return min((math.hypot(point[0] - vx, point[1] - vy) for vx, vy in visited), default=math.inf)
