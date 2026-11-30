"""car_config.py: what the agent knows about the car it drives, from the car's settings file.

The agent reads the same YAML file as picar_base, so the two always agree. PICAR_CONFIG
in .env chooses it:
    sim   the Gazebo twin:   picar_base/config/sim.yaml   (the default)
    car   the real PiCar-B:  picar_car/config/car.yaml
    or the path of another settings file.

From the file's picar_base section it takes the speed, the limits and the stop distance.
Its picar_agent section holds what only the AI needs: how the car is described, its
size, how sharply it turns, the camera, and how far away the floor is in the picture,
and the motor power it drives with forward and in reverse (both picar_base's max_speed
when left out), with the speeds measured at those powers (else full_speed_mps x power), and
the longest step approach drives between two looks (else the longest drive), and the power
and speed of turns (drives at three quarters of full steering or more; else the forward ones).
"""

import os
from dataclasses import dataclass

import yaml

# The short names for PICAR_CONFIG: package, and the file in its share folder
NAMED_FILES = {
    "sim": ("picar_base", "config/sim.yaml"),
    "car": ("picar_car", "config/car.yaml"),
}

# Read from the picar_base section (picar_base uses the same values)
BASE_NUMBERS = ("full_speed_mps", "max_speed", "max_move_s", "max_steering_deg",
                "max_pan_deg", "max_tilt_deg", "obstacle_stop_m")
# Read from the picar_agent section
AGENT_NUMBERS = ("length_m", "width_m", "turn_deg_per_m", "head_deg_per_s",
                 "camera_height_m", "camera_fov_deg")


class CarConfigError(Exception):
    """The settings file is missing or incomplete. The message says what to fix."""


@dataclass(frozen=True)
class Car:
    file: str                 # where these settings came from
    description: str          # "a simulated Adeept PiCar-B in a room in Gazebo"
    speed_mps: float          # driving speed forward: full_speed_mps x power
    power: float              # motor power forward, a fraction of full power
    reverse_speed_mps: float  # driving speed in reverse: full_speed_mps x reverse_power
    reverse_power: float      # motor power in reverse (slower: the car cannot see behind it)
    max_speed: float          # picar_base's power limit; /picar/move speeds are fractions of it
    max_move_s: float         # picar_base stops every move after this long
    max_steering_deg: float
    max_pan_deg: float
    max_tilt_deg: float
    stop_distance_m: float    # the safety stop: obstacle_stop_m
    length_m: float
    width_m: float
    turn_deg_per_m: float     # heading change per metre at full steering
    head_deg_per_s: float     # how fast the camera head turns
    camera_height_m: float
    camera_fov_deg: float     # how wide the picture is
    floor: tuple              # (row, distance_m) pairs: see floor_rows in sim.yaml
    own_parts: str            # what the camera may see of the car itself
    camera_topic: str = "/camera/image_raw"   # .../compressed: JPEGs (the real car, over Wi-Fi)
    approach_step_m: float = None   # approach's longest step between two looks; None: max_drive_m
    camera_to_front_m: float = 0.0  # how far the camera sits behind the front of the car (the bumper)
    # Turns (steering of TURNING x max_steering_deg or more): at full lock the real car's wheels
    # barely roll at the forward power (2026-11-24). None: the forward power and speed.
    turn_power: float = None
    turn_speed_mps: float = None
    floor_measured: bool = True   # False: the floor table is a guess, so the AI is not told it
    # How long the motors take to get the car rolling: every move is this much longer, and the
    # first part of it does not count as distance. The real car: a 0.2 s drive moved it 4 mm,
    # 0.5 s 5 cm, 0.7 s about 10 cm (2026-11-24). The twin's motors start at once: 0.
    start_lag_s: float = 0.0
    # The camera's real tilt when the head is set to look down (picar_tools.DOWN_TILT_DEG, -30): the real car's
    # head tilts less than it is told (calibrated with a basket, 2026-11-30). None: as set (the twin).
    down_tilt_deg: float = None

    @property
    def max_drive_m(self):
        """The longest drive in one move (picar_base's longest move, less the start-up)."""
        return self.speed_mps * (self.max_move_s - self.start_lag_s)

    @property
    def approach_max_m(self):
        """The longest step approach drives before it looks again."""
        return min(self.max_drive_m, self.approach_step_m or self.max_drive_m)


def metres(value):
    """A distance for the AI's texts, as exact as the tools use it: 0.66, not 0.7."""
    return f"{round(value, 2):g}"


def ros_share(package):
    """The package's share folder, from the sourced ROS workspaces."""
    from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
    try:
        return get_package_share_directory(package)
    except PackageNotFoundError:
        raise CarConfigError(f"package '{package}' is not built or not sourced") from None


def config_file(spec, share=ros_share):
    """sim, car or a file path -> the settings file's path."""
    if spec in NAMED_FILES:
        package, path = NAMED_FILES[spec]
        return os.path.join(share(package), path)
    return os.path.abspath(os.path.expanduser(spec))


def load_car(spec=None, share=ros_share):
    """The car from its settings file. spec: sim, car or a path; empty: PICAR_CONFIG, else sim."""
    spec = (spec or os.environ.get("PICAR_CONFIG", "")).strip() or "sim"
    path = config_file(spec, share)
    try:
        with open(path, encoding="utf-8") as f:
            settings = yaml.safe_load(f) or {}
    except OSError as error:
        raise CarConfigError(f"cannot read the car's settings {path}: {error.strerror}") from None
    except yaml.YAMLError as error:
        raise CarConfigError(f"{path} is not valid YAML: {error}") from None

    base = section(settings, "picar_base", path)
    agent = section(settings, "picar_agent", path)
    numbers = {name: number(base, name, f"{path}: picar_base") for name in BASE_NUMBERS}
    numbers.update({name: number(agent, name, f"{path}: picar_agent") for name in AGENT_NUMBERS})

    rows = number_list(agent, "floor_rows", path)
    distances = number_list(agent, "floor_distances_m", path)
    if len(rows) != len(distances):
        raise CarConfigError(f"{path}: picar_agent's floor_rows and floor_distances_m "
                             f"need the same number of values ({len(rows)} and {len(distances)})")

    full, most = numbers["full_speed_mps"], numbers["max_speed"]
    power = optional_power(agent, "forward_power", most, path)
    reverse_power = optional_power(agent, "reverse_power", most, path)
    # Measured speeds win: the real car's motors do not turn below about 25 % duty, so speed is
    # far from proportional to power (2026-11-17)
    speed = optional_speed(agent, "forward_speed_mps", full * power, path)
    reverse_speed = optional_speed(agent, "reverse_speed_mps", full * reverse_power, path)
    turn_power = optional_power(agent, "turn_power", most, path) if "turn_power" in agent else power
    turn_speed = optional_speed(agent, "turn_speed_mps", full * turn_power if "turn_power" in agent else speed,
                                path)

    return Car(
        file=path,
        description=text(agent, "description", path),
        speed_mps=speed,
        power=power,
        reverse_speed_mps=reverse_speed,
        reverse_power=reverse_power,
        max_speed=most,
        max_move_s=numbers["max_move_s"],
        max_steering_deg=numbers["max_steering_deg"],
        max_pan_deg=numbers["max_pan_deg"],
        max_tilt_deg=numbers["max_tilt_deg"],
        stop_distance_m=numbers["obstacle_stop_m"],
        length_m=numbers["length_m"],
        width_m=numbers["width_m"],
        turn_deg_per_m=numbers["turn_deg_per_m"],
        head_deg_per_s=numbers["head_deg_per_s"],
        camera_height_m=numbers["camera_height_m"],
        camera_fov_deg=numbers["camera_fov_deg"],
        floor=tuple(zip(rows, distances)),
        own_parts=text(agent, "own_parts", path),
        camera_topic=topic(agent, "camera_topic", path, Car.camera_topic),
        approach_step_m=optional_length(agent, "approach_step_m", path),
        camera_to_front_m=optional_length(agent, "camera_to_front_m", path) or 0.0,
        turn_power=turn_power,
        turn_speed_mps=turn_speed,
        floor_measured=optional_flag(agent, "floor_measured", True, path),
        start_lag_s=start_lag(agent, numbers["max_move_s"], path),
        down_tilt_deg=optional_down_tilt(agent, path),
    )


def section(settings, node, path):
    """A node's parameters: settings[node]["ros__parameters"]."""
    params = (settings.get(node) or {}).get("ros__parameters") if isinstance(settings, dict) else None
    if not isinstance(params, dict):
        raise CarConfigError(f"{path} has no {node} section ({node}: ros__parameters: ...)")
    return params


def number(params, name, where):
    value = params.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        found = "" if value is None else f", not {value!r}"
        raise CarConfigError(f"{where} needs {name}: a number{found}")
    return float(value)


def optional_power(params, name, most, path):
    """A motor power (fraction of full power) from the picar_agent section: more than 0 and
    at most picar_base's max_speed, which is also the value when it is left out."""
    value = params.get(name, most)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= most:
        raise CarConfigError(f"{path}: picar_agent's {name} must be a number more than 0 and at "
                             f"most picar_base's max_speed ({most:g}), not {value!r}")
    return float(value)


def optional_speed(params, name, default, path):
    """A measured speed in m/s from the picar_agent section, more than 0; default if left out."""
    value = params.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise CarConfigError(f"{path}: picar_agent's {name} must be a speed in m/s, more than 0, "
                             f"not {value!r}")
    return float(value)


def start_lag(params, max_move_s, path):
    """start_lag_s from the picar_agent section: 0 or more, less than half of max_move_s."""
    value = params.get("start_lag_s", 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < max_move_s / 2:
        raise CarConfigError(f"{path}: picar_agent's start_lag_s must be seconds, 0 or more and less than "
                             f"half of picar_base's max_move_s ({max_move_s:g}), not {value!r}")
    return float(value)


def optional_flag(params, name, default, path):
    """true or false from the picar_agent section; default if left out."""
    value = params.get(name, default)
    if not isinstance(value, bool):
        raise CarConfigError(f"{path}: picar_agent's {name} must be true or false, not {value!r}")
    return value


def optional_down_tilt(params, path):
    """picar_agent's down_tilt_deg: a tilt below the horizon (-90 to 0 degrees); None if left out."""
    value = params.get("down_tilt_deg")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not -90 < value < 0:
        raise CarConfigError(f"{path}: picar_agent's down_tilt_deg must be degrees below the horizon (-90 to 0), "
                             f"not {value!r}")
    return float(value)


def optional_length(params, name, path):
    """A length in metres from the picar_agent section, more than 0; None if left out."""
    value = params.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise CarConfigError(f"{path}: picar_agent's {name} must be a length in metres, more than 0, "
                             f"not {value!r}")
    return float(value)


def number_list(params, name, path):
    values = params.get(name)
    if not values or not isinstance(values, list) or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        raise CarConfigError(f"{path}: picar_agent needs {name}: a list of numbers")
    return [float(v) for v in values]


def text(params, name, path):
    value = params.get(name)
    if not value or not isinstance(value, str):
        raise CarConfigError(f"{path}: picar_agent needs {name}: a text")
    return value.strip()


def topic(params, name, path, default):
    """An optional ROS topic name (default if missing)."""
    value = params.get(name, default)
    if not isinstance(value, str) or not value.startswith("/"):
        raise CarConfigError(f"{path}: picar_agent's {name} must be a topic like {default}, "
                             f"not {value!r}")
    return value.strip()
