# Twin checks with stand-ins

Scripts that drive the Gazebo twin with stand-ins instead of the real model. They test
the tools and the driving, not how well the real model sees. pytest skips this folder.

| File | What it is |
|---|---|
| `color_vision.py` | Answers the tools' picture questions by colour (red, blue, yellow), bounding boxes too; the empty floor ahead (the twin's floor is light wood, its walls grey), which side has more floor, and short descriptions ("a red box is near, while white walls are far") |
| `fake_ollama_obedient.py` | Ollama stand-in on 127.0.0.1:11434: its chat model does what the last tool result says; for "drive around ..." it calls `explore` (`FAKE_EXPLORE_STOPS`, default 4) and answers with what it saw |
| `test_approach_tools.py` | `approach` from six starts, with where the car really ended (from Gazebo) |
| `test_explore_tools.py` | `explore` from five starts: its moves, the report, and from Gazebo how close the car came to the walls and objects and how much of the room it crossed (`EXPLORE_STARTS=1,4` for some starts only) |
| `test_approach_agent.py` | The whole agent on one task |

`test_approach_tools.py` and `fake_ollama_obedient.py` need the `approach` tool (in
`picar_tools.py` since 3 November), `test_explore_tools.py` the `explore` tool (since 25 November).

## Run

The twin must be running (`ros2 launch picar_gazebo sim.launch.py`). In a second terminal,
from the `picar_agent` folder:

```bash
source /opt/ros/jazzy/setup.bash && source ~/picar_ws/install/setup.bash
source ~/rai_venv/bin/activate

python3 test/twin/test_approach_tools.py .
```

The whole agent, with the stand-in model instead of Ollama (stop the real one first,
both use port 11434; or put the stand-in on another port, as needed when WSL runs in mirrored
mode and the Windows Ollama holds 11434: `FAKE_OLLAMA_PORT=11435` for the stand-in and
`PICAR_BASE_URL=http://127.0.0.1:11435` for the agent):

```bash
python3 test/twin/fake_ollama_obedient.py /tmp/requests.jsonl "red box,yellow box" &
python3 test/twin/test_approach_agent.py . "drive to the red box, then the yellow box"
kill %1
```

`/tmp/requests.jsonl` logs every step the stand-in model took.

explore from five starts, 6 stops each (reports into the folder given, not ~/picar_reports):

```bash
PICAR_REPORTS=/tmp/twin_reports python3 test/twin/test_explore_tools.py . 6
```

Results on 2026-11-28: no touches (closest 0.11-0.19 m), about 35 s per start, 1.3-2.0 m from the
start; the twin's floor colour was changed to light wood that day (the camera floor check could not
tell the old grey floor from the grey walls). On 2026-11-29, with 8 stops, path memory and the check of
the side a turn sweeps into: no touches (closest 0.16 m), about 50 s per start, 4-7 of the room's 36
squares of 0.5 m crossed (4 without path memory).
