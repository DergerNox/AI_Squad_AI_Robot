"""explore_report.py: a page about what the car saw while it drove around.

explore (picar_tools.py) stops a few times, and at every stop the camera looks to the left,
ahead and to the right while the model describes each picture. This puts all of it into one
HTML file: the things seen, the AI's summary, and every stop with how the car got there and its
three pictures with their descriptions. The pictures are inside the file, so it opens anywhere
and can be sent on as it is.

Reports go to ~/picar_reports (PICAR_REPORTS in .env: another folder, or 0 to switch them off),
with index.html: every report there, newest first. Nothing deletes them: the picture log wipes its
runs after a week, a report is kept.
"""

import base64
import glob
import html
import io
import os
import re

from PIL import Image

DEFAULT_FOLDER = "~/picar_reports"
OFF = ("0", "no", "false", "off")
SIDES = ("to the left", "ahead", "to the right")   # left to right, as the car sees them
INDEX = "index.html"
REPORT_NAME = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_explore\.html$")
INDEX_THINGS = 8   # things listed per report in the index
PICTURE_WIDTH = 480    # pixels: a report with 8 stops stays around 1 MB
PICTURE_QUALITY = 80   # JPEG

STYLE = """
:root { --text: #1d1d1f; --muted: #5f6368; --page: #f6f6f4; --card: #ffffff; --line: #dcdcd8;
        --link: #1a5fb4; }
@media (prefers-color-scheme: dark) {
  :root { --text: #ececec; --muted: #a8abb0; --page: #1b1c1e; --card: #26272a; --line: #3a3b3f;
          --link: #8ab4f8; }
}
a { color: var(--link); }
body { margin: 0; background: var(--page); color: var(--text);
       font: 16px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1100px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 1.6rem; margin: 0 0 4px; }
h2 { font-size: 1.15rem; margin: 0 0 4px; }
.muted { color: var(--muted); margin: 0 0 16px; }
section { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
          padding: 16px; margin: 0 0 16px; }
ul { margin: 8px 0 0; padding-left: 20px; columns: 2 280px; }
.views { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 12px; }
figure { margin: 0; }
img { width: 100%; height: auto; border-radius: 6px; display: block; }
figcaption { font-size: 0.92rem; margin-top: 6px; }
figcaption b { display: block; color: var(--muted); font-size: 0.78rem; letter-spacing: 0.04em;
               text-transform: uppercase; }
@media (max-width: 720px) { .views { grid-template-columns: 1fr; } }
"""


def jpeg_data(picture):
    """A tool picture ({"images": [base64 PNG]}) as a small JPEG data URI; "" if there is none."""
    if not picture or not picture.get("images"):
        return ""
    data = picture["images"][-1]
    data = data.split(",", 1)[1] if data.startswith("data:") else data
    image = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    if image.width > PICTURE_WIDTH:
        image = image.resize((PICTURE_WIDTH, round(image.height * PICTURE_WIDTH / image.width)))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=PICTURE_QUALITY)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


class ExploreReport:
    """folder: where the reports go; None: switched off (writes nothing)."""

    def __init__(self, folder=None):
        self.folder = os.path.expanduser(folder) if folder else None
        self.path, self.page = None, None

    @classmethod
    def from_env(cls, environ=None):
        """Switched off by PICAR_REPORTS=0; PICAR_REPORTS=<folder> puts them elsewhere."""
        environ = os.environ if environ is None else environ
        value = environ.get("PICAR_REPORTS", "").strip()
        if value.lower() in OFF:
            return cls(None)
        return cls(value or DEFAULT_FOLDER)

    def forget(self):
        """A new task: its answer belongs to no report yet."""
        self.path, self.page = None, None

    def write(self, task, when, stops, things, ended=""):
        """Write a report. task: what the user asked; when: a datetime (the start); stops: a list of
        {"how": how the car got there, "range": the distance reading (m, inf, None), "floor": the
        camera's free floor (m or None), "seen": [(side, words, picture)]}; things: what was seen;
        ended: why it stopped early ("" if it did not). Returns the file's path, or None."""
        if not self.folder:
            return None
        try:
            os.makedirs(self.folder, exist_ok=True)
            self.path = os.path.join(self.folder, f"{when:%Y-%m-%d_%H-%M-%S}_explore.html")
            for stop in stops:   # once, so adding the summary later does not convert them again
                stop["seen"] = [(side, words, jpeg_data(picture)) for side, words, picture in stop["seen"]]
            self.page = {"task": task, "when": when, "stops": stops, "things": things, "ended": ended,
                         "summary": ""}
            self.save()
            return self.path
        except Exception as error:   # a report must never stop a drive
            print(f"\n[report not saved: {error}]")
            self.forget()
            return None

    def add_summary(self, answer):
        """The AI's answer to the user, once the task is done (into the last report of the task)."""
        if not self.path or not self.page:
            return
        self.page["summary"] = re.sub(r"^\s*DONE\b[\s.:!,-]*", "", answer).strip()
        try:
            self.save()
        except Exception as error:
            print(f"\n[report not saved: {error}]")

    def save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(self.html())
        self.save_index()

    def save_index(self):
        """index.html: every report in the folder, newest first, read back from the reports."""
        rows = []
        for path in sorted(glob.glob(os.path.join(self.folder, "*_explore.html")), reverse=True):
            name = os.path.basename(path)
            if not REPORT_NAME.match(name):
                continue
            with open(path, encoding="utf-8") as f:
                page = f.read()
            def found(pattern):
                match = re.search(pattern, page, re.S)
                return match.group(1) if match else ""
            when = found(r"<title>What the car saw, ([^<]*)</title>")
            task, stops = found(r"task: &ldquo;(.*?)&rdquo;"), found(r"&middot; (\d+ stops?)</p>")
            early = " &middot; stopped early" if "<h2>Stopped early</h2>" in page else ""
            summary = found(r"<h2>The AI's summary</h2><p>(.*?)</p>")
            things = re.findall(r"<li>(.*?)</li>", page)   # already escaped in the report
            listed = ", ".join(things[:INDEX_THINGS]) + (", ..." if len(things) > INDEX_THINGS else "")
            rows.append(f'<section><h2><a href="{html.escape(name)}">{when or name}</a></h2>'
                        f'<p class="muted">task: &ldquo;{task}&rdquo; &middot; {stops}{early}</p>'
                        + (f"<p>{summary}</p>" if summary else "")
                        + (f'<p class="muted">seen: {listed}</p>' if listed else "") + "</section>")
        page = (f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
                f'<meta name="viewport" content="width=device-width, initial-scale=1">'
                f"<title>Explore reports</title><style>{STYLE}</style></head><body><main>"
                f"<h1>Explore reports</h1><p class=\"muted\">{len(rows)} reports, newest first</p>"
                + "\n".join(rows) + "</main></body></html>\n")
        with open(os.path.join(self.folder, INDEX), "w", encoding="utf-8") as f:
            f.write(page)

    def html(self):
        page, e = self.page, html.escape
        when = page["when"].strftime("%Y-%m-%d %H:%M")
        parts = [f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
                 f'<meta name="viewport" content="width=device-width, initial-scale=1">'
                 f"<title>What the car saw, {when}</title><style>{STYLE}</style></head><body><main>",
                 "<h1>What the car saw</h1>",
                 f'<p class="muted">{when} &middot; task: &ldquo;{e(page["task"] or "explore")}&rdquo; &middot; '
                 f'{len(page["stops"])} {"stop" if len(page["stops"]) == 1 else "stops"}</p>']
        if page["summary"]:
            parts.append(f'<section><h2>The AI\'s summary</h2><p>{e(page["summary"])}</p></section>')
        if page["things"]:
            parts.append("<section><h2>Things seen</h2><ul>"
                         + "".join(f"<li>{e(thing)}</li>" for thing in page["things"]) + "</ul></section>")
        if page["ended"]:
            parts.append(f'<section><h2>Stopped early</h2><p>{e(page["ended"])}</p></section>')
        for n, stop in enumerate(page["stops"], 1):
            facts = []
            if stop.get("range") is not None:
                reading = stop["range"]
                facts.append("distance sensor: nothing within 4 m" if reading == float("inf")
                             else f"distance sensor: {reading:.2f} m ahead")
            floors = ([f"{stop['floor']:.1f} m ahead"] if stop.get("floor") is not None else []) + [
                f"{metres:.1f} m to the {side}" for side, metres in (stop.get("sides") or {}).items()
                if metres is not None]
            if floors:
                facts.append("camera: empty floor about " + ", ".join(floors))
            if stop.get("in_the_way"):
                what, metres = stop["in_the_way"]
                facts.append(f"looking down: {what} {metres:.2f} m ahead, in the way")
            how = stop["how"] + (f" ({'; '.join(facts)})" if facts else "")
            seen = dict((side, (words, data)) for side, words, data in stop["seen"])
            figures = []
            for side in SIDES:
                if side not in seen:
                    continue
                words, data = seen[side]
                image = f'<img src="{data}" alt="{e(side)}">' if data else ""
                figures.append(f"<figure>{image}<figcaption><b>{e(side)}</b>{e(words)}</figcaption></figure>")
            parts.append(f'<section><h2>Stop {n}</h2><p class="muted">{e(how)}</p>'
                         f'<div class="views">{"".join(figures)}</div></section>')
        parts.append("</main></body></html>\n")
        return "\n".join(parts)
