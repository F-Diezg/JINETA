"""Film recordings in the viewer: a video made of shots (phase 17).

The viewer draws the laps; a film is the same page stepped one picture at a
time (`/?film`: it draws nothing by itself, `window.tribuna.film(dt, view)`
moves its clock by dt and draws with the film's camera), photographed by a
browser driven from here (Playwright, with the computer's own Chrome or
Edge), and the pictures joined by ffmpeg. A shot is a recording (or a card
of text) for some seconds, from a moving camera, with a caption under it;
the cards and captions are plain HTML over the page.

    shots = [Shot(4, card=("Jineta", "a drone file and a course file in")),
             Shot(8, recording, keys=orbit(centre, 9, 5, 200, 240, 8),
                  caption="The teacher's path")]
    frames = film(shots, Path("out/frames"))
    encode(Path("out/frames"), Path("out/demo.mp4"))

Neither Playwright nor ffmpeg is a requirement of Jineta: `pip install
playwright` and ffmpeg on the PATH are needed only to film. The camera's
path, the shots' timing and the cards are computed here without them (and
tested without them).

Coordinates are NED (x North, y East, z down, metres), as the viewer draws.
"""

import html
import shutil
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import numpy.typing as npt

from jineta.picadero.recording import Recording

FPS = 30
SIZE = (1280, 720)  # pixels of a picture
READY_SECONDS = 30.0  # a recording not drawn by then is an error


@dataclass(frozen=True)
class Key:
    """Where the camera is at a moment of a shot [s]: its position and the
    point it looks at (NED [m])."""

    time: float
    position: tuple[float, float, float]
    target: tuple[float, float, float]


def ease(u: npt.ArrayLike) -> np.ndarray:
    """Smoothstep, 3u^2 - 2u^3 on [0, 1] (clipped): the camera leaves a key
    and arrives at the next with no speed, so a cut between moves does not
    jerk."""
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def view_at(keys: Sequence[Key], t: float) -> tuple[np.ndarray, np.ndarray]:
    """The camera at time t of a shot: between the two keys around it, eased
    (the first key before them all, the last after); (position, target)."""
    if not keys:
        raise ValueError("a camera needs at least one key")
    times = [k.time for k in keys]
    if any(b < a for a, b in pairwise(times)):
        raise ValueError("the keys must be in time order")
    if t <= keys[0].time:
        return np.array(keys[0].position, float), np.array(keys[0].target, float)
    for a, b in pairwise(keys):
        if t <= b.time:
            span = b.time - a.time
            u = float(ease((t - a.time) / span)) if span > 0 else 1.0
            position = (1 - u) * np.array(a.position) + u * np.array(b.position)
            target = (1 - u) * np.array(a.target) + u * np.array(b.target)
            return position, target
    return np.array(keys[-1].position, float), np.array(keys[-1].target, float)


def orbit(
    target: npt.ArrayLike,
    radius: float,
    height: float,
    start_deg: float,
    end_deg: float,
    seconds: float,
    steps: int = 24,
) -> list[Key]:
    """Keys of a camera turning round `target` at `radius` metres across and
    `height` metres above it (NED: up is -z), from the bearing `start_deg` to
    `end_deg` (degrees from North towards East) in `seconds`, at an even
    rate (`steps` keys; eased only at its two ends)."""
    if radius <= 0.0 or seconds <= 0.0 or steps < 1:
        raise ValueError("an orbit needs radius > 0, seconds > 0, steps >= 1")
    centre = np.asarray(target, dtype=float)
    keys = []
    # Even in angle; the ease between keys then slows it only at the ends.
    for k in range(steps + 1):
        u = k / steps
        bearing = np.radians(start_deg + (end_deg - start_deg) * u)
        offset = np.array([np.cos(bearing), np.sin(bearing), 0.0]) * radius
        position = centre + offset + np.array([0.0, 0.0, -height])
        keys.append(Key(seconds * u, tuple(position), tuple(centre)))
    return keys


@dataclass(frozen=True)
class Shot:
    """`seconds` of a film: a recording played from its lap clock `start` at
    `speed` (x real time), from the camera `keys`, with `caption` under it
    (and its teacher's path shown or not: `plan`); or, with `card` (a title
    and lines under it), a card of text and no recording."""

    seconds: float
    recording: Recording | Path | None = None
    keys: tuple[Key, ...] = ()
    caption: str = ""
    card: tuple[str, ...] = ()
    start: float = 0.0
    speed: float = 1.0
    plan: bool = True
    hitbox: bool = False

    def __post_init__(self) -> None:
        if not self.seconds > 0.0:
            raise ValueError("a shot lasts more than 0 s")
        if (self.recording is None) == (not self.card):
            raise ValueError("a shot is a recording or a card, one of them")
        if self.recording is not None and not self.keys:
            raise ValueError("a recording's shot needs its camera keys")
        object.__setattr__(self, "keys", tuple(self.keys))
        object.__setattr__(self, "card", tuple(self.card))


def frame_count(seconds: float, fps: int = FPS) -> int:
    """Pictures in a shot: its length rounded to whole pictures (at least
    one)."""
    return max(1, round(seconds * fps))


def card_html(lines: Sequence[str], size: tuple[int, int] = SIZE) -> str:
    """A card: the first line as a title, the others under it (escaped)."""
    title, *rest = [html.escape(line) for line in lines]
    body = "".join(f"<p>{line}</p>" for line in rest)
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
html, body {{ margin: 0; width: {size[0]}px; height: {size[1]}px; }}
body {{ background: #0b0f15; color: #d8dee9; display: flex; flex-direction: column;
  justify-content: center; padding: 0 110px; box-sizing: border-box;
  font-family: Inter, "Segoe UI", sans-serif; }}
h1 {{ font-size: 54px; font-weight: 700; letter-spacing: 0.02em; margin: 0 0 26px;
  color: #ff9f1c; }}
p {{ font-size: 27px; line-height: 1.45; margin: 6px 0; }}
p code, p b {{ font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace; }}
</style></head><body><h1>{title}</h1>{body}</body></html>"""


CAPTION_CSS = """
#film-caption { position: fixed; left: 50%; bottom: 34px; transform: translateX(-50%);
  max-width: 82%; padding: 12px 22px; border-radius: 10px;
  background: rgba(11, 15, 21, 0.78); color: #e8edf5; text-align: center;
  font: 500 23px/1.4 Inter, "Segoe UI", sans-serif; }
#film-caption:empty { display: none; }
#film-brand { position: fixed; left: 26px; top: 20px; color: #ff9f1c;
  font: 700 18px Inter, "Segoe UI", sans-serif; letter-spacing: 0.08em; }
"""


def film(
    shots: Sequence[Shot],
    folder: Path,
    fps: int = FPS,
    size: tuple[int, int] = SIZE,
    browser: str | None = None,
    say=print,
) -> list[Path]:
    """Photograph every shot into `folder` (JPEG pictures numbered in order);
    returns their paths. `browser`: Chrome's or Edge's executable (by
    default Playwright's "chrome" channel)."""
    from playwright.sync_api import sync_playwright

    from tribuna.server import start

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pictures: list[Path] = []
    with sync_playwright() as playwright:
        options: dict = {"args": ["--use-angle=swiftshader", "--no-proxy-server"]}
        if browser:
            options["executable_path"] = browser
        else:
            options["channel"] = "chrome"
        engine = playwright.chromium.launch(**options)
        page = engine.new_page(viewport={"width": size[0], "height": size[1]})
        for number, shot in enumerate(shots, 1):
            say(f"shot {number} of {len(shots)}: {shot.seconds:g} s")
            count = frame_count(shot.seconds, fps)
            if shot.card:
                page.set_content(card_html(shot.card, size))
                still = folder / "card.jpg"
                page.screenshot(path=still, type="jpeg", quality=92)
                for _ in range(count):
                    pictures.append(_copy(still, folder, len(pictures)))
                continue
            server, url = start(shot.recording)
            try:
                page.goto(url + "?film")
                page.add_style_tag(content=CAPTION_CSS)
                page.evaluate(
                    """caption => {
                      const c = document.createElement("div");
                      c.id = "film-caption"; c.textContent = caption;
                      const b = document.createElement("div");
                      b.id = "film-brand"; b.textContent = "JINETA";
                      document.body.append(c, b);
                    }""",
                    shot.caption,
                )
                _wait_drawn(page, shot)
                for k in range(count):
                    t = k / fps
                    position, target = view_at(shot.keys, t)
                    view = {"position": position.tolist(), "target": target.tolist()}
                    page.evaluate(
                        "([dt, view]) => window.tribuna.film(dt, view)",
                        [0.0 if k == 0 else shot.speed / fps, view],
                    )
                    path = folder / f"{len(pictures):06d}.jpg"
                    page.screenshot(path=path, type="jpeg", quality=92)
                    pictures.append(path)
            finally:
                server.shutdown()
        engine.close()
    return pictures


def _copy(still: Path, folder: Path, index: int) -> Path:
    path = folder / f"{index:06d}.jpg"
    shutil.copyfile(still, path)
    return path


def _wait_drawn(page, shot: Shot) -> None:
    """Step the page with no time until the recording's drones are drawn,
    then move its clock to the shot's start and set what it shows."""
    deadline = time.monotonic() + READY_SECONDS
    while not page.evaluate("() => window.tribuna.film && window.tribuna.film(0)"):
        if time.monotonic() > deadline:
            raise RuntimeError("the viewer did not draw the recording")
        page.wait_for_timeout(100)
    page.evaluate(
        """([start, plan, hitbox]) => {
          const t = window.tribuna;
          t.state.player.seek(start);
          t.showPlan(plan);
          t.showHitbox(hitbox);
        }""",
        [shot.start, shot.plan, shot.hitbox],
    )


def encode(folder: Path, out: Path, fps: int = FPS) -> None:
    """Join the pictures of `folder` into an H.264 video."""
    pattern = str(Path(folder) / "%06d.jpg")
    _ffmpeg(
        "-framerate", str(fps), "-i", pattern, "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out),
    )  # fmt: skip


def gif(video: Path, out: Path, start: float, seconds: float, width: int = 800):
    """A looping GIF of `seconds` of a video from `start` [s]: 12 pictures a
    second, `width` pixels wide, its own palette of 128 colours."""
    graph = (
        f"fps=12,scale={width}:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=128:stats_mode=diff[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
    )
    _ffmpeg(
        "-ss", f"{start:.3f}", "-t", f"{seconds:.3f}", "-i", str(video),
        "-vf", graph, "-loop", "0", str(out),
    )  # fmt: skip


def _ffmpeg(*args: str) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is not on the PATH")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", *args], check=True)
