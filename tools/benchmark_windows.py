"""Repeat the X500 Quick training while the live viewer draws its teacher."""

import argparse
import csv
import os
import shutil
import statistics
import time
from pathlib import Path

from estribo.jobs import Job
from taller.folders import numbered
from taller.results import PRESETS
from tribuna.server import start

ROOT = Path(__file__).resolve().parents[1]
COUNTS = (4, 8, 16)

# Replay the same 64 teacher laps throughout learning. Count animation frame
# intervals only with all models loaded and the page in the foreground.
SAMPLE = """() => {
  const sample = window.bench = {times:[], hidden:false};
  let previous;
  function tick(now) {
    requestAnimationFrame(tick);
    const v=window.tribuna;
    if (!v?.engine || !v?.feed?.player) return;
    const player=v.feed.player;
    if(player.index>0) player.first();
    if(document.hidden) sample.hidden=true;
    if(!v.engine.ready || v.engine.drones.length!==64 ||
       !v.engine.drones.every(d=>d.model==="x500") || document.hidden) {
       previous=null;
       return;
    }
    if(previous!=null && now>previous) sample.times.push(now-previous);
    previous=now;
  }
  requestAnimationFrame(tick);
}"""


def browser_path():
    for name in ("msedge", "chrome", "chromium", "google-chrome"):
        exe = shutil.which(name)
        if exe:
            return exe
    for key in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        for rel in (
            "Microsoft/Edge/Application/msedge.exe",
            "Google/Chrome/Application/chrome.exe",
        ):
            path = Path(os.environ.get(key, "")) / rel
            if path.is_file():
                return str(path)
    raise RuntimeError("Install Edge or Chrome for the live benchmark.")


def schedule(repeats):
    for i in range(repeats):
        order = COUNTS if i % 2 == 0 else reversed(COUNTS)
        for count in order:
            yield i + 1, count


def metrics(frames):
    intervals = frames["times"]
    if frames["hidden"] or len(intervals) < 2:
        raise RuntimeError("Keep the full viewer visible with all 64 X500s.")
    return dict(
        frames=len(intervals),
        fps=round(1000 / statistics.mean(intervals), 2),
        p95_ms=round(sorted(intervals)[(95 * len(intervals) - 1) // 100], 2),
    )


def trial(browser, out, workers):
    server, url = start(out)
    job = Job()
    page = None
    try:
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        page.goto(url + "#/run")
        page.evaluate(SAMPLE)
        job.start(
            out,
            course_file=ROOT / "courses/first_course.yaml",
            drone_file=ROOT / "drones/x500.yaml",
            steps=PRESETS["Quick"],
            workers=workers,
            seed=0,
        )
        while (result := job.status())["active"]:
            if page.is_closed():
                raise RuntimeError("Viewer closed")
            time.sleep(0.5)
        if result["stage"] != "completed":
            raise RuntimeError(result.get("error", result["stage"]))
        return dict(
            workers=workers,
            steps=result["steps"],
            seconds=round(result["elapsed"], 2),
            finished=result["policy"]["finished"],
            **metrics(page.evaluate("window.bench")),
        )
    finally:
        job.shutdown()
        server.shutdown()
        server.server_close()
        if page and not page.is_closed():
            page.close()


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Choose at least one repeat.")
    base = numbered(ROOT / "runs/benchmark19")
    base.mkdir(parents=True)
    file = base / "timings.csv"
    print(f"Keep the viewer visible. Writing {file}", flush=True)
    with sync_playwright() as driver, file.open("x", newline="") as stream:
        browser = driver.chromium.launch(executable_path=browser_path(), headless=False)
        writer = None
        for i, count in schedule(args.repeats):
            print(f"Round {i}, {count} workers", flush=True)
            row = dict(round=i, **trial(browser, base / f"r{i}_w{count}", count))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(row, flush=True)
        browser.close()


if __name__ == "__main__":
    main()
