"""Where does one training update spend its time on this computer?

    python -m tools.where_time_goes

For several worker counts it trains two PPO updates in a temporary folder and
times the simulation (collect) and the learning (update) apart. It also times
a matrix product and a message to another process and back. Changes nothing
in the repository; takes a few minutes.

    python -m tools.where_time_goes --background

Windows can slow down programs behind other windows. This repeats the same
work with that left to Windows and refused in turn (`parallel.full_speed`).
Click on another window as soon as it starts.
"""

import multiprocessing as mp
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def echo(pipe):
    while (message := pipe.recv()) is not None:
        pipe.send(message)


def ping(rounds=2000):
    context = mp.get_context("spawn")
    mine, theirs = context.Pipe()
    child = context.Process(target=echo, args=(theirs,), daemon=True)
    child.start()
    mine.send(b"x" * 4000)
    mine.recv()
    start = time.perf_counter()
    for _ in range(rounds):
        mine.send(b"x" * 4000)
        mine.recv()
    took = time.perf_counter() - start
    mine.send(None)
    child.join()
    return 1000 * took / rounds


def work(seconds=6.0):
    """How many network-sized products a second this process does now."""
    import numpy as np

    a = np.random.default_rng(0).normal(size=(4096, 128))
    b = np.random.default_rng(1).normal(size=(128, 128))
    begin, done = time.perf_counter(), 0
    while time.perf_counter() - begin < seconds:
        np.tanh(a @ b)
        done += 1
    return done / (time.perf_counter() - begin)


def background():
    from jineta.picadero.parallel import full_speed

    print("Click on another window now and leave it in front.", flush=True)
    time.sleep(8)
    print("\n                 products a second", flush=True)
    for _ in range(3):
        for on, words in ((False, "left to Windows"), (True, "full speed")):
            full_speed(on)
            time.sleep(1)
            print(f"{words:16s} {work():8.1f}", flush=True)


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # before NumPy loads
    import numpy as np

    if "--background" in sys.argv:
        return background()
    from jineta.doma.ppo import PPO
    from taller.train import run

    print(platform.platform(), "|", platform.processor())
    print("Python", platform.python_version(), "| NumPy", np.__version__)
    a = np.random.default_rng(0).normal(size=(4096, 128))
    b = np.random.default_rng(1).normal(size=(128, 128))
    start = time.perf_counter()
    for _ in range(200):
        np.tanh(a @ b)
    print(f"matrix product + tanh {1000 * (time.perf_counter() - start) / 200:.2f} ms")
    print(f"message to a process and back {ping():.3f} ms", flush=True)

    times = {}

    def timed(name):
        original = getattr(PPO, name)

        def wrapper(*args, **kwargs):
            begin = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                times.setdefault(name, []).append(time.perf_counter() - begin)

        setattr(PPO, name, wrapper)

    timed("collect")
    timed("update")
    print("\nworkers  simulate [s]  learn [s]  whole short run [s]", flush=True)
    for workers in (1, 2, 4, 8, 16):
        times.clear()
        with tempfile.TemporaryDirectory() as folder:
            begin = time.perf_counter()
            code = run(
                ROOT / "courses/first_course.yaml",
                ROOT / "drones/x500.yaml",
                Path(folder) / "run",
                steps=2 * 30720,
                workers=workers,
                swarm=2,
                measured=4,
                say=lambda *_: None,
            )
            whole = time.perf_counter() - begin
        if code:
            raise SystemExit("The training did not run.")
        print(
            f"{workers:7d}  {min(times['collect']):12.2f}  {min(times['update']):9.2f}"
            f"  {whole:19.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
