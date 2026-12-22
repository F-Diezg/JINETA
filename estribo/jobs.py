"""A non-daemon spawned trainer can run its own simulation workers."""

import multiprocessing as mp
import os
import time
from pathlib import Path

from taller.folders import snapshot
from taller.progress import PROGRESS
from taller.train import Cancelled, run


def _train(channel, stop, settings):
    """Use the pipe only for startup, folder selection and the final outcome."""
    messages = []

    def say(line):
        messages.append(line)
        del messages[:-4]
        if line in ("Checking files", "Planning the trajectory"):
            channel.send(dict(stage=line))

    try:
        result = run(
            **settings,
            say=say,
            stopped=stop.is_set,
            on_folder=lambda path: channel.send(dict(folder=str(path))),
        )
        if result:
            channel.send(dict(stage="failed", error="\n".join(messages[-4:])))
        else:
            channel.send(dict(stage="completed", folder=str(settings["out"])))
    except Cancelled:
        channel.send(dict(stage="cancelled"))
    except Exception as error:
        channel.send(dict(stage="failed", error=f"{type(error).__name__}: {error}"))
    finally:
        channel.close()


class Job:
    """The desktop owns one process and polls it even outside the viewer."""

    def __init__(self):
        self.process = None
        self.data = {"active": False, "stage": "idle"}

    def start(self, out: Path, **settings):
        if self.status()["active"]:
            raise ValueError("A training is already running.")
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        context = mp.get_context("spawn")
        self.signal = context.Event()
        self.channel, writer = context.Pipe(duplex=False)
        process = context.Process(
            target=_train, args=(writer, self.signal, dict(out=out, **settings))
        )
        try:
            process.start()
        finally:
            writer.close()
        self.process = process
        self.final = {}
        self.started = time.monotonic()
        self.data = dict(active=True, stage="starting", target=str(out))

    def status(self):
        process = self.process
        if process is not None:
            ended = not process.is_alive()
            changes = {}
            # Windows may report a closed writer in poll() itself (WinError
            # 109). Keep any messages read before the end of the pipe.
            while True:
                try:
                    if not self.channel.poll():
                        break
                    message = self.channel.recv()
                except (EOFError, BrokenPipeError):
                    break
                changes.update(message)
            folder = changes.get("folder", self.data.get("folder"))
            if folder:
                self.data.update(snapshot(Path(folder) / PROGRESS))
            if changes.get("stage") in ("completed", "cancelled", "failed"):
                self.final = changes
            self.data.update(changes)
            self.data.update(self.final)
            self.data["wall"] = time.monotonic() - self.started
            if ended:
                process.join()
                # A completed snapshot may precede the final folder swap.
                # Require the trainer's explicit outcome and a clean exit.
                if process.exitcode or not self.final:
                    self.data.update(
                        stage="failed",
                        error=f"Trainer exited unexpectedly ({process.exitcode}).",
                    )
                self.channel.close()
                process.close()
                self.process = None
                self.data["active"] = False
            elif self.data["stage"] == "completed":
                # A snapshot can arrive before the folder swap and child exit.
                self.data["stage"] = "publishing"
            elif self.signal.is_set():
                self.data["stage"] = "stopping"
        return self.data.copy()

    def stop(self):
        if self.process is not None:
            self.signal.set()

    def shutdown(self):
        """Keep draining while waiting. A final message must never block exit."""
        self.stop()
        while self.status()["active"]:
            self.process.join(timeout=0.1)
