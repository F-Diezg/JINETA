"""Python owns paths. The page asks for named actions and recent file indices."""

from pathlib import Path
from threading import RLock
from typing import Any

from estribo import editor, hangar, library, training
from estribo.builder import Builder
from estribo.jobs import Job
from estribo.runtime import preferences
from taller.folders import snapshot
from taller.progress import write_json
from tribuna.server import Source

ROOT = Path(__file__).resolve().parents[1]
# The screens' questions: they change nothing.
QUESTIONS = {**editor.QUESTIONS, **hangar.QUESTIONS, **library.QUESTIONS}
SECTIONS = (
    "Home",
    "Course",
    "Hangar",
    "Library",
    "Builder",
    "Preview",
    "Training",
    "Run",
)
MENUS = {
    "File": {
        "New course": "new-course",
        "New drone": "new-drone",
        "Open course": "open-course",
        "Open drone": "open-drone",
        "Open recording": "recording",
        "Recent files": "Home",
        "Choose workspace": "workspace",
        "Exit": "exit",
    },
    "Build": {"Check": "check", "Preview": "preview"},
    "Training": {
        "New": "Training",
        "Start": "start",
        "Stop": "stop",
        "Open run": "open",
    },
    "View": {name: name for name in SECTIONS},
    "Help": {
        "Guide": "Guide",
        "Controls": "Controls",
        "Licences": "Licences",
        "About": "About",
    },
}


class Workspace:
    """Remember the user directory and a bounded list of files between sessions."""

    def __init__(self, settings: Path | None = None):
        self.settings = settings or preferences() / "settings.json"
        data = snapshot(self.settings)
        self.root = Path(data.get("root") or Path.home() / "Documents/Jineta")
        self.recent = data.get("recent", [])[:10]
        self.prepare()

    def prepare(self) -> None:
        """Keep writable files out of the installation."""
        for child in ("courses", "drones", "runs", "policies"):
            (self.root / child).mkdir(parents=True, exist_ok=True)

    def remember(self, kind: str, path: Path) -> None:
        """Most recent first. Store absolute paths across directory changes."""
        item = [kind, str(path.absolute())]
        self.recent = [item, *[old for old in self.recent if old != item]][:10]
        self.save()

    def save(self) -> None:
        """Persist preferences independently of the bundled files."""
        write_json(self.settings, dict(root=str(self.root), recent=self.recent))


class Desktop:
    """Serialise menu and page commands. Never accept an arbitrary path from JS."""

    def __init__(self, window: Any, workspace: Workspace, source: Source | None = None):
        self.window = window
        self.workspace = workspace
        self.lock = RLock()
        self.source = source or Source(workspace.root / "runs")
        self.view = None
        self.builder = Builder()
        self.job = Job()
        self.published = None
        self.exiting = False
        self.revision = 0
        self.run = None

    def choose(
        self, mode: str, folder: Path, pattern: str = "", name: str = ""
    ) -> Path | None:
        """Return a path from the native dialog, or None on cancellation."""
        from webview import FileDialog

        selected = self.window.create_file_dialog(
            getattr(FileDialog, mode),
            directory=str(folder),
            save_filename=name,
            file_types=(pattern,) if pattern else (),
        )
        if not selected:
            return None
        return Path(selected if isinstance(selected, str) else selected[0])

    def state(self) -> dict[str, Any]:
        """Only send labels for recent files. Opening uses a checked index."""
        return dict(
            root=str(self.workspace.root),
            view=self.view,
            revision=self.revision,
            hasRun=bool(self.run),
            # Read again each time: a run opened while it trained goes on.
            report=training.report(self.run) if self.run else None,
            recent=[
                dict(kind=k, name=Path(p).name, exists=Path(p).exists())
                for k, p in self.workspace.recent
            ],
        )

    def command(self, action: str, arg: Any = None) -> dict[str, Any]:
        """A consistent reply for success, a dismissed dialog or an error."""
        try:
            if action in QUESTIONS:
                return QUESTIONS[action](self, arg)
            with self.lock:
                reply = self._dispatch(action, arg) or {}
                return {**self.state(), **reply}
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            RuntimeError,
            AttributeError,
        ) as error:
            return {"error": str(error)}

    def _dispatch(self, action, arg):
        if self.exiting:
            raise ValueError("Closing Jineta.")
        work = self.workspace
        if action == "state":
            return dict(
                options=training.options(),
                job=self.job.status(),
                documents={k: d.describe() for k, d in self.builder.docs.items()},
            )
        if action == "start":
            return training.start(self, arg)
        if action == "stop":
            self.job.stop()
            return dict(screen="Training", **training.status(self))
        if action == "status":
            return training.status(self)
        if action in ("watch", "folder", "export", "report"):
            return training.result_action(self, action, arg)
        if action == "workspace":
            root = self.choose("FOLDER", work.root)
            if root:
                previous = work.root
                work.root = root
                try:
                    work.prepare()
                    work.save()
                except OSError:
                    work.root = previous
                    raise
            return {}
        if action in ("check", "preview"):
            inspection, recording = self.builder.inspect()
            if action == "check":
                return dict(screen="Builder", inspection=inspection)
            return {**self.show("Preview", recording), "inspection": inspection}
        if action.endswith(("-course", "-drone")):
            return self.builder.action(self, action, arg)
        if action in ("open", "recording"):
            folder = work.root / "runs"
            path = (
                self.choose("FOLDER", folder)
                if action == "open"
                else self.choose("OPEN", folder, "Recording (*.json)")
            )
            if path:
                return self._open("run" if action == "open" else "recording", path)
            return {}
        if action == "recent":
            if type(arg) is not int or not 0 <= arg < len(work.recent):
                raise ValueError("Unknown recent file")
            kind, name = work.recent[arg]
            if not Path(name).exists():
                raise ValueError(f"Moved or missing: {name}")
            return self._open(kind, Path(name))
        if action == "licences":
            return {
                "text": (ROOT / "LICENSE").read_text(encoding="utf-8")
                + "\n"
                + (ROOT / "tribuna/web/LICENSES.txt").read_text(encoding="utf-8")
                + (ROOT / "tribuna/models/LICENSE-x500.txt").read_text(encoding="utf-8")
                + "\n"
                + (ROOT / "tribuna/models/LICENSE-iris.txt").read_text(encoding="utf-8")
                + "\n"
                + (ROOT / "jineta/guarnes/LICENSE-setuav.txt").read_text(
                    encoding="utf-8"
                )
                + (
                    (ROOT / "THIRD-PARTY.txt").read_text(encoding="utf-8")
                    if (ROOT / "THIRD-PARTY.txt").is_file()
                    else ""
                )
            }
        raise ValueError("This action is unavailable.")

    def closing(self):
        # A dialog can already be waiting for the GUI thread.
        if not self.lock.acquire(blocking=False):
            return False
        try:
            dirty = any(d.dirty for d in self.builder.docs.values())
            running = self.job.status()["active"]
            prompt = []
            if dirty:
                prompt.append("Discard unsaved Builder edits?")
            if running:
                prompt.append("Stop training after the current stage or update?")
            if prompt and not self.window.create_confirmation_dialog(
                "Exit Jineta", " ".join(prompt)
            ):
                return False
            self.exiting = True
            self.job.stop()
            return True
        finally:
            self.lock.release()

    def show(self, screen, source):
        """Keep the previous view intact when opening fails."""
        self.source.select(source)
        self.revision += 1
        self.view = screen
        return dict(screen=screen)

    def _open(self, kind, path):
        if kind in self.builder.docs:
            return self.builder.replace(self, kind, path)
        if kind in ("recording", "run"):
            if not (path.is_dir() if kind == "run" else path.is_file()):
                raise ValueError(f"Cannot open {path}")
            reply = self.show("Run", path)
            self.run = path if kind == "run" else None
            self.workspace.remember(kind, path)
            return reply
        raise ValueError("Choose a supported file.")


class Bridge:
    """Expose just one checked entry point to the bundled desktop page."""

    def __init__(self, desktop: Desktop, url: str):
        self._desktop = desktop
        self._url = url

    def call(self, action: str, arg: Any = None) -> dict[str, Any]:
        """Reject calls after navigation away from the trusted local page."""
        url = str(self._desktop.window.get_current_url() or "")
        if url.split("#")[0] != self._url:
            return {"error": "Untrusted page."}
        return self._desktop.command(action, arg)
