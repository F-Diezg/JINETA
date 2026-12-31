"""A selected pair of YAML files. Drafts live on the page until saved."""

from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from taller.check import check, read, template
from taller.library import DRONES, library
from tribuna.preview import preview

ROOT = Path(__file__).resolve().parents[1]
YAML = "YAML (*.yaml;*.yml)"
SAMPLES = {
    ROOT / "courses/first_course.yaml",
    *(DRONES / entry.file for entry in library()),
}


@dataclass
class Document:
    kind: str
    path: Path | None
    text: str
    dirty: bool = False

    @classmethod
    def load(cls, kind, path):
        """Keep even broken YAML editable."""
        if path.suffix.lower() not in (".yaml", ".yml"):
            raise ValueError("Choose a YAML file.")
        return cls(kind, path, path.read_text(encoding="utf-8"))

    @property
    def sample(self):
        return self.path and self.path.resolve() in SAMPLES

    def describe(self):
        return dict(
            kind=self.kind,
            name=self.path.name if self.path else "Untitled",
            path=str(self.path or ""),
            text=self.text,
            dirty=self.dirty,
            sample=bool(self.sample),
        )

    def save(self, path, text):
        if path.suffix == "":
            path = path.with_suffix(".yaml")
            if path.exists() and path != self.path:
                raise ValueError(f"{path} exists. Choose the exact file.")
        if path.suffix.lower() not in (".yml", ".yaml"):
            raise ValueError("Use .yaml or .yml")
        if path.resolve() in SAMPLES:
            raise ValueError("Save a copy outside the bundled examples.")
        if path == self.path and path.read_text(encoding="utf-8") != self.text:
            raise ValueError("File changed on disk. Save a copy or reopen it.")
        temp = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            temp.write_text(text, encoding="utf-8")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        self.path, self.text, self.dirty = path, text, False


class Builder:
    def __init__(self):
        self.docs = {
            k: Document.load(k, ROOT / f"{k}s" / name)
            for k, name in (("course", "first_course.yaml"), ("drone", "x500.yaml"))
        }

    def pair(self):
        paths = []
        for kind, doc in self.docs.items():
            if doc.dirty or not doc.path:
                raise ValueError(f"Save the {kind} first.")
            if doc.path.read_text(encoding="utf-8") != doc.text:
                raise ValueError(f"Reopen {doc.path}, it changed on disk.")
            if read(doc.path)[0] != kind:
                raise ValueError(f"{doc.path}: expected a {kind}.")
            paths.append(doc.path)
        return paths

    def inspect(self):
        paths = self.pair()
        lines, ok = check(paths)
        recording = preview(*(read(p)[1] for p in paths))
        plan = recording.info["plan"]
        return dict(
            ok=ok and not plan.startswith("refused"), plan=plan, lines="\n".join(lines)
        ), recording

    def replace(self, app, kind, path=None, text=None, remember=True):
        """Another file in the pair, or a new one: `text` if given (a course
        started in the course editor, a drone in the hangar), the template if not.
        `remember`: among the recent files."""
        if self.docs[kind].dirty and not app.window.create_confirmation_dialog(
            "Builder", f"Discard unsaved {kind} edits?"
        ):
            return {}
        doc = (
            Document.load(kind, path)
            if path
            else Document(kind, None, text or template(kind, ROOT, "My " + kind), True)
        )
        if path and remember:
            app.workspace.remember(kind, path)
        self.docs[kind] = doc
        # A drone made of parts goes back to the hangar; any other one is text.
        made = "Hangar" if "\nbuild:" in doc.text else "Builder"
        screen = "Course" if kind == "course" else made
        return dict(screen=screen, document=doc.describe(), inspection=None)

    def action(self, app, action, arg):
        verb, kind = action.split("-", 1)
        doc = self.docs[kind]
        folder = app.workspace.root / (kind + "s")
        if verb == "new":
            return self.replace(app, kind, text=arg)
        if verb == "open":
            path = app.choose("OPEN", folder, YAML)
            return self.replace(app, kind, path) if path else {}
        if verb == "library":  # {key}: one of those that come with Jineta
            files = {entry.key: entry.file for entry in library()}
            if kind != "drone" or arg["key"] not in files:
                raise ValueError("The library has no such drone.")
            path = DRONES / files[arg["key"]]
            return self.replace(app, kind, path, remember=False)
        if verb == "dirty":
            doc.dirty = bool(arg) or not doc.path
            return dict(inspection=None)
        if verb in ("save", "copy"):
            path = doc.path
            if verb == "copy" or not path or doc.sample:
                path = app.choose("SAVE", folder, YAML, "my_" + kind + ".yaml")
            if path:
                doc.save(path, arg)
                app.workspace.remember(kind, doc.path)
                return dict(document=doc.describe(), inspection=None)
            return {}
        raise ValueError("Unknown Builder action")
