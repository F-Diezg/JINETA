"""Builder uses the same saved files for check, preview and training."""

import yaml

from tests.test_desktop import desktop
from tests.test_taller import IRIS, IRIS_PARAMS, px4_parameters


def test_new_save_and_external_change(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    path = tmp_path / "mine.yaml"
    monkeypatch.setattr(app, "choose", lambda *_: path)
    doc = app.command("new-course")["document"]
    assert doc["dirty"] and "Save" in app.command("preview")["error"]
    app.window.create_confirmation_dialog = lambda *_: False
    assert not app.closing()
    assert "document" not in app.command("new-course")
    assert app.command("save-course", doc["text"])["document"]["path"] == str(path)
    assert app.command("check")["inspection"]["ok"]
    assert app.command("preview")["screen"] == "Preview"
    path.write_text("bad: [")
    assert "changed" in app.command("save-course", "other")["error"]
    assert app.command("recent", 0)["document"]["text"] == "bad: ["
    error = app.command("check")["error"]
    assert "mine.yaml" in error and "line" in error
    app.command("save-course", "gates: []")
    assert "mine.yaml" in app.command("check")["error"]


def test_fit_and_refusal(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    monkeypatch.setattr(app, "choose", lambda *_: tmp_path / "course.yaml")
    data = yaml.safe_load(app.builder.docs["course"].text)
    for radius in (0.46, 0.2):
        data["gates"][-1]["radius"] = radius
        app.command("save-course", yaml.safe_dump(data))
        report = app.command("preview")["inspection"]
        assert not report["ok"] and "gates[3]" in report["plan"]


def test_relative_parameters(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    data = yaml.safe_load(IRIS.read_text(encoding="utf-8"))
    data["px4"] = {"file": "iris.params", "source": "my Iris"}
    values = px4_parameters(IRIS_PARAMS)
    values["MC_ROLLRATE_K"] = 1.1
    (tmp_path / "iris.params").write_text(
        "".join(f"1\t1\t{k}\t{float(v)!r}\t9\n" for k, v in values.items())
    )
    path = tmp_path / "example.yaml"
    path.write_text(yaml.safe_dump(data))
    monkeypatch.setattr(app, "choose", lambda *_: path)
    app.command("open-drone")
    assert "MC_ROLLRATE_K 1.1" in app.command("check")["inspection"]["lines"]
