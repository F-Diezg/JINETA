"""The course editor (phase 21): its questions (`estribo.editor`) against the
checks, the planner and the files of the simulator; what its page draws against
the surfaces the collision model uses; and the screen itself in a real browser,
with the mouse and the keys, saved and read back."""

import json
import math
import shutil
import subprocess
from pathlib import Path
from threading import Event, Thread

import numpy as np
import pytest
import yaml

import estribo.editor as editor
from estribo.desktop import QUESTIONS
from jineta.campo.course import course_from_dict, load_course
from jineta.picadero.drone import load_drone
from jineta.picadero.plan import plan_path
from tests.test_desktop import desktop
from tests.test_film import _browser

ROOT = Path(__file__).resolve().parents[1]
FIRST = ROOT / "courses" / "first_course.yaml"
X500 = load_drone(ROOT / "drones" / "x500.yaml")


def opened(app) -> dict:
    return app.command("course:open", {"text": FIRST.read_text(encoding="utf-8")})


# ---- the questions -------------------------------------------------------------------


def test_a_file_opens_and_is_written_back_the_same(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    first = opened(app)
    assert first["course"] == {
        **yaml.safe_load(FIRST.read_text(encoding="utf-8")),
        "obstacles": first["course"]["obstacles"],  # a yaw of 0 is written out
    }
    assert first["comments"].startswith("# First course: four gates")
    assert first["comments"].endswith("jineta/campo/course.py.")
    text = app.command("course:judge", first)["text"]
    assert text.startswith(first["comments"])
    again = app.command("course:open", {"text": text})
    assert again == first
    assert (
        "-0.0"
        not in app.command(
            "course:judge", {"course": {**first["course"], "start": _start(-0.0)}}
        )["text"].split("gates:")[0]
    )


def _start(yaw):
    return {"position": [1.5, 5.0], "yaw_deg": yaw}


def test_a_file_that_cannot_be_drawn_says_why(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    assert "Not valid YAML" in app.command("course:open", {"text": "a: ["})["error"]
    broken = "name: x\ntime_limit: 3\n"
    assert "missing key 'room'" in app.command("course:open", {"text": broken})["error"]


def test_a_course_is_judged_as_a_training_would(tmp_path, monkeypatch):
    """The path is the teacher's; the layout, the drone's room and the
    planner's refusal come one after the other."""
    app = desktop(tmp_path, monkeypatch)
    course = opened(app)["course"]
    good = app.command("course:judge", {"course": course})
    assert good["problems"] == [] and good["drone"] == "X500"
    path = plan_path(load_course(FIRST), X500.profile).polyline()
    np.testing.assert_allclose(good["path"], path, atol=5.1e-4)
    words = app.command("course:pace", {"course": course})["words"]
    assert "for the weakest drawn X500" in words

    course["gates"][3]["center"][2] = -0.5
    course["obstacles"][1]["center"] = [14.0, 7.0, -1.0]
    bad = app.command("course:judge", {"course": course})
    assert bad["path"] is None
    assert any("does not fit in the room" in p for p in bad["problems"])
    assert any("gates[2]: obstacles[1]" in p for p in bad["problems"])

    course = opened(app)["course"]
    for radius, said in ((0.2, "does not fit"), (0.36, "has only 0.0")):
        course["gates"][3]["radius"] = radius
        (problem,) = app.command("course:judge", {"course": course})["problems"]
        assert problem.startswith("gates[3]: the X500 ") and said in problem
    course["gates"][3]["radius"] = 0.46  # test_builder: the planner refuses it
    (problem,) = app.command("course:judge", {"course": course})["problems"]
    assert "gates[3]" in problem and "X500" not in problem


def test_the_drone_is_builders(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    assert app.command("course:drone")["name"] == "X500"
    assert 0.2 < app.command("course:drone")["rest"] < 0.25  # its legs
    monkeypatch.setattr(app, "choose", lambda *_: ROOT / "drones" / "iris.yaml")
    app.command("open-drone")
    assert app.command("course:drone")["name"] == "Iris"
    course = opened(app)["course"]
    assert app.command("course:judge", {"course": course})["drone"] == "Iris"
    app.command("new-drone")  # not saved: nothing to check with, still a course
    reply = app.command("course:judge", {"course": course})
    assert reply["problems"] == ["drone: Save the drone first."]
    assert yaml.safe_load(reply["text"])["name"] == "First course"


def test_random_courses_can_be_flown(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    texts = [app.command("course:random", {"seed": s})["text"] for s in (3, 4, 3)]
    assert texts[0] == texts[2] != texts[1]
    for text in texts[:2]:
        course = course_from_dict(yaml.safe_load(text))
        plan_path(course, X500.profile)


def test_the_teacher_flies_it(tmp_path, monkeypatch):
    """The laps are the teacher's on the drones a training measures with; a
    second flight at once is refused, and a course that cannot be flown."""
    app = desktop(tmp_path, monkeypatch)
    monkeypatch.setattr(editor, "FLOWN", 3)
    course = opened(app)["course"]
    laps = app.command("course:fly", {"course": course})["laps"]
    assert [lap["status"] for lap in laps] == ["finished"] * 3
    assert all(5.0 < lap["lap_time"] < 7.5 for lap in laps)
    start = np.array(laps[0]["positions"][0])
    np.testing.assert_allclose(start[:2], [1.5, 5.0])
    assert not any(lap["after_finish"] for lap in laps)
    for lap in laps:  # 25 samples a second and where it ended, all of a length
        assert np.diff(lap["times"][:-1]) == pytest.approx(0.04, abs=1.1e-3)
        assert len(lap["times"]) == len(lap["positions"]) == len(lap["attitudes"])
        assert lap["times"][-1] > lap["lap_time"]  # it stopped after the finish
    with editor._flying:
        assert "already" in app.command("course:fly", {"course": course})["error"]
    course["gates"] = []
    assert "at least one gate" in app.command("course:fly", {"course": course})["error"]


def test_a_flight_does_not_hold_the_window(tmp_path, monkeypatch):
    """While the teacher flies, the menus answer and the window can close."""
    app = desktop(tmp_path, monkeypatch)
    started, release = Event(), Event()

    def slow(app, arg):
        started.set()
        release.wait(20)
        return {"laps": []}

    monkeypatch.setitem(QUESTIONS, "course:fly", slow)
    thread = Thread(target=app.command, args=("course:fly", {}))
    thread.start()
    try:
        assert started.wait(20)
        answered = Event()
        other = Thread(target=lambda: (app.command("state"), answered.set()))
        other.start()
        assert answered.wait(10)
        assert app.closing()
    finally:
        release.set()
        thread.join()


# ---- what the page draws -----------------------------------------------------------


def surface_points(solid) -> np.ndarray:
    """Points on the surface of a solid of the page (course.js), in the part's
    axes: a box's corners, a column's rims, a ring's tube."""
    at = np.array(solid["at"], dtype=float)
    if "box" in solid:
        signs = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T
        return at + signs * np.array(solid["box"]) / 2
    angle = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    if "column" in solid:
        radius, height = solid["column"]
        rim = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
        return at + np.vstack(
            [np.column_stack([rim, np.full(24, z)]) for z in (-height / 2, height / 2)]
        )
    radius, tube = solid["ring"]
    a, b = (m.ravel() for m in np.meshgrid(angle, angle))
    out = radius + tube * np.cos(b)
    return at + np.stack([tube * np.sin(b), out * np.cos(a), out * np.sin(a)], axis=1)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node (nodejs.org)")
def test_the_page_draws_the_surfaces_the_simulator_collides_with(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    data = opened(app)["course"]
    drawn = subprocess.run(
        ["node", ROOT / "tests" / "web" / "solids.mjs"],
        input=json.dumps(data),
        capture_output=True,
        text=True,
        check=True,
    )
    course = course_from_dict(data)
    parts = [*course.gates, *course.obstacles]
    written = [*data["gates"], *data["obstacles"]]
    for part, entry, solids in zip(
        parts, written, json.loads(drawn.stdout), strict=True
    ):
        yaw = math.radians(entry.get("yaw_deg", 0.0))
        c, s = math.cos(yaw), math.sin(yaw)
        turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        place = np.array(entry.get("center", entry.get("base")))
        for solid in solids:
            points = surface_points(solid) @ turn.T + place
            np.testing.assert_allclose(part.signed_distance(points), 0.0, atol=1e-9)
        # And whole: every bar of a gate reaches its outer corners or its opening's.
        if "width" in entry:
            w, h, t = (entry[k] for k in ("width", "height", "thickness"))
            sizes = sorted(tuple(solid["box"]) for solid in solids)
            assert sizes == sorted([(t, w + 2 * t, t)] * 2 + [(t, t, h)] * 2)


# ---- the screen -------------------------------------------------------------------


@pytest.mark.skipif(_browser() is None, reason="no Playwright with a browser here")
def test_a_course_is_built_with_the_mouse_and_saved(tmp_path, monkeypatch):
    """From an empty room: gates and a column taken from the palette (by a click
    and by dragging), one moved, raised by its handle and turned by its ring, a
    mistake marked and undone; saved, it is the course drawn, and Builder has it."""
    from playwright.sync_api import sync_playwright

    from tribuna.server import start

    app = desktop(tmp_path, monkeypatch)
    app.window.create_confirmation_dialog = lambda *_: True
    path = tmp_path / "mine.yaml"
    monkeypatch.setattr(app, "choose", lambda *_: path)
    server, url = start(app.source)
    errors: list[str] = []
    try:
        with sync_playwright() as driver:
            browser = driver.chromium.launch(
                executable_path=_browser(),
                args=["--use-angle=swiftshader", "--no-proxy-server"],
            )
            page = browser.new_page(viewport={"width": 1100, "height": 720})
            page.set_default_timeout(60_000)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.expose_function("desktopCommand", app.command)
            page.add_init_script("window.pywebview={api:{call:window.desktopCommand}}")
            page.goto(url + "?desktop#/home")
            page.get_by_role("button", name="Build a course").click()
            page.wait_for_function("window.pista?.get().verdict?.path")

            def course():
                return page.evaluate("window.pista.get().h.now")

            def settled(condition):
                """Wait for the course to be so, and judged."""
                page.wait_for_function(
                    "() => { const s = window.pista.get(); const c = s.h?.now;"
                    f"return c && !s.live && s.verdict && ({condition}); }}"
                )

            def pixel(*point):
                return page.evaluate("p => window.pista.pixel(...p)", list(point))

            def drag(start_at, end_at):
                page.mouse.move(*start_at)
                page.mouse.down()
                middle = [(a + b) / 2 for a, b in zip(start_at, end_at, strict=True)]
                page.mouse.move(*middle, steps=3)
                page.mouse.move(*end_at, steps=3)
                page.mouse.up()

            def tile(name):
                box = page.get_by_role("button", name=name, exact=True).bounding_box()
                return [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2]

            page.get_by_role("button", name="New", exact=True).click()
            page.get_by_role("menuitem", name="Empty room").click()
            settled("c.gates.length === 0 && s.verdict.problems.length === 1")
            page.get_by_text("Add a gate to fly through.").wait_for()
            assert page.get_by_role("button", name="Fly", exact=True).is_disabled()

            # By a click on the palette and another on the floor.
            page.mouse.click(*tile("Square gate"))
            page.mouse.move(*pixel(4.5, 4.4, 0))
            page.mouse.click(*pixel(4.5, 4.4, 0))
            settled("c.gates.length === 1 && s.verdict.path")
            assert course()["gates"][0]["center"] == [4.5, 4.5, -1.5]  # the grid
            # By dragging from the palette.
            drag(tile("Round gate"), pixel(9, 5.5, 0))
            settled("c.gates.length === 2")
            drag(tile("Column"), pixel(6.5, 7, 0))
            settled("c.obstacles.length === 1 && s.verdict.path")
            gate = course()["gates"][1]
            assert gate["shape"] == "circle" and gate["center"] == [9, 5.5, -1.5]
            assert gate["yaw_deg"] == 15

            # Moved over the floor, still 1.5 m up; then raised and turned.
            drag(pixel(9, 5.5, -1.5), pixel(9, 3.5, -1.5))
            settled("c.gates[1].center[1] === 3.5")
            assert course()["gates"][1]["center"] == [9, 3.5, -1.5]
            top = -1.5 - 0.9 - 0.85 - 0.17  # the arrow over the frame
            drag(pixel(9, 3.5, top), pixel(9, 3.5, top - 0.75))
            settled("c.gates[1].center[2] === -2.25")
            yaw, ring = math.radians(15), 0.8 + 0.45
            knob = [9 + ring * math.cos(yaw), 3.5 + ring * math.sin(yaw), -2.25]
            drag(pixel(*knob), pixel(9 + 0.707 * ring, 3.5 - 0.707 * ring, -2.25))
            settled("c.gates[1].yaw_deg === -45")

            # Up there it still follows the pointer: the plane it was grabbed at.
            drag(pixel(9, 3.5, -2.25), pixel(9, 6.5, -2.25))
            settled("c.gates[1].center[1] === 6.5")
            page.keyboard.press("Control+z")
            settled("c.gates[1].center[1] === 3.5")

            # The column dragged into the first gate's way: red, told, undone.
            drag(pixel(6.5, 7, -0.5), pixel(4.75, 4.5, -0.5))
            settled("s.verdict.problems.length > 0")
            page.get_by_text("Gate 1: its frame touches Column 1").wait_for()
            page.keyboard.press("Control+z")
            settled("s.verdict.path && c.obstacles[0].base[0] === 6.5")

            # The keys: a copy, turned, taken away; the camera never moved.
            page.keyboard.press("Control+d")
            settled("c.obstacles.length === 2")
            page.keyboard.press("Delete")
            settled("c.obstacles.length === 1 && s.verdict.path")
            assert app.builder.docs["course"].dirty

            page.get_by_role("button", name="Fly", exact=True).click()
            page.wait_for_function("window.pista.get().flight", timeout=120_000)
            page.get_by_text("of 16 drones finish and stop").wait_for()

            built = course()
            page.keyboard.press("Control+s")
            page.get_by_role("button", name="Save", exact=True).wait_for()
            for _ in range(100):
                if path.exists() and not app.builder.docs["course"].dirty:
                    break
                page.wait_for_timeout(100)
            assert yaml.safe_load(path.read_text(encoding="utf-8")) == built
            assert app.command("check")["inspection"]["ok"]

            # A change and its undoing leave the file as it was, not dirty; an
            # answer that comes late is not taken for the last one's.
            page.evaluate("""() => {
                const api = window.pywebview.api, call = api.call;
                let first = true;
                api.call = async (action, arg) => {
                    const reply = await call(action, arg);
                    if (action === "course:judge" && first) {
                        first = false;
                        await new Promise(done => setTimeout(done, 1500));
                        window.late = true;
                    }
                    return reply;
                };
            }""")
            page.mouse.click(*pixel(1.5, 4.5, 0))
            page.wait_for_function("window.pista.get().selected?.kind === 'start'")
            page.keyboard.press("e")
            page.keyboard.press("e")
            page.wait_for_function("window.late")
            page.wait_for_timeout(300)
            assert "yaw_deg: 30.0" in page.evaluate("window.pista.get().source")
            assert app.builder.docs["course"].dirty
            page.keyboard.press("Control+z")
            page.keyboard.press("Control+z")
            page.get_by_role("button", name="Save", exact=True).wait_for()
            for _ in range(100):
                if not app.builder.docs["course"].dirty:
                    break
                page.wait_for_timeout(100)
            assert not app.builder.docs["course"].dirty
            page.get_by_text("Builder", exact=True).click()
            field = page.get_by_label("course YAML")
            assert field.input_value() == path.read_text(encoding="utf-8")
            # Back: the same course, its steps still there to undo.
            page.get_by_text("Course", exact=True).first.click()
            page.wait_for_function("window.pista?.get().h.past.length > 5")
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
    assert not errors, errors
