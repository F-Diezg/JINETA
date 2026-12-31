"""The hangar (phase 22): its questions (`estribo.hangar`) against the parts, the
drone file and the simulator; and the screen itself in a real browser, with the
mouse and the keys: a drone put together, saved and flown over the first course."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from jineta.core.environment import GRAVITY
from jineta.guarnes.build import assemble, recipe_from_dict
from jineta.guarnes.catalog import catalog
from jineta.guarnes.look import look_of
from jineta.picadero.drone import drone_from_dict, load_drone
from tests.test_desktop import desktop
from tests.test_film import _browser

ROOT = Path(__file__).resolve().parents[1]


def builds(app) -> dict:
    return {b["name"]: b["recipe"] for b in app.command("hangar:parts")["builds"]}


def judged(app, recipe, name="Mine", **more) -> dict:
    reply = app.command("hangar:judge", {"name": name, "recipe": recipe, **more})
    assert "error" not in reply, reply
    return reply


def number(reply, label) -> str:
    return next(row["value"] for row in reply["numbers"] if row["label"] == label)


# ---- the questions -----------------------------------------------------------------


def test_the_shop_window(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    shown = app.command("hangar:parts")
    stock = catalog()
    for group in ("frames", "pairs", "batteries", "loads"):
        assert [p["key"] for p in shown[group]] == list(getattr(stock, group))
        assert all(p["name"] and p["facts"] and p["source"] for p in shown[group])
    x500 = next(p for p in shown["frames"] if p["key"] == "holybro_x500_v2")
    assert x500["facts"] == "500 mm, 610 g, up to 11 in"
    motor = next(p for p in shown["pairs"] if p["key"] == "air2216_kv920_t1045")
    assert motor["facts"] == "10 in, 3-4S, 1.33 kg of thrust each"
    battery = next(p for p in shown["batteries"] if p["key"] == "tattu_5200_4s")
    assert battery["facts"] == "4S 5.2 Ah, 436 g"
    load = next(p for p in shown["loads"] if p["key"] == "own")
    assert load["facts"] == "100 g, 60 x 40 x 30 mm"
    assert len(shown["builds"]) == 5


def test_a_drone_is_judged(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    recipe = builds(app)["10 inch"]
    reply = judged(app, recipe, comments="# Mine")
    made = assemble(recipe_from_dict(recipe))
    assert reply["problems"] == [] and reply["wrong"] == []
    assert number(reply, "Weight") == "1752 g"
    ratio = 4 * made.params.max_rotor_thrust / (made.body.mass * GRAVITY)
    assert number(reply, "Thrust / weight") == f"{ratio:.2f}"
    assert number(reply, "Hover thrust") == f"{100 / ratio:.0f} %"
    # The list adds up to the weight.
    assert sum(w["grams"] for w in reply["weights"]) == pytest.approx(
        1000 * made.body.mass
    )
    # The text is the drone's file.
    assert reply["text"].startswith("# Mine\n\nname: Mine\n")
    drone = drone_from_dict(yaml.safe_load(reply["text"]))
    assert drone.profile.params.mass == pytest.approx(made.body.mass, rel=1e-5)
    # What is drawn is what was weighed (tests/test_look.py has the rest).
    assert reply["look"] == look_of(made)
    np.testing.assert_allclose(reply["look"]["center"], made.body.center, atol=1e-6)


def test_every_change_changes_the_numbers(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    recipe = builds(app)["10 inch"]
    before = judged(app, recipe)
    load = {"part": "own", "name": "Camera", "mass": 0.3, "size": [0.04, 0.04, 0.03],
            "shelf": "bottom", "forward": 0.0, "right": 0.0}  # fmt: skip
    after = judged(app, {**recipe, "loads": [*recipe["loads"], load]})
    assert number(after, "Weight") == "2052 g"
    for label in ("Thrust / weight", "Hover thrust", "Hover time", "Centre of mass"):
        assert number(after, label) != number(before, label), label
    # It sits where the battery is: said, and both are marked.
    (problem,) = after["problems"]
    assert "same place" in problem
    assert sorted(after["wrong"]) == ["battery", "load1"]
    computer, camera = after["look"]["loads"]
    assert computer["kind"] == "computer" and camera["kind"] == "box"
    assert camera["size"] == [0.04, 0.04, 0.03] and camera["at"][2] > 0.0


def test_a_small_propeller_is_noted_and_flies(tmp_path, monkeypatch):
    """The 5 inch's motors on the X500: a note, no problem, nothing marked in red, and
    the file is a drone's (phase 22c)."""
    app = desktop(tmp_path, monkeypatch)
    recipe = builds(app)["10 inch"]
    assert judged(app, recipe)["notes"] == []
    recipe["pair"] = "v2207_kv1750_t5147"
    recipe["battery"]["part"] = "tattu_6000_6s"
    reply = judged(app, recipe)
    assert reply["problems"] == [] and reply["wrong"] == []
    assert ["5.1 in is small" in note for note in reply["notes"]] == [True]
    assert drone_from_dict(yaml.safe_load(reply["text"])).name == "Mine"


def test_a_file_that_could_not_be_flown_is_not_given(tmp_path, monkeypatch):
    """Whatever the parts, the text is read back as Fly will before it is shown."""
    app = desktop(tmp_path, monkeypatch)
    first = builds(app)["10 inch"]
    monkeypatch.setattr("estribo.hangar.contents", lambda *_: {"name": "X"})
    said = app.command("hangar:judge", {"name": "X", "recipe": first})
    assert "missing" in said["error"]


def test_what_does_not_fit_is_dimmed(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    suits = judged(app, builds(app)["10 inch"])["suits"]
    assert "air2216_kv920_t1045" in suits["pairs"]
    assert "mn3508_kv380_p14x48" not in suits["pairs"]
    assert suits["batteries"] == ["tattu_3700_4s", "tattu_5200_4s"]
    suits = judged(app, builds(app)["5 inch"])["suits"]
    assert suits["pairs"] == [
        "v2207_kv1750_t5147", "v2207_kv1950_t5146", "f60prov_kv2020_t5147",
    ]  # fmt: skip
    suits = judged(app, builds(app)["15 inch"])["suits"]
    assert suits["pairs"] == list(catalog().pairs)
    assert "tattu_10000_6s" in suits["batteries"]


def test_a_hover_nobody_measured_is_not_made_up(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    recipes = builds(app)
    assert number(judged(app, recipes["5 inch"]), "Hover time") == "not measured"
    assert number(judged(app, recipes["10 inch"]), "Hover time").endswith(" min")


def test_a_file_opens_as_it_was_built(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    recipe = builds(app)["14 inch"]
    text = judged(app, recipe, "Fourteen", comments="# A note")["text"]
    again = app.command("hangar:open", {"text": text})
    assert again == dict(
        recipe=recipe, name="Fourteen", comments="# A note", by_hand=[]
    )


def test_what_was_changed_by_hand_is_told(tmp_path, monkeypatch):
    """A gain tuned in Builder would be lost with the next part: the hangar says
    which sections are not its own. A source or a comment is not a change. A drone
    saved before the catalogue was corrected is told the same way."""
    app = desktop(tmp_path, monkeypatch)
    data = yaml.safe_load(judged(app, builds(app)["10 inch"])["text"])
    data["gains"]["source"] = "me"
    data["vehicle"]["mass"] *= 1.0001  # the last digits
    said = app.command("hangar:open", {"text": yaml.safe_dump(data)})
    assert said["by_hand"] == []
    data["gains"]["rate"]["kp"][0] = 25.0
    data["vehicle"]["mass"] *= 1.01
    del data["px4"]
    data["name"] = "Tuned"
    said = app.command("hangar:open", {"text": yaml.safe_dump(data)})
    assert said["by_hand"] == ["vehicle", "gains", "px4"]


def test_a_drone_that_was_not_built_here(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    text = (ROOT / "drones" / "x500.yaml").read_text(encoding="utf-8")
    assert app.command("hangar:open", {"text": text}) == {"recipe": None}
    assert "Not valid YAML" in app.command("hangar:open", {"text": "a: ["})["error"]
    unknown = {"name": "X", "build": {**builds(app)["5 inch"], "frame": "nothing"}}
    reply = app.command("hangar:open", {"text": yaml.safe_dump(unknown)})
    assert "no frame 'nothing'" in reply["error"]
    empty = {"name": " ", "recipe": builds(app)["5 inch"]}
    assert "name" in app.command("hangar:judge", empty)["error"]


def test_builder_sends_a_built_drone_to_the_hangar(tmp_path, monkeypatch):
    """Started from the hangar, opened from a menu, saved and flown."""
    app = desktop(tmp_path, monkeypatch)
    app.window.create_confirmation_dialog = lambda *_: True
    text = judged(app, builds(app)["10 inch"])["text"]
    reply = app.command("new-drone", text)
    assert reply["screen"] == "Hangar" and reply["document"]["dirty"]
    path = tmp_path / "ten.yaml"
    monkeypatch.setattr(app, "choose", lambda *_: path)
    app.command("save-drone", text)
    assert load_drone(path).name == "Mine"
    assert app.command("open-drone")["screen"] == "Hangar"
    assert app.command("check")["inspection"]["ok"]
    assert app.command("course:drone")["name"] == "Mine"
    monkeypatch.setattr(app, "choose", lambda *_: ROOT / "drones" / "iris.yaml")
    assert app.command("open-drone")["screen"] == "Builder"
    assert app.command("new-drone")["screen"] == "Builder"


def test_the_licence_of_what_was_adapted_is_shown(tmp_path, monkeypatch):
    text = desktop(tmp_path, monkeypatch).command("licences")["text"]
    assert "Setuav contributors" in text and "CC BY 4.0" in text
    assert "The Iris's 3D model" in text


# ---- the screen -------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node (nodejs.org)")
def test_the_recipe_on_the_page():
    subprocess.run(
        ["node", "--test", ROOT / "tests" / "web" / "hangar.test.mjs"], check=True
    )


@pytest.mark.skipif(_browser() is None, reason="no Playwright with a browser here")
def test_a_drone_is_built_with_the_mouse_saved_and_flown(tmp_path, monkeypatch):
    """From the 10 inch: a load added, dragged and typed, the battery pushed into
    its place and brought back, a motor that does not fit; saved, it is the drone on
    screen, it opens again as it was, and the teacher flies it in Course."""
    from playwright.sync_api import sync_playwright

    from tribuna.server import start

    app = desktop(tmp_path, monkeypatch)
    app.window.create_confirmation_dialog = lambda *_: True
    path = tmp_path / "ten.yaml"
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
            page.get_by_role("button", name="Build a drone").click()
            # The bundled X500 is a file written by hand.
            page.get_by_text("x500.yaml was not built here").wait_for()
            page.get_by_role("button", name="10 inch").click()

            def settled(condition):
                """Wait for the drone to be so, and judged."""
                page.wait_for_function(
                    "() => { const s = window.nave?.get(); const r = s?.h?.now.recipe;"
                    "const v = s?.verdict; const n = (label) => "
                    "v.numbers.find((x) => x.label === label).value;"
                    f"return r && v && !s.live && ({condition}); }}"
                )

            def pixel(*point):
                return page.evaluate("p => window.nave.pixel(...p)", list(point))

            def at(ref):
                """The middle of a part's top, on screen."""
                solid = page.evaluate(
                    "r => { const l = window.nave.get().verdict.look;"
                    "return r === 'battery' ? l.battery : l.loads[+r.slice(4)]; }",
                    ref,
                )
                x, y, z = solid["at"]
                return [x, y, z - solid["size"][2] / 2]

            settled("n('Weight') === '1752 g' && !v.problems.length")
            assert page.get_by_role("button", name="Fly").get_attribute("data-disabled")

            # The computer goes, a load of one's own comes: 300 g, dragged forward.
            page.mouse.click(*pixel(*at("load0")))
            page.wait_for_function("window.nave.get().selected === 'load0'")
            page.keyboard.press("Delete")
            settled("r.loads.length === 0 && n('Weight') === '1578 g'")
            page.get_by_label("Filter the parts").fill("60 x 40")
            page.get_by_role("group", name="Load").get_by_role("button").click()
            settled("r.loads.length === 1 && n('Weight') === '1678 g'")
            weight = page.get_by_role("textbox", name="Weight")
            weight.fill("300")
            weight.press("Enter")
            settled("r.loads[0].mass === 0.3 && n('Weight') === '1878 g'")
            page.keyboard.press("t")
            page.wait_for_timeout(300)
            x, y, z = at("load0")
            page.mouse.move(*pixel(x, y, z))
            page.mouse.down()
            page.mouse.move(*pixel(x + 0.02, y, z), steps=3)
            page.mouse.move(*pixel(x + 0.041, y - 0.011, z), steps=3)
            page.mouse.up()
            settled("r.loads[0].forward === 0.04 && r.loads[0].right === -0.01")
            settled("n('Centre of mass').startsWith('6, -2,')")
            page.keyboard.press("ArrowRight")  # seen from above, the drone's right
            settled("r.loads[0].right === -0.005")

            # Under the plate the battery is in the way: said, and undone.
            page.keyboard.press("f")
            settled("v.problems.length === 1 && v.wrong.includes('load0')")
            page.get_by_text("it is in the same place as").wait_for()
            page.keyboard.press("Control+z")
            settled("r.loads[0].shelf === 'top' && !v.problems.length")

            # A propeller too large for the frame: dimmed, said if chosen.
            page.get_by_label("Filter the parts").fill("14 in")
            motor = page.get_by_role("button", name="MN3508")
            assert motor.get_attribute("data-dim")
            motor.click()
            settled("v.problems[0]?.startsWith('propellers: 14 in')")
            page.keyboard.press("Control+z")
            settled("!v.problems.length && s.h.future.length === 1")

            # One much smaller than the frame takes: a note.
            page.get_by_label("Filter the parts").fill("5.1 in")
            page.get_by_role("button", name="V2207 V2 KV1750").click()
            settled("v.notes.length === 1 && !v.wrong.includes('pair')")
            page.get_by_text("Note: propellers: 5.1 in is small").wait_for()
            page.keyboard.press("Control+z")
            settled("!v.notes.length && s.h.future.length === 1")

            built = page.evaluate("window.nave.get().h.now")
            page.keyboard.press("Control+s")
            page.get_by_role("button", name="Save", exact=True).wait_for()
            page.get_by_text("Ready to fly").wait_for()
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            assert data["name"] == "My 10 inch"
            recipe = recipe_from_dict(built["recipe"])
            assert recipe_from_dict(data["build"]) == recipe
            assert load_drone(path).profile.params.mass == pytest.approx(1.8777)
            assert not app.builder.docs["drone"].dirty

            # It flies: Course checks the course with it.
            page.get_by_role("button", name="Fly").click()
            page.wait_for_function(
                "window.pista?.get().verdict?.drone === 'My 10 inch' &&"
                "window.pista.get().verdict.path"
            )
            page.get_by_role("button", name="Fly", exact=True).click()
            page.wait_for_function("window.pista.get().flight", timeout=120_000)
            page.get_by_text("of 16 drones finish and stop").wait_for()

            # A gain changed by hand in the file is told when it opens again.
            data["gains"]["rate"]["kp"][0] = 21.0
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            page.get_by_text("Hangar", exact=True).click()
            page.wait_for_function("window.nave?.get().h.past.length === 5")
            page.get_by_role("button", name="Open", exact=True).click()
            page.get_by_text("Not the parts' numbers in gains").wait_for()
            settled("s.h.past.length === 0")
            assert not app.builder.docs["drone"].dirty
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
    assert not errors, errors
