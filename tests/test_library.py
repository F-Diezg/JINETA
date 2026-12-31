"""The library (phase 23): its sheet read strictly, every drone of drones/ in it, each
number with its origin, the flights that were measured flown again; its questions; and
its screen in a real browser: three drones compared, one taken to the hangar."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from jineta.core.strict import FileError
from jineta.picadero.drone import load_drone
from taller.__main__ import main
from taller.library import (
    COMPARED,
    DRONES,
    FLOWN,
    ORIGINS,
    compared,
    flights,
    library,
    read_library,
    size,
    thrust_to_weight,
)
from tests.test_desktop import desktop
from tests.test_film import _browser
from tools.measure_library import courses, flown, trained

ENTRY = dict(
    file="a.yaml",
    use="To fly",
    page="https://example.org",
    origins=dict.fromkeys(COMPARED, "published"),
)


def test_every_drone_that_comes_with_jineta_is_in_it():
    assert sorted(e.file for e in library()) == sorted(
        path.name for path in DRONES.glob("*.yaml")
    )
    assert set(flights()) == {entry.key for entry in library()}


@pytest.mark.parametrize(
    "change, message",
    [
        ({"origins": {**ENTRY["origins"], "mass": "guessed"}}, "origins.mass"),
        ({"origins": {"mass": "published"}}, "origins"),
        ({"page": "example.org"}, "page"),
        ({"use": " "}, "use"),
        ({"colour": "red"}, "colour"),
    ],
)
def test_a_mistake_in_the_sheet_says_where_it_is(change, message):
    assert read_library([ENTRY])[0].key == "a"
    with pytest.raises(FileError, match=message):
        read_library([{**ENTRY, **change}])


def test_no_drone_twice():
    with pytest.raises(FileError, match="twice"):
        read_library([ENTRY, ENTRY])


def test_only_a_drone_made_of_parts_opens_in_the_hangar():
    for entry in library():
        assert (load_drone(DRONES / entry.file).build is None) == bool(entry.hangar)


def test_what_is_compared_is_the_drone_s():
    """The numbers of the table are the file's, worked out by hand, in the same rows for
    every drone; and all say where they come from."""
    shown = {d["key"]: d for d in compared()}
    labels = [row["label"] for row in shown["iris"]["rows"]]
    for drone in shown.values():
        assert [row["label"] for row in drone["rows"]] == labels
        assert all(row["origin"] in (*ORIGINS, FLOWN) for row in drone["rows"])
        assert all(row["about"] for row in drone["rows"])
        assert drone["sources"][0]["section"] == "vehicle"
    of = {row["label"]: row for row in shown["iris"]["rows"]}
    assert of["Weight"]["value"] == "1520 g" and of["Weight"]["origin"] == "model"
    # Its rotors: 0.13 m ahead and 0.22 aside, 0.13 behind and 0.20 aside.
    assert of["Size"]["value"] == f"{1e3 * np.hypot(0.26, 0.42):.0f} mm"
    # 4 x 5.84e-6 x 1100^2 N over 1.52 kg.
    ratio = 4 * 5.84e-6 * 1100**2 / (1.52 * 9.80665)
    assert of["Thrust / weight"]["value"] == f"{ratio:.2f}" == "1.90"
    assert of["Hover thrust"]["value"] == f"{100 / ratio:.0f} %"
    assert of["Motor lag"]["value"] == "12.5 / 25 ms"
    assert of["Largest lean"]["value"] == "45°"
    racer = {row["label"]: row for row in shown["tii_racer"]["rows"]}
    assert racer["Motor lag"] == {**racer["Motor lag"], "origin": "estimated"}
    assert racer["Motor lag"]["value"] == "32 ms"
    laps = [lap["finished"] for lap in flights()["tii_racer"]["random"]]
    assert racer["6 random courses"]["value"] == f"{100 * np.mean(laps):.0f} %"
    assert f"{100 * min(laps):.0f} %" in racer["6 random courses"]["about"]


def test_the_agile_one_is_the_only_one_between_5_and_10():
    ratios = {e.key: thrust_to_weight(load_drone(DRONES / e.file)) for e in library()}
    assert [key for key, ratio in ratios.items() if ratio > 5] == ["tii_racer"]
    assert all(1.5 < ratio < 10 for ratio in ratios.values())


def test_they_are_of_different_sizes():
    sizes = sorted(size(load_drone(DRONES / e.file)) for e in library())
    assert sizes[0] < 0.1 < sizes[1] < 0.25 < sizes[2]


# ---- the flights --------------------------------------------------------------------


def test_the_flights_kept_are_today_s():
    """The new drones flown again on the first course, as they were measured: a change
    of the engine or of a drone that moves them asks for a new measurement."""
    first, others = courses()
    data = json.loads(
        (Path(__file__).parents[1] / "taller/library_flights.json").read_text("utf-8")
    )
    assert len(others) == 6 and data["flown"] == 256
    for key in ("crazyflie", "tii_racer"):
        now = flown(load_drone(DRONES / f"{key}.yaml"), first, 256)
        kept = data["drones"][key]["first"]
        assert now["finished"] == pytest.approx(kept["finished"], abs=0.01)
        assert now["lap_time"] == pytest.approx(kept["lap_time"], abs=0.02)


def test_a_training_is_read_from_its_summary(tmp_path):
    first, _ = courses()
    drone = load_drone(DRONES / "crazyflie.yaml")
    (tmp_path / "jineta").mkdir()
    report = dict(
        drone=drone.name, course=first.name, requested=10, seed=3,
        policy=dict(finished=192, n=256, seconds=5.12345),
    )  # fmt: skip
    path = tmp_path / "jineta" / "summary.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert trained(tmp_path, drone, first) == dict(
        finished=0.75, lap_time=5.123, steps=10, seed=3
    )
    with pytest.raises(SystemExit, match="not a training of the X500"):
        trained(tmp_path, load_drone(DRONES / "x500.yaml"), first)


def test_it_is_printed(capsys):
    assert main(["library"]) == 0
    said = capsys.readouterr().out
    for entry in library():
        assert load_drone(DRONES / entry.file).name in said
    assert "32 ms ?" in said and "72 ms m" in said and "? estimated here" in said


# ---- the app ------------------------------------------------------------------------


def test_one_of_them_is_put_to_use(tmp_path, monkeypatch):
    """It becomes the drone open now, for Course, Preview and Training: an example that
    comes with Jineta, which is never written over nor kept among the recent files."""
    app = desktop(tmp_path, monkeypatch)
    app.window.create_confirmation_dialog = lambda *_: True
    shown = app.command("library:list")
    assert shown["most"] == 3 and len(shown["drones"]) == len(library())
    reply = app.command("library-drone", {"key": "crazyflie"})
    assert reply["document"]["name"] == "crazyflie.yaml" and reply["document"]["sample"]
    assert reply["recent"] == []
    assert app.command("course:drone")["name"] == "Crazyflie 2.1"
    assert app.command("check")["inspection"]["ok"]
    monkeypatch.setattr(app, "choose", lambda *_: DRONES / "crazyflie.yaml")
    said = app.command("save-drone", "name: mine")
    assert "outside the bundled examples" in said["error"]
    for key, screen in (("tii_racer", "Hangar"), ("hovergames", "Builder")):
        reply = app.command("library-drone", {"key": key})
        assert reply["screen"] == screen
    text = app.builder.docs["drone"].text
    assert app.command("hangar:open", {"text": text}) == {"recipe": None}


def test_nothing_else_is_opened_from_it(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    for key in ("../x500", "nothing", "library"):
        said = app.command("library-drone", {"key": key})
        assert "no such drone" in said["error"]
    assert "error" in app.command("library-course", {"key": "iris"})
    # An edit not saved is asked about, and stays if so chosen.
    app.command("dirty-drone", True)
    app.window = SimpleNamespace(create_confirmation_dialog=lambda *_: False)
    assert "document" not in app.command("library-drone", {"key": "iris"})
    assert app.builder.docs["drone"].path.name == "x500.yaml"


@pytest.mark.parametrize("key", ["tii_racer", "x500_v2"])
def test_the_hangar_opens_them_as_they_are(tmp_path, monkeypatch, key):
    app = desktop(tmp_path, monkeypatch)
    text = (DRONES / f"{key}.yaml").read_text(encoding="utf-8")
    opened = app.command("hangar:open", {"text": text})
    assert opened["by_hand"] == []
    asked = {k: opened[k] for k in ("name", "recipe", "comments")}
    reply = app.command("hangar:judge", asked)
    assert reply["problems"] == [] and reply["notes"] == []
    weight = 1e3 * load_drone(DRONES / f"{key}.yaml").profile.params.mass
    assert sum(w["grams"] for w in reply["weights"]) == pytest.approx(weight, abs=0.1)
    assert ("cage" in reply["look"]["frame"]) == (key == "tii_racer")


@pytest.mark.skipif(_browser() is None, reason="no Playwright with a browser here")
def test_the_screen(tmp_path, monkeypatch):
    """Three drones side by side; one more takes the place of the first; the last one
    stays; the sources of one; it is used without leaving the screen, and the racer
    opens in the hangar."""
    from playwright.sync_api import sync_playwright

    from tribuna.server import start

    app = desktop(tmp_path, monkeypatch)
    app.window.create_confirmation_dialog = lambda *_: True
    server, url = start(app.source)
    errors: list[str] = []
    try:
        with sync_playwright() as driver:
            browser = driver.chromium.launch(
                executable_path=_browser(),
                args=["--use-angle=swiftshader", "--no-proxy-server"],
            )
            page = browser.new_page(viewport={"width": 960, "height": 680})
            page.set_default_timeout(60_000)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.expose_function("desktopCommand", app.command)
            page.add_init_script("window.pywebview={api:{call:window.desktopCommand}}")
            page.goto(url + "?desktop#/home")
            page.get_by_role("button", name="Choose a real drone").click()

            def names():
                return page.locator("thead th").all_inner_texts()

            page.get_by_text("Worth knowing").wait_for()
            assert names() == ["Crazyflie 2.1", "TII racer", "Holybro X500 V2"]
            lag = page.get_by_role("row", name="Motor lag")
            assert "32 ms\nestimated" in lag.inner_text()
            shelf = page.get_by_role("region", name="Drones")
            shelf.get_by_role("button", name="Iris").click()
            assert names() == ["TII racer", "Holybro X500 V2", "Iris"]
            shelf.get_by_role("button", name="Iris").click()
            shelf.get_by_role("button", name="TII racer").click()
            for _ in range(2):  # the last one does not go
                shelf.get_by_role("button", name="Holybro X500 V2").click()
            assert names() == ["Holybro X500 V2"]
            shelf.get_by_role("button", name="Crazyflie").click()
            page.get_by_label("Sources of the Crazyflie").click()
            page.get_by_text("Bitcraze's data sheet of the Crazyflie 2.1").wait_for()
            page.keyboard.press("Escape")
            page.get_by_label("Use the Crazyflie").click()
            page.get_by_text("In use", exact=True).wait_for()
            assert page.url.endswith("#/library")
            assert app.builder.docs["drone"].path.name == "crazyflie.yaml"
            # Nothing wider than the window, at its smallest.
            wide = (
                "(m => m.scrollWidth <= m.clientWidth)(document.querySelector('main'))"
            )
            assert page.evaluate(wide)
            shelf.get_by_role("button", name="TII racer").click()
            page.get_by_label("Open the TII racer").click()
            page.wait_for_function("window.nave?.get().verdict?.look.frame.cage")
            assert page.url.endswith("#/hangar")
            page.get_by_text("Ready to fly").wait_for()
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
    assert not errors, errors
