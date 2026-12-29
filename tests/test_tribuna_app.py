"""Tests for the viewer's page (phase 18): its sources in tribuna/app,
compiled by Vite into tribuna/web, served by `tribuna.server` and shown by
`python -m tribuna`.

The compiled page lives in the repository so that Jineta runs without
Node.js; these tests check that it is the page its sources make (a source
changed without `npm run build` fails here), that the server sends it, and,
in a real browser when Playwright is installed, that it draws a course as
the simulator computes it (NED: up is -z)."""

import hashlib
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from jineta.campo.course import load_course
from jineta.picadero.drone import load_drone
from tests.test_film import _browser
from tribuna.preview import preview
from tribuna.server import CONTENT_TYPES, WEB, start

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "tribuna" / "app"
SKIP = {"node_modules", ".vite"}  # as vite.config.js skips them
FIRST = load_course(ROOT / "courses" / "first_course.yaml")
X500 = load_drone(ROOT / "drones" / "x500.yaml")


def digest(path: Path) -> str:
    """A file's SHA-256 with Windows line ends read as "\\n", as vite.config.js
    computes it (Git may check a file out with either)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def app_sources() -> list[str]:
    """Every source file of the page, relative to tribuna/app with "/"."""
    found = []
    for path in APP.rglob("*"):
        parts = path.relative_to(APP).parts
        if path.is_file() and not SKIP.intersection(parts):
            found.append("/".join(parts))
    return sorted(found)


def test_the_compiled_page_is_made_from_its_sources_as_they_are():
    """build.json, written by `npm run build`, holds the SHA-256 of every
    source the page was made from: they must be today's sources, all of
    them, and nothing else."""
    record = json.loads((WEB / "build.json").read_text(encoding="utf-8"))
    built = record["files"]
    inside = [name for name in built if not name.startswith("../")]
    assert sorted(inside) == app_sources(), (
        "the sources are not those the page was built from: run `npm run build` "
        "in tribuna/app"
    )
    stale = [name for name, sha in built.items() if digest(APP / name) != sha]
    assert not stale, f"changed since the last `npm run build` in tribuna/app: {stale}"


def test_the_sources_are_the_page_s_own():
    """The page and its build settings, the packages pinned to one version
    each (and locked), and the folder Vite writes to."""
    package = json.loads((APP / "package.json").read_text(encoding="utf-8"))
    for group in ("dependencies", "devDependencies"):
        for name, version in package[group].items():
            assert re.fullmatch(r"\d+\.\d+\.\d+", version), (name, version)
    lock = json.loads((APP / "package-lock.json").read_text(encoding="utf-8"))
    assert lock["packages"][""]["dependencies"] == package["dependencies"]
    for name in ("react", "@react-three/fiber", "@react-three/drei", "@mantine/core"):
        assert name in package["dependencies"]
    config = (APP / "vite.config.js").read_text(encoding="utf-8")
    assert 'resolve(HERE, "../web")' in config


def test_the_compiled_page_is_whole():
    """index.html, one script and one style sheet (fixed names), the build's
    record, the licences of the packages bundled in (three.js, React,
    Mantine...); nothing that points back to the sources."""
    files = sorted(p.relative_to(WEB).as_posix() for p in WEB.rglob("*") if p.is_file())
    assert files == [
        "LICENSES.txt",
        "assets/index.css",
        "assets/page.js",
        "build.json",
        "index.html",
    ]
    page = (WEB / "index.html").read_text(encoding="utf-8")
    assert '<div id="root"></div>' in page
    assert 'src="./assets/page.js"' in page and 'href="./assets/index.css"' in page
    assert "src/main.jsx" not in page
    for path in WEB.rglob("*"):
        if path.is_file():
            assert path.suffix in CONTENT_TYPES, path
    licences = (WEB / "LICENSES.txt").read_text(encoding="utf-8")
    for name in ("three", "react", "@react-three/fiber", "@mantine/core", "recharts"):
        assert f"## {name} - " in licences, name


def _get(url: str) -> tuple[bytes, str]:
    with urllib.request.urlopen(url, timeout=10) as answer:
        return answer.read(), answer.headers["Content-Type"]


def test_the_server_sends_the_page_and_the_same_api():
    server, url = start(preview(FIRST, X500), 0, WEB)
    try:
        page, kind = _get(url)
        assert b'<div id="root"></div>' in page and kind.startswith("text/html")
        script, kind = _get(url + "assets/page.js")
        assert kind.startswith("text/javascript") and len(script) > 100_000
        _, kind = _get(url + "assets/index.css")
        assert kind.startswith("text/css")
        course = json.loads(_get(url + "api/course?index=0&course=0")[0])
        assert course["name"] == FIRST.name and len(course["gates"]) == 4
    finally:
        server.shutdown()


@pytest.mark.skipif(_browser() is None, reason="no Playwright with a browser here")
def test_the_new_page_draws_the_course_in_ned():
    """In a real browser: the first course's four gates (each numbered),
    three obstacles and room, the camera's up -z (NED) looking at the
    server's focus from the server's direction (nearer or farther, the room
    fitted in the space the panels leave), the floor at z = 0 (a hair below
    it: under the lines), and no error on the page."""
    from playwright.sync_api import sync_playwright

    server, url = start(preview(FIRST, X500), 0, WEB)
    served = json.loads(_get(url + "api/course?index=0&course=0")[0])["camera"]
    errors: list[str] = []
    try:
        with sync_playwright() as playwright:
            engine = playwright.chromium.launch(
                executable_path=_browser(),
                args=["--use-angle=swiftshader", "--no-proxy-server"],
            )
            page = engine.new_page(viewport={"width": 800, "height": 500})
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on(
                "console",
                lambda message: (
                    errors.append(message.text) if message.type == "error" else None
                ),
            )
            page.goto(url)
            page.wait_for_function(
                "window.tribuna?.inspect && window.tribuna.inspect().ready",
                timeout=30_000,
            )
            page.wait_for_url(url + "#/preview")
            seen = page.evaluate("window.tribuna.inspect()")
            words = page.locator("#hud").inner_text()
            engine.close()
    finally:
        server.shutdown()
    assert errors == []
    assert seen["course"] == FIRST.name and f"preview: {FIRST.name}" in words
    assert seen["room"] == list(FIRST.room.size)
    assert seen["gates"] == seen["labels"] == 4 and seen["obstacles"] == 3
    assert seen["up"] == [0, 0, -1]
    assert seen["focus"] == pytest.approx(served["focus"], abs=1e-6)
    direction = np.subtract(seen["camera"], seen["focus"])
    wanted = np.subtract(served["position"], served["focus"])
    cosine = direction @ wanted / np.linalg.norm(direction) / np.linalg.norm(wanted)
    assert cosine == pytest.approx(1.0, abs=1e-9)
    length, width, _ = FIRST.room.size
    assert seen["floor"][:2] == [length / 2, width / 2]
    assert 0 < seen["floor"][2] < 0.01


# ---- the whole viewer (phase 18, step 3) ---------------------------------------------


class Page:
    """The new page in a real browser, on a server of `source`, at a size."""

    def __init__(self, source, size=(1400, 820), address=""):
        from playwright.sync_api import sync_playwright

        self.server, self.url = start(source, 0, WEB)
        self.errors: list[str] = []
        self.playwright = sync_playwright().start()
        self.engine = self.playwright.chromium.launch(
            executable_path=_browser(),
            args=["--use-angle=swiftshader", "--no-proxy-server"],
        )
        self.page = self.engine.new_page(viewport={"width": size[0], "height": size[1]})
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.goto(self.url + address)
        self.page.wait_for_function(
            "window.tribuna?.inspect && window.tribuna.inspect().ready",
            timeout=90_000,
        )

    def seen(self) -> dict:
        return self.page.evaluate("window.tribuna.inspect()")

    def js(self, code: str):
        return self.page.evaluate(code)

    def wait(self, condition: str) -> None:
        """Wait for the requested frame. Drawing 64 models can take seconds."""
        self.page.wait_for_function(condition, timeout=60_000)

    def close(self) -> None:
        self.engine.close()
        self.playwright.stop()
        self.server.shutdown()


@pytest.fixture
def swarm(tmp_path):
    from tests.swarm_run import swarm_run

    return swarm_run(tmp_path / "run")


def _three_quaternion(q):
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return [x, y, z, w]


@pytest.mark.skipif(_browser() is None, reason="no Playwright with a browser here")
def test_64_drones_with_their_model_where_the_recording_says(swarm):
    """The made-up run's 64 drones, each a copy of the X500's model, placed
    and turned as the recording's samples say (NED, BODY -> NED: three.js
    takes [x, y, z, w]); every propeller turning while its lap flies, the
    counter-clockwise ones (spin +1) the other way round from the clockwise;
    the laps' summary counts every ending; the list of laps scrolls inside
    the window."""
    from jineta.picadero.recording import read_recording

    page = Page(swarm)
    try:
        page.js("window.tribuna.feed.player.paused = true")
        page.js("window.tribuna.feed.player.seek(1.0)")
        page.wait("window.tribuna.engine.frame?.t === 1 && window.tribuna.engine.ready")
        seen = page.seen()
        assert len(seen["drones"]) == 64
        assert all(d["model"] == "x500" and d["visible"] for d in seen["drones"])
        recording = read_recording(sorted((swarm / "laps").glob("*.json"))[0])
        for k in (0, 17, 63):
            lap = recording.laps[k]
            sample = int(np.argmin(np.abs(lap.times - 1.0)))
            assert lap.times[sample] == pytest.approx(1.0)
            drone = seen["drones"][k]
            assert drone["position"] == pytest.approx(
                list(lap.positions[sample]), abs=1e-6
            )
            expected = _three_quaternion(lap.attitudes[sample])
            assert drone["quaternion"] == pytest.approx(expected, abs=1e-6)
        # Propellers: paused, they stand still; playing, they turn.
        first = seen["drones"][0]["rotors"]
        assert first[0] == first[1] == -first[2] == -first[3]  # spins + + - -
        page.js("window.tribuna.feed.player.paused = false")
        page.wait("window.tribuna.engine.frame.t > 1")
        later, spin = page.js(
            "[window.tribuna.inspect().drones[0].rotors, window.tribuna.engine.spin]"
        )
        # Seen from above (from -z), counter-clockwise is a negative turn about
        # z (down): rotors 0 and 1 (spin +1) at -angle, 2 and 3 at +angle.
        assert later != first and 0 < spin < 2 * np.pi
        assert later == pytest.approx([-spin, -spin, spin, spin])
        # The summary: 40 finished, 8 crashed, 8 out of time, 8 after the finish.
        counts = page.js(
            "Object.fromEntries([...document.querySelectorAll('[data-testid=summary] "
            "[data-state]')].map(e => [e.dataset.state, +e.dataset.count]))"
        )
        assert counts == {"finished": 40, "crashed": 8, "timeout": 8, "overran": 8}
        # Every lap listed; the list scrolls, inside the window.
        rows = page.js(
            "document.querySelectorAll('[data-testid=lap-list] [data-lap]').length"
        )
        assert rows == 64
        box = page.js(
            "(() => { const v = document.querySelector('[data-testid=lap-list] "
            ".mantine-ScrollArea-viewport'); const r = v.getBoundingClientRect(); "
            "return {bottom: r.bottom, scroll: v.scrollHeight, client: v.clientHeight,"
            " height: window.innerHeight}; })()"
        )
        assert box["bottom"] <= box["height"] and box["scroll"] > box["client"]
        assert page.errors == []
    finally:
        page.close()


@pytest.mark.skipif(_browser() is None, reason="no Playwright with a browser here")
def test_the_keys_and_the_charts(swarm):
    """h: the first drone's spheres; t: the teacher's path; g: the camera
    follows the first drone; →: the next recording, the first's lap as a
    trail; p: no panels; a click on a chart plays the recording there."""
    page = Page(swarm)
    try:
        page.js("window.tribuna.feed.player.paused = true")
        seen = page.seen()
        assert seen["plan"] is True and seen["trails"] == 0
        assert not any(d["hitbox"] for d in seen["drones"])
        page.page.keyboard.press("h")
        page.page.keyboard.press("t")
        page.wait("window.tribuna.inspect().drones[0].hitbox")
        seen = page.seen()
        assert [d["hitbox"] for d in seen["drones"][:2]] == [True, False]
        assert seen["plan"] is False
        page.page.keyboard.press("g")
        page.wait("window.tribuna.inspect().view.follow")
        seen = page.seen()
        gap = np.subtract(seen["camera"], seen["drones"][0]["position"])
        assert seen["view"]["follow"] and np.linalg.norm(gap) == pytest.approx(3.5)
        assert seen["focus"] == pytest.approx(seen["drones"][0]["position"])
        page.page.keyboard.press("ArrowRight")
        page.wait(
            "window.tribuna.engine.frame?.index === 1 && window.tribuna.engine.ready"
        )
        page.wait(
            "document.querySelector('[data-testid=recording-label]')"
            ".textContent.includes('2 / 2')"
        )
        seen = page.seen()
        assert page.js("window.tribuna.feed.player.index") == 1
        assert seen["trails"] == 1
        assert "2 / 2" in page.page.get_by_test_id("recording-label").inner_text()
        # A click on the lap time chart, half way along its axis (0 to 20 000
        # steps): the recording at 10 000.
        grid = page.page.locator("[data-testid=chart-times] .recharts-cartesian-grid")
        box = grid.bounding_box()
        middle = (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.page.mouse.move(*middle)
        page.page.mouse.click(*middle)
        page.wait("window.tribuna.feed.player.index === 0")
        assert page.js("window.tribuna.feed.player.index") == 0
        page.page.keyboard.press("p")
        page.wait("!document.getElementById('hud')")
        assert page.js("document.getElementById('hud')") is None
        assert page.seen()["view"]["panels"] is False
        assert page.errors == []
    finally:
        page.close()


@pytest.mark.skipif(_browser() is None, reason="no Playwright with a browser here")
def test_a_preview_and_a_drone_with_no_model(tmp_path):
    """A preview: the Iris's model standing, its propellers still, no charts.
    A drone whose shape fits no model: drawn from its shape (no rotors to
    spin), as before phase 18."""
    from jineta.picadero.recording import DroneShape, drone_shape
    from tests.swarm_run import swarm_run

    page = Page(preview(FIRST, load_drone(ROOT / "drones" / "iris.yaml")))
    try:
        page.page.wait_for_timeout(600)
        seen = page.seen()
        (drone,) = seen["drones"]
        assert drone["model"] == "iris" and drone["rotors"] == [0, 0, 0, 0]
        assert drone["parts"] > 4  # the model's frame and four propellers
        assert page.js("document.getElementById('charts')") is None
        assert "preview" in page.page.locator("#hud").inner_text()
        assert page.errors == []
    finally:
        page.close()
    iris = drone_shape(load_drone(ROOT / "drones" / "iris.yaml").profile)
    odd = DroneShape(iris.rotors * 1.2, iris.spins, 0.15, iris.hitbox_centers,
                     iris.hitbox_radii)  # fmt: skip
    page = Page(swarm_run(tmp_path / "odd", drones=3, recordings=1, shape=odd))
    try:
        drones = page.seen()["drones"]
        assert len(drones) == 3
        assert all(d["model"] is None and d["rotors"] == [] for d in drones)
        assert all(d["parts"] == 3 for d in drones)  # body, discs each way
        assert page.errors == []
    finally:
        page.close()


@pytest.mark.skipif(_browser() is None, reason="no Playwright with a browser here")
def test_a_drone_built_in_the_hangar_is_drawn_from_its_parts(tmp_path):
    """Phase 22b: sixteen of the hangar's 10 inch. Each has its body and four rotors
    that turn as their spins say; the first, close, has many more meshes than the
    others, which are light. In a preview it is alone, and still."""
    from jineta.guarnes.build import assemble, contents, recipe_from_dict
    from jineta.guarnes.catalog import catalog
    from jineta.picadero.drone import drone_from_dict
    from jineta.picadero.recording import drone_shape
    from tests.swarm_run import swarm_run

    recipe = recipe_from_dict(catalog().builds["10 inch"])
    drone = drone_from_dict(contents(assemble(recipe), "Mine"))
    shape = drone_shape(drone.profile, drone.build)
    page = Page(swarm_run(tmp_path / "built", drones=16, recordings=1, shape=shape))
    try:
        page.wait("window.tribuna.inspect().drones[0].rotors[0] !== 0")
        drones = page.seen()["drones"]
        assert len(drones) == 16 and all(d["model"] == "parts" for d in drones)
        assert drones[0]["parts"] > 30
        assert all(d["parts"] == 5 for d in drones[1:])
        turns = np.array([d["rotors"] for d in drones])
        # Spin +1 is counter-clockwise from above: a negative turn about z (down).
        flying = np.all(turns != 0.0, axis=1)
        assert flying[0] and np.all(np.sign(turns[flying]) == -np.sign(shape.spins))
        assert page.errors == []
    finally:
        page.close()
    page = Page(preview(FIRST, drone))
    try:
        (alone,) = page.seen()["drones"]
        assert alone["model"] == "parts" and alone["rotors"] == [0, 0, 0, 0]
        assert alone["parts"] == drones[0]["parts"]
        assert page.errors == []
    finally:
        page.close()


# ---- the app's screens (phase 18, step 5) -------------------------------------------


@pytest.mark.skipif(_browser() is None, reason="no Playwright with a browser here")
def test_preview_address_and_history():
    """A menu can navigate by hash. A run needs another source. Back, Forward
    and the link to the available screen stay in this document."""
    page = Page(preview(FIRST, X500), size=(800, 500), address="#/preview")
    try:
        tab = page.page
        tab.locator("main[data-screen=preview] #hud").wait_for()
        assert tab.locator("header #top").count() == 1
        assert tab.locator("#charts, [role=slider]").count() == 0
        tab.get_by_role("button", name="collision spheres").click()
        page.wait("window.tribuna.inspect().drones[0].hitbox")
        camera = page.seen()["camera"]
        page.js("window.originalFeed = window.tribuna.feed")
        page.js("window.initialCamera = window.tribuna.engine.camera")
        page.js("location.hash = '#/run'")
        link = tab.locator("main[data-screen=run] a[href='#/preview']")
        link.wait_for()
        assert tab.locator("#hud, #charts, header").count() == 0
        tab.go_back()
        tab.locator("main[data-screen=preview] #hud").wait_for()
        tab.go_forward()
        link.click()
        tab.locator("main[data-screen=preview] #hud").wait_for()
        page.wait("window.tribuna.inspect().drones[0].hitbox")
        page.wait("window.tribuna.engine.camera !== window.initialCamera")
        assert page.seen()["camera"] == pytest.approx(camera)
        assert page.js("window.originalFeed === window.tribuna.feed")
        assert page.errors == []
    finally:
        page.close()


@pytest.mark.skipif(_browser() is None, reason="no Playwright with a browser here")
def test_run_address_while_waiting_and_when_the_recordings_arrive(tmp_path):
    """The viewer may open before the run folder exists. An unknown address
    recovers to that run. It gains its controls and charts without a reload."""
    from playwright.sync_api import sync_playwright

    from tests.swarm_run import swarm_run

    folder = tmp_path / "later"
    server, url = start(folder)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                executable_path=_browser(),
                args=["--use-angle=swiftshader", "--no-proxy-server"],
            )
            tab = browser.new_page()
            tab.goto(url + "?keep=1#/missing")
            tab.wait_for_url(url + "?keep=1#/run")
            tab.get_by_text("Waiting for the first recording…").wait_for()
            tab.reload()
            tab.locator("main[data-screen=run]").wait_for()
            swarm_run(folder, drones=2)
            tab.locator("main[data-screen=run] #charts").wait_for()
            assert tab.locator("header [role=slider]").count() == 2
            tab.evaluate("location.hash = '#/preview'")
            tab.locator("main[data-screen=preview] a[href='#/run']").click()
            tab.locator("main[data-screen=run] #charts").wait_for()
            browser.close()
    finally:
        server.shutdown()


# ---- the film (phase 17, in the page of phase 18) ------------------------------------


@pytest.mark.skipif(_browser() is None, reason="no Playwright with a browser here")
def test_the_film_steps_the_page_itself(swarm):
    """At /?film: no panels; nothing moves by itself (the canvas's loop is
    stopped); window.tribuna.film(dt, view) moves the lap clock by dt times
    the speed, puts the camera at the view and says the drones are drawn;
    the hitbox and the plan as the film asks (tribuna.film's calls)."""
    from playwright.sync_api import sync_playwright

    server, url = start(swarm, 0, WEB)
    try:
        with sync_playwright() as playwright:
            engine = playwright.chromium.launch(
                executable_path=_browser(),
                args=["--use-angle=swiftshader", "--no-proxy-server"],
            )
            page = engine.new_page(viewport={"width": 640, "height": 360})
            page.goto(url + "?film")
            page.wait_for_function(
                "window.tribuna?.film && window.tribuna.film(0)", timeout=60_000
            )
            assert page.evaluate("document.getElementById('hud')") is None
            assert page.evaluate("document.getElementById('top')") is None
            assert page.url == url + "?film"
            assert page.locator("main, header").count() == 0
            page.evaluate(
                """() => { const t = window.tribuna; t.state.player.seek(1.0);
                t.showPlan(false); t.showHitbox(true); }"""
            )
            page.wait_for_timeout(500)  # a loop of its own would move the clock
            assert page.evaluate("window.tribuna.state.player.t") == 1.0
            view = {"position": [2.0, 9.0, -3.0], "target": [6.0, 5.0, -1.5]}
            ready = page.evaluate("v => window.tribuna.film(0.25, v)", view)
            seen = page.evaluate("window.tribuna.inspect()")
            t = page.evaluate("window.tribuna.state.player.t")
            engine.close()
    finally:
        server.shutdown()
    assert ready is True and t == pytest.approx(1.25)
    assert seen["camera"] == pytest.approx(view["position"])
    assert seen["focus"] == pytest.approx(view["target"])
    assert seen["plan"] is False and seen["drones"][0]["hitbox"] is True
    assert not seen["view"]["panels"]
