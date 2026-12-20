"""Tests for the viewer's new page (phase 18): its sources in tribuna/app,
compiled by Vite into tribuna/web_next, served by `tribuna.server` and shown
by `python -m tribuna --next`.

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

import pytest

import tribuna.__main__ as tribuna_main
from jineta.campo.course import load_course
from jineta.picadero.drone import load_drone
from tests.test_film import _browser
from tribuna.preview import preview
from tribuna.server import CONTENT_TYPES, WEB, WEB_NEXT, start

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
    record = json.loads((WEB_NEXT / "build.json").read_text(encoding="utf-8"))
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
    assert 'resolve(HERE, "../web_next")' in config


def test_the_compiled_page_is_whole():
    """index.html, one script and one style sheet (fixed names), the build's
    record; nothing that points back to the sources."""
    files = sorted(
        p.relative_to(WEB_NEXT).as_posix() for p in WEB_NEXT.rglob("*") if p.is_file()
    )
    assert files == ["assets/index.css", "assets/page.js", "build.json", "index.html"]
    page = (WEB_NEXT / "index.html").read_text(encoding="utf-8")
    assert '<div id="root"></div>' in page
    assert 'src="./assets/page.js"' in page and 'href="./assets/index.css"' in page
    assert "src/main.jsx" not in page
    for path in WEB_NEXT.rglob("*"):
        if path.is_file():
            assert path.suffix in CONTENT_TYPES, path


def _get(url: str) -> tuple[bytes, str]:
    with urllib.request.urlopen(url, timeout=10) as answer:
        return answer.read(), answer.headers["Content-Type"]


def test_the_server_sends_the_new_page_and_the_same_api():
    server, url = start(preview(FIRST, X500), 0, WEB_NEXT)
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
    server, url = start(preview(FIRST, X500))  # the old page is still the default
    try:
        assert _get(url)[0] == (WEB / "index.html").read_bytes()
    finally:
        server.shutdown()


@pytest.mark.parametrize(("flags", "folder"), [([], WEB), (["--next"], WEB_NEXT)])
def test_next_serves_the_new_page(monkeypatch, flags, folder):
    """`python -m tribuna <course> --next` serves tribuna/web_next."""
    asked = {}

    class Stop(Exception):
        pass

    def fake_start(source, port, web):
        asked["web"] = web
        raise Stop

    monkeypatch.setattr(tribuna_main, "start", fake_start)
    with pytest.raises(Stop):
        tribuna_main.main([str(ROOT / "courses" / "first_course.yaml"), *flags])
    assert asked["web"] == folder


@pytest.mark.skipif(_browser() is None, reason="no Playwright with a browser here")
def test_the_new_page_draws_the_course_in_ned():
    """In a real browser: the first course's four gates (each numbered),
    three obstacles and room, the camera's up -z (NED), the floor at z = 0
    (a hair below it: under the lines), and no error on the page."""
    from playwright.sync_api import sync_playwright

    server, url = start(preview(FIRST, X500), 0, WEB_NEXT)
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
                "window.tribuna && window.tribuna.inspect", timeout=30_000
            )
            seen = page.evaluate("window.tribuna.inspect()")
            name = page.get_by_test_id("course-name").inner_text()
            engine.close()
    finally:
        server.shutdown()
    assert errors == []
    assert name == seen["course"] == FIRST.name
    assert seen["room"] == list(FIRST.room.size)
    assert seen["gates"] == seen["labels"] == 4 and seen["obstacles"] == 3
    assert seen["up"] == [0, 0, -1]
    assert seen["camera"] == pytest.approx(served["position"], abs=1e-6)
    assert seen["focus"] == pytest.approx(served["focus"], abs=1e-6)
    length, width, _ = FIRST.room.size
    assert seen["floor"][:2] == [length / 2, width / 2]
    assert 0 < seen["floor"][2] < 0.01
