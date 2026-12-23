"""Window independent tests of the native commands and preferences."""

import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from estribo.desktop import MENUS, SECTIONS, Bridge, Desktop, Workspace
from estribo.runtime import single_instance


def desktop(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return Desktop(SimpleNamespace(), Workspace(tmp_path / "prefs.json"))


def test_menu_and_recent_files(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    assert list(MENUS["View"]) == list(SECTIONS)
    assert (app.workspace.root / "runs").is_dir()
    monkeypatch.setattr(app, "choose", lambda *_: tmp_path / "a b")
    app.command("workspace")
    for i in range(12):
        app.workspace.remember("course", tmp_path / f"{i}.yaml")
    again = Workspace(tmp_path / "prefs.json")
    assert again.root == tmp_path / "a b"
    assert len(again.recent) == 10
    assert "missing" in app.command("recent", 0)["error"]
    # The last item exists: a negative index must not reach it.
    present = tmp_path / "present.yaml"
    present.write_text(app.builder.docs["course"].text, encoding="utf-8")
    app.workspace.recent.append(["course", str(present)])
    for index in (-1, 11, True, "0", None):
        assert app.command("recent", index)["error"] == "Unknown recent file"
    assert "error" in app.command("write", "/tmp/file")
    assert "MIT License" in app.command("licences")["text"]


def test_only_one_window(tmp_path):
    """A second Jineta is refused, in this process or another, and the lock
    goes when the first one ends, even killed with the file left behind."""
    lock = tmp_path / "new folder" / "window.lock"
    code = (
        "import sys, pathlib; from estribo.runtime import single_instance\n"
        "with single_instance(pathlib.Path(sys.argv[1])):\n"
        "    print('open', flush=True); sys.stdin.read()"
    )
    command = [sys.executable, "-c", code, str(lock)]
    with single_instance(lock):
        with pytest.raises(RuntimeError, match="already open"), single_instance(lock):
            pass
        second = subprocess.run(command, input="", capture_output=True, text=True)
        assert second.returncode and "already open" in second.stderr
    first = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        assert first.stdout.readline().strip() == "open"
        with pytest.raises(RuntimeError), single_instance(lock):
            pass
    finally:
        first.kill()
        first.communicate()
    assert lock.is_file()
    with single_instance(lock):
        pass


def test_launch_holds_the_lock(tmp_path, monkeypatch):
    """The window opens with the lock taken. The self test needs none."""
    import estribo.__main__
    from estribo import runtime

    monkeypatch.setattr(runtime, "preferences", lambda: tmp_path)
    monkeypatch.setattr(runtime, "check_browser", lambda: None)
    monkeypatch.setattr(sys, "argv", ["Jineta"])
    opened = []

    def window():
        with pytest.raises(RuntimeError), single_instance(tmp_path / "window.lock"):
            pass
        opened.append(True)

    monkeypatch.setattr(estribo.__main__, "main", window)
    runtime.launch()
    assert opened
    monkeypatch.setattr(runtime, "self_test", lambda: opened.append("checked"))
    monkeypatch.setattr(sys, "argv", ["Jineta", "--self-test"])
    with single_instance(tmp_path / "window.lock"):
        runtime.launch()
    assert opened == [True, "checked"]


def test_bridge(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    bridge = Bridge(app, "http://127.0.0.1:123/?desktop")
    app.window.get_current_url = lambda: "http://127.0.0.1:123/?desktop#/home"
    assert "recent" in bridge.call("state")
    app.window.get_current_url = lambda: "https://example.org"
    assert "error" in bridge.call("state")


def test_desktop_page(tmp_path, monkeypatch):
    from tests.test_film import _browser

    if not _browser():
        pytest.skip("Needs Playwright and a browser")
    from playwright.sync_api import sync_playwright

    from tribuna.server import start

    app = desktop(tmp_path, monkeypatch)
    server, url = start(app.source)
    try:
        with sync_playwright() as driver:
            browser = driver.chromium.launch(
                executable_path=_browser(),
                args=["--use-angle=swiftshader", "--no-proxy-server"],
            )
            page = browser.new_page()
            page.expose_function("desktopCommand", app.command)
            page.add_init_script("window.pywebview={api:{call:window.desktopCommand}}")
            page.goto(url + "?desktop#/home")
            page.get_by_text(str(app.workspace.root), exact=True).wait_for()
            page.get_by_text("Open Builder").click()
            page.wait_for_url("**#/builder")
            page.evaluate("dispatchEvent(new CustomEvent('jineta',{detail:'Guide'}))")
            page.get_by_role("dialog").get_by_text(
                "Start in Builder", exact=False
            ).wait_for()
            page.get_by_role("button", name="Close").click()
            page.get_by_role("dialog").wait_for(state="detached")
            page.evaluate(
                "dispatchEvent(new CustomEvent('jineta',{detail:'Controls'}))"
            )
            keys = page.get_by_role("dialog").inner_text()
            for key in "RGHTPCKL":  # every letter the viewer listens to
                assert re.search(rf"\b{key}\b", keys), key
            page.keyboard.press("Escape")
            page.get_by_role("dialog").wait_for(state="detached")
            monkeypatch.setattr(app, "choose", lambda *_: tmp_path / "empty")
            (tmp_path / "empty").mkdir()
            page.evaluate("""() => {
                const normal=window.fetch;
                window.fetch=(url,...args)=>{
                    const reply=normal(url,...args);
                    if(!url.includes("poll") || window.release) return reply;
                    return new Promise(resolve=>{window.release=()=>resolve(reply)});
                };
                dispatchEvent(new CustomEvent("jineta",{detail:"preview"}));
            }""")
            page.wait_for_function("!!window.release")
            page.evaluate("dispatchEvent(new CustomEvent('jineta',{detail:'open'}))")
            page.wait_for_function("window.tribuna?.feed?.source==='run'")
            page.evaluate("window.release()")
            page.wait_for_function("window.tribuna.feed.version>=2")
            assert page.evaluate("window.tribuna.feed.source") == "run"
            assert page.evaluate("window.tribuna.feed.player.entries.length") == 0
            page.evaluate("dispatchEvent(new CustomEvent('jineta',{detail:'preview'}))")
            page.wait_for_function("window.tribuna?.feed?.source==='preview'")
            page.get_by_role("button", name="Builder", exact=True).click()
            field = page.get_by_label("course YAML")
            field.focus()
            page.keyboard.press("Control+End")
            page.keyboard.type("# gth rp")
            assert field.input_value().endswith("# gth rp")
            assert not page.locator("canvas").count()
            page.get_by_text("Course *", exact=True).wait_for()
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
