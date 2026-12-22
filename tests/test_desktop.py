"""Window independent tests of the native commands and preferences."""

from pathlib import Path
from types import SimpleNamespace

from estribo.desktop import MENUS, SECTIONS, Bridge, Desktop, Workspace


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
    assert "error" in app.command("recent", -1)
    assert "error" in app.command("write", "/tmp/file")
    assert "MIT License" in app.command("licences")["text"]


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
        import pytest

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
            page.keyboard.press("Escape")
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
