"""python -m estribo opens Jineta in a native window."""

import json
import multiprocessing
import os


def main() -> None:
    """Divert worker processes before loading NumPy or the window."""
    multiprocessing.freeze_support()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import webview
    from webview.menu import Menu, MenuAction

    from estribo.desktop import MENUS, Bridge, Desktop, Workspace
    from tribuna.server import Source, start

    workspace = Workspace()
    source = Source(workspace.root / "runs")
    server, base = start(source)
    url = base + "?desktop"
    try:

        def send(action: str) -> None:
            if action == "exit":
                window.destroy()
            else:
                window.run_js(
                    "window.dispatchEvent(new CustomEvent('jineta',"
                    "{detail:" + json.dumps(action) + "}))"
                )

        menus = [
            Menu(
                title,
                [
                    MenuAction(label, lambda a=action: send(a))
                    for label, action in entries.items()
                ],
            )
            for title, entries in MENUS.items()
        ]
        window = webview.create_window(
            "Jineta",
            url + "#/home",
            width=1440,
            height=900,
            min_size=(960, 680),
            background_color="#0b0f15",
        )
        desktop = Desktop(window, workspace, source)
        window.events.closing += desktop.closing
        bridge = Bridge(desktop, url)

        def call(action, arg=None):
            return bridge.call(action, arg)

        window.expose(call)
        try:
            webview.start(menu=menus)
        finally:
            desktop.job.shutdown()
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    from estribo.runtime import launch

    launch()
