"""PyInstaller entry point. Workers must branch before importing the GUI."""

if __name__ == "__main__":
    from estribo.runtime import launch

    launch()
