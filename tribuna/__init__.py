"""Tribuna: the viewer of recorded flights (phase 13).

The *tribuna* is the grandstand, where the public watches the riding. It sits
outside `jineta/`: it never runs the physics, it only reads what a training or a
replay wrote (`jineta.picadero.recording`: laps, and the training's log) and
shows it in 3D.

It is a web page shown in a desktop window (pywebview) or a browser, served by
a small server on this computer: the Python reads the files and makes the
shapes, the page plays and draws them (phase 18: React, react-three-fiber over
three.js, Mantine; compiled by Vite):

    run.py       the run folder read as it grows: recordings and the log
    geometry.py  the course and the drone as meshes (points, faces, lines), NED
    server.py    the HTTP server the page asks (recordings, shapes, the log)
    __main__.py  python -m tribuna <folder>: the server and the window
    models.py    the drones' 3D models (models/: .glb files from PX4's Gazebo
                 models) and which drone each one draws
    film.py      the viewer filmed picture by picture (phase 17)
    app/         the page's sources: src/playback.js says what is where (tested
                 with node), src/engine.js draws it, src/panels/ the panels;
                 `npm run build` there compiles them into web/
    web/         the compiled page, as the server sends it (LICENSES.txt: the
                 licences of the packages bundled into it)

Dependency rule: tribuna imports jineta (to read recordings and courses, and for
quaternions); nothing in jineta imports tribuna.
"""
