"""The builder (phase 15): where anyone makes the courses and drones Jineta
trains on, as files, and checks them before a training does.

    python -m taller new course courses/warehouse.yaml   # a template to edit
    python -m taller new drone drones/my_quad.yaml
    python -m taller check courses/warehouse.yaml drones/my_quad.yaml

`check` reads every file as strictly as a training would (a course file:
`jineta.campo.course`; a drone file: `jineta.picadero.drone`), says what is
wrong and where, and otherwise what the file makes: a drone's thrust and
hover, its size, its PX4 loop and its ranges; a course's room, gates and
obstacles, and how the drone fits on it (the Iris when no drone is given).
`new` writes a template from the repository's own example (the first course,
the Iris), to be changed and checked. A taller is a workshop: where a rider's
gear is made.

Outside `jineta/`, like `tribuna` and `riendas`: it imports `jineta`, and
nothing imports it.
"""
