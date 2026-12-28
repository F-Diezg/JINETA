"""Masses (guarnes.solids, phase 22): the textbook inertias of each shape, the
parallel axis theorem on cases worked by hand (a dumbbell, a box cut in two, an X
of point masses), what turning a part does, and the numbers Setuav Studio's own
code gives for the same four parts."""

import numpy as np
import pytest

from jineta.guarnes.solids import (
    BLADE_INERTIA,
    Solid,
    mass_properties,
    parallel_axis,
)


def box(size, at=(0.0, 0.0, 0.0), mass=1.0, yaw=0.0) -> Solid:
    return Solid("box", "box", size, at, mass, yaw)


# ---- one part ----------------------------------------------------------------------


def test_a_box_has_the_textbook_inertia():
    i = box((0.3, 0.2, 0.1), mass=1.2).inertia
    # m / 12 (b^2 + c^2), ...: 0.1 (0.05), 0.1 (0.10), 0.1 (0.13)
    np.testing.assert_allclose(np.diag(i), [0.005, 0.010, 0.013])
    np.testing.assert_allclose(i, np.diag(np.diag(i)))


def test_a_full_cylinder_and_a_thin_ring_are_the_limits_of_a_tube():
    full = Solid("motor", "tube", (0.03, 0.02, 0.0), (0, 0, 0), 0.06, upright=True)
    across = 0.06 * (3 * 0.02**2 + 0.03**2) / 12
    np.testing.assert_allclose(
        np.diag(full.inertia), [across, across, 0.06 * 0.02**2 / 2]
    )
    ring = Solid("ring", "tube", (1e-6, 0.02, 0.02 - 1e-9), (0, 0, 0), 0.06)
    assert ring.inertia[0, 0] == pytest.approx(0.06 * 0.02**2, rel=1e-6)
    assert ring.inertia[2, 2] == pytest.approx(0.06 * 0.02**2 / 2, rel=1e-6)


def test_a_tube_lies_along_x_and_its_hole_weighs_nothing():
    tube = Solid("arm", "tube", (0.2, 0.008, 0.007), (0, 0, 0), 0.03)
    assert tube.volume == pytest.approx(np.pi * (0.008**2 - 0.007**2) * 0.2)
    assert tube.inertia[0, 0] == pytest.approx(0.03 * (0.008**2 + 0.007**2) / 2)
    assert tube.inertia[1, 1] == tube.inertia[2, 2] > 50 * tube.inertia[0, 0]


def test_a_propeller_spins_about_z_with_half_of_it_about_the_others():
    blades = Solid("p", "blades", (0.127, 0.008), (0, 0, 0), 0.013)
    spin = BLADE_INERTIA * 0.013 * 0.127**2
    np.testing.assert_allclose(np.diag(blades.inertia), [spin / 2, spin / 2, spin])
    # Between a point at the hub and a uniform rod.
    assert 0.0 < BLADE_INERTIA < 1.0 / 3.0


def test_a_quarter_turn_swaps_x_and_y():
    still, turned = box((0.3, 0.2, 0.1)), box((0.3, 0.2, 0.1), yaw=np.pi / 2)
    np.testing.assert_allclose(
        np.diag(turned.inertia), np.diag(still.inertia)[[1, 0, 2]], atol=1e-15
    )
    np.testing.assert_allclose(turned.half, [0.1, 0.15, 0.05])


def test_a_bar_turned_towards_front_right_resists_least_about_itself():
    """Yaw is from x (forward) to y (right): the product of inertia of a bar along
    (1, 1) is negative, and about its own direction it is its smallest."""
    bar = box((0.4, 0.01, 0.01), yaw=np.pi / 4)
    assert bar.inertia[0, 1] < 0.0
    along = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    assert along @ bar.inertia @ along == pytest.approx((0.01**2 + 0.01**2) / 12)
    np.testing.assert_allclose(bar.half, [0.145, 0.145, 0.005], rtol=2e-2)


def test_the_box_round_a_part():
    lying = Solid("a", "tube", (0.2, 0.01, 0.0), (0, 0, 0), 1.0)
    upright = Solid("a", "tube", (0.2, 0.01, 0.0), (0, 0, 0), 1.0, upright=True)
    np.testing.assert_allclose(lying.half, [0.1, 0.01, 0.01])
    np.testing.assert_allclose(upright.half, [0.01, 0.01, 0.1])
    blades = Solid("p", "blades", (0.12, 0.008), (0, 0, 0), 1.0)
    np.testing.assert_allclose(blades.half, [0.12, 0.12, 0.004])


@pytest.mark.parametrize(
    "kind, size, mass",
    [
        ("box", (0.1, 0.1), 1.0),
        ("box", (0.1, 0.0, 0.1), 1.0),
        ("tube", (0.1, 0.01, 0.01), 1.0),
        ("cone", (0.1, 0.1, 0.1), 1.0),
        ("box", (0.1, 0.1, 0.1), -1.0),
    ],
)
def test_what_is_not_a_solid_is_refused(kind, size, mass):
    with pytest.raises(ValueError):
        Solid("x", kind, size, (0, 0, 0), mass)


# ---- several parts -----------------------------------------------------------------


def test_a_dumbbell():
    """2 kg at x = 0 and 1 kg at x = 0.3: the centre at 0.1, and about it
    2 x 0.1^2 + 1 x 0.2^2 = 0.06 across, nothing along."""
    tiny = (1e-6, 1e-6, 1e-6)
    body = mass_properties([box(tiny, mass=2.0), box(tiny, (0.3, 0.0, 0.0))])
    assert body.mass == 3.0
    np.testing.assert_allclose(body.center, [0.1, 0.0, 0.0])
    np.testing.assert_allclose(body.inertia, np.diag([0.0, 0.06, 0.06]), atol=1e-12)


def test_a_box_cut_in_two_is_the_same_box():
    halves = [box((0.15, 0.2, 0.1), (x, 0.05, 0.02), 0.6) for x in (0.075, -0.075)]
    body = mass_properties(halves)
    np.testing.assert_allclose(body.center, [0.0, 0.05, 0.02], atol=1e-15)
    np.testing.assert_allclose(
        body.inertia, box((0.3, 0.2, 0.1), mass=1.2).inertia, atol=1e-15
    )


def test_four_motors_in_x():
    """m at (+-a, +-a): 4 m a^2 about x and y, twice that about z. The heavy
    battery in the middle barely counts."""
    m, a = 0.1, 0.18
    motors = [
        box((1e-6,) * 3, (x * a, y * a, 0.0), m) for x in (1, -1) for y in (1, -1)
    ]
    body = mass_properties([*motors, box((0.13, 0.045, 0.033), mass=0.44)])
    np.testing.assert_allclose(
        mass_properties(motors).inertia, np.diag([1.0, 1.0, 2.0]) * 4 * m * a**2
    )
    assert body.inertia[0, 0] < 1.02 * 4 * m * a**2


def test_products_of_inertia_have_the_sign_of_a_tensor():
    """Two masses on the line x = y: I_xy = -sum m x y < 0."""
    extra = parallel_axis(2.0, np.array([0.1, 0.2, -0.3]))
    np.testing.assert_allclose(
        extra,
        2.0 * np.array([[0.13, -0.02, 0.03], [-0.02, 0.10, 0.06], [0.03, 0.06, 0.05]]),
    )


def test_the_same_numbers_as_setuav_studio():
    """Four parts off the centre and turned, through
    `setuav_studio.utilities.mass_balance` at commit 4f812f5 (which rounds the
    centre to 1e-6 m)."""
    rad = np.pi / 180.0
    parts = [
        Solid("b", "box", (0.133, 0.045, 0.0335), (0.020, -0.005, 0.031), 0.4365),
        Solid(
            "a", "tube", (0.2, 0.008, 0.007), (0.090, 0.090, -0.002), 0.030, 45 * rad
        ),
        Solid(
            "l", "box", (0.1, 0.079, 0.021), (-0.015, 0.010, -0.026), 0.174, 30 * rad
        ),
        Solid(
            "m", "tube", (0.15, 0.008, 0.007), (-0.070, 0.060, 0.080), 0.012, -20 * rad
        ),
    ]
    body = mass_properties(parts)
    assert body.mass == pytest.approx(0.6525)
    np.testing.assert_allclose(body.center, [0.01223, 0.004563, 0.015184], atol=6e-7)
    np.testing.assert_allclose(
        body.inertia,
        [
            [0.00104404964, -0.000152490933, -0.000144722414],
            [-0.000152490933, 0.0017750867, 0.000105907586],
            [-0.000144722414, 0.000105907586, 0.00179515878],
        ],
        rtol=1e-8,
    )


def test_nothing_has_no_centre():
    with pytest.raises(ValueError):
        mass_properties([box((0.1, 0.1, 0.1), mass=0.0)])
