"""Mass, centre of mass and inertia of a drone made of simple solids.

A drone in the hangar is a list of solids: a battery is a box, a motor a
cylinder, an arm a tube. Each has the inertia of its shape about its own centre
(textbook formulas), and all of them together are one rigid body:

    mass      m   = sum m_i
    centre    r_c = sum m_i r_i / m
    inertia   I   = sum (R_i I_i R_i^T + m_i (|d_i|^2 E - d_i d_i^T)),  d_i = r_i - r_c

The second term is the parallel axis theorem (Steiner): a mass costs more to turn
the farther it is from the axis, with the square of the distance. On a quadrotor
it is most of the inertia: four light motors at the ends of the arms weigh more in
it than the heavy battery in the middle.

Positions are in body axes (FRD: x forward, y right, z down) from the frame's
centre, the middle of its plates. The aggregation is the one Setuav Studio does in
`utilities/mass_balance.py`, written here for this project's axes and units; a test
holds the two to the same numbers.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# J = this x mass x radius^2 for a propeller about its shaft. A uniform rod of the
# same length has 1/3; a real blade is widest and thickest near the hub. Estimated,
# not measured.
BLADE_INERTIA = 0.25


@dataclass(frozen=True)
class Solid:
    """One part of a drone, of uniform density.

    kind and size [m]:
      - "box": [along x, along y, along z];
      - "tube": [length, outer radius, inner radius], along its own x or, with
        `upright`, along z (an inner radius of 0 is a full cylinder);
      - "blades": [radius, thickness], a propeller as its inertia is on average
        over a turn.
    position: its centre [m]; yaw: how far it is turned about z [rad].
    role: what it is for the page that draws it ("arm", "motor", ...).
    """

    name: str
    kind: str
    size: tuple[float, ...]
    position: tuple[float, float, float]
    mass: float
    yaw: float = 0.0
    upright: bool = False
    role: str = "frame"

    def __post_init__(self) -> None:
        sizes = {"box": 3, "tube": 3, "blades": 2}
        if self.kind not in sizes or len(self.size) != sizes[self.kind]:
            raise ValueError(f"{self.name}: not a solid: {self.kind} {self.size}")
        lengths = self.size[:2] if self.kind == "tube" else self.size
        if not all(s > 0.0 for s in lengths) or not self.mass >= 0.0:
            raise ValueError(f"{self.name}: sizes must be > 0 and its mass >= 0")
        if self.kind == "tube" and not 0.0 <= self.size[2] < self.size[1]:
            raise ValueError(f"{self.name}: a tube's inner radius is inside its outer")

    @property
    def volume(self) -> float:
        """[m^3], of the material (a tube's hole is not)."""
        if self.kind == "box":
            return float(np.prod(self.size))
        if self.kind == "tube":
            length, outer, inner = self.size
            return float(np.pi * (outer**2 - inner**2) * length)
        radius, thickness = self.size
        return float(np.pi * radius**2 * thickness)

    @property
    def rotation(self) -> np.ndarray:
        """Its own axes -> the body's."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    @property
    def inertia(self) -> np.ndarray:
        """About its centre, in body axes [kg m^2]."""
        m = self.mass
        if self.kind == "box":
            a, b, c = self.size
            own = m / 12.0 * np.array([b * b + c * c, a * a + c * c, a * a + b * b])
        elif self.kind == "tube":
            length, outer, inner = self.size
            r2 = outer**2 + inner**2
            along, across = m / 2.0 * r2, m / 12.0 * (3.0 * r2 + length**2)
            own = np.array([across, across, along])
            if not self.upright:
                own = np.array([along, across, across])
        else:
            spin = BLADE_INERTIA * m * self.size[0] ** 2
            own = np.array([spin / 2.0, spin / 2.0, spin])
        return self.rotation @ np.diag(own) @ self.rotation.T

    @property
    def half(self) -> np.ndarray:
        """Half the sides of the upright box round it, in body axes [m]."""
        if self.kind == "box":
            own = np.array(self.size) / 2.0
        elif self.kind == "blades":
            return np.array([self.size[0], self.size[0], self.size[1] / 2.0])
        else:
            length, outer, _ = self.size
            own = np.array([length / 2.0, outer, outer])
            if self.upright:
                return np.array([outer, outer, length / 2.0])
        return np.abs(self.rotation) @ own


@dataclass(frozen=True)
class MassProperties:
    """A rigid body: mass [kg], centre of mass [m], inertia about it [kg m^2]."""

    mass: float
    center: np.ndarray
    inertia: np.ndarray


def parallel_axis(mass: float, offset: np.ndarray) -> np.ndarray:
    """What a mass adds to the inertia about a point `offset` [m] away from its
    centre, besides its own [kg m^2]."""
    return mass * (offset @ offset * np.eye(3) - np.outer(offset, offset))


def mass_properties(solids: Sequence[Solid]) -> MassProperties:
    """All the solids as one rigid body."""
    mass = sum(s.mass for s in solids)
    if not mass > 0.0:
        raise ValueError("nothing in it has a mass")
    center = sum(s.mass * np.array(s.position) for s in solids) / mass
    inertia = sum(
        s.inertia + parallel_axis(s.mass, np.array(s.position) - center) for s in solids
    )
    return MassProperties(float(mass), center, inertia)
