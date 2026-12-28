"""A LiPo battery: its voltage as it empties, and under load.

A cell is a voltage source with a resistance in series. The voltage of the source
(open circuit) falls as the charge goes, from 4.2 V full to 3.0 V empty; under a
current I the battery's terminals lose I R more (the sag). A pack is S cells in
series: S times the voltage and S times the resistance.

The curve is a measured one (`lipo.json`, the SINTEF test of a LiPo cell), and
`usable_curve` starts it where a cell charged to 4.2 V rests: both adapted from
Setuav Studio (MIT, `LICENSE-setuav.txt`).

The resistance is estimated, since makers do not publish it. A larger cell has
less, and so has one made for a higher C (the current it may give, in charges an
hour). Studio's reference cell has 25 mohm Ah and is rated 15C: at its rated
current it loses 0.375 V. Every cell here is taken to lose the same at its rated
current, so R = 0.375 V / (C x capacity). Ratings above 45C are the shop window's:
they count as 45C.
"""

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

CHARGED = 4.2  # [V] a cell on the charger, full
DROP_AT_RATING = 0.375  # [V] of a cell at its rated current
BELIEVED_RATING = 45.0  # [C]


@cache
def usable_curve() -> tuple[np.ndarray, np.ndarray]:
    """A cell's charge used, 0 (full) to 1, and its open-circuit voltage [V].

    The profile was measured on a cell charged to 4.35 V. One charged to 4.2 V
    starts further down the same curve: where the open-circuit voltage, with the
    reference's rest drop below its charge voltage, equals it."""
    path = Path(__file__).with_name("lipo.json")
    profile = json.loads(path.read_text(encoding="utf-8"))
    used = np.array(profile["curves"]["dod"])
    volts = np.array(profile["curves"]["ocv_v"])
    rest = CHARGED - (profile["max_charge_voltage_v"] - volts[0])
    start = float(np.interp(rest, volts[::-1], used[::-1]))
    kept = used > start
    points = np.concatenate([[start], used[kept]])
    return (points - start) / (1.0 - start), np.concatenate([[rest], volts[kept]])


@dataclass(frozen=True)
class Battery:
    """A pack of `cells` in series. capacity [A h], rating [C, continuous]."""

    cells: int
    capacity: float
    rating: float

    def __post_init__(self) -> None:
        if self.cells < 1 or not (self.capacity > 0.0 and self.rating > 0.0):
            raise ValueError("a battery needs cells, capacity and rating > 0")

    @property
    def resistance(self) -> float:
        """Of the pack [ohm] (estimated: see the module)."""
        rated = min(self.rating, BELIEVED_RATING) * self.capacity
        return self.cells * DROP_AT_RATING / rated

    @property
    def max_current(self) -> float:
        """What its maker lets it give without a pause [A]."""
        return self.rating * self.capacity

    def voltage(self, used: float = 0.0) -> float:
        """Open circuit, with a share `used` of its charge gone [V]."""
        shares, volts = usable_curve()
        return self.cells * float(np.interp(used, shares, volts))

    def energy(self, used: float = 1.0) -> float:
        """What it holds between full and `used` [W h], open circuit."""
        shares = np.linspace(0.0, used, 200)
        volts = np.interp(shares, *usable_curve())
        return self.cells * self.capacity * float(np.trapezoid(volts, shares))
