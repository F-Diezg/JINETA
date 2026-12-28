"""The battery (guarnes.battery, phase 22): 4.2 V a cell when full, emptying down
the measured curve, the energy written on the label, and a resistance that loses
0.375 V a cell at the rated current."""

import numpy as np
import pytest

from jineta.guarnes.battery import Battery, usable_curve


def test_a_full_cell_rests_near_4_2_volts_and_empties_downhill():
    used, volts = usable_curve()
    assert used[0] == 0.0 and used[-1] == 1.0
    assert np.all(np.diff(used) > 0.0) and np.all(np.diff(volts) <= 0.0)
    assert 4.1 < volts[0] <= 4.2
    assert 2.8 < volts[-1] < 3.4
    # The flat part every pilot knows, 3.7 to 3.9 V in the middle.
    assert 3.6 < np.interp(0.5, used, volts) < 3.95


def test_cells_in_series_add_their_volts_and_their_resistance():
    one, six = Battery(1, 6.0, 35.0), Battery(6, 6.0, 35.0)
    assert six.voltage(0.3) == pytest.approx(6 * one.voltage(0.3))
    assert six.resistance == pytest.approx(6 * one.resistance)


def test_at_its_rated_current_a_cell_loses_0_375_volts():
    battery = Battery(4, 5.2, 35.0)
    assert battery.max_current == pytest.approx(182.0)
    assert battery.max_current * battery.resistance == pytest.approx(4 * 0.375)
    # Studio's reference cell: 25 mohm Ah at 15C.
    assert Battery(1, 1.0, 15.0).resistance == pytest.approx(0.025)


def test_ratings_above_45c_are_not_believed():
    assert Battery(6, 1.3, 160.0).resistance == Battery(6, 1.3, 45.0).resistance
    assert Battery(6, 1.3, 160.0).max_current == pytest.approx(208.0)
    assert Battery(6, 1.3, 44.0).resistance > Battery(6, 1.3, 45.0).resistance


def test_the_energy_is_close_to_the_labels():
    """A label counts 3.7 V a cell: 6S 6 Ah is 133.2 W h."""
    battery = Battery(6, 6.0, 35.0)
    assert battery.energy() == pytest.approx(133.2, rel=0.05)
    assert battery.energy(0.0) == 0.0
    assert 0.8 * battery.energy() < battery.energy(0.8) < battery.energy()


@pytest.mark.parametrize("wrong", [(0, 1.0, 1.0), (4, 0.0, 1.0), (4, 1.0, 0.0)])
def test_what_is_not_a_battery_is_refused(wrong):
    with pytest.raises(ValueError):
        Battery(*wrong)
