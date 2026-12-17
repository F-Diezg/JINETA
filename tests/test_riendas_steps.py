"""Rate-loop step responses (riendas.steps): the metrics on responses known
in closed form, and the steps flown through the stand-in (Jineta's rate loop
behind MAVLink), step by step. Skipped without pymavlink."""

import socket
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pymavlink")

from jineta.campo.course import load_course
from riendas.mavlink import Link
from riendas.standin import StandIn
from riendas.steps import fly_steps, step_metrics

ROOT = Path(__file__).resolve().parent.parent
COURSE = load_course(ROOT / "courses" / "first_course.yaml")


def test_metrics_of_a_first_order_lag_with_a_dead_time():
    # x = 1 - exp(-(t - start - d) / tau): 10 % at d + tau ln(10/9), 90 % at
    # d + tau ln 10, so the rise time is tau ln 9; no overshoot.
    tau, dead, start = 0.05, 0.02, 1.0
    t = np.arange(0.9, 1.5, 1e-4)
    x = np.where(t > start + dead, 1.0 - np.exp(-(t - start - dead) / tau), 0.0)
    m = step_metrics(t, 2.0 * x, 2.0, start)
    assert m["delay"] == pytest.approx(dead + tau * np.log(10 / 9), abs=1e-4)
    assert m["rise"] == pytest.approx(tau * np.log(9), abs=1e-4)
    assert m["overshoot"] == 0.0


def test_overshoot_of_an_underdamped_second_order():
    # Peak overshoot exp(-zeta pi / sqrt(1 - zeta^2)).
    zeta, wn = 0.5, 30.0
    t = np.arange(0.0, 1.0, 1e-4)
    wd = wn * np.sqrt(1 - zeta**2)
    x = 1 - np.exp(-zeta * wn * t) * (
        np.cos(wd * t) + zeta / np.sqrt(1 - zeta**2) * np.sin(wd * t)
    )
    m = step_metrics(t, x, 1.0, 0.0)
    expected = np.exp(-zeta * np.pi / np.sqrt(1 - zeta**2))
    assert m["overshoot"] == pytest.approx(expected, rel=1e-4)


def test_never_reaching_the_step():
    t = np.linspace(0.0, 0.2, 21)
    m = step_metrics(t, 0.5 * t, 1.0, 0.0)  # reaches 0.1 at 0.2 s, never 0.9
    assert m["delay"] == pytest.approx(0.2)
    assert np.isnan(m["rise"])


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_jinetas_rate_loop_through_the_stand_in():
    port = free_port()
    link = Link(f"udpin:127.0.0.1:{port}")
    stand_in = StandIn(COURSE, f"udpout:127.0.0.1:{port}")
    try:
        responses = fly_steps(link, clock=lambda: stand_in.time, sleep=stand_in.advance)
    finally:
        link.close()
        stand_in.close()
    roll, pitch, yaw = (
        step_metrics(r.times, r.rates, r.rate, r.start) for r in responses
    )
    # Roll and pitch: the same gains and inertia, the same response; its
    # time constant is 1/kp = 50 ms (rise ~ 50 ms x ln 9 = 110 ms for a first
    # order; the integral makes it faster and overshoot a little: 5 % in the
    # rate pilot's own test).
    assert roll["rise"] == pytest.approx(pitch["rise"], abs=0.011)
    assert 0.05 < roll["rise"] < 0.11
    assert roll["overshoot"] < 0.1
    assert roll["delay"] < 0.03  # a physics step and a sample
    # Yaw: kp 5 (0.2 s): far from 90 % within the 0.2 s step.
    assert np.isnan(yaw["rise"]) and yaw["delay"] > roll["delay"]
    assert stand_in.armed is False or stand_in.mode[1] == 6  # landing


def test_only_what_follows_the_step_counts():
    # Before the step the rate was elsewhere (a previous manoeuvre): it is
    # neither a delay nor an overshoot of this step.
    t = np.linspace(0.8, 1.3, 501)
    x = np.where(t < 1.0, 1.8, np.minimum((t - 1.0) / 0.1, 1.0))
    m = step_metrics(t, x, 1.0, 1.0)
    assert m["overshoot"] == 0.0
    assert m["delay"] == pytest.approx(0.01, abs=1e-9)
    assert m["rise"] == pytest.approx(0.08, abs=1e-9)


def test_between_samples_by_interpolation():
    # Samples every 10 ms (ODOMETRY at 100 Hz) of a ramp reaching the step in
    # 95 ms: 10 % at 9.5 ms and 90 % at 85.5 ms, between samples.
    t = np.arange(0.0, 0.2, 0.01)
    m = step_metrics(t, np.minimum(t / 0.095, 1.0), 1.0, 0.0)
    assert m["delay"] == pytest.approx(0.0095, abs=1e-12)
    assert m["rise"] == pytest.approx(0.076, abs=1e-12)
