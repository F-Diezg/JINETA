"""The film (phase 17, step 5: `tribuna.film`): the camera's path between
keys and round an orbit, the shots and their pictures, the cards; and, where
a browser can be driven here (Playwright and Chrome), a short film of a
preview made for real."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from jineta.campo.course import load_course
from jineta.picadero.drone import load_drone
from tribuna import film
from tribuna.film import Key, Shot, card_html, ease, frame_count, orbit, view_at
from tribuna.preview import preview

ROOT = Path(__file__).resolve().parent.parent
COURSE = load_course(ROOT / "courses" / "first_course.yaml")
X500 = load_drone(ROOT / "drones" / "x500.yaml")


def test_the_ease_leaves_and_arrives_with_no_speed():
    u = np.linspace(0.0, 1.0, 1001)
    e = ease(u)
    assert e[0] == 0.0 and e[-1] == 1.0 and ease(0.5) == pytest.approx(0.5)
    assert np.all(np.diff(e) >= 0.0)
    # Its slope 6u(1 - u): zero at both ends, 1.5 in the middle.
    slope = np.gradient(e, u)  # one-sided at the ends: within a step (1e-3)
    assert slope[0] == pytest.approx(0.0, abs=4e-3)
    assert slope[-1] == pytest.approx(0.0, abs=4e-3)
    assert slope[500] == pytest.approx(1.5, abs=1e-5)
    assert ease(-1.0) == 0.0 and ease(2.0) == 1.0


def test_the_camera_between_its_keys():
    keys = [
        Key(0.0, (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)),
        Key(2.0, (4.0, 2.0, -3.0), (1.0, 2.0, 0.0)),
        Key(2.0, (9.0, 9.0, -9.0), (9.0, 9.0, 0.0)),  # a cut
        Key(3.0, (10.0, 9.0, -9.0), (9.0, 9.0, 0.0)),
    ]
    position, target = view_at(keys, 0.0)
    np.testing.assert_array_equal(position, [0.0, 0.0, -1.0])
    position, target = view_at(keys, 1.0)  # half way: eased half way
    np.testing.assert_allclose(position, [2.0, 1.0, -2.0])
    np.testing.assert_allclose(target, [1.0, 1.0, 0.0])
    position, _ = view_at(keys, 0.5)  # a quarter of the time: 5/32 of the way
    np.testing.assert_allclose(
        position, np.array([4.0, 2.0, -2.0]) * 5 / 32 + [0, 0, -1]
    )
    np.testing.assert_allclose(view_at(keys, 2.0)[0], [4.0, 2.0, -3.0])
    np.testing.assert_allclose(view_at(keys, 2.5)[0], [9.5, 9.0, -9.0])
    np.testing.assert_allclose(view_at(keys, 7.0)[0], [10.0, 9.0, -9.0])
    np.testing.assert_allclose(view_at(keys, -1.0)[0], [0.0, 0.0, -1.0])
    with pytest.raises(ValueError, match="at least one key"):
        view_at([], 0.0)
    with pytest.raises(ValueError, match="time order"):
        view_at(keys[::-1], 1.0)


def test_an_orbit_keeps_its_distance_and_height():
    centre = np.array([9.0, 5.0, -1.3])
    keys = orbit(centre, 12.0, 6.0, 100.0, 140.0, 8.0, steps=8)
    assert [k.time for k in keys] == pytest.approx(np.linspace(0.0, 8.0, 9))
    for k, key in enumerate(keys):
        offset = np.array(key.position) - centre
        assert np.hypot(offset[0], offset[1]) == pytest.approx(12.0)
        assert offset[2] == pytest.approx(-6.0)  # above: NED's up is -z
        bearing = np.degrees(np.arctan2(offset[1], offset[0]))
        assert bearing == pytest.approx(100.0 + 5.0 * k)
        np.testing.assert_array_equal(key.target, centre)
    # Between two keys the camera cuts across the circle, a little inside it.
    position, _ = view_at(keys, 0.5)
    inside = np.hypot(*(position - centre)[:2])
    assert 12.0 * np.cos(np.radians(2.5)) - 1e-9 <= inside < 12.0
    with pytest.raises(ValueError):
        orbit(centre, 0.0, 6.0, 0.0, 10.0, 8.0)


def test_shots_and_their_pictures():
    recording = preview(COURSE, X500)
    keys = orbit([9.0, 5.0, -1.3], 12.0, 6.0, 100.0, 140.0, 8.0)
    shot = Shot(8.0, recording, keys, "caption")
    assert shot.keys == tuple(keys) and shot.plan
    assert frame_count(8.0) == 240 and frame_count(1 / 90) == 1
    assert frame_count(2.51, fps=2) == 5 and frame_count(1.99) == 60
    with pytest.raises(ValueError, match="one of them"):
        Shot(2.0)
    with pytest.raises(ValueError, match="one of them"):
        Shot(2.0, recording, keys, card=("title",))
    with pytest.raises(ValueError, match="camera keys"):
        Shot(2.0, recording)
    with pytest.raises(ValueError, match="more than 0 s"):
        Shot(0.0, card=("title",))


def test_a_card_is_its_lines_escaped():
    page = card_html(["Jineta", "a <b> & c", "x"], (640, 360))
    assert "<h1>Jineta</h1>" in page and "<p>a &lt;b&gt; &amp; c</p>" in page
    assert "<p>x</p>" in page and "width: 640px; height: 360px" in page


def _browser() -> str | None:
    try:
        import playwright  # noqa: F401
    except ImportError:
        return None
    for name in ("google-chrome", "chromium", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    return None


@pytest.mark.skipif(_browser() is None, reason="no Playwright with a browser here")
def test_a_short_film_of_a_preview(tmp_path):
    """Two shots at 4 pictures a second: a card, then the preview turning;
    the pictures are the window's size, the card's all alike, the preview's
    not (the camera moves)."""
    from PIL import Image

    recording = preview(COURSE, X500)
    keys = orbit([9.0, 5.0, -1.3], 14.0, 9.0, 90.0, 150.0, 1.0)
    shots = [
        Shot(0.5, card=("Jineta", "a test")),
        Shot(1.0, recording, keys, "the X500 on its start"),
    ]
    pictures = film.film(
        shots, tmp_path, fps=4, size=(480, 270), browser=_browser(), say=lambda _: None
    )
    assert [p.name for p in pictures] == [f"{k:06d}.jpg" for k in range(6)]
    images = [np.asarray(Image.open(p).convert("L"), dtype=float) for p in pictures]
    assert all(image.shape == (270, 480) for image in images)
    assert np.array_equal(images[0], images[1])
    assert np.mean(np.abs(images[2] - images[5])) > 1.0
    assert not np.array_equal(images[1], images[2])


def test_the_demo_s_cameras():
    """`examples.demo`: the orbit round the room from the viewer's own view,
    and the chase above and behind a lap, looking at the drone where it is
    at each moment."""
    from examples import demo
    from jineta.picadero.recording import Lap

    keys = demo.camera(COURSE, 6.0, turn=30.0, near=0.5)
    assert keys[0].time == 0.0 and keys[-1].time == 6.0
    centre = np.array(keys[0].target)
    gaps = [np.hypot(*(np.array(k.position) - centre)[:2]) for k in keys]
    assert np.ptp(gaps) < 1e-9
    times = np.arange(0.0, 3.01, 0.02)
    positions = np.stack([2.0 * times, np.full_like(times, 5.0), -1.0 - 0 * times], 1)
    lap = Lap(
        0, "a", "finished", 3.0, 4, np.full(4, np.nan), 0.1, np.nan,
        np.full(3, np.nan), "", times, positions, np.tile([1.0, 0, 0, 0], (151, 1)),
    )  # fmt: skip
    chase = demo.chase(lap, 2.0, behind=2.5, above=4.5)
    assert [k.time for k in chase] == [0.0, 0.5, 1.0, 1.5, 2.0]
    for key in chase:
        here = np.array([2.0 * key.time, 5.0, -1.0])
        np.testing.assert_allclose(key.target, here, atol=1e-9)
        np.testing.assert_allclose(
            np.array(key.position) - here, [-2.5, 0.0, -4.5], atol=1e-9
        )
    assert demo.course_words(COURSE) == "the first course"
