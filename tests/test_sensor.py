"""FemtoBoltSensor colour conversion, without a camera attached."""

import numpy as np
import pytest

from src.sensor import FemtoBoltSensor

ob = pytest.importorskip("pyorbbecsdk")


class _FakeColorFrame:
    def __init__(self, data, w, h, fmt):
        self._data, self._w, self._h, self._fmt = data, w, h, fmt

    def get_data(self):
        return self._data.tobytes()

    def get_width(self):
        return self._w

    def get_height(self):
        return self._h

    def get_format(self):
        return self._fmt


@pytest.fixture
def sensor():
    s = FemtoBoltSensor({"floor_distance_mm": 2800})
    s._ob = ob
    return s


def test_rgb_is_converted_to_bgr(sensor):
    rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    rgb[..., 0] = 255  # pure red in RGB
    out = sensor._convert_color_format(_FakeColorFrame(rgb, 6, 4, ob.OBFormat.RGB))
    assert out.shape == (4, 6, 3)
    assert out[0, 0].tolist() == [0, 0, 255]  # red in BGR


def test_mjpg_is_decoded(sensor):
    import cv2

    img = np.full((8, 8, 3), 100, dtype=np.uint8)
    ok, jpg = cv2.imencode(".jpg", img)
    assert ok
    out = sensor._convert_color_format(_FakeColorFrame(jpg.ravel(), 8, 8, ob.OBFormat.MJPG))
    assert out.shape == (8, 8, 3)


def test_yuyv_is_converted(sensor):
    yuyv = np.full((4, 6, 2), 128, dtype=np.uint8)
    out = sensor._convert_color_format(_FakeColorFrame(yuyv, 6, 4, ob.OBFormat.YUYV))
    assert out.shape == (4, 6, 3)


def test_height_map_from_depth(sensor):
    depth = np.array([[0, 1000, 2800, 3000]], dtype=np.uint16)
    hm = sensor.get_height_map(depth)
    assert hm.tolist() == [[0, 1800, 0, 0]]


def test_aligned_pair_is_scaled_to_the_output_size(sensor):
    depth = np.full((960, 1280), 1000, np.uint16)
    depth[:, 641:] = 3000  # an edge: scaling must not invent depths in between
    d, c = sensor._to_output_size(depth, np.zeros((960, 1280, 3), np.uint8))
    assert d.shape == (480, 640) and d.dtype == np.uint16
    assert c.shape == (480, 640, 3)
    assert set(np.unique(d).tolist()) == {1000, 3000}
