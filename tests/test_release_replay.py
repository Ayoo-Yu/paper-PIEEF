"""Regression tests for replay of fixed weather statistics."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pieef.revision_data import _check_frozen_weather


class FrozenWeatherTests(unittest.TestCase):
    def test_use_saved_values_after_tiny_roundoff(self):
        for dtype in (np.float32, np.float64):
            mean = np.array([0.02, 8.0], dtype=dtype)
            scale = np.array([0.65, 1.2], dtype=dtype)
            current = mean.copy()
            current[0] += np.finfo(dtype).eps / 2
            self.assertNotEqual(current[0], mean[0])
            x, y = _check_frozen_weather(current, scale, (mean, scale))
            np.testing.assert_array_equal(x, mean)
            np.testing.assert_array_equal(y, scale)

    def test_reject_mismatch(self):
        mean = np.array([0.02, 8.0], dtype=np.float32)
        scale = np.array([0.65, 1.2], dtype=np.float32)
        for wrong in [
            (mean + 0.001, scale),
            (mean, scale * 2),
            (mean, -scale),
            (mean * np.nan, scale),
            (mean.astype(float), scale),
            (mean[:1], scale),
        ]:
            with self.assertRaises(ValueError):
                _check_frozen_weather(mean, scale, wrong)


if __name__ == "__main__":
    unittest.main()
