import unittest
import numpy as np
from eeg import FS, LENGTH, WINDOW, windows, preprocess, features


class SignalTests(unittest.TestCase):
    def test_window_count(self):
        segments = windows(np.zeros(LENGTH))
        self.assertEqual(len(segments), 9)
        self.assertTrue(all(len(w) == WINDOW for w in segments))

    def test_features(self):
        x = np.sin(2 * np.pi * 10 * np.arange(LENGTH) / FS)
        f = features(windows(preprocess(x))[0])
        self.assertEqual(f.shape, (11,))
        self.assertTrue(np.isfinite(f).all())
        self.assertEqual(np.argmax(f[:5]), 2)

    def test_constant_signal(self):
        self.assertTrue(np.isfinite(features(np.zeros(WINDOW))).all())


if __name__ == '__main__':
    unittest.main()
