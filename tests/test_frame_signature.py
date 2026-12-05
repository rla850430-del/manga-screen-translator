import unittest

import numpy as np

from app.capture import MAX_FRAME_DIFF, compute_frame_diff, frame_signature, signature_diff


class FrameSignatureTests(unittest.TestCase):
    def test_cached_signature_matches_direct_frame_diff(self):
        rng = np.random.default_rng(3)
        a = rng.integers(0, 256, (300, 500, 3), dtype=np.uint8)
        b = a.copy()
        b[40:120, 60:300] = 0
        expected = compute_frame_diff(a, b)
        self.assertGreater(expected, 0)
        self.assertAlmostEqual(signature_diff(frame_signature(a), frame_signature(b)), expected)
        self.assertEqual(signature_diff(frame_signature(a), frame_signature(a)), 0.0)

    def test_missing_or_resized_frames_are_full_changes(self):
        a = np.zeros((64, 64, 3), dtype=np.uint8)
        self.assertEqual(signature_diff(frame_signature(a), None), MAX_FRAME_DIFF)
        self.assertEqual(signature_diff(frame_signature(a), frame_signature(np.zeros((64, 65, 3), np.uint8))),
                         MAX_FRAME_DIFF)
        self.assertEqual(compute_frame_diff(a, None), MAX_FRAME_DIFF)


if __name__ == "__main__":
    unittest.main()
