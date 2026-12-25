"""LaMa cache lifetime without model weights or a GPU."""
import unittest
import weakref
from unittest.mock import patch

import numpy as np
import torch

from app.ocr.restoration import LamaInpainter


class RestorationTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((32, 32, 3), dtype=np.uint8)
        self.mask = np.zeros((32, 32), dtype=np.uint8)
        self.mask[4, 4] = self.mask[26, 26] = 255
        self.painter = LamaInpainter.__new__(LamaInpainter)
        self.painter.device = torch.device("cuda")
        self.inputs = []

        def model(image, mask):
            self.inputs.append(weakref.ref(image))
            if self.fail:
                raise RuntimeError("model failed")
            return image

        self.fail = False
        self.painter.model = model
        self.enterContext(patch.object(torch.Tensor, "to", lambda tensor, device: tensor))
        self.empty = self.enterContext(patch.object(torch.cuda, "empty_cache"))
        self.empty.side_effect = lambda: self.assertTrue(all(ref() is None for ref in self.inputs))

    def restore(self):
        return self.painter.inpaint(self.image, self.mask, dilate_px=0, roi_padding=2)

    def test_gpu_releases_once_for_two_regions(self):
        self.restore()
        self.assertEqual(len(self.inputs), 2)
        self.empty.assert_called_once_with()

    @patch("app.ocr.restoration.is_rocm_device", return_value=False)
    def test_gpu_releases_on_error(self, _rocm):
        self.fail = True
        with self.assertRaisesRegex(RuntimeError, "model failed"):
            self.restore()
        self.empty.assert_called_once_with()

    def test_cpu_skips_cache(self):
        self.painter.device = torch.device("cpu")
        self.restore()
        self.assertEqual(len(self.inputs), 2)
        self.empty.assert_not_called()

    @patch("app.ocr.restoration.is_rocm_device", return_value=False)
    def test_cache_error_preserves_model_error(self, _rocm):
        self.fail = True
        self.empty.side_effect = RuntimeError("cache failed")
        with self.assertLogs("app.ocr.restoration", level="ERROR") as logs:
            with self.assertRaisesRegex(RuntimeError, "model failed"):
                self.restore()
        self.assertIn("cache failed", logs.output[0])
        self.empty.assert_called_once_with()

    def test_cache_error_propagates_inside_caller_exception_handler(self):
        self.empty.side_effect = RuntimeError("cache failed")
        try:
            raise ValueError("caller")
        except ValueError:
            with self.assertRaisesRegex(RuntimeError, "cache failed"):
                self.restore()

    def test_mask_at_threshold_skips_cache(self):
        self.mask.fill(30)
        self.restore()
        self.assertFalse(self.inputs)
        self.empty.assert_not_called()

    @patch("app.ocr.restoration.is_rocm_device", return_value=True)
    def test_rocm_non_runtime_error_skips_retry(self, _rocm):
        def fail(image, mask):
            raise ValueError("invalid input")

        self.painter.model = fail
        with patch.object(self.painter, "__init__") as reload_model:
            with self.assertRaisesRegex(ValueError, "invalid input"):
                self.restore()
        reload_model.assert_not_called()
        self.empty.assert_called_once_with()

    def test_empty_mask_skips_cache(self):
        self.mask.fill(0)
        self.restore()
        self.assertFalse(self.inputs)
        self.empty.assert_not_called()

    @patch("app.ocr.restoration.is_rocm_device", return_value=True)
    def test_rocm_releases_after_cpu_retry(self, _rocm):
        self.fail = True
        self.painter.model_path = "fake.pt"

        def switch(path, device):
            self.painter.device = torch.device(device)
            self.fail = False

        with patch.object(self.painter, "__init__", side_effect=switch) as reload_model:
            with self.assertLogs("app.ocr.restoration", level="ERROR"):
                self.restore()
        reload_model.assert_called_once_with("fake.pt", "cpu")
        self.assertEqual(len(self.inputs), 3)
        self.empty.assert_called_once_with()
        self.restore()
        self.assertEqual(len(self.inputs), 5)
        self.empty.assert_called_once_with()
