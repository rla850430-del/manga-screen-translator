import unittest
from unittest.mock import patch
from app.embedded_engine import (EmbeddedEngine, ROCM_BINARY, VULKAN_BINARY,
                                 translation_hardware_profile, translation_gpu_candidates)
from app.local_hardware import GpuDevice, HardwareProfile


class RocmRoutingTests(unittest.TestCase):
    rocm = GpuDevice("ROCm0", "Radeon", 8)
    vulkan = GpuDevice("Vulkan0", "Radeon", 8)

    def profile(self, binary):
        return HardwareProfile(16, self.rocm if binary == ROCM_BINARY else self.vulkan)

    def test_prefer_rocm(self):
        with patch("pathlib.Path.is_file", return_value=True):
            self.assertEqual(list(translation_gpu_candidates(self.profile)), [self.rocm, self.vulkan])
            self.assertEqual(translation_hardware_profile(self.profile).gpu, self.rocm)

    def test_rocm_unavailable(self):
        with patch("pathlib.Path.is_file", return_value=False):
            self.assertEqual(list(translation_gpu_candidates(self.profile)), [self.vulkan])

    def test_start_falls_back(self):
        engine = EmbeddedEngine("test", "auto")
        with patch("app.embedded_engine.model_available", return_value=True), patch(
            "app.embedded_engine.translation_gpu_candidates", return_value=iter([self.rocm,self.vulkan])
        ), patch.object(engine, "_start_process", side_effect=[RuntimeError("HIP"), RuntimeError("Vulkan"), None]) as launch:
            engine.prepare()
            self.assertEqual([call.args[0] for call in launch.call_args_list], [self.rocm, self.vulkan, None])


class RocmDeviceTests(unittest.TestCase):
    def test_only_hip_cuda_devices_are_rocm(self):
        import torch
        from app.ocr.acceleration import is_rocm_device
        with patch.object(torch.version, "hip", "6.4"):
            self.assertTrue(is_rocm_device("cuda"))
            self.assertTrue(is_rocm_device(torch.device("cuda")))
            self.assertFalse(is_rocm_device("cpu"))
        with patch.object(torch.version, "hip", None):
            self.assertFalse(is_rocm_device("cuda"))


if __name__ == "__main__":
    unittest.main()
