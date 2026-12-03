import unittest
from unittest.mock import patch

from app.config import AppConfig
from app.embedded_engine import use_vram_saver, memory_runtime_args
from app.local_hardware import GpuDevice, HardwareProfile
from app.pipeline import compact_translation_batches, TranslationPipeline


class VramSaverTests(unittest.TestCase):
    def test_auto_and_manual_modes(self):
        for size in (3, 4, 6):
            self.assertTrue(use_vram_saver("auto", GpuDevice("Vulkan0", "Test GPU", size)))
        gpu = GpuDevice("Vulkan0", "Test GPU", 8)
        self.assertFalse(use_vram_saver("auto", gpu))
        self.assertTrue(use_vram_saver("saver", gpu))
        self.assertFalse(use_vram_saver("normal", gpu))
        self.assertFalse(use_vram_saver("saver", None))

    def test_context_and_auto_offload(self):
        gpu = GpuDevice("Vulkan0", "Test GPU", 3)
        saver = memory_runtime_args(True, gpu)
        self.assertEqual(saver[saver.index("--ctx-size") + 1], "2048")
        self.assertEqual(saver[saver.index("--n-gpu-layers") + 1], "auto")
        normal = memory_runtime_args(False, gpu)
        self.assertEqual(normal[normal.index("--ctx-size") + 1], "4096")

    def test_small_batches_keep_order(self):
        texts = ["a" * 200, "b" * 210, "c", "d", "e", "f", "g", "h"]
        batches = list(compact_translation_batches(texts))
        self.assertEqual([t for group in batches for t in group], texts)
        self.assertTrue(all(len(b) <= 4 and sum(map(len, b)) <= 400 for b in batches))

    def test_low_vram_pipeline_uses_cpu_for_ocr_and_restoration(self):
        gpu = GpuDevice("Vulkan0", "Test GPU", 6)
        with patch("app.pipeline.hardware_profile", return_value=HardwareProfile(16, gpu)), patch("app.pipeline.torch.cuda.is_available", return_value=True):
            pipeline = TranslationPipeline(AppConfig())
            try:
                self.assertTrue(pipeline.low_vram)
                self.assertEqual(pipeline.device, "cpu")
                self.assertEqual(pipeline.ocr_device, "cpu")
            finally:
                pipeline.close()


if __name__ == "__main__":
    unittest.main()
