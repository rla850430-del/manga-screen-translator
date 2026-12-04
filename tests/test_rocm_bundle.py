import tempfile
import unittest
from pathlib import Path
from deployment.rocm_bundle import GPU_TARGETS, omit, optimize


class RocmBundleTests(unittest.TestCase):
    def test_consumer_target_filter(self):
        self.assertNotIn("gfx1010", GPU_TARGETS)
        self.assertNotIn("gfx908", GPU_TARGETS)
        self.assertIn("gfx1036", GPU_TARGETS)
        self.assertIn("gfx1201", GPU_TARGETS)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for target in ("gfx1010", "gfx1011", "gfx1012", "gfx908", "gfx90a"):
                self.assertTrue(omit(Path(f"torch/.kpack/torch_{target}.kpack"), root))
            for target in GPU_TARGETS:
                self.assertFalse(omit(Path(f"torch/.kpack/torch_{target}.kpack"), root))

    def test_tool_aliases_and_required_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = root / "_rocm_sdk_core/lib/llvm/bin"
            tools.mkdir(parents=True)
            (tools / "clang.exe").write_bytes(b"compiler")
            (tools / "clang-cl.exe").write_bytes(b"compiler")
            self.assertTrue(omit((tools / "clang-cl.exe").relative_to(root), root))
            self.assertFalse(omit((tools / "clang.exe").relative_to(root), root))
            self.assertFalse(omit(Path("_rocm_sdk_core/lib/llvm/bin/ld.lld.exe"), root))
            self.assertTrue(omit(Path("_rocm_sdk_core/lib/llvm/bin/clang-tidy.exe"), root))
            self.assertFalse(omit(Path("llama-engine-rocm/llama-server.exe"), root))
            self.assertTrue(omit(Path("llama-engine-rocm/llama.exe"), root))

    def test_only_identical_root_dll_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            canonical = root / "torch/lib/test.dll"
            canonical.parent.mkdir(parents=True)
            canonical.write_bytes(b"same")
            f = root / "test.dll"
            f.write_bytes(b"same")
            self.assertTrue(omit(Path("test.dll"), root))
            f.write_bytes(b"different")
            self.assertFalse(omit(Path("test.dll"), root))
            self.assertFalse(omit(Path("llama-engine-rocm/test.dll"), root))


if __name__ == "__main__":
    unittest.main()
