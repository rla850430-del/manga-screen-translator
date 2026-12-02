import os
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from app.embedded_engine import EmbeddedEngine, _attach_kill_on_close_job


@unittest.skipUnless(os.name == "nt", "Windows process lifecycle")
class EngineLifetimeTests(unittest.TestCase):
    def test_job_closes_child(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                 creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            job = _attach_kill_on_close_job(child)
            self.assertIsNone(child.poll())
            job.Close()
            child.wait(timeout=5)
            self.assertIsNotNone(child.poll())
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()

    def test_forced_parent_exit_releases_child(self):
        import win32api
        import win32con
        import win32event

        owner_code = (
            "import subprocess,sys,time;"
            "from app.embedded_engine import _attach_kill_on_close_job;"
            "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],"
            "creationflags=subprocess.CREATE_NO_WINDOW);"
            "job=_attach_kill_on_close_job(p);"
            "print(p.pid,flush=True);time.sleep(60)"
        )
        owner = subprocess.Popen([sys.executable, "-c", owner_code], stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True,
                                 cwd=Path(__file__).resolve().parents[1],
                                 creationflags=subprocess.CREATE_NO_WINDOW)
        handle = None
        try:
            child_pid = int(owner.stdout.readline().strip())
            handle = win32api.OpenProcess(win32con.SYNCHRONIZE | win32con.PROCESS_TERMINATE, False, child_pid)
            self.assertEqual(win32event.WaitForSingleObject(handle, 0), win32event.WAIT_TIMEOUT)
            owner.kill()
            owner.wait(timeout=5)
            self.assertEqual(win32event.WaitForSingleObject(handle, 5000), win32event.WAIT_OBJECT_0)
        finally:
            if owner.poll() is None:
                owner.kill()
                owner.wait()
            if handle is not None:
                if win32event.WaitForSingleObject(handle, 0) == win32event.WAIT_TIMEOUT:
                    win32api.TerminateProcess(handle, 1)
                handle.Close()
            owner.stdout.close()
            owner.stderr.close()

    def test_concurrent_start_uses_one_server(self):
        engine = EmbeddedEngine("mock", "cpu")
        process = Mock()
        process.poll.return_value = None
        def start(_):
            time.sleep(0.02)
            engine._process = process

        try:
            with patch("app.embedded_engine.model_available", return_value=True), patch.object(engine, "_start_process", side_effect=start) as starter:
                with ThreadPoolExecutor(max_workers=4) as executor:
                    list(executor.map(lambda _: engine.prepare(), range(8)))
                self.assertEqual(starter.call_count, 1)
            engine.close()
            process.terminate.assert_called_once()
            with self.assertRaises(RuntimeError):
                engine.prepare()
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
