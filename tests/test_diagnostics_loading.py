import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from app import diagnostics as diag
from app.config import AppConfig
from app.diagnostics_server import parse_line
from app.embedded_engine import EmbeddedEngine


class LoadingDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.session = diag.DiagnosticSession(self.root)
        self.addCleanup(self.session.close)
        self.enterContext(patch.object(diag, "current", self.session))

    def records(self):
        return [json.loads(line) for line in self.session.log_path.read_bytes().splitlines()]

    def test_dxgi_end_and_describe_have_independent_results(self):
        from app import local_hardware as hw

        for terminal, expected in ((0x887A0002 - 2**32, 0), (-1, -1)):
            enum = Mock(side_effect=[0, terminal])
            methods = {12: enum, 10: Mock(return_value=-2), 2: Mock()}
            with (patch.object(hw.c.windll.dxgi, "CreateDXGIFactory1", return_value=0),
                  patch.object(hw, "_method", side_effect=lambda ptr, i, *args: methods[i])):
                list(hw._dedicated_memory())
            events = {r["event"]: r for r in self.records()}
            self.assertEqual(events["dxgi.describe"]["hresult_hex"], "0xFFFFFFFE")
            self.assertEqual(events["dxgi.end"]["hresult"], expected)
            self.assertEqual(events["dxgi.end"]["hresult_hex"], f"0x{expected & 0xffffffff:08X}")

    def test_chat_restart_after_unexpected_exit(self):
        engine = EmbeddedEngine(compute="cpu")
        dead = Mock(pid=123, returncode=37, stdout=None)
        dead.poll.return_value = 37
        with (patch("app.embedded_engine.model_available", return_value=True),
              patch.object(engine, "_start_process"),
              patch("app.embedded_engine._verify_listener"),
              patch("app.embedded_engine.timed_request") as client):
            with diag.loading("embedded", AppConfig()):
                engine.prepare()
            engine._process = dead
            engine._url = "http://127.0.0.1:12345"
            response = client.return_value = Mock()
            response.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
            self.assertEqual(engine.chat([], json_result=False), "ok")
        rows = self.records()
        starts = [r["attempt"] for r in rows if r["event"] == "embedded.start"]
        events = {r["event"]: r for r in rows}
        self.assertEqual(starts[0], events["load.begin"]["attempt"])
        self.assertNotEqual(starts[0], starts[1])
        exit_row = events["child.unexpected_exit"]
        self.assertEqual((exit_row["attempt"], exit_row["pid"], exit_row["return_code"]), (starts[1], 123, 37))
        self.assertNotIn("stop.begin", events)
        dead.terminate.assert_not_called()
        self.assertIsNone(diag._attempt.get())

    def test_load_outcomes_and_terminal_write_barrier(self):
        for outcome in ("failed", "cancelled", "invalidated"):
            with diag.loading("embedded", AppConfig(), initial=False):
                diag.event("prepare." + outcome)
            self.assertEqual(self.records()[-1]["event"], "load." + outcome)
        self.session.finish()
        diag.event("health.ready")
        self.assertEqual(self.records()[-1]["event"], "session.clean_exit")

    def test_real_child_exit_and_private_output(self):
        marker = "FAKE_KEY_381 https://private.invalid/ OCR_비밀"
        engine = EmbeddedEngine(compute="cpu")
        engine._key = marker
        popen = subprocess.Popen
        script = (
            "import sys,time; time.sleep(.15); "
            "print('0.01.278.299 I srv  server_run_i: model loaded'); "
            "print('x'*200000 + '0.01.278.299 I srv  server_run_i: model loaded'); "
            "print(sys.argv[1],file=sys.stderr); sys.exit(37)"
        )

        def spawn(command, **options):
            self.assertEqual(options["stdout"], subprocess.PIPE)
            self.assertEqual(options["stderr"], subprocess.STDOUT)
            options["cwd"] = self.root
            return popen([sys.executable, "-X", "utf8", "-c", script, command[command.index("--api-key")+1]],
                         **options)

        with (
            patch("app.embedded_engine.model_available", return_value=True),
            patch("app.embedded_engine.model_path", return_value=self.root / "dummy"),
            patch("app.embedded_engine.ENGINE_DIR", self.root),
            patch("app.embedded_engine.subprocess.Popen", side_effect=spawn),
            patch("app.embedded_engine.httpx.Client") as client,
            diag.loading("embedded", AppConfig()),
        ):
            (self.root / "llama-server.exe").touch()
            client.return_value.__enter__.return_value.get.return_value.is_success = False
            with self.assertRaises(RuntimeError):
                engine.prepare()
            try:
                raise ValueError(marker)
            except ValueError as exc:
                diag.exception("prepare", exc)
            diag.event("prepare.failed", route=marker, url=marker)
        rows = self.records()
        events = {r["event"]: r for r in rows}
        self.assertEqual(events["session.start"]["pid"], os.getpid())
        self.assertNotIn("session.clean_exit", events)
        child = events["child.exit"]
        self.assertNotEqual(child["pid"], os.getpid())
        self.assertEqual(child["pid"], events["spawn.ok"]["pid"])
        self.assertEqual((child["return_code"], child["return_hex"]), (37, "0x00000025"))
        self.assertEqual(events["child.summary"]["unknown"], 2)
        self.assertEqual(sum(r["event"] == "child.loaded" for r in rows), 1)
        order = ["load.begin", "spawn.begin", "spawn.ok", "job.ok", "health.early_exit",
                 "child.exit", "prepare.failed"]
        self.assertEqual([r["event"] for r in rows if r["event"] in order], order)
        self.assertEqual(len({events[name]["attempt"] for name in order}), 1)
        for path in self.session.folder.iterdir():
            if path.suffix in (".jsonl", ".txt"):
                data = path.read_text(encoding="utf8")
                for word in marker.split():
                    self.assertNotIn(word, data)
                    self.assertNotIn(json.dumps(word)[1:-1], data)

    def test_gpu_query_only_records_driver_fields_off_thread(self):
        def query(*args, **kwargs):
            self.assertTrue(kwargs["creationflags"] & subprocess.CREATE_NO_WINDOW)
            self.assertLessEqual(kwargs["timeout"], 5)
            return subprocess.CompletedProcess([], 0, json.dumps({
                "Name": "Test Adapter", "DriverVersion": "32.0.15.1234", "Extra": "PRIVATE",
            }))

        with patch("app.diagnostics_windows.subprocess.run", side_effect=query):
            thread = self.session.start_gpu_query()
            thread.join(2)
        row = self.records()[-1]
        self.assertEqual(row["event"], "gpu.driver")
        self.assertNotEqual(row["thread_id"], threading.get_ident())
        self.assertEqual(row["driver_version"], "32.0.15.1234")
        self.assertNotIn("PRIVATE", json.dumps(row))

    def test_ready_and_job_failure_close_pipes(self):
        import io
        from unittest.mock import Mock

        for failed in (False, True):
            engine = EmbeddedEngine(compute="cpu")
            process = Mock(pid=123, stdout=io.BytesIO(), returncode=0)
            process.poll.return_value = None
            with (
                patch("app.embedded_engine.subprocess.Popen", return_value=process),
                patch("app.embedded_engine._attach_kill_on_close_job",
                      side_effect=OSError("PRIVATE") if failed else None),
                patch("app.embedded_engine.model_path"),
                patch("app.embedded_engine.Path.is_file", return_value=True),
                patch("app.embedded_engine._verify_listener"),
                patch("app.embedded_engine.httpx.Client") as client,
            ):
                client.return_value.__enter__.return_value.get.return_value.is_success = True
                if failed:
                    with self.assertRaises(OSError):
                        engine._start_process(None)
                else:
                    engine._start_process(None)
                    client.return_value.__enter__.return_value.get.assert_called_once_with(f"{engine._url}/health")
                    self.assertIn("health.ready", [r["event"] for r in self.records()])
                    engine.close()
            self.assertTrue(process.stdout.closed)
            self.assertEqual(self.records()[-1]["event"], "child.exit")
        self.assertIn("job.failed", [r["event"] for r in self.records()])
        self.assertNotIn("PRIVATE", self.session.log_path.read_text())

    def test_full_queue_does_not_block_pipe(self):
        import io
        from types import SimpleNamespace
        from app.diagnostics_server import ServerOutput

        line = b"0.01.278.299 I srv  server_run_i: model loaded\n"
        process = SimpleNamespace(pid=12, stdout=io.BytesIO(line * 1000))
        with self.session.lock:
            output = ServerOutput(process)
            self.assertTrue(output.done.wait(2))
            self.assertTrue(process.stdout.closed)
            self.assertGreater(output.dropped, 0)
        output.writer.join(3)
        rows = self.records()
        self.assertEqual(rows[-1]["event"], "child.summary")
        self.assertEqual(rows[-1]["dropped"] + sum(r["event"] == "child.loaded" for r in rows), 1000)

    def test_only_complete_recognized_lines(self):
        line = b"0.00.723.486 I load_tensors: offloaded 29/29 layers to GPU"
        self.assertEqual(parse_line(line), ("child.offload", {"layers": 29, "total": 29}))
        self.assertIsNone(parse_line(line + b" fake-key"))
        self.assertIsNone(parse_line(b"fake-key " + line))
        self.assertEqual(diag._file_label("app/translation/ollama.py"), "app/translation/ollama.py")
        diag.event("child.exit", pid=42, return_code=-1073741819)
        self.assertEqual(self.records()[-1]["return_hex"], "0xC0000005")
