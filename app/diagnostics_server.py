"""Drain llama-server without passing raw text to the diagnostic writer."""
from contextvars import copy_context
from queue import Empty, Full, Queue
import re
import threading

from app import diagnostics as diag


_PREFIX = rb"\d{1,6}\.\d{2}\.\d{3}\.\d{3} "
_INIT = re.compile(_PREFIX + rb"I srv  llama_server: initializing \.\.\.")
_DEVICE = re.compile(
    _PREFIX + rb"I llama_prepare_model_devices: using device Vulkan(\d{1,2}) "
    rb"\([A-Za-z0-9 ()_.-]{1,120}\) \([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\) "
    rb"- (\d{1,9}) MiB free"
)
_LOADED = re.compile(_PREFIX + rb"I srv  server_run_i: model loaded")
_FAILED = re.compile(_PREFIX + rb"E srv  server_run_i: exiting due to model loading error")
_LAYERS = re.compile(_PREFIX + rb"I load_tensors: offloaded (\d{1,5})/(\d{1,5}) layers to GPU")
_BUFFER = re.compile(_PREFIX + rb"I load_tensors: +(CPU_Mapped|Vulkan\d{1,2}) model buffer size = +(\d{1,9}\.\d{2}) MiB")


def parse_line(line):
    if _INIT.fullmatch(line):
        return "child.init", {}
    if match := _DEVICE.fullmatch(line):
        return "child.device", dict(backend="vulkan", index=int(match[1]), mib=int(match[2]))
    if _LOADED.fullmatch(line):
        return "child.loaded", {}
    if _FAILED.fullmatch(line):
        return "child.load_failed", {}
    if match := _LAYERS.fullmatch(line):
        return "child.offload", dict(layers=int(match[1]), total=int(match[2]))
    if match := _BUFFER.fullmatch(line):
        backend = "cpu" if match[1] == b"CPU_Mapped" else "vulkan"
        return "child.buffer", dict(backend=backend, mib=float(match[2]))


class ServerOutput:
    def __init__(self, process):
        self.pipe = process.stdout
        self.pid = process.pid
        self.queue = Queue(maxsize=128)
        self.done = threading.Event()
        self.unknown = self.dropped = 0
        self.reader = threading.Thread(target=self._read, daemon=True, name="server-pipe")
        self.writer = threading.Thread(target=copy_context().run, args=(self._write,),
                                       daemon=True, name="server-events")
        self.reader.start()
        try:
            self.writer.start()
        except RuntimeError:
            # The pipe must still be drained even when logging is unavailable.
            pass

    def _accept(self, line):
        item = parse_line(line.removesuffix(b"\r")) if line is not None else None
        if item is None:
            self.unknown += 1
            return
        try:
            self.queue.put_nowait(item)
        except Full:
            self.dropped += 1

    def _read(self):
        line = b""
        try:
            while chunk := self.pipe.read1(4096):
                if not isinstance(chunk, bytes):
                    break
                parts = chunk.split(b"\n")
                for index, part in enumerate(parts):
                    if index:
                        self._accept(line)
                        line = b""
                    if line is not None:
                        line = line + part if len(line) + len(part) <= 4096 else None
            if line != b"":
                self._accept(line)
        except (OSError, ValueError):
            self.dropped += 1
        finally:
            try:
                self.pipe.close()
            finally:
                self.done.set()

    def _write(self):
        write_failures = 0
        while not self.done.is_set() or not self.queue.empty():
            try:
                name, fields = self.queue.get(timeout=0.05)
            except Empty:
                continue
            if diag.event(name, pid=self.pid, **fields) is None:
                write_failures += 1
        diag.event("child.summary", pid=self.pid, unknown=self.unknown, dropped=self.dropped + write_failures)

    def finish(self):
        self.reader.join(timeout=0.5)
        if self.writer.ident is not None:
            self.writer.join(timeout=0.5)
