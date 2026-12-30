"""Local, allowlisted diagnostic records for one application process."""
from __future__ import annotations

import faulthandler
import json
import ntpath
import os
import re
import shutil
import sys
import threading
import time
from collections import deque
from contextvars import ContextVar
from itertools import count
from contextlib import ExitStack, contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path

from app import diagnostics_windows, retention

LOG_LIMIT = 1024 * 1024
FAULT_LIMIT = 1024 * 1024
SESSION_LIMIT = 4
TOTAL_LIMIT = 8 * 1024 * 1024
SESSION_NAME = re.compile(r"\d{8}T\d{12}Z-\d+")
FAULT_FRAME = re.compile(rb'(?m)^(  File )"([^\r\n]*)"(, line \d+.*)$')
STAGES = frozenset({"rocm", "qt.import", "qt.application", "window", "event_loop"})
ERROR_STAGES = frozenset({
    "sys", "thread", "prepare", "pool.result", "capture", "pipeline_result", "worker_fatal",
    "candidate", "job", "hardware", "reader", "gpu.query", "ocr.prepare",
})
QT_CATEGORIES = frozenset({"default", "qt.qpa", "qt.qpa.windows", "qt.core"})
PROJECT_ROOT = Path(__file__).resolve().parent.parent
current = None
_attempt = ContextVar("diagnostic_attempt", default=None)
_load_result = ContextVar("diagnostic_load_result", default=None)
_ids = count(1)
_EVENTS = frozenset("""
    config.read_failed config.parse_failed config.backup_failed config.save_blocked config.save_failed
    load.begin load.end load.failed prepare.begin prepare.success prepare.failed prepare.cancelled prepare.invalidated
    ocr.begin ocr.end pool.begin pool.end embedded.prepare embedded.start embedded.reuse
    candidate.begin candidate.failed cpu.fallback spawn.begin spawn.ok job.ok job.failed reader.failed
    health.ready health.early_exit health.timeout health.cancelled stop.begin child.exit child.unexpected_exit
    load.cancelled load.invalidated
    ollama.ready ollama.post ollama.response ollama.retry ollama.done ollama.cancelled ollama.timeout
    dxgi.begin dxgi.factory dxgi.adapter dxgi.describe dxgi.end devices.begin devices.end
    child.init child.device child.loaded child.load_failed child.offload child.buffer child.summary
    event_loop.return devices.failed spawn.failed
""".split())
_NUMBERS = frozenset("""
    pid index initial saver layers total mib status adapters hresult unknown dropped return_code
""".split())
_CHOICES = {
    "route": ("embedded", "ollama", "parallel"),
    "compute": ("auto", "gpu", "cpu"),
    "memory": ("auto", "normal", "saver"),
    "ocr": ("auto", "gpu", "cpu", "cuda", "directml"),
    "backend": ("cpu", "vulkan", "rocm"),
}


def event(name, **values):
    session = current
    if session is None or name not in _EVENTS:
        return
    fields = {k: v for k, v in values.items() if k in _NUMBERS and type(v) in (int, float, bool)}
    for key, allowed in _CHOICES.items():
        if key in values:
            value = values[key]
            fields[key] = value if type(value) is str and value in allowed else "unknown"
    if _load_result.get() is not None and name in {"prepare.failed", "prepare.cancelled", "prepare.invalidated"}:
        _load_result.set(name.replace("prepare.", "load."))
    if type(fields.get("hresult")) is int:
        fields["hresult_hex"] = f"0x{fields['hresult'] & 0xffffffff:08X}"
    if type(fields.get("return_code")) is int:
        fields["return_hex"] = f"0x{fields['return_code'] & 0xffffffff:08X}"
    if _attempt.get() is not None:
        fields["attempt"] = _attempt.get()
    if name in {"dxgi.begin", "spawn.begin", "ocr.begin"}:
        session.snapshot(name)
    record = session._write(name, **fields)
    if name in {"dxgi.end", "job.ok", "job.failed", "spawn.failed", "ocr.end"}:
        session.snapshot(name)
    return record


def exception(stage, exc):
    if current is not None:
        current.record_exception(stage, type(exc), exc, exc.__traceback__)


@contextmanager
def ensure_attempt():
    if current is None or _attempt.get() is not None:
        yield
        return
    token = _attempt.set(next(_ids))
    try:
        yield
    finally:
        _attempt.reset(token)


@contextmanager
def loading(route, config, *, initial=True):
    session = current
    if session is None:
        yield
        return
    token = _attempt.set(next(_ids))
    result = _load_result.set("load.end")
    try:
        with session.sample_first_load():
            if initial:
                session.snapshot("load.before")
            event("load.begin", route=route, initial=initial, compute=config.embedded_compute,
                  memory=config.embedded_memory_mode, ocr=config.ocr_compute)
            try:
                yield
            except Exception:
                event("load.failed")
                raise
            else:
                event(_load_result.get())
            finally:
                if initial:
                    session.snapshot("load.after")
    finally:
        _load_result.reset(result)
        _attempt.reset(token)


def log_root():
    local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    packaged_rocm = getattr(sys, "frozen", False) and (
        PROJECT_ROOT / "llama-engine-rocm"
    ).is_dir()
    product = "MangaScreenTranslator-ROCm-Test" if packaged_rocm else "MangaScreenTranslator"
    return local / product / "logs"


def _timestamp():
    return datetime.now(timezone.utc)


def _file_label(filename):
    path = Path(filename)
    if not path.anchor and ".." not in path.parts and path.parts[:1] in (("app",), ("deployment",), ("tests",)):
        return path.as_posix()
    try:
        return Path(filename).relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return ntpath.basename(filename)


def _lock_file(handle):
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextmanager
def _inactive(folder):
    try:
        handle = (folder / ".active").open("r+b")
    except FileNotFoundError:
        try:
            stale = time.time() - folder.stat().st_mtime >= 10
        except OSError:
            stale = False
        yield stale
        return
    except OSError:
        yield False
        return
    with handle:
        try:
            _lock_file(handle)
        except OSError:
            yield False
        else:
            try:
                yield True
            finally:
                with suppress(OSError):
                    if os.name == "nt":
                        import msvcrt
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(handle, fcntl.LOCK_UN)


def _replace(path, data):
    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("wb") as stream:
            stream.write(data)
            stream.flush()
        temporary.replace(path)
    finally:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)


def _expired(folder, cutoff):
    try:
        recorded = retention.plain_stat(folder / "app.jsonl").st_mtime
    except FileNotFoundError:
        try:
            stamp = datetime.strptime(folder.name.split("-")[0], "%Y%m%dT%H%M%S%fZ")
            recorded = stamp.replace(tzinfo=timezone.utc).timestamp()
        except (ValueError, OverflowError, OSError):
            return False
    except OSError:
        return False
    return recorded < cutoff


def _session_status(path):
    terminal = None
    engine_exit = False
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        return None, False
    with stream:
        for line in stream:
            try:
                event = json.loads(line).get("event")
            except (ValueError, AttributeError):
                continue
            if event in ("session.clean_exit", "duplicate_exit"):
                terminal = event
            if event == "child.unexpected_exit":
                engine_exit = True
    return terminal, engine_exit


def _sanitize_fault(path):
    with path.open("rb") as stream:
        raw = stream.read(FAULT_LIMIT + 1)
    data = raw
    if len(data) > FAULT_LIMIT:
        marker = b"\n[diagnostics: truncated]\n"
        data = data[:FAULT_LIMIT - len(marker)].rsplit(b"\n", 1)[0] + marker

    def shorten(match):
        label = _file_label(os.fsdecode(match[2])).encode("utf-8", errors="replace")
        return match[1] + b'"' + label + b'"' + match[3]

    sanitized = FAULT_FRAME.sub(shorten, data)
    if sanitized != raw:
        _replace(path, sanitized)


class DiagnosticSession:
    def __init__(self, root, log_limit=LOG_LIMIT):
        self.root = Path(root)
        self.log_limit = log_limit
        self.started = time.monotonic()
        self.lock = threading.RLock()
        self.snapshot_lock = threading.Lock()
        self.finished = False
        self.sequence = 0
        self.pinned = {}
        self.open_stages = {}
        self.records = deque()
        self.size = 0
        self.modules = None
        self.module_seq = None
        self.latest_modules = None
        self.repeated = {}
        self.previous = None
        self.notice = None
        self.owns_instance = False
        self.sampler_stop = threading.Event()
        self.sampler = None
        self.sampling_users = 0
        self.sampling_finished = False
        self.folder = self.root / f"{_timestamp():%Y%m%dT%H%M%S%fZ}-{os.getpid()}"
        self.log_path = self.folder / "app.jsonl"
        with ExitStack() as rollback:
            self.folder.mkdir(parents=True)
            rollback.callback(shutil.rmtree, self.folder, ignore_errors=True)
            self.active = rollback.enter_context((self.folder / ".active").open("x+b"))
            _lock_file(self.active)
            self.fault = rollback.enter_context((self.folder / "fault.txt").open("xb", buffering=0))
            options = {"c_stack": False} if sys.version_info >= (3, 14) else {}
            faulthandler.enable(file=self.fault, all_threads=True, **options)
            rollback.callback(faulthandler.disable)
            self._write("session.start", pinned="start", pid=os.getpid())
            self.snapshot("startup")
            self._install_hooks()
            rollback.pop_all()

    @staticmethod
    def _encode(record):
        return (json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n").encode("ascii")

    def _write(self, event, *, pinned=None, **fields):
        with self.lock:
            if self.finished:
                return None
            if event == "child.unexpected_exit":
                pinned = "engine_exit"
            self.sequence += 1
            record = dict(
                seq=self.sequence, utc=_timestamp().isoformat(),
                elapsed_ms=int((time.monotonic() - self.started) * 1000),
                event=event, thread_id=threading.get_ident(), **fields,
            )
            line = self._encode(record)
            if event in {"dll.full", "dll.delta"}:
                self.latest_modules = record
                self.module_seq = record["seq"]
            if pinned:
                self.pinned[pinned] = record
            if event == "stage.begin":
                self.open_stages[fields["stage"]] = record
            elif event == "stage.end":
                self.open_stages.pop(fields["stage"], None)
            try:
                if self.size + len(line) <= self.log_limit:
                    with self.log_path.open("ab") as stream:
                        stream.write(line)
                    self.records.append((record, line))
                    self.size += len(line)
                else:
                    self._rotate(record, line)
            except OSError:
                return None
            return record

    def _rotate(self, record, line):
        required = {item["seq"]: item for item in self.pinned.values()}
        required.update((item["seq"], item) for item in self.open_stages.values())
        if self.modules is not None:
            latest = dict(self.latest_modules)
            latest.update(event="dll.full", modules=sorted(self.modules))
            for key in ("added", "removed", "base_seq"):
                latest.pop(key, None)
            required[latest["seq"]] = latest
        required.setdefault(record["seq"], record)
        selected = {seq: (item, self._encode(item)) for seq, item in required.items()}
        size = sum(len(data) for _, data in selected.values())
        target = self.log_limit * 3 // 4
        # Preserve the diagnostic anchors even if a test ceiling is too small for them.
        for item, data in reversed(self.records):
            if item["event"] in {"dll.full", "dll.delta"}:
                continue
            if item["seq"] not in selected and size + len(data) <= target:
                selected[item["seq"]] = (item, data)
                size += len(data)
        records = deque(selected[seq] for seq in sorted(selected))
        _replace(self.log_path, b"".join(data for _, data in records))
        self.records = records
        self.size = size

    def app_info(self, version, revision, edition):
        self._write("session.app", pinned="app", version=version, revision=revision, edition=edition)

    def stage(self, stage, entering, *, modules=False, return_code=None):
        if stage not in STAGES:
            return
        fields = {"stage": stage}
        if type(return_code) is int:
            fields["return_code"] = return_code
        self._write("stage.begin" if entering else "stage.end", **fields)
        if modules:
            self.snapshot(stage + (".before" if entering else ".after"))

    def start_gpu_query(self):
        def query():
            try:
                adapters = diagnostics_windows.query_gpu_drivers()
                self._write("gpu.query", adapters=len(adapters))
                for adapter in adapters:
                    self._write("gpu.driver", **adapter)
            except Exception as exc:
                self.record_exception("gpu.query", type(exc), exc, exc.__traceback__)

        try:
            thread = threading.Thread(target=query, daemon=True, name="gpu-query")
            thread.start()
            return thread
        except RuntimeError as exc:
            self.record_exception("gpu.query", type(exc), exc, exc.__traceback__)

    def snapshot(self, reason):
        with self.snapshot_lock:
            self._snapshot(reason)

    def _snapshot(self, reason):
        try:
            names, failures = diagnostics_windows.snapshot_modules()
        except (OSError, AttributeError):
            names, failures = [], 1
        with self.lock:
            if reason == "first_load" and self.sampler_stop.is_set():
                return
            if failures and not names:
                self._write("dll.partial", pinned="startup_dll" if reason == "startup" else None,
                            reason=reason, failures=failures)
                return
            names = {ntpath.basename(name).lower() for name in names}
            old = self.modules
            self.modules = names
            if old is None:
                self._write("dll.full", pinned="startup_dll" if reason == "startup" else None,
                            reason=reason, modules=sorted(names), failures=failures)
            else:
                fields = {"reason": reason, "base_seq": self.module_seq, "failures": failures}
                if names != old:
                    fields.update(added=sorted(names - old), removed=sorted(old - names))
                self._write("dll.delta", **fields)

    @contextmanager
    def sample_first_load(self):
        """Share one sampler across overlapping initial preparation calls."""
        with self.lock:
            self.sampling_users += 1
            if self.sampler is None and not self.sampling_finished:
                self.sampler = threading.Thread(target=self._sample, daemon=True)
                try:
                    self.sampler.start()
                except RuntimeError:
                    self.sampler = None
                    self.sampling_finished = True
        try:
            yield
        finally:
            with self.lock:
                self.sampling_users -= 1
                if self.sampling_users == 0:
                    self.sampler_stop.set()

    def _sample(self):
        deadline = time.monotonic() + 90
        try:
            while not self.sampler_stop.wait(1) and time.monotonic() <= deadline:
                self.snapshot("first_load")
        finally:
            with self.lock:
                self.sampling_finished = True

    def _write_repeated(self, event, **fields):
        with self.lock:
            key = (event, fields.get("stage"))
            previous, count = self.repeated.get(key, (None, 0))
            count = count + 1 if previous == fields else 1
            self.repeated[key] = (fields, count)
            if count & (count - 1) == 0:
                self._write(event, occurrences=count, **fields)

    def record_exception(self, stage, kind, exc, trace):
        if stage not in ERROR_STAGES or issubclass(kind, SystemExit):
            return
        while trace is not None and trace.tb_next is not None:
            trace = trace.tb_next
        fields = {"stage": stage, "exception": kind.__name__}
        if _attempt.get() is not None:
            fields["attempt"] = _attempt.get()
        if trace is not None:
            code = trace.tb_frame.f_code
            fields.update(file=_file_label(code.co_filename), function=code.co_name, line=trace.tb_lineno)
        if isinstance(exc, OSError):
            for key in ("errno", "winerror"):
                value = getattr(exc, key, None)
                if type(value) is int:
                    fields[key] = value
        self._write_repeated("exception", **fields)

    def _install_hooks(self):
        self.old_sys_hook = sys.excepthook
        self.old_thread_hook = threading.excepthook

        def sys_hook(kind, exc, trace):
            try:
                self.record_exception("sys", kind, exc, trace)
            finally:
                self.old_sys_hook(kind, exc, trace)

        def thread_hook(args):
            try:
                self.record_exception("thread", args.exc_type, args.exc_value, args.exc_traceback)
            finally:
                self.old_thread_hook(args)

        sys.excepthook = sys_hook
        threading.excepthook = thread_hook

    def qt_message(self, severity, category):
        if severity in {"QtWarningMsg", "QtCriticalMsg", "QtFatalMsg"}:
            self._write_repeated("qt.message", severity=severity,
                        category=category if category in QT_CATEGORIES else "other")

    def take_notice(self):
        notice, self.notice = self.notice, None
        if notice is not None:
            try:
                (self.previous / ".noticed").touch()
            except OSError:
                pass
        return notice

    def share_folder(self):
        return self.previous or self.folder

    def inspect_previous(self):
        self.owns_instance = True
        self._prune(notify=True)

    def _prune(self, *, notify=False):
        try:
            retention.plain_stat(self.root, directory=True)
            folders = sorted(self.root.iterdir(), reverse=True)
        except OSError:
            return
        size = self.size
        kept = 1
        removable = []
        latest_fault = None
        latest_engine = None
        cutoff = time.time() - retention.MAX_AGE
        for folder in folders:
            if folder == self.folder or not SESSION_NAME.fullmatch(folder.name):
                continue
            try:
                retention.plain_stat(folder, directory=True)
            except OSError:
                continue
            try:
                # Session files are flat. Reject links before opening even the lock.
                with os.scandir(folder) as entries:
                    if any(not entry.is_file(follow_symlinks=False) for entry in entries):
                        continue
            except OSError:
                # An unreadable session still occupies a slot and unknown space.
                kept += 1
                size = TOTAL_LIMIT
                continue
            # Release the Windows lock before removing .active.
            if _expired(folder, cutoff):
                with _inactive(folder) as inactive:
                    if not inactive:
                        continue
                if self.previous == folder:
                    self.previous = self.notice = None
                try:
                    shutil.rmtree(folder)
                except OSError:
                    kept += 1
                    try:
                        size += sum(retention.plain_stat(path).st_size for path in folder.iterdir())
                    except OSError:
                        size = TOTAL_LIMIT
                continue
            with _inactive(folder) as inactive:
                if not inactive:
                    continue
                for name in ("app.tmp", "fault.tmp"):
                    with suppress(OSError):
                        (folder / name).unlink(missing_ok=True)
                fault = folder / "fault.txt"
                try:
                    has_fault = fault.stat().st_size > 0
                except FileNotFoundError:
                    has_fault = False
                except OSError:
                    has_fault = None
                try:
                    terminal, engine_exit = _session_status(folder / "app.jsonl")
                except OSError:
                    terminal, engine_exit = None, False
                if has_fault:
                    with suppress(OSError):
                        _sanitize_fault(fault)
                duplicate = terminal == "duplicate_exit" and has_fault is False
                if (has_fault or terminal is None) and latest_fault is None:
                    latest_fault = folder
                    if notify and not (folder / ".noticed").exists():
                        self.previous = folder
                        self.notice = "native" if has_fault else "unclean"
                try:
                    folder_size = sum(path.stat().st_size for path in folder.iterdir())
                except OSError:
                    # Preserve unreadable sessions and reserve their slot conservatively.
                    kept += 1
                    size = TOTAL_LIMIT
                    continue
            if duplicate:
                shutil.rmtree(folder, ignore_errors=True)
                continue
            if folder == latest_fault:
                kept += 1
                size += folder_size
            else:
                if engine_exit and latest_engine is None:
                    latest_engine = folder
                    removable.insert(0, (folder, folder_size))
                else:
                    removable.append((folder, folder_size))
        for folder, folder_size in removable:
            if kept < SESSION_LIMIT and size + folder_size <= TOTAL_LIMIT:
                kept += 1
                size += folder_size
            else:
                shutil.rmtree(folder, ignore_errors=True)

    def finish(self, *, duplicate=False):
        with self.lock:
            if self.finished:
                return
            self._write("duplicate_exit" if duplicate else "session.clean_exit", pinned="exit")
            self.finished = True
        self.sampler_stop.set()
        if self.sampler is not None:
            self.sampler.join(timeout=2)
        if self.owns_instance:
            self._prune()
        # Keep the fault handle and process lock alive through interpreter shutdown.


    def close(self):
        """Release handles so a temporary smoke root can be removed on Windows."""
        global current
        with self.lock:
            self.finished = True
        self.sampler_stop.set()
        if self.sampler is not None:
            self.sampler.join()
        sys.excepthook = self.old_sys_hook
        threading.excepthook = self.old_thread_hook
        faulthandler.disable()
        self.fault.close()
        self.active.close()
        if current is self:
            current = None


def initialize(root=None):
    global current
    try:
        current = DiagnosticSession(log_root() if root is None else root)
    except Exception:
        current = None
    return current
