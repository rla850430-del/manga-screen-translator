from __future__ import annotations

import asyncio
import ctypes
import hashlib
import json
import os
import secrets
import socket
import ssl
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

import httpx
import truststore

from app import diagnostics as diag
from app.translation.http_limits import cancellable, timed_request
from app.diagnostics_server import ServerOutput
from app.config import CONFIG_PATH, PROJECT_ROOT
from app.local_hardware import GpuDevice, hardware_profile

ENGINE_DIR = PROJECT_ROOT / "llama-engine"
VULKAN_BINARY = PROJECT_ROOT / "llama-engine-vulkan" / "llama-server.exe"
ROCM_BINARY = PROJECT_ROOT / "llama-engine-rocm" / "llama-server.exe"


def translation_gpu_candidates(profile_fn=hardware_profile):
    """Prefer HIP in the experimental AMD edition, then Vulkan."""
    for binary in (ROCM_BINARY, VULKAN_BINARY):
        if binary == ROCM_BINARY and not binary.is_file():
            continue
        profile = profile_fn(binary)
        if profile.gpu is not None:
            yield profile.gpu


def translation_hardware_profile(profile_fn=hardware_profile):
    if ROCM_BINARY.is_file():
        profile = profile_fn(ROCM_BINARY)
        if profile.gpu is not None:
            return profile
    return profile_fn(VULKAN_BINARY)

MANIFEST_PATH = PROJECT_ROOT / "embedded-model.json"
MODEL_DIR = CONFIG_PATH.parent / "translation-models"


def model_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def model_path(selection: str = "qwen") -> Path:
    metadata = model_manifest().get(selection)
    if metadata:
        return MODEL_DIR / metadata["name"]
    return Path(selection) if selection else MODEL_DIR


def model_available(selection: str = "qwen") -> bool:
    if not selection:
        return False
    try:
        target = model_path(selection)
        metadata = model_manifest().get(selection)
        if metadata and target.stat().st_size != metadata["bytes"]:
            return False
        if target.suffix.lower() != ".gguf":
            return False
        with target.open("rb") as file:
            return file.read(4) == b"GGUF"
    except OSError:
        return False


def download_model(selection: str, progress: Callable[[int], None], cancelled: Callable[[], bool]) -> None:
    download_verified_model_file(model_manifest()[selection], model_path(selection), progress, cancelled)


def download_verified_model_file(
    metadata: dict, target: Path, progress: Callable[[int], None], cancelled: Callable[[], bool],
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    received = 0
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as temporary:
        partial = Path(temporary.name)

    async def download():
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(30), verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
            headers={"Accept-Encoding": "identity"},
        ) as client:
            request = client.build_request("GET", metadata["url"])
            # Follow redirects explicitly so HTTPX never buffers a redirect body.
            for _ in range(client.max_redirects + 1):
                response = await client.send(request, stream=True)
                try:
                    if response.next_request is not None:
                        if request.url.scheme == "https" and response.next_request.url.scheme != "https":
                            raise RuntimeError("모델 다운로드 무결성 확인에 실패했습니다.")
                        request = response.next_request
                        continue
                    response.raise_for_status()
                    if response.headers.get("Content-Encoding", "identity").strip().lower() not in ("", "identity"):
                        raise RuntimeError("모델 다운로드 무결성 확인에 실패했습니다.")
                    with partial.open("wb") as output:
                        await write_model(response, output)
                    return True
                finally:
                    await response.aclose()
            raise RuntimeError("모델 다운로드 무결성 확인에 실패했습니다.")

    async def write_model(response, output):
        nonlocal received
        percent = -1
        async for chunk in response.aiter_raw():
            received += len(chunk)
            if received > metadata["bytes"]:
                raise RuntimeError("다운로드한 모델 크기가 예상보다 큽니다.")
            digest.update(chunk)
            output.write(chunk)
            next_percent = received * 100 // metadata["bytes"]
            if next_percent != percent:
                percent = next_percent
                progress(percent)
            await asyncio.sleep(0)

    try:
        if not asyncio.run(cancellable(download, cancelled)):
            return
        if received != metadata["bytes"] or digest.hexdigest() != metadata["sha256"]:
            raise RuntimeError("모델 다운로드 무결성 확인에 실패했습니다.")
        if not cancelled():
            partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def _listener_pids(port: int) -> set[int]:
    query = ctypes.WinDLL("iphlpapi").GetExtendedTcpTable
    dword = ctypes.c_uint32
    query.argtypes = (ctypes.c_void_p, ctypes.POINTER(dword), ctypes.c_int, dword, ctypes.c_int, dword)
    query.restype = dword
    size = dword()
    buffer = None
    for _ in range(5):
        # TCP_TABLE_OWNER_PID_LISTENER, IPv4. The table can grow between calls.
        result = query(buffer, ctypes.byref(size), False, socket.AF_INET, 3, 0)
        if result == 122:  # ERROR_INSUFFICIENT_BUFFER
            buffer = ctypes.create_string_buffer(size.value)
            continue
        if result or buffer is None:
            raise OSError(result)
        count, = struct.unpack_from("<I", buffer)
        owners = set()
        for index in range(count):
            # MIB_TCPROW_OWNER_PID stores the port in network byte order.
            address, local_port = struct.unpack_from("!4sH", buffer, 8 + index * 24)
            pid, = struct.unpack_from("<I", buffer, 24 + index * 24)
            if local_port == port and address in (b"\x00" * 4, socket.inet_aton("127.0.0.1")):
                owners.add(pid)
        return owners
    raise OSError("GetExtendedTcpTable")


def _verify_listener(process, port: int, *, allow_pending: bool = False) -> bool:
    try:
        owners = _listener_pids(port)
        if allow_pending and not owners:
            return False
        if process is not None and owners == {process.pid} and process.poll() is None:
            return True
    except (OSError, AttributeError, struct.error, ValueError, OverflowError):
        pass
    raise RuntimeError("내장 번역 엔진 준비가 끝나지 않았습니다.")


def _attach_kill_on_close_job(process: subprocess.Popen):
    """Bind the llama server lifetime to its owner, even on forced Windows exit."""
    if os.name != "nt":
        return None
    import win32job

    job = win32job.CreateJobObject(None, "")
    try:
        limits = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
        limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, limits)
        # Popen's original process handle has the permissions required for assignment.
        win32job.AssignProcessToJobObject(job, int(process._handle))
        return job
    except BaseException:
        job.Close()
        raise



def use_vram_saver(mode: str, gpu: GpuDevice | None) -> bool:
    return gpu is not None and (mode == "saver" or (mode == "auto" and gpu.dedicated_gib <= 6.25))


def _engine_env(backend: str, gpu: GpuDevice | None, saver: bool) -> dict[str, str] | None:
    if backend != "vulkan" or saver or gpu is None or "nvidia" not in gpu.name.lower():
        return None
    # NVIDIA Vulkan can place weights in slow shared memory despite available VRAM.
    env = os.environ.copy()
    env.setdefault("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", "1")
    return env


def memory_runtime_args(saver: bool, gpu: GpuDevice | None) -> list[str]:
    args = ["--ctx-size", "2048" if saver else "4096"]
    if gpu is not None:
        # Auto fitting can keep some model layers in system RAM.
        args += ["--device", gpu.id, "--n-gpu-layers", "auto", "--fit", "on",
                 "--fit-target", "1024" if saver else "1536"]
    else:
        args += ["--n-gpu-layers", "0"]
    return args


class EmbeddedEngine:
    """Own one authenticated llama.cpp server on an ephemeral loopback port."""

    def __init__(self, model_selection: str = "qwen", compute: str = "auto", memory_mode: str = "auto") -> None:
        self._model_selection = model_selection
        self._compute = compute
        self._memory_mode = memory_mode
        self.vram_saver = False
        self.active_backend = ""
        self._process: subprocess.Popen | None = None
        self._process_job = None
        self._output = None
        self._url = ""
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._closed = threading.Event()
        self._key = secrets.token_hex(24)
        self._headers = {"Authorization": f"Bearer {self._key}"}

    def _start(self, cancelled: Callable[[], bool] | None = None) -> None:
        def interrupted() -> bool:
            return self._closed.is_set() or (cancelled is not None and cancelled())

        # Do not allow concurrent warm-up and translation requests to spawn two servers.
        with self._start_lock:
            if interrupted():
                diag.event("health.cancelled")
                raise RuntimeError("내장 번역 엔진이 중지되었습니다.")
            if self._process is not None and self._process.poll() is None:
                diag.event("embedded.reuse", pid=self._process.pid)
                return
            with diag.ensure_attempt():
                diag.event("embedded.start")
                self._stop_process()
                if not model_available(self._model_selection):
                    raise RuntimeError("내장 번역 모델을 먼저 다운로드하세요.")
                candidates = list(translation_gpu_candidates()) if self._compute != "cpu" else []
                if self._compute == "gpu" and not candidates:
                    raise RuntimeError("No compatible ROCm or Vulkan GPU found.")
                if self._compute != "gpu":
                    candidates.append(None)
                for index, gpu in enumerate(candidates):
                    backend = "cpu" if gpu is None else ("rocm" if gpu.id.startswith(("ROCm", "HIP")) else "vulkan")
                    if index and gpu is None:
                        diag.event("cpu.fallback")
                    diag.event("candidate.begin", index=index, backend=backend)
                    try:
                        if cancelled is None:
                            self._start_process(gpu)
                        else:
                            self._start_process(gpu, cancelled=interrupted)
                        return
                    except (OSError, RuntimeError) as exc:
                        diag.event("candidate.failed", index=index, backend=backend)
                        diag.exception("candidate", exc)
                        if index == len(candidates) - 1 or interrupted():
                            raise
                        self._stop_process()

    def _start_process(self, gpu: GpuDevice | None, *, cancelled: Callable[[], bool] | None = None) -> None:
        interrupted = cancelled or self._closed.is_set
        with self._lock:
            if interrupted():
                raise RuntimeError("내장 번역 엔진이 중지되었습니다.")
            binary = (ROCM_BINARY if gpu.id.startswith(("ROCm", "HIP")) else VULKAN_BINARY) if gpu else ENGINE_DIR / "llama-server.exe"
            if not binary.is_file():
                raise RuntimeError("내장 번역 엔진 파일을 찾을 수 없습니다.")
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            self._url = f"http://127.0.0.1:{port}"
            self.vram_saver = use_vram_saver(self._memory_mode, gpu)
            device_args = memory_runtime_args(self.vram_saver, gpu)
            backend = "cpu" if gpu is None else ("rocm" if binary == ROCM_BINARY else "vulkan")
            try:
                diag.event("spawn.begin", backend=backend, saver=self.vram_saver)
                self._process = subprocess.Popen(
                    [
                        str(binary), "--model", str(model_path(self._model_selection)), "--host", "127.0.0.1",
                        "--port", str(port), "--api-key", self._key,
                        "--parallel", "1", "--threads", str(min(6, os.cpu_count() or 1)),
                        "--reasoning", "off", "--no-webui", "--verbosity", "4", *device_args,
                    ],
                    cwd=binary.parent,
                    env=_engine_env(backend, gpu, self.vram_saver),
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception:
                diag.event("spawn.failed", backend=backend)
                raise
            process = self._process
            diag.event("spawn.ok", pid=process.pid, backend=backend, saver=self.vram_saver)
            try:
                self._output = ServerOutput(process)
                self._process_job = _attach_kill_on_close_job(process)
                diag.event("job.ok", pid=process.pid)
            except Exception as exc:
                stage = "job" if self._output is not None else "reader"
                diag.event("job.failed" if stage == "job" else "reader.failed", pid=process.pid)
                diag.exception(stage, exc)
                diag.event("stop.begin", pid=process.pid)
                try:
                    process.terminate()
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                finally:
                    self._process = None
                    self._finish_output(process)
                raise
        try:
            with httpx.Client(trust_env=False, verify=False, timeout=1) as client:
                deadline = time.monotonic() + 75
                while time.monotonic() < deadline and not interrupted():
                    if process.poll() is not None:
                        diag.event("health.early_exit", pid=process.pid, return_code=process.returncode)
                        label = gpu.name if gpu else "CPU"
                        raise RuntimeError(f"{label} 번역 엔진 시작 실패 ({process.returncode}).")
                    if not _verify_listener(process, port, allow_pending=True):
                        self._closed.wait(0.2)
                        continue
                    try:
                        response = client.get(f"{self._url}/health")
                        if response.is_success and not interrupted():
                            _verify_listener(process, port)
                            self.active_backend = ("ROCm · " + gpu.name if gpu.id.startswith(("ROCm", "HIP")) else gpu.name) if gpu else "CPU"
                            diag.event("health.ready", pid=process.pid)
                            return
                    except httpx.RequestError:
                        pass
                    if not interrupted():
                        self._closed.wait(0.2)
            diag.event("health.cancelled" if interrupted() else "health.timeout", pid=process.pid)
            raise RuntimeError("내장 번역 엔진 준비가 끝나지 않았습니다.")
        except Exception:
            self._stop_process()
            raise

    def prepare(self, *, cancelled: Callable[[], bool] | None = None) -> None:
        """Load the model and wait for the health endpoint to report readiness."""
        diag.event("embedded.prepare")
        self._start(cancelled)

    def chat(self, messages: list[dict], *, json_result: bool,
             cancelled: Callable[[], bool] = lambda: False) -> str:
        def interrupted():
            return self._closed.is_set() or cancelled()

        async def send():
            process, url = self._process, self._url
            _verify_listener(process, int(url.rsplit(":", 1)[1]))
            if interrupted():
                return None
            return await timed_request(
                f"{url}/v1/chat/completions", timeout=90, options={"trust_env": False, "verify": False},
                json=body, headers=self._headers,
            )

        try:
            # A screen change invalidates this request, but the next one needs the model.
            self._start()
            if interrupted():
                return ""
            body = {"messages": messages, "stream": False, "temperature": 0.2, "max_tokens": 1024 if json_result else 256}
            if json_result:
                body["response_format"] = {"type": "json_object"}
            response = asyncio.run(cancellable(send, interrupted))
            if response is None:
                return ""
            response.raise_for_status()
            return response.json()["choices"][0]["message"].get("content") or ""
        except Exception:
            if interrupted():
                return ""
            raise

    def request_stop(self) -> None:
        self._closed.set()

    def close(self) -> None:
        self.request_stop()
        self._stop_process()

    def _finish_output(self, process):
        output, self._output = self._output, None
        if output is not None:
            output.finish()
        elif process.stdout is not None:
            process.stdout.close()
        diag.event("child.exit", pid=process.pid, return_code=process.returncode)

    def _stop_process(self) -> None:
        with self._lock:
            process, self._process = self._process, None
            job, self._process_job = self._process_job, None
            try:
                if process is None:
                    return
                rc = process.poll()
                if rc is not None:
                    diag.event("child.unexpected_exit", pid=process.pid, return_code=rc)
                else:
                    diag.event("stop.begin", pid=process.pid)
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            finally:
                try:
                    if job is not None:
                        job.Close()
                finally:
                    if process is not None:
                        self._finish_output(process)
