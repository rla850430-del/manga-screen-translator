"""Verified, on-demand data assets for the newer OCR engines."""
from __future__ import annotations

import hashlib
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Callable

from app.config import CONFIG_PATH
from app.embedded_engine import download_verified_model_file

OCR_MODEL_DIR = CONFIG_PATH.parent / "ocr-models"
HAYAI_REVISION = "90fc61482c33858ee9ea227cd797f6fdff33345c"
HAYAI_BASE_URL = f"https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova/resolve/{HAYAI_REVISION}"
PPOCR_BASE_URL = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6"
HAYAI_ONNX_REVISION = "22f62c732573c18a5d8cc4c19fd6caab8e93178b"
HAYAI_ONNX_BASE_URL = f"https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova-onnx/resolve/{HAYAI_ONNX_REVISION}"
# Original ONNX files are verified before patching; derived graphs are also verified.
HAYAI_ONNX_FILES = {
    "hayai_prefill_fp16.onnx": (303632441, "ae5336c2a02d4d3642ae5627c8baa887eeb6df90d41d0001e7cc85bbf574ca54"),
    "hayai_decode_fp16.onnx": (124728101, "3db27feda91ff581682e7ee2b8244c1d810c818c6d8f8f142e7ac7b519919662"),
    "hayai_onnx_config.json": (193, "f864080a1a5e77fc904165ec8891b13200007c0b674b6d97e2c3937c3400d600"),
    "pos_embedding.npy": (786560, "1f17badc2e3b79ce56ba095ea1b9b3cd1ed4edbeaffd03f9c230a5b4d803394f"),
    "tokenizer.json": (1247253, "f8a0a909c628a684fe463094614e236a8b1d3609e7770f77e7beafaf1056bf13"),
}
HAYAI_DML_PATCHES = {
    "hayai_prefill_fp16.onnx": (134, "f9b32992d69c90da15adf71c5320fef71cb685cc4b6e99370f5543fcd6cf6d8a"),
    "hayai_decode_fp16.onnx": (108, "804889d1a76b55a9ed26f14a5ca4115358988fff1c12cfe616227d7c10a85c38"),
}
# DirectML fp16 decoding repeated text on many boxes, so DirectML runs the patched graphs
# widened to fp32 (same weights, fp32 arithmetic). Bump the version when the derivation changes.
HAYAI_DML_VERSION = "fp32-v1"
HAYAI_DML_LEGACY_FOLDERS = ("hayai-directml-fp16",)
HAYAI_DML_FP32 = {
    "hayai_prefill_fp16.onnx": ("hayai_prefill.onnx", 605565999,
                                "15b13095a3438b057808dcbafef1f6f5f55c7e2be52706a4bd36ea75751cccdf"),
    "hayai_decode_fp16.onnx": ("hayai_decode.onnx", 248759115,
                               "e5ed984db7ce3fd650e0df0ee9443b3d9c8030b0826bfb5c1456f21b7a6fe198"),
}
HAYAI_FILES = {
    "config.json": (540, "e5cf0e59b888ef29155edb40b28f42184b1e22523fca3b38ba62261e743cb91b"),
    "model.safetensors": (633564960, "3d8c1971cfb7d2e6d8070041389673ceefed5dc597c9cefbc13be54f837f53cf"),
    "tokenizer.json": (1247253, "f8a0a909c628a684fe463094614e236a8b1d3609e7770f77e7beafaf1056bf13"),
    "tokenizer_config.json": (244, "6fb6c69afaedf1275872d3e62e276fd4467bd00da7a84cbbb5566a2cd28f58f6"),
    "preprocessor_config.json": (312, "bd64b7f81adb30a4d6ab4a24cda78ddad3eced0c1dfa6c58d87ed10dd069de95"),
    "processor_config.json": (118, "0da16f576f41bc6ab34f456d2cc2a9ef89b9076d68b9e86b612bfb94da5478cb"),
}
ASSETS = {
    "hayai-supernova": {
        name: {"url": f"{HAYAI_BASE_URL}/{name}", "bytes": size, "sha256": digest}
        for name, (size, digest) in HAYAI_FILES.items()
    },
    "pp-v6-medium": {
        "PP-OCRv6_det_medium.onnx": {
            "url": f"{PPOCR_BASE_URL}/det/PP-OCRv6_det_medium.onnx",
            "bytes": 62119454,
            "sha256": "92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2",
        },
        "PP-OCRv6_rec_medium.onnx": {
            "url": f"{PPOCR_BASE_URL}/rec/PP-OCRv6_rec_medium.onnx",
            "bytes": 76629984,
            "sha256": "eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b",
        },
    },
}


class OCRPreparationCancelled(RuntimeError):
    pass


@lru_cache(maxsize=32)
def _verified(path: Path, size: int, modified_ns: int, digest: str) -> bool:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def _ready(path: Path, metadata: dict) -> bool:
    try:
        stat = path.stat()
        return stat.st_size == metadata["bytes"] and _verified(path, stat.st_size, stat.st_mtime_ns, metadata["sha256"])
    except OSError:
        return False


def ensure_ocr_assets(
    bundle: str, progress: Callable[[int], None] = lambda percent: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> Path:
    folder = OCR_MODEL_DIR / bundle
    files = ASSETS[bundle]
    if cancelled():
        raise OCRPreparationCancelled()
    pending = [(name, metadata) for name, metadata in files.items() if not _ready(folder / name, metadata)]
    total = sum(metadata["bytes"] for _, metadata in pending)
    completed = 0
    for name, metadata in pending:
        if cancelled():
            raise OCRPreparationCancelled()
        size = metadata["bytes"]
        download_verified_model_file(
            metadata, folder / name,
            lambda value: progress((completed * 100 + size * value) // max(1, total)),
            cancelled,
        )
        if cancelled():
            raise OCRPreparationCancelled()
        if not _ready(folder / name, metadata):
            raise RuntimeError(f"OCR asset integrity check failed: {name}")
        completed += size
    return folder


def _patch_hayai_directml(model, expected_changes: int) -> None:
    """Work around DirectML Reshape(allowzero=1, shape contains -1).

    A shape containing -1 may not contain a literal zero according to ONNX,
    so changing allowzero to 0 preserves the valid inference semantics.
    Only shapes with an explicit -1 initializer are touched.
    """
    import onnx
    from onnx import numpy_helper

    initializers = {
        value.name: numpy_helper.to_array(value)
        for value in model.graph.initializer
        if value.data_type in (onnx.TensorProto.INT64, onnx.TensorProto.INT32)
    }
    producers = {output: node for node in model.graph.node for output in node.output}

    @lru_cache(maxsize=None)
    def contains_minus_one(name: str) -> bool:
        if name in initializers:
            return bool((initializers[name] == -1).any())
        node = producers.get(name)
        return bool(node and node.op_type in ("Concat", "Unsqueeze", "Squeeze", "Cast", "Identity")
                    and any(contains_minus_one(value) for value in node.input))

    changed = 0
    for node in model.graph.node:
        if node.op_type == "Reshape" and contains_minus_one(node.input[1]):
            for attribute in node.attribute:
                if attribute.name == "allowzero" and attribute.i == 1:
                    attribute.i = 0
                    changed += 1
    if changed != expected_changes:
        raise RuntimeError(f"Unexpected Hayai ONNX graph: {changed} reshape changes")


def _widen_hayai_fp32(graph) -> None:
    """Turn every fp16 weight, type and Cast in the graph (and subgraphs) into fp32."""
    import numpy as np
    import onnx
    from onnx import TensorProto, numpy_helper

    def widen_tensor(tensor):
        if tensor.data_type == TensorProto.FLOAT16:
            tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float32), tensor.name))

    for tensor in graph.initializer:
        widen_tensor(tensor)
    for value in [*graph.input, *graph.output, *graph.value_info]:
        if value.type.HasField("tensor_type") and value.type.tensor_type.elem_type == TensorProto.FLOAT16:
            value.type.tensor_type.elem_type = TensorProto.FLOAT
    for node in graph.node:
        for attribute in node.attribute:
            if node.op_type == "Cast" and attribute.name == "to" and attribute.i == TensorProto.FLOAT16:
                attribute.i = TensorProto.FLOAT
            if attribute.type == onnx.AttributeProto.TENSOR:
                widen_tensor(attribute.t)
            if attribute.type == onnx.AttributeProto.GRAPH:
                _widen_hayai_fp32(attribute.g)
            for subgraph in attribute.graphs:
                _widen_hayai_fp32(subgraph)


def ensure_hayai_directml_assets(progress=lambda percent: None, cancelled=lambda: False) -> Path:
    """Prepare the versioned fp32 DirectML graphs from pinned upstream data.

    An earlier fp16 cache is reused when it verifies, so existing installs convert without
    downloading the large graphs again. It is kept, because an older app version may share
    the settings folder. Each finished file stays, so a retry continues with the rest.
    """
    folder = OCR_MODEL_DIR / f"hayai-directml-{HAYAI_DML_VERSION}"
    legacy = [OCR_MODEL_DIR / name for name in HAYAI_DML_LEGACY_FOLDERS]
    folder.mkdir(parents=True, exist_ok=True)
    pending = []
    for name, (size, digest) in HAYAI_ONNX_FILES.items():
        if cancelled():
            raise OCRPreparationCancelled()
        derived = HAYAI_DML_FP32.get(name)
        target = derived[0] if derived else name
        final = {"bytes": derived[1], "sha256": derived[2]} if derived else {"bytes": size, "sha256": digest}
        if not _ready(folder / target, final):
            original = {"url": f"{HAYAI_ONNX_BASE_URL}/{name}", "bytes": size, "sha256": digest}
            pending.append((name, target, original, final))
    total = sum(original["bytes"] for _, _, original, _ in pending)
    completed = 0
    for name, target, original, final in pending:
        if cancelled():
            raise OCRPreparationCancelled()
        size = original["bytes"]
        # 100% is sent only after the last file is in place; patching and conversion follow a download.
        report = lambda value: progress(min(99, (completed * 100 + size * value) // max(1, total)))
        patched = HAYAI_DML_PATCHES.get(name)
        previous = {"bytes": size, "sha256": patched[1] if patched else original["sha256"]}
        cached = next((old / name for old in legacy if _ready(old / name, previous)), None)
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            result = Path(temp) / "result"
            if name in HAYAI_DML_FP32:
                import onnx

                if cached is not None:
                    model = onnx.load(str(cached), load_external_data=False)
                else:
                    downloaded = Path(temp) / "upstream.onnx"
                    download_verified_model_file(original, downloaded, report, cancelled)
                    if cancelled():
                        raise OCRPreparationCancelled()
                    model = onnx.load(str(downloaded), load_external_data=False)
                    _patch_hayai_directml(model, patched[0])
                    downloaded.unlink()
                if cancelled():
                    raise OCRPreparationCancelled()
                _widen_hayai_fp32(model.graph)
                if cancelled():
                    raise OCRPreparationCancelled()
                onnx.save(model, str(result))
                del model
            elif cached is not None:
                shutil.copyfile(cached, result)
            else:
                download_verified_model_file(original, result, report, cancelled)
            if cancelled():
                raise OCRPreparationCancelled()
            if not _ready(result, final):
                raise RuntimeError(f"Hayai DirectML asset integrity check failed: {target}")
            result.replace(folder / target)
        completed += size
        progress(min(99, completed * 100 // max(1, total)))
    if cancelled():
        raise OCRPreparationCancelled()
    progress(100)
    return folder
