"""Download the official M2M100 checkpoint and prepare a local INT8 model."""
from tempfile import TemporaryDirectory
from pathlib import Path

from ctranslate2.converters import TransformersConverter
from huggingface_hub import snapshot_download

from app.machine_translation import MODEL_DIR


def main() -> None:
    if (MODEL_DIR / "model.bin").is_file():
        print(f"Machine translation model is ready: {MODEL_DIR}")
        return
    tokenizer_files = ["sentencepiece.bpe.model", "vocab.json", "tokenizer_config.json", "special_tokens_map.json"]
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODEL_DIR.parent) as temporary:
        source = snapshot_download(
            "facebook/m2m100_418M",
            allow_patterns=["config.json", "pytorch_model.bin", *tokenizer_files],
            local_dir=Path(temporary) / "source",
        )
        output = Path(temporary) / "int8"
        converter = TransformersConverter(source, copy_files=tokenizer_files)
        converter.convert(str(output), quantization="int8")
        output.rename(MODEL_DIR)
    print(f"Machine translation model is ready: {MODEL_DIR}")


if __name__ == "__main__":
    main()
