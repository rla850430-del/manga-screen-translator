def compact_translation_batches(texts: list[str], max_chars: int = 400, max_blocks: int = 4):
    """Keep page batches small enough for the compact context, preserving order."""
    batch = []
    count = 0
    for text in texts:
        if batch and (len(batch) >= max_blocks or count + len(text) > max_chars):
            yield batch
            batch, count = [], 0
        batch.append(text)
        count += len(text)
    if batch:
        yield batch
