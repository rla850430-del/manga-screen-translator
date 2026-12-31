"""Cancellable raw downloads with one size and digest across all parts."""
import asyncio
import hashlib
import ssl

import httpx
import truststore

from app.translation.http_limits import cancellable


def download_verified(urls, output, expected_size, expected_hash, progress, cancelled, *,
                      size_error, integrity_error, progress_limit=100) -> bool:
    """Write verified parts in order. Return False on cancellation."""
    digest = hashlib.sha256()
    received = 0
    percent = -1

    async def read_part(client, url):
        nonlocal received, percent
        request = client.build_request("GET", url)
        # Follow redirects explicitly so HTTPX never buffers a redirect body.
        for _ in range(client.max_redirects + 1):
            response = await client.send(request, stream=True)
            try:
                if response.next_request is not None:
                    if request.url.scheme == "https" and response.next_request.url.scheme != "https":
                        raise integrity_error
                    request = response.next_request
                    continue
                response.raise_for_status()
                if response.headers.get("Content-Encoding", "identity").strip().lower() not in ("", "identity"):
                    raise integrity_error
                async for chunk in response.aiter_raw():
                    received += len(chunk)
                    if received > expected_size:
                        raise size_error
                    digest.update(chunk)
                    output.write(chunk)
                    value = min(progress_limit, received * 100 // expected_size)
                    if value != percent:
                        percent = value
                        progress(value)
                    await asyncio.sleep(0)
                return
            finally:
                await response.aclose()
        raise integrity_error

    async def download():
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(30), verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
            headers={"Accept-Encoding": "identity"},
        ) as client:
            for url in urls:
                await read_part(client, url)
        return True

    try:
        if not asyncio.run(cancellable(download, cancelled)):
            return False
    except Exception as exc:
        if not str(exc).strip():
            # Preserve the HTTPX subtype and its request metadata.
            exc.args = ("서버 응답을 확인하세요." if isinstance(exc, httpx.TimeoutException)
                        else type(exc).__name__,)
        raise
    if received != expected_size or digest.hexdigest() != expected_hash:
        raise integrity_error
    return True
