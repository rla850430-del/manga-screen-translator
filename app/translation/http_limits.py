"""Shared cancellation and response limits for translation HTTP clients."""
import asyncio
import zlib
from contextlib import suppress

import httpx

BODY_LIMIT = 2 * 1024 * 1024


async def cancellable(start, cancelled):
    if cancelled():
        return None
    task = asyncio.create_task(start())
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=0.05)
            if cancelled():
                return None
        return await task
    finally:
        if not task.done():
            task.cancel()
        # A network failure can race with shutdown.
        with suppress(asyncio.CancelledError, Exception):
            await task


async def bounded_request(client, method, url, *, limit=BODY_LIMIT, **kwargs):
    headers = {**kwargs.pop("headers", {}), "Accept-Encoding": "gzip, identity"}
    async with client.stream(method, url, headers=headers, **kwargs) as response:
        if response.is_stream_consumed:  # Buffered transports already decoded the body.
            if len(response.content) > limit:
                raise httpx.DecodingError("서버 응답을 확인하세요.")
            return response
        encoding = response.headers.get("content-encoding", "").lower().strip() or "identity"
        if encoding not in ("gzip", "identity"):
            raise httpx.DecodingError("서버 응답을 확인하세요.")
        decoder = zlib.decompressobj(31) if encoding == "gzip" else None
        data = bytearray()
        async for chunk in response.aiter_raw():
            if decoder:
                # Bound allocation during inflation, before appending the decoded bytes.
                try:
                    chunk = decoder.decompress(chunk, limit - len(data) + 1)
                except zlib.error:
                    raise httpx.DecodingError("서버 응답을 확인하세요.") from None
                if decoder.unused_data:
                    raise httpx.DecodingError("서버 응답을 확인하세요.")
            if len(data) + len(chunk) > limit:
                raise httpx.DecodingError("서버 응답을 확인하세요.")
            data.extend(chunk)
            await asyncio.sleep(0)
        if decoder and not decoder.eof:
            raise httpx.DecodingError("서버 응답을 확인하세요.")
        return httpx.Response(response.status_code, content=bytes(data), request=response.request,
                              headers={"content-type": response.headers.get("content-type", "application/json")})


async def timed_request(url, *, timeout, options, idle=None, method="POST", **kwargs):
    try:
        async with asyncio.timeout(timeout):
            async with httpx.AsyncClient(timeout=idle or timeout, **options) as client:
                return await bounded_request(client, method, url, **kwargs)
    except TimeoutError:
        raise httpx.ReadTimeout("서버 응답을 확인하세요.") from None
