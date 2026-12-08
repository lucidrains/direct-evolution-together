"""ASGI entrypoint for running Django HTTP views concurrently under Uvicorn.

Because all Django views are synchronous (WebSockets are served natively by Nim Mummy),
wrapping Django's WSGI application in a PEP-3333/ASGI-3 thread-pool adapter dispatches
concurrent requests across threads instead of Django ASGI's single-thread
``thread_sensitive=True`` lock, while avoiding Uvicorn's deprecated ``WSGIMiddleware``
pitfalls (unstripped ``Set-Cookie`` leading whitespace tripping ``h11`` into 502 Bad
Gateway, missing ``iterable.close()``, and unsupported ASGI ``lifespan``).
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import io
import os
import sys
from typing import Any, Callable, Iterable

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "direct_evolution_together.settings")

try:
    import torch

    if not torch.cuda.is_available():
        torch.set_num_threads(1)
except Exception:
    pass


def _build_wsgi_environ(scope: dict[str, Any], body: io.BytesIO) -> dict[str, Any]:
    script_name = scope.get("root_path", "").encode("utf-8").decode("latin-1")
    path_info = scope["path"].encode("utf-8").decode("latin-1")
    if script_name and path_info.startswith(script_name):
        path_info = path_info[len(script_name) :]

    server = scope.get("server") or ("127.0.0.1", 80)
    environ: dict[str, Any] = {
        "REQUEST_METHOD": scope["method"],
        "SCRIPT_NAME": script_name,
        "PATH_INFO": path_info,
        "QUERY_STRING": scope.get("query_string", b"").decode("ascii", errors="replace"),
        "SERVER_PROTOCOL": f"HTTP/{scope.get('http_version', '1.1')}",
        "SERVER_NAME": str(server[0]),
        "SERVER_PORT": str(server[1]),
        "wsgi.version": (1, 0),
        "wsgi.url_scheme": scope.get("scheme", "http"),
        "wsgi.input": body,
        "wsgi.errors": sys.stderr,
        "wsgi.multithread": True,
        "wsgi.multiprocess": True,
        "wsgi.run_once": False,
    }
    client = scope.get("client")
    if client is not None:
        environ["REMOTE_ADDR"] = str(client[0])
        if len(client) > 1:
            environ["REMOTE_PORT"] = str(client[1])

    for raw_name, raw_val in scope.get("headers") or ():
        name = raw_name.decode("latin-1").lower()
        val = raw_val.decode("latin-1")
        if name == "content-length":
            key = "CONTENT_LENGTH"
        elif name == "content-type":
            key = "CONTENT_TYPE"
        else:
            key = "HTTP_" + name.upper().replace("-", "_")
        if key in environ:
            sep = "; " if key == "HTTP_COOKIE" else ","
            environ[key] = f"{environ[key]}{sep}{val}"
        else:
            environ[key] = val

    body_len = body.getbuffer().nbytes
    if "CONTENT_LENGTH" not in environ and body_len > 0:
        environ["CONTENT_LENGTH"] = str(body_len)
    return environ


class _ThreadPoolWSGIAdapter:
    """Clean, PEP-3333 + ASGI-3 compliant WSGI bridge backed by a thread pool."""

    def __init__(self, wsgi_app: Callable[..., Iterable[bytes]], *, workers: int = 16) -> None:
        self.wsgi_app = wsgi_app
        self._workers = max(2, int(workers))
        self._executor: ThreadPoolExecutor | None = None

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self._workers,
                thread_name_prefix="det-wsgi",
            )
        return self._executor

    async def _handle_lifespan(self, receive: Any, send: Any) -> None:
        while True:
            message = await receive()
            mtype = message.get("type")
            if mtype == "lifespan.startup":
                self._get_executor()
                await send({"type": "lifespan.startup.complete"})
            elif mtype == "lifespan.shutdown":
                if self._executor is not None:
                    self._executor.shutdown(wait=False)
                    self._executor = None
                await send({"type": "lifespan.shutdown.complete"})
                return

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        stype = scope.get("type")
        if stype == "lifespan":
            await self._handle_lifespan(receive, send)
            return
        if stype != "http":
            return

        body_buf = io.BytesIO()
        while True:
            msg = await receive()
            mtype = msg.get("type")
            if mtype == "http.disconnect":
                return
            chunk = msg.get("body", b"")
            if chunk:
                body_buf.write(chunk)
            if not msg.get("more_body", False):
                break
        body_buf.seek(0)

        environ = _build_wsgi_environ(scope, body_buf)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def _push(event: dict[str, Any] | None) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, event)

        def _run_wsgi() -> None:
            start_event: dict[str, Any] | None = None
            headers_sent = False

            def _ensure_start_sent() -> None:
                nonlocal headers_sent
                if not headers_sent and start_event is not None:
                    headers_sent = True
                    _push(start_event)

            def start_response(
                status: str,
                response_headers: Iterable[tuple[str, str]],
                exc_info: Any = None,
            ) -> Callable[[bytes], None]:
                nonlocal start_event
                if exc_info is not None:
                    try:
                        if headers_sent:
                            raise exc_info[1].with_traceback(exc_info[2])
                    finally:
                        exc_info = None
                status_code = int(status.split(" ", 1)[0])
                # Strip OWS around header values (Django's SimpleCookie.output emits a
                # leading space on Set-Cookie which strict h11 rejects with LocalProtocolError).
                headers = [
                    (
                        str(name).strip().lower().encode("latin-1"),
                        str(value).strip().encode("latin-1"),
                    )
                    for name, value in response_headers
                ]
                start_event = {
                    "type": "http.response.start",
                    "status": status_code,
                    "headers": headers,
                }

                def write(data: bytes) -> None:
                    _ensure_start_sent()
                    if data:
                        _push({"type": "http.response.body", "body": bytes(data), "more_body": True})

                return write

            result: Iterable[bytes] | None = None
            try:
                result = self.wsgi_app(environ, start_response)
                for part in result:
                    _ensure_start_sent()
                    if part:
                        _push({"type": "http.response.body", "body": bytes(part), "more_body": True})
                _ensure_start_sent()
                _push({"type": "http.response.body", "body": b"", "more_body": False})
            finally:
                if result is not None:
                    close = getattr(result, "close", None)
                    if callable(close):
                        close()
                _push(None)

        worker_fut = loop.run_in_executor(self._get_executor(), _run_wsgi)
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                await send(event)
            await worker_fut
        except Exception:
            if not worker_fut.done():
                await asyncio.gather(worker_fut, return_exceptions=True)
            raise


from django.core.wsgi import get_wsgi_application

_ASGI_THREADS = max(2, int(os.environ.get("DET_WSGI_THREADS", "16") or "16"))
application = _ThreadPoolWSGIAdapter(get_wsgi_application(), workers=_ASGI_THREADS)
