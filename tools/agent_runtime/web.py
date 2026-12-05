"""Loopback-only Arabic agent workbench over the existing durable runtime.

The fragment token is an application session capability. It is not a model
API key, never enters query strings, and is never written to HTTP access logs.
This local UI adds no new NABT acceptance boundary or OS execution sandbox.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import base64
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import threading
from urllib.parse import parse_qs, urlsplit

from tools.evidence_lifecycle_v1 import strict_loads


MAX_BODY = 1_048_576
MAX_QUEUED_TASKS = 8
TOKEN_HEADER = "X-A116-Token"
HTML_PATH = Path(__file__).with_name("web.html")


class WebRequestError(ValueError):
    def __init__(self, status, code):
        self.status = status
        self.code = code
        super().__init__(code)


class AgentHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, runtime, port):
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError("INVALID_LOOPBACK_PORT")
        self.runtime = runtime
        self.token = secrets.token_urlsafe(32)
        self._html = HTML_PATH.read_bytes()
        scripts = re.findall(rb"<script>(.*?)</script>", self._html, flags=re.S)
        if len(scripts) != 1:
            raise ValueError("Expected one installed workbench script")
        script_hash = base64.b64encode(sha256(scripts[0]).digest()).decode("ascii")
        self.csp = ("default-src 'none'; script-src 'sha256-" + script_hash + "'; "
                    "style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; "
                    "base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        self._job_lock = threading.RLock()
        self._jobs = {}
        self._recent_errors = {}
        self._slots = threading.BoundedSemaphore(MAX_QUEUED_TASKS)
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="nabt-web-task")
        self._closing = False
        try:
            super().__init__(("127.0.0.1", port), AgentHandler)
        except BaseException:
            self._executor.shutdown(wait=False, cancel_futures=True)
            raise
        self.origin = "http://127.0.0.1:" + str(self.server_address[1])
        self.url = self.origin + "/#token=" + self.token

    def jobs(self):
        with self._job_lock:
            return {"active": [{"task_id": task_id, "status": "RUNNING" if future.running() else "QUEUED"}
                               for task_id, future in self._jobs.items() if not future.done()],
                    "recent_errors": dict(self._recent_errors), "max_workers": 2}

    def enqueue(self, task_id, *, retry_deferred=False):
        with self._job_lock:
            if self._closing:
                raise WebRequestError(503, "SERVER_STOPPING")
            previous = self._jobs.get(task_id)
            if previous is not None and not previous.done():
                return False
            if not self._slots.acquire(blocking=False):
                raise WebRequestError(503, "TASK_QUEUE_FULL")
            try:
                future = self._executor.submit(self.runtime.run, task_id, retry_deferred=retry_deferred)
                self._jobs[task_id] = future
                future.add_done_callback(lambda completed: self._job_done(task_id, completed))
            except BaseException:
                self._slots.release()
                raise
            return True

    def _job_done(self, task_id, future):
        try:
            if not future.cancelled():
                error = future.exception()
                if error is not None:
                    # Record type only; exceptions may contain request material.
                    reason = type(error).__name__
                    with self._job_lock:
                        self._recent_errors[task_id] = reason
                        while len(self._recent_errors) > 20:
                            self._recent_errors.pop(next(iter(self._recent_errors)))
                    try:
                        self.runtime.tasks.event(task_id, "WEB_RUN_ERROR", {"error_type": reason})
                    except Exception:
                        pass
        finally:
            with self._job_lock:
                if self._jobs.get(task_id) is future:
                    self._jobs.pop(task_id, None)
            self._slots.release()

    def server_close(self):
        with self._job_lock:
            if self._closing:
                return
            self._closing = True
            pending = list(self._jobs.items())
        for task_id, future in pending:
            if not future.done():
                try:
                    self.runtime.tasks.cancel(task_id)
                except Exception:
                    pass
                future.cancel()
        super().server_close()
        self._executor.shutdown(wait=True, cancel_futures=True)


class AgentHandler(BaseHTTPRequestHandler):
    server_version = "NABTLocal/1"
    sys_version = ""

    def log_message(self, *args):
        # Headers, source text, task parameters and session tokens stay out of logs.
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def _check_boundary(self, *, authenticate):
        if self.headers.get_all("Host", []) != [urlsplit(self.server.origin).netloc]:
            raise WebRequestError(403, "HOST_NOT_ALLOWED")
        origins = self.headers.get_all("Origin", [])
        if origins and origins != [self.server.origin]:
            raise WebRequestError(403, "ORIGIN_NOT_ALLOWED")
        if authenticate:
            tokens = self.headers.get_all(TOKEN_HEADER, [])
            if len(tokens) != 1:
                raise WebRequestError(401, "SESSION_TOKEN_REQUIRED")
            try:
                valid = hmac.compare_digest(tokens[0].encode("ascii"), self.server.token.encode("ascii"))
            except UnicodeError:
                valid = False
            if not valid:
                raise WebRequestError(401, "SESSION_TOKEN_INVALID")

    def _send(self, status, body, *, content_type="application/json; charset=utf-8", download=None):
        raw = body if type(body) is bytes else json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", self.server.csp)
        if download is not None:
            self.send_header("Content-Disposition", 'attachment; filename="' + download + '"')
        self.end_headers()
        try:
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _target(self):
        if len(self.path) > 2048:
            raise WebRequestError(414, "URL_TOO_LONG")
        parsed = urlsplit(self.path)
        if parsed.scheme or parsed.netloc or parsed.fragment:
            raise WebRequestError(400, "INVALID_REQUEST_TARGET")
        return parsed.path, parse_qs(parsed.query, keep_blank_values=True, max_num_fields=8)

    @staticmethod
    def _task_id(value):
        if type(value) is not str or re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value) is None:
            raise WebRequestError(400, "INVALID_TASK_ID")
        return value

    def _json_body(self):
        if self.headers.get("Transfer-Encoding") is not None:
            raise WebRequestError(400, "TRANSFER_ENCODING_UNSUPPORTED")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or re.fullmatch(r"[0-9]+", lengths[0]) is None:
            raise WebRequestError(411, "CONTENT_LENGTH_REQUIRED")
        length = int(lengths[0])
        if not 0 < length <= MAX_BODY:
            raise WebRequestError(413, "REQUEST_BYTE_LIMIT")
        if self.headers.get_content_type() != "application/json":
            raise WebRequestError(415, "JSON_CONTENT_TYPE_REQUIRED")
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise WebRequestError(400, "INCOMPLETE_JSON_BODY")
        try:
            value = strict_loads(raw, maximum_bytes=MAX_BODY)
        except (TypeError, ValueError, UnicodeError, RecursionError) as error:
            raise WebRequestError(400, "INVALID_JSON_BODY") from error
        if type(value) is not dict:
            raise WebRequestError(400, "JSON_OBJECT_REQUIRED")
        return value

    def _error(self, error, *, task_id=None):
        if isinstance(error, WebRequestError):
            status, code = error.status, error.code
        elif isinstance(error, KeyError):
            status, code = 404, "TASK_OR_SOURCE_NOT_FOUND"
        elif isinstance(error, ValueError):
            status, code = 422, "INVALID_TASK_REQUEST"
        else:
            status, code = 500, "LOCAL_OPERATION_FAILED"
        body = {"ok": False, "error": code}
        if task_id:
            body["task_id"] = task_id
        if status == 422:
            body["detail"] = str(error)[:240]
        self._send(status, body)

    def do_GET(self):
        try:
            path, query = self._target()
            self._check_boundary(authenticate=path.startswith("/api/"))
            if path in ("/", "/index.html") and not query:
                self._send(200, self.server._html, content_type="text/html; charset=utf-8")
                return
            if path == "/api/status" and not query:
                self._send(200, {"ok": True, "operations": self.server.runtime.policy["allowed_operations"],
                                 "history": self.server.runtime.tasks.history(limit=50), "jobs": self.server.jobs(),
                                 "scope": "LOCAL_DURABLE_WORKFLOW_WITH_ORIGINAL_OWNER_RANKS"})
                return
            if path in ("/api/task", "/api/report"):
                if set(query) != {"id"} or len(query["id"]) != 1:
                    raise WebRequestError(400, "EXACT_TASK_ID_REQUIRED")
                task_id = self._task_id(query["id"][0])
                snapshot = self.server.runtime.snapshot(task_id)
                if path == "/api/report":
                    self._send(200, snapshot, download="nabt-" + task_id + ".json")
                else:
                    self._send(200, {"ok": True, "task": snapshot, "jobs": self.server.jobs()})
                return
            raise WebRequestError(404, "ROUTE_NOT_FOUND")
        except Exception as error:
            self._error(error)

    def do_POST(self):
        task_id = None
        try:
            self._check_boundary(authenticate=True)
            path, query = self._target()
            if query:
                raise WebRequestError(400, "QUERY_NOT_ALLOWED")
            body = self._json_body()
            runtime = self.server.runtime
            if path == "/api/task":
                common = {"goal", "text", "mode"}
                expected = common | ({"operation", "arguments"} if body.get("mode") == "operation" else set())
                if (set(body) != expected or body.get("mode") not in ("research", "operation")
                        or type(body.get("goal")) is not str or not body["goal"].strip()
                        or len(body["goal"].encode("utf-8")) > 16384 or type(body.get("text")) is not str):
                    raise WebRequestError(400, "INVALID_TASK_FIELDS")
                if body["mode"] == "research" and not body["text"].strip():
                    raise WebRequestError(400, "RESEARCH_SOURCE_REQUIRED")
                if body["mode"] == "operation":
                    if (type(body["operation"]) is not str or body["operation"] not in runtime.policy["allowed_operations"]
                            or type(body["arguments"]) is not dict):
                        raise WebRequestError(400, "OPERATION_OUTSIDE_HOST_SCOPE")
                refs = []
                if body["text"]:
                    document = runtime.documents.add(body["text"], title="مصدر مهمة محلية",
                                                     metadata={"acquisition": "LOCAL_WORKBENCH_TEXT"})
                    refs.append(document["reference"])
                task = runtime.create(body["goal"], source_refs=refs)
                task_id = task["id"]
                if body["mode"] == "research":
                    runtime.plan_research(task_id, question=body["goal"])
                else:
                    runtime.plan_operation(task_id, body["operation"], body["arguments"])
                queued = self.server.enqueue(task_id)
                self._send(202, {"ok": True, "task_id": task_id, "queued": queued})
                return
            if path in ("/api/resume", "/api/cancel"):
                if set(body) != {"task_id"}:
                    raise WebRequestError(400, "EXACT_TASK_ID_REQUIRED")
                task_id = self._task_id(body["task_id"])
                snapshot = runtime.snapshot(task_id)
                if path == "/api/cancel":
                    snapshot = runtime.tasks.cancel(task_id)
                    self._send(200, {"ok": True, "task": snapshot})
                else:
                    if snapshot["status"] in ("DRAFT", "CANCELLED", "CANCEL_REQUESTED"):
                        raise WebRequestError(409, "TASK_NOT_RUNNABLE")
                    queued = self.server.enqueue(task_id, retry_deferred=True)
                    self._send(202, {"ok": True, "task_id": task_id, "queued": queued})
                return
            raise WebRequestError(404, "ROUTE_NOT_FOUND")
        except Exception as error:
            self._error(error, task_id=task_id)

    def do_OPTIONS(self):
        # No cross-origin preflight or wildcard CORS grant.
        self._send(405, {"ok": False, "error": "METHOD_NOT_ALLOWED"})


def make_server(runtime, port=8766):
    return AgentHTTPServer(runtime, port)


def serve(runtime, port=8766):
    server = make_server(runtime, port)
    print("واجهة وكلاء NABT المحلية — افتح رابط هذه الجلسة على الجهاز نفسه:", flush=True)
    print(server.url, flush=True)
    print("تُحفظ المهام والمصادر في قاعدة البيانات. أبقِ الطرفية مفتوحة أثناء التشغيل. للإيقاف Ctrl+C.", flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
