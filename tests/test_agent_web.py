"""Real loopback HTTP boundaries with a deliberately non-semantic mock runtime."""
from copy import deepcopy
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest

from tools.agent_runtime.documents import DocumentStore
from tools.agent_runtime.web import MAX_BODY, TOKEN_HEADER, make_server


class MockTasks:
    def __init__(self):
        self.lock = threading.RLock()
        self.rows = {}

    def history(self, limit=50):
        with self.lock:
            return [{key: row[key] for key in ("id", "goal", "status", "version")}
                    for row in list(self.rows.values())[-limit:]]

    def cancel(self, task_id):
        with self.lock:
            self.rows[task_id]["status"] = "CANCELLED"
            return deepcopy(self.rows[task_id])

    def event(self, task_id, kind, data):
        with self.lock:
            self.rows[task_id]["events"].append({"kind": kind, "data": deepcopy(data)})


class MockRuntime:
    def __init__(self, path):
        self.policy = {"allowed_operations": ["grammar.search", "text.read"]}
        self.tasks = MockTasks()
        self.documents = DocumentStore(path)
        self.gate = threading.Event()
        self.started = threading.Event()
        self.calls = []

    def create(self, goal, *, source_refs=()):
        with self.tasks.lock:
            task_id = "task_" + str(len(self.tasks.rows) + 1)
            row = {"id": task_id, "goal": goal, "status": "DRAFT", "version": 0,
                   "sources": list(source_refs), "steps": [], "events": []}
            self.tasks.rows[task_id] = row
            return deepcopy(row)

    def plan_operation(self, task_id, operation, arguments):
        with self.tasks.lock:
            row = self.tasks.rows[task_id]
            row["status"] = "READY"
            row["steps"] = [{"id": "step-1", "status": "PENDING", "attempts": 0,
                             "proposal": {"operation": operation, "arguments": deepcopy(arguments)}}]

    def plan_research(self, task_id, *, question=""):
        self.calls.append(("research", task_id, question))
        self.plan_operation(task_id, "text.read", {"text": "mock"})

    def run(self, task_id, *, retry_deferred=False):
        self.calls.append(("run", task_id, retry_deferred))
        self.started.set()
        self.gate.wait(timeout=4)
        with self.tasks.lock:
            row = self.tasks.rows[task_id]
            if row["status"] != "CANCELLED":
                row["status"] = "DELIVERED"
                row["steps"][0].update(status="ADMITTED", result={
                    "status": "ADMITTED", "result": {"owner_result": {"status": "DEFER"}},
                    "owner_observations": {"items": [{"path": "/owner/status", "value": "DEFER"}]}})
            return deepcopy(row)

    def snapshot(self, task_id):
        with self.tasks.lock:
            return deepcopy(self.tasks.rows[task_id])


class LocalWebTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.runtime = MockRuntime(Path(self.tmp.name) / "test.sqlite3")
        self.server = make_server(self.runtime, port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.runtime.gate.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.runtime.documents.close()
        self.tmp.cleanup()

    def request(self, method, path, body=None, *, headers=None, auth=True):
        supplied = {TOKEN_HEADER: self.server.token} if auth else {}
        if body is not None and not isinstance(body, (bytes, str)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            supplied["Content-Type"] = "application/json"
        supplied.update(headers or {})
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=5)
        connection.request(method, path, body=body, headers=supplied)
        response = connection.getresponse()
        data = response.read()
        result = (response.status, dict(response.getheaders()), data)
        connection.close()
        return result

    def create_operation(self, **extra):
        body = {"goal": "استرجاع", "text": "", "mode": "operation",
                "operation": "grammar.search", "arguments": {"query": "الاسم"}}
        body.update(extra)
        status, _, raw = self.request("POST", "/api/task", body)
        return status, json.loads(raw)

    def test_bind_and_public_html_do_not_expose_token(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        self.assertIn("/#token=", self.server.url)
        status, headers, page = self.request("GET", "/", auth=False)
        self.assertEqual(status, 200)
        self.assertNotIn(self.server.token.encode(), page)
        self.assertIn(b'dir="rtl"', page)
        self.assertNotIn(b"innerHTML", page)
        self.assertIn("script-src 'sha256-", headers["Content-Security-Policy"])
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertNotIn("Access-Control-Allow-Origin", headers)

    def test_all_data_routes_require_session_token(self):
        for path in ("/api/status", "/api/task?id=task_1", "/api/report?id=task_1"):
            with self.subTest(path=path):
                status, _, raw = self.request("GET", path, auth=False)
                self.assertEqual(status, 401)
                self.assertEqual(json.loads(raw)["error"], "SESSION_TOKEN_REQUIRED")
        self.assertEqual(self.request("GET", "/api/status", headers={TOKEN_HEADER: "wrong"})[0], 401)

    def test_host_and_origin_rejected_even_with_valid_token(self):
        for headers in ({"Host": "attacker.example"}, {"Origin": "https://attacker.example"},
                        {"Origin": "null"}, {"Host": "localhost:" + str(self.server.server_address[1])}):
            with self.subTest(headers=headers):
                self.assertEqual(self.request("GET", "/api/status", headers=headers)[0], 403)
        self.assertEqual(self.request("GET", "/api/status", headers={"Origin": self.server.origin})[0], 200)

    def test_authenticated_status_retains_host_operation_scope(self):
        status, _, raw = self.request("GET", "/api/status")
        self.assertEqual(status, 200)
        data = json.loads(raw)
        self.assertEqual(data["operations"], self.runtime.policy["allowed_operations"])
        self.assertEqual(data["history"], [])
        self.assertEqual(data["jobs"]["max_workers"], 2)

    def test_task_creation_persists_original_source_and_queues_background_work(self):
        original = "إِنَّ الطَّالِبَ\r\nمُجْتَهِدٌ"
        status, _, raw = self.request("POST", "/api/task", {
            "goal": "راجع المصدر", "text": original, "mode": "research"})
        self.assertEqual(status, 202)
        data = json.loads(raw)
        self.assertTrue(self.runtime.started.wait(timeout=1))
        snapshot = self.runtime.snapshot(data["task_id"])
        self.assertEqual(len(snapshot["sources"]), 1)
        self.assertEqual(self.runtime.documents.get(snapshot["sources"][0])["text"], original)
        self.assertIn(("research", data["task_id"], "راجع المصدر"), self.runtime.calls)
        self.assertTrue(data["queued"])

    def test_duplicate_resume_does_not_start_second_runner(self):
        status, data = self.create_operation()
        self.assertEqual(status, 202)
        task_id = data["task_id"]
        self.assertTrue(self.runtime.started.wait(timeout=1))
        status, _, raw = self.request("POST", "/api/resume", {"task_id": task_id})
        self.assertEqual(status, 202)
        self.assertFalse(json.loads(raw)["queued"])
        self.assertEqual(len([call for call in self.runtime.calls if call[0] == "run"]), 1)

    def test_report_preserves_owner_defer_and_exact_task_text(self):
        hostile = "<script>alert('content')</script>"
        self.runtime.gate.set()
        status, data = self.create_operation(goal=hostile)
        self.assertEqual(status, 202)
        task_id = data["task_id"]
        with self.server._job_lock:
            future = self.server._jobs.get(task_id)
        if future is not None:
            future.result(timeout=1)
        status, headers, raw = self.request("GET", "/api/report?id=" + task_id)
        report = json.loads(raw)
        self.assertEqual(status, 200)
        self.assertEqual(report["goal"], hostile)
        self.assertEqual(report["steps"][0]["result"]["result"]["owner_result"]["status"], "DEFER")
        self.assertEqual(headers["Content-Type"], "application/json; charset=utf-8")
        self.assertIn("attachment;", headers["Content-Disposition"])
        self.assertIn(task_id, headers["Content-Disposition"])

    def test_strict_fields_and_operation_scope_prevent_arbitrary_execution(self):
        for changes in ({"operation": "os.system"}, {"arguments": "print(1)"},
                        {"executable": "/bin/sh"}, {"mode": "model"}, {"goal": ""}):
            with self.subTest(changes=changes):
                status, data = self.create_operation(**changes)
                self.assertEqual(status, 400)
                self.assertFalse(data["ok"])
        self.assertEqual(self.runtime.tasks.history(), [])
        self.assertEqual(self.runtime.calls, [])

    def test_json_limits_duplicates_and_content_type(self):
        self.assertEqual(self.request("POST", "/api/task", b"{}", headers={"Content-Length": str(MAX_BODY+1),
                         "Content-Type": "application/json"})[0], 413)
        for body in (b"{", b'[]', b'{"mode":"research","mode":"operation"}'):
            with self.subTest(body=body):
                self.assertEqual(self.request("POST", "/api/task", body,
                                 headers={"Content-Type": "application/json"})[0], 400)
        self.assertEqual(self.request("POST", "/api/task", b"{}",
                         headers={"Content-Type": "text/plain"})[0], 415)

    def test_no_filesystem_paths_cross_origin_preflight_or_query_credentials(self):
        self.assertEqual(self.request("GET", "/../../etc/passwd")[0], 404)
        self.assertEqual(self.request("GET", "/api/status?token=" + self.server.token, auth=False)[0], 401)
        self.assertEqual(self.request("GET", "/api/task?id=task_1&id=task_2")[0], 400)
        self.assertEqual(self.request("GET", "/api/task?id=..%2Fsecret")[0], 400)
        status, headers, _ = self.request("OPTIONS", "/api/task", headers={"Origin": "https://external.example"})
        self.assertEqual(status, 405)
        self.assertNotIn("Access-Control-Allow-Origin", headers)

    def test_cancel_is_persisted_and_cannot_resume_cancelled_task(self):
        _, data = self.create_operation()
        task_id = data["task_id"]
        status, _, _ = self.request("POST", "/api/cancel", {"task_id": task_id})
        self.assertEqual(status, 200)
        self.assertEqual(self.runtime.snapshot(task_id)["status"], "CANCELLED")
        self.assertEqual(self.request("POST", "/api/resume", {"task_id": task_id})[0], 409)

    def test_bounded_queue_rejects_overflow_and_keeps_created_task_reviewable(self):
        for _ in range(8):
            self.assertEqual(self.create_operation()[0], 202)
        status, data = self.create_operation()
        self.assertEqual(status, 503)
        self.assertEqual(data["error"], "TASK_QUEUE_FULL")
        self.assertEqual(self.runtime.snapshot(data["task_id"])["status"], "READY")


if __name__ == "__main__":
    unittest.main()
