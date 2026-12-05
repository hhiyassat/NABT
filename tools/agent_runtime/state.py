"""SQLite checkpoints for application work; no semantic authority is stored here."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import time
import uuid


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha256(canonical(value).encode("utf-8")).hexdigest()


class StateError(ValueError):
    pass


class TaskStore:
    """A lease prevents two live coordinators from committing the same step.

    Crashes leave an explicit uncertain attempt. A later retry is at-least-once
    execution, never an exactly-once guarantee for an arbitrary external action.
    Only the fixed, independently replayable gateway is executed by this client.
    """

    def __init__(self, path):
        self.path = str(Path(path).expanduser().resolve())
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS agent_tasks (
                    id TEXT PRIMARY KEY, goal TEXT NOT NULL, version INTEGER NOT NULL,
                    status TEXT NOT NULL, sources TEXT NOT NULL, policy TEXT NOT NULL,
                    plan TEXT, created REAL NOT NULL, updated REAL NOT NULL,
                    lease TEXT, lease_until REAL NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS agent_steps (
                    task_id TEXT NOT NULL, id TEXT NOT NULL, ordinal INTEGER NOT NULL,
                    proposal TEXT NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                    request TEXT, request_hash TEXT, result TEXT, started REAL, finished REAL,
                    start_version INTEGER,
                    PRIMARY KEY(task_id,id), FOREIGN KEY(task_id) REFERENCES agent_tasks(id));
                CREATE TABLE IF NOT EXISTS agent_events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL,
                    time REAL NOT NULL, kind TEXT NOT NULL, data TEXT NOT NULL,
                    FOREIGN KEY(task_id) REFERENCES agent_tasks(id));
            """)
            columns = {x[1] for x in db.execute("PRAGMA table_info(agent_steps)")}
            if "start_version" not in columns:
                db.execute("ALTER TABLE agent_steps ADD COLUMN start_version INTEGER")

    @contextmanager
    def connection(self, *, immediate=False):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=15000")
        try:
            if immediate:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _event(db, task_id, kind, data):
        db.execute("INSERT INTO agent_events(task_id,time,kind,data) VALUES(?,?,?,?)",
                   (task_id, time.time(), kind, canonical(data)))

    @staticmethod
    def _task(db, task_id):
        row = db.execute("SELECT * FROM agent_tasks WHERE id=?", (task_id,)).fetchone()
        if row is None:
            raise StateError("UNKNOWN_TASK")
        return row

    @classmethod
    def _leased(cls, db, task_id, lease):
        row = cls._task(db, task_id)
        if row["lease"] != lease or row["lease_until"] <= time.time():
            raise StateError("STALE_EXECUTION_LEASE")
        return row

    def create(self, goal, source_refs, policy):
        if type(goal) is not str or not goal.strip() or len(goal.encode()) > 16384:
            raise StateError("INVALID_GOAL")
        if type(source_refs) is not list or any(type(x) is not str for x in source_refs):
            raise StateError("INVALID_SOURCE_REFERENCES")
        task_id = "task_" + uuid.uuid4().hex
        now = time.time()
        with self.connection(immediate=True) as db:
            db.execute("INSERT INTO agent_tasks VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                       (task_id, goal, 0, "DRAFT", canonical(source_refs), canonical(policy),
                        None, now, now, None, 0))
            self._event(db, task_id, "TASK_CREATED", {"source_refs": source_refs, "policy_sha256": digest(policy)})
        return self.get(task_id)

    def install_plan(self, task_id, plan, *, expected_version):
        with self.connection(immediate=True) as db:
            task = self._task(db, task_id)
            if task["status"] != "DRAFT" or task["version"] != expected_version:
                raise StateError("STALE_PLAN_STATE")
            db.execute("UPDATE agent_tasks SET plan=?,version=version+1,status='READY',updated=? WHERE id=?",
                       (canonical(plan), time.time(), task_id))
            for position, step in enumerate(plan["steps"]):
                db.execute("INSERT INTO agent_steps(task_id,id,ordinal,proposal,status) VALUES(?,?,?,?,?)",
                           (task_id, step["id"], position, canonical(step), "PENDING"))
            self._event(db, task_id, "PLAN_ACCEPTED_FOR_EXECUTION", {"plan_sha256": digest(plan),
                       "semantic_authority": "NONE"})
        return self.get(task_id)

    def event(self, task_id, kind, data):
        with self.connection(immediate=True) as db:
            self._task(db, task_id)
            self._event(db, task_id, kind, data)

    def acquire(self, task_id, policy, *, lease_seconds, retry_deferred=False, max_attempts=2):
        now = time.time()
        with self.connection(immediate=True) as db:
            row = self._task(db, task_id)
            if canonical(policy) != row["policy"]:
                raise StateError("HOST_POLICY_CHANGED")
            if row["lease"] and row["lease_until"] > now:
                raise StateError("TASK_ALREADY_RUNNING")
            if row["status"] in ("DRAFT", "CANCEL_REQUESTED", "CANCELLED"):
                raise StateError("TASK_NOT_RUNNABLE")
            # Preserve uncertainty from a crashed worker. A deliberate retry
            # flag can reschedule it, within the persisted attempt budget.
            uncertain = {"status": "DEFER", "result": None, "verification": None,
                         "residuals": ["INTERRUPTED_ATTEMPT_OUTCOME_UNKNOWN"]}
            db.execute("UPDATE agent_steps SET status='DEFER',result=?,finished=? WHERE task_id=? AND status='RUNNING'",
                       (canonical(uncertain), now, task_id))
            if retry_deferred:
                db.execute("UPDATE agent_steps SET status='PENDING' WHERE task_id=? AND status='DEFER' AND attempts<?",
                           (task_id, max_attempts))
            lease = uuid.uuid4().hex
            db.execute("UPDATE agent_tasks SET lease=?,lease_until=?,status='RUNNING',version=version+1,updated=? WHERE id=?",
                       (lease, now + lease_seconds, now, task_id))
            self._event(db, task_id, "RUN_STARTED", {"retry_deferred": retry_deferred})
        return lease

    def begin_step(self, task_id, step_id, lease, request, *, max_attempts):
        with self.connection(immediate=True) as db:
            task = self._leased(db, task_id, lease)
            if task["status"] == "CANCEL_REQUESTED":
                raise StateError("CANCEL_REQUESTED")
            row = db.execute("SELECT * FROM agent_steps WHERE task_id=? AND id=?", (task_id, step_id)).fetchone()
            if row is None or row["status"] != "PENDING" or row["attempts"] >= max_attempts:
                raise StateError("STEP_NOT_RUNNABLE")
            request_hash = digest(request)
            db.execute("UPDATE agent_steps SET status='RUNNING',attempts=attempts+1,request=?,request_hash=?,result=NULL,started=?,finished=NULL,start_version=? WHERE task_id=? AND id=?",
                       (canonical(request), request_hash, time.time(), task["version"] + 1, task_id, step_id))
            db.execute("UPDATE agent_tasks SET version=version+1,updated=? WHERE id=?", (time.time(), task_id))
            self._event(db, task_id, "STEP_STARTED", {"step_id": step_id, "request_sha256": request_hash})
            return {"task_id": task_id, "step_id": step_id, "lease": lease,
                    "request_sha256": request_hash, "state_version": task["version"] + 1}

    def finish_step(self, context, result):
        if type(result) is not dict or result.get("status") not in ("ADMITTED", "DEFER", "BLOCK"):
            raise StateError("INVALID_EXECUTION_RESULT")
        with self.connection(immediate=True) as db:
            self._leased(db, context["task_id"], context["lease"])
            row = db.execute("SELECT * FROM agent_steps WHERE task_id=? AND id=?",
                             (context["task_id"], context["step_id"])).fetchone()
            if (row is None or row["status"] != "RUNNING" or row["request_hash"] != context["request_sha256"]
                    or row["start_version"] != context["state_version"]):
                raise StateError("EXECUTION_CONTEXT_MISMATCH")
            db.execute("UPDATE agent_steps SET status=?,result=?,finished=? WHERE task_id=? AND id=?",
                       (result["status"], canonical(result), time.time(), context["task_id"], context["step_id"]))
            db.execute("UPDATE agent_tasks SET version=version+1,updated=? WHERE id=?", (time.time(), context["task_id"]))
            self._event(db, context["task_id"], "STEP_FINISHED", {"step_id": context["step_id"],
                        "status": result["status"], "result_sha256": digest(result)})

    def defer_pending(self, task_id, step_id, lease, reason):
        result = {"status": "DEFER", "result": None, "verification": None, "residuals": [reason]}
        with self.connection(immediate=True) as db:
            self._leased(db, task_id, lease)
            changed = db.execute("UPDATE agent_steps SET status='DEFER',result=?,finished=? WHERE task_id=? AND id=? AND status='PENDING'",
                                (canonical(result), time.time(), task_id, step_id)).rowcount
            if changed:
                self._event(db, task_id, "STEP_DEFERRED", {"step_id": step_id, "reason": reason})

    def finish(self, task_id, lease):
        with self.connection(immediate=True) as db:
            row = self._leased(db, task_id, lease)
            states = [x[0] for x in db.execute("SELECT status FROM agent_steps WHERE task_id=?", (task_id,))]
            if row["status"] == "CANCEL_REQUESTED":
                status = "CANCELLED"
            elif states and all(x == "ADMITTED" for x in states):
                status = "DELIVERED"
            else:
                status = "PARTIAL"
            db.execute("UPDATE agent_tasks SET status=?,lease=NULL,lease_until=0,version=version+1,updated=? WHERE id=?",
                       (status, time.time(), task_id))
            self._event(db, task_id, "RUN_CLOSED", {"status": status,
                        "scope": "WORKFLOW_EXECUTION_ONLY", "semantic_rank_promoted": False})
        return self.get(task_id)

    def abandon(self, task_id, lease):
        """Release a controlled failed run after workers stop; keep uncertainty."""
        with self.connection(immediate=True) as db:
            row = self._leased(db, task_id, lease)
            status = "CANCELLED" if row["status"] == "CANCEL_REQUESTED" else "PARTIAL"
            db.execute("UPDATE agent_tasks SET status=?,lease=NULL,lease_until=0,version=version+1,updated=? WHERE id=?",
                       (status, time.time(), task_id))
            self._event(db, task_id, "RUN_LEASE_RELEASED_AFTER_FAILURE", {"running_attempts_remain_uncertain": True})

    def cancel(self, task_id):
        with self.connection(immediate=True) as db:
            row = self._task(db, task_id)
            status = "CANCEL_REQUESTED" if row["lease"] and row["lease_until"] > time.time() else "CANCELLED"
            db.execute("UPDATE agent_tasks SET status=?,version=version+1,updated=? WHERE id=?", (status, time.time(), task_id))
            self._event(db, task_id, status, {})
        return self.get(task_id)

    def get(self, task_id):
        with self.connection() as db:
            result = dict(self._task(db, task_id))
            for field in ("sources", "policy", "plan"):
                result[field] = json.loads(result[field]) if result[field] is not None else None
            # The lease is an internal execution capability, not part of public state.
            result.pop("lease", None)
            result.pop("lease_until", None)
            result["steps"] = []
            for row in db.execute("SELECT * FROM agent_steps WHERE task_id=? ORDER BY ordinal", (task_id,)):
                step = dict(row)
                for field in ("proposal", "request", "result"):
                    step[field] = json.loads(step[field]) if step[field] is not None else None
                result["steps"].append(step)
            result["events"] = [{**dict(row), "data": json.loads(row["data"])} for row in db.execute(
                "SELECT * FROM agent_events WHERE task_id=? ORDER BY sequence", (task_id,))]
            return result

    def history(self, limit=50):
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise StateError("INVALID_HISTORY_LIMIT")
        with self.connection() as db:
            return [dict(x) for x in db.execute(
                "SELECT id,goal,version,status,created,updated FROM agent_tasks ORDER BY created DESC LIMIT ?", (limit,))]
