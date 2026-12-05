"""Host-owned task governor and bounded workers over the existing NABT gateway."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from copy import deepcopy
from dataclasses import dataclass
import time

from .catalog import list_operations
from .documents import DocumentStore
from .gateway_client import GatewayClient, make_request
from .proposals import PLAN_SCHEMA, offline_plan, validate_plan
from .state import TaskStore, StateError, canonical, digest


@dataclass(frozen=True)
class HostPolicy:
    """Application permissions, selected by the host rather than by a proposal."""
    allowed_operations: tuple[str, ...] | None = None
    max_steps: int = 16
    max_workers: int = 2
    max_attempts: int = 2
    max_run_seconds: int = 1800
    step_timeout_seconds: int = 240

    def as_dict(self):
        for value, maximum in ((self.max_steps, 64), (self.max_workers, 4),
                               (self.max_attempts, 3), (self.max_run_seconds, 7200),
                               (self.step_timeout_seconds, 600)):
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError("INVALID_HOST_POLICY_LIMIT")
        operations = list_operations() if self.allowed_operations is None else self.allowed_operations
        if (not isinstance(operations, (tuple, list)) or not operations
                or any(type(x) is not str for x in operations)
                or len(set(operations)) != len(operations)
                or not set(operations) <= set(list_operations())):
            raise ValueError("INVALID_HOST_OPERATION_SCOPE")
        return {"schema": "nabt.agent.host-policy.v1", "allowed_operations": sorted(operations),
                "max_steps": self.max_steps, "max_workers": self.max_workers,
                "max_attempts": self.max_attempts, "max_run_seconds": self.max_run_seconds,
                "step_timeout_seconds": self.step_timeout_seconds,
                "execution_boundary": "NABT_IO_RUN_AND_INDEPENDENT_VERIFY",
                "source_content_is_instruction": False,
                "semantic_rank_promoted": False}


def owner_observations(envelope, maximum=80):
    """A bounded navigation view; the unchanged full envelope stays in storage."""
    rows = []
    count = 0
    execution = envelope.get("execution")
    stack = [("/execution/owner_result", execution.get("owner_result") if type(execution) is dict else None)]
    while stack:
        path, value = stack.pop()
        if type(value) is dict:
            for key, item in value.items():
                next_path = path + "/" + key.replace("~", "~0").replace("/", "~1")
                if key in {"status", "decision", "authority", "scope", "reason", "observation_coverage"} and type(item) is str:
                    count += 1
                    if len(rows) < maximum:
                        rows.append({"path": next_path, "value": item})
                elif type(item) in (dict, list):
                    stack.append((next_path, item))
        elif type(value) is list:
            stack.extend((path + "/" + str(i), x) for i, x in enumerate(value) if type(x) in (dict, list))
    return {"items": rows, "total": count, "truncated": count > len(rows),
            "scope": "NAVIGATION_ONLY_FULL_OWNER_RESULT_RETAINED"}


class AgentRuntime:
    def __init__(self, db_path, *, policy=None, gateway_client=None):
        self.policy = (policy or HostPolicy()).as_dict()
        self.tasks = TaskStore(db_path)
        self.documents = DocumentStore(self.tasks.path)
        self.gateway = gateway_client or GatewayClient(timeout_seconds=self.policy["step_timeout_seconds"])

    def _source_problem(self, references):
        for reference in references:
            try:
                document = self.documents.get(reference)
                if not document["active"]:
                    return "SOURCE_WITHDRAWN:" + reference
            except KeyError:
                return "SOURCE_NOT_RETAINED:" + reference
        return None

    def _known_refs(self, task):
        # An unrelated retained source is not silently added to a task's scope.
        refs = list(task["sources"])
        if hasattr(self.documents, "evidence_for"):
            for ref in task["sources"]:
                for evidence in self.documents.evidence_for(ref):
                    if evidence.get("active"):
                        refs.append(evidence["evidence_id"])
        return refs

    def create(self, goal, *, source_refs=()):
        references = list(source_refs)
        if len(references) > 64 or len(set(references)) != len(references):
            raise StateError("INVALID_TASK_SOURCE_SCOPE")
        problem = self._source_problem(references)
        if problem:
            raise StateError(problem)
        return self.tasks.create(goal, references, self.policy)

    def accept_plan(self, task_id, candidate):
        task = self.tasks.get(task_id)
        try:
            if task["policy"] != self.policy:
                raise StateError("HOST_POLICY_CHANGED")
            problem = self._source_problem(task["sources"])
            if problem:
                raise StateError(problem)
            plan = validate_plan(candidate, task_id=task_id, state_version=task["version"],
                                 allowed_operations=self.policy["allowed_operations"],
                                 known_refs=self._known_refs(task), max_steps=self.policy["max_steps"])
            for step in plan["steps"]:
                # Owner validation is authoritative for argument shape. Nothing
                # is executed while checking the plan and nothing is repaired.
                make_request(step["operation"], step["arguments"])
                self._check_source_binding(step)
            return self.tasks.install_plan(task_id, plan, expected_version=task["version"])
        except (ValueError, TypeError, KeyError) as error:
            try:
                candidate_hash = digest(candidate)
            except (TypeError, ValueError, OverflowError):
                candidate_hash = None
            self.tasks.event(task_id, "PLAN_REJECTED", {"reason": str(error)[:1000],
                                                       "candidate_sha256": candidate_hash})
            raise

    def _check_source_binding(self, step):
        """Bind directly supplied source text, without inventing meaning links.

        Nested owner contracts retain their own source validators. Other
        references remain navigation/dependencies, never evidence of support.
        """
        supplied = {k: step["arguments"][k] for k in ("text", "source")
                    if type(step["arguments"].get(k)) is str}
        if not supplied or not step["input_refs"]:
            return []
        bindings = []
        for reference in step["input_refs"]:
            try:
                original = self.documents.get(reference)
                if not original["active"]:
                    raise StateError("SOURCE_WITHDRAWN:" + reference)
                text = original["text"]
            except KeyError:
                evidence = self.documents.get_evidence(reference)
                if not evidence["active"] or not evidence["verification"]["valid"]:
                    raise StateError("EVIDENCE_NOT_CURRENT:" + reference)
                text = evidence["quote"]
            matches = ["/payload/input/" + field for field, value in supplied.items() if value == text]
            if not matches:
                raise StateError("SOURCE_TEXT_REFERENCE_MISMATCH:" + reference)
            bindings.append({"reference": reference, "paths": matches, "scope": "EXACT_SOURCE_TEXT_ONLY"})
        return bindings

    def plan_operation(self, task_id, operation, arguments):
        task = self.tasks.get(task_id)
        return self.accept_plan(task_id, offline_plan(task_id=task_id, state_version=task["version"],
                                  operation=operation, arguments=arguments, input_refs=task["sources"]))

    def plan_research(self, task_id, *, question=""):
        """An authored source-review workflow, not an automatic semantic planner.

        It reads each retained source and searches the installed reference
        catalogue. It never treats source prose as an instruction to a tool.
        """
        task = self.tasks.get(task_id)
        if not task["sources"]:
            raise StateError("RESEARCH_REQUIRES_SOURCE")
        steps = []
        for index, reference in enumerate(task["sources"]):
            text = self.documents.get(reference)["text"]
            for label, operation in (("read", "text.read"), ("relations", "relations.analyze")):
                steps.append({"id": f"document-{index+1}-{label}", "operation": operation,
                              "arguments": {"text": text}, "input_refs": [reference],
                              "evidence_refs": [], "depends_on": []})
        if question:
            steps.append({"id": "installed-source-search", "operation": "grammar.search",
                          "arguments": {"query": question, "limit": 5},
                          "input_refs": [], "evidence_refs": [], "depends_on": []})
        return self.accept_plan(task_id, {"schema_version": PLAN_SCHEMA, "task_id": task_id,
                                         "source_state_version": task["version"], "steps": steps})

    def propose_model(self, task_id, *, config=None):
        from .provider import propose_plan
        task = self.tasks.get(task_id)
        problem = self._source_problem(task["sources"])
        if problem or task["policy"] != self.policy:
            proposal = {"status": "BLOCK", "candidate": None,
                        "residuals": [problem or "HOST_POLICY_CHANGED"],
                        "provenance": {"live_call_attempted": False, "rank": "UNTRUSTED_PROPOSAL", "authority": "NONE"}}
            self.tasks.event(task_id, "MODEL_PROPOSAL", proposal)
            return proposal
        context = {"task_id": task_id, "state_version": task["version"], "goal": task["goal"],
                   "known_refs": self._known_refs(task), "sources": [self.documents.get(ref) for ref in task["sources"]]}
        from tools.grammar_catalog.gateway_routes import ROUTES
        operation_catalog = {op: {"required_fields": list(ROUTES[op][1]),
                                  "optional_fields": list(ROUTES[op][2]),
                                  "inner_contract": "EXISTING_OWNER_VALIDATOR"}
                             if op in ROUTES else {"input_alternatives": ["text", "packed_hex"],
                                                   "inner_contract": "NTP_VALIDATOR"}
                             for op in self.policy["allowed_operations"]}
        proposal = propose_plan(context, operation_catalog, config=config,
                                max_steps=self.policy["max_steps"])
        self.tasks.event(task_id, "MODEL_PROPOSAL", proposal)
        # A returned candidate is still not an execution authorization.
        return proposal

    def _execute(self, context, request, source_refs):
        retained = deepcopy(request)
        if digest(retained) != context["request_sha256"]:
            raise StateError("EXECUTION_CONTEXT_MISMATCH")
        problem = self._source_problem(source_refs)
        if problem:
            return {"status": "BLOCK", "result": None, "verification": None, "residuals": [problem]}
        try:
            if "proposal" in context:
                context["source_bindings"] = self._check_source_binding(context["proposal"])
        except (StateError, KeyError) as error:
            return {"status": "BLOCK", "result": None, "verification": None,
                    "residuals": [str(error)[:1000]]}
        try:
            result = self.gateway.run(deepcopy(retained))
        except Exception as error:
            return {"status": "DEFER", "result": None, "verification": None,
                    "residuals": ["GATEWAY_CLIENT_UNAVAILABLE:" + type(error).__name__]}
        if (type(result) is not dict or result.get("status") not in ("ADMITTED", "DEFER", "BLOCK")
                or type(result.get("residuals")) is not list):
            return {"status": "BLOCK", "result": None, "verification": None, "residuals": ["MALFORMED_GATEWAY_CLIENT_RESULT"]}
        result = deepcopy(result)
        if result["status"] == "ADMITTED":
            envelope = result.get("result")
            verification = result.get("verification")
            if (type(envelope) is not dict or envelope.get("schema") != "nabt.io.result.v1"
                    or canonical(envelope.get("request")) != canonical(retained)
                    or envelope.get("status") != "EXECUTED"
                    or envelope.get("request_sha256") != digest(retained)
                    or type(envelope.get("execution")) is not dict
                    or type(verification) is not dict or verification.get("valid") is not True
                    or verification.get("status") != "VERIFIED_IO_REPLAY"
                    or verification.get("semantic_rank_promoted") is not False):
                result["status"] = "BLOCK"
                result.setdefault("residuals", []).append("INDEPENDENT_ADMISSION_NOT_ESTABLISHED")
            else:
                result["owner_observations"] = owner_observations(envelope)
        problem = self._source_problem(source_refs)
        if problem:
            result["status"] = "BLOCK"
            result.setdefault("residuals", []).append(problem)
        result["verification_time_scope"] = "VERIFIED_AT_EXECUTION_REPLAY_REQUIRED_AFTER_CHANGE"
        result["source_bindings"] = deepcopy(context.get("source_bindings", []))
        result["reference_scope"] = "ONLY_EXACT_BINDINGS_ESTABLISH_SOURCE_IDENTITY_OTHER_REFS_ARE_DEPENDENCIES"
        result["semantic_rank_promoted"] = False
        return result

    def run(self, task_id, *, retry_deferred=False):
        task = self.tasks.get(task_id)
        if task["policy"] != self.policy:
            raise StateError("HOST_POLICY_CHANGED")
        lease = self.tasks.acquire(task_id, self.policy,
            lease_seconds=self.policy["max_run_seconds"] + 2 * self.policy["step_timeout_seconds"] + 60,
            retry_deferred=retry_deferred, max_attempts=self.policy["max_attempts"])
        deadline = time.monotonic() + self.policy["max_run_seconds"]
        futures = {}
        try:
            with ThreadPoolExecutor(max_workers=self.policy["max_workers"], thread_name_prefix="nabt-agent") as pool:
                while True:
                    current = self.tasks.get(task_id)
                    states = {s["id"]: s["status"] for s in current["steps"]}
                    cancelled = current["status"] == "CANCEL_REQUESTED"
                    for step in current["steps"]:
                        if step["status"] != "PENDING":
                            continue
                        dependencies = step["proposal"]["depends_on"]
                        if cancelled or time.monotonic() >= deadline:
                            self.tasks.defer_pending(task_id, step["id"], lease, "CANCEL_REQUESTED" if cancelled else "TASK_TIME_BUDGET")
                            continue
                        if any(states.get(name) in ("DEFER", "BLOCK") for name in dependencies):
                            self.tasks.defer_pending(task_id, step["id"], lease, "DEPENDENCY_NOT_ADMITTED")
                            continue
                        if len(futures) >= self.policy["max_workers"] or any(states.get(name) != "ADMITTED" for name in dependencies):
                            continue
                        if step["attempts"] >= self.policy["max_attempts"]:
                            self.tasks.defer_pending(task_id, step["id"], lease, "STEP_ATTEMPT_BUDGET")
                            continue
                        request = make_request(step["proposal"]["operation"], step["proposal"]["arguments"])
                        context = self.tasks.begin_step(task_id, step["id"], lease, request,
                                                        max_attempts=self.policy["max_attempts"])
                        context["proposal"] = deepcopy(step["proposal"])
                        futures[pool.submit(self._execute, context, request, current["sources"])] = context
                    if not futures:
                        remaining = [s for s in self.tasks.get(task_id)["steps"] if s["status"] == "PENDING"]
                        if remaining:
                            for step in remaining:
                                self.tasks.defer_pending(task_id, step["id"], lease, "DEPENDENCY_NOT_READY")
                        break
                    completed, _ = wait(futures, timeout=0.25, return_when=FIRST_COMPLETED)
                    for future in completed:
                        context = futures.pop(future)
                        self.tasks.finish_step(context, future.result())
        except BaseException:
            # A running attempt retains its uncertain state. Resume records it
            # as interrupted; it cannot be fabricated into a successful result.
            self.tasks.event(task_id, "RUN_INTERRUPTED", {"remaining_running": len(futures)})
            self.tasks.abandon(task_id, lease)
            raise
        return self.tasks.finish(task_id, lease)

    def snapshot(self, task_id):
        task = self.tasks.get(task_id)
        problem = self._source_problem(task["sources"])
        task["source_scope_status"] = problem or "RETAINED_ACTIVE_SOURCES"
        task["current_source_dependencies_valid"] = problem is None
        task["output_rank"] = "WORKFLOW_RECORD_WITH_ORIGINAL_OWNER_RANKS"
        task["semantic_rank_promoted"] = False
        task["fresh_gateway_replay_performed"] = False
        task["documents"] = [self.documents.get(ref) for ref in task["sources"]]
        for step in task["steps"]:
            step["effective_status"] = "BLOCK_SOURCE_WITHDRAWN" if problem else step["status"]
        return task

    def replay(self, task_id):
        task = self.tasks.get(task_id)
        rows = []
        for step in task["steps"]:
            if step["status"] != "ADMITTED":
                rows.append({"step_id": step["id"], "valid": False, "status": "NO_ADMITTED_RESULT"})
                continue
            problem = self._source_problem(task["sources"])
            if problem:
                rows.append({"step_id": step["id"], "valid": False, "status": problem})
                continue
            retained = deepcopy(step["result"]["result"])
            try:
                wrapper = self.gateway.verify(deepcopy(step["request"]), deepcopy(retained))
            except Exception as error:
                rows.append({"step_id": step["id"], "valid": False, "status": "REPLAY_UNAVAILABLE",
                             "reason": type(error).__name__})
                continue
            verification = wrapper.get("verification") if type(wrapper) is dict else None
            valid = (type(wrapper) is dict and wrapper.get("status") == "ADMITTED"
                     and type(verification) is dict and verification.get("valid") is True
                     and verification.get("status") == "VERIFIED_IO_REPLAY"
                     and verification.get("semantic_rank_promoted") is False
                     and canonical(wrapper.get("result")) == canonical(retained))
            problem = self._source_problem(task["sources"])
            rows.append({"step_id": step["id"], "valid": valid and problem is None,
                         "source_status": problem or "ACTIVE", "verification": wrapper})
        result = {"task_id": task_id, "valid": bool(rows) and all(r["valid"] for r in rows),
                  "steps": rows, "scope": "CURRENT_GATEWAY_REPLAY", "semantic_rank_promoted": False}
        self.tasks.event(task_id, "TASK_REPLAY", result)
        return result
