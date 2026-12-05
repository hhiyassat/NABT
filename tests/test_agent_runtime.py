"""Application invariants with an explicitly synthetic gateway double.

These tests do not execute Lean/native owners, prove Arabic completeness, or
replace the independent live gateway tests. Synthetic ADMITTED wrappers model
the host handoff contract so tampering, persistence and scheduling can be tested.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from tools.agent_runtime.gateway_client import make_request
from tools.agent_runtime.proposals import PLAN_SCHEMA, offline_plan
from tools.agent_runtime.provider import ProviderConfig
from tools.agent_runtime.runtime import AgentRuntime, HostPolicy
from tools.agent_runtime.state import StateError, canonical, digest

TEXT = "إِنَّ الطَّالِبَ مُجْتَهِدٌ"


def synthetic_admission(request, owner_status="DEFER"):
    """Authored I/O fixture, never represented as a measured NABT result."""
    return {"status": "ADMITTED", "residuals": [],
        "result": {"schema": "nabt.io.result.v1", "status": "EXECUTED",
            "request": deepcopy(request), "request_sha256": digest(request),
            "execution": {"owner_result": {"status": owner_status,
                "authority": "SOURCE_RELATIVE_ONLY", "alternatives": ["reading-a", "reading-b"],
                "residuals": ["MISSING_OWNER_PREMISE"], "test_fixture": "SYNTHETIC"}}},
        "verification": {"valid": True, "status": "VERIFIED_IO_REPLAY",
                         "semantic_rank_promoted": False, "test_fixture": "SYNTHETIC"}}


def synthetic_defer():
    return {"status": "DEFER", "result": None, "verification": None,
            "residuals": ["SYNTHETIC_NATIVE_UNAVAILABLE"]}


class SyntheticGateway:
    """Thread-safe recording double; it never launches a process or model."""
    def __init__(self, callback=None, verify_callback=None):
        self.callback = callback
        self.verify_callback = verify_callback
        self.calls = []
        self.replays = []
        self.lock = threading.Lock()

    def run(self, request):
        with self.lock:
            self.calls.append(deepcopy(request))
            index = len(self.calls)
        return (self.callback(deepcopy(request), index) if self.callback
                else synthetic_admission(request))

    def verify(self, request, receipt):
        with self.lock:
            self.replays.append((deepcopy(request), deepcopy(receipt)))
        if self.verify_callback:
            return self.verify_callback(request, receipt)
        result = synthetic_admission(request)
        result["result"] = deepcopy(receipt)
        return result


class RuntimeBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.path = Path(self.directory.name) / "memory.sqlite3"
        self.runtimes = []
        self.gateway = SyntheticGateway()
        self.runtime = self.new_runtime(gateway=self.gateway)
        self.document = self.runtime.documents.add(TEXT, source_id="source-a")
        self.ref = self.document["reference"]

    def tearDown(self):
        for runtime in self.runtimes:
            runtime.documents.close()
        self.directory.cleanup()

    def new_runtime(self, *, gateway=None, **limits):
        policy = {"allowed_operations": ("text.read", "relations.analyze", "grammar.search"),
                  "max_workers": 1, "max_run_seconds": 10, "step_timeout_seconds": 1}
        policy.update(limits)
        runtime = AgentRuntime(self.path, policy=HostPolicy(**policy),
                               gateway_client=gateway or SyntheticGateway())
        self.runtimes.append(runtime)
        return runtime

    def draft(self, runtime=None, refs=None):
        return (runtime or self.runtime).create("تحليل المصدر مع حفظ البدائل",
                                               source_refs=[self.ref] if refs is None else refs)

    def plan(self, task, *, count=1, dependencies=False):
        plan = offline_plan(task_id=task["id"], state_version=task["version"],
            operation="text.read", arguments={"text": TEXT}, input_refs=task["sources"])
        for index in range(1, count):
            step = deepcopy(plan["steps"][0])
            step["id"] = "step-" + str(index + 1)
            step["depends_on"] = ["step-" + str(index)] if dependencies else []
            plan["steps"].append(step)
        return plan

    def ready(self, runtime=None, *, count=1, dependencies=False):
        runtime = runtime or self.runtime
        task = self.draft(runtime)
        runtime.accept_plan(task["id"], self.plan(task, count=count, dependencies=dependencies))
        return task["id"]

    def test_admitted_io_retains_owner_defer_and_all_alternatives(self):
        task_id = self.ready()
        result = self.runtime.run(task_id)
        self.assertEqual(result["status"], "DELIVERED")
        wrapper = result["steps"][0]["result"]
        owner = wrapper["result"]["execution"]["owner_result"]
        self.assertEqual(owner["status"], "DEFER")
        self.assertEqual(owner["alternatives"], ["reading-a", "reading-b"])
        self.assertEqual(owner["residuals"], ["MISSING_OWNER_PREMISE"])
        self.assertFalse(wrapper["semantic_rank_promoted"])
        self.assertIn("DEFER", [row["value"] for row in wrapper["owner_observations"]["items"]])
        closed = [event for event in result["events"] if event["kind"] == "RUN_CLOSED"][-1]
        self.assertEqual(closed["data"]["scope"], "WORKFLOW_EXECUTION_ONLY")
        self.assertFalse(closed["data"]["semantic_rank_promoted"])

    def test_stale_plan_and_changed_task_are_rejected_before_execution(self):
        task = self.draft()
        candidate = self.plan(task)
        bad = deepcopy(candidate)
        bad["source_state_version"] = 1
        with self.assertRaises(ValueError):
            self.runtime.accept_plan(task["id"], bad)
        bad = deepcopy(candidate)
        bad["task_id"] = "another-task"
        with self.assertRaises(ValueError):
            self.runtime.accept_plan(task["id"], bad)
        self.runtime.accept_plan(task["id"], candidate)
        with self.assertRaises(ValueError):
            self.runtime.accept_plan(task["id"], candidate)
        self.assertEqual(self.gateway.calls, [])
        self.assertEqual(len(self.runtime.tasks.get(task["id"])["steps"]), 1)

    def test_proposal_cannot_add_policy_or_bypass_owner_argument_validation(self):
        for mutate in (lambda p: p.update(policy={"allowed_operations": ["shell"]}),
                       lambda p: p["steps"][0]["arguments"].update(executable="sh"),
                       lambda p: p["steps"][0].update(operation="shell")):
            task = self.draft()
            candidate = self.plan(task)
            mutate(candidate)
            with self.assertRaises(ValueError):
                self.runtime.accept_plan(task["id"], candidate)
            self.assertEqual(self.runtime.tasks.get(task["id"])["status"], "DRAFT")
        self.assertEqual(self.gateway.calls, [])

    def test_changed_host_policy_cannot_install_or_run_an_existing_task(self):
        narrow = self.new_runtime(allowed_operations=("text.read",))
        task = self.draft(narrow)
        with self.assertRaisesRegex(StateError, "HOST_POLICY_CHANGED"):
            self.runtime.accept_plan(task["id"], self.plan(task))
        narrow.accept_plan(task["id"], self.plan(task))
        with self.assertRaisesRegex(StateError, "HOST_POLICY_CHANGED"):
            self.runtime.run(task["id"])
        self.assertEqual(self.gateway.calls, [])

    def test_persisted_policy_tamper_is_detected(self):
        task_id = self.ready()
        policy = deepcopy(self.runtime.policy)
        policy["max_attempts"] += 1
        with self.runtime.tasks.connection(immediate=True) as db:
            db.execute("UPDATE agent_tasks SET policy=? WHERE id=?", (canonical(policy), task_id))
        with self.assertRaisesRegex(StateError, "HOST_POLICY_CHANGED"):
            self.runtime.run(task_id)
        self.assertEqual(self.gateway.calls, [])

    def test_false_or_forged_verification_does_not_admit(self):
        mutations = [lambda r: r["verification"].update(valid=False),
                     lambda r: r["verification"].update(valid=1),
                     lambda r: r["verification"].update(status="MODEL_SAYS_VERIFIED"),
                     lambda r: r["verification"].update(semantic_rank_promoted=True),
                     lambda r: r.update(result={"status": "SUPPORTED"}),
                     lambda r: r["result"].update(request_sha256="forged"),
                     lambda r: r["result"]["request"]["payload"]["input"].update(text="different")]
        for mutation in mutations:
            def response(request, index):
                result = synthetic_admission(request)
                mutation(result)
                return result
            self.gateway.callback = response
            result = self.runtime.run(self.ready())
            self.assertEqual(result["status"], "PARTIAL")
            self.assertEqual(result["steps"][0]["status"], "BLOCK")

    def test_malformed_client_output_blocks_without_breaking_persistence(self):
        for response in (None, [], {"status": "ALLOW"},
                         {"status": "ADMITTED", "residuals": "not-a-list"}):
            self.gateway.callback = lambda request, index: deepcopy(response)
            result = self.runtime.run(self.ready())
            self.assertEqual(result["steps"][0]["status"], "BLOCK")
            self.assertEqual(result["status"], "PARTIAL")
        def wrong_execution(request, index):
            result = synthetic_admission(request)
            result["result"]["execution"] = []
            return result
        self.gateway.callback = wrong_execution
        self.assertEqual(self.runtime.run(self.ready())["steps"][0]["status"], "BLOCK")

    def test_gateway_exception_is_deferred_without_leaking_message(self):
        def fail(request, index):
            raise OSError("private credential should not be logged")
        self.gateway.callback = fail
        result = self.runtime.run(self.ready())
        self.assertEqual(result["steps"][0]["status"], "DEFER")
        self.assertNotIn("private credential", canonical(result))

    def test_exact_source_reference_cannot_be_attached_to_different_text(self):
        task = self.draft()
        candidate = self.plan(task)
        candidate["steps"][0]["arguments"]["text"] = "هذا نص مختلف"
        with self.assertRaisesRegex(StateError, "SOURCE_TEXT_REFERENCE_MISMATCH"):
            self.runtime.accept_plan(task["id"], candidate)
        self.assertEqual(self.gateway.calls, [])

    def test_registered_span_can_bind_exact_input_within_task_scope(self):
        quote = TEXT[:5]
        evidence = self.runtime.documents.register_evidence(self.ref, 0, len(quote), quote)
        task = self.draft()
        candidate = self.plan(task)
        candidate["steps"][0].update(arguments={"text": quote},
                                       input_refs=[evidence["evidence_id"]],
                                       evidence_refs=[evidence["evidence_id"]])
        self.runtime.accept_plan(task["id"], candidate)
        self.assertEqual(self.runtime.run(task["id"])["steps"][0]["status"], "ADMITTED")

    def test_unrelated_retained_source_is_not_a_task_reference(self):
        other = self.runtime.documents.add(TEXT, source_id="unrelated")
        task = self.draft()
        candidate = self.plan(task)
        candidate["steps"][0]["input_refs"] = [other["reference"]]
        with self.assertRaises(ValueError):
            self.runtime.accept_plan(task["id"], candidate)

    def test_withdrawal_before_plan_or_execution_blocks(self):
        ready_id = self.ready()
        draft = self.draft()
        self.runtime.documents.withdraw(self.ref)
        with self.assertRaisesRegex(StateError, "SOURCE_WITHDRAWN"):
            self.runtime.accept_plan(draft["id"], self.plan(draft))
        result = self.runtime.run(ready_id)
        self.assertEqual(result["steps"][0]["status"], "BLOCK")
        self.assertEqual(self.gateway.calls, [])

    def test_withdrawal_during_execution_prevents_admission(self):
        def withdraw(request, index):
            self.runtime.documents.withdraw(self.ref)
            return synthetic_admission(request)
        self.gateway.callback = withdraw
        result = self.runtime.run(self.ready())
        self.assertEqual(result["steps"][0]["status"], "BLOCK")
        self.assertIn("SOURCE_WITHDRAWN:" + self.ref, result["steps"][0]["result"]["residuals"])

    def test_historical_result_survives_but_withdrawn_source_fails_current_replay(self):
        task_id = self.ready()
        original = self.runtime.run(task_id)["steps"][0]["result"]["result"]
        self.runtime.documents.withdraw(self.ref)
        self.runtime.documents.add(TEXT, source_id="source-a")
        snapshot = self.runtime.snapshot(task_id)
        self.assertFalse(snapshot["current_source_dependencies_valid"])
        self.assertEqual(snapshot["steps"][0]["result"]["result"], original)
        result = self.runtime.replay(task_id)
        self.assertFalse(result["valid"])
        self.assertEqual(self.gateway.replays, [])

    def test_replay_does_not_trust_admitted_label_without_verification(self):
        task_id = self.ready()
        self.runtime.run(task_id)
        self.gateway.verify_callback = lambda request, receipt: {
            "status": "ADMITTED", "result": receipt, "residuals": [],
            "verification": {"valid": False, "status": "REJECT", "semantic_rank_promoted": False}}
        self.assertFalse(self.runtime.replay(task_id)["valid"])

    def test_replay_uses_retained_request_and_never_promotes_semantic_rank(self):
        task_id = self.ready()
        self.runtime.run(task_id)
        result = self.runtime.replay(task_id)
        self.assertTrue(result["valid"])
        self.assertFalse(result["semantic_rank_promoted"])
        request, receipt = self.gateway.replays[0]
        self.assertEqual(request["payload"]["input"], {"text": TEXT})
        self.assertEqual(receipt["execution"]["owner_result"]["status"], "DEFER")

    def test_withdrawal_during_replay_cannot_report_current_validity(self):
        task_id = self.ready()
        self.runtime.run(task_id)
        def withdraw_during_replay(request, receipt):
            self.runtime.documents.withdraw(self.ref)
            return synthetic_admission(request)
        self.gateway.verify_callback = withdraw_during_replay
        self.assertFalse(self.runtime.replay(task_id)["valid"])

    def test_replay_does_not_admit_a_rebound_result(self):
        task_id = self.ready()
        self.runtime.run(task_id)
        def rebound(request, receipt):
            other = deepcopy(request)
            other["payload"]["input"]["text"] = "مادة لم يطلب تحليلها"
            return synthetic_admission(other)
        self.gateway.verify_callback = rebound
        self.assertFalse(self.runtime.replay(task_id)["valid"])

    def test_restart_does_not_repeat_completed_steps(self):
        task_id = self.ready(count=2)
        original = self.runtime.run(task_id)
        next_gateway = SyntheticGateway()
        restarted = self.new_runtime(gateway=next_gateway)
        after = restarted.run(task_id)
        self.assertEqual(next_gateway.calls, [])
        self.assertEqual([s["attempts"] for s in after["steps"]], [1, 1])
        self.assertEqual([s["result"] for s in original["steps"]], [s["result"] for s in after["steps"]])
        self.assertEqual(restarted.tasks.history()[0]["id"], task_id)

    def test_deferred_attempt_retries_only_when_requested(self):
        self.gateway.callback = lambda request, index: synthetic_defer() if index == 1 else synthetic_admission(request)
        task_id = self.ready(count=2)
        self.assertEqual(self.runtime.run(task_id)["status"], "PARTIAL")
        self.runtime.run(task_id)
        self.assertEqual(len(self.gateway.calls), 2)
        result = self.runtime.run(task_id, retry_deferred=True)
        self.assertEqual(result["status"], "DELIVERED")
        self.assertEqual([s["attempts"] for s in result["steps"]], [2, 1])
        self.assertEqual(len(self.gateway.calls), 3)

    def test_client_defer_blocks_dependency_but_keeps_it_retryable(self):
        self.gateway.callback = lambda request, index: synthetic_defer() if index == 1 else synthetic_admission(request)
        task_id = self.ready(count=2, dependencies=True)
        result = self.runtime.run(task_id)
        self.assertEqual([s["attempts"] for s in result["steps"]], [1, 0])
        self.assertEqual(result["steps"][1]["result"]["residuals"], ["DEPENDENCY_NOT_ADMITTED"])
        retried = self.runtime.run(task_id, retry_deferred=True)
        self.assertEqual([s["attempts"] for s in retried["steps"]], [2, 1])
        self.assertEqual(retried["status"], "DELIVERED")

    def test_owner_defer_is_not_a_semantic_premise_for_next_step(self):
        task_id = self.ready(count=2, dependencies=True)
        result = self.runtime.run(task_id)
        self.assertEqual(len(self.gateway.calls), 2)
        # Dependency means admitted I/O scheduling, with no output substitution.
        self.assertEqual(self.gateway.calls[1]["payload"]["input"], {"text": TEXT})
        for step in result["steps"]:
            self.assertEqual(step["result"]["result"]["execution"]["owner_result"]["status"], "DEFER")
            self.assertFalse(step["result"]["semantic_rank_promoted"])

    def test_attempt_budget_persists_across_resumes(self):
        self.gateway.callback = lambda request, index: synthetic_defer()
        task_id = self.ready()
        self.runtime.run(task_id)
        self.runtime.run(task_id, retry_deferred=True)
        result = self.runtime.run(task_id, retry_deferred=True)
        self.assertEqual(len(self.gateway.calls), 2)
        self.assertEqual(result["steps"][0]["attempts"], 2)
        self.assertEqual(result["status"], "PARTIAL")

    def test_task_time_budget_defers_unstarted_work(self):
        runtime = self.new_runtime(max_run_seconds=1, gateway=self.gateway)
        task_id = self.ready(runtime, count=2)
        counter = iter([0, 2, 2, 2, 2])
        with patch("tools.agent_runtime.runtime.time.monotonic", side_effect=lambda: next(counter, 2)):
            result = runtime.run(task_id)
        self.assertEqual(self.gateway.calls, [])
        self.assertEqual([s["attempts"] for s in result["steps"]], [0, 0])
        self.assertTrue(all(s["result"]["residuals"] == ["TASK_TIME_BUDGET"] for s in result["steps"]))

    def test_step_budget_rejects_large_plan_before_writes(self):
        runtime = self.new_runtime(max_steps=1)
        task = self.draft(runtime)
        with self.assertRaises(ValueError):
            runtime.accept_plan(task["id"], self.plan(task, count=2))
        self.assertEqual(runtime.tasks.get(task["id"])["steps"], [])

    def test_one_live_lease_prevents_second_coordinator(self):
        entered, release = threading.Event(), threading.Event()
        def blocking(request, index):
            entered.set()
            if not release.wait(3):
                raise RuntimeError("Test release timeout")
            return synthetic_admission(request)
        self.gateway.callback = blocking
        task_id = self.ready()
        second = self.new_runtime()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.runtime.run, task_id)
            try:
                self.assertTrue(entered.wait(3))
                with self.assertRaisesRegex(StateError, "TASK_ALREADY_RUNNING"):
                    second.run(task_id)
            finally:
                release.set()
            self.assertEqual(future.result(timeout=3)["status"], "DELIVERED")
        self.assertEqual(len(self.gateway.calls), 1)

    def test_independent_workers_run_within_parallel_limit(self):
        gate = threading.Barrier(2, timeout=3)
        lock = threading.Lock()
        active = peak = 0
        def parallel(request, index):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            gate.wait()
            with lock:
                active -= 1
            return synthetic_admission(request)
        self.gateway.callback = parallel
        runtime = self.new_runtime(gateway=self.gateway, max_workers=2)
        result = runtime.run(self.ready(runtime, count=2))
        self.assertEqual(peak, 2)
        self.assertEqual(result["status"], "DELIVERED")

    def test_expired_crashed_attempt_is_not_assumed_complete(self):
        task_id = self.ready()
        lease = self.runtime.tasks.acquire(task_id, self.runtime.policy, lease_seconds=30)
        request = make_request("text.read", {"text": TEXT})
        context = self.runtime.tasks.begin_step(task_id, "step-1", lease, request, max_attempts=2)
        with self.runtime.tasks.connection(immediate=True) as db:
            db.execute("UPDATE agent_tasks SET lease_until=0 WHERE id=?", (task_id,))
        restarted = self.new_runtime(gateway=self.gateway)
        result = restarted.run(task_id)
        self.assertEqual(result["steps"][0]["status"], "DEFER")
        self.assertIn("INTERRUPTED_ATTEMPT_OUTCOME_UNKNOWN", result["steps"][0]["result"]["residuals"])
        self.assertEqual(self.gateway.calls, [])
        with self.assertRaisesRegex(StateError, "STALE_EXECUTION_LEASE"):
            self.runtime.tasks.finish_step(context, synthetic_defer())
        result = restarted.run(task_id, retry_deferred=True)
        self.assertEqual(result["steps"][0]["attempts"], 2)
        self.assertEqual(result["status"], "DELIVERED")

    def test_controlled_worker_failure_releases_lease_without_claiming_success(self):
        task_id = self.ready()
        with patch.object(self.runtime, "_execute", side_effect=RuntimeError("synthetic failure")):
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                self.runtime.run(task_id)
        failed = self.runtime.tasks.get(task_id)
        self.assertNotEqual(failed["status"], "DELIVERED")
        result = self.runtime.run(task_id, retry_deferred=True)
        self.assertEqual(result["steps"][0]["attempts"], 2)
        self.assertEqual(result["status"], "DELIVERED")

    def test_cancel_before_run_and_during_run_prevents_new_steps(self):
        task_id = self.ready()
        self.runtime.tasks.cancel(task_id)
        with self.assertRaisesRegex(StateError, "TASK_NOT_RUNNABLE"):
            self.runtime.run(task_id)
        self.assertEqual(self.gateway.calls, [])
        task_id = self.ready(count=2)
        def cancel(request, index):
            self.runtime.tasks.cancel(task_id)
            return synthetic_admission(request)
        self.gateway.callback = cancel
        result = self.runtime.run(task_id)
        self.assertEqual(result["status"], "CANCELLED")
        self.assertEqual([s["attempts"] for s in result["steps"]], [1, 0])
        self.assertEqual(len(self.gateway.calls), 1)

    def test_cancellation_is_preserved_after_worker_failure(self):
        task_id = self.ready()
        def cancel_and_fail(*args):
            self.runtime.tasks.cancel(task_id)
            raise RuntimeError("synthetic cancellation failure")
        with patch.object(self.runtime, "_execute", side_effect=cancel_and_fail):
            with self.assertRaises(RuntimeError):
                self.runtime.run(task_id)
        self.assertEqual(self.runtime.tasks.get(task_id)["status"], "CANCELLED")
        with self.assertRaisesRegex(StateError, "TASK_NOT_RUNNABLE"):
            self.runtime.run(task_id, retry_deferred=True)

    def test_execution_context_binds_request_start_version_and_lease(self):
        task_id = self.ready()
        lease = self.runtime.tasks.acquire(task_id, self.runtime.policy, lease_seconds=30)
        request = make_request("text.read", {"text": TEXT})
        context = self.runtime.tasks.begin_step(task_id, "step-1", lease, request, max_attempts=2)
        for changes in ({"request_sha256": "different"},
                        {"state_version": context["state_version"] + 1},
                        {"lease": "different"}):
            with self.assertRaises(StateError):
                self.runtime.tasks.finish_step({**context, **changes}, synthetic_defer())
        self.runtime.tasks.finish_step(context, synthetic_defer())
        self.runtime.tasks.finish(task_id, lease)
        with self.assertRaises(StateError):
            self.runtime.tasks.finish_step(context, synthetic_defer())

    def test_snapshot_hides_lease_and_default_model_proposal_is_deferred(self):
        task = self.draft()
        proposal = self.runtime.propose_model(task["id"], config=ProviderConfig())
        self.assertEqual(proposal["status"], "DEFER")
        stored = self.runtime.snapshot(task["id"])
        self.assertEqual(stored["status"], "DRAFT")
        self.assertFalse(stored["semantic_rank_promoted"])
        self.assertFalse(stored["fresh_gateway_replay_performed"])
        self.assertNotIn("lease", stored)
        self.assertNotIn("lease_until", stored)
        self.assertEqual(stored["events"][-1]["kind"], "MODEL_PROPOSAL")


if __name__ == "__main__":
    unittest.main()
