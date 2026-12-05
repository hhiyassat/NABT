"""Cheap fixture/admission-report checks; no repeated native owner execution."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.agent_runtime import check
from tools.agent_runtime.catalog import list_operations
from tools.grammar_catalog.gateway import validate_request


class OperationFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixtures = check.load_fixtures()

    def test_exact_installed_operation_coverage_and_independent_requests(self):
        cases = self.fixtures["cases"]
        self.assertEqual(len(cases), 35)
        self.assertEqual(len({row["operation"] for row in cases}), len(cases))
        self.assertEqual({row["operation"] for row in cases}, set(list_operations()))
        for row in cases:
            with self.subTest(operation=row["operation"]):
                self.assertEqual(row["request"], validate_request(row["request"]))
                self.assertEqual(row["request"]["route"], "ntp")
                self.assertEqual(row["request"]["payload"],
                                 {"operation": row["operation"], "input": row["arguments"]})

    def test_fixture_source_references_are_local_and_pinned(self):
        for row in self.fixtures["cases"]:
            paths = {ref.split("::", 1)[0] for ref in row["source_refs"]}
            self.assertEqual(set(row["source_sha256"]), paths)
            for relative in paths:
                self.assertTrue((check.ROOT / relative).is_file())
                self.assertEqual(len(row["source_sha256"][relative]), 64)

    def _write_manifest(self, directory, manifest):
        path = Path(directory) / "fixtures.json"
        path.write_text(json.dumps(manifest, ensure_ascii=False))
        return path

    def test_missing_repeated_or_unknown_operation_rejected(self):
        missing = deepcopy(self.fixtures)
        missing["cases"].pop()
        missing["count"] -= 1
        repeated = deepcopy(self.fixtures)
        repeated["cases"][0] = deepcopy(repeated["cases"][1])
        unknown = deepcopy(self.fixtures)
        unknown["cases"][0]["operation"] = "os.system"
        for value in (missing, repeated, unknown):
            with self.subTest(value=value["cases"][0]["operation"]), tempfile.TemporaryDirectory() as name:
                path = self._write_manifest(name, value)
                with patch.object(check, "FIXTURE_PATH", path), self.assertRaises(ValueError):
                    check.load_fixtures()

    def test_changed_request_or_reference_hash_cannot_reuse_fixture_identity(self):
        changed_input = deepcopy(self.fixtures)
        changed_input["cases"][0]["request"]["payload"]["input"] = {}
        changed_source = deepcopy(self.fixtures)
        first = changed_source["cases"][0]["source_sha256"]
        first[next(iter(first))] = "0" * 64
        for value in (changed_input, changed_source):
            with tempfile.TemporaryDirectory() as name:
                path = self._write_manifest(name, value)
                with patch.object(check, "FIXTURE_PATH", path), self.assertRaises(ValueError):
                    check.load_fixtures()

    def test_caller_checker_field_is_not_accepted_in_manifest(self):
        value = deepcopy(self.fixtures)
        value["checker"] = "/tmp/approve.py"
        with tempfile.TemporaryDirectory() as name:
            path = self._write_manifest(name, value)
            with patch.object(check, "FIXTURE_PATH", path), self.assertRaises(ValueError):
                check.load_fixtures()

    def test_host_worker_budget_is_not_boolean_or_unbounded(self):
        with tempfile.TemporaryDirectory() as name:
            for workers in (True, 0, 3, -1, "2"):
                with self.subTest(workers=workers), self.assertRaises(ValueError):
                    check.run_checks(Path(name) / "results", max_workers=workers)

    def test_prior_results_and_snapshot_bound_source_directories_are_protected(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            (path / "retained.json").write_text("original")
            with self.assertRaises(ValueError):
                check._output_directory(path)
            self.assertEqual((path / "retained.json").read_text(), "original")
        for path in (check.ROOT, check.ROOT / "tools/agent_runtime/check-results",
                     check.ROOT / "docs/check-results", check.ROOT / "examples/check-results"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                check._output_directory(path)


class ObservedOwnerStatusTests(unittest.TestCase):
    def wrapper(self, owner):
        return {"status": "ADMITTED", "verification": {"status": "VERIFIED_IO_REPLAY"},
                "result": {"snapshot_sha256": "s", "execution": {"owner_result": {
                    "schema": "nabt.ntp-result.v1", "owner_result": owner}}}, "residuals": []}

    def test_missing_status_is_null_instead_of_an_invented_pass(self):
        row = check.observed_result(self.wrapper({"schema": "transport", "roundtrip_checked": True}))
        self.assertIsNone(row["owner_status"])
        self.assertEqual(row["admission_status"], "ADMITTED")

    def test_ambiguity_conflict_and_unavailable_models_keep_their_statuses(self):
        for status in ("DEFER", "CONFLICT", "MODEL_UNAVAILABLE", "PARTIAL_ACQUISITION", "PROPOSED"):
            with self.subTest(status=status):
                row = check.observed_result(self.wrapper({"schema": "owner", "status": status}))
                self.assertEqual(row["owner_status"], status)
                self.assertEqual(row["admission_status"], "ADMITTED")

    def test_nested_defer_is_retained_in_navigation_even_when_owner_executed(self):
        row = check.observed_result(self.wrapper({"status": "EXECUTED", "nested": {"status": "DEFER"}}))
        self.assertEqual(row["owner_status"], "EXECUTED")
        self.assertIn("DEFER", [item["value"] for item in row["owner_observations"]["items"]])

    def test_failed_admission_does_not_invent_owner_or_verification_status(self):
        row = check.observed_result({"status": "DEFER", "result": None, "verification": None,
                                     "residuals": [{"code": "GATEWAY_TIMEOUT"}]})
        self.assertEqual(row["admission_status"], "DEFER")
        self.assertIsNone(row["owner_status"])
        self.assertIsNone(row["verification_status"])
        self.assertEqual(row["residual_codes"], ["GATEWAY_TIMEOUT"])


class RetainedCheckOutputTests(unittest.TestCase):
    def test_transport_failures_and_full_records_are_not_collapsed_into_pass(self):
        class Transport:
            def run(self, request):
                operation = request["payload"]["operation"]
                if operation == "forward":
                    raise OSError("simulated process loss")
                return {"status": "ADMITTED", "verification": {"valid": True, "status": "VERIFIED_IO_REPLAY"},
                        "residuals": [], "result": {"schema": "nabt.io.result.v1", "snapshot_sha256": "one",
                            "execution": {"owner_result": {"schema": "nabt.ntp-result.v1",
                                "owner_result": {"status": "DEFER", "alternatives": ["a", "b"]}}}}}

        with tempfile.TemporaryDirectory() as name, \
                patch.object(check, "GatewayClient", Transport), \
                patch.object(check, "_context", return_value={"context_sha256": "stable"}):
            summary = check.run_checks(name)
            self.assertEqual(summary["case_count"], 35)
            self.assertEqual(summary["admission_counts"], {"ADMITTED": 34})
            self.assertEqual(summary["owner_status_counts"], {"DEFER": 34})
            self.assertEqual(summary["harness_error_count"], 1)
            self.assertEqual(summary["owner_status_absent_count"], 1)
            self.assertFalse(summary["all_gateway_admitted"])
            self.assertFalse(summary["semantic_completeness_claimed"])
            for row in summary["rows"]:
                record = json.loads((Path(name) / row["record_file"]).read_text())
                self.assertEqual(record["independent_request"]["payload"]["operation"], row["operation"])
                if row["operation"] == "forward":
                    self.assertIsNone(row["admission_status"])
                    self.assertEqual(row["harness_error"]["type"], "OSError")
                else:
                    owner = record["gateway_client_result"]["result"]["execution"]["owner_result"]["owner_result"]
                    self.assertEqual(owner["alternatives"], ["a", "b"])
            with self.assertRaises(ValueError):
                check.run_checks(name)


if __name__ == "__main__":
    unittest.main()
