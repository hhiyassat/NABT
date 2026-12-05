"""Fixture provenance and plan-binding tests; these do not execute any owner."""
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools.agent_runtime.catalog import list_operations
from tools.agent_runtime.demos import demo_manifest, demo_steps, route_examples
from tools.agent_runtime.proposals import PLAN_SCHEMA, ProposalValidationError, validate_plan

ROOT = Path(__file__).resolve().parents[1]


class DemoFixtures(unittest.TestCase):
    def test_five_steps_keep_published_requests_and_independent_dependencies(self):
        steps = demo_steps()
        self.assertEqual([step["operation"] for step in steps], [
            "grammar.search", "agents.transport", "forward", "cognitive.lesson", "composition.analyze"])
        for step, filename in zip(steps[1:], (
                "utf16.json", "ntp_forward.json", "ntl_course_worksheet.json", "composition_arithmetic.json")):
            fixture = json.loads((ROOT / "examples/io_gateway" / filename).read_text())
            payload = fixture["payload"]["input"] if fixture["route"] == "ntp" else fixture["payload"]
            self.assertEqual(step["arguments"], payload)
            self.assertEqual(step["depends_on"], [])
            self.assertEqual(step["evidence_refs"], [])
        steps[1]["arguments"]["hex"] = "changed caller copy"
        self.assertNotEqual(demo_steps()[1]["arguments"]["hex"], "changed caller copy")

    def test_plan_is_bound_by_host_not_by_the_template(self):
        steps = demo_steps()
        self.assertTrue(all("task_id" not in step and "source_state_version" not in step for step in steps))
        candidate = {"schema_version": PLAN_SCHEMA, "task_id": "test-task", "source_state_version": 7,
                     "steps": steps}
        checked = validate_plan(candidate, task_id="test-task", state_version=7,
                                allowed_operations=list_operations(), known_refs=[])
        self.assertEqual(checked, candidate)
        with self.assertRaises(ProposalValidationError):
            validate_plan(candidate, task_id="test-task", state_version=8,
                          allowed_operations=list_operations(), known_refs=[])

    def test_no_native_mode_is_ungraded_ntl_and_does_not_execute_owners(self):
        with patch("tools.grammar_catalog.gateway.run", side_effect=AssertionError("executed gateway")), \
                patch("tools.lexical_training.teaching.run_lesson", side_effect=AssertionError("executed lesson")):
            steps = demo_steps(include_native=False)
        self.assertEqual(len(steps), 4)
        lesson = next(step["arguments"]["lesson"] for step in steps if step["operation"] == "cognitive.lesson")
        self.assertEqual(lesson, {"schema": "ntl.course-session.v1", "action": "worksheet",
                                  "focus": "integrated", "cases": ["C2", "P3"]})
        self.assertNotIn("submissions", lesson)
        with self.assertRaises(ValueError):
            demo_steps(include_native=1)

    def test_manifest_hashes_current_sources_without_measuring_execution(self):
        manifest = demo_manifest()
        self.assertEqual(manifest["scope"], "AUTHORED_FIXTURES_ONLY")
        for row in manifest["steps"]:
            self.assertEqual(row["source_sha256"], sha256((ROOT / row["source_reference"]).read_bytes()).hexdigest())
            self.assertEqual(row["execution_status"], "NOT_EXECUTED_BY_MANIFEST")
        native = [row for row in manifest["steps"] if row["native_requirements"]]
        self.assertEqual([(row["operation"], row["native_requirements"]) for row in native],
                         [("composition.analyze", ["scopedCompositionProbe"])])

    def test_fixture_map_keeps_all_routes_and_explicit_envelope_gaps(self):
        mapping = route_examples()
        self.assertEqual(set(mapping), set(list_operations()))
        self.assertIn("examples/io_gateway/ntl_course_assessment.json", mapping["cognitive.lesson"])
        self.assertIn("examples/io_gateway/ntp_bits.json", mapping["forward"])
        self.assertEqual(mapping["grammar.search"], [])
        for operation, paths in mapping.items():
            for relative in paths:
                request = json.loads((ROOT / relative).read_text())
                routed = request["payload"]["operation"] if request["route"] == "ntp" else request["route"]
                self.assertEqual(operation, routed)


if __name__ == "__main__":
    unittest.main()
