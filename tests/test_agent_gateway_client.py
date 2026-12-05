"""Admission boundaries; synthetic transport results never count as linguistics.

Set NABT_AGENT_LIVE_TESTS=1 for the real subprocess run/verify/replay gate.
The ordinary tests cover caller forgery, independent request retention, resource
failures and complete registry dispatch, without invoking expensive owner replay.
"""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.agent_runtime.catalog import coverage, list_operations
from tools.agent_runtime.gateway_client import GatewayClient, ROOT, _load, make_request
from tools.grammar_catalog.gateway_routes import ROUTES


def process(document, code=0, state="FINISHED"):
    return {"state": state, "document": deepcopy(document),
            "diagnostics": {"returncode": code, "process_status": state}}


def synthetic_result(request, status="DEFER"):
    return {"schema": "nabt.io.result.v1", "status": "EXECUTED",
            "request": deepcopy(request),
            "execution": {"owner_result": {"status": status,
                "alternatives": [{"reading": "كَتَبَ"}, {"reading": "كُتُب"}],
                "open_obligations": ["CURRENT_OCCURRENCE_EVIDENCE"]}}}


VERIFIED = {"valid": True, "status": "VERIFIED_IO_REPLAY", "semantic_rank_promoted": False}


class ClientAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.client = GatewayClient()
        self.request = make_request("grammar.search", {"query": "النفي"})

    def test_request_uses_ntp_without_caller_authority_fields(self):
        self.assertEqual(self.request, {"schema": "nabt.io.request.v1", "route": "ntp",
            "payload": {"operation": "grammar.search", "input": {"query": "النفي"}}})
        for operation, arguments in (("os.system", {}), ("ntp", {}),
                ("grammar.search", {"query": "النفي", "limit": True}),
                ("grammar.search", {"query": "النفي", "approved": True}),
                ("mantuq.source", {"source": "قال", "query": "من؟", "plan": {}, "checker": "/tmp/fake"})):
            with self.subTest(operation=operation, arguments=arguments), self.assertRaises(ValueError):
                make_request(operation, arguments)

    def test_invalid_request_never_starts_a_process(self):
        with patch.object(self.client, "_invoke") as invoke:
            answer = self.client.run(dict(self.request, approved=True))
        self.assertEqual(answer["status"], "BLOCK")
        self.assertIsNone(answer["result"])
        invoke.assert_not_called()

    def test_resource_exhaustion_is_not_a_linguistic_rejection(self):
        request = {"schema": "nabt.io.request.v1", "route": "grammar.search",
                   "payload": {"query": "x" * (3 * 1024 * 1024)}}
        answer = self.client.run(request)
        self.assertEqual(answer["status"], "DEFER")
        self.assertEqual(answer["residuals"][0]["code"], "REQUEST_RESOURCE_LIMIT")

    def test_successful_replay_preserves_deferred_owner_and_alternatives(self):
        report = synthetic_result(self.request)
        with patch.object(self.client, "_invoke", side_effect=[process(report), process(VERIFIED)]):
            answer = self.client.run(self.request)
        self.assertEqual(answer["status"], "ADMITTED")
        self.assertEqual(answer["result"], report)
        self.assertEqual(answer["result"]["execution"]["owner_result"]["status"], "DEFER")
        self.assertFalse(answer["semantic_rank_promoted"])
        self.assertEqual(answer["admission_scope"], "INDEPENDENT_GATEWAY_REPLAY_ONLY")

    def test_conflict_is_not_resolved_by_transport_acceptance(self):
        report = synthetic_result(self.request, "CONFLICT")
        with patch.object(self.client, "_invoke", side_effect=[process(report), process(VERIFIED)]):
            answer = self.client.run(self.request)
        self.assertEqual(answer["result"]["execution"]["owner_result"], report["execution"]["owner_result"])

    def test_replay_uses_original_input_when_report_changes_it(self):
        report = synthetic_result(self.request)
        report["request"]["payload"]["input"]["query"] = "forged"
        independent = []

        def invoke(action, directory, **kwargs):
            if action == "run":
                return process(report)
            independent.append(json.loads(kwargs["request_path"].read_text()))
            return process({"valid": False, "status": "REJECT", "semantic_rank_promoted": False}, 2)

        with patch.object(self.client, "_invoke", side_effect=invoke):
            answer = self.client.run(self.request)
        self.assertEqual(independent, [self.request])
        self.assertEqual(answer["status"], "BLOCK")
        self.assertIsNone(answer["result"])

    def test_missing_false_or_numeric_verification_never_admits(self):
        for result in (None, {}, {"valid": 1, "status": "VERIFIED_IO_REPLAY", "semantic_rank_promoted": False},
                       {"valid": True, "status": "PASSED", "semantic_rank_promoted": False},
                       dict(VERIFIED, semantic_rank_promoted=True)):
            with self.subTest(result=result), patch.object(self.client, "_invoke", side_effect=[
                    process(synthetic_result(self.request)), process(result)]):
                answer = self.client.run(self.request)
            self.assertEqual(answer["status"], "BLOCK")
            self.assertIsNone(answer["result"])

    def test_raw_owner_or_incomplete_result_is_not_admitted(self):
        for report in ({"status": "LICENSED"}, {"schema": "nabt.io.result.v1", "status": "RESOURCE_LIMIT"}, None):
            with self.subTest(report=report), patch.object(self.client, "_invoke", return_value=process(report)):
                answer = self.client.run(self.request)
            self.assertEqual(answer["status"], "DEFER")
            self.assertIsNone(answer["result"])

    def test_timeout_output_limit_and_missing_program_remain_deferred(self):
        for state in ("TIMEOUT", "OUTPUT_LIMIT", "UNAVAILABLE"):
            with self.subTest(state=state), patch.object(self.client, "_invoke", return_value=process(None, state=state)):
                answer = self.client.run(self.request)
            self.assertEqual(answer["status"], "DEFER")
            self.assertEqual(answer["residuals"][0]["code"], "GATEWAY_" + state)

    def test_verify_retained_receipt_requires_fresh_gateway_verification(self):
        report = synthetic_result(self.request)
        with patch.object(self.client, "_invoke", return_value=process(VERIFIED)) as invoke:
            answer = self.client.verify(self.request, report)
        self.assertEqual(invoke.call_args.args[0], "verify")
        self.assertEqual(answer["status"], "ADMITTED")
        self.assertEqual(answer["result"], report)
        with patch.object(self.client, "_invoke") as invoke:
            answer = self.client.verify(self.request, report["execution"]["owner_result"])
        self.assertEqual(answer["status"], "BLOCK")
        invoke.assert_not_called()

    def test_verifier_resource_limit_is_deferred_without_discarding_its_reason(self):
        verification = {"valid": False, "status": "RESOURCE_LIMIT", "semantic_rank_promoted": False}
        with patch.object(self.client, "_invoke", return_value=process(verification, 2)):
            answer = self.client.verify(self.request, synthetic_result(self.request))
        self.assertEqual(answer["status"], "DEFER")
        self.assertEqual(answer["verification"], verification)
        self.assertIsNone(answer["result"])

    def test_host_limits_reject_bool_nonfinite_and_other_checkout(self):
        for kwargs in ({"timeout_seconds": True}, {"timeout_seconds": float("nan")},
                       {"timeout_seconds": float("inf")}, {"max_output_bytes": True},
                       {"max_output_bytes": 0}, {"repository_root": "/tmp"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GatewayClient(**kwargs)

    def test_json_decoder_rejects_duplicate_keys_and_nonfinite_values(self):
        for raw in (b'{"valid":false,"valid":true}', b'{"x":NaN}', b'{"x":Infinity}', b'{"x":1e999}'):
            with self.assertRaises(ValueError):
                _load(raw)

    def test_fixed_process_command_does_not_inherit_model_credentials(self):
        observed = {}

        class FakeProcess:
            pid = 987654321
            returncode = 0

            def poll(self):
                return 0

            def wait(self):
                return 0

        def spawn(argv, **kwargs):
            observed.update(argv=argv, **kwargs)
            Path(argv[argv.index("--output") + 1]).write_text('{"schema":"nabt.io.catalog.v1"}')
            return FakeProcess()

        with tempfile.TemporaryDirectory() as name, patch.dict(os.environ, {"OPENAI_API_KEY": "do-not-forward", "PYTHONSTARTUP": "/tmp/bad"}), \
                patch("tools.agent_runtime.gateway_client.subprocess.Popen", side_effect=spawn), \
                patch("tools.agent_runtime.gateway_client.os.killpg"):
            result = self.client._invoke("catalog", Path(name))
        self.assertEqual(observed["argv"][1:5], ["-m", "tools.grammar_catalog", "gateway", "catalog"])
        self.assertEqual(observed["cwd"], ROOT)
        self.assertNotIn("shell", observed)
        self.assertNotIn("OPENAI_API_KEY", observed["env"])
        self.assertNotIn("PYTHONSTARTUP", observed["env"])
        self.assertEqual(result["state"], "FINISHED")

    def test_real_fixed_command_is_terminated_at_host_deadline(self):
        # The deadline is intentionally below CLI startup time. Exercise actual
        # subprocess termination, without substituting a shell or owner program.
        with tempfile.TemporaryDirectory() as name:
            response = GatewayClient(timeout_seconds=0.000001)._invoke("catalog", Path(name))
        self.assertEqual(response["state"], "TIMEOUT")
        self.assertIsNone(response["document"])
        self.assertIsNotNone(response["diagnostics"]["returncode"])


class CompleteDispatchInventoryTests(unittest.TestCase):
    def test_every_installed_route_has_an_ntp_worker(self):
        operations = set(list_operations())
        self.assertEqual(operations - {"forward", "think"}, set(ROUTES) - {"ntp"})
        self.assertNotIn("ntp", operations)
        self.assertEqual(len(operations), len(ROUTES) + 1)

    def test_catalogue_cannot_drop_or_add_a_route(self):
        for rows in ([], [{"id": "invented", "proof_families": []}]):
            with self.assertRaises(ValueError):
                coverage({"schema": "nabt.io.catalog.v1", "routes": rows}, {})

    def test_catalogue_cannot_grant_an_invented_family(self):
        rows = [{"id": name, "proof_families": list(spec[0])} for name, spec in ROUTES.items()]
        rows[0]["proof_families"].append("automatic-truth")
        with self.assertRaises(ValueError):
            coverage({"schema": "nabt.io.catalog.v1", "routes": rows}, {})


@unittest.skipUnless(os.environ.get("NABT_AGENT_LIVE_TESTS") == "1", "explicit live subprocess admission gate")
class RealGatewayClientTests(unittest.TestCase):
    def test_transport_roundtrip_real_boundary_and_tampered_receipt(self):
        # Independent oracle: literal UTF-8 bytes must retain the exact Arabic
        # text, including its combining marks and CRLF. No learned semantics.
        text = "كَتَبَ\r\n"
        request = make_request("agents.transport", {"source_id": "agent_client_oracle",
            "encoding": "utf-8", "hex": text.encode("utf-8").hex()})
        client = GatewayClient()
        answer = client.run(request)
        self.assertEqual(answer["status"], "ADMITTED", answer)
        report = answer["result"]
        owner = report["execution"]["owner_result"]
        # NTP preserves the original owner's result and records observations in
        # sibling fields. Select that explicit owner, not an arbitrary string.
        if "owner_result" in owner:
            owner = owner["owner_result"]
        self.assertEqual(owner["utf8"]["text"], text)
        self.assertEqual(owner["utf8"]["hex"], text.encode("utf-8").hex())
        self.assertTrue(answer["verification"]["valid"])
        changed = deepcopy(report)
        changed["execution"]["owner_result"]["unearned_license"] = True
        rejected = client.verify(request, changed)
        self.assertEqual(rejected["status"], "BLOCK", rejected)
        self.assertIsNone(rejected["result"])


if __name__ == "__main__":
    unittest.main()
