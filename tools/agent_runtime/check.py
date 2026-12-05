"""Replay one retained fixture for every installed NTP operation.

This checks routing and gateway admission on authored cases. Owner decisions,
including DEFER, CONFLICT, partial acquisition and unavailable neural models,
remain unchanged. It does not certify Arabic completeness or learner mastery.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import time

from tools.evidence_lifecycle_v1 import strict_loads

from . import __version__
from .catalog import list_operations
from .gateway_client import GatewayClient, make_request
from .runtime import owner_observations


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PATH = ROOT / "examples/agent_runtime/operation_fixtures.json"
FIXTURE_SCHEMA = "nabt.agent.operation-fixtures.v1"
CHECK_SCHEMA = "nabt.agent.operation-check.v1"
CASE_SCHEMA = "nabt.agent.operation-check-case.v1"
SCOPE = "ONE_EXISTING_FIXTURE_PER_INSTALLED_OPERATION_NOT_ARABIC_COMPLETENESS"
MAX_FIXTURE_BYTES = 1024 * 1024


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def _digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _source_path(relative):
    if type(relative) is not str or not relative or Path(relative).is_absolute():
        raise ValueError("Invalid installed fixture source reference")
    path = ROOT / relative
    if path.is_symlink() or not path.resolve().is_relative_to(ROOT) or not path.is_file():
        raise ValueError("Fixture source does not resolve inside the installed checkout")
    return path


def load_fixtures():
    """Load only the versioned installed fixture; no caller-selectable script."""
    with FIXTURE_PATH.open("rb") as stream:
        raw = stream.read(MAX_FIXTURE_BYTES + 1)
    value = strict_loads(raw, maximum_bytes=MAX_FIXTURE_BYTES)
    if (type(value) is not dict
            or set(value) != {"schema", "base_commit", "scope", "count", "cases"}
            or value["schema"] != FIXTURE_SCHEMA or value["scope"] != SCOPE
            or type(value["base_commit"]) is not str or len(value["base_commit"]) != 40
            or any(c not in "0123456789abcdef" for c in value["base_commit"])
            or type(value["count"]) is not int or type(value["cases"]) is not list
            or value["count"] != len(value["cases"])):
        raise ValueError("Invalid installed operation fixture manifest")
    seen = set()
    source_cache = {}
    for case in value["cases"]:
        if (type(case) is not dict
                or set(case) != {"id", "operation", "arguments", "request", "source_refs", "source_sha256"}
                or type(case["id"]) is not str or case["id"] != case["operation"]
                or case["id"] in seen
                or type(case["source_refs"]) is not list or not case["source_refs"]
                or any(type(ref) is not str or not ref for ref in case["source_refs"])
                or type(case["source_sha256"]) is not dict):
            raise ValueError("Invalid or repeated installed operation fixture")
        seen.add(case["id"])
        if make_request(case["operation"], case["arguments"]) != case["request"]:
            raise ValueError("Fixture independent request does not match its retained arguments")
        paths = {ref.split("::", 1)[0] for ref in case["source_refs"]}
        if paths != set(case["source_sha256"]):
            raise ValueError("Fixture source hash inventory differs from its references")
        for relative in paths:
            if relative not in source_cache:
                source_cache[relative] = sha256(_source_path(relative).read_bytes()).hexdigest()
            if case["source_sha256"][relative] != source_cache[relative]:
                raise ValueError("Installed fixture source changed: " + relative)
    if seen != set(list_operations()):
        raise ValueError("Installed fixtures do not cover exactly the installed NTP operations")
    return value


def _context(fixtures):
    """Bind the checker, fixtures and source contracts without issuing a proof."""
    sources = {str(path.relative_to(ROOT)) for path in Path(__file__).parent.glob("*.py")}
    sources.update({"tools/grammar_catalog/gateway.py", "tools/grammar_catalog/gateway_routes.py",
                    "tools/grammar_catalog/ntp.py", "integrations/current_proof_references.mk",
                    str(FIXTURE_PATH.relative_to(ROOT))})
    sources.update(path for case in fixtures["cases"] for path in case["source_sha256"])
    source_hashes = {relative: sha256(_source_path(relative).read_bytes()).hexdigest()
                     for relative in sorted(sources)}
    native = ROOT / "formal/.lake/build/bin"
    # Native availability/size are observations only. Actual binary identities
    # are bound by the official gateway snapshot in each complete result.
    native_inventory = [{"name": path.name, "bytes": path.stat().st_size,
                         "executable": os.access(path, os.X_OK)}
                        for path in sorted(native.glob("*")) if path.is_file()]
    context = {"checker_version": __version__, "checker_schema": CHECK_SCHEMA,
               "source_sha256": source_hashes, "native_availability": native_inventory,
               "native_identity_authority": "OFFICIAL_GATEWAY_RESULT_SNAPSHOT"}
    return {**context, "context_sha256": _digest(context)}


def _owner(envelope):
    execution = envelope.get("execution") if type(envelope) is dict else None
    owner = execution.get("owner_result") if type(execution) is dict else None
    if type(owner) is dict and owner.get("schema") == "nabt.ntp-result.v1":
        owner = owner.get("owner_result")
    return owner if type(owner) is dict else {}


def observed_result(wrapper):
    """Select observed fields without inventing a missing owner's status."""
    if type(wrapper) is not dict:
        raise ValueError("Expected gateway client result")
    result = wrapper.get("result")
    verification = wrapper.get("verification")
    owner = _owner(result)
    residuals = wrapper.get("residuals", [])
    return {
        "admission_status": wrapper.get("status"),
        "verification_status": verification.get("status") if type(verification) is dict else None,
        "gateway_snapshot_sha256": result.get("snapshot_sha256") if type(result) is dict else None,
        "owner_status": owner.get("status"), "owner_schema": owner.get("schema"),
        "residual_codes": [row.get("code") if type(row) is dict else row for row in residuals],
        "owner_observations": owner_observations(result) if type(result) is dict else None,
    }


def _output_directory(output_dir):
    output = Path(output_dir).expanduser().resolve()
    # Outputs in the source tree would change gateway snapshots during replay.
    # Repository-local execution records belong under ignored artifacts/.
    if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / "artifacts"):
        raise ValueError("Use artifacts/ or a directory outside the checkout for check results")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Check output directory must be new or empty; prior results are retained")
    output.mkdir(parents=True, exist_ok=True)
    return output


def run_checks(output_dir, max_workers=2):
    """Execute the fixed installed fixture set through gateway run and verify.

    Each case keeps its complete request/wrapper. This call never executes a
    caller-provided checker script or mutates the installed fixtures. The host
    chooses an empty output directory and at most two concurrent workers.
    """
    if type(max_workers) is not int or not 1 <= max_workers <= 2:
        raise ValueError("Operation checks allow one or two host workers")
    fixtures = load_fixtures()
    before = _context(fixtures)
    output = _output_directory(output_dir)
    retained_manifest = _json_bytes(fixtures)
    (output / "fixtures.json").write_bytes(retained_manifest)
    (output / "context.json").write_bytes(_json_bytes(before))
    started = datetime.now(timezone.utc).isoformat()
    clock = time.monotonic()

    def execute(case):
        began = time.monotonic()
        request = case["request"]
        error = None
        try:
            wrapper = GatewayClient().run(request)
            observed = observed_result(wrapper)
        except Exception as caught:
            # A harness failure is recorded separately; it is not converted into
            # an invented NABT/owner status or a linguistic judgment.
            wrapper = None
            observed = {"admission_status": None, "verification_status": None,
                        "owner_status": None, "owner_schema": None,
                        "gateway_snapshot_sha256": None, "residual_codes": [],
                        "owner_observations": None}
            error = {"type": type(caught).__name__, "message": str(caught)[:4096]}
        record = {"schema": CASE_SCHEMA, "operation": case["operation"],
                  "independent_request": request, "request_sha256": _digest(request),
                  "source_refs": case["source_refs"], "source_sha256": case["source_sha256"],
                  "checker_context_sha256": before["context_sha256"],
                  "gateway_client_result": wrapper, "harness_error": error}
        raw = _json_bytes(record)
        filename = case["id"].replace(".", "_") + ".json"
        with (output / filename).open("xb") as stream:
            stream.write(raw)
        return {"operation": case["operation"], **observed,
                "harness_error": error, "elapsed_seconds": round(time.monotonic() - began, 3),
                "record_file": filename, "record_sha256": sha256(raw).hexdigest()}

    rows = []
    with (output / "progress.jsonl").open("x", encoding="utf-8") as progress:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(execute, case) for case in fixtures["cases"]]
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                progress.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                progress.flush()
    after = _context(fixtures)
    stable = before["context_sha256"] == after["context_sha256"]
    snapshots = sorted({row["gateway_snapshot_sha256"] for row in rows
                        if type(row["gateway_snapshot_sha256"]) is str})
    observed_admissions = Counter(row["admission_status"] for row in rows
                                  if type(row["admission_status"]) is str)
    owner_statuses = Counter(row["owner_status"] for row in rows if type(row["owner_status"]) is str)
    harness_errors = sum(row["harness_error"] is not None for row in rows)
    summary = {
        "schema": CHECK_SCHEMA, "scope": SCOPE, "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.monotonic() - clock, 3), "max_workers": max_workers,
        "output_directory": str(output), "fixture_count": fixtures["count"], "case_count": len(rows),
        "fixture_file": str(FIXTURE_PATH.relative_to(ROOT)),
        "retained_fixture_sha256": sha256(retained_manifest).hexdigest(),
        "checker_context": before, "context_unchanged": stable,
        "final_context_sha256": after["context_sha256"], "gateway_snapshot_sha256s": snapshots,
        "admission_counts": dict(sorted(observed_admissions.items())),
        "owner_status_counts": dict(sorted(owner_statuses.items())),
        "owner_status_absent_count": sum(row["owner_status"] is None for row in rows),
        "harness_error_count": harness_errors,
        "all_gateway_admitted": (stable and len(snapshots) == 1 and harness_errors == 0
                                 and len(rows) == fixtures["count"]
                                 and all(row["admission_status"] == "ADMITTED"
                                         and row["verification_status"] == "VERIFIED_IO_REPLAY" for row in rows)),
        "rows": sorted(rows, key=lambda row: row["operation"]),
        "semantic_completeness_claimed": False, "learner_mastery_established": False,
        "limits": ["One authored input per operation does not cover every payload schema or all Arabic.",
                   "ADMITTED means gateway replay, not that every nested owner resolved its question.",
                   "Missing owner status remains null; no success status is invented.",
                   "Full owner alternatives and obligations remain in the retained result files.",
                   "A changed checker/source context prevents an all-admitted run-level claim."],
    }
    with (output / "summary.json").open("xb") as stream:
        stream.write(_json_bytes(summary))
    return summary

