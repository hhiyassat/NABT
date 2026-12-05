"""Host-authored demonstrations reusing the installed examples without promotion.

The template has no executable task identity. The host must bind its steps to
the task's current identity/version and validate/admit each request normally.
Published examples demonstrate contract usage, not independent empirical truth,
complete Arabic coverage, learner mastery, or that a native owner is available.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from tools.evidence_lifecycle_v1 import strict_loads

from .catalog import list_operations

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "examples/agent_runtime/demo_plan.json"
MAX_FIXTURE_BYTES = 1_048_576


def _read(path):
    if not path.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Fixture resolves outside this checkout")
    with path.open("rb") as stream:
        raw = stream.read(MAX_FIXTURE_BYTES + 1)
    return strict_loads(raw, maximum_bytes=MAX_FIXTURE_BYTES), sha256(raw).hexdigest()


def _local_path(relative):
    if type(relative) is not str or not relative:
        raise ValueError("Invalid host fixture reference")
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
        raise ValueError("Fixture must be an existing file in this checkout")
    return path


def _operation(request):
    if (type(request) is not dict or set(request) != {"schema", "route", "payload"}
            or request["schema"] != "nabt.io.request.v1" or type(request["payload"]) is not dict):
        raise ValueError("Expected a published gateway request fixture")
    if request["route"] == "ntp":
        if set(request["payload"]) != {"operation", "input"}:
            raise ValueError("Unexpected NTP fixture fields")
        operation, arguments = request["payload"]["operation"], request["payload"]["input"]
    else:
        operation, arguments = request["route"], request["payload"]
    if type(operation) is not str or operation not in list_operations() or type(arguments) is not dict:
        raise ValueError("Fixture operation is not installed")
    return operation, deepcopy(arguments)


def _load_template():
    template, digest = _read(TEMPLATE)
    if (type(template) is not dict or set(template) != {"schema", "scope", "task_binding", "steps"}
            or template["schema"] != "nabt.agent.demo-template.v1"
            or template["scope"] != "AUTHORED_FIXTURES_ONLY"
            or template["task_binding"] != "HOST_SUPPLIES_CURRENT_TASK_ID_AND_STATE_VERSION"
            or type(template["steps"]) is not list or not 4 <= len(template["steps"]) <= 6):
        raise ValueError("Invalid installed demo template")
    return template, digest


def _selected(include_native):
    if type(include_native) is not bool:
        raise ValueError("include_native must be a Boolean host option")
    template, _ = _load_template()
    result = []
    seen = set()
    for entry in template["steps"]:
        if type(entry) is not dict:
            raise ValueError("Invalid installed demo step")
        required = {"id", "native_requirements"}
        expected = required | ({"fixture"} if "fixture" in entry else
                               {"operation", "arguments", "source_reference"})
        if (type(entry) is not dict or set(entry) != expected or type(entry["id"]) is not str
                or not entry["id"] or entry["id"] in seen
                or type(entry["native_requirements"]) is not list
                or any(type(name) is not str or not name for name in entry["native_requirements"])):
            raise ValueError("Invalid installed demo step")
        seen.add(entry["id"])
        if entry["native_requirements"] and not include_native:
            continue
        if "fixture" in entry:
            path = _local_path(entry["fixture"])
            request, digest = _read(path)
            operation, arguments = _operation(request)
            reference = entry["fixture"]
        else:
            reference = entry["source_reference"]
            path = _local_path(reference)
            digest = sha256(path.read_bytes()).hexdigest()
            operation, arguments = _operation({"schema": "nabt.io.request.v1",
                                               "route": entry["operation"], "payload": entry["arguments"]})
        result.append((entry, operation, arguments, reference, digest))
    return result


def demo_steps(include_native=True):
    """Return four portable steps plus one optional native-bound arithmetic step.

    Their original requests are independent; there is no manufactured evidence
    dependency. The NTL step is an ungraded worksheet, not a mastery assessment.
    No gateway execution, native probing, learning, or model call occurs here.
    """
    return [{"id": entry["id"], "operation": operation, "arguments": arguments,
             "input_refs": [], "evidence_refs": [], "depends_on": []}
            for entry, operation, arguments, _, _ in _selected(include_native)]


def demo_manifest(include_native=True):
    """Describe actual source files without converting references into test runs."""
    _, digest = _load_template()
    return {"schema": "nabt.agent.demo-manifest.v1", "scope": "AUTHORED_FIXTURES_ONLY",
            "template": str(TEMPLATE.relative_to(ROOT)), "template_sha256": digest,
            "task_binding": "HOST_SUPPLIES_CURRENT_TASK_ID_AND_STATE_VERSION",
            "steps": [{"id": entry["id"], "operation": operation, "source_reference": reference,
                       "source_sha256": source_digest, "native_requirements": entry["native_requirements"],
                       "execution_status": "NOT_EXECUTED_BY_MANIFEST"}
                      for entry, operation, _, reference, source_digest in _selected(include_native)],
            "limits": ["Examples are authored inputs, not empirical attestations.",
                       "An NTL worksheet does not grade answers or establish learner mastery.",
                       "Missing native arithmetic verification must remain unresolved in the owner result.",
                       "NTP neural observations carry no replacement semantic authority.",
                       "The runtime must admit each result using its independently retained gateway request."]}


def route_examples():
    """Map every operation to published gateway-envelope JSON examples, with gaps.

    An empty list means no such envelope file was found, not that the owner has
    no tests, raw input fixtures or implementation. No files are executed.
    """
    mapping = {operation: [] for operation in list_operations()}
    for path in sorted((ROOT / "examples").rglob("*.json")):
        try:
            request, _ = _read(path)
        except (ValueError, UnicodeError):
            # Non-gateway data in examples may use a different JSON vocabulary.
            continue
        if type(request) is not dict or request.get("schema") != "nabt.io.request.v1":
            continue
        operation, _ = _operation(request)
        mapping[operation].append(str(path.relative_to(ROOT)))
    return mapping
