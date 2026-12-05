"""Bounded task proposals; structural validation grants no execution authority.

The progressive curriculum in ``tools.lexical_training.agent_plan`` remains the
owner of learning profiles. This module addresses a different obligation: bind
one executable task plan to the host's current task/version/reference inventory.
Owner argument validation and NABT admission still belong to the I/O gateway.
"""
from __future__ import annotations

from copy import deepcopy
from collections.abc import Iterable, Mapping

from tools.evidence_lifecycle_v1 import _encoded, strict_loads

PLAN_SCHEMA = "nabt.agent.plan.v1"
MAX_PLAN_BYTES = 512 * 1024
MAX_STEPS = 64
MAX_REFS = 512


class ProposalValidationError(ValueError):
    """An untrusted proposal does not match the host's task contract."""


def _identifier(value, label):
    if (type(value) is not str or not value.strip()
            or len(value.encode("utf-8")) > 512):
        raise ProposalValidationError(f"Invalid {label}")
    return value


def _strings(value, label, maximum=MAX_REFS):
    if type(value) is not list or len(value) > maximum:
        raise ProposalValidationError(f"Invalid {label} list")
    for item in value:
        _identifier(item, label)
    if len(value) != len(set(value)):
        raise ProposalValidationError(f"Duplicate {label}")
    return value


def operation_names(operations: Iterable[str] | Mapping) -> set[str]:
    """Read host-supplied names, not an allow-list supplied by the model."""
    if isinstance(operations, (str, bytes)):
        raise ProposalValidationError("Host operations must be a collection")
    try:
        names = list(operations)
    except TypeError as error:
        raise ProposalValidationError("Host operations must be a collection") from error
    _strings(names, "host operation", maximum=1024)
    return set(names)


def load_plan(raw):
    """Reuse the installed strict JSON parser (duplicate keys are rejected)."""
    try:
        return strict_loads(raw, maximum_bytes=MAX_PLAN_BYTES)
    except (TypeError, ValueError, OverflowError, RecursionError) as error:
        raise ProposalValidationError("Invalid bounded plan JSON") from error


def validate_plan(candidate, *, task_id, state_version, allowed_operations,
                  known_refs, max_steps=16):
    """Return a detached canonical candidate; this is not an ALLOW decision.

    References must already be independently retained by the host. Dependencies
    name earlier steps, so there are no cyclic or forward execution obligations.
    No string substitution, expression evaluation, imports or commands occur.
    """
    try:
        _encoded(candidate, MAX_PLAN_BYTES)
        _identifier(task_id, "host task identity")
        if type(state_version) is not int or not 0 <= state_version <= 2**53 - 1:
            raise ProposalValidationError("Invalid host state version")
        if type(max_steps) is not int or not 1 <= max_steps <= MAX_STEPS:
            raise ProposalValidationError("Invalid host step budget")
        names = operation_names(allowed_operations)
        if isinstance(known_refs, (str, bytes)):
            raise ProposalValidationError("Host references must be a collection")
        references = set(_strings(list(known_refs), "host reference"))
        if (type(candidate) is not dict or set(candidate) != {
                "schema_version", "task_id", "source_state_version", "steps"}
                or candidate["schema_version"] != PLAN_SCHEMA):
            raise ProposalValidationError("Invalid task plan fields/schema")
        if candidate["task_id"] != task_id or type(candidate["task_id"]) is not str:
            raise ProposalValidationError("Task identity mismatch")
        if (type(candidate["source_state_version"]) is not int
                or candidate["source_state_version"] != state_version):
            raise ProposalValidationError("Stale or invalid source state version")
        steps = candidate["steps"]
        if type(steps) is not list or not 1 <= len(steps) <= max_steps:
            raise ProposalValidationError("Plan step budget exceeded or empty")
        seen = set()
        fields = {"id", "operation", "arguments", "input_refs", "evidence_refs", "depends_on"}
        for step in steps:
            if type(step) is not dict or set(step) != fields:
                raise ProposalValidationError("Invalid step fields")
            name = _identifier(step["id"], "step identity")
            if name in seen:
                raise ProposalValidationError("Duplicate step identity")
            operation = _identifier(step["operation"], "operation")
            if operation not in names:
                raise ProposalValidationError("Operation outside host inventory")
            if type(step["arguments"]) is not dict:
                raise ProposalValidationError("Arguments must be a JSON object")
            for field in ("input_refs", "evidence_refs"):
                refs = _strings(step[field], field)
                if not set(refs) <= references:
                    raise ProposalValidationError("Unretained input/evidence reference")
            dependencies = _strings(step["depends_on"], "dependency", maximum=MAX_STEPS)
            if not set(dependencies) <= seen:
                raise ProposalValidationError("Dependency is not an earlier step")
            seen.add(name)
        return deepcopy(candidate)
    except ProposalValidationError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError, UnicodeError) as error:
        raise ProposalValidationError("Invalid bounded plan value") from error


def offline_plan(*, task_id, state_version, operation, arguments,
                 input_refs=(), evidence_refs=(), step_id="step-1"):
    """Author an explicit one-operation candidate without pretending to infer intent.

    The caller must still validate it against the host inventory and send it to
    the governor. This helper has no permission, provider, or execution state.
    """
    input_refs, evidence_refs = list(input_refs), list(evidence_refs)
    plan = {"schema_version": PLAN_SCHEMA, "task_id": task_id,
            "source_state_version": state_version, "steps": [{
                "id": step_id, "operation": operation, "arguments": arguments,
                "input_refs": input_refs, "evidence_refs": evidence_refs,
                "depends_on": []}]}
    return validate_plan(plan, task_id=task_id, state_version=state_version,
                         allowed_operations=[operation],
                         known_refs=set(input_refs) | set(evidence_refs))


def plan_json_schema(allowed_operations, max_steps=16):
    """Prompt shape only; local validation remains mandatory after generation."""
    names = sorted(operation_names(allowed_operations))
    strings = {"type": "array", "items": {"type": "string"}, "uniqueItems": True,
               "maxItems": MAX_REFS}
    return {"type": "object", "additionalProperties": False,
        "required": ["schema_version", "task_id", "source_state_version", "steps"],
        "properties": {
            "schema_version": {"const": PLAN_SCHEMA},
            "task_id": {"type": "string"},
            "source_state_version": {"type": "integer", "minimum": 0},
            "steps": {"type": "array", "minItems": 1, "maxItems": max_steps,
                "items": {"type": "object", "additionalProperties": False,
                    "required": ["id", "operation", "arguments", "input_refs",
                                 "evidence_refs", "depends_on"],
                    "properties": {
                        "id": {"type": "string"},
                        "operation": {"type": "string", "enum": names},
                        "arguments": {"type": "object"},
                        "input_refs": deepcopy(strings),
                        "evidence_refs": deepcopy(strings),
                        "depends_on": {**deepcopy(strings), "maxItems": MAX_STEPS}}}}}}
