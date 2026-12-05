"""Complete dispatch inventory derived from installed gateway/agent owners.

This is routing/navigation metadata, not a second theorem catalogue, mastery
certificate, or a claim that every Arabic input can be resolved. Existing
progressive profiles and their obligations are retained with their own IDs.
"""
from __future__ import annotations

from copy import deepcopy


def list_operations():
    """All installed NTP operation names, including forward and think."""
    from tools.grammar_catalog.gateway_routes import ROUTES

    # These two names are the fixed public cases of ntp.validate. All remaining
    # cases are delegated by that owner to the existing gateway route table.
    return tuple(sorted((set(ROUTES) - {"ntp"}) | {"forward", "think"}))


def coverage(gateway_catalog=None, progressive_report=None):
    """Derive routing coverage and retain unmeasured semantic/native limits.

    Optional reports are host-supplied inputs for tests/inspection, never model
    credentials. Actual execution validates the installed owner independently.
    """
    from tools.grammar_catalog.gateway_routes import ROUTES
    from tools.lexical_training.agent_plan import build_report
    from .gateway_client import GatewayClient

    catalog = GatewayClient().catalog() if gateway_catalog is None else deepcopy(gateway_catalog)
    profiles = build_report() if progressive_report is None else deepcopy(progressive_report)
    if type(catalog) is not dict or catalog.get("schema") != "nabt.io.catalog.v1":
        raise ValueError("Expected the installed gateway catalogue")
    rows = catalog.get("routes")
    if (type(rows) is not list or any(type(r) is not dict or type(r.get("id")) is not str for r in rows)
            or len({r["id"] for r in rows}) != len(rows)
            or {r["id"] for r in rows} != set(ROUTES)):
        raise ValueError("Gateway catalogue does not exactly match installed routes")
    for row in rows:
        if row.get("proof_families") != list(ROUTES[row["id"]][0]):
            raise ValueError("Gateway family references differ from installed owner")
    if (type(profiles) is not dict or profiles.get("schema") != "nabt.progressive-agent-report.v1"
            or profiles.get("semantic_authority") != "NONE"):
        raise ValueError("Expected the existing progressive agent navigation report")
    links = catalog["proof_test_links"]
    families = {f["family"]: f for f in links["family_test_links"]}
    by_route = {r["id"]: r for r in rows}
    operations = []
    for operation in list_operations():
        owner = "text.read" if operation == "think" else operation
        proof_families = (["identity", "transition-law"] if operation == "forward"
                          else by_route[owner]["proof_families"])
        modules = {m for f in proof_families for m in families[f]["modules"]}
        related = [p for p in profiles["profiles"] if modules.intersection(p["owner_modules"])]
        # A catalogue link is not a certified execution edge or a satisfied
        # prerequisite. The runtime must use the official gateway for each task.
        if operation in ("forward", "think"):
            contract = {"validator": "tools.grammar_catalog.ntp.validate",
                        "source": "tools/grammar_catalog/ntp.py",
                        "description": "Exact owner validation, including text/packed_hex alternatives"}
        else:
            contract = {"validator": "tools.grammar_catalog.gateway_routes.validate",
                        "required_outer_fields": list(ROUTES[operation][1]),
                        "optional_outer_fields": list(ROUTES[operation][2]),
                        "owner_validates_inner_schema": True}
        native = {}
        for profile in related:
            for check in profile["native_checks"]:
                native[check["target"]] = deepcopy(check)
        operations.append({
            "id": operation, "worker_id": "nabt:" + operation,
            "gateway_route": "ntp", "owner_route": owner,
            "input_contract": contract, "proof_family_refs": list(proof_families),
            "related_profile_ids": [p["id"] for p in related],
            "profile_link_scope": "RELATED_OWNER_MODULE_NAVIGATION_ONLY",
            "related_native_checks": [native[key] for key in sorted(native)],
            "dispatch_coverage": "INSTALLED_FIXED_NTP_DISPATCH",
            "execution_status": "NOT_EXECUTED_BY_INVENTORY",
            "semantic_coverage": "REQUIRES_CURRENT_INPUT_AND_OWNER_EVIDENCE",
        })
    profile_fields = ("id", "label_ar", "parent_agent_id", "phase", "prerequisites",
                      "objective_ids", "exit_obligation_ar", "topics", "owner_modules",
                      "runtime_paths", "native_checks", "open_obligations",
                      "training_status", "application_license_granted")
    curriculum = links.get("curriculum_links") or {}
    return {
        "schema": "nabt.agent.coverage.v1", "authority": "DERIVED_DISPATCH_NAVIGATION_ONLY",
        "source": {"gateway_schema": catalog["schema"], "policy": catalog["policy"],
                   "proof_test_links_sha256": links["links_sha256"],
                   "proof_catalogue": deepcopy(links["catalogue"]),
                   "progressive_plan_sha256": profiles["plan_sha256"],
                   "progressive_framework_sha256": profiles["framework_sha256"]},
        "counts": {"gateway_routes": len(rows), "ntp_operations": len(operations),
                   "progressive_profiles": len(profiles["profiles"]),
                   "requested_topics": profiles["counts"]["requested_topics"]},
        "gateway_routes": deepcopy(rows), "operations": operations,
        "progressive_profiles": [{k: deepcopy(p[k]) for k in profile_fields if k in p}
                                 for p in profiles["profiles"]],
        "progressive_prerequisite_order": list(profiles["prerequisite_order"]),
        "ntl_framework": deepcopy(curriculum.get("ntl_framework")),
        "open_obligations": deepcopy(links["open_obligations"]),
        "test_execution_performed": False, "formal_application_established": False,
        "semantic_rank_promoted": False, "world_truth_established": False,
        "limits": ["Every installed route is invocable through NTP; invocation may still defer, reject or conflict.",
                   "Native availability is an observation, not successful execution or semantic completeness.",
                   "Existing progressive profiles are reused, not separately trained new models.",
                   "Listed tests and theorem families remain references, not evidence that tests ran.",
                   "External answers are admitted only after gateway verification with retained original input."],
    }

