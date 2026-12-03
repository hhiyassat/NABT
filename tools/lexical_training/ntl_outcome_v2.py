"""Outcome-driven lessons served by the existing cognitive.lesson owner."""
from copy import deepcopy

from tools import evidence_lifecycle_v1 as wire
from . import outcome_model as model
from .outcome_catalog import compile_inventory, SKILLS
from .outcome_evidence import evaluate, counterfactuals
from .train_outcome_v2 import run_cycle


SCHEMA = "ntl.outcome-acquisition.v2"
RESULT = "ntl.outcome-acquisition-result.v2"
FIELDS = {"inventory": (), "cycle": ("outcome_id",),
          "apply": ("outcome_id", "skill", "problem"), "teach": ("outcome_id", "skill", "problem"), "revise": ("outcome_id", "skill", "problem", "previous")}


def prompt(skill, packet):
    gold = packet["reference"]
    if gold is None:
        return {"action": "CHECK_READER_OR_OWNER", "reason": packet.get("owner_trace", {}).get("status",
                packet["parse_status"])}
    if packet["prediction"] is None:
        return {"action": "RESTORE_LEARNER_MODEL"}
    if gold["decision"] == "MISSING":
        return {"action": "REQUEST_MATCHING_SOURCE", "question_ar": SKILLS[skill]["missing_ar"],
                "days": packet["owner_trace"]["missing_days"]}
    if gold["decision"] in ("CONFLICT", "MULTIPLE_REPORTS"):
        return {"action": "RESOLVE_EVIDENCE", "question_ar": "ما الشاهد المستقل الذي يرجّح إحدى القيم في هذا الموضع؟",
                "witness_ids": gold["witness_ids"]}
    if not all(packet["grade"].values()):
        return {"action": "REVIEW_LEARNER", "grades": packet["grade"]}
    return {"action": "TEST_TRANSFER_ON_NEW_SOURCE"}


def run(lesson):
    action = lesson.get("action")
    if type(action) is not str or action not in FIELDS:
        raise ValueError("Unknown acquisition action")
    wire._fields(lesson, ("schema", "action", *FIELDS[action]), "acquisition lesson")
    if lesson["schema"] != SCHEMA:
        raise ValueError("Unknown lesson schema")
    result = {"schema": RESULT, "execution_measured": True, "request": deepcopy(lesson),
              "whole_outcome_mastery": "UNMEASURED", "neural_authority": "NONE",
              "scope": "SOURCE_RELATIVE_TEXTUAL_PRACTICE"}
    inventory = compile_inventory()
    if action == "inventory":
        return dict(result, status="INVENTORIED", inventory=inventory)
    goal = next((r for r in inventory["records"] if r["id"] == lesson["outcome_id"]), None)
    if not goal:
        raise ValueError("Unknown curriculum reference")
    result["outcome"] = goal
    if action == "cycle":
        if not goal["practice_contracts"]:
            return dict(result, status="DEFER", next_step={"action": "AUTHOR_AND_REVIEW_PRACTICE_CONTRACT"})
        try:
            _, cycle = run_cycle(goal["practice_contracts"])
        except (ValueError, OSError) as err:
            return dict(result, status="DEFER", execution_measured=False,
                        next_step={"action": "RESTORE_PRACTICE_OWNER", "reason": str(err)})
        evaluated = cycle["assessment"]["skills"]
        reached = all(s in evaluated for s in goal["practice_contracts"])
        passed = reached and all(s["state"] == "MEETS_LOCAL_TRANSFER_GATE" for s in evaluated.values())
        return dict(result, status="LOCAL_GATE_MET" if passed else "REVIEW", cycle=cycle,
                    next_step={"action": "SEEK_INDEPENDENT_TRANSFER" if passed else "REVIEW_FAILED_CASES"})
    skill = lesson["skill"]
    if skill not in goal["practice_contracts"]:
        raise ValueError("Skill is not an installed practice contract for this outcome")
    try:
        weights = model.load()
    except (OSError, ValueError, TypeError, KeyError):
        weights = None
    p = lesson["problem"]
    current = evaluate(skill, p, weights)
    result.update(contract=SKILLS[skill], packet=current, next_step=prompt(skill, current),
                  status="CHECKED" if current["reference"] is not None else "DEFER")
    if action == "teach":
        result["demonstration"] = current["reference"]
        exercises = counterfactuals(skill, p, current)
        for exercise in exercises:
            scored = evaluate(skill, exercise["problem"], weights)
            exercise["answer"] = scored["reference"]
            exercise["learner"] = scored["prediction"]
            exercise["grades"] = scored["grade"]
            exercise["next_step"] = prompt(skill, scored)
        result["exercises"] = exercises
    if action == "revise":
        previous = lesson["previous"]
        old = evaluate(skill, previous, weights)
        if (any(p[k] != previous[k] for k in ("days", "axis", "unit")) or
                p["text"].split("\n", 1)[0] != previous["text"].split("\n", 1)[0]):
            raise ValueError("Revision requires the same question and entity header")
        result["previous_packet"] = old
        a, b = old["reference"], current["reference"]
        if a is not None and b is not None:
            result["revision"] = {"decision_before": a["decision"], "decision_after": b["decision"],
                                  "changed": a != b, "added_support": sorted(set(b["witness_ids"])-set(a["witness_ids"])),
                                  "removed_support": sorted(set(a["witness_ids"])-set(b["witness_ids"]))}
        else:
            result.update(revision=None, status="DEFER")
    return result
