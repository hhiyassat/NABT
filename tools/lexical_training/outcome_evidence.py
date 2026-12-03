"""Source-bound teachers for attribution, observation and endpoint comparison."""
from hashlib import sha256
from tools import evidence_lifecycle_v1 as wire
from tools.grammar_catalog import interpretation_chains as records
from .outcome_catalog import SKILLS


def read(problem, skill):
    wire._fields(problem, ("text", "axis", "unit", "days"), "outcome problem")
    wire._text(problem["text"], "original passage", 4096, content=True)
    axis, unit, days = problem["axis"], problem["unit"], problem["days"]
    if (type(axis) is not str or axis not in records.SLOTS or axis == records.ATTRIBUTED_ACTIVITY
            or type(unit) is not str or unit not in (("فرد","جزء","قطعة") if axis == "العدد" else ("حالة",))):
        raise ValueError("Unknown observation scale")
    if (type(days) is not list or len(days) != (2 if skill == "change" else 1)
            or any(type(n) is not int or not 0 <= n <= 999999 for n in days)
            or days != sorted(set(days))):
        raise ValueError("Expected distinct ordered reference days")
    status, entity, rows = records.parse(problem["text"])
    if status == "RESOURCE_LIMIT":
        raise wire.ResourceLimit("Source record budget exceeded")
    return status, entity, rows


def answer(status, value, witnesses):
    return {"decision": status, "value": value, "witness_ids": sorted(witnesses)}


def reference(skill, problem, rows):
    """The label depends on the installed source reader and domain owner only."""
    axis, unit, days = problem["axis"], problem["unit"], problem["days"]
    if skill == "attribute":
        by_day = {d: [r for r in rows if r["kind"] == "report" and
                      (r["day"], r["axis"], r["unit"]) == (d, axis, unit)] for d in days}
    else:
        group = records.observation_groups(rows).get((axis, unit), {})
        by_day = {d: group.get(d, []) for d in days}
    ids = [r["id"] for rs in by_day.values() for r in rs]
    values = [{r["value"] for r in rs} for rs in by_day.values()]
    if any(len(v) > 1 for v in values):
        return answer("MULTIPLE_REPORTS" if skill == "attribute" else "CONFLICT", None, ids), {}
    if any(not v for v in values):
        return answer("MISSING", None, ids), {"missing_days": [d for d in days if not by_day[d]]}
    if skill != "change":
        return answer("ATTRIBUTED" if skill == "attribute" else "OBSERVED", next(iter(values[0])), ids), {}
    changes, order = records.compare_days({(axis, unit): by_day})
    if len(changes) != 1:
        return None, {"status": "OWNER_UNAVAILABLE", "temporal_check": order}
    row = changes[0]
    if row["verification_failure"] or not order["available"]:
        return None, {"status": "OWNER_UNAVAILABLE", "check": row}
    result = row["difference"] if axis == "العدد" else [row["from_alternatives"][0], row["to_alternatives"][0]]
    return answer("DELTA" if axis == "العدد" else "TRANSITION", result, row["dependencies"]), {
        "comparison": row, "temporal_check": order}



def evaluate(skill, problem, weights):
    from . import outcome_model
    if skill not in SKILLS:
        raise ValueError("Unknown installed skill")
    status, entity, rows = read(problem, skill)
    packet = {"parse_status": status, "text_sha256": sha256(problem["text"].encode()).hexdigest(),
              "entity": entity, "source_rows": rows, "reference": None, "prediction": None, "grade": None}
    if status != "PARSED":
        return packet
    gold, trace = reference(skill, problem, rows)
    packet.update(reference=gold, owner_trace=trace)
    if weights is not None:
        pred = outcome_model.predict(weights, skill, problem, rows)
        packet["prediction"] = pred
        if gold is not None:
            packet["grade"] = {k: gold[k] == pred[k] for k in gold}
    return packet


def counterfactuals(skill, problem, packet):
    """Generate paired teaching probes by deleting one supporting or distracting line."""
    gold = packet["reference"]
    rows = packet["source_rows"]
    if gold is None or len(rows) < 2:
        return []
    probes = []
    for supported, tag in ((True, "WITHDRAW_SUPPORT"), (False, "WITHDRAW_DISTRACTOR")):
        for i, row in enumerate(rows, start=1):
            if (row["id"] in gold["witness_ids"]) == supported:
                lines = problem["text"].split("\n")
                del lines[i]
                after = {**problem, "text": "\n".join(lines)}
                probes.append({"kind": tag, "removed": row["id"], "problem": after})
                break
    return probes
