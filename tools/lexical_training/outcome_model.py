"""Two shared integer perceptrons. Supervision is obtained only in the practice partition."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from .outcome_catalog import DATA

KINDS = ("observation", "report", "reception")
STATES = ("READY", "MISSING", "DISPUTED")


def initial():
    return {"select": [0] * 10, "state": [[0] * 3 for _ in STATES]}


def features(skill, problem, row, day):
    channel = int(skill != "attribute")
    role = channel * 3 + KINDS.index(row["kind"])
    return (1, *(int(i == role) for i in range(6)), int(row["day"] == day),
            int(row["axis"] == problem["axis"]), int(row["unit"] == problem["unit"]))


def dot(weights, inputs):
    return sum(w * v for w, v in zip(weights, inputs, strict=True))


def bucket_values(groups):
    return [set(r["value"] for r in group) for group in groups]


def state_features(groups):
    cells = bucket_values(groups)
    return (1, int(any(not cell for cell in cells)), int(any(len(cell) > 1 for cell in cells)))


def state_index(weights, inputs):
    return max(range(len(STATES)), key=lambda i: dot(weights["state"][i], inputs))


def project(skill, problem, groups, state):
    ids = sorted({r["id"] for rs in groups for r in rs})
    cells = bucket_values(groups)
    value = None
    if state == "DISPUTED":
        decision = "MULTIPLE_REPORTS" if skill == "attribute" else "CONFLICT"
    elif state == "MISSING":
        decision = "MISSING"
    elif any(len(cell) != 1 for cell in cells):
        decision = "INCOMPLETE_PREDICTION"
    else:
        values = [next(iter(cell)) for cell in cells]
        if skill == "change":
            decision = "DELTA" if problem["axis"] == "العدد" else "TRANSITION"
            value = values[1] - values[0] if decision == "DELTA" else values
        else:
            decision = "ATTRIBUTED" if skill == "attribute" else "OBSERVED"
            value = values[0]
    return {"decision": decision, "value": value, "witness_ids": ids}


def predict(weights, skill, problem, rows):
    groups = [[r for r in rows if dot(weights["select"], features(skill, problem, r, day)) > 0]
              for day in problem["days"]]
    label = STATES[state_index(weights, state_features(groups))]
    return project(skill, problem, groups, label)


def fit(practice, *, start=None):
    """Replay practice, updating the shared heads only on mistakes."""
    from .outcome_evidence import evaluate
    weights = deepcopy(start) if start is not None else initial()
    examples = []
    for case in practice:
        skill, p = case["skill"], case["problem"]
        packet = evaluate(skill, p, None)
        gold, rows = packet["reference"], packet["source_rows"]
        if gold is None:
            raise ValueError("Cannot acquire a label from the installed owner")
        selected = set(gold["witness_ids"])
        groups = [[r for r in rows if r["id"] in selected and r["day"] == day] for day in p["days"]]
        targets = [(features(skill, p, r, day), int(r["id"] in selected and r["day"] == day))
                   for day in p["days"] for r in rows]
        state = {"MISSING": "MISSING", "CONFLICT": "DISPUTED", "MULTIPLE_REPORTS": "DISPUTED"}.get(
            gold["decision"], "READY")
        examples.append((targets, state_features(groups), STATES.index(state)))
    history = []
    for epoch in range(128):
        mistakes = Counter()
        for targets, summary, target in examples:
            for x, y in targets:
                error = y - int(dot(weights["select"], x) > 0)
                if error:
                    for i, v in enumerate(x):
                        weights["select"][i] += error * v
                    mistakes["witness"] += 1
            got = state_index(weights, summary)
            if got != target:
                for i, v in enumerate(summary):
                    weights["state"][target][i] += v
                    weights["state"][got][i] -= v
                mistakes["decision"] += 1
        history.append({"pass": epoch + 1, "witness": mistakes["witness"], "decision": mistakes["decision"]})
        if not mistakes:
            break
    return weights, history


def digest_bytes(raw):
    return sha256(raw).hexdigest()


def serialize(x):
    return (json.dumps(x, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def load():
    model = json.loads((DATA / "model.json").read_bytes())
    if (not isinstance(model, dict) or model.get("schema") != "ntl.outcome-weights.v2"
            or model.get("authority") != "NONE"):
        raise ValueError("Unexpected model contract")
    if model["practice_sha256"] != digest_bytes((DATA / "practice.json").read_bytes()):
        raise ValueError("Model trained on a different practice snapshot")
    w = model["weights"]
    if (set(w) != {"select","state"} or len(w["select"]) != 10 or len(w["state"]) != 3
            or any(len(v) != 3 for v in w["state"])
            or any(type(x) is not int or abs(x) > 10000 for row in (w["select"], *w["state"]) for x in row)):
        raise ValueError("Invalid installed parameters")
    return w
