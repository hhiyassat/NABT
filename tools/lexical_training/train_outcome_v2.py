"""Offline reproducible acquisition and evaluation of the installed outcome contracts."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .outcome_catalog import DATA, SKILLS
from . import outcome_evidence as evidence, outcome_model as model

GATE = {"new_source", "transfer", "contrast", "missing", "conflict", "withdrawal"}


def stage_order(targets):
    ordered = []

    def visit(skill):
        if skill not in ordered:
            for prior in SKILLS[skill]["requires"]:
                visit(prior)
            ordered.append(skill)

    for target in targets:
        visit(target)
    return ordered


def practice_score(weights, cases):
    return sum(all((evidence.evaluate(c["skill"], c["problem"], weights)["grade"] or
                    {"ungraded": False}).values()) for c in cases)


def expand_practice(skill, seeds):
    cases = list(seeds)
    seen = {model.serialize(c["problem"]) for c in cases}
    for c in seeds:
        problem = c["problem"]
        packet = evidence.evaluate(skill, problem, None)
        for probe in evidence.counterfactuals(skill, problem, packet):
            key = model.serialize(probe["problem"])
            if key not in seen:
                cases.append({"id": c["id"] + "/" + probe["kind"], "skill": skill, "problem": probe["problem"]})
                seen.add(key)
    return cases


def acquire(practice, targets):
    weights = model.initial()
    seen, stages = [], []
    for skill in stage_order(targets):
        cases = [c for c in practice if c["skill"] == skill]
        if not cases:
            raise ValueError("Practice missing for installed skill")
        seed_count = len(cases)
        cases = expand_practice(skill, cases)
        seen.extend(cases)
        before = practice_score(weights, cases)
        history = []
        if before < len(cases):
            weights, history = model.fit(seen, start=weights)
        retained = practice_score(weights, seen)
        stages.append({"skill": skill, "requires": SKILLS[skill]["requires"], "before": before,
                       "authored": seed_count, "generated": len(cases)-seed_count, "current_total": len(cases), "after": practice_score(weights, cases),
                       "retained": retained, "replay_total": len(seen), "passes": history,
                       "action": "CORRECT_AND_REPLAY" if history else "TRANSFER_WITHOUT_UPDATE"})
        if retained != len(seen):
            stages[-1]["action"] = "RETENTION_FAILED"
            break
    return weights, stages


def annotated_answer(case, problem, rows):
    """Map frozen line annotations to witness IDs by UTF-8 span, independently of role tags."""
    source = problem["text"].encode("utf-8")
    spans = []
    start = 0
    for end, byte in enumerate(source):
        if byte == 0x0A:
            spans.append((start, end))
            start = end + 1
    spans.append((start, len(source)))
    index = {tuple(row["witness"]["utf8_span"]): row["id"] for row in rows}
    expected = case["expected"]
    ids = [index[spans[n]] for n in expected["lines"]]
    return evidence.answer(expected["decision"], expected["value"], ids)


def scoped_baseline(skill, problem, rows):
    groups = [[r for r in rows if (r["day"], r["axis"], r["unit"]) ==
               (day, problem["axis"], problem["unit"])] for day in problem["days"]]
    _, missing, disputed = model.state_features(groups)
    state = "DISPUTED" if disputed else "MISSING" if missing else "READY"
    return model.project(skill, problem, groups, state)


def benchmark(weights, transfer, skills):
    metrics = {}
    details = []
    for skill in skills:
        scores = Counter()
        conditions = set()
        for c in transfer["cases"]:
            if c["skill"] != skill:
                continue
            p = {"text": transfer["documents"][c["doc"]], **{k: c[k] for k in ("axis", "unit", "days")}}
            packet = evidence.evaluate(skill, p, weights)
            rows = packet["source_rows"]
            gold = annotated_answer(c, p, rows)
            pred = packet["prediction"]
            row = {"case": c["id"], "condition": c["condition"], "owner": packet["reference"] == gold,
                   "trained": pred == gold, "scoped_baseline": scoped_baseline(skill, p, rows) == gold,
                   "zero": model.predict(model.initial(), skill, p, rows) == gold}
            for k in ("decision", "value", "witness_ids"):
                row[k] = pred is not None and pred[k] == gold[k]
            scores.update({k: int(v) for k, v in row.items() if isinstance(v, bool)})
            details.append(row)
            scores["total"] += 1
            conditions.add(c["condition"])
        passed = GATE <= conditions and scores["trained"] == scores["owner"] == scores["total"]
        metrics[skill] = {**scores, "conditions": sorted(conditions),
                          "state": "MEETS_LOCAL_TRANSFER_GATE" if passed else "NEEDS_REVIEW"}
    return {"skills": metrics, "cases": details, "required_conditions": sorted(GATE)}


def run_cycle(targets):
    targets = tuple(targets)
    if not targets:
        raise ValueError("Expected at least one acquisition target")
    practice_bytes = (DATA / "practice.json").read_bytes()
    weights, stages = acquire(json.loads(practice_bytes), targets)
    transfer_bytes = (DATA / "transfer.json").read_bytes()
    evaluation = benchmark(weights, json.loads(transfer_bytes), [s["skill"] for s in stages])
    if stages[-1]["action"] == "RETENTION_FAILED":
        failed = stages[-1]["skill"]
        skills = evaluation["skills"]
        skills[failed]["state"] = "RETENTION_FAILED"
        for skill in stage_order(targets):
            if skill not in skills:
                skills[skill] = {"state": "NOT_REACHED", "blocked_by": failed}
    artifact = {"schema": "ntl.outcome-weights.v2", "authority": "NONE",
                "practice_sha256": model.digest_bytes(practice_bytes), "weights": weights}
    return artifact, {"stages": stages, "assessment": evaluation,
                      "transfer_sha256": model.digest_bytes(transfer_bytes),
                      "model_sha256": model.digest_bytes(model.serialize(artifact))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    dest = parser.parse_args().output_dir
    artifact, report = run_cycle(SKILLS)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "model.json").write_bytes(model.serialize(artifact))
    (dest / "evaluation.json").write_bytes(model.serialize(report))
    print(json.dumps(report["assessment"]["skills"], ensure_ascii=False))
    return int(any(s["state"] != "MEETS_LOCAL_TRANSFER_GATE" for s in report["assessment"]["skills"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
