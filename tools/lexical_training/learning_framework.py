"""Validate the curriculum's references, never learning or semantic mastery.

The document organizes existing owners and explicit acquisition obligations.
It cannot supply a passing assessment, run an adapter or authorize a reading.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from hashlib import sha256
from pathlib import Path, PurePosixPath
import re
import unicodedata
from functools import lru_cache

from tools import evidence_lifecycle_v1 as wire_owner

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "evidence/cognitive_curriculum_v1/learning_framework.json"
SCHEMA = "nabt.learning-framework.v1"
MAX_BYTES = 1024 * 1024
FIELDS = ("schema", "basis_commit", "sources", "stages", "methods", "agents",
          "objectives", "assessment", "neural_design", "legacy_alignment")
OBJECTIVE_FIELDS = (
    "id", "label_ar", "stage", "prerequisites", "agent_id", "domain_ids", "axis_ids",
    "matrix_ids", "method_ids", "owner_modules", "source_ids", "knowledge_ar", "skill_ar",
    "disposition_ar", "inputs", "outputs", "formative", "summative", "runtime_refs",
    "acquisition_obligation_ar", "neural_status", "legacy_card_ids",
)


def _ids(value, label):
    if type(value) is not list:
        raise ValueError(label + " must be a list")
    for item in value:
        wire_owner._text(item, label, 1024)
    if len(set(value)) != len(value):
        raise ValueError("Duplicate reference in " + label)
    return set(value)


def _indexed(rows, label):
    if type(rows) is not list or not rows:
        raise ValueError(label + " must contain records")
    ids = []
    for row in rows:
        if type(row) is not dict or "id" not in row:
            raise ValueError(label + " record requires an id")
        ids.append(row["id"])
    _ids(ids, label)
    return {row["id"]: row for row in rows}


def _content(value, label):
    if type(value) is not dict or not value:
        raise ValueError(label + " requires a nonempty object")


def _text_list(value, label):
    if type(value) is not list or not value:
        raise ValueError(label + " requires a nonempty list of text")
    for item in value:
        wire_owner._text(item, label, MAX_BYTES, content=True)


def _assessment(value, label):
    _content(value, label)
    fields = (("task_ar", "feedback_ar", "contrast_ar") if label == "formative"
              else ("task_ar", "split_keys", "critical_failures", "metrics"))
    wire_owner._fields(value, fields, label)
    for key in fields:
        if key.endswith("_ar"):
            wire_owner._text(value[key], label + "." + key, MAX_BYTES, content=True)
        else:
            _text_list(value[key], label + "." + key)


def _path(value, root):
    wire_owner._text(value, "repository path", 1024)
    path = PurePosixPath(value)
    if (path.is_absolute() or value != path.as_posix() or "\\" in value
            or any(part in {".", "..", ".git"} for part in path.parts)):
        raise ValueError("Noncanonical repository path: " + value)
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
        raise ValueError("Unresolved repository file: " + value)


def _order(records, label):
    incoming, children = {}, {key: [] for key in records}
    for identity, row in records.items():
        prerequisites = _ids(row.get("prerequisites", []), label + " prerequisites")
        if not prerequisites <= records.keys():
            raise ValueError("Unresolved " + label + " prerequisite: " + identity)
        if identity in prerequisites:
            raise ValueError("Self " + label + " prerequisite: " + identity)
        incoming[identity] = len(prerequisites)
        for prior in row.get("prerequisites", []):
            children[prior].append(identity)
    ready = deque(key for key, count in incoming.items() if count == 0)
    ordered = []
    while ready:
        key = ready.popleft()
        ordered.append(key)
        for child in children[key]:
            incoming[child] -= 1
            if incoming[child] == 0:
                ready.append(child)
    if len(ordered) != len(incoming):
        raise ValueError("Cyclic " + label + " prerequisites")
    return ordered


def validate(document, *, compiled, axis_ids, matrix_ids, domain_ids, root=ROOT):
    """Check identities, paths and prerequisite DAG; leave owner authority intact."""
    raw = wire_owner._encoded(document, MAX_BYTES, floats=True)
    wire_owner._fields(document, FIELDS, "learning framework")
    if document["schema"] != SCHEMA:
        raise ValueError("Unknown learning framework schema")
    if type(document["basis_commit"]) is not str or not re.fullmatch(r"[0-9a-f]{40}", document["basis_commit"]):
        raise ValueError("Framework basis requires a full commit identity")
    indexed = {key: _indexed(document[key], key)
               for key in ("sources", "stages", "methods", "agents", "objectives")}
    for key in ("assessment", "neural_design", "legacy_alignment"):
        _content(document[key], key)
    legacy = document["legacy_alignment"]
    if type(legacy) is not dict or "cards" not in legacy:
        raise ValueError("Legacy alignment requires its retained cards")
    cards = _indexed(legacy["cards"], "legacy cards")
    stage_order = _order(indexed["stages"], "stage")
    modules = {row["module"] for row in compiled["theorems"]}
    references = {"axis_ids": set(axis_ids), "matrix_ids": set(matrix_ids),
                  "domain_ids": set(domain_ids), "owner_modules": modules,
                  "source_ids": set(indexed["sources"]), "method_ids": set(indexed["methods"]),
                  "prerequisites": set(indexed["objectives"]),
                  "legacy_card_ids": set(cards)}
    paths, runtime_paths, mapped_cards = set(), set(), set()
    for relative in _ids(document["neural_design"].get("current_paths", []), "neural current_paths"):
        _path(relative, Path(root))
        paths.add(relative)
        runtime_paths.add(relative)
    routes = document["assessment"].get("route_examples", {})
    if type(routes) is not dict:
        raise ValueError("assessment route_examples requires an object")
    for name, relative in routes.items():
        wire_owner._text(name, "assessment route name", 1024)
        _path(relative, Path(root))
        paths.add(relative)
        runtime_paths.add(relative)
    for source in indexed["sources"].values():
        if "path" in source:
            _path(source["path"], Path(root))
            paths.add(source["path"])
    for agent in indexed["agents"].values():
        for relative in _ids(agent.get("existing_paths", []), "agent existing_paths"):
            _path(relative, Path(root))
            paths.add(relative)
    for identity, row in indexed["objectives"].items():
        wire_owner._fields(row, OBJECTIVE_FIELDS, "learning objective")
        for key in ("label_ar", "knowledge_ar", "skill_ar", "disposition_ar",
                    "acquisition_obligation_ar", "neural_status"):
            wire_owner._text(row[key], key, MAX_BYTES, content=True)
        for key, namespace in (("stage", "stages"), ("agent_id", "agents")):
            wire_owner._text(row[key], key, 1024)
            if row[key] not in indexed[namespace]:
                raise ValueError("Unresolved " + key + ": " + identity)
        for key, allowed in references.items():
            supplied = _ids(row[key], key)
            if not supplied <= allowed:
                raise ValueError("Unresolved " + key + ": " + identity)
        mapped_cards.update(row["legacy_card_ids"])
        for key in ("inputs", "outputs"):
            _text_list(row[key], key)
        for key in ("formative", "summative"):
            _assessment(row[key], key)
        for relative in _ids(row["runtime_refs"], "runtime_refs"):
            _path(relative, Path(root))
            paths.add(relative)
            runtime_paths.add(relative)
    if mapped_cards != cards.keys():
        raise ValueError("Retained legacy cards must all map to learning objectives")
    ordered = _order(indexed["objectives"], "objective")
    if "progressive_agents" in document["neural_design"]:
        from .agent_plan import validate_plan
        validate_plan(document["neural_design"]["progressive_agents"],
                      agents=indexed["agents"], objectives=indexed["objectives"])
    result = deepcopy(document)
    result["validation"] = {
        "authority": "CURRICULUM_REFERENCE_VALIDATION_ONLY",
        "neural_training_performed": False, "mastery_certified": False,
        "runtime_execution_performed": False,
        "counts": {key: len(rows) for key, rows in indexed.items()},
        "runtime_reference_count": len(runtime_paths), "referenced_file_count": len(paths),
        "legacy_card_count": len(cards), "legacy_cards_mapped": len(mapped_cards),
        "prerequisite_order": ordered, "stage_prerequisite_order": stage_order,
        "canonical_document_sha256": sha256(raw).hexdigest(),
        "scope": "References and prerequisite structure; no source interpretation, training or assessment certification.",
    }
    return result


def framework(*, compiled, axis_ids, matrix_ids, domain_ids):
    """Load the installed bounded document and validate its current references."""
    with PATH.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    document = wire_owner.strict_loads(raw, maximum_bytes=MAX_BYTES, report=True)
    result = validate(document, compiled=compiled, axis_ids=axis_ids,
                      matrix_ids=matrix_ids, domain_ids=domain_ids)
    result["validation"]["source_sha256"] = sha256(raw).hexdigest()
    return result


def compile_v2_program(validated):
    """Compile validated learning outcomes into shared/domain capability episodes.

    This is a curriculum-to-training contract, not a trained learner or a
    mastery decision. It intentionally reuses the framework's owner receipts,
    evidence gates, and prerequisite order without granting them new authority.
    """
    validation = validated.get("validation", {})
    if validation.get("authority") != "CURRICULUM_REFERENCE_VALIDATION_ONLY":
        raise ValueError("V2 compiler requires the installed validated framework")
    methods = {row["id"]: row for row in validated["methods"]}
    sources = {row["id"]: row for row in validated["sources"]}
    objectives = {row["id"]: row for row in validated["objectives"]}
    ordered_ids = validation.get("prerequisite_order", [])
    if len(ordered_ids) != len(objectives) or set(ordered_ids) != set(objectives):
        raise ValueError("V2 compiler requires a complete prerequisite order")
    shared = methods.get("rational")
    if shared is None:
        raise ValueError("V2 compiler requires the declared shared rational method")

    episodes = []
    for identity in ordered_ids:
        objective = objectives[identity]
        episode_methods = [methods[key] for key in objective["method_ids"]]
        if "rational" not in objective["method_ids"]:
            raise ValueError("Outcome lacks the shared rational method: " + identity)
        episodes.append({
            "objective_id": identity,
            "stage_id": objective["stage"],
            "prerequisites": list(objective["prerequisites"]),
            "shared_core": {
                "method_id": "rational",
                "question_ar": shared["question_ar"],
                "means_ar": shared["means_ar"],
                "evidence_ar": shared["evidence_ar"],
            },
            "specialized_core": {
                "domain_ids": list(objective["domain_ids"]),
                "axis_ids": list(objective["axis_ids"]),
                "matrix_ids": list(objective["matrix_ids"]),
                "knowledge_ar": objective["knowledge_ar"],
                "skill_ar": objective["skill_ar"],
                "methods": [{"id": row["id"], "label_ar": row["label_ar"],
                             "question_ar": row["question_ar"], "means_ar": row["means_ar"],
                             "evidence_ar": row["evidence_ar"]}
                            for row in episode_methods if row["id"] != "rational"],
            },
            "episode": {
                "inputs": list(objective["inputs"]),
                "target_outputs": list(objective["outputs"]),
                "practice": dict(objective["formative"]),
                "transfer": {"task_ar": objective["summative"]["task_ar"],
                             "split_keys": list(objective["summative"]["split_keys"])},
                "evidence_gate": {
                    "owner_modules": list(objective["owner_modules"]),
                    "source_ids": list(objective["source_ids"]),
                    "sources": [sources[key] for key in objective["source_ids"]],
                    "critical_failures": list(objective["summative"]["critical_failures"]),
                    "metrics": list(objective["summative"]["metrics"]),
                    "acquisition_obligation_ar": objective["acquisition_obligation_ar"],
                },
            },
            "learning_state": "NOT_ASSESSED_BY_COMPILER",
            "owner_acceptance_required": True,
        })

    return {
        "schema": "nabt.learning-program.v2",
        "authority": "CURRICULUM_DERIVED_TRAINING_CONTRACT_ONLY",
        "basis": {"framework_schema": validated["schema"],
                  "basis_commit": validated["basis_commit"],
                  "source_sha256": validation["source_sha256"],
                  "objective_count": len(episodes)},
        "shared_core": {
            "id": "rational",
            "definition": "The framework's declared common method, carried into each learning outcome.",
            "question_ar": shared["question_ar"],
            "means_ar": shared["means_ar"],
            "evidence_ar": shared["evidence_ar"],
            "scope": "COMMON_REASONING_METHOD; not a claim of acquired world commonsense",
        },
        "knowledge_model": {
            "schema": "nabt.genus-property-capability-model.v1",
            "authority": "PROJECT_OWNER_AUTHORIZED_MODEL_BOUND_TO_INSTALLED_OWNER",
            "owner_path": "tools/grammar_catalog/genus_chains.py",
            "relations": {
                "genus_and_membership": ["نوع", "عضوية", "يباين"],
                "properties_and_inheritance": ["خاصية", "لازم", "أخص"],
                "capability_conditions": ["قابلية", "يتطلب", "شرط", "مانع"],
                "textual_quality_bridge": "opening reading and attribute_bridge; text attribution remains separate from bearer capability",
            },
            "license_rules": [
                "No property is inherited without an explicit licensed relation and supporting witness.",
                "A quality or state attributed in text does not by itself establish a property of an external individual.",
                "A capability requires its declared conditions and absence of a blocking condition; missing evidence remains unknown.",
            ],
            "source_policy": "Owner approval establishes this project's representation policy; only installed local source files can be searched here, while each textbook claim needs its own source location and review status.",
        },
        "progression": {"order": ordered_ids,
                        "edges": [{"from": prerequisite, "to": identity}
                                  for identity in ordered_ids
                                  for prerequisite in objectives[identity]["prerequisites"]]},
        "episodes": episodes,
        "learning_policy": {
            "advance_only_after": "owner-accepted evidence on the objective's transfer task",
            "revise_on": ["critical_failure", "counterexample", "withdrawn_or_stale_evidence",
                          "unresolved prerequisite"],
            "model_proposal_is_not_mastery": True,
            "neural_training_performed": False,
            "mastery_certified": False,
        },
        "limits": [
            "The compiler preserves authored curriculum targets; it does not extract outcomes from raw textbooks.",
            "The shared core is the declared rational method, not a complete commonsense or perception model.",
            "A lesson contract is not evidence that a model has learned the target; owner-reviewed transfer evidence is still required.",
        ],
    }


PROGRESS_SCHEMA = "nabt.learning-progress.v1"
MATERIAL_SCHEMA = "nabt.textbook-material-set.v1"
MAX_PROGRESS_BYTES = 16 * 1024 * 1024
MAX_PROGRESS_EVENTS = 512


def _program_digest(program):
    return sha256(wire_owner.wire(program).encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _installed_v2_program():
    from .curriculum import curriculum as build_curriculum
    compiled = build_curriculum()
    return compile_v2_program(compiled["learning_framework"])


def _require_installed_program(program):
    if (type(program) is not dict or program.get("schema") != "nabt.learning-program.v2"
            or wire_owner.wire(program) != wire_owner.wire(_installed_v2_program())):
        raise ValueError("Learning state must use the program compiled from installed curriculum sources")


def _run_bound_lesson(lesson):
    """Run every lesson through the shared, replay-checked NTP gateway."""
    from tools.grammar_catalog import gateway
    if type(lesson) is dict and lesson.get("schema") == "nabt.io.request.v1":
        request = lesson
    else:
        request = {"schema": gateway.REQUEST_SCHEMA, "route": "cognitive.lesson",
                   "payload": {"lesson": lesson}}
    report = gateway.run(request)
    accepted = gateway.accept_output(report, expected_request=request)
    owner_result = report.get("execution", {}).get("owner_result", {})
    genus = owner_result.get("genus_chains", {}) if type(owner_result) is dict else {}
    checker = genus.get("checker", {}).get("status") if type(genus) is dict else None
    measured = report.get("status") == "EXECUTED" and accepted.get("valid") is True
    return {"schema": "nabt.learning-gateway-attempt.v1", "status": report.get("status"),
            "request": request, "execution_measured": measured, "gateway_report": report,
            "gateway_acceptance": accepted, "native_genus_checker": checker,
            "limits": {"native_genus_verified": checker == "VERIFIED_GROUND_PROJECTION",
                       "world_truth_established": False}}


def _verify_bound_lesson(report, lesson):
    if type(report) is not dict:
        return False
    if report.get("schema") == "nabt.learning-gateway-attempt.v1":
        from tools.grammar_catalog import gateway
        original = report.get("gateway_report")
        request = report.get("request")
        if type(request) is not dict or type(request.get("payload")) is not dict:
            return False
        if lesson.get("schema") == "nabt.io.request.v1" and request != lesson:
            return False
        if lesson.get("schema") != "nabt.io.request.v1" and request["payload"].get("lesson") != lesson:
            return False
        accepted = gateway.accept_output(original, expected_request=request)
        return (accepted.get("valid") is True and report.get("gateway_acceptance") == accepted
                and report.get("execution_measured") is (original.get("status") == "EXECUTED"))
    if report.get("schema") == "nabt.learning-teaching-attempt.v1":
        from . import teaching
        fresh = teaching.verify_lesson(report.get("teaching_report"), expected_lesson=lesson)
        return (fresh.get("valid") is True and report.get("replay_valid") is True
                and report.get("execution_measured") is True)
    return False


def new_progress(program):
    """Create an empty append-only progress log bound to one V2 program."""
    _require_installed_program(program)
    return {"schema": PROGRESS_SCHEMA, "program_sha256": _program_digest(program), "events": []}


def _normal_word(value):
    value = "".join(c for c in unicodedata.normalize("NFD", value)
                   if unicodedata.category(c) != "Mn")
    return value.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"}))


def retrieve_textbook_material(program, objective_id, terms=None, *, limit=8):
    """Return short, source-located excerpts from the objective's installed sources."""
    _require_installed_program(program)
    if type(objective_id) is not str or not objective_id:
        raise ValueError("Expected an objective identity")
    if type(limit) is not int or not 1 <= limit <= 24:
        raise ValueError("Material limit must be between 1 and 24")
    episode = next((row for row in program["episodes"] if row["objective_id"] == objective_id), None)
    if episode is None:
        raise ValueError("Unknown learning objective")
    if terms is None:
        text = episode["specialized_core"]["knowledge_ar"] + " " + episode["specialized_core"]["skill_ar"]
        terms = re.findall(r"[\w\u0600-\u06ff]+", text, flags=re.UNICODE)
    if type(terms) is not list or not terms or len(terms) > 32:
        raise ValueError("Supply 1 to 32 retrieval terms")
    query_terms = sorted({_normal_word(term.strip()) for term in terms
                          if type(term) is str and term.strip()}, key=lambda x: (-len(x), x))
    if not query_terms:
        raise ValueError("Retrieval terms must contain text")

    candidates, search_audit = [], []
    for source in episode["episode"]["evidence_gate"]["sources"]:
        relative = source.get("path")
        if not relative:
            search_audit.append({"source_id": source["id"], "path": None, "status": "NO_LOCAL_TEXT_INSTALLED"})
            continue
        _path(relative, ROOT)
        raw = (ROOT / relative).read_bytes()
        if len(raw) > 8 * 1024 * 1024:
            search_audit.append({"source_id": source["id"], "path": relative, "status": "SOURCE_BYTE_LIMIT",
                                 "source_sha256": sha256(raw).hexdigest()})
            continue
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError:
            search_audit.append({"source_id": source["id"], "path": relative, "status": "NON_UTF8_SOURCE",
                                 "source_sha256": sha256(raw).hexdigest()})
            continue
        lines = content.splitlines()
        matched_line_count = 0
        for index, line in enumerate(lines):
            normalized = _normal_word(line)
            matches = [term for term in query_terms if term in normalized]
            if not matches:
                continue
            matched_line_count += 1
            start, end = max(0, index - 1), min(len(lines), index + 2)
            excerpt = "\n".join(lines[start:end]).strip()
            if not excerpt or len(excerpt.encode("utf-8")) > 4096:
                continue
            candidates.append({"source_id": source["id"], "path": relative,
                "source_scope_ar": source.get("scope_ar"), "source_sha256": sha256(raw).hexdigest(),
                "line_start": start + 1, "line_end": end, "excerpt": excerpt,
                "excerpt_sha256": sha256(excerpt.encode("utf-8")).hexdigest(),
                "matched_terms": matches, "retrieval_score": len(matches),
                "authority": "LEXICAL_SOURCE_RETRIEVAL_NOT_SEMANTIC_VALIDATION"})
        search_audit.append({"source_id": source["id"], "path": relative,
            "status": "LEXICAL_HITS" if matched_line_count else "NO_LEXICAL_HIT",
            "source_sha256": sha256(raw).hexdigest(), "line_count": len(lines),
            "matched_line_count": matched_line_count})
    candidates.sort(key=lambda row: (-row["retrieval_score"], row["path"], row["line_start"]))
    selected, seen, per_source = [], set(), {}
    for row in candidates:
        identity = (row["path"], row["line_start"])
        if identity in seen or per_source.get(row["source_id"], 0) >= 2:
            continue
        seen.add(identity)
        selected.append(row)
        per_source[row["source_id"]] = per_source.get(row["source_id"], 0) + 1
        if len(selected) == limit:
            break
    if len(selected) < limit:
        for row in candidates:
            identity = (row["path"], row["line_start"])
            if identity in seen:
                continue
            seen.add(identity)
            selected.append(row)
            if len(selected) == limit:
                break
    from .knowledge_records import Record, Ref, Operation, Store, fold, unfold, Packed, canonical
    records = Store()
    roots, operation_roots = [], []
    source_refs = {}
    for row in selected:
        source = next(item for item in episode["episode"]["evidence_gate"]["sources"]
                      if item["id"] == row["source_id"])
        source_ref = source_refs.get(row["source_id"])
        if source_ref is None:
            source_ref = Ref("textbook-source/" + row["source_id"], 1)
            records.add(Record.make(source_ref.record_id, source_ref.version, "prior", "curriculum",
                {"source_id": row["source_id"], "path": row["path"],
                 "source_scope_ar": source.get("scope_ar"), "source_sha256": row["source_sha256"]},
                "repository_source_file_identity"))
            source_refs[row["source_id"]] = source_ref
        record_id = "textbook-excerpt/" + sha256((row["path"] + ":" + str(row["line_start"])
            + ":" + row["excerpt_sha256"]).encode("utf-8")).hexdigest()[:24]
        excerpt_ref = Ref(record_id, 1)
        stored_content = {key: row[key] for key in ("source_id", "path", "source_sha256",
            "line_start", "line_end", "excerpt", "excerpt_sha256", "matched_terms")}
        records.add(Record.make(record_id, 1, "information", "curriculum", stored_content,
            "source_excerpt_owner_authorized_not_semantically_reviewed", sources=(source_ref,)))
        op_id = "retrieve/" + record_id
        records.log(Operation(op_id, "retrieve_textbook_excerpt", "curriculum", (source_ref,),
            (excerpt_ref,), "LICENSED", "exact UTF-8 source span and digest"))
        row["record_ref"] = excerpt_ref.data()
        row["source_record_ref"] = source_ref.data()
        roots.append(excerpt_ref)
        operation_roots.append(op_id)
    packed = fold(records, roots, operation_roots)
    if packed.status != "LICENSED":
        raise ValueError("Textbook material snapshot could not be stored")
    restored = unfold(packed.value)
    if restored.status != "LICENSED" or restored.value.records != records.records:
        raise ValueError("Textbook material snapshot failed exact restoration")
    raw = {"schema": MATERIAL_SCHEMA, "program_sha256": _program_digest(program),
           "objective_id": objective_id, "query_terms": query_terms,
           "authority": "SOURCE_LOCATED_EXCERPTS; owner interpretation and claim extraction remain separate",
           "search_audit": search_audit, "results": selected,
           "storage": {"schema": "knowledge_snapshot/v2", "codec": "zlib+canonical-json-utf8/no-normalization",
                       "manifest": packed.value.manifest,
                       "compressed_hex": packed.value.compressed.hex(),
                       "root_refs": [ref.data() for ref in roots],
                       "operation_roots": operation_roots,
                       "roundtrip_verified": True}}
    raw["set_sha256"] = sha256(wire_owner.wire(raw).encode("utf-8")).hexdigest()
    return raw


def _progress_view(program, progress, *, replay=True):
    _require_installed_program(program)
    wire_owner._encoded(progress, MAX_PROGRESS_BYTES, floats=True)
    wire_owner._fields(progress, ("schema", "program_sha256", "events"), "learning progress")
    if (progress["schema"] != PROGRESS_SCHEMA or progress["program_sha256"] != _program_digest(program)
            or type(progress["events"]) is not list or len(progress["events"]) > MAX_PROGRESS_EVENTS):
        raise ValueError("Progress log does not match this program or exceeds its budget")
    episodes = {row["objective_id"]: row for row in program["episodes"]}
    attempts, reviews, event_ids = {}, {}, set()
    for event in progress["events"]:
        if type(event) is not dict or event.get("kind") not in ("attempt", "review"):
            raise ValueError("Unknown learning progress event")
        if event["kind"] == "attempt":
            wire_owner._fields(event, ("kind", "event_id", "attempt_no", "objective_id", "lesson", "report", "materials", "candidate_output"), "attempt event")
            objective_id = event["objective_id"]
            if objective_id not in episodes or type(event["attempt_no"]) is not int or event["attempt_no"] < 1:
                raise ValueError("Unknown objective or invalid attempt number")
            if event["event_id"] in event_ids:
                raise ValueError("Duplicate progress event identity")
            if replay and not _verify_bound_lesson(event["report"], event["lesson"]):
                raise ValueError("Attempt does not replay through its installed owner")
            if event["materials"] is not None:
                verify_textbook_material(event["materials"], program=program, objective_id=objective_id)
            identity = {key: event[key] for key in ("attempt_no", "objective_id", "lesson", "report", "materials", "candidate_output")}
            expected = sha256(wire_owner.wire(identity).encode("utf-8")).hexdigest()
            if event["event_id"] != expected:
                raise ValueError("Attempt event digest mismatch")
            attempts[event["event_id"]] = event
            event_ids.add(event["event_id"])
        else:
            wire_owner._fields(event, ("kind", "event_id", "attempt_id", "review"), "review event")
            if event["attempt_id"] not in attempts:
                raise ValueError("Review precedes or lacks its attempt")
            review = event["review"]
            wire_owner._fields(review, ("reviewer_id", "reviewed_at", "decision", "assessment",
                "candidate_digest", "task_alignment", "transfer_case_id", "independence_basis",
                "evidence_ids", "rationale"), "review")
            for key in ("reviewer_id", "reviewed_at", "transfer_case_id", "independence_basis", "rationale"):
                wire_owner._text(review[key], key, 1024, content=True)
            if review["decision"] not in ("ACCEPT_TRANSFER", "REVISE", "REJECT", "WITHDRAW_ACCEPTANCE"):
                raise ValueError("Unknown reviewer decision")
            if review["assessment"] not in ("CORRECT", "PARTIAL", "INCORRECT", "UNKNOWN"):
                raise ValueError("Unknown candidate assessment")
            if type(review["task_alignment"]) is not bool or type(review["evidence_ids"]) is not list:
                raise ValueError("Review requires explicit task alignment and evidence IDs")
            attempt = attempts[event["attempt_id"]]
            candidate = attempt["candidate_output"]
            expected_candidate_digest = (None if candidate is None else
                sha256(wire_owner.wire(candidate).encode("utf-8")).hexdigest())
            if review["candidate_digest"] != expected_candidate_digest:
                raise ValueError("Review is not bound to the presented learner output")
            for identity in review["evidence_ids"]:
                wire_owner._text(identity, "review evidence identity", 1024)
            if review["decision"] == "ACCEPT_TRANSFER":
                objective = episodes[attempt["objective_id"]]
                attempt_report = attempt["report"]
                if (candidate is None or review["assessment"] != "CORRECT"
                        or not review["task_alignment"] or not review["evidence_ids"]
                        or review["independence_basis"] not in objective["episode"]["transfer"]["split_keys"]):
                    raise ValueError("Transfer acceptance lacks aligned independent evidence")
                if (attempt_report.get("schema") == "nabt.learning-gateway-attempt.v1"
                        and attempt_report.get("native_genus_checker") not in (None, "VERIFIED_GROUND_PROJECTION")):
                    raise ValueError("Native genus checker is unavailable; proposal cannot certify transfer")
            identity = {key: event[key] for key in ("attempt_id", "review")}
            expected = sha256(wire_owner.wire(identity).encode("utf-8")).hexdigest()
            if event["event_id"] != expected:
                raise ValueError("Review event digest mismatch")
            if event["event_id"] in event_ids:
                raise ValueError("Duplicate progress event identity")
            event_ids.add(event["event_id"])
            reviews[event["attempt_id"]] = event
    accepted = set()
    pending = []
    for event_id, attempt in attempts.items():
        review = reviews.get(event_id)
        if review is None:
            pending.append(event_id)
        elif review["review"]["decision"] == "ACCEPT_TRANSFER":
            accepted.add(attempt["objective_id"])
    return episodes, attempts, reviews, accepted, pending


def verify_textbook_material(material, *, program, objective_id):
    _require_installed_program(program)
    wire_owner._encoded(material, 2 * 1024 * 1024)
    wire_owner._fields(material, ("schema", "program_sha256", "objective_id", "query_terms",
                                  "authority", "search_audit", "results", "storage", "set_sha256"), "textbook materials")
    if (material["schema"] != MATERIAL_SCHEMA or material["program_sha256"] != _program_digest(program)
            or material["objective_id"] != objective_id):
        raise ValueError("Textbook material set is bound to another program or objective")
    source_rows = {row["id"]: row for row in next(r for r in program["episodes"]
        if r["objective_id"] == objective_id)["episode"]["evidence_gate"]["sources"]}
    for audit in material["search_audit"]:
        if type(audit) is not dict or audit.get("source_id") not in source_rows:
            raise ValueError("Search audit references an undeclared source")
        source = source_rows[audit["source_id"]]
        if audit.get("path") is None:
            if source.get("path") is not None or audit.get("status") != "NO_LOCAL_TEXT_INSTALLED":
                raise ValueError("Invalid missing-local-source record")
            continue
        if source.get("path") != audit["path"]:
            raise ValueError("Search audit path differs from its source record")
        _path(audit["path"], ROOT)
        audit_raw = (ROOT / audit["path"]).read_bytes()
        if sha256(audit_raw).hexdigest() != audit.get("source_sha256"):
            raise ValueError("Search audit source changed after retrieval")
        if audit.get("status") in ("LEXICAL_HITS", "NO_LEXICAL_HIT"):
            if len(audit_raw.decode("utf-8").splitlines()) != audit.get("line_count"):
                raise ValueError("Search audit line count changed")
    for row in material["results"]:
        wire_owner._fields(row, ("source_id", "path", "source_scope_ar", "source_sha256", "line_start",
            "line_end", "excerpt", "excerpt_sha256", "matched_terms", "retrieval_score", "authority",
            "record_ref", "source_record_ref"), "material result")
        source = source_rows.get(row["source_id"])
        if source is None or source.get("path") != row["path"]:
            raise ValueError("Material source is not declared for this outcome")
        _path(row["path"], ROOT)
        raw = (ROOT / row["path"]).read_bytes()
        if sha256(raw).hexdigest() != row["source_sha256"]:
            raise ValueError("Source changed after retrieval")
        if sha256(row["excerpt"].encode("utf-8")).hexdigest() != row["excerpt_sha256"]:
            raise ValueError("Excerpt digest mismatch")
        lines = raw.decode("utf-8").splitlines()
        actual = "\n".join(lines[row["line_start"] - 1:row["line_end"]]).strip()
        if actual != row["excerpt"]:
            raise ValueError("Excerpt no longer matches its source location")
    storage = material["storage"]
    wire_owner._fields(storage, ("schema", "codec", "manifest", "compressed_hex", "root_refs",
                                 "operation_roots", "roundtrip_verified"), "material snapshot")
    if storage["schema"] != "knowledge_snapshot/v2" or storage["roundtrip_verified"] is not True:
        raise ValueError("Unknown or unverified textbook material snapshot")
    from .knowledge_records import Packed, canonical, unfold, Ref
    restored = unfold(Packed(canonical(storage["manifest"]), bytes.fromhex(storage["compressed_hex"])))
    if restored.status != "LICENSED":
        raise ValueError("Textbook material snapshot failed restoration")
    for row in material["results"]:
        ref = Ref.read(row["record_ref"])
        source_ref = Ref.read(row["source_record_ref"])
        record = restored.value.records.get(ref)
        source_record = restored.value.records.get(source_ref)
        if (record is None or source_record is None or source_ref not in record.sources
                or record.content.get("excerpt_sha256") != row["excerpt_sha256"]
                or source_record.content.get("source_sha256") != row["source_sha256"]):
            raise ValueError("Stored textbook excerpt lost its source lineage")
    digest_input = {key: material[key] for key in ("schema", "program_sha256", "objective_id", "query_terms", "authority", "search_audit", "results", "storage")}
    if sha256(wire_owner.wire(digest_input).encode("utf-8")).hexdigest() != material["set_sha256"]:
        raise ValueError("Material-set digest mismatch")
    return {"valid": True, "result_count": len(material["results"]),
            "authority": "SOURCE_LOCATION_AND_INTEGRITY_ONLY"}


def plan_next_episode(program, progress=None):
    """Select the next unmastered outcome whose prerequisites have reviewed transfer receipts."""
    _require_installed_program(program)
    progress = new_progress(program) if progress is None else progress
    episodes, attempts, reviews, accepted, pending = _progress_view(program, progress)
    if pending:
        return {"status": "REVIEW_REQUIRED", "attempt_id": pending[0],
                "objective_id": attempts[pending[0]]["objective_id"], "progress": progress}
    order = program["progression"]["order"]
    for identity in order:
        episode = episodes[identity]
        if identity not in accepted and set(episode["prerequisites"]) <= accepted:
            return {"status": "READY", "objective_id": identity, "episode": episode,
                    "progress": progress, "accepted_objective_count": len(accepted)}
    if len(accepted) == len(episodes):
        return {"status": "PROGRAM_COMPLETE", "accepted_objective_count": len(accepted), "progress": progress}
    return {"status": "BLOCKED_ON_PREREQUISITES", "accepted_objective_count": len(accepted), "progress": progress}


def _lesson_matches_objective(objective_id, lesson):
    if type(lesson) is not dict:
        return False
    if lesson.get("schema") == "nabt.io.request.v1":
        route, payload = lesson.get("route"), lesson.get("payload", {})
        if objective_id in ("trace.identity", "trace.utf8"):
            return route == "text.read" and type(payload) is dict and type(payload.get("text")) is str
        if objective_id == "lang.genus_quality":
            return (route == "relations.analyze" and type(payload) is dict
                    and type(payload.get("genus_chains")) is dict)
        if objective_id in ("mind.conception", "mind.knowledge", "mind.methods"):
            return route == "cognitive.lesson" and type(payload.get("lesson")) is dict
        return False
    return (objective_id in ("mind.conception", "mind.knowledge", "mind.methods")
            and lesson.get("schema", "").startswith("nabt.cognitive-lesson."))


def run_learning_episode(program, progress, lesson, *, materials=None, candidate_output=None):
    """Run the selected NTP/NTL lesson and append a replay-bound attempt."""
    plan = plan_next_episode(program, progress)
    if plan["status"] != "READY":
        raise ValueError("Learning plan is not ready for a new episode: " + plan["status"])
    objective_id = plan["objective_id"]
    if not _lesson_matches_objective(objective_id, lesson):
        raise ValueError("Lesson route is not installed for the selected learning objective")
    if materials is not None:
        verify_textbook_material(materials, program=program, objective_id=objective_id)
    if candidate_output is not None:
        wire_owner._encoded(candidate_output, 1024 * 1024, floats=True)
    report = _run_bound_lesson(lesson)
    if report.get("execution_measured") is not True or not _verify_bound_lesson(report, lesson):
        return {"status": "OWNER_EXECUTION_INCOMPLETE", "objective_id": objective_id,
                "report": report, "progress": progress,
                "reason": "No progress event is recorded without a replayable measured owner result."}
    attempt_no = 1 + sum(1 for event in progress["events"]
                         if event.get("kind") == "attempt" and event.get("objective_id") == objective_id)
    identity = {"attempt_no": attempt_no, "objective_id": objective_id,
                "lesson": lesson, "report": report, "materials": materials,
                "candidate_output": candidate_output}
    event_id = sha256(wire_owner.wire(identity).encode("utf-8")).hexdigest()
    event = {"kind": "attempt", "event_id": event_id, **identity}
    updated = {**progress, "events": [*progress["events"], event]}
    wire_owner._encoded(updated, MAX_PROGRESS_BYTES, floats=True)
    return {"status": "AWAITING_TRANSFER_REVIEW",
            "objective_id": objective_id, "attempt_id": event_id, "report": report,
            "progress": updated, "review_requirements": {
                "task_ar": plan["episode"]["episode"]["transfer"]["task_ar"],
                "independent_split_keys": plan["episode"]["episode"]["transfer"]["split_keys"],
                "critical_failures": plan["episode"]["episode"]["evidence_gate"]["critical_failures"],
                "candidate_output_digest": None if candidate_output is None else
                    sha256(wire_owner.wire(candidate_output).encode("utf-8")).hexdigest(),
                "review_is_manual": True}}


def review_learning_episode(program, progress, attempt_id, review):
    """Append a human transfer decision after replay and evidence checks."""
    _episodes, attempts, _reviews, _accepted, _pending = _progress_view(program, progress)
    if attempt_id not in attempts:
        raise ValueError("Unknown learning attempt")
    wire_owner._fields(review, ("reviewer_id", "reviewed_at", "decision", "assessment",
        "candidate_digest", "task_alignment", "transfer_case_id", "independence_basis",
        "evidence_ids", "rationale"), "review")
    event = {"kind": "review", "attempt_id": attempt_id, "review": review}
    event["event_id"] = sha256(wire_owner.wire({key: event[key] for key in ("attempt_id", "review")}).encode("utf-8")).hexdigest()
    updated = {**progress, "events": [*progress["events"], event]}
    _progress_view(program, updated)
    plan = plan_next_episode(program, updated)
    return {"status": "REVIEW_RECORDED", "objective_id": attempts[attempt_id]["objective_id"],
            "progress": updated, "next": {key: value for key, value in plan.items() if key != "progress"}}


def export_reviewed_training_examples(program, progress):
    """Export only replayed, manually accepted transfer examples; never train weights here."""
    _episodes, attempts, reviews, accepted, _pending = _progress_view(program, progress)
    examples = []
    for attempt_id, attempt in attempts.items():
        review_event = reviews.get(attempt_id)
        if (review_event is None or review_event["review"]["decision"] != "ACCEPT_TRANSFER"
                or review_event["review"]["assessment"] != "CORRECT"
                or attempt["candidate_output"] is None):
            continue
        episode = next(row for row in program["episodes"] if row["objective_id"] == attempt["objective_id"])
        examples.append({"attempt_id": attempt_id, "objective_id": attempt["objective_id"],
            "lesson": attempt["lesson"], "materials": attempt["materials"],
            "candidate_output": attempt["candidate_output"], "owner_target": attempt["report"],
            "review": review_event["review"],
            "split_group_keys": list(episode["episode"]["transfer"]["split_keys"])})
    return {"schema": "nabt.reviewed-training-examples.v1",
            "authority": "OWNER_REPLAYED_AND_REVIEWED_CANDIDATES_FOR_DATASET_PREPARATION",
            "program_sha256": _program_digest(program),
            "accepted_objective_count": len(accepted), "example_count": len(examples),
            "examples": examples, "training_performed": False,
            "limits": ["This export is not a trained model or mastery certificate.",
                       "Split by lineage and scenario keys before fitting or evaluation.",
                       "Reviewer identity in JSON is an assertion, not a cryptographic signature."]}
