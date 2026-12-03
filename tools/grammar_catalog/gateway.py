"""The supported external NABT I/O boundary. Owners remain internal contracts."""
from copy import deepcopy
from hashlib import sha256

from tools.lexical_training.definition_messages import MODEL as DEFINITION_MODEL
from tools.lexical_training.dictionary_indication import PATH as DICTIONARY_MODEL
from tools.lexical_training.awamil_occurrence_model import PATH as OCCURRENCE_MODEL
from tools.lexical_training.awamil_voice import PATH as AWAMIL_VOICE_MODEL
from tools.lexical_training.classical_attention import MODEL_PATH as ROLE_ATTENTION_MODEL
from tools.evidence_lifecycle_v1 import ResourceLimit, _encoded, strict_loads, wire
from .awamil_profile import STYLE_FILE
from .operations import ROOT, digest, source_snapshot
from tools.lexical_training.corpus_verbs import PATH as CORPUS_VERB_MODEL
from tools.lexical_training.pattern_learning import MODEL_PATH as PATTERN_MODEL, NOMINAL_PATH as NOMINAL_STEMS
from .operation_rag import invoke_bounded, MAX_RESULT, MAX_ADDRESS_SPACE, gateway_worker_limits
from . import gateway_routes, gateway_links

from tools.lexical_training.verb_reading import RULES as VERB_RULES, HEADS as VERB_HEADS
from tools.lexical_training.verb_sources import LANE as VERB_LANE, DICTIONARY as VERB_DICTIONARY, STUDIES as VERB_STUDIES

REQUEST_SCHEMA = "nabt.io.request.v1"
RESULT_SCHEMA = "nabt.io.result.v1"
MAX_REQUEST = 2 * 1048576
POLICY = "nabt.external-io.gateway-only.v1"
PASSIVE_MODEL = "evidence/passive_relation_transfer_v1/model.json"
MASHRU_MODELS = ("tools/lexical_training/data/mashru_force_v1.json",
                 "tools/lexical_training/data/mashru_dependencies_v1.json")
INSPECTION_MODEL = "tools/lexical_training/data/inspection_roles_v1.json"
V13_MODELS = tuple("evidence/v13_occurrence_transfer_v1/" + name
                   for name in ("parent.json", "checkpoint.json", "protocol.json"))
CUMULATIVE_INPUTS = tuple("evidence/cumulative_outcomes_v1/" + name for name in
                          ("pulls.json", "manifest.json", "weights.json.gz", "evaluation.json"))
CUMULATIVE_V14_INPUTS = tuple("evidence/cumulative_v14/" + name for name in
                            ("manifest.json", "weights.json.gz", "protocol.json",
                             "skill_layout.json", "evaluation.json", "training.json"))
OPTIONAL_NEURAL_INPUTS = frozenset((
    *V13_MODELS, *CUMULATIVE_INPUTS, *CUMULATIVE_V14_INPUTS, INSPECTION_MODEL, "evidence/inspection_discourse_v1/train.tsv",
    *MASHRU_MODELS,
    PATTERN_MODEL, NOMINAL_STEMS, CORPUS_VERB_MODEL, VERB_RULES, VERB_HEADS, VERB_LANE, VERB_DICTIONARY, VERB_STUDIES,
    "evidence/ntl_update_memory_v1/model.json",
    "evidence/ntp_recursive_v1/model.json",
    "evidence/ntp_ifadah_v1/model.json",
    PASSIVE_MODEL, ROLE_ATTENTION_MODEL, OCCURRENCE_MODEL, AWAMIL_VOICE_MODEL, DICTIONARY_MODEL, DEFINITION_MODEL,
    "evidence/shared_cell_reading_v1/model.json", "evidence/shared_cell_reading_v1/train.json",
    "evidence/shared_cognition_v1/model.json",
    "evidence/contextual_alignment_v1/model.json", "evidence/contextual_alignment_v1/train.json",
    "evidence/cognitive_graph_v1/model.json", "evidence/cognitive_graph_v1/train.json",
    "evidence/ontological_continuity_v1/training/model.json",
    "evidence/ontological_continuity_v1/training/train.json",
    "tools/lexical_training/data/ifadah_programs_v1.json",
    "tools/lexical_training/data/ntl_apprentice_model_v1.json"))


def validate_request(request):
    _encoded(request, MAX_REQUEST)
    if type(request) is not dict or set(request) != {"schema", "route", "payload"} or request["schema"] != REQUEST_SCHEMA:
        raise ValueError("Expected the sole NABT I/O request envelope")
    gateway_routes.validate(request["route"], request["payload"])
    return deepcopy(request)


def request_from_bytes(raw):
    return validate_request(strict_loads(raw, maximum_bytes=MAX_REQUEST))


def snapshot():
    # Reuse source identity, including the sole current compiled catalogue.
    from tools import lexical_testimony
    from .morphology_matrix import SEALED as matrix_files
    from .text_reading import LEXICON
    value, _ = source_snapshot()
    value = deepcopy(value)
    for directory, suffix in (("tests", ".py"), ("integrations", ".mk"), (".github/workflows", ".yml")):
        for path in sorted((ROOT / directory).rglob("*"+suffix)):
            if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
                raise ValueError("I/O contract reference escapes repository")
            value["files"][path.relative_to(ROOT).as_posix()] = sha256(path.read_bytes()).hexdigest()
    morphology_package = ROOT / "integrations/verb_morphology"
    morphology_sources = [*morphology_package.glob("*.lean"), *morphology_package.glob("Archive/*.lean"),
                          *(ROOT / "vendor/alghanem-a116/A116").rglob("*.lean")]
    for path in morphology_sources:
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError("Morphology proof source escapes repository")
        value["files"][path.relative_to(ROOT).as_posix()] = sha256(path.read_bytes()).hexdigest()
    # Retained testimonies live outside src/tools/formal. Bind their actual
    # bytes before and after execution, reusing the owner's fixed path table.
    lexical_sources = (*V13_MODELS, *CUMULATIVE_INPUTS, *CUMULATIVE_V14_INPUTS, INSPECTION_MODEL, "evidence/inspection_discourse_v1/train.tsv", PATTERN_MODEL, NOMINAL_STEMS, CORPUS_VERB_MODEL, VERB_RULES, VERB_HEADS, VERB_LANE, VERB_DICTIONARY, VERB_STUDIES, PASSIVE_MODEL, ROLE_ATTENTION_MODEL, OCCURRENCE_MODEL, AWAMIL_VOICE_MODEL, DICTIONARY_MODEL, DEFINITION_MODEL, str(lexical_testimony.CATALOG), "evidence/shared_cognition_v1/model.json",
                       "evidence/shared_cell_reading_v1/model.json", "evidence/shared_cell_reading_v1/train.json",
                       "evidence/contextual_alignment_v1/model.json", "evidence/contextual_alignment_v1/train.json",
                       "evidence/cognitive_graph_v1/model.json", "evidence/cognitive_graph_v1/train.json",
                       "evidence/ontological_continuity_v1/training/model.json",
                       "evidence/ontological_continuity_v1/training/train.json",
                       "evidence/cognitive_orchestration_v1/dispatch.json",
        "tools/lexical_training/data/classical_books_domains_v1.json",
        "tools/lexical_training/data/ifadah_programs_v1.json",
        *MASHRU_MODELS,
        "tools/lexical_training/data/ntl_apprentice_model_v1.json",
        "evidence/ntp_recursive_v1/model.json", "evidence/ntp_recursive_v1/protocol.json",
        "evidence/ntl_update_memory_v1/model.json", "evidence/ntl_update_memory_v1/protocol.json",
        "evidence/ntp_ifadah_v1/model.json", "evidence/ntp_ifadah_v1/protocol.json",
        "evidence/ntp_ifadah_v1/supervision.json",
        "evidence/ifadah_programs_v1/data.json", "evidence/ifadah_programs_v1/protocol.json",
        "evidence/ifadah_programs_v1/protocol_local.json") + tuple(
        path for _, _, path in lexical_testimony.SOURCES.values() if path is not None)
    testimony_inputs = {p for _, _, p in lexical_testimony.SOURCES.values() if p is not None}
    for relative in ("AGENTS.md", "Makefile", "GNUmakefile", "pyproject.toml", LEXICON) + lexical_sources + tuple(matrix_files):
        path = ROOT / relative
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError("I/O source reference escapes repository")
        try:
            value["files"][relative] = sha256(path.read_bytes()).hexdigest()
        except FileNotFoundError:
            if relative not in OPTIONAL_NEURAL_INPUTS and relative != LEXICON and relative not in testimony_inputs:
                raise
            # Optional observations must not suppress the installed owner.
            # Availability itself is bound, so restoration invalidates replay.
            value["files"][relative] = "UNAVAILABLE"
    # Bind optional style and usage source bytes, including their absence.
    optional_sources = ("evidence/cognitive_curriculum_v1/learning_framework.json",
                        STYLE_FILE, "evidence/linguistic_truth_v1/source_inventory.json",) + tuple(
        "evidence/linguistic_truth_v1/sources/"+name for name in (
            "shakhsiyya3_linguistic_truth_selected.txt", "shakhsiyya3_command_supplement.txt",
            "shakhsiyya1_cognition.txt", "thinking_cognition.txt"))
    for relative in optional_sources:
        path = ROOT / relative
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError("I/O optional source escapes repository")
        value["files"][relative] = sha256(path.read_bytes()).hexdigest() if path.exists() else "UNAVAILABLE"
    # The unified source-seal route consumes these exact source files and its
    # current manifest. Bind them into the same replay snapshot as every other
    # NTP input; the absent manifest is represented explicitly during bootstrap.
    from tools.lexical_training.source_seal import SNAPSHOT_INPUTS as seal_inputs
    for relative in seal_inputs:
        path = ROOT / relative
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError("I/O source-seal input escapes repository")
        value["files"][relative] = sha256(path.read_bytes()).hexdigest() if path.exists() else "UNAVAILABLE"
    value["schema"] = "nabt.io.snapshot.v1"
    return value


def worker(payload):
    import resource
    cpu, _ = gateway_worker_limits(payload.get('request', {}).get('route') if type(payload) is dict else None)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu+1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_RESULT, MAX_RESULT))
    resource.setrlimit(resource.RLIMIT_AS, (MAX_ADDRESS_SPACE, MAX_ADDRESS_SPACE))
    if type(payload) is not dict or set(payload) != {"request", "snapshot_sha256"}:
        raise ValueError("Invalid internal I/O worker envelope")
    request = validate_request(payload["request"])
    if digest(snapshot()) != payload["snapshot_sha256"]:
        raise ValueError("STALE_IO_SNAPSHOT")
    result = gateway_routes.execute(request["route"], request["payload"], inside_worker=True)
    if digest(snapshot()) != payload["snapshot_sha256"]:
        raise ValueError("SOURCE_CHANGED_DURING_IO")
    _encoded(result, MAX_RESULT, floats=True)
    return {"execution_status": "EXECUTED", "owner_result": result}


def catalog():
    links = gateway_links.build()
    return {"schema": "nabt.io.catalog.v1", "policy": POLICY,
            "shared_proof_families": list(gateway_routes.SHARED_FAMILIES),
            "routes": [{"id": k, "proof_families": list(v[0])} for k,v in gateway_routes.ROUTES.items()],
            "proof_test_links": links, "internal_interfaces_are_public_outputs": False}


def run(request):
    request = validate_request(request)
    before = digest(snapshot())
    links = gateway_links.build(request["route"])
    execution = invoke_bounded("gateway-worker", {"request": request, "snapshot_sha256": before}, maximum_request=MAX_REQUEST+1024)
    if digest(snapshot()) != before:
        raise ValueError("SOURCE_CHANGED_DURING_IO")
    result = {"schema": RESULT_SCHEMA, "policy": POLICY, "request": request,
        "request_sha256": digest(request), "snapshot_sha256": before,
        "proof_test_links": links, "execution": execution, "status": execution["execution_status"],
        "limits": {"retrieval_is_proof": False, "test_references_are_runs": False,
                   "python_lean_refinement_proved": False, "semantic_rank_promoted": False,
                   "world_truth_established": False, "action_authority": "NONE"}}
    _encoded(result, MAX_RESULT, floats=True)
    return result


def accept_output(report, *, expected_request):
    """Consumer admission: no raw owner output and no self-hash-only acceptance."""
    try:
        _encoded(report, MAX_RESULT, floats=True)
        request = validate_request(expected_request)
        if type(report) is not dict or report.get("schema") != RESULT_SCHEMA or report.get("policy") != POLICY:
            raise ValueError("RAW_OR_UNKNOWN_OUTPUT_NOT_ADMITTED")
        if wire(report.get("request")) != wire(request) or report.get("request_sha256") != digest(request):
            raise ValueError("INDEPENDENT_IO_REQUEST_MISMATCH")
        if report.get("snapshot_sha256") != digest(snapshot()):
            raise ValueError("STALE_IO_SNAPSHOT")
        if report.get("status") != "EXECUTED":
            return {"valid": False, "status": "NOT_EXECUTED", "semantic_rank_promoted": False}
        fresh = run(request)
        if wire(report) != wire(fresh):
            raise ValueError("IO_OUTPUT_REPLAY_MISMATCH")
        return {"valid": True, "status": "VERIFIED_IO_REPLAY", "semantic_rank_promoted": False,
                "scope": "SAME_REQUEST_CURRENT_PROOF_TEST_SNAPSHOT_AND_ORIGINAL_OWNER_RESULT"}
    except (ResourceLimit, MemoryError) as error:
        return {"valid": False, "status": "RESOURCE_LIMIT", "message": str(error), "semantic_rank_promoted": False}
    except (ValueError, OSError, TypeError, KeyError, RecursionError) as error:
        return {"valid": False, "status": "REJECT", "message": str(error), "semantic_rank_promoted": False}


def arguments(parser):
    from pathlib import Path
    parser.add_argument("action", choices=("catalog", "run", "verify", "read", "serve"))
    parser.add_argument("--request", type=Path)
    parser.add_argument("--text", help="One Arabic input for gateway read; defaults to standard input")
    parser.add_argument("--question", help="Optional Arabic question about the original text")
    parser.add_argument("--question-cycle", action="store_true", help="Generate and assess questions about this source")
    parser.add_argument("--question-chain", action="store_true", help="Build a scoped, graded graph of questions")
    parser.add_argument("--answer", help="Assess a submitted Arabic answer to --question")
    parser.add_argument("--port", type=int, help="Loopback port for gateway serve (default 8765)")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--output", type=Path)


def cli(args):
    if args.action in ("read", "serve"):
        from .reader_client import command
        return command(args)
    if any(getattr(args, field, None) is not None for field in ("text", "port", "question", "answer")) or args.question_cycle or args.question_chain:
        raise ValueError("Reader options require gateway read; --port requires gateway serve")
    if args.action == "catalog":
        if args.request or args.receipt:
            raise ValueError("I/O catalogue accepts no caller evidence")
        return catalog()
    if args.request is None or (args.action == "verify") != (args.receipt is not None):
        raise ValueError("Supply --request; --receipt is required only for verify")
    with args.request.open("rb") as f:
        request = request_from_bytes(f.read(MAX_REQUEST+1))
    if args.action == "run":
        return run(request)
    with args.receipt.open("rb") as f:
        report = strict_loads(f.read(MAX_RESULT+1), maximum_bytes=MAX_RESULT, report=True)
    return accept_output(report, expected_request=request)
