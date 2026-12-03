"""Deterministic, source-scoped integrity manifest for installed NABT sources.

Hashes identify the bytes present in this checkout. Project-owner approval is
recorded as a use decision only; it does not authenticate editions, prove
completeness, or certify interpretations.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from tools.grammar_catalog.catalog import build_catalog

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "nabt.source-seal.v1"
SNAPSHOT_INPUTS = (
    "evidence/arabic_completion_v6/books/book_source_index_v1.json",
    "evidence/linguistic_truth_v1/source_inventory.json",
    "evidence/mantuq_inference_v1/source_inventory.json",
    "src/nabt/data/source_evidence/source_manifest.json",
    "tools/lexical_training/data/ntl_jordan_framework_v1.json",
    "tools/lexical_training/data/ntl_ib_framework_v1.json",
    "evidence/source_seal_v1/manifest.json",
    *("src/nabt/data/source_evidence/" + name + ".txt" for name in (
        "qatr", "alfiyya", "sibawayhi", "sabban", "ibn_aqil", "mughni",
        "mukhtar_sihah", "morphology_j3")),
    "evidence/linguistic_truth_v1/sources/shakhsiyya3_linguistic_truth_selected.txt",
    "evidence/linguistic_truth_v1/sources/shakhsiyya3_command_supplement.txt",
    "evidence/linguistic_truth_v1/sources/shakhsiyya1_cognition.txt",
    "evidence/linguistic_truth_v1/sources/thinking_cognition.txt",
    "evidence/mantuq_mafhum/sources/tafkir.txt",
    "evidence/mantuq_mafhum/sources/shakhsiyya1.txt",
    "evidence/mantuq_mafhum/sources/shakhsiyya3.txt",
)
OWNER_APPROVAL = {
    "status": "APPROVED_FOR_PROJECT_USE_WITHIN_RECORDED_SCOPE",
    "basis": "Explicit project-owner authorization in the active work session",
    "scope": "Project inclusion and recorded source identity only",
}


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _local_record(root: Path, path: str, *, source_id: str, work: str,
                  scope: str, locator: str | None = None) -> dict:
    target = root / path
    if target.is_symlink() or not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("Source path escapes the installed repository: " + path)
    raw = target.read_bytes()
    return {
        "source_id": source_id, "work": work, "record_kind": "LOCAL_BYTES",
        "path": path, "bytes": len(raw), "sha256": sha256(raw).hexdigest(),
        "content_scope": scope, "locator": locator,
        "edition_authenticated": False,
        "project_owner_approval": dict(OWNER_APPROVAL),
        "semantic_review": "NOT_GRANTED_BY_INTEGRITY_HASH",
    }


def _referenced_record(source: dict, *, framework_id: str) -> dict:
    metadata = {key: value for key, value in source.items() if key not in
                ("binary_sha256", "binary_verification", "visual_page_verification")}
    return {
        "source_id": source["id"], "work": framework_id,
        "record_kind": "REFERENCE_METADATA_ONLY",
        "title": source.get("title"), "publisher": source.get("publisher"),
        "edition": source.get("edition"), "url": source.get("url"),
        "metadata_sha256": sha256(_canonical(metadata)).hexdigest(),
        "content_status": source.get("binary_verification", "BINARY_NOT_RETRIEVED"),
        "binary_sha256": source.get("binary_sha256"),
        "locator": source.get("locator"),
        "project_owner_approval": dict(OWNER_APPROVAL),
        "semantic_review": "NOT_GRANTED_BY_METADATA_HASH",
    }


def build_manifest(root: Path = ROOT) -> dict:
    """Build a deterministic manifest from installed book and curriculum inventories."""
    root = Path(root).resolve()
    records: dict[tuple[str, str], dict] = {}

    def add_local(path: str, *, source_id: str, work: str, scope: str,
                  locator: str | None = None) -> None:
        row = _local_record(root, path, source_id=source_id, work=work,
                            scope=scope, locator=locator)
        records[("LOCAL_BYTES", source_id)] = row

    # Reuse the installed, hash-pinned book inventory; its scope already
    # distinguishes complete available files from excerpts and edition claims.
    book_index_path = "evidence/arabic_completion_v6/books/book_source_index_v1.json"
    book_index_raw = (root / book_index_path).read_bytes()
    book_index = json.loads(book_index_raw)
    for book in book_index["books"]:
        source_id = book["source_id"]
        path = f"src/nabt/data/source_evidence/{book['file']}"
        add_local(path, source_id=source_id, work=source_id,
                  scope=book.get("extent_status", "AVAILABLE_BYTES_ONLY"),
                  locator="evidence/arabic_completion_v6/books/book_source_index_v1.json")

    # The installed retrieval catalogue also names locally deposited works
    # outside the current coverage denominator; include all pinned local bytes.
    installed_catalog = build_catalog(root)
    for source in installed_catalog["sources"]:
        if source.get("local_path") is None:
            continue
        add_local(source["local_path"], source_id=source["source_id"],
                  work=source.get("title", source["source_id"]),
                  scope=source.get("content_scope", "AVAILABLE_BYTES_ONLY"),
                  locator="tools/grammar_catalog/catalog.py:INPUT_SHA256")

    # Include local source extracts explicitly listed by the two extant source
    # inventories, without treating extracted passages as complete books.
    for inventory_path in ("evidence/linguistic_truth_v1/source_inventory.json",
                           "evidence/mantuq_inference_v1/source_inventory.json"):
        inventory = json.loads((root / inventory_path).read_bytes())
        for source in inventory.get("sources", []):
            path = source.get("local_path")
            if path and (root / path).is_file():
                add_local(path, source_id=source["source_id"],
                          work=source.get("work", source["source_id"]),
                          scope="RETAINED_EXCERPT_OR_SELECTED_SOURCE_BYTES",
                          locator=inventory_path)

    # Framework records have source metadata and official locators, but the
    # binary files are not present in this checkout; seal only their metadata.
    for framework_path in ("tools/lexical_training/data/ntl_jordan_framework_v1.json",
                           "tools/lexical_training/data/ntl_ib_framework_v1.json"):
        framework = json.loads((root / framework_path).read_bytes())
        for source in framework.get("sources", []):
            row = _referenced_record(source, framework_id=framework["catalog_id"])
            records[("REFERENCE_METADATA_ONLY", row["source_id"])] = row

    # The inventory documents themselves are sealed as control records so a
    # changed locator, edition statement or scope claim invalidates the ledger.
    control_paths = [book_index_path,
                     "evidence/linguistic_truth_v1/source_inventory.json",
                     "evidence/mantuq_inference_v1/source_inventory.json",
                     "src/nabt/data/source_evidence/source_manifest.json",
                     "tools/lexical_training/data/ntl_jordan_framework_v1.json",
                     "tools/lexical_training/data/ntl_ib_framework_v1.json"]
    controls = []
    for path in control_paths:
        raw = (root / path).read_bytes()
        controls.append({"path": path, "bytes": len(raw), "sha256": sha256(raw).hexdigest()})

    result = {
        "schema": SCHEMA,
        "authority": "SOURCE_IDENTITY_AND_PROJECT_USE_APPROVAL_ONLY",
        "approval_record": {
            **OWNER_APPROVAL,
            "not_equivalent_to": ["independent edition authentication",
                "proof of whole-book completeness", "semantic or legal review",
                "official curriculum adoption beyond cited metadata"],
        },
        "source_count": len(records),
        "local_byte_source_count": sum(1 for kind, _ in records if kind == "LOCAL_BYTES"),
        "metadata_only_source_count": sum(1 for kind, _ in records if kind == "REFERENCE_METADATA_ONLY"),
        "sources": sorted(records.values(), key=lambda row: (row["record_kind"], row["source_id"])),
        "control_inventories": controls,
        "limits": ["A SHA-256 value establishes byte identity only.",
                   "Framework binary_sha256 remains null where the binary was not retrieved.",
                   "A local excerpt or deposited text is not represented as a whole book."],
    }
    result["manifest_sha256"] = sha256(_canonical(result)).hexdigest()
    return result


def verify_manifest(root: Path = ROOT) -> dict:
    """Rebuild and compare the committed manifest using installed source bytes."""
    manifest_path = Path(root) / "evidence/source_seal_v1/manifest.json"
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual = build_manifest(root)
    matches = expected == actual
    return {"schema": "nabt.source-seal-verification.v1",
            "status": "VERIFIED" if matches else "MISMATCH",
            "valid": matches, "manifest_sha256": actual["manifest_sha256"],
            "source_count": actual["source_count"],
            "local_byte_source_count": actual["local_byte_source_count"],
            "metadata_only_source_count": actual["metadata_only_source_count"]}
