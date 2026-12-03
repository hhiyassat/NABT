"""Compile installed curriculum references and explicitly scoped acquisition contracts."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from . import school_curriculum

ROOT = Path(__file__).resolve().parents[2]
FRAMEWORK = ROOT / "evidence/cognitive_curriculum_v1/learning_framework.json"
DATA = Path(__file__).with_name("data") / "outcome_v2"

SKILLS = {
    "attribute": {
        "title_ar": "تعيين القول المنقول وشاهده في يوم السؤال",
        "requires": [], "methods": ["linguistic"], "role": "report",
        "concepts": ["خبر", "متكلم", "مخاطب", "زمن الإحالة", "موضع الشاهد"],
        "outcomes": ["jordan.general.communication", "mind.mantuq", "trace.identity"],
        "contrast_ar": "احتفظ بالقيمة وغيّر المتكلم من ناقل إلى راصد.",
        "missing_ar": "أين سطر الإخبار المنسوب إلى اليوم والوحدة المطلوبين؟"},
    "observe": {
        "title_ar": "تعيين الرصد المتعلق بالصفة والزمان والوحدة",
        "requires": ["attribute"], "methods": ["observational"], "role": "observation",
        "concepts": ["عين", "خاصية", "رصد", "جهة الإسناد", "وحدة"],
        "outcomes": ["jordan.general.inquiry_problem_solving", "ib.myp.evidence.evaluate", "world.measure"],
        "contrast_ar": "احتفظ بالمقدار وغيّر اليوم أو وحدة الرصد.",
        "missing_ar": "أين الرصد الموافق للعين واليوم والوحدة؟"},
    "change": {
        "title_ar": "استنتاج التغير بين رصدين قابلين للمقارنة",
        "requires": ["observe"], "methods": ["observational", "formal"], "role": "observation",
        "concepts": ["عين", "فترة", "قيمة ابتدائية", "قيمة نهائية", "فرق عددي", "تغير حالة"],
        "outcomes": ["mind.formal", "mind.empirical", "jordan.general.inquiry_problem_solving",
                     "jordan.science.g8.water_human_impact", "ib.myp.learning.transfer"],
        "contrast_ar": "اسحب أحد الطرفين أو أضف رصدًا مخالفًا في موضعه.",
        "missing_ar": "أي طرف من المقارنة يحتاج إلى رصد مطابق؟"},
}


def compile_inventory():
    raw = FRAMEWORK.read_bytes()
    framework = json.loads(raw)
    refs = {s["id"]: s for s in framework["sources"]}
    rows = {}
    for o in framework["objectives"]:
        rows[o["id"]] = {"id": o["id"], "kind": "NABT_OBJECTIVE", "title_ar": o["label_ar"],
                         "stage": o["stage"], "prior": o["prerequisites"], "methods": o["method_ids"],
                         "sources": [refs[k] for k in o["source_ids"]], "domains": o["domain_ids"],
                         "source_locator": {"path": str(FRAMEWORK.relative_to(ROOT)), "id": o["id"]},
                         "performance": o["skill_ar"], "contrast": o["formative"]["contrast_ar"],
                         "transfer": o["summative"]["task_ar"], "agent": o["agent_id"],
                         "original_neural_status": o["neural_status"]}
    school = school_curriculum.catalog()
    sources = {s["id"]: s for s in school["sources"]}
    for o in school["outcomes"]:
        if o["id"] in rows:
            raise ValueError("Duplicate curriculum identity")
        rows[o["id"]] = {"id": o["id"], "kind": o.get("kind", "IB_LOCAL_PEDAGOGICAL_MAPPING"),
                         "title_ar": o["statement_ar"], "stage": o.get("grade"), "prior": [],
                         "methods": [], "source_locator": o["source_locator"],
                         "sources": [{"id": k, "url": sources[k]["url"]} for k in o["source_ids"]],
                         "source_status": o["authority_status"], "profiles": o["profile_ids"],
                         "programmes": o["programmes"], "prior_metadata": "UNSPECIFIED_BY_SOURCE",
                         "assessment_methods": o["assessment_methods"],
                         "parent_outcome": o.get("parent_outcome_id"), "indicators": o.get("indicator_ids", []),
                         "strand": o.get("strand"), "evidence_kinds": o["evidence_kinds"],
                         "domains": [o.get("subject")] if o.get("subject") else []}
    for r in rows.values():
        r["successors"] = []
        r["practice_contracts"] = []
    for r in rows.values():
        for prior in r["prior"]:
            rows[prior]["successors"].append(r["id"])
    for key, skill in SKILLS.items():
        for oid in skill["outcomes"]:
            rows[oid]["practice_contracts"].append(key)
    for r in rows.values():
        r["v2_status"] = "PARTIAL_PRACTICE_CONTRACT" if r["practice_contracts"] else "INVENTORIED"
        r["whole_outcome_mastery"] = "UNMEASURED"
    return {"records": list(rows.values()), "counts_by_kind": dict(Counter(r["kind"] for r in rows.values())),
            "counts_by_status": dict(Counter(r["v2_status"] for r in rows.values())),
            "framework_sha256": sha256(raw).hexdigest(), "school_catalogs": school["parts"],
            "internal_methods": [m["id"] for m in framework["methods"]], "agent_roles": len(framework["agents"]),
            "national_coverage_complete": False, "contracts": SKILLS}
