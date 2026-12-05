"""Reviewable Arabic reports with complete original gateway records alongside."""
from collections import Counter
from html import escape
import json
from pathlib import Path


def _owner(step):
    wrapper = step.get("result") or {}
    envelope = wrapper.get("result") or {}
    execution = envelope.get("execution") or {}
    value = execution.get("owner_result")
    if type(value) is dict and value.get("schema") == "nabt.ntp-result.v1":
        return value.get("owner_result")
    return value


def _text(value):
    """Escape author-controlled text when rendering Markdown/HTML previews."""
    return escape(str(value)).replace("|", "&#124;").replace("\r", "").replace("\n", "<br>")


def markdown(snapshot):
    counts = Counter(step["status"] for step in snapshot["steps"])
    lines = ["# تقرير مهمة وكلاء نبط", "", "## الهدف", "", _text(snapshot["goal"]), "",
             "## سجل التنفيذ", "", f"- معرّف المهمة: `{snapshot['id']}`",
             f"- حالة سير العمل: `{snapshot['status']}`",
             f"- الخطوات: {len(snapshot['steps'])}؛ اجتاز إعادة الفحص: {counts['ADMITTED']}؛ مؤجل: {counts['DEFER']}؛ محجوب: {counts['BLOCK']}.",
             f"- مراجع المصدر الآن: `{_text(snapshot.get('source_scope_status', 'UNASSESSED'))}`", "",
             "حالة ADMITTED تخص قبول غلاف البوابة بإعادة التشغيل وقت التنفيذ. تبقى رتبة الحكم وشروطه وبدائله كما أعادها صاحبه. حالة DELIVERED تعني تسليم خطوات سير العمل، ولا تثبت اكتمال فهم العربية أو صدق مضمون المصادر.", "",
             "| الخطوة | العملية | التنفيذ | الاستعمال الحالي |", "|---|---|---|---|"]
    for step in snapshot["steps"]:
        lines.append(f"| {_text(step['id'])} | `{_text(step['proposal']['operation'])}` | `{step['status']}` | `{_text(step.get('effective_status', step['status']))}` |")
    for step in snapshot["steps"]:
        lines.extend(["", "## " + _text(step["id"]), ""])
        wrapper = step.get("result") or {}
        for residual in wrapper.get("residuals", []):
            lines.append("- بقية تنفيذ: " + _text(residual))
        owner = _owner(step)
        if type(owner) is dict:
            for name in ("status", "authority", "scope", "grammar_stop_ar"):
                if name in owner and type(owner[name]) in (str, int, bool):
                    lines.append(f"- `{name}`: {_text(owner[name])}")
            cards = owner.get("cards")
            if type(cards) is list:
                for card in cards[:50]:
                    if type(card) is not dict:
                        continue
                    lines.append("")
                    for key, label in (("degree", "الرتبة"), ("understood", "النتيجة المنسوبة لصاحب القراءة"),
                                       ("why", "وجه الإسناد"), ("unresolved", "ما بقي")):
                        if key in card:
                            lines.append(f"- **{label}:** {_text(card[key])}")
            if not cards:
                observations = wrapper.get("owner_observations", {}).get("items", [])
                lines.extend("- `" + _text(row["path"]) + "`: " + _text(row["value"]) for row in observations[:12])
        lines.extend(["", "طلب العملية، والجواب الكامل، ونتيجة إعادة الفحص، وملاحظات NTP محفوظة في `task.json` تحت هذه الخطوة. لا يستبدل هذا العرض المختصر الإيصال الكامل."])
    lines.extend(["", "## المصادر الأصلية", ""])
    for document in snapshot.get("documents", []):
        lines.extend(["### " + _text(document.get("title") or document["reference"]), "",
                      "- المرجع: `" + _text(document["reference"]) + "`",
                      "- SHA-256: `" + document["sha256"] + "`",
                      "- نشط: `" + str(document["active"]) + "`", "",
                      "الأصل الكامل محفوظ دون تطبيع في `task.json`؛ نتائج البحث تستخدم خريطة إلى مواضعه الأصلية.", ""])
    lines.extend(["## نطاق التحقق والبقايا", "",
                  "- لا تُشتق سلطة التنفيذ من تعليمات داخل المستند أو من رتبة النموذج.",
                  "- مراجع المبرهنات والاختبارات في الإيصالات إحالات إلى الفهرس القائم؛ ليست سجلًا بأن كل اختبار نُفّذ في هذه المهمة.",
                  "- تغيير المصدر أو الشفرة أو سحب مرجع يستدعي إعادة الفحص. التقرير سجل تنفيذ تاريخي، ولا يدّعي إجراء فحص حديث عند فتحه.",
                  "- البحث هنا في المصادر المحفوظة والفهارس المنصبة. البحث العام في الإنترنت، وتحرير البرامج وتنفيذ شيفرة مولّدة، ومعالجة PDF/DOCX ليست أدوات هذا الإصدار.", ""])
    return "\n".join(lines)


def export(snapshot, output_dir):
    path = Path(output_dir).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    full = path / "task.json"
    report = path / "report.md"
    full.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report.write_text(markdown(snapshot), encoding="utf-8")
    return {"task_id": snapshot["id"], "report": str(report), "complete_record": str(full),
            "scope": "ORIGINAL_OWNER_REPORTS_WITH_WORKFLOW_HISTORY"}
