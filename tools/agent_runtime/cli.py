"""The host CLI for persistent NABT/NTP/NTL tasks and retained source files."""
import argparse
import json
from pathlib import Path
import sys

from .catalog import coverage, list_operations
from .documents import DocumentError
from .proposals import PLAN_SCHEMA, load_plan
from .reports import export
from .runtime import AgentRuntime, HostPolicy
from .state import StateError

DEFAULT_DB = Path("artifacts/local/agent-runtime/memory.sqlite3")


def _json_file(path, maximum=512 * 1024):
    from tools.evidence_lifecycle_v1 import strict_loads
    with Path(path).open("rb") as stream:
        return strict_loads(stream.read(maximum + 1), maximum_bytes=maximum)


def _emit(value, output=None):
    raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if output:
        path = Path(output).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(raw, encoding="utf-8")
        print(json.dumps({"output": str(path.resolve())}, ensure_ascii=False))
    else:
        print(raw, end="")


def _summary(runtime, task_id, report_dir=None):
    task = runtime.snapshot(task_id)
    return {"task_id": task_id, "status": task["status"], "state_version": task["version"],
            "source_scope_status": task["source_scope_status"],
            "steps": [{"id": s["id"], "operation": s["proposal"]["operation"], "status": s["status"],
                       "attempts": s["attempts"], "residuals": (s["result"] or {}).get("residuals", [])}
                      for s in task["steps"]],
            "report": export(task, report_dir) if report_dir else None,
            "scope": "WORKFLOW_ONLY_OWNER_RANKS_PRESERVED"}


def parser():
    p = argparse.ArgumentParser(description="وكلاء نبط: مهام محفوظة عبر بوابة NTP مع إعادة فحص مستقلة")
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--output", type=Path, help="حفظ نتيجة الأمر بصيغة JSON")
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog", help="جرد جميع العمليات والتخصصات والواجبات المفتوحة")
    commands.add_parser("status", help="قدرات المضيف والاتصال بالنموذج")
    commands.add_parser("history", help="المهام المحفوظة")
    check = commands.add_parser("check", help="تنفيذ حالة مثبتة لكل عملية مع إعادة فحص مستقلة")
    check.add_argument("--directory", type=Path, required=True)
    imp = commands.add_parser("import", help="حفظ ملف UTF-8 ونُسخه")
    imp.add_argument("--file", type=Path, required=True)
    imp.add_argument("--source-id")
    search = commands.add_parser("search", help="بحث في النص الأصلي مع مواضع دقيقة")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=10)
    withdraw = commands.add_parser("withdraw")
    withdraw.add_argument("reference")
    create = commands.add_parser("create")
    create.add_argument("--goal", required=True)
    create.add_argument("--source-ref", action="append", default=[])
    plan = commands.add_parser("plan", help="فحص خطة مرتبطة بمعرّف المهمة ونسخة حالتها")
    plan.add_argument("task_id")
    plan.add_argument("--file", type=Path, required=True)
    operation = commands.add_parser("run", help="تنفيذ عملية منصبة مع حفظ جميع الإيصالات")
    operation.add_argument("--operation", choices=list_operations(), required=True)
    args_group = operation.add_mutually_exclusive_group(required=True)
    args_group.add_argument("--arguments", type=Path, help="ملف JSON لمدخلات صاحب العملية")
    args_group.add_argument("--text", help="مصدر لعملية تقبل الحقل text")
    operation.add_argument("--goal", default="تنفيذ عملية منصبة وحفظ دليلها")
    operation.add_argument("--report-dir", type=Path)
    research = commands.add_parser("research", help="قراءة مصادر وفحص العلاقات واسترجاع المراجع المنصبة")
    research.add_argument("--text")
    research.add_argument("--file", type=Path, action="append", default=[])
    research.add_argument("--goal", default="اقرأ المصادر واحفظ النتائج وشروطها والبقايا")
    research.add_argument("--question", default="")
    research.add_argument("--model", action="store_true", help="طلب خطة من نموذج مهيأ في بيئة المضيف")
    research.add_argument("--report-dir", type=Path)
    demo = commands.add_parser("demo", help="مثال مترابط من NABT وNTP وNTL")
    demo.add_argument("--without-native", action="store_true")
    demo.add_argument("--report-dir", type=Path)
    resume = commands.add_parser("resume")
    resume.add_argument("task_id")
    resume.add_argument("--retry-deferred", action="store_true")
    resume.add_argument("--report-dir", type=Path)
    for name in ("show", "replay", "cancel", "propose"):
        one = commands.add_parser(name)
        one.add_argument("task_id")
    report = commands.add_parser("report")
    report.add_argument("task_id")
    report.add_argument("--directory", type=Path, required=True)
    serve = commands.add_parser("serve", help="واجهة عربية محلية للهاتف أو الحاسوب")
    serve.add_argument("--port", type=int, default=8766)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    runtime = None
    try:
        if args.command == "catalog":
            _emit(coverage(), args.output)
            return 0
        if args.command == "check":
            from .check import run_checks
            value = run_checks(args.directory)
            _emit(value, args.output)
            return 0 if value.get("all_gateway_admitted") is True else 3
        runtime = AgentRuntime(args.db)
        command = args.command
        if command == "status":
            from .provider import ProviderConfig
            config = ProviderConfig.from_env()
            value = {"schema": "nabt.agent.status.v1", "operations": list_operations(),
                     "database": runtime.tasks.path, "model_configured": config.ready(),
                     "model_tested": False, "model": config.model or None,
                     "native_readers": {name: (Path(__file__).resolve().parents[2] / "formal/.lake/build/bin" / name).is_file()
                                        for name in ("verifiedReading", "progressiveUnitProbe", "lexicalDenotation", "scopedCompositionProbe")},
                     "scope": "AVAILABILITY_ONLY_NOT_EXECUTION_EVIDENCE"}
        elif command == "import":
            value = runtime.documents.add_file(args.file, source_id=args.source_id)
        elif command == "search":
            value = runtime.documents.search(args.query, limit=args.limit)
        elif command == "withdraw":
            value = runtime.documents.withdraw(args.reference)
        elif command == "history":
            value = runtime.tasks.history()
        elif command == "create":
            value = runtime.create(args.goal, source_refs=args.source_ref)
        elif command == "plan":
            value = runtime.accept_plan(args.task_id, _json_file(args.file))
        elif command == "show":
            value = runtime.snapshot(args.task_id)
        elif command == "cancel":
            value = runtime.tasks.cancel(args.task_id)
        elif command == "replay":
            value = runtime.replay(args.task_id)
        elif command == "propose":
            value = runtime.propose_model(args.task_id)
        elif command == "report":
            value = export(runtime.snapshot(args.task_id), args.directory)
        elif command == "serve":
            from .web import serve
            serve(runtime, port=args.port)
            return 0
        elif command == "resume":
            runtime.run(args.task_id, retry_deferred=args.retry_deferred)
            value = _summary(runtime, args.task_id, args.report_dir)
        elif command == "run":
            refs = []
            if args.text is not None:
                document = runtime.documents.add(args.text)
                refs = [document["reference"]]
                arguments = {"text": args.text}
            else:
                arguments = _json_file(args.arguments)
            task = runtime.create(args.goal, source_refs=refs)
            runtime.plan_operation(task["id"], args.operation, arguments)
            runtime.run(task["id"])
            value = _summary(runtime, task["id"], args.report_dir)
        elif command == "research":
            refs = []
            if args.text is not None:
                refs.append(runtime.documents.add(args.text)["reference"])
            for path in args.file:
                refs.append(runtime.documents.add_file(path)["reference"])
            task = runtime.create(args.goal, source_refs=refs)
            if args.model:
                proposal = runtime.propose_model(task["id"])
                if proposal["status"] != "PROPOSED":
                    _emit({"task_id": task["id"], "proposal": proposal}, args.output)
                    return 3
                runtime.accept_plan(task["id"], proposal["candidate"])
            else:
                runtime.plan_research(task["id"], question=args.question)
            runtime.run(task["id"])
            value = _summary(runtime, task["id"], args.report_dir)
        elif command == "demo":
            from .demos import demo_steps
            task = runtime.create("عرض قدرات NABT وNTP وNTL بمدخلات المثال المثبتة")
            runtime.accept_plan(task["id"], {"schema_version": PLAN_SCHEMA, "task_id": task["id"],
                                "source_state_version": task["version"],
                                "steps": demo_steps(include_native=not args.without_native)})
            runtime.run(task["id"])
            value = _summary(runtime, task["id"], args.report_dir)
        else:
            raise StateError("UNKNOWN_COMMAND")
        _emit(value, args.output)
        return 3 if type(value) is dict and (value.get("status") in ("PARTIAL", "DEFER") or value.get("valid") is False) else 0
    except (ValueError, OSError, KeyError, TypeError) as error:
        _emit({"status": "BLOCK", "error": type(error).__name__, "message": str(error)[:1000]}, args.output)
        return 2
    finally:
        if runtime is not None:
            runtime.documents.close()
