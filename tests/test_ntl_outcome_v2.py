import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools.grammar_catalog import ntp
from tools.lexical_training import ntl_outcome_v2 as lessons, outcome_evidence, outcome_model, teaching
from tools.lexical_training import train_outcome_v2 as training
from tools.lexical_training.outcome_catalog import compile_inventory, DATA, ROOT, SKILLS
from tools.lexical_training.train_outcome_v2 import run_cycle


NATIVE = all((ROOT / "formal/.lake/build/bin" / exe).is_file()
             for exe in ("temporalContextProbe", "scopedCompositionProbe"))
if os.environ.get("NABT_REQUIRE_IO_GATEWAY_NATIVE") == "1" and not NATIVE:
    raise RuntimeError("Outcome acquisition requires temporal and arithmetic owners")
requires_comparison = unittest.skipUnless(NATIVE, "build the temporal and arithmetic owners")


def example(name):
    raw = (ROOT / "examples/ntl_outcome_v2" / (name + ".json")).read_bytes()
    return json.loads(raw)["payload"]["input"]["lesson"]


class OutcomeTest(unittest.TestCase):
    def test_inventory_counts_links_and_unmapped(self):
        inv = compile_inventory()
        rows = {r["id"]: r for r in inv["records"]}
        self.assertEqual((len(rows), inv["counts_by_status"]["PARTIAL_PRACTICE_CONTRACT"]), (90, 10))
        for r in rows.values():
            self.assertTrue(r["sources"] and r["source_locator"])
            for p in r["prior"]:
                self.assertIn(r["id"], rows[p]["successors"])
        goal = rows["jordan.science.g8.water_quality_conservation"]
        self.assertEqual(goal["parent_outcome"], "jordan.science.g8.water_human_impact")
        report = lessons.run({**example("cycle"), "outcome_id": goal["id"]})
        self.assertEqual((report["status"], report["whole_outcome_mastery"]), ("DEFER", "UNMEASURED"))

    @requires_comparison
    def test_conflicting_and_withdrawn_support(self):
        req = example("withdraw")
        result = teaching.run_lesson(req)
        self.assertEqual(result["previous_packet"]["reference"]["value"], -4)
        self.assertEqual(result["packet"]["reference"]["decision"], "MISSING")
        self.assertEqual(result["next_step"]["days"], [11])
        self.assertEqual(len(result["revision"]["removed_support"]), 1)
        src = json.loads((DATA / "transfer.json").read_bytes())["documents"]
        req["problem"]["text"] = src["stream_dispute"]
        self.assertEqual(teaching.run_lesson(req)["packet"]["reference"]["decision"], "CONFLICT")

    @requires_comparison
    def test_teaching_pairs_are_reparsed(self):
        r = lessons.run(example("teach"))
        self.assertEqual([p["answer"]["decision"] for p in r["exercises"]], ["MISSING", "DELTA"])
        self.assertEqual(r["exercises"][1]["answer"], r["demonstration"])
        for p in r["exercises"]:
            self.assertTrue(all(p["grades"].values()))

    def test_reading_reception_and_speakers_are_distinct(self):
        req = example("compare")
        req.update(skill="attribute", outcome_id="mind.mantuq")
        req["problem"]["days"] = [11]
        r = lessons.run(req)["packet"]
        self.assertEqual((r["reference"]["value"],len(r["reference"]["witness_ids"])), (17,1))
        selected = next(s for s in r["source_rows"] if s["id"] in r["reference"]["witness_ids"])
        self.assertEqual(selected["origin"], "هند")

    def test_model_cannot_authorize_native_failure(self):
        with patch.object(outcome_evidence.records.temporal, "native", return_value={"available": False}):
            r = lessons.run(example("compare"))
            self.assertEqual(r["status"], "DEFER")
            self.assertEqual(r["packet"]["prediction"]["value"], -4)
            self.assertIsNone(r["packet"]["reference"])
            self.assertIsNone(r["packet"]["grade"])

    @requires_comparison
    def test_missing_model_keeps_owner_and_no_grade(self):
        with patch.object(outcome_model, "load", side_effect=FileNotFoundError):
            result = lessons.run(example("compare"))
            p = result["packet"]
            self.assertEqual(p["reference"]["value"], -4)
            self.assertIsNone(p["grade"])
            self.assertIsNone(p["prediction"])
            self.assertEqual(result["next_step"], {"action": "RESTORE_LEARNER_MODEL"})

    def test_unloadable_model_keeps_reference_in_teaching(self):
        req = {**example("teach"), "outcome_id": "mind.mantuq", "skill": "attribute"}
        req["problem"]["days"] = [11]
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "model.json").write_text("[]")
            with patch.object(outcome_model, "DATA", Path(directory)):
                result = lessons.run(req)
        self.assertEqual(result["demonstration"]["value"], 17)
        self.assertTrue(result["exercises"])
        for item in [result, *result["exercises"]]:
            self.assertEqual(item["next_step"], {"action": "RESTORE_LEARNER_MODEL"})

    def test_annotated_spans_identify_utf8_witnesses_at_end_of_text(self):
        header, first, last = "عنوان", "أوّل", "أخير"
        body = "\n".join((header, first, last))
        source = body.encode("utf-8")
        # Locate the two literal witnesses directly in the bytes, in reverse row order.
        rows = []
        for word in (last, first):
            raw = word.encode("utf-8")
            start = source.index(raw)
            rows.append({"id": word, "witness": {"utf8_span": [start, start + len(raw)]}})
        for suffix in ("", "\n"):
            with self.subTest(suffix=suffix):
                for line, word in ((1, first), (2, last)):
                    case = {"expected": {"decision": "OBSERVED", "value": 1, "lines": [line]}}
                    answer = training.annotated_answer(case, {"text": body + suffix}, rows)
                    self.assertEqual(answer["witness_ids"], [word])

    def test_failed_retention_blocks_cli_and_single_target_owner(self):
        # Strong transfer predictions cannot certify retention or an unattempted stage.
        trained = outcome_model.load()
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(training, "practice_score", return_value=0), \
                patch.object(outcome_model, "fit", return_value=(trained, [1])), \
                patch.object(sys, "argv", ["train_outcome_v2", "--output-dir", directory]):
            self.assertEqual(training.main(), 1)
            report = json.loads((Path(directory) / "evaluation.json").read_bytes())
            single = lessons.run({**example("cycle"), "outcome_id": "mind.mantuq"})
        skills = report["assessment"]["skills"]
        self.assertEqual(report["stages"][-1]["action"], "RETENTION_FAILED")
        self.assertEqual(skills["attribute"]["trained"], skills["attribute"]["total"])
        self.assertEqual(skills["attribute"]["state"], "RETENTION_FAILED")
        for skill in ("observe", "change"):
            self.assertEqual(skills[skill]["state"], "NOT_REACHED")
            self.assertEqual(skills[skill]["blocked_by"], "attribute")
        self.assertEqual(single["status"], "REVIEW")

    def test_empty_cycle_cannot_certify_acquisition(self):
        with self.assertRaises(ValueError):
            run_cycle([])

    def test_reject_changed_scope_or_forged_grade(self):
        r = example("withdraw")
        r["previous"]["days"] = [7,11]
        self.assertEqual(teaching.run_lesson(r)["status"], "INVALID_INPUT")
        r = example("compare")
        r["problem"]["gold"] = {"degree": 100}
        self.assertEqual(teaching.run_lesson(r)["status"], "INVALID_INPUT")
        self.assertEqual(teaching.run_lesson({**example("compare"),"skill":"attribute"})["status"],"INVALID_INPUT")

    def test_receipt_and_source_paths(self):
        l = example("withdraw")
        r = lessons.run(l)
        sources, _ = ntp._lesson_sources(l, r)
        self.assertEqual([s["text"] for s in sources], [l["problem"]["text"],l["previous"]["text"]])
        self.assertTrue(teaching.verify_lesson(r, expected_lesson=l)["valid"])
        forged = copy.deepcopy(r)
        forged["packet"]["reference"]["value"] = 10
        self.assertFalse(teaching.verify_lesson(forged, expected_lesson=l)["valid"])

    def test_outside_grammar_requests_reader_review(self):
        req = example("compare")
        req["problem"]["text"] = "تراجع عدد الأسماك هذا الأسبوع."
        r = lessons.run(req)
        self.assertEqual(r["status"], "DEFER")
        self.assertEqual(r["next_step"]["reason"], "OUTSIDE_GRAMMAR")

    @requires_comparison
    def test_staged_practice_and_frozen_manual_annotations(self):
        model, run = run_cycle(SKILLS)
        self.assertEqual(outcome_model.serialize(model), (DATA / "model.json").read_bytes())
        expected = (ROOT / "evidence/ntl_outcome_v2/evaluation.json").read_bytes()
        self.assertEqual(outcome_model.serialize(run), expected)
        held = json.loads((DATA / "transfer.json").read_bytes())
        train = json.loads((DATA / "practice.json").read_bytes())
        self.assertTrue({d.splitlines()[0] for d in held["documents"].values()}.isdisjoint(
            row["problem"]["text"].splitlines()[0] for row in train))
        self.assertEqual([s["skill"] for s in run["stages"]], ["attribute","observe","change"])
        self.assertEqual(run["stages"][-1]["action"], "TRANSFER_WITHOUT_UPDATE")
        a = run["assessment"]["skills"]
        self.assertEqual([a[s]["total"] for s in SKILLS], [7,8,8])
        self.assertTrue(all(a[s]["state"] == "MEETS_LOCAL_TRANSFER_GATE" for s in SKILLS))
