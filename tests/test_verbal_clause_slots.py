"""Targeted checks for the verbal-clause slot reader (contract v3), with counter-cases.

Synthetic candidate inputs are written to a temporary folder; nothing in the owner's demo or
in the frozen package is changed. Each counter-case must be refused for the stated reason.
"""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.grammar_catalog import frozen_word_package as frozen
from tools.grammar_catalog import lexical_candidates as cand
from tools.grammar_catalog import verbal_clause as vc
from nabt.corpus_evidence import lookup_clusters

FORM_IV = {"root": "غلق", "pattern": "أَفْعَلَ", "pos": "فعل ماضٍ", "verb_form": "IV",
           "aspect": "ماضٍ", "voice": "معلوم", "lemma": "أَغْلَقَ", "location": "synthetic"}
CLAUSE = "أَغْلَقَ الرَّجُلُ الْبَابَ، ثُمَّ خَرَجَ مِنَ الْبَيْتِ."


def candidate_file(folder, entries):
    path = Path(folder) / "candidates.json"
    path.write_text(json.dumps({"schema": cand.INPUT_SCHEMA, "authority": "CANDIDATE_ONLY_NOT_A_LICENCE",
                                "producer": {"test": True}, "entries": entries}, ensure_ascii=False), encoding="utf-8")
    return path


def entry(text, lines=(1, 2)):
    return {"text": text, "lines": list(lines), "path": "synthetic", "dictionary_sha256": "0" * 64,
            "headword": "x", "utf8_span": [0, 1], "sha256": "0" * 64}


class SlotReading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.path = candidate_file(cls.folder.name, [{"surface": "أَغْلَقَ", "analyses": [FORM_IV]}])
        cls.report = vc.read_text(CLAUSE, "slots-test", candidate_path=cls.path,
                                  package_path=Path(cls.folder.name) / "absent.tsv")

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_every_addition_is_a_recorded_slot_attempt(self):
        first = self.report["clauses"][0]
        self.assertEqual(first["status"], "READ")
        attempts = first["slot_traces"][0]["attempts"]
        self.assertEqual([(a["slot"]["id"], a["verdict"]) for a in attempts],
                         [("V", "FILLED"), ("SUBJECT", "FILLED"), ("OBJECT", "FILLED")])
        for a in attempts:
            self.assertIn("state_before", a)
            self.assertIn("state_after", a)
            self.assertTrue(a["slot"]["capacity"])
        self.assertEqual(attempts[0]["state_after"]["open_slots"], ["SUBJECT", "OBJECT"])
        self.assertTrue(attempts[1]["state_after"]["core_complete"])
        trace = first["slot_traces"][0]
        self.assertEqual(trace["saturation_status"], "NOT_SATURATED_IN_DOMAIN")
        self.assertEqual(trace["existing_core_owner"]["owner"], "nabt.discourse_reader._Reader.verbal")

    def test_preposition_opens_a_complement_slot_across_the_word_boundary(self):
        attempts = self.report["clauses"][1]["slot_traces"][0]["attempts"]
        pp = [a for a in attempts if a["slot"]["id"] == "EXT_PP"][0]
        self.assertEqual(pp["verdict"], "EXTENDED")
        self.assertIn("COMPLEMENT", pp["state_after"]["open_slots"])
        word = [w for w in self.report["word_level"] if w["surface"] == "مِنَ"][0]
        self.assertTrue(word["construction_continues"])
        self.assertEqual(word["syllables"]["status"], "PENDING")

    def test_boundary_is_clue_plus_no_fit_never_saturation(self):
        boundary = self.report["clauses"][0]["boundary"]
        self.assertEqual(boundary["status"], "LOCAL_STOP_CERTIFIED")
        self.assertEqual([c["verdict"] for c in boundary["following_checks"]], ["NO_FIT", "NO_FIT"])
        self.assertEqual(boundary["next_clause_opens"], "V_FILLED")
        self.assertTrue(boundary["not_a_saturation_claim"])
        self.assertIn("THUMMA", [c["kind"] for c in boundary["clues_kept_from_source"]])
        self.assertEqual(self.report["paragraph"]["saturation_status"], "NOT_ESTABLISHED")

    def test_hidden_subject_reference_stays_open(self):
        subject = self.report["clauses"][1]["reading"]["subject"]
        self.assertEqual(subject["kind"], "HIDDEN_PRONOUN")
        self.assertEqual(subject["antecedent"]["status"], "OPEN")
        self.assertIsNone(subject["antecedent"]["selected"])
        self.assertIn({"referent": "REFERENT_NOT_MENTIONED_IN_TEXT"}, subject["antecedent"]["alternatives"])
        self.assertEqual(subject["world_causer"], "NOT_ESTABLISHED")
        self.assertFalse(self.report["event_occurrence_established"])

    def test_thumma_applied_only_with_obligations(self):
        relation, = self.report["relations"]
        self.assertEqual(relation["status"], "APPLIED")
        self.assertIn("ORDER_MAY_BE_OF_REPORTING_NOT_OF_EVENTS", relation["obligations"])
        self.assertIn("EVENT_OCCURRENCE_NOT_ESTABLISHED", relation["obligations"])


class CounterCases(unittest.TestCase):
    def test_wrong_witness_inventory_makes_candidate_checks_unavailable(self):
        with tempfile.TemporaryDirectory() as folder:
            path = candidate_file(folder, [{"surface": "أَغْلَقَ", "analyses": [FORM_IV]}])
            cand.inventory.cache_clear()
            try:
                with patch.object(cand, "INVENTORY_SHA256", "0" * 64):
                    report = vc.read_text(CLAUSE, "wrong-witness", candidate_path=path,
                                          package_path=Path(folder) / "absent.tsv")
            finally:
                cand.inventory.cache_clear()
        self.assertEqual(report["candidate_input"]["status"], "CANDIDATE_CHECKS_UNAVAILABLE")
        self.assertEqual(report["clauses"][0]["status"], "DEFER")
        self.assertEqual(report["relations"][0]["status"], "NOT_APPLIED")

    def test_masdar_is_not_read_as_verb(self):
        bare = entry("# ن ق ل نقل الشيء تحويله من موضع إلى موضع\n")
        self.assertIsNone(cand._verb_occurrence(bare, "نقل", "نقل", "I"))
        with_bab = entry("# ن ق ل نقل الشيء تحويله من موضع إلى موضع وبابه نصر\n")
        self.assertEqual(cand._verb_occurrence(with_bab, "نقل", "نقل", "I")["basis"], "BAB_STATEMENT")

    def test_noun_whose_harakat_do_not_match_is_not_checked(self):
        geminate = cand._pattern_matches("فَعْل", "رفف", lookup_clusters("رَفّ"), False)
        self.assertFalse(geminate["met"])
        vowel = cand._pattern_matches("فِعَال", "كتب", lookup_clusters("كَتَاب"), False)
        self.assertEqual(vowel["reason"], "VOWEL_DIFFERS")
        verb_as_noun, _ = cand.check_noun("خَرَجَ", {"root": "خرج", "pos": "مصدر", "pattern": "فَعَل"})
        self.assertIn("INDEFINITE_FORM_HAS_TANWIN", verb_as_noun["unmet"])
        self.assertEqual(verb_as_noun["status"], "CANDIDATE_ONLY")

    def test_no_subject_is_attributed_without_evidence(self):
        report = vc.read_text("خَلَقْتُ الْإِنسَانَ.", "attached-subject",
                              candidate_path=Path("/nonexistent/c.json"), package_path=Path("/nonexistent/p.tsv"))
        clause = report["clauses"][0]
        for reading in ([clause["reading"]] if clause["status"] == "READ" else clause.get("readings", [])):
            self.assertNotEqual(reading["subject"]["kind"], "OVERT")
            self.assertEqual(reading["subject"]["kind"], "ATTACHED_PRONOUN")
            self.assertEqual(reading["subject"]["surface"], "تُ")
        reasons = {f["reason"] for f in clause.get("rejected_alternatives", clause.get("reasons", []))}
        self.assertIn("OVERT_SUBJECT_NEEDS_THIRD_PERSON_VERB", reasons)

    def test_withdrawn_candidate_source_defers(self):
        report = vc.read_text(CLAUSE, "withdrawn", candidate_path=Path("/nonexistent/c.json"),
                              package_path=Path("/nonexistent/p.tsv"))
        self.assertEqual(report["candidate_input"]["status"], "CANDIDATE_INPUT_ABSENT")
        self.assertEqual(report["clauses"][0]["reasons"][0]["reason"], "NO_VERB_READING_FROM_ANY_SOURCE")
        self.assertEqual(report["relations"][0]["status"], "NOT_APPLIED")

    def test_changed_frozen_package_is_reported_and_not_used(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "word_analysis.tsv"
            path.write_text("location\tform_key\n1:1:1\tabc\n", encoding="utf-8")
            loaded = frozen.load(path)
        self.assertEqual(loaded["status"], "PACKAGE_SHA_DIFFERS")
        self.assertEqual(frozen.lookup(loaded, "مِنَ")["analyses"], [])

    def test_candidate_source_changed_after_run_fails_receipt_verification(self):
        # The gateway replays in a separate worker process, so the real input path is used:
        # its bytes are changed for the check and restored in every case.
        from tools.grammar_catalog import gateway
        from tools.lexical_training import ifadah_programs as owner
        path = cand.DEFAULT_INPUT
        if not path.exists():
            self.skipTest("no local candidate export at " + str(path))
        original = path.read_bytes()
        request = {"schema": "nabt.io.request.v1", "route": "ntp", "payload": {
            "operation": "cognitive.lesson", "input": {"lesson": {
                "schema": owner.SCHEMA, "mode": "understand", "source_id": "hash-change", "text": CLAUSE}}}}
        receipt = gateway.run(deepcopy(request))
        reading = json.dumps(receipt, ensure_ascii=False)
        self.assertIn(sha256(original).hexdigest(), reading)   # the input identity is in the receipt
        try:
            self.assertTrue(gateway.accept_output(receipt, expected_request=request)["valid"])
            changed = json.loads(original)
            for item in changed["entries"]:
                if item["surface"] == "أَغْلَقَ":
                    for analysis in item["analyses"]:
                        analysis["verb_form"] = "I"
            path.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
            verdict = gateway.accept_output(receipt, expected_request=request)
            self.assertFalse(verdict["valid"])
            self.assertIn("REPLAY_MISMATCH", verdict.get("message", ""))
        finally:
            path.write_bytes(original)
        self.assertEqual(path.read_bytes(), original)
        self.assertTrue(gateway.accept_output(receipt, expected_request=request)["valid"])

class ReviewFixes(unittest.TestCase):
    """Monitor/auditor findings of 2026-12-03, each turned into a check."""

    def test_pronoun_face_kept_for_first_person_verb(self):
        report = vc.read_text("قُلْتُ أَنَا.", "pronoun-face", candidate_path=Path("/nonexistent/c.json"),
                              package_path=Path("/nonexistent/p.tsv"))
        clause = report["clauses"][0]
        self.assertEqual([f["face"] for f in clause["pending_faces"]], ["EMPHASIS_OF_VERB_PRONOUN"])
        self.assertFalse([a for a in clause["failed_attempts"]
                          if a["element"] and a["element"]["surface"] == "أَنَا" and a["verdict"] == "NO_FIT"
                          and a["slot"]["id"] == "SUBJECT"])

    def test_nothing_is_tried_in_an_unopened_object_slot(self):
        report = vc.read_text("خَرَجَ الرَّجُلُ الْبَيْتَ.", "unopened", candidate_path=Path("/nonexistent/c.json"),
                              package_path=Path("/nonexistent/p.tsv"))
        tried = [a for a in report["clauses"][0]["failed_attempts"] if a["slot"]["id"] == "OBJECT"]
        self.assertTrue(tried)
        self.assertEqual({a["reason"] for a in tried}, {"OBJECT_SLOT_NOT_OPENED_NO_TRANSITIVITY_WITNESS"})
        self.assertEqual({a["verdict"] for a in tried}, {"PENDING"})

    def test_existing_core_owner_refusal_is_binding(self):
        with tempfile.TemporaryDirectory() as folder:
            path = candidate_file(folder, [{"surface": "أَغْلَقَ", "analyses": [FORM_IV]}])
            with patch.object(vc._Reader, "verbal", return_value=[]):
                report = vc.read_text(CLAUSE, "owner-refuses", candidate_path=path,
                                      package_path=Path(folder) / "absent.tsv")
        first = report["clauses"][0]
        self.assertEqual(first["status"], "DEFER")
        self.assertIn("EXISTING_CORE_OWNER_DOES_NOT_LICENSE_SYNTAX", {f["reason"] for f in first["reasons"]})
        self.assertEqual(report["relations"][0]["status"], "NOT_APPLIED")


if __name__ == "__main__":
    unittest.main()
