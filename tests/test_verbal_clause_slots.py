"""Targeted checks for the verbal-clause slot reader (contracts v3 and v4), with counter-cases.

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
        # v4.2 C3: خَرَجَ is NO_FIT only because no installed source reads it as a noun.
        self.assertEqual(boundary["status"], "LOCAL_STOP_AT_BOUNDARY_CLUE_IN_INSTALLED_LEXICON")
        self.assertEqual(boundary["local_to"]["lexicon"]["profile_id"], self.report["lexicon"]["profile_id"])
        self.assertTrue(boundary["decided_before_cut"])
        self.assertTrue(boundary["faces_checked"])
        self.assertEqual(boundary["domain"], vc.BOUNDARY_DOMAIN)
        self.assertEqual([c["verdict"] for c in boundary["following_checks"]], ["NO_FIT", "NO_FIT_IN_INSTALLED_LEXICON"])
        self.assertEqual(boundary["next_clause_opens"], "V_FILLED")
        self.assertTrue(boundary["not_a_saturation_claim"])
        self.assertIn("THUMMA", [c["kind"] for c in boundary["clues_kept_from_source"]])
        self.assertEqual(self.report["paragraph"]["saturation_status"], "NOT_ESTABLISHED")

    def test_candidate_read_word_is_not_labelled_qac(self):
        # second rerun audit F5: an injected candidate reading is not logged again as a QAC reading
        word, = [w for w in self.report["words"] if w["surface"] == "أَغْلَقَ"]
        self.assertEqual(word["outcome"], "READ_FROM_CHECKED_CANDIDATE")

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
        self.assertEqual(relation["status"], "APPLIED_IN_SIDE_READING")
        self.assertEqual(relation["authority"], vc.AUTHORITY)
        self.assertEqual([(c["component"], c["status"]) for c in relation["components"]],
                         [("TASHRIK", "DISPUTED"), ("TARTIB", "DISPUTED"), ("MUHLA", "DISPUTED")])
        self.assertEqual(relation["components_witness"]["lines"], [2613, 2614])
        self.assertIn("EACH_COMPONENT_IS_DISPUTED", relation["obligations"])
        self.assertEqual(self.report["status"], "SIDE_READING_COMPLETE")
        self.assertEqual(self.report["contract_v4_sha256"], vc.CONTRACT_V4_SHA256)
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


OWNER_SENTENCE = "حَمَلَ الرَّجُلُ الْكِتَابَ مِنَ الْبَيْتِ، ثُمَّ خَرَجَ."
NO_INPUT = {"candidate_path": Path("/nonexistent/c.json"), "package_path": Path("/nonexistent/p.tsv")}


class BoundaryBeforeCut(unittest.TestCase):
    """Contract v4 A2: the boundary comes from every live face's capacity, never from the clue."""

    def clauses(self, text):
        return vc.read_text(text, "boundary-test", **NO_INPUT)["clauses"]

    def test_comma_does_not_cut_when_the_next_element_fits(self):
        clause, = self.clauses("حَمَلَ الرَّجُلُ، الْكِتَابَ.")
        self.assertEqual(clause["status"], "READ")
        self.assertEqual(clause["reading"]["object"]["surface"], "الْكِتَابَ")
        decision = clause["segmentation"]["element_decisions"][-1]
        self.assertEqual((decision["verdict"], decision["clue_status"]), ("FIT", "CLUE_NOT_A_BOUNDARY"))

    def test_no_fit_without_a_clue_closes_but_is_not_certified(self):
        first, second = self.clauses("حَمَلَ الرَّجُلُ الْكِتَابَ خَرَجَ.")
        # v4.3 D1: خَرَجَ is NO_FIT_IN_INSTALLED_LEXICON, so the close is named local to the lexicon.
        self.assertEqual(first["boundary"]["status"], "NO_FIT_WITHOUT_CLUE_IN_INSTALLED_LEXICON")
        self.assertIsNotNone(first["boundary"]["local_to"])
        self.assertIsNone(first["boundary"]["certificate"])
        self.assertEqual(second["text"], "خَرَجَ")

    def test_vowelled_thumma_is_no_fit_but_unvowelled_is_pending(self):
        first = self.clauses("حَمَلَ الرَّجُلُ الْكِتَابَ، ثُمَّ خَرَجَ.")[0]
        self.assertEqual(first["boundary"]["status"], "LOCAL_STOP_AT_BOUNDARY_CLUE_IN_INSTALLED_LEXICON")
        self.assertEqual({r["verdict"] for r in first["boundary"]["following_checks"][0]["reasons"]}, {"NO_FIT"})
        # With OBJECT still open, what follows thumma may be a coordinated object; no installed source
        # reads خَرَجَ as a noun, so it is NO_FIT_IN_INSTALLED_LEXICON (coverage, not grammar, v4.2 C1).
        open_object = self.clauses("حَمَلَ الرَّجُلُ، ثُمَّ خَرَجَ.")[0]
        self.assertEqual([c["verdict"] for c in open_object["boundary"]["following_checks"]],
                         ["NO_FIT", "NO_FIT_IN_INSTALLED_LEXICON"])
        self.assertEqual(open_object["boundary"]["following_checks"][1]["relative_to"], "INSTALLED_LEXICON")
        self.assertEqual(open_object["boundary"]["status"], "LOCAL_STOP_AT_BOUNDARY_CLUE_IN_INSTALLED_LEXICON")
        reasons = {r["reason"] for r in open_object["boundary"]["following_checks"][0]["reasons"]}
        self.assertIn("CONJUNCTION_PARTICLE_FILLS_NO_SLOT", reasons)   # tried in the open OBJECT slot
        bare = self.clauses("حَمَلَ الرَّجُلُ ثم خَرَجَ.")[0]
        self.assertEqual(bare["boundary"]["following_checks"][0]["verdict"], "PENDING")
        self.assertEqual((bare["boundary"]["status"], bare["boundary"]["reason"]),
                         ("BOUNDARY_NOT_CERTIFIED", "FOLLOWING_FIT_PENDING"))

    def test_every_live_face_is_checked_and_recorded(self):
        first = self.clauses(OWNER_SENTENCE)[0]
        decisions = first["segmentation"]["element_decisions"]
        subject_step = decisions[0]
        self.assertEqual(subject_step["element"]["surface"], "الرَّجُلُ")
        face, = subject_step["faces"]       # the bare V face: SUBJECT stays open until the clause closes
        self.assertEqual(face["state"]["open_slots"], ["SUBJECT", "OBJECT"])
        self.assertEqual(decisions[-1]["decision"], "CLAUSE_CLOSES_BEFORE_IT")
        self.assertEqual(decisions[-1]["element"]["surface"], "ثُمَّ")

    def test_no_live_face_leaves_the_boundary_uncertified(self):
        # v4.3 D2: an element set aside as PENDING (الْمَرْأَةُ) no longer empties the faces; the
        # following elements are tried on the core faces, and the boundary stays uncertified.
        first = self.clauses("وَضَعَتِ الْمَرْأَةُ الْكِتَابَ، ثُمَّ أَخْرَجَ الْمَاءَ.")[0]
        self.assertEqual(first["status"], "DEFER")
        self.assertEqual((first["boundary"]["status"], first["boundary"]["reason"]),
                         ("BOUNDARY_NOT_CERTIFIED", "ELEMENTS_SET_ASIDE_AS_PENDING"))
        self.assertTrue(first["boundary"]["decided_before_cut"])
        self.assertTrue(all(c["faces"] for c in first["boundary"]["following_checks"]))
        self.assertEqual(first["boundary"]["faces_basis"]["set_aside"], ["الْمَرْأَةُ"])
        # No live face at all (V not filled: no installed reading of نَقَلَتْ without the input).
        unread = self.clauses("نَقَلَتْ سَلْمَى الْمِصْبَاحَ، ثُمَّ أَغْلَقَتِ النَّافِذَةَ.")[0]
        self.assertEqual((unread["boundary"]["status"], unread["boundary"]["reason"]),
                         ("BOUNDARY_NOT_CERTIFIED", "NO_LIVE_FACE_CLUE_ONLY"))
        self.assertFalse(unread["boundary"]["decided_before_cut"])


class RerunAuditFixes(unittest.TestCase):
    """Findings of the auditor's independent rerun of 87c1a08 (contract v4.1)."""

    def clauses(self, text):
        return vc.read_text(text, "rerun-audit", **NO_INPUT)

    def test_delayed_subject_stays_in_its_clause(self):
        for text in ("خَرَجَ مِنَ الْبَيْتِ الرَّجُلُ.", "حَمَلَ الْكِتَابَ الرَّجُلُ."):
            clause, = self.clauses(text)["clauses"]
            self.assertEqual(clause["status"], "READ", text)
            self.assertEqual((clause["reading"]["subject"]["kind"], clause["reading"]["subject"]["surface"]),
                             ("OVERT", "الرَّجُلُ"), text)
        v_o_s, = self.clauses("حَمَلَ الْكِتَابَ الرَّجُلُ.")["clauses"]
        core = v_o_s["reading"]["existing_core_owner"]          # v4.2 C6: called in role order
        self.assertEqual(core["status"], "EXISTING_OWNER_CALLED")
        self.assertEqual((core["core_tokens"], core["text_order"]),
                         (["حَمَلَ", "الرَّجُلُ", "الْكِتَابَ"], ["حَمَلَ", "الْكِتَابَ", "الرَّجُلُ"]))

    def test_object_after_a_prepositional_phrase_is_searched_before_the_cut(self):
        report = self.clauses("حَمَلَ الرَّجُلُ مِنَ الْبَيْتِ الْكِتَابَ، ثُمَّ خَرَجَ.")
        first = report["clauses"][0]
        self.assertEqual(first["reading"]["object"]["surface"], "الْكِتَابَ")
        self.assertEqual(first["boundary"]["status"], "LOCAL_STOP_AT_BOUNDARY_CLUE_IN_INSTALLED_LEXICON")

    def test_noun_outside_the_domain_is_pending_not_no_fit(self):
        first = self.clauses("حَمَلَ الرَّجُلُ الْكِتَابَ الْكَبِيرَ، ثُمَّ خَرَجَ.")["clauses"][0]
        decision = [d for d in first["segmentation"]["element_decisions"] if d["element"]["surface"] == "الْكَبِيرَ"][0]
        self.assertEqual(decision["verdict"], "PENDING")
        self.assertIn("NO_OPEN_NOUN_SLOT_IN_DOMAIN_CONSTRUCTION_OUTSIDE_DOMAIN", {r["reason"] for r in decision["reasons"]})
        self.assertNotIn(first["boundary"]["status"], vc.CERTIFIED)          # v4.3 D5: neither certificate

    def test_thumma_is_not_applied_across_an_uncertified_boundary(self):
        report = self.clauses("خَرَجَ الرَّجُلُ، ثم دَخَلَ.")
        self.assertEqual([c["status"] for c in report["clauses"]], ["READ", "READ"])
        self.assertEqual(report["clauses"][0]["boundary"]["status"], "BOUNDARY_NOT_CERTIFIED")
        self.assertEqual((report["relations"][0]["status"], report["relations"][0]["reason"]),
                         ("NOT_APPLIED", "BOUNDARY_NOT_CERTIFIED"))
        self.assertEqual(report["status"], "SIDE_READING_DEFER")

    def test_lexicon_relative_no_fit_is_marked(self):
        first = self.clauses(OWNER_SENTENCE)["clauses"][0]
        self.assertEqual(first["boundary"]["status"], "LOCAL_STOP_AT_BOUNDARY_CLUE_IN_INSTALLED_LEXICON")
        after = first["boundary"]["following_checks"][1]
        self.assertEqual((after["element"]["surface"], after["verdict"], after["relative_to"]),
                         ("خَرَجَ", "NO_FIT_IN_INSTALLED_LEXICON", "INSTALLED_LEXICON"))


class SecondRerunAuditFixes(unittest.TestCase):
    """Findings of the auditor's second independent rerun (eabb143), contract v4.2."""

    def read(self, text):
        return vc.read_text(text, "second-audit", **NO_INPUT)

    def test_a_modifier_never_cuts_the_clause(self):
        for text in ("حَمَلَ الْكِتَابَ الْكَبِيرَ الرَّجُلُ.", "حَمَلَ الرَّجُلُ الْكَبِيرُ الْكِتَابَ."):
            report = self.read(text)
            self.assertEqual(len(report["clauses"]), 1, text)
            self.assertEqual(report["clauses"][0]["status"], "DEFER", text)
            decision = report["clauses"][0]["segmentation"]["element_decisions"][1]
            self.assertEqual((decision["element"]["surface"], decision["verdict"]), ("الْكَبِيرَ" if "الْكَبِيرَ" in text else "الْكَبِيرُ", "PENDING"))

    def test_certificate_possible_after_an_intransitive_verb_and_named_local(self):
        report = self.read("خَرَجَ الرَّجُلُ، ثُمَّ دَخَلَ.")
        boundary = report["clauses"][0]["boundary"]
        self.assertEqual(boundary["status"], "LOCAL_STOP_AT_BOUNDARY_CLUE_IN_INSTALLED_LEXICON")
        relation, = report["relations"]
        self.assertEqual(relation["boundary_basis"], "LOCAL_STOP_AT_BOUNDARY_CLUE_IN_INSTALLED_LEXICON")
        self.assertIn("CLAUSE_LINK_RESTS_ON_INSTALLED_LEXICON_COVERAGE", relation["obligations"])

    def test_coverage_trace_lists_every_source(self):
        boundary = self.read(OWNER_SENTENCE)["clauses"][0]["boundary"]
        trace = boundary["following_checks"][1]["coverage_trace"]
        self.assertEqual((trace["qac"]["noun_readings"], trace["qac"]["verb_readings"] > 0), (0, True))
        self.assertIn("frozen_package", trace)
        self.assertIn("not a grammatical verdict", trace["reading"])

    def test_owner_refusal_binds_across_an_intervening_phrase(self):
        with patch.object(vc._Reader, "verbal", return_value=[]):
            clause, = self.read("حَمَلَ الرَّجُلُ مِنَ الْبَيْتِ الْكِتَابَ.")["clauses"]
        self.assertEqual(clause["status"], "DEFER")
        self.assertIn("EXISTING_CORE_OWNER_DOES_NOT_LICENSE_SYNTAX", {f["reason"] for f in clause["reasons"]})

    def test_object_without_overt_subject_is_declared_uncovered_by_the_owner(self):
        calls = []
        real = vc._Reader.verbal
        def spy(self, tokens, **kw):
            calls.append([t["surface"] for t in tokens])
            return real(self, tokens, **kw)
        with patch.object(vc._Reader, "verbal", spy):
            report = self.read("حَمَلَ الْكِتَابَ.")
        self.assertTrue(calls)
        self.assertTrue(all(c == ["حَمَلَ"] for c in calls))      # never [V, O]: O is not read as subject
        core = report["clauses"][0]["reading"]["existing_core_owner"]
        self.assertEqual((core["status"], core["uncovered_by_owner"]), ("EXISTING_OWNER_CALLED_ON_PART_OF_CORE", ["OBJECT"]))

    def test_uncertified_boundary_is_not_complete(self):
        report = self.read("خَرَجَ الرَّجُلُ، ثم دَخَلَ.")
        self.assertNotEqual(report["status"], "SIDE_READING_COMPLETE")

    def test_untested_hal_clause_is_declared_without_a_connective(self):
        boundary = self.read("خَرَجَ الرَّجُلُ، خَرَجَ الْوَلَدُ.")["clauses"][0]["boundary"]
        self.assertTrue(boundary["not_tested"])


class AuditFixes(unittest.TestCase):
    """Auditor findings on the owner's run of 2026-12-02, each turned into a check."""

    @classmethod
    def setUpClass(cls):
        cls.report = vc.read_text(OWNER_SENTENCE, "audit-fixes", **NO_INPUT)

    def test_failed_attempts_carry_the_face_state(self):
        failed = self.report["clauses"][0]["failed_attempts"]
        self.assertTrue(failed)
        for a in failed:
            self.assertIsNotNone(a["state_before"])
            self.assertEqual(a["state_before"], a["state_after"])
            self.assertEqual(a["open_slots_at_attempt"],
                             a["state_before"]["open_slots"] + a["state_before"]["extension_points"])
        reasons = {a["reason"] for a in failed}
        self.assertNotIn("UNCONSUMED_TOKEN", reasons)

    def test_object_slot_cites_its_transitivity_witness(self):
        reading = self.report["clauses"][0]["reading"]
        witnesses = reading["object"]["slot_opened_by"]["transitivity_witnesses"]
        self.assertTrue(witnesses)
        self.assertEqual(witnesses[0]["kind"], "source_attached_object")
        self.assertTrue(witnesses[0]["support_ids"])

    def test_prepositional_attachment_stays_open_with_its_alternatives(self):
        pp, = self.report["clauses"][0]["reading"]["prepositional_phrases"]
        attachment = pp["attachment"]
        self.assertEqual((attachment["status"], attachment["selected"]), ("OPEN", None))
        kinds = [(a["attached_to"], (a.get("hal_of") or a.get("sifa_of") or {}).get("surface")) for a in attachment["alternatives"]]
        self.assertIn(("VERB", None), kinds)
        self.assertIn(("OMITTED_GOVERNOR_OF_A_HAL", "الْكِتَابَ"), kinds)
        self.assertIn(("OMITTED_GOVERNOR_OF_A_SIFA", "الْكِتَابَ"), kinds)

    def test_existing_owner_obligations_are_lifted(self):
        reading = self.report["clauses"][0]["reading"]
        self.assertIn("REFERENCE_NOT_UNIQUELY_LICENSED", reading["obligations"])
        self.assertEqual(reading["obligation_sources"]["REFERENCE_NOT_UNIQUELY_LICENSED"],
                         "nabt.discourse_reader._Reader.verbal")

    def test_complement_is_recorded_as_a_filled_instance(self):
        attempts = self.report["clauses"][0]["slot_traces"][0]["attempts"]
        self.assertIn("COMPLEMENT#1", attempts[-1]["state_after"]["filled"])

    def test_masdar_only_candidate_is_not_taken_as_a_noun(self):
        result, body = cand.check_noun("الْبَيْتِ", {"root": "بيت", "pos": "مصدر", "pattern": "فَعْل"})
        self.assertIsNone(body)
        self.assertIn("MASDAR_STATED_IN_ENTRY", result["unmet"])
        mixed, _ = cand.check_noun("الْكِتَابَ", {"root": "كتب", "pos": "مصدر أو اسم أو جمع تكسير", "pattern": "فِعَال"})
        self.assertEqual(mixed["class_note"]["masdar_class"], "NOT_CLAIMED")

    def test_side_reading_carries_the_binding_owner_verdict(self):
        from tools.lexical_training import ifadah_programs as owner
        result = owner.run({"schema": owner.SCHEMA, "mode": "understand", "source_id": "verdict", "text": OWNER_SENTENCE})
        reading = result["owner"]["clause_reading"]
        self.assertEqual(result["status"], "DEFER")
        self.assertEqual(reading["authority"], vc.AUTHORITY)
        verdict = reading["owner_verdict"]
        self.assertEqual((verdict["authority"], verdict["result_status"], verdict["defer_reason"]),
                         ("BINDING_NABT_VERDICT", "DEFER", "NO_OWNER_READING"))
        self.assertFalse(verdict["side_reading_changes_it"])
        self.assertEqual(reading["relations"][0]["status"], "APPLIED_IN_SIDE_READING")


class ThirdRerunAuditFixes(unittest.TestCase):
    """Findings of the auditor's third independent rerun of 0e5bbe0 (contract v4.3)."""

    def read(self, text):
        return vc.read_text(text, "third-rerun-audit", **NO_INPUT)

    def test_no_fit_without_clue_is_not_complete(self):
        for text in ("خَرَجَ الرَّجُلُ دَخَلَ.", "خَرَجَ الرَّجُلُ دَخَلَ الْوَلَدُ."):
            report = self.read(text)
            self.assertEqual([c["status"] for c in report["clauses"]], ["READ", "READ"], text)
            boundary = report["clauses"][0]["boundary"]
            self.assertEqual(boundary["status"], "NO_FIT_WITHOUT_CLUE_IN_INSTALLED_LEXICON", text)
            self.assertIsNotNone(boundary["local_to"], text)
            self.assertIsNone(boundary["certificate"], text)
            self.assertEqual(report["status"], "SIDE_READING_CLAUSES_READ_BOUNDARY_NOT_CERTIFIED", text)

    def test_a_comma_after_a_set_aside_element_does_not_cut(self):
        for with_comma, without in (("حَمَلَ الْكِتَابَ الْكَبِيرَ، الرَّجُلُ.", "حَمَلَ الْكِتَابَ الْكَبِيرَ الرَّجُلُ."),
                                     ("خَرَجَ الرَّجُلُ الْكَبِيرُ، مِنَ الْبَيْتِ.", "خَرَجَ الرَّجُلُ الْكَبِيرُ مِنَ الْبَيْتِ.")):
            a, b = self.read(with_comma)["clauses"], self.read(without)["clauses"]
            self.assertEqual(len(a), 1, with_comma)
            self.assertEqual([c["text"] for c in a], [c["text"] for c in b], with_comma)
            decision = a[0]["segmentation"]["element_decisions"][-1]
            self.assertEqual(decision["decision"], "JOINS_THE_CLAUSE", with_comma)
            self.assertEqual(decision["faces_basis"]["basis"], "CORE_ONLY_ELEMENTS_SET_ASIDE", with_comma)
            self.assertTrue(decision["faces"], with_comma)

    def test_end_of_input_makes_no_cut_claim(self):
        report = self.read(OWNER_SENTENCE)
        self.assertIsNone(report["clauses"][-1]["boundary"]["decided_before_cut"])
        self.assertTrue(report["clauses"][0]["boundary"]["decided_before_cut"])

    def test_coverage_trace_lists_verb_candidates_too(self):
        first = self.read(OWNER_SENTENCE)["clauses"][0]
        trace = first["boundary"]["following_checks"][1]["coverage_trace"]
        self.assertIn("verb_candidates", trace)
        self.assertIn("noun_candidates", trace)


class FourthRerunAuditFixes(unittest.TestCase):
    """Findings of the auditor's focused rerun of f9d4343 (contract v4.4)."""

    def read(self, text):
        return vc.read_text(text, "fourth-rerun-audit", **NO_INPUT)

    def test_no_cut_without_a_clue_after_a_set_aside_element(self):
        for text in ("خَرَجَ الرَّجُلُ الَّذِي دَخَلَ.", "خَرَجَ الرَّجُلُ الْكَبِيرُ دَخَلَ."):
            report = self.read(text)
            clause, = report["clauses"]
            self.assertEqual(clause["status"], "DEFER", text)
            last = clause["segmentation"]["element_decisions"][-1]
            self.assertEqual(last["verdict"], "PENDING", text)
            self.assertEqual(last["core_verdict"], "NO_FIT_IN_INSTALLED_LEXICON", text)
            self.assertEqual({r["reason"] for r in last["reasons"]}, {"REJECTED_ON_CORE_FACES_ELEMENTS_SET_ASIDE"}, text)
            self.assertEqual(report["status"], "SIDE_READING_DEFER", text)

    def test_set_aside_boundary_is_never_certified_or_no_fit_without_clue(self):
        first = self.read("حَمَلَ الرَّجُلُ الْكِتَابَ الْكَبِيرَ، ثُمَّ خَرَجَ.")["clauses"][0]
        self.assertEqual((first["boundary"]["status"], first["boundary"]["reason"]),
                         ("BOUNDARY_NOT_CERTIFIED", "ELEMENTS_SET_ASIDE_AS_PENDING"))
        self.assertTrue(all(c["verdict"] == "PENDING" for c in first["boundary"]["following_checks"]))

    def test_a_set_aside_complement_takes_its_preposition_with_it(self):
        clause, = self.read("خَرَجَ الرَّجُلُ مِنَ الرَّفِّ الْبَيْتِ.")["clauses"]
        last = clause["segmentation"]["element_decisions"][-1]
        self.assertEqual(last["element"]["surface"], "الْبَيْتِ")
        self.assertNotEqual(last["verdict"], "FIT")
        self.assertEqual(last["faces_basis"]["set_aside"], ["مِنَ", "الرَّفِّ"])
        self.assertTrue(all("COMPLEMENT" not in f["state"]["open_slots"] for f in last["faces"]))
        # a later preposition opens its own phrase; its noun is its complement, not مِنَ's
        clause, = self.read("خَرَجَ الرَّجُلُ مِنَ الرَّفِّ إِلَى الْبَيْتِ.")["clauses"]
        decisions = clause["segmentation"]["element_decisions"]
        self.assertEqual([d["verdict"] for d in decisions[-2:]], ["FIT", "FIT"])
        self.assertEqual(decisions[-1]["faces_basis"]["set_aside"], ["مِنَ", "الرَّفِّ"])



if __name__ == "__main__":
    unittest.main()


class HalFrameV45(unittest.TestCase):
    """Contract v4.5 (CONTRACT_v4_5_HAL_AR.md): هل is a frame around the clause, not an element.
    A counter-case is meaningful only once its positive case Q1 reads; Q1 is asserted in each."""

    def read(self, text):
        return vc.read_text(text, "hal-v45", **NO_INPUT)

    def q1(self):
        report = self.read("هَلْ حَمَلَ الرَّجُلُ الْكِتَابَ؟")
        clause = report["clauses"][0]
        self.assertEqual(clause["status"], "READ")
        return report, clause

    def test_q1_frame_scope_and_slots(self):
        report, clause = self.q1()
        frame = report["question_frame"]
        self.assertEqual(frame["cue_span"], {"start": 0, "end": 8})
        self.assertEqual(frame["scope"], [9, len("هَلْ حَمَلَ الرَّجُلُ الْكِتَابَ".encode())])
        self.assertFalse(frame["offered_to_slots"])
        self.assertEqual(len(report["clauses"]), 1)
        self.assertEqual(clause["reading"]["verb"]["surface"], "حَمَلَ")
        self.assertEqual(clause["reading"]["subject"]["surface"], "الرَّجُلُ")
        self.assertEqual(clause["reading"]["object"]["surface"], "الْكِتَابَ")
        surfaces = [d["element"]["surface"] for d in clause["segmentation"]["element_decisions"]]
        self.assertNotIn("هَلْ", surfaces)

    def test_q5c_question_reports_no_occurrence(self):
        report, clause = self.q1()
        self.assertEqual(clause["under_question"], {"particle": "hal", "force": "ASK", "proposition_asserted": False,
                                                    "occurrence_reported": False})
        self.assertFalse(report["event_occurrence_established"])
        self.assertFalse(report["world_truth_established"])
        self.assertIn("QUESTION_DOES_NOT_REPORT_OCCURRENCE", report["obligations"])

    def test_q1c_nominative_is_not_the_object(self):
        self.q1()
        report = self.read("هَلْ حَمَلَ الرَّجُلُ الْكِتَابُ؟")
        self.assertIsNotNone(report["question_frame"])
        clause = report["clauses"][-1]
        self.assertNotEqual(clause["status"], "READ")
        self.assertFalse(any(a["slot"]["id"] == "OBJECT" and (a["element"] or {}).get("surface") == "الْكِتَابُ"
                             and a["verdict"] == "FIT" for tr in clause.get("slot_traces", []) for a in tr["attempts"]))

    def test_q2c_q3c_q7c_no_frame_without_the_rule(self):
        self.q1()
        for text in ("حَمَلَ الرَّجُلُ هَلْ الْكِتَابَ؟", "هَلْ حَمَلَ الرَّجُلُ الْكِتَابَ.", "أَحَمَلَ الرَّجُلُ الْكِتَابَ؟"):
            with self.subTest(text=text):
                report = self.read(text)
                self.assertIsNone(report["question_frame"])
                self.assertNotIn("obligations", report)
                self.assertNotEqual(report["status"], "SIDE_READING_COMPLETE")

    def test_q4_scope_covers_both_clauses(self):
        text = "هَلْ حَمَلَ الرَّجُلُ الْكِتَابَ ثُمَّ خَرَجَ؟"
        report = self.read(text)
        self.assertEqual(report["question_frame"]["scope"], [9, len(text[:-1].encode())])
        self.assertEqual(report["question_frame"]["scope_covers"], "WHOLE_BODY")
        self.assertEqual(len(report["clauses"]), 2)
        self.assertTrue(all(c["under_question"]["occurrence_reported"] is False for c in report["clauses"]))

    def test_q6c_negation_under_hal_is_not_read(self):
        self.q1()
        report = self.read("هَلْ لَمْ يَحْمِلْ الرَّجُلُ الْكِتَابَ؟")
        self.assertIsNotNone(report["question_frame"])
        self.assertEqual(report["status"], "SIDE_READING_DEFER")
        self.assertTrue(all(c["status"] != "READ" for c in report["clauses"]))

    # v4.5.1: cases the independent audit of transition point 2 found unguarded (mutations M1, M2).
    Q4 = "هَلْ حَمَلَ الرَّجُلُ الْكِتَابَ ثُمَّ خَرَجَ؟"

    @staticmethod
    def _strings(value):
        if isinstance(value, dict):
            for v in value.values():
                yield from HalFrameV45._strings(v)
        elif isinstance(value, list):
            for v in value:
                yield from HalFrameV45._strings(v)
        elif isinstance(value, str):
            yield value

    @staticmethod
    def _shape(report, shift=0):
        out = []
        for c in report["clauses"]:
            reading = c.get("reading") or {}
            out.append({"status": c["status"], "boundary": c["boundary"]["status"],
                        "span": [c["utf8_span"]["start"] - shift, c["utf8_span"]["end"] - shift],
                        "slots": {k: (reading.get(k) or {}).get("surface") for k in ("verb", "subject", "object")}})
        return out

    def test_t1_q4_first_clause_reads_inside_the_scope(self):
        report = self.read(self.Q4)
        start = report["question_frame"]["scope"][0]
        self.assertEqual(report["status"], "SIDE_READING_COMPLETE")
        self.assertEqual(report["clauses"][0]["status"], "READ")
        self.assertEqual(report["clauses"][0]["reading"]["verb"]["surface"], "حَمَلَ")
        self.assertTrue(all(c["utf8_span"]["start"] >= start for c in report["clauses"]))
        self.assertNotIn("هَلْ", set(self._strings(report["clauses"])))

    def test_t2_reading_under_hal_equals_reading_without_it(self):
        self.q1()
        for body in ("حَمَلَ الرَّجُلُ الْكِتَابَ", "حَمَلَ الرَّجُلُ الْكِتَابَ ثُمَّ خَرَجَ", "خَرَجَ"):
            with self.subTest(body=body):
                framed, plain = self.read("هَلْ " + body + "؟"), self.read(body + "؟")
                self.assertEqual(framed["question_frame"]["scope"][0], len("هَلْ ".encode()))
                self.assertEqual(self._shape(framed, shift=len("هَلْ ".encode())), self._shape(plain))
                self.assertEqual(framed["status"], plain["status"])

    def test_t3_a_period_inside_the_body_gives_no_frame(self):
        self.q1()
        report = self.read("هَلْ حَمَلَ الرَّجُلُ. خَرَجَ؟")
        self.assertIsNone(report["question_frame"])
        self.assertNotIn("obligations", report)

    def test_t4_h2_frame_fields_and_both_obligations(self):
        report, _ = self.q1()
        self.assertEqual(report["obligations"], ["QUESTION_DOES_NOT_REPORT_OCCURRENCE", "QUESTIONED_PROPOSITION_ONLY"])
        frame = report["question_frame"]
        self.assertEqual(frame["particle"], "hal")
        # v4.5.2 S7: the frame now comes from the reader's own start rule; the owner's rule is recorded beside it
        self.assertEqual(frame["rule"], "tools.grammar_catalog.verbal_clause._question_start")
        self.assertIs(report["question_start"]["owner_rule_gives_frame"], True)
        self.assertEqual(frame["force"], "ASK")
        self.assertIs(frame["proposition_asserted"], False)
        self.assertIs(frame["occurrence_reported"], False)

    def test_t5_h7_boundaries_unchanged_by_the_frame(self):
        _, clause = self.q1()
        self.assertEqual(clause["boundary"]["status"], "END_OF_INPUT")
        framed, plain = self.read(self.Q4), self.read(self.Q4[len("هَلْ "):])
        self.assertEqual([c["boundary"]["status"] for c in framed["clauses"]],
                         [c["boundary"]["status"] for c in plain["clauses"]])

    def test_t6_q2c_hal_is_an_element_that_fills_no_slot(self):
        self.q1()
        report = self.read("حَمَلَ الرَّجُلُ هَلْ الْكِتَابَ؟")
        decisions = [d for c in report["clauses"] for d in c["segmentation"]["element_decisions"]
                     if d["element"]["surface"] == "هَلْ"]
        self.assertTrue(decisions)
        self.assertTrue(all(d["verdict"] != "FIT" for d in decisions))
        self.assertFalse(any((a["element"] or {}).get("surface") == "هَلْ" and a["verdict"] == "FIT"
                             for c in report["clauses"] for tr in c.get("slot_traces", []) for a in tr["attempts"]))


class HalStartV452(unittest.TestCase):
    """Contract v4.5.2 (CONTRACT_v4_5_2_HAL_START_AR.md, expectations sha e8a00975...): whitespace before
    هل and between هل and the body is skipped; spans are UTF-8 bytes of the original text; DEFER only when
    the input has no word or the question body has none. W and N cases count only once Q1 reads."""
    BODY = "حَمَلَ الرَّجُلُ الْكِتَابَ"
    Q1 = "هَلْ " + BODY + "؟"

    def read(self, text):
        return vc.read_text(text, "hal-v452", **NO_INPUT)

    def q1(self):
        report = self.read(self.Q1)
        self.assertEqual(report["question_start"]["status"], "FRAME")
        self.assertEqual(report["clauses"][0]["status"], "READ")

    def roles(self, clause):
        rd = clause["reading"]
        return (rd["verb"]["surface"], rd["subject"]["surface"], rd["object"]["surface"])

    def test_w_whitespace_before_hal_and_before_the_body(self):
        self.q1()
        for name, text, cue, scope in (("W1", "  " + self.Q1, [2, 10], [11, 63]),
                                       ("W2", "\t\n" + self.Q1, [2, 10], [11, 63]),
                                       ("W3", "هَلْ   " + self.BODY + "؟", [0, 8], [11, 63]),
                                       ("W4", "هَلْ\n" + self.BODY + "؟", [0, 8], [9, 61]),
                                       ("W5", " هَلْ \t " + self.BODY + "؟", [1, 9], [12, 64])):
            with self.subTest(case=name):
                report = self.read(text)
                start, frame = report["question_start"], report["question_frame"]
                self.assertEqual(start["status"], "FRAME")
                self.assertEqual(frame["cue_span"], {"start": cue[0], "end": cue[1]})
                self.assertEqual(frame["scope"], scope)
                raw = text.encode()
                self.assertEqual(raw[cue[0]:cue[1]].decode(), "هَلْ")
                self.assertEqual(raw[scope[0]:scope[1]].decode(), self.BODY)
                self.assertEqual(start["text_sha256"], sha256(raw).hexdigest())
                self.assertEqual(start["span_unit"], "UTF8_BYTES_OF_THE_ORIGINAL_TEXT")
                self.assertEqual(report["status"], "SIDE_READING_COMPLETE")
                self.assertEqual(len(report["clauses"]), 1)
                clause = report["clauses"][0]
                self.assertEqual(clause["status"], "READ")
                self.assertEqual(self.roles(clause), ("حَمَلَ", "الرَّجُلُ", "الْكِتَابَ"))
                self.assertIs(clause["under_question"]["occurrence_reported"], False)
                self.assertNotIn("هَلْ", [d["element"]["surface"] for d in clause["segmentation"]["element_decisions"]])

    def test_e_input_without_a_word_defers_without_an_exception(self):
        for name, text in (("E1", ""), ("E2", "   "), ("E3", " ؟ ")):
            with self.subTest(case=name):
                report = self.read(text)
                self.assertEqual(report["status"], "SIDE_READING_DEFER")
                self.assertEqual(report["question_start"]["status"], "DEFER")
                self.assertEqual(report["question_start"]["reason"], "INPUT_HAS_NO_WORD")
                self.assertEqual(report["reasons"][0]["reason"], "INPUT_HAS_NO_WORD")
                self.assertIsNone(report["question_frame"])
                self.assertEqual(report["clauses"], [])

    def test_b_question_body_without_a_word_defers(self):
        for name, text, cue in (("B1", "هَلْ", [0, 8]), ("B2", "هَلْ ؟", [0, 8]), ("B3", "  هَلْ   ", [2, 10])):
            with self.subTest(case=name):
                report = self.read(text)
                self.assertEqual(report["status"], "SIDE_READING_DEFER")
                start = report["question_start"]
                self.assertEqual((start["status"], start["reason"]), ("DEFER", "QUESTION_BODY_HAS_NO_WORD"))
                self.assertEqual(start["cue_span"], {"start": cue[0], "end": cue[1]})
                self.assertEqual(text.encode()[cue[0]:cue[1]].decode(), "هَلْ")
                self.assertIsNone(report["question_frame"])
                self.assertEqual(report["clauses"], [])

    def test_n_counter_cases_give_no_frame(self):
        self.q1()
        for name, text, reason in (("N1", "  " + self.BODY, "FIRST_WORD_IS_NOT_HAL"),
                                   ("N2", " هَلْحَمَلَ الرَّجُلُ", "FIRST_WORD_IS_NOT_HAL"),
                                   ("N3", "هَلْ ." + self.BODY, "BODY_DOES_NOT_START_WITH_A_WORD")):
            with self.subTest(case=name):
                report = self.read(text)
                start = report["question_start"]
                self.assertEqual((start["status"], start["reason"]), ("NO_FRAME", reason))
                self.assertIsNone(report["question_frame"])
                self.assertNotIn("obligations", report)
                self.assertTrue(all("under_question" not in c for c in report["clauses"]))
        plain = self.read("  " + self.BODY)
        self.assertEqual(plain["clauses"][0]["status"], "READ")
        self.assertEqual(self.roles(plain["clauses"][0]), ("حَمَلَ", "الرَّجُلُ", "الْكِتَابَ"))

    def test_owner_rule_is_untouched_and_recorded(self):
        from tools.grammar_catalog.licensed_speech import under_question
        self.assertIsNone(under_question("  " + self.Q1))
        self.assertIsNotNone(under_question(self.Q1))
        self.assertIs(self.read("  " + self.Q1)["question_start"]["owner_rule_gives_frame"], False)
