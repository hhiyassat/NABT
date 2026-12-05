"""Independent raw-source/withdrawal oracles for agent-host document storage."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sqlite3
import tempfile
import unittest

from tools.agent_runtime.documents import DocumentError, DocumentStore, normalize_with_offsets
from tools.lexical_training.knowledge_records import Record


class DocumentStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "memory.sqlite3"
        self.store = DocumentStore(self.path)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_raw_unicode_newlines_and_hash_are_retained_after_reopen(self):
        raw = "\ufeffإِنَّ الطَّالِبَ مُجْتَهِدٌ\r\n🙂\nا\u0654"
        doc = self.store.add(raw, source_id="النص/١", metadata={"scope": "sample"})
        self.assertEqual(doc["sha256"], sha256(raw.encode("utf-8")).hexdigest())
        self.assertTrue(doc["reference"].endswith("@v1"))
        with DocumentStore(self.path) as reopened:
            persisted = reopened.get(doc["reference"])
            self.assertEqual(persisted["text"], raw)
            self.assertEqual(persisted["metadata"], {"scope": "sample"})
            persisted["metadata"]["scope"] = "altered caller copy"
        self.assertEqual(self.store.get(doc["reference"])["metadata"]["scope"], "sample")

    def test_same_snapshot_idempotent_but_each_change_gets_new_version(self):
        first = self.store.add("أصل", source_id="book", title="title")
        again = self.store.add("أصل", source_id="book", title="title")
        second = self.store.add("تعديل", source_id="book", title="title")
        third = self.store.add("تعديل", source_id="book", title="new title")
        self.assertEqual(first, again)
        self.assertEqual([first["version"], second["version"], third["version"]], [1, 2, 3])
        self.assertEqual(self.store.get(first["reference"])["text"], "أصل")
        with sqlite3.connect(self.path) as db:
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE agent_documents SET text='overwrite' WHERE reference=?", (first["reference"],))

    def test_normalized_arabic_match_returns_original_occurrence(self):
        raw = "قال: إِنَّ الطَّالِبَ\r\nمُجْتَهِدٌ. ثم الطَّالِبَ."
        doc = self.store.add(raw, source_id="book")
        matches = self.store.search("ان الطالب مجتهد")
        expected = "إِنَّ الطَّالِبَ\r\nمُجْتَهِدٌ"
        self.assertEqual(len(matches), 1)
        span = matches[0]
        self.assertEqual(span["quote"], expected)
        self.assertEqual(span["start"], raw.index(expected))
        self.assertEqual(span["end"], raw.index(expected) + len(expected))
        self.assertEqual(raw[span["start"]:span["end"]], expected)
        self.assertTrue(self.store.verify_span(doc["reference"], span["start"], span["end"], expected)["valid"])
        self.assertEqual(len(self.store.search("الطالب")), 2)
        self.assertFalse(span["complete"])
        self.assertEqual(span["rank"], "RETRIEVAL_MATCH_ONLY")

    def test_normalization_map_preserves_repeated_text_and_case_expansion(self):
        raw = "أَ ثم أَ ß\t\nى"
        normalized, offsets = normalize_with_offsets(raw)
        self.assertEqual(normalized, "ا ثم ا ss ي")
        self.assertEqual(raw[offsets[0][0]:offsets[0][1]], "أَ")
        self.assertEqual(raw[offsets[5][0]:offsets[5][1]], "أَ")
        self.assertEqual(offsets[7], offsets[8])
        self.assertEqual(raw[offsets[9][0]:offsets[9][1]], "\t\n")

    def test_spans_reject_forged_quote_bool_offset_and_wrong_version(self):
        one = self.store.add("كَتَبَ", source_id="text")
        two = self.store.add("كُتُبٌ", source_id="text")
        self.assertEqual(self.store.verify_span(one["reference"], 0, 6, "كتب")["reason"], "QUOTE_MISMATCH")
        self.assertEqual(self.store.verify_span(one["reference"], False, 6, "كَتَبَ")["reason"], "INVALID_SPAN_TYPES")
        self.assertEqual(self.store.verify_span(one["reference"], -1, 6, "كَتَبَ")["reason"], "SPAN_OUT_OF_BOUNDS")
        self.assertFalse(self.store.verify_span(two["reference"], 0, 6, "كَتَبَ")["valid"])
        self.assertEqual(self.store.verify_span("absent", 0, 1, "x")["reason"], "SOURCE_MISSING")

    def test_withdrawal_invalidates_span_without_deleting_source(self):
        one = self.store.add("دليل", source_id="source")
        reference = one["reference"]
        evidence = self.store.register_evidence(reference, 0, 4, "دليل", evidence_id="e-1")
        self.assertTrue(evidence["active"])
        self.assertEqual(self.store.evidence_references(reference), ["e-1"])
        self.assertEqual(self.store.evidence_for(reference), [evidence])
        with DocumentStore(self.path) as other_connection:
            withdrawal = other_connection.withdraw(reference)
        self.assertEqual(withdrawal["invalidated_evidence"], ["e-1"])
        self.assertEqual(self.store.get(reference)["text"], "دليل")
        self.assertFalse(self.store.get_evidence("e-1")["active"])
        self.assertEqual(self.store.evidence_references(reference), [])
        self.assertEqual(self.store.evidence_references(reference, active_only=False), ["e-1"])
        self.assertEqual(self.store.verify_span(reference, 0, 4, "دليل")["reason"], "SOURCE_WITHDRAWN")
        self.assertEqual(self.store.search("دليل"), [])
        self.assertNotIn(reference, self.store.references())
        self.assertIn(reference, self.store.references(active_only=False))
        two = self.store.add("دليل", source_id="source")
        self.assertEqual(two["version"], 2)
        self.assertFalse(self.store.get_evidence("e-1")["active"])
        self.assertEqual(self.store.withdraw(reference)["invalidated_evidence"], [])
        with self.assertRaisesRegex(DocumentError, "SOURCE_WITHDRAWN"):
            self.store.as_record(reference)

    def test_evidence_identifier_cannot_be_rebound(self):
        doc = self.store.add("واحد اثنان")
        first = self.store.register_evidence(doc["reference"], 0, 4, "واحد", evidence_id="e")
        self.assertEqual(first, self.store.register_evidence(doc["reference"], 0, 4, "واحد", evidence_id="e"))
        with self.assertRaisesRegex(DocumentError, "EVIDENCE_ID_CONFLICT"):
            self.store.register_evidence(doc["reference"], 5, 10, "اثنان", evidence_id="e")
        with self.assertRaisesRegex(DocumentError, "QUOTE_MISMATCH"):
            self.store.register_evidence(doc["reference"], 0, 4, "شيء")
        with sqlite3.connect(self.path) as db:
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE agent_document_evidence SET quote='اختراع' WHERE evidence_id='e'")

    def test_file_acquisition_retains_bytes_and_rejects_unsupported_input(self):
        path = Path(self.tmp.name) / "source.txt"
        raw = "سطر\r\nثانٍ".encode("utf-8")
        path.write_bytes(raw)
        doc = self.store.add_file(path)
        self.assertEqual(doc["text"].encode("utf-8"), raw)
        with self.assertRaisesRegex(DocumentError, "UNSUPPORTED_FILE_TYPE"):
            self.store.add_file(path.with_suffix(".pdf"))
        path.write_bytes(b"\xff")
        with self.assertRaisesRegex(DocumentError, "FILE_NOT_UTF8"):
            self.store.add_file(path)

    def test_capacity_and_invalid_input_fail_without_partial_insert(self):
        with DocumentStore(":memory:", max_document_bytes=4, max_store_bytes=6, max_documents=2) as small:
            small.add("abcd", source_id="one")
            with self.assertRaisesRegex(DocumentError, "DOCUMENT_BYTE_LIMIT"):
                small.add("abcde")
            with self.assertRaisesRegex(DocumentError, "STORE_CAPACITY_LIMIT"):
                small.add("abc", source_id="two")
            small.add("ab", source_id="two")
            with self.assertRaisesRegex(DocumentError, "STORE_CAPACITY_LIMIT"):
                small.add("", source_id="three")
            self.assertEqual(len(small.references()), 2)
        for query, limit in (("", 1), ("َ", 1), ("x", True), ("x", 0), ("x", 101)):
            with self.subTest(query=query, limit=limit):
                with self.assertRaises(DocumentError):
                    self.store.search(query, limit)
        with self.assertRaisesRegex(DocumentError, "INVALID_METADATA"):
            self.store.add("text", metadata={"nan": float("nan")})
        with self.assertRaisesRegex(DocumentError, "INVALID_UNICODE"):
            self.store.add("\ud800")

    def test_concurrent_versions_and_source_filters(self):
        def append(index):
            with DocumentStore(self.path) as writer:
                return writer.add("شاهد " + str(index), source_id="source")["version"]
        with ThreadPoolExecutor(max_workers=4) as pool:
            versions = list(pool.map(append, range(8)))
        self.assertEqual(sorted(versions), list(range(1, 9)))
        references = self.store.references()
        matches = self.store.search("شاهد", references=[references[0]])
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["reference"], references[0])
        self.assertEqual(self.store.search("شاهد", references=[]), [])

    def test_record_export_reuses_installed_contract_without_truth_promotion(self):
        doc = self.store.add("قضية غير محققة", source_id="test")
        record = self.store.as_record(doc["reference"])
        self.assertIsInstance(record, Record)
        self.assertEqual(record.ref.record_id, "test")
        self.assertEqual(record.ref.version, 1)
        self.assertEqual(record.content["text"], "قضية غير محققة")
        self.assertEqual(record.provenance_mode, "HOST_SUPPLIED_SOURCE_BYTES")
        self.assertTrue(record.residuals)


if __name__ == "__main__":
    unittest.main()
