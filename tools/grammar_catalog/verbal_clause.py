"""Bounded reader for past verbal clauses, and the ordering relation of a joining thumma.

Contract: plan/stage_verbal_clause_2026-12-01/01_contract/CONTRACT.json (sha256 2e7dffde...).

Every word is read only through existing NABT owners over the pinned external QAC profile
(tools.attested_lexical_loader): discourse_reader._Reader.readings / verbs / assignment and
person_evidence. Nothing here is a word list. A missing attestation defers the clause and
names the word. Clause shape: V [S] [O] (P N)*. Thumma is applied only when both adjacent
clauses are read, and its ordering may be of the report, not of the events (Mughni).
No event occurrence, world truth or speaker intention is established.

v2 (contract plan/stage_verbal_clause_2026-12-02/01_contract/CONTRACT_v2.json, sha256 d0807064...):
- the lexicon is the pinned QAC with the recitation maddah projected out (qac_maddah_projection;
  frozen runtime files unchanged);
- a final kasra before a word opening with hamzat al-wasl is matched as the sukun form (two sukuns);
- when the pinned lexicon has no licensed reading, external candidates (arabic-net export) are
  checked by tools.grammar_catalog.lexical_candidates; only checked candidates are read, the rest
  are reported as candidates with their unmet conditions;
- each word reports which source analysed it and whether that is a reading or a candidate.

v4 (plan/stage_verbal_clause_v4_boundary_2026-12-02/01_contract/CONTRACT_v4.md):
- this is a side reading beside the owner program; it never states NABT's verdict;
- the clause boundary is decided element by element from every live face's open slots and
  extension points before any cut; a written clue alone never cuts;
- every attempt carries its state; witnesses are cited where used; attachment of a prepositional
  phrase and thumma's disputed components stay open with their witnesses.
v4.1 (CONTRACT_v4_1.md): faces are partial bindings in any order (V O S, V PP S, V S PP O ...);
  NO_FIT is a proved obstacle only; thumma needs a certified boundary.
v4.2 (CONTRACT_v4_2.md): coverage is not grammar: NO_FIT_IN_INSTALLED_LEXICON with its coverage
  trace, and a certificate resting on it is LOCAL_STOP_AT_BOUNDARY_CLUE_IN_INSTALLED_LEXICON; a
  case mismatch rules out a slot, not membership in the clause; the existing owner is called on the
  core in role order.
v4.5 (plan/program_2026-12-02/plan_batch2_reading/CONTRACT_v4_5_HAL_AR.md): a sentence-initial هل, as
  segmented by the owner's own rule licensed_speech.under_question, is a frame around the clause, not
  an element: it is offered to no slot, its scope is the body, and the reading is a questioned
  proposition (force ASK, nothing asserted, no occurrence reported).
v4.5.2 (plan/program_2026-12-02/plan_batch2_reading/CONTRACT_v4_5_2_HAL_START_AR.md): the start of the
  question is found by the reader's own rule _question_start, not the owner's regex: whitespace is
  skipped up to the first word, which is checked for هل; whitespace after هل is skipped up to the
  body's first word; spans are UTF-8 bytes of the original text, nothing is stripped; DEFER only when
  the input has no word or the question body has none. The owner's under_question is untouched.
"""
from functools import lru_cache
from hashlib import sha256
import json

from nabt.corpus_evidence import lookup_clusters, lookup_key, template_matches
from nabt.discourse_reader import _Reader, _profile, _token
from nabt.errors import NabtError
from nabt.inflection_reader import _OPERATORS as PREPOSITION_OPERATORS, _read_run
from nabt.word_reader import _cell_encoding, _scan, _source

from . import frozen_word_package as frozen
from . import lexical_candidates as candidates
from .awamil_occurrence import canonical_marks
from .operations import ROOT
from .source_evidence_view import pinned_excerpts

SCHEMA = "nabt.verbal-clause-reading.v4"
CONTRACT_SHA256 = "2e7dffde8e5f8e2d138965ce3208aea7e369349ad4a5661c0c72b347a2b4a666"
CONTRACT_V2_SHA256 = "d0807064d0279323c14243582948c6a20afd3ca3b609989e61feff6379a548b4"
CONTRACT_V3_SHA256 = "9f3c56a2c59cd0ca38ea8ebff718762d7f62e8e485e98a6639f4ec51884222ec"
CONTRACT_V4_SHA256 = "6ab5a58eaaf9c863331a8ae534a868b8907c18a1d5b27d3ea603c937afddb4e7"
CONTRACT_V4_1_SHA256 = "d0452b17b915e464be10307d405b2ae9bf7462f389d672ba1de7a295b0610e99"
CONTRACT_V4_2_SHA256 = "fc0428a6bd07d881558c3c9808d781c653d08eeeb2f9b9249761513b9f5b03ed"
CONTRACT_V4_3_SHA256 = "b448918ce2a27fe250142a3485e5d71c1ff9a72434df29e2acc47d1a17c3fca0"
CONTRACT_V4_4_SHA256 = "bff154cfabe8464964bd69eb6b6dd65d7405657c50ac9b270f808b330d7f1823"
CONTRACT_V4_5_SHA256 = "61557f7ce51b5d3c495ac9fe0eb8abeda1206148e9ffca51afe3d526c31dc228"
CONTRACT_V4_5_2_SHA256 = "169830779be3e2aa9e5539143910f657740c3b5745305d461c8954dea8ed3050"
HAL_FORMS = ("هَلْ", "هَلِ", "هل")
QUESTION_END = ("؟", "?")
QUESTION_OBLIGATIONS = ["QUESTION_DOES_NOT_REPORT_OCCURRENCE", "QUESTIONED_PROPOSITION_ONLY"]
CERTIFIED = ("LOCAL_STOP_AT_BOUNDARY_CLUE", "LOCAL_STOP_AT_BOUNDARY_CLUE_IN_INSTALLED_LEXICON")
AUTHORITY = "SIDE_READING_DOES_NOT_CHANGE_THE_OWNER_VERDICT"
BOUNDARY_DOMAIN = {"slots": sorted(["V", "SUBJECT", "OBJECT", "EXT_PP", "COMPLEMENT"]),
                   "clause_shape": "V [S] [O] (P N)*",
                   "note": "nothing outside these slots and this shape is tested; the stop is local to them"}
# A missing transitivity witness is not proof of intransitivity, and a noun with no open slot may be
# a constituent outside the covered constructions: neither is listed here (PENDING). The two
# VERB_ONLY reasons are relative to the installed lexicon and say so.
PROVED_NO_FIT = {"OVERT_SUBJECT_NEEDS_THIRD_PERSON_VERB", "CONJUNCTION_PARTICLE_FILLS_NO_SLOT"}
# v4.2 C1: a rejection that rests on what the installed sources cover is not a grammatical verdict.
LEXICON_RELATIVE = {"VERB_ONLY_IN_INSTALLED_LEXICON"}
SLOT_CAPACITY = {
    "V": "a past active verb reading (pinned QAC, or an external candidate checked by NABT)",
    "SUBJECT": "an overt noun in the nominative agreeing with a third-person verb; or the attached subject "
               "pronoun of a first/second-person form; or the hidden pronoun of a third-person form",
    "OBJECT": "a noun in the accusative; opened only by a transitivity witness of the verb reading",
    "EXT_PP": "extension point: مِنْ/إِلَى followed by its complement; repeatable",
    "COMPLEMENT": "a noun in the genitive completing the preposition just added"}
EXTENSION_DOMAIN = ["OBJECT (when opened)", "EXT_PP (مِنْ/إِلَى + complement)"]
QAC = "QAC_ATTESTED_PROFILE"
CANDIDATE = "ARABIC_NET_CANDIDATE_CHECKED_BY_NABT"
MAX_CANDIDATE_ANALYSES = 8
INVENTORY = "tools/grammar_catalog/data/verbal_clause_v1.json"
INVENTORY_SHA256 = "58b88e9be8955ae0ca4539e0a06a80373353eb7aaa7cef4e4cc5f0d47620c224"
SCOPE = "verbal-clause-reading"
THUMMA = {canonical_marks("ثُمَّ"), "ثم"}
CLAUSE_COMMAS = ("،", ",")
CLAUSE_END = (".", "!", "؟", "?", "۔")
PREPOSITION_SENSES = {"مِنْ": ("START_OF_EXTENT", "min_start_of_extent"),
                      "إِلَى": ("END_OF_EXTENT", "ila_end_of_extent")}
MAX_READINGS = 64
SUPPORT_SAMPLE = 3


@lru_cache(maxsize=1)
def inventory():
    raw = (ROOT / INVENTORY).read_bytes()
    if sha256(raw).hexdigest() != INVENTORY_SHA256:
        raise ValueError("Verbal clause witness inventory differs")
    return json.loads(raw)


def _witness(name):
    return pinned_excerpts(inventory(), [name])[name]


def _rule(engine, name):
    """An existing discourse-policy passage, cited exactly as the policy pins it."""
    support = engine.support(name)
    passage = support["passage"]
    return {"rule": name, "policy_sha256": support["policy_sha256"],
            **{k: passage[k] for k in ("source_id", "line_start", "line_end", "raw_text") if k in passage}}


def _supports(reading):
    records = reading.get("support_records", [])
    return {"count": len(records), "sample": records[:SUPPORT_SAMPLE]}


def _word(token, reading):
    features = reading.get("lexical_features", {})
    word = {"surface": token["surface"], "span": token["span"],
            "lemma": features.get("lemma"), "root": features.get("root"), "pos": features.get("pos"),
            "profile": _profile(reading), "lexical_source": reading.get("lexical_source", QAC),
            "supports": _supports(reading)}
    if reading.get("orthography"):
        word["orthography"] = reading["orthography"]
    if reading.get("candidate_check"):
        word["candidate_check"] = reading["candidate_check"]
    return word


class _Context:
    """The engine, the candidate input, and a per-word log of every source consulted."""

    def __init__(self, engine, loaded, package=None):
        self.engine, self.loaded, self.words = engine, loaded, {}
        self.package = package or {"status": "PACKAGE_NOT_CONSULTED", "_index": None}
        self.injected = {}

    def log(self, token, source, **detail):
        row = self.words.setdefault(token["token_id"], {"surface": token["surface"], "span": token["span"],
                                                         "sources": []})
        item = {"source": source, **detail}
        if item not in row["sources"]:
            row["sources"].append(item)

    def candidate_entry(self, token):
        """Analyses from every external candidate source, each with its own provenance; None if no
        source has any. Conflicting analyses are all kept."""
        analyses = []
        live = candidates.for_surface(self.loaded, token["surface"])
        if live is not None:
            for a in live.get("analyses", [])[:MAX_CANDIDATE_ANALYSES]:
                analyses.append(dict(a, source="ARABIC_NET_LIVE_EXPORT",
                                     export_sha256=self.loaded.get("sha256")) if type(a) is dict else a)
        found = frozen.lookup(self.package, token["surface"])
        analyses += found["analyses"][:MAX_CANDIDATE_ANALYSES]
        if not analyses:
            return None
        return {"analyses": analyses, "frozen_package": {k: found[k] for k in found if k != "analyses"}}

    def inject(self, token, row):
        """Make a checked candidate reading visible to the existing owner (_Reader.verbs/verbal)."""
        rows = self.engine.readings(token)
        if row["reading_id"] not in {r["reading_id"] for r in rows}:
            self.engine.cache[token["token_id"]] = rows + [row]
            self.injected.setdefault(token["token_id"], []).append(row["reading_id"])


def _iltiqa_variant(token, following):
    """A final kasra before a word opening with hamzat al-wasl, matched as the same word with sukun."""
    surface = token["surface"]
    if not surface.endswith(candidates.KASRA) or following is None:
        return None
    nxt = lookup_clusters(following["surface"])
    if not nxt or len(nxt) < 2 or nxt[0][0] != "ا" or nxt[0][1]:
        return None
    variant = dict(token)
    variant["surface"] = surface[:-1] + candidates.SUKUN
    variant["token_id"] = token["token_id"] + ":iltiqa"
    return variant, {"rule": "ILTIQA_SAKINAYN_KASRA", "observed": surface, "matched_form": variant["surface"],
                     "following": {"surface": following["surface"], "span": following["span"]},
                     "witnesses": [candidates.witness(w) for w in ("built_rests_on_sukun_moves_for_two_sukuns",
                                                                   "kasra_before_wasl_ma_ibnik",
                                                                   "kasra_is_the_base_for_two_sukuns")]}


def _preposition(token):
    for template, role, rule, critical in PREPOSITION_OPERATORS:
        if role != "preposition_object" or not template_matches(token["surface"], template):
            continue
        if critical is not None:
            index, mark = critical
            from nabt.corpus_evidence import lookup_clusters
            clusters = lookup_clusters(token["surface"])
            if not clusters or index >= len(clusters) or mark not in clusters[index][1]:
                continue
        return template
    return None


def _licensed(engine, token, rows, role, licensed, seen):
    for reading in rows:
        if reading["kind"] != "noun" or reading.get("annotation_only"):
            continue
        if reading.get("lexical_features", {}).get("pos") in ("PRON", "DEM", "REL"):
            continue
        assignment = engine.assignment(token, reading, role)
        seen.append(assignment["status"] if assignment["compatible"] else "CASE_SIGN_INCOMPATIBLE")
        if (assignment["compatible"] and assignment["status"] == "LICENSED_IN_DECLARED_FRAME"
                and not assignment["obligations"]):
            licensed.append((reading, assignment))


def _nouns(ctx, token, role):
    """Noun readings that the existing assignment law licenses in this role: first the pinned
    lexicon; only if it licenses none, candidates that NABT's checks accept."""
    engine = ctx.engine
    licensed, seen = [], []
    rows = engine.readings(token)
    _licensed(engine, token, rows, role, licensed, seen)
    ctx.log(token, QAC, role=role, noun_readings=sum(r["kind"] == "noun" for r in rows),
            licensed_in_role=len(licensed), assignment_statuses=sorted(set(seen)))
    if licensed:
        return licensed, seen
    entry = ctx.candidate_entry(token)
    if entry is None:
        ctx.log(token, "ARABIC_NET_CANDIDATE", status=ctx.loaded.get("status") if ctx.loaded.get("status") != "CANDIDATE_INPUT_LOADED"
                else "NO_ENTRY_FOR_SURFACE")
        return licensed, seen
    checks = []
    for analysis in entry.get("analyses", [])[:MAX_CANDIDATE_ANALYSES]:
        if str(analysis.get("pos", "")).startswith("فعل"):
            continue
        result, body = _guarded(candidates.check_noun, token["surface"], analysis)
        checks.append(result)
        if body is None:
            continue
        index = {lookup_key(body["template"]): (json.dumps(body, ensure_ascii=False, sort_keys=True),)}
        run = _read_run(engine.source, engine.scope, token, index, {"inventory_sha256": body["lexical_id"]},
                        engine.inflection_policy)
        rows = []
        for row in run["readings"]:
            if row["kind"] == "noun":
                row = dict(row, lexical_source=CANDIDATE, candidate_check=result)
                row.setdefault("lexical_features", {}).update(
                    {k: body[k] for k in ("lemma", "root", "pos", "gender", "number")})
                rows.append(row)
        _licensed(engine, token, rows, role, licensed, seen)
    ctx.log(token, "ARABIC_NET_CANDIDATE", role=role, checks=checks,
            licensed_in_role=len(licensed))
    return licensed, seen


def _agrees(verb_profile, noun_profile):
    a, b = verb_profile.get("gender"), noun_profile.get("gender")
    return None if a is None or b is None else a == b


def _valency(verb):
    return verb.get("person_evidence", {}).get("valency_witnesses", [])


def _face_state(verb, bound, complement_open=False):
    """The state of one face after its bound items: filled slots (complements as instances),
    open slots and extension points. Derived from the binding, never written by hand.
    A third-person SUBJECT stays open until an overt subject is bound or the clause is closed
    (then it is the hidden pronoun)."""
    filled, open_slots = ["V"], []
    subject = any(item[0] in ("subject", "hidden_subject", "attached_subject") for item in bound)
    (filled if subject else open_slots).append("SUBJECT")
    if any(item[0] == "object" for item in bound):
        filled.append("OBJECT")
    elif _valency(verb):
        open_slots.append("OBJECT")
    pps = sum(1 for item in bound if item[0] == "pp")
    for n in range(1, pps + 1):
        filled += ["EXT_PP#%d" % n, "COMPLEMENT#%d" % n]
    if complement_open:
        filled.append("EXT_PP#%d" % (pps + 1))
        open_slots.append("COMPLEMENT")
    return _state(filled, open_slots, [] if complement_open else ["EXT_PP"], core_complete=subject)


def _conjunction(token):
    """A vowelled thumma is a conjunction particle (discourse policy clause_conjunction)."""
    return canonical_marks(token["surface"]) == canonical_marks("ثُمَّ")


def _verb_only(ctx, token):
    """No installed source licenses a noun reading: QAC has verb readings and no noun reading, and
    no external noun candidate passes NABT's checks. A statement about coverage, not grammar."""
    rows = ctx.engine.readings(token)
    if not ctx.engine.verbs(token) or any(r["kind"] == "noun" and r.get("lexical_source", QAC) == QAC
                                          and r["reading_id"] not in set(ctx.injected.get(token["token_id"], []))
                                          for r in rows):
        return False
    return not any(c["status"] == "CHECKED_BY_NABT" for c in _noun_candidate_checks(ctx, token))


def _noun_candidate_checks(ctx, token):
    entry = ctx.candidate_entry(token)
    checks = []
    for analysis in (entry or {}).get("analyses", [])[:MAX_CANDIDATE_ANALYSES]:
        pos = str(analysis.get("pos", "")) if type(analysis) is dict else ""
        if pos.startswith("فعل") or pos.startswith("حرف"):
            continue
        result, _ = _guarded(candidates.check_noun, token["surface"], analysis)
        checks.append(result)
    return checks


def _coverage_trace(ctx, token):
    """v4.2 C2: what each installed source says about the word, every noun candidate included."""
    injected = set(ctx.injected.get(token["token_id"], []))
    rows = [r for r in ctx.engine.readings(token) if r["reading_id"] not in injected]
    entry = ctx.candidate_entry(token)
    return {"qac": {"profile_id": ctx.lexicon_identity.get("profile_id"), "sha256": ctx.lexicon_identity.get("sha256"),
                    "verb_readings": len([v for v in ctx.engine.verbs(token) if v["reading_id"] not in injected]),
                    "noun_readings": sum(r["kind"] == "noun" for r in rows)},
            "candidate_input": {"status": ctx.loaded.get("status"), "sha256": ctx.loaded.get("sha256"),
                                "producer": ctx.loaded.get("producer")},
            "noun_candidates": [{"candidate": c["candidate"], "status": c["status"], "unmet": c.get("unmet")}
                                for c in _noun_candidate_checks(ctx, token)],
            "verb_candidates": _verb_candidates(ctx, token),
            "frozen_package": (entry or {}).get("frozen_package") or {
                k: v for k, v in frozen.lookup(ctx.package, token["surface"]).items() if k != "analyses"},
            "reading": "no installed source licenses a noun reading; this is coverage, not a grammatical verdict"}


def _verb_candidates(ctx, token):
    """v4.3 D4: every external verb analysis offered for the word, and whether it was injected as a
    checked reading."""
    entry = ctx.candidate_entry(token)
    injected = ctx.injected.get(token["token_id"], [])
    out = []
    for analysis in (entry or {}).get("analyses", [])[:MAX_CANDIDATE_ANALYSES]:
        pos = str(analysis.get("pos", "")) if type(analysis) is dict else ""
        if pos.startswith("فعل"):
            out.append({"candidate": candidates._brief(analysis), "readings_injected_for_word": list(injected)})
    return out


def _fail(token, reason, verb, bound, complement_open=False, **detail):
    state = _face_state(verb, bound, complement_open)
    return {"token": token["surface"], "span": token["span"], "reason": reason, "verb_reading": verb.get("reading_id"),
            "state_before": state, "open_slots_at_attempt": state["open_slots"] + state["extension_points"], **detail}


def _bindings(ctx, tokens, verb):
    """Every partial binding of tokens[1:] (contract v4 A2 faces): SUBJECT, OBJECT (when opened) and
    (P N)* fill their slots in any order the case signs allow; the last preposition may still wait
    for its complement. Returns ([(bound, complement_open)], failures)."""
    failures, partial = [], []
    vprofile = _profile(verb)
    person = vprofile.get("person")
    if person in (1, 2):
        part = next((p for p in verb.get("segmentation", {}).get("parts", []) if p.get("kind") == "subject_pronoun"), None)
        base = [("attached_subject", part)]
    elif person == 3:
        base = []
    else:
        return [], [_fail(tokens[0], "VERB_PERSON_NOT_ESTABLISHED", verb, [], slot="V")]

    def step(i, bound):
        if i == len(tokens):
            partial.append((bound, False))
            return
        token = tokens[i]
        prep = _preposition(token)
        if prep is not None:
            if prep not in PREPOSITION_SENSES:
                failures.append(_fail(token, "PREPOSITION_SENSE_WITNESS_NOT_INSTALLED", verb, bound, slot="EXT_PP"))
                return
            if i + 1 == len(tokens):
                partial.append((bound + [("pp_open", token, prep)], True))
                return
            noun_token = tokens[i + 1]
            if _conjunction(noun_token):
                failures.append(_fail(noun_token, "CONJUNCTION_PARTICLE_FILLS_NO_SLOT", verb, bound, True,
                                      slot="COMPLEMENT", rule="clause_conjunction"))
                return
            nouns, seen = _nouns(ctx, noun_token, "preposition_object")
            if not nouns:
                failures.append(_fail(noun_token, _no_noun_reason(ctx, noun_token, seen, "GENITIVE_NOT_LICENSED"),
                                      verb, bound, True, role="preposition_object", assignment_statuses=sorted(set(seen))))
            for reading, assignment in nouns:
                step(i + 2, bound + [("pp", token, prep, noun_token, reading, assignment)])
            return
        if _conjunction(token):
            failures.append(_fail(token, "CONJUNCTION_PARTICLE_FILLS_NO_SLOT", verb, bound, slot="ANY",
                                  rule="clause_conjunction"))
            return
        if any(r.get("lexical_features", {}).get("pos") == "PRON" for r in ctx.engine.readings(token)):
            # A separate pronoun: its emphasis reading needs a rule not installed here. Kept PENDING.
            failures.append(_fail(token, "SEPARATE_PRONOUN_AFTER_VERB_NOT_READ_AS_SUBJECT", verb, bound,
                                  slot="SUBJECT", alternative="EMPHASIS_OF_THE_VERB_PRONOUN_RULE_NOT_INSTALLED"))
            return
        if _verb_only(ctx, token):
            # No installed source reads it as a noun: no noun slot is tried (coverage, v4.2 C1).
            failures.append(_fail(token, "VERB_ONLY_IN_INSTALLED_LEXICON", verb, bound, slot="ANY_NOUN_SLOT",
                                  coverage_trace=_coverage_trace(ctx, token)))
            return
        subject_open = person == 3 and not any(item[0] == "subject" for item in bound)
        object_open = bool(_valency(verb)) and not any(item[0] == "object" for item in bound)
        placed = False
        if person in (1, 2):
            # The subject of a first/second-person form is its attached pronoun; no overt noun fills it.
            failures.append(_fail(token, "OVERT_SUBJECT_NEEDS_THIRD_PERSON_VERB", verb, bound, slot="SUBJECT",
                                  verb_person=person))
        if subject_open:
            nouns, seen = _nouns(ctx, token, "active_subject")
            if not nouns:
                failures.append(_fail(token, _no_noun_reason(ctx, token, seen, "NOMINATIVE_NOT_LICENSED"), verb, bound,
                                      role="active_subject", assignment_statuses=sorted(set(seen))))
            for reading, assignment in nouns:
                agreement = _agrees(vprofile, _profile(reading))
                if agreement is False:
                    failures.append(_fail(token, "SUBJECT_AGREEMENT_CONFLICT", verb, bound, slot="SUBJECT"))
                elif agreement is None:
                    failures.append(_fail(token, "SUBJECT_AGREEMENT_UNKNOWN", verb, bound, slot="SUBJECT"))
                else:
                    placed = True
                    step(i + 1, bound + [("subject", token, reading, assignment)])
        if object_open:
            nouns, seen = _nouns(ctx, token, "direct_object")
            if not nouns:
                failures.append(_fail(token, _no_noun_reason(ctx, token, seen, "ACCUSATIVE_NOT_LICENSED"), verb, bound,
                                      role="direct_object", assignment_statuses=sorted(set(seen))))
            for reading, assignment in nouns:
                placed = True
                step(i + 1, bound + [("object", token, reading, assignment)])
        elif not _valency(verb) and not any(item[0] == "object" for item in bound):
            # No transitivity witness: OBJECT was never opened, so nothing is tried in it (not a proof).
            failures.append(_fail(token, "OBJECT_SLOT_NOT_OPENED_NO_TRANSITIVITY_WITNESS", verb, bound,
                                  slot="OBJECT", verb_surface=tokens[0]["surface"]))
        # Whatever the open slots: a word that may be a noun may also belong to a construction outside
        # the domain (na't, badal, hal, tawkid, coordination). A case mismatch rules out a slot, not
        # membership in the clause, so this face keeps the word's fit PENDING (v4.2 C5).
        if not placed:
            failures.append(_fail(token, "NO_OPEN_NOUN_SLOT_IN_DOMAIN_CONSTRUCTION_OUTSIDE_DOMAIN"
                                  if not subject_open and not object_open else
                                  "MAY_BELONG_TO_A_CONSTRUCTION_OUTSIDE_DOMAIN", verb, bound, slot="OUTSIDE_DOMAIN"))

    step(1, base)
    return partial, failures


def _no_noun_reason(ctx, token, seen, licensed_reason):
    return licensed_reason if seen else "NO_ATTESTED_NOUN_READING"


def _close(verb, bound):
    """A complete binding: a third-person face with no overt subject takes the hidden pronoun."""
    if _profile(verb).get("person") == 3 and not any(item[0] == "subject" for item in bound):
        return [("hidden_subject",)] + bound
    return bound


def _clause_options(ctx, tokens, verb):
    """All complete bindings of the clause, and the failures met, each with its face's state."""
    partial, failures = _bindings(ctx, tokens, verb)
    results = []
    for bound, complement_open in partial:
        if complement_open:
            failures.append(_fail(bound[-1][1], "PREPOSITION_WITHOUT_OBJECT", verb, bound[:-1], True, slot="COMPLEMENT"))
        else:
            results.append(_close(verb, bound))
    return results, failures


def _verdict(failure):
    """Proved obstacles are NO_FIT; missing evidence or a construction outside the domain is PENDING.
    NO_FIT relative to the installed lexicon is named so in the reason."""
    statuses = set(failure.get("assignment_statuses") or [])
    if failure.get("reason") in LEXICON_RELATIVE:
        return "NO_FIT_IN_INSTALLED_LEXICON"
    return ("NO_FIT" if failure.get("reason") in PROVED_NO_FIT or (statuses and statuses == {"CASE_SIGN_INCOMPATIBLE"})
            else "PENDING")


def _render(engine, tokens, verb, bound):
    reading = {"verb": {**_word(tokens[0], verb), "aspect": verb["lexical_features"].get("aspect"),
                        "voice": verb["lexical_features"].get("voice"),
                        "valency_witness_count": len(_valency(verb)),
                        "valency_witnesses": _valency_cited(verb)},
               "subject": None, "object": None, "prepositional_phrases": [], "obligations": []}
    for item in bound:
        if item[0] == "subject":
            _, token, noun, assignment = item
            reading["subject"] = {"kind": "OVERT", **_word(token, noun), "required_case": assignment["required_case"],
                                  "rule": dict(_rule(engine, "active_subject"), rule_content=
                                      "Qatr 219-239 is the bab of the subject; 240-242 already open the bab of "
                                      "the deputy subject and are not used"),
                                  "world_causer": "NOT_ESTABLISHED"}
        elif item[0] == "hidden_subject":
            reading["subject"] = {"kind": "HIDDEN_PRONOUN", "profile": reading["verb"]["profile"],
                                  "span": None, "rule": dict(_rule(engine, "independent_pronouns"), rule_content=
                                      "the policy passage so named (Qatr 123-128) divides the pronoun into hidden "
                                      "and overt; the hidden third-person pronoun is what is used here"),
                                  "antecedent": {"status": "OPEN"}, "world_causer": "NOT_ESTABLISHED"}
            reading["obligations"].append("HIDDEN_SUBJECT_REFERENCE_NOT_ESTABLISHED")
        elif item[0] == "attached_subject":
            part = item[1]
            reading["subject"] = {"kind": "ATTACHED_PRONOUN", "profile": reading["verb"]["profile"],
                                  "surface": part and part["surface"], "span": part and part["span"],
                                  "basis": "PERSON_EVIDENCE_SUBJECT_PRONOUN_PART" if part else "VERB_PERSON_PROFILE",
                                  "rule": _rule(engine, "independent_pronouns"), "world_causer": "NOT_ESTABLISHED"}
        elif item[0] == "object":
            _, token, noun, assignment = item
            reading["object"] = {**_word(token, noun), "required_case": assignment["required_case"],
                                 "witness": _witness("direct_object"),
                                 "slot_opened_by": {"transitivity_witnesses": _valency_cited(verb),
                                                    "witness_kind": "QAC_ATTACHED_OBJECT_PRONOUN_OF_THE_SAME_VERB"}}
        else:
            _, ptoken, template, ntoken, noun, assignment = item
            sense, key = PREPOSITION_SENSES[template]
            reading["prepositional_phrases"].append({
                "preposition": {"surface": ptoken["surface"], "span": ptoken["span"]},
                "object": {**_word(ntoken, noun), "required_case": assignment["required_case"]},
                "attachment": _attachment(bound, item), "rule": dict(_rule(engine, "idafa"), rule_content=
                    "the discourse-policy passage named idafa (Qatr 337-345) covers jarr by preposition as well as idafa"),
                "sense_candidate": sense, "selected": None, "sense_witness": _witness(key)})
            reading["obligations"].append("PREPOSITION_SENSE_NOT_SELECTED_FROM_TEXT")
            reading["obligations"].append("PREPOSITION_ATTACHMENT_NOT_SELECTED_FROM_TEXT")
    return reading


def _valency_cited(verb):
    """The transitivity witnesses that open OBJECT, with their kind and supports (person_evidence)."""
    return [{k: w.get(k) for k in ("kind", "lemma_bw", "root", "voice", "host_form", "source_form",
                                   "support_ids", "authority")} for w in _valency(verb)]


def _definite(token):
    return candidates.bare(token["surface"]).startswith("ال")


def _attachment(bound, pp_item):
    """Every attachment the installed rules allow for this phrase; none is selected."""
    alternatives = [{"attached_to": "VERB", "witness": _witness("pp_attaches_to_verb")}]
    before = bound[:bound.index(pp_item)]
    nouns = []
    for item in before:
        if item[0] in ("subject", "object"):
            nouns.append((item[0], item[1]))
        elif item[0] == "pp":
            nouns.append(("preposition_complement", item[3]))
    for n, (role, token) in enumerate(nouns):
        if not _definite(token):
            continue
        adjacent = n == len(nouns) - 1
        alternatives.append({"attached_to": "OMITTED_GOVERNOR_OF_A_HAL", "hal_of": {"surface": token["surface"],
                             "span": token["span"], "role": role}, "adjacent": adjacent,
                             "definiteness_basis": "ARTICLE_WRITTEN",
                             "witnesses": [_witness("pp_after_definite_is_hal"), _witness("pp_as_hal_omitted_governor")]})
        if adjacent:
            alternatives.append({"attached_to": "OMITTED_GOVERNOR_OF_A_SIFA", "sifa_of": {"surface": token["surface"],
                                 "span": token["span"], "role": role},
                                 "condition": "THE_ARTICLE_IS_GENERIC", "condition_status": "NOT_ESTABLISHED",
                                 "witnesses": [_witness("pp_after_definite_is_hal")]})
    return {"status": "OPEN", "selected": None, "alternatives": alternatives,
            "rule": "the text does not select an attachment; none is preferred by order or proximity"}


def _key(reading):
    v = reading["verb"]
    roles = [("verb", v["lemma"], v["root"], v["span"]["start"], v["profile"], v["voice"], v["aspect"])]
    s = reading["subject"]
    roles.append(("subject", s["kind"], s.get("lemma"), (s.get("span") or {}).get("start"), s.get("required_case")))
    if reading["object"]:
        roles.append(("object", reading["object"]["lemma"], reading["object"]["span"]["start"],
                      reading["object"]["required_case"]))
    for pp in reading["prepositional_phrases"]:
        roles.append(("pp", pp["preposition"]["surface"], pp["object"]["lemma"], pp["object"]["span"]["start"]))
    return json.dumps(roles, ensure_ascii=False, sort_keys=True)


def _verbs(ctx, tokens, following=None):
    """Verb readings of the clause's first word: the pinned lexicon, then the two-sukun form,
    then checked candidates. Each attempt is logged for the word."""
    engine, token = ctx.engine, tokens[0]
    verbs = engine.verbs(token)
    injected = set(ctx.injected.get(token["token_id"], []))
    own = [v for v in verbs if v["reading_id"] not in injected]
    if injected and not own:
        # A later call over a word whose readings were injected earlier: they are not QAC readings.
        return verbs
    ctx.log(token, QAC, role="verb", verb_readings=len(own))
    if verbs:
        return verbs
    following = tokens[1] if len(tokens) > 1 else following
    found = _iltiqa_variant(token, following)
    variant = None
    if found:
        variant, rule = found
        verbs = [dict(v, orthography=rule, reading_id=v["reading_id"] + ":iltiqa") for v in engine.verbs(variant)]
        for v in verbs:
            ctx.inject(token, v)
        ctx.log(token, QAC, role="verb", orthography=rule["rule"], matched_form=rule["matched_form"],
                verb_readings=len(verbs))
        if verbs:
            return verbs
    entry = ctx.candidate_entry(token)
    if entry is None:
        ctx.log(token, "ARABIC_NET_CANDIDATE", status=ctx.loaded.get("status") if ctx.loaded.get("status") != "CANDIDATE_INPUT_LOADED"
                else "NO_ENTRY_FOR_SURFACE")
        return []
    checks, readings = [], []
    for analysis in entry.get("analyses", [])[:MAX_CANDIDATE_ANALYSES]:
        if not str(analysis.get("pos", "")).startswith("فعل"):
            continue
        result, reading = _guarded(candidates.check_verb, token["surface"], analysis,
                                   variant=found[1] if found else None)
        checks.append(result)
        if reading is not None:
            reading = dict(reading, lexical_source=CANDIDATE, reading_id=sha256(json.dumps(
                result["candidate"], ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
                profile=_profile(reading), obligations=[], class_candidates=[], annotation_only=False,
                stem_surface=token["surface"], stem_span=token["span"], variant="candidate_checked_by_nabt",
                segmentation={"licensed": True, "coverage_valid": True, "basis": "CANDIDATE_CHECKED_BY_NABT",
                              "parts": [{"kind": "verbal_form", "surface": token["surface"], "span": token["span"]}]})
            reading["lexical_features"]["voice"] = "active"
            matched = next(c for c in result["conditions"] if c["condition"] == "FORM_GENERATED")["generated"]["matched"]
            if found and canonical_marks(matched) != canonical_marks(token["surface"]):
                reading["orthography"] = found[1]
            readings.append(reading)
            ctx.inject(token, reading)
    ctx.log(token, "ARABIC_NET_CANDIDATE", role="verb", checks=checks, checked_readings=len(readings))
    return readings


def _past(verbs):
    return [v for v in verbs if v["lexical_features"].get("aspect") == "PERF"
            and v["lexical_features"].get("voice") in (None, "ACT", "ACTIVE", "active")]


def read_clause(ctx, tokens, following=None):
    span = {"start": tokens[0]["span"]["start"], "end": tokens[-1]["span"]["end"]}
    text = " ".join(t["surface"] for t in tokens)
    verbs = _verbs(ctx, tokens, following)
    if not verbs:
        return {"text": text, "utf8_span": span, "status": "DEFER",
                "reasons": [{"token": tokens[0]["surface"], "span": tokens[0]["span"],
                             "reason": "NO_VERB_READING_FROM_ANY_SOURCE"}],
                "slot_traces": [], "pending_faces": [],
                "failed_attempts": [_attempt(1, _state([], ["V"]), tokens[0], "V", "PENDING",
                                             {"reason": "NO_VERB_READING_FROM_ANY_SOURCE"}, _state([], ["V"]))]}
    past = [v for v in verbs if v["lexical_features"].get("aspect") == "PERF"
            and v["lexical_features"].get("voice") in (None, "ACT", "ACTIVE", "active")]
    if not past:
        return {"text": text, "utf8_span": span, "status": "DEFER",
                "reasons": [{"token": tokens[0]["surface"], "reason": "VERB_NOT_PAST_ACTIVE",
                             "aspects": sorted({str(v["lexical_features"].get("aspect")) for v in verbs})}]}
    readings, failures, paths = {}, [], {}
    for verb in past:
        options, fails = _clause_options(ctx, tokens, verb)
        failures += fails
        paths[id(verb)] = None
        kept = []
        for bound in options:
            core = _core_owner(ctx, tokens, verb, bound)
            if core["status"].startswith("EXISTING_OWNER_CALLED") and not any(a["licensed_syntax"] for a in core["analyses"]):
                # The existing clause owner covers this core and does not license its syntax: the
                # extension does not overrule it. (An open reference alone is not a refusal.)
                failures.append({"token": tokens[0]["surface"], "span": tokens[0]["span"],
                                 "reason": "EXISTING_CORE_OWNER_DOES_NOT_LICENSE_SYNTAX",
                                 "owner_obligations": sorted({o for a in core["analyses"] for o in a["obligations"]})})
                continue
            kept.append((bound, core))
            reading = _render(ctx.engine, tokens, verb, bound)
            reading["existing_core_owner"] = core
            readings.setdefault(_key(reading), reading)
            paths[id(verb)] = kept
            if len(readings) > MAX_READINGS:
                return {"text": text, "utf8_span": span, "status": "DEFER",
                        "reasons": [{"reason": "READING_BUDGET_EXCEEDED", "maximum": MAX_READINGS}]}
    unique_failures = list({json.dumps(f, ensure_ascii=False, sort_keys=True): f for f in failures}.values())
    faces = [{"face": "EMPHASIS_OF_VERB_PRONOUN", "element": {"surface": f["token"], "span": f["span"]},
              "status": "PENDING", "reason": "RULE_NOT_INSTALLED"}
             for f in unique_failures if f.get("reason") == "SEPARATE_PRONOUN_AFTER_VERB_NOT_READ_AS_SUBJECT"]
    traces = [_trace(ctx, tokens, verb, bound, core) for verb in past for bound, core in (paths.get(id(verb)) or [])]
    failed = _failed_trace(tokens, unique_failures)
    for reading in readings.values():
        # The existing owner's obligations belong to the clause reading, with their source.
        core = reading.get("existing_core_owner") or {}
        lifted = sorted({o for a in core.get("analyses", []) for o in a.get("obligations", [])})
        reading["obligations"] += [o for o in lifted if o not in reading["obligations"]]
        reading["obligation_sources"] = {o: core.get("owner") for o in lifted}
    if len(readings) == 1:
        out = {"text": text, "utf8_span": span, "status": "READ", "reading": next(iter(readings.values())),
               "rejected_alternatives": unique_failures}
    elif readings:
        out = {"text": text, "utf8_span": span, "status": "DEFER",
               "reasons": [{"reason": "SEVERAL_READINGS", "count": len(readings)}],
               "readings": list(readings.values())}
    else:
        out = {"text": text, "utf8_span": span, "status": "DEFER", "reasons": unique_failures}
    out["slot_traces"] = traces
    out["verb_slot"] = [{"verb_reading": v.get("reading_id"), "verdict": "FILLED", "lemma": v["lexical_features"].get("lemma"),
                         "profile": _profile(v), "lexical_source": v.get("lexical_source", QAC),
                         "orthography": (v.get("orthography") or {}).get("rule"),
                         "opens": ["SUBJECT"] + (["OBJECT"] if v.get("person_evidence", {}).get("valency_witnesses") else [])
                                  + ["EXT_PP"]} for v in past]
    out["failed_attempts"] = failed
    out["pending_faces"] = faces
    return out


def _state(filled, open_slots, extension=None, core_complete=False):
    return {"filled": list(filled), "open_slots": list(open_slots),
            "extension_points": list(extension or []), "core_complete": core_complete}


def _attempt(step, before, token, slot, verdict, evidence, after):
    return {"step": step, "state_before": before,
            "element": None if token is None else {"surface": token["surface"], "span": token["span"]},
            "slot": {"id": slot, "capacity": SLOT_CAPACITY.get(slot)}, "verdict": verdict,
            "evidence": evidence, "state_after": after}


def _trace(ctx, tokens, verb, bound, core):
    """The successive states of one complete binding: every addition with its slot, capacity,
    evidence and the state before and after it (both derived from the binding prefix). Ends at the
    core/extension status, never at saturation."""
    valency = _valency(verb)
    attempts = [_attempt(1, _state([], ["V"]), tokens[0], "V", "FILLED",
                         {"lexical_source": verb.get("lexical_source", QAC), "lemma": verb["lexical_features"].get("lemma"),
                          "aspect": verb["lexical_features"].get("aspect"), "profile": _profile(verb),
                          "orthography": (verb.get("orthography") or {}).get("rule"),
                          "transitivity_witnesses": _valency_cited(verb),
                          "opens": ["SUBJECT"] + (["OBJECT"] if valency else []) + ["EXT_PP"]}, _face_state(verb, []))]
    step = 2
    for k, item in enumerate(bound):
        before, after = _face_state(verb, bound[:k]), _face_state(verb, bound[:k + 1])
        if item[0] in ("subject", "hidden_subject", "attached_subject"):
            if item[0] == "subject":
                _, token, noun, assignment = item
                ev = {"kind": "OVERT_NOUN", "required_case": assignment["required_case"],
                      "assignment_status": assignment["status"], "agreement": "GENDER_AGREES_THIRD_PERSON",
                      "lexical_source": noun.get("lexical_source", QAC), "rule": "active_subject"}
            elif item[0] == "hidden_subject":
                token = None
                ev = {"kind": "HIDDEN_PRONOUN", "basis": "THIRD_PERSON_VERB_PROFILE_AND_NO_OVERT_SUBJECT_IN_THE_CLAUSE",
                      "rule": "independent_pronouns", "reference": "OPEN"}
            else:
                token = None
                ev = {"kind": "ATTACHED_PRONOUN", "span": item[1] and item[1]["span"],
                      "basis": "PERSON_EVIDENCE_SUBJECT_PRONOUN_PART" if item[1] else "VERB_PERSON_PROFILE"}
            attempts.append(_attempt(step, before, token, "SUBJECT", "FILLED", ev, after))
        elif item[0] == "object":
            _, token, noun, assignment = item
            attempts.append(_attempt(step, before, token, "OBJECT", "FILLED",
                                     {"required_case": assignment["required_case"], "assignment_status": assignment["status"],
                                      "transitivity_witnesses": _valency_cited(verb),
                                      "lexical_source": noun.get("lexical_source", QAC)}, after))
        else:
            _, ptoken, template, ntoken, noun, assignment = item
            mid = _face_state(verb, bound[:k], complement_open=True)
            attempts.append(_attempt(step, before, ptoken, "EXT_PP", "EXTENDED",
                                     {"operator_template": template, "opens": "COMPLEMENT",
                                      "note": "the word ends here; the preposition's construction does not"}, mid))
            step += 1
            attempts.append(_attempt(step, mid, ntoken, "COMPLEMENT", "FILLED",
                                     {"required_case": assignment["required_case"], "assignment_status": assignment["status"],
                                      "lexical_source": noun.get("lexical_source", QAC)}, after))
        step += 1
    filled = attempts[-1]["state_after"]["filled"]
    object_status = ("FILLED" if "OBJECT" in filled else
                     "OPEN_OMISSION_LICENCE_NOT_CHECKED" if valency else "NOT_OPENED")
    return {"verb_reading": verb.get("reading_id"), "attempts": attempts,
            "core_complete": "SUBJECT" in filled, "object_slot": object_status,
            "existing_core_owner": core,
            "saturation_status": "NOT_SATURATED_IN_DOMAIN", "extension_domain": EXTENSION_DOMAIN,
            "saturation_reason": "EXT_PP stays licensed after the core; saturation is not claimed"}


def _core_owner(ctx, tokens, verb, bound):
    """The existing clause owner (_Reader.verbal) reads its second token as the subject and the third
    as the object. It is called on the core in that role order (V S [O]) wherever the words stand in
    the text; without an overt subject it is called on V alone and the object is declared uncovered.
    Its verdict binds."""
    subject = next((item[1] for item in bound if item[0] == "subject"), None)
    obj = next((item[1] for item in bound if item[0] == "object"), None)
    core = [tokens[0]] + ([subject] if subject else []) + ([obj] if subject and obj else [])
    uncovered = ["OBJECT"] if obj is not None and subject is None else []
    text_order = [t["surface"] for t in sorted(core, key=lambda t: t["span"]["start"])]
    try:
        rows = ctx.engine.verbal(core, force="ASSERT", positive=True, tense="unspecified",
                                 time=None, place=None, restriction=None)
    except NabtError as error:
        return {"status": "EXISTING_OWNER_ERROR", "code": error.code}
    return {"status": "EXISTING_OWNER_CALLED" if not uncovered else "EXISTING_OWNER_CALLED_ON_PART_OF_CORE",
            "owner": "nabt.discourse_reader._Reader.verbal",
            "core_tokens": [t["surface"] for t in core], "core_role_order": ["V"] + (["S"] if subject else []) + (["O"] if subject and obj else []),
            "text_order": text_order, "uncovered_by_owner": uncovered,
            "uncovered_reason": "the owner reads its second token as the subject; with no overt subject the object "
                                "cannot be passed to it" if uncovered else None,
            "analyses": [{"frame": a.get("frame"), "licensed_syntax": a.get("licensed_syntax"),
                          "references_complete": a.get("references_complete"),
                          "obligations": a.get("obligations", [])} for a in rows]}


def _failed_trace(tokens, failures):
    """Each failed addition as an attempt with its face's state: NO_FIT for proved obstacles,
    PENDING for missing evidence. A failed addition changes nothing, so state_after = state_before."""
    slot_of = {"active_subject": "SUBJECT", "direct_object": "OBJECT", "preposition_object": "COMPLEMENT"}
    rows = []
    for n, f in enumerate(failures, start=1):
        slot = f.get("slot") or slot_of.get(f.get("role"), "V")
        token = next((t for t in tokens if t["span"] == f.get("span")), None)
        rows.append({"attempt": n, "element": None if token is None else {"surface": token["surface"], "span": token["span"]},
                     "slot": {"id": slot, "capacity": SLOT_CAPACITY.get(slot)}, "verdict": _verdict(f),
                     "reason": f.get("reason"), "assignment_statuses": f.get("assignment_statuses", []),
                     "verb_reading": f.get("verb_reading"), "state_before": f.get("state_before"),
                     "state_after": f.get("state_before"), "open_slots_at_attempt": f.get("open_slots_at_attempt")})
    return rows


def _elements(source, body_start=0):
    """Written elements in order, each with the written clues (comma, end mark) just before it.
    A thumma is an element like any other; it is flagged as a connective and kept as a clue.
    v4.5 H1: what lies before body_start (the هل frame's cue) is not an element."""
    items, clue = [], []
    for segment in _scan(source):
        if segment["kind"] == "spacing" or segment["span"]["end"] <= body_start:
            continue
        surface = segment["surface"]
        if segment["kind"] == "punctuation" and (surface in CLAUSE_COMMAS or surface in CLAUSE_END):
            clue.append({"kind": "COMMA" if surface in CLAUSE_COMMAS else "END_MARK",
                         "surface": surface, "span": segment["span"]})
            continue
        items.append({"token": _token(source, segment), "clues_before": clue,
                      "connective": segment["kind"] == "written_run" and canonical_marks(surface) in THUMMA})
        clue = []
    return items, clue


def _live_faces(ctx, verbs, cur):
    """Every face of the clause so far: every partial binding of every verb reading, with SUBJECT
    open while no overt subject is bound, OBJECT open while opened and unfilled, and the last
    preposition's COMPLEMENT open when it still waits."""
    return [(verb, bound[:-1] if complement_open else bound, complement_open)
            for verb in verbs for bound, complement_open in _bindings(ctx, cur, verb)[0]]


def _try(ctx, verbs, cur, faces, element):
    """Try one element on every live face: FIT, NO_FIT (every face rejects it by a proved obstacle)
    or PENDING (evidence is missing, or a construction outside the domain may take it)."""
    token = element["token"]
    row = {"element": {"surface": token["surface"], "span": token["span"]},
           "clues_before": element["clues_before"], "connective": element["connective"]}
    if not faces:
        return dict(row, verdict="NO_LIVE_FACE", faces=[], reasons=[])
    extended, fails = [], []
    for verb in verbs:
        partial, failures = _bindings(ctx, cur + [token], verb)
        extended += [(verb, b) for b, _ in partial]
        fails += failures
    rows = []
    for verb, bound, complement_open in faces:
        fit = any(v is verb and b[:len(bound)] == bound and len(b) > len(bound) for v, b in extended)
        rows.append({"verb_reading": verb.get("reading_id"), "state": _face_state(verb, bound, complement_open),
                     "result": "FIT" if fit else "NOT_EXTENDED"})
    mine = [f for f in fails if f.get("span") == token["span"]]
    reasons = list({json.dumps(f, ensure_ascii=False, sort_keys=True): dict(f, verdict=_verdict(f)) for f in mine}.values())
    kinds = {r["verdict"] for r in reasons}
    if any(r["result"] == "FIT" for r in rows):
        verdict = "FIT"
    elif reasons and kinds == {"NO_FIT"}:
        verdict = "NO_FIT"
    elif reasons and kinds <= {"NO_FIT", "NO_FIT_IN_INSTALLED_LEXICON"}:
        verdict = "NO_FIT_IN_INSTALLED_LEXICON"
    else:
        verdict = "PENDING"
    out = dict(row, verdict=verdict, faces=rows, reasons=reasons)
    if verdict == "NO_FIT_IN_INSTALLED_LEXICON":
        out["relative_to"] = "INSTALLED_LEXICON"
        out["coverage_trace"] = next(r["coverage_trace"] for r in reasons if r.get("coverage_trace"))
    return out


def _segment(ctx, source, body_start=0):
    """Clauses decided element by element (contract v4 A2): a clue never cuts by itself; an element
    that fits a live face joins the clause; a clause closes before an element that fits no face."""
    items, trailing = _elements(source, body_start)
    groups, connectives, boundaries, segmentation, followers = [], [], [], [], []
    i = 0
    while i < len(items):
        if items[i]["connective"]:
            # A connective where a clause would start opens nothing; it is kept as a connective.
            connectives.append({"surface": items[i]["token"]["surface"], "span": items[i]["token"]["span"],
                                "after_clause": len(groups) - 1})
            i += 1
            continue
        cur = [items[i]["token"]]
        following = items[i + 1]["token"] if i + 1 < len(items) else None
        verbs = _past(_verbs(ctx, cur, following))
        decisions, j, last = [], i + 1, None
        core, set_aside = list(cur), []        # v4.3 D2: faces are enumerated on the FIT elements only
        while j < len(items):
            element = items[j]
            faces = _live_faces(ctx, verbs, core)
            last = (faces, _try_core(ctx, verbs, core, faces, element, set_aside), list(set_aside))
            tried = last[1]
            clue = element["clues_before"]
            joins = tried["verdict"] == "FIT" or (tried["verdict"] in ("PENDING", "NO_LIVE_FACE")
                                                   and not clue and not element["connective"])
            decisions.append(dict(tried, decision="JOINS_THE_CLAUSE" if joins else "CLAUSE_CLOSES_BEFORE_IT",
                                  clue_status=("CLUE_NOT_A_BOUNDARY" if joins and clue else None),
                                  faces_basis=_faces_basis(set_aside, faces)))
            if not joins:
                break
            cur.append(element["token"])
            if tried["verdict"] == "FIT":
                core.append(element["token"])
            else:
                if len(core) > 1 and faces and all(c for _, _, c in faces):
                    set_aside.append(core.pop())     # v4.4 D7: the PP is unread as a whole
                set_aside.append(element["token"])
            j += 1
        groups.append(cur)
        followers.append(following if len(cur) == 1 else None)
        segmentation.append({"element_decisions": decisions, "verb_readings_tried": len(verbs)})
        if j >= len(items):
            boundaries.append({"decided_before_cut": None, "clues_kept_from_source": trailing,
                               "following_checks": [], "faces_checked": _faces_view(_live_faces(ctx, verbs, core)),
                               "faces_basis": _faces_basis(set_aside, _live_faces(ctx, verbs, core)),
                               "status": "END_OF_INPUT", "domain": BOUNDARY_DOMAIN, "not_a_saturation_claim": True})
            break
        faces, tried, aside = last
        checks, clues, nxt = [tried], list(items[j]["clues_before"]), j
        if items[j]["connective"]:
            clues.append({"kind": "THUMMA", "surface": items[j]["token"]["surface"], "span": items[j]["token"]["span"]})
            connectives.append({"surface": items[j]["token"]["surface"], "span": items[j]["token"]["span"],
                                "after_clause": len(groups) - 1})
            nxt = j + 1
            if nxt < len(items):
                after = _try_core(ctx, verbs, core, faces, items[nxt], aside)
                checks.append(after)
                clues += items[nxt]["clues_before"]
        boundaries.append(_boundary_record(ctx, items, nxt, faces, checks, clues, aside))
        i = nxt
    return groups, connectives, boundaries, segmentation, followers


def _faces_basis(set_aside, faces=True):
    if not set_aside:
        return {"basis": "CORE"}
    return {"basis": "CORE_ONLY_ELEMENTS_SET_ASIDE", "set_aside": [t["surface"] for t in set_aside],
            "reason": ("an element that joined as PENDING fills no proved slot; the faces keep the slots it did not prove it fills"
                       if faces else "NO_LIVE_FACE")}


def _try_core(ctx, verbs, core, faces, element, set_aside):
    """v4.4 D6: while elements are set aside, a rejection on the core faces is not a proof; an unread
    element may open a construction (relative clause, na't, hal) that takes what follows."""
    tried = _try(ctx, verbs, core, faces, element)
    if set_aside and tried["verdict"] in ("NO_FIT", "NO_FIT_IN_INSTALLED_LEXICON"):
        tried = dict(tried, core_verdict=tried["verdict"], core_reasons=tried["reasons"], verdict="PENDING",
                     reasons=[{"reason": "REJECTED_ON_CORE_FACES_ELEMENTS_SET_ASIDE", "verdict": "PENDING",
                               "set_aside": [t["surface"] for t in set_aside]}])
        tried.pop("relative_to", None)
        tried.pop("coverage_trace", None)
    return tried


def _faces_view(faces):
    return [{"verb_reading": v.get("reading_id"), "state": _face_state(v, b, c)} for v, b, c in faces]


def _boundary_record(ctx, items, nxt, faces, checks, clues, set_aside=()):
    """The certificate is computed from the checks made before the cut, never from the clue."""
    next_v = None
    if nxt < len(items):
        following = items[nxt + 1]["token"] if nxt + 1 < len(items) else None
        next_v = "V_FILLED" if _past(_verbs(ctx, [items[nxt]["token"]], following)) else "V_NOT_FILLED"
    verdicts = [c["verdict"] for c in checks]
    complement_open = any(c for _, _, c in faces)
    if not faces:
        status, reason = "BOUNDARY_NOT_CERTIFIED", "NO_LIVE_FACE_CLUE_ONLY"
    elif set_aside:                                  # v4.4 D6: before every verdict-based branch
        status, reason = "BOUNDARY_NOT_CERTIFIED", "ELEMENTS_SET_ASIDE_AS_PENDING"
    elif any(v not in ("NO_FIT", "NO_FIT_IN_INSTALLED_LEXICON") for v in verdicts):
        status, reason = "BOUNDARY_NOT_CERTIFIED", ("FOLLOWING_ELEMENT_FITS" if "FIT" in verdicts else "FOLLOWING_FIT_PENDING")
    elif complement_open:
        status, reason = "BOUNDARY_NOT_CERTIFIED", "COMPLEMENT_STILL_OPEN"
    elif next_v != "V_FILLED":
        status, reason = "BOUNDARY_NOT_CERTIFIED", "NEXT_CLAUSE_V_NOT_FILLED"
    elif not clues:
        status = ("NO_FIT_WITHOUT_CLUE_IN_INSTALLED_LEXICON" if "NO_FIT_IN_INSTALLED_LEXICON" in verdicts
                  else "NO_FIT_WITHOUT_CLUE")
        reason = "CLOSED_BY_NO_FIT_WITHOUT_A_WRITTEN_CLUE"
    elif "NO_FIT_IN_INSTALLED_LEXICON" in verdicts:
        status, reason = "LOCAL_STOP_AT_BOUNDARY_CLUE_IN_INSTALLED_LEXICON", None
    else:
        status, reason = "LOCAL_STOP_AT_BOUNDARY_CLUE", None
    local = status in ("LOCAL_STOP_AT_BOUNDARY_CLUE_IN_INSTALLED_LEXICON", "NO_FIT_WITHOUT_CLUE_IN_INSTALLED_LEXICON")
    return {"decided_before_cut": bool(faces) and any(c.get("faces") for c in checks),
            "clues_kept_from_source": clues, "faces_basis": _faces_basis(list(set_aside), faces),
            "faces_checked": _faces_view(faces), "following_checks": checks, "next_clause_opens": next_v,
            "status": status, "reason": reason,
            "certificate": ("CLUE + NO_FIT(every following element, every live face) + NO_OPEN_COMPLEMENT + NEXT_V_FILLED"
                            if status == "LOCAL_STOP_AT_BOUNDARY_CLUE" else
                            "CLUE + NO_FIT or NO_FIT_IN_INSTALLED_LEXICON(every following element, every live face) "
                            "+ NO_OPEN_COMPLEMENT + NEXT_V_FILLED; local to the installed lexicon named here"
                            if status == "LOCAL_STOP_AT_BOUNDARY_CLUE_IN_INSTALLED_LEXICON" else None),
            "local_to": ({"lexicon": ctx.lexicon_identity, "candidate_input_sha256": ctx.loaded.get("sha256"),
                          "frozen_package_status": ctx.package.get("status")}
                         if local else None),
            "domain": BOUNDARY_DOMAIN, "not_a_saturation_claim": True,
            "not_tested": ([] if any(c["kind"] == "THUMMA" for c in clues) or next_v != "V_FILLED" else
                           ["FOLLOWING_CLAUSE_AS_HAL_OR_SIFA_OF_A_PRECEDING_NOUN (Mughni 9969-9984; outside the domain)"])}


def _antecedents(clauses):
    """A hidden third-person subject may name, as a candidate only, a unique earlier overt
    subject with the same gender and number. Nothing is bound."""
    for i, clause in enumerate(clauses):
        reading = clause.get("reading")
        if clause["status"] != "READ" or reading["subject"]["kind"] != "HIDDEN_PRONOUN":
            continue
        profile = reading["subject"]["profile"]
        alternatives = []
        for j, c in enumerate(clauses[:i]):
            if c["status"] != "READ":
                alternatives.append({"clause": j, "status": "CLAUSE_NOT_READ",
                                     "note": "nouns of an unread clause are not evaluated as antecedents"})
                continue
            earlier = c["reading"]["subject"]
            if earlier["kind"] in ("HIDDEN_PRONOUN", "ATTACHED_PRONOUN"):
                g = (earlier.get("profile") or {}).get("gender")
                if g is None or profile.get("gender") is None or g == profile.get("gender"):
                    alternatives.append({"clause": j, "role_there": "subject",
                                         "referent": "SAME_REFERENT_AS_THE_%s_SUBJECT_OF_CLAUSE" % earlier["kind"],
                                         "gender_agreement": "AGREES" if g == profile.get("gender") else "UNKNOWN"})
            nouns = [("subject", c["reading"].get("subject")), ("object", c["reading"].get("object"))]
            nouns += [("preposition_complement", pp["object"]) for pp in c["reading"]["prepositional_phrases"]]
            for role, noun in nouns:
                if not noun or noun.get("kind", "OVERT") != "OVERT" or not noun.get("span"):
                    continue
                g, n = noun["profile"].get("gender"), noun["profile"].get("number")
                if g is not None and profile.get("gender") is not None and g != profile.get("gender"):
                    continue
                if n is not None and profile.get("number") is not None and n != profile.get("number"):
                    continue
                alternatives.append({"clause": j, "role_there": role, "surface": noun["surface"], "span": noun["span"],
                                     "gender_agreement": "AGREES" if g == profile.get("gender") else "UNKNOWN",
                                     "number_agreement": "AGREES" if n == profile.get("number") else "UNKNOWN"})
        alternatives.append({"referent": "REFERENT_NOT_MENTIONED_IN_TEXT"})
        reading["subject"]["antecedent"] = {
            "status": "OPEN", "selected": None, "alternatives": alternatives,
            "rule": "agreement narrows the alternatives; proximity or order never selects one"}


def read_text(text, source_id, *, candidate_path=None, package_path=None):
    report = {"schema": SCHEMA, "contract_sha256": CONTRACT_SHA256, "contract_v2_sha256": CONTRACT_V2_SHA256,
              "contract_v3_sha256": CONTRACT_V3_SHA256, "contract_v4_sha256": CONTRACT_V4_SHA256,
              "contract_v4_1_sha256": CONTRACT_V4_1_SHA256, "contract_v4_2_sha256": CONTRACT_V4_2_SHA256,
              "contract_v4_3_sha256": CONTRACT_V4_3_SHA256,
              "contract_v4_4_sha256": CONTRACT_V4_4_SHA256, "contract_v4_5_sha256": CONTRACT_V4_5_SHA256,
              "contract_v4_5_2_sha256": CONTRACT_V4_5_2_SHA256,
              "authority": AUTHORITY, "evidence_authority": "SOURCE_RELATIVE_READING",
              "world_truth_established": False, "event_occurrence_established": False,
              "neural_proposal_used": False}
    start = _question_start(text)   # v4.5.2 S1-S3: before any reading, so an input without a word never reaches it
    report["question_start"] = start
    if start["status"] == "DEFER":
        return {**report, "status": "SIDE_READING_DEFER", "question_frame": None, "clauses": [],
                "reasons": [{"reason": start["reason"], **({"cue_span": start["cue_span"]} if "cue_span" in start else {})}]}
    try:
        from .qac_maddah_projection import load as load_projected_lexicon
        lexicon = load_projected_lexicon()
    except (OSError, NabtError) as error:
        return {**report, "status": "SIDE_READING_DEFER", "reasons": [{"reason": "ATTESTED_LEXICON_UNAVAILABLE",
                "error": getattr(error, "code", type(error).__name__)}]}
    report["lexicon"] = {"profile_id": lexicon.report["profile_id"], "sha256": lexicon.report["source"]["sha256"],
                         "lookup_id": lexicon.report["model_summary"]["lookup_id"],
                         "projection": lexicon.report["projection"],
                         "inventory_sha256": lexicon.report["model_summary"]["inventory_sha256"],
                         "authority": lexicon.report["source"]["authority"]}
    package = frozen.load(package_path)
    report["frozen_package"] = {k: v for k, v in package.items() if k != "_index"}
    loaded = candidates.load_input(candidate_path)
    if loaded.get("status") == "CANDIDATE_INPUT_LOADED":
        try:   # the checks' own pinned witnesses and dictionary must replay before any candidate is used
            candidates.inventory()
            candidates.dictionary()
        except (OSError, ValueError) as error:
            loaded = {"status": "CANDIDATE_CHECKS_UNAVAILABLE", "error": type(error).__name__,
                      "input_sha256": loaded.get("sha256")}
    report["candidate_input"] = {k: v for k, v in loaded.items() if k != "entries"}
    # The word owner accepts only [a-z][a-z0-9_]* identities; derive one and keep the original.
    internal_id = "clause_" + sha256(source_id.encode("utf-8")).hexdigest()[:24]
    report["source_id"], report["internal_source_id"] = source_id, internal_id
    source = _source(text, internal_id, SCOPE)
    engine = _Reader(source, SCOPE, lexicon.model, None)
    ctx = _Context(engine, loaded, package)
    ctx.lexicon_identity = {"profile_id": report["lexicon"]["profile_id"], "sha256": report["lexicon"]["sha256"]}
    frame = start.pop("frame", None)
    report["question_frame"] = frame
    token_groups, connectives, boundaries, segmentation, followers = _segment(
        ctx, source, frame["scope"][0] if frame else 0)
    clauses = [read_clause(ctx, tokens, following) for tokens, following in zip(token_groups, followers)]
    for clause, boundary, seg in zip(clauses, boundaries, segmentation):
        clause["boundary"], clause["segmentation"] = boundary, seg
    _antecedents(clauses)
    relations = []
    for connective in connectives:
        i = connective["after_clause"]
        left = clauses[i] if 0 <= i < len(clauses) else None
        right = clauses[i + 1] if i + 1 < len(clauses) else None
        relation = {"connective": connective["surface"], "span": connective["span"],
                    "between_clauses": [i, i + 1], "rule": _rule(engine, "clause_conjunction")}
        basis = left.get("boundary", {}).get("status") if left else None
        certified = basis in CERTIFIED
        if left and right and left["status"] == "READ" and right["status"] == "READ" and not certified:
            relation.update(status="NOT_APPLIED", reason="BOUNDARY_NOT_CERTIFIED",
                            boundary_status=left["boundary"]["status"], boundary_reason=left["boundary"].get("reason"))
        elif left and right and left["status"] == "READ" and right["status"] == "READ":
            relation.update(status="APPLIED_IN_SIDE_READING", authority=AUTHORITY, relation="THUMMA",
                            components=_thumma_components(),
                            components_witness=_witness("thumma_three_components_disputed"),
                            rule_content="the policy passage clause_conjunction (Qatr 403-408) states order and "
                                         "delay for thumma, not sharing; sharing is cited from the Mughni",
                            ordered=["clause:%d" % i, "clause:%d" % (i + 1)],
                            boundary_basis=basis,
                            obligations=["ORDER_MAY_BE_OF_REPORTING_NOT_OF_EVENTS",
                                         "EACH_COMPONENT_IS_DISPUTED", "EVENT_OCCURRENCE_NOT_ESTABLISHED"]
                                        + (["CLAUSE_LINK_RESTS_ON_INSTALLED_LEXICON_COVERAGE"]
                                           if basis == "LOCAL_STOP_AT_BOUNDARY_CLUE_IN_INSTALLED_LEXICON" else []),
                            report_order_witness=_witness("thumma_orders_report"))
        else:
            relation.update(status="NOT_APPLIED", reason="CONNECTED_CLAUSE_NOT_READ",
                            unread_clauses=[k for k, c in ((i, left), (i + 1, right)) if not c or c["status"] != "READ"])
        relations.append(relation)
    read = [c["status"] == "READ" for c in clauses]
    report["words"] = [_word_outcome(w) for w in sorted(ctx.words.values(), key=lambda w: w["span"]["start"])]
    report["word_survey"] = [_survey(ctx, tokens, k) for tokens in token_groups for k in range(len(tokens))]
    report["word_level"] = [_word_level(tokens, k) for tokens in token_groups for k in range(len(tokens))]
    report["word_table"] = _word_table(report["word_survey"], clauses)
    report["paragraph"] = {"units": ["clause:%d" % i for i in range(len(clauses))],
                           "relations": [{"connective": r["connective"], "status": r["status"]} for r in relations],
                           "topic_slot": "NOT_INSTALLED", "saturation_status": "NOT_ESTABLISHED",
                           "reason": "no paragraph rules or certificates are installed; nothing is claimed beyond the clause link"}
    report["injected_candidate_readings"] = ctx.injected
    if frame:   # v4.5 H2: every clause in the scope is a questioned proposition (H3)
        for clause in clauses:
            clause["under_question"] = {"particle": "hal", "force": "ASK", "proposition_asserted": False,
                                        "occurrence_reported": False}
        report["obligations"] = list(QUESTION_OBLIGATIONS)
    report.update(clauses=clauses, relations=relations,
                  status=("SIDE_READING_DEFER" if not read or not all(read) or not all(
                      r["status"] == "APPLIED_IN_SIDE_READING" for r in relations)
                      else "SIDE_READING_CLAUSES_READ_BOUNDARY_NOT_CERTIFIED" if any(   # v4.3 D1 = C8
                          c["boundary"]["status"] not in CERTIFIED + ("END_OF_INPUT",) for c in clauses)
                      else "SIDE_READING_COMPLETE"))
    return report


def _word_char(c):
    """v4.5.2: a word character is neither whitespace (str.isspace) nor Unicode punctuation (P*)."""
    import unicodedata
    return not c.isspace() and not unicodedata.category(c).startswith("P")


def _question_start(text):
    """v4.5.2 S1-S7: FRAME / NO_FRAME / DEFER for a sentence-initial هل, spans in UTF-8 bytes of the
    original text (nothing stripped). The owner's under_question is only consulted to record agreement."""
    import re
    from .licensed_speech import under_question
    at = lambda i: len(text[:i].encode())
    out = {"rule": "tools.grammar_catalog.verbal_clause._question_start",
           "text_sha256": sha256(text.encode()).hexdigest(), "span_unit": "UTF8_BYTES_OF_THE_ORIGINAL_TEXT",
           "owner_rule_gives_frame": under_question(text) is not None}
    i = 0
    while i < len(text) and text[i].isspace():          # S1
        i += 1
    if not any(_word_char(c) for c in text):
        return dict(out, status="DEFER", reason="INPUT_HAS_NO_WORD")
    if not _word_char(text[i]):
        return dict(out, status="NO_FRAME", reason="INPUT_DOES_NOT_START_WITH_A_WORD")
    j = i
    while j < len(text) and _word_char(text[j]):
        j += 1
    if text[i:j] not in HAL_FORMS:                       # S2: the whole word, not a prefix
        return dict(out, status="NO_FRAME", reason="FIRST_WORD_IS_NOT_HAL")
    cue = {"start": at(i), "end": at(j)}
    k = j
    while k < len(text) and text[k].isspace():           # S3
        k += 1
    if k == len(text) or text[k] in QUESTION_END:
        return dict(out, status="DEFER", reason="QUESTION_BODY_HAS_NO_WORD", cue_span=cue)
    if not _word_char(text[k]):
        return dict(out, status="NO_FRAME", reason="BODY_DOES_NOT_START_WITH_A_WORD", cue_span=cue)
    m = re.fullmatch(r"([^؟?\n.]+?)[ \t]*[؟?]?", text[k:])  # S4: the end of the body as in v4.5
    if not m:
        return dict(out, status="NO_FRAME", reason="BODY_NOT_ONE_UNPUNCTUATED_QUESTION", cue_span=cue)
    body = m[1]
    if text[i:j] == "هَلِ" and not body.startswith("ال"):  # S5
        return dict(out, status="NO_FRAME", reason="HAL_I_NOT_BEFORE_AL", cue_span=cue)
    scope = [at(k), at(k) + len(body.encode())]          # S6
    frame = {"particle": "hal", "cue_span": cue, "scope": scope, "scope_covers": "WHOLE_BODY",
             "scope_alternative_not_applied": "FIRST_CLAUSE_ONLY", "rule": out["rule"],
             "force": "ASK", "proposition_asserted": False, "occurrence_reported": False,
             "offered_to_slots": False,
             "negation_exclusion": "OWNER_ONLY (hal_affirmative_only is applied by the owner fragment, not here)"}
    raw = text.encode()
    assert raw[cue["start"]:cue["end"]].decode() == text[i:j] and raw[scope[0]:scope[1]].decode() == body
    return dict(out, status="FRAME", cue_span=cue, scope=scope, frame=frame)


def _thumma_components():
    """Sharing, order and delay (Mughni 2613-2614), each with its recorded dispute."""
    return [{"component": "TASHRIK", "status": "DISPUTED", "dispute_witness": _witness("thumma_tashrik_dispute")},
            {"component": "TARTIB", "status": "DISPUTED", "dispute_witness": _witness("thumma_tartib_dispute"),
             "carried_as": "ORDER_MAY_BE_OF_REPORTING_NOT_OF_EVENTS"},
            {"component": "MUHLA", "status": "DISPUTED", "dispute_witness": _witness("thumma_muhla_dispute")}]


def _word_outcome(row):
    """READ_FROM_QAC / READ_FROM_CHECKED_CANDIDATE / CANDIDATE_ONLY / NO_ANALYSIS, per word and source."""
    sources = row["sources"]
    qac = any(s["source"] == QAC and (s.get("verb_readings") or s.get("licensed_in_role")) for s in sources)
    cand = any(s["source"] == "ARABIC_NET_CANDIDATE" and (s.get("checked_readings") or s.get("licensed_in_role"))
               for s in sources)
    offered = any(s["source"] == "ARABIC_NET_CANDIDATE" and s.get("checks") for s in sources)
    orth = any(s["source"] == QAC and s.get("orthography") and s.get("verb_readings") for s in sources)
    row["outcome"] = ("READ_FROM_QAC_VIA_ORTHOGRAPHY_RULE" if orth else "READ_FROM_QAC" if qac else "READ_FROM_CHECKED_CANDIDATE" if cand
                      else "CANDIDATE_ONLY_CONDITIONS_UNMET" if offered else "NO_ANALYSIS_DECLARED_GAP")
    return row


def _survey(ctx, tokens, k):
    """Every word, whether or not the clause reader reached it: what each source offers, and
    whether that is a reading, a candidate with unmet conditions, or a declared gap. No role."""
    engine, token = ctx.engine, tokens[k]
    # Rows injected from checked candidates or from the two-sukun form are not QAC readings of
    # this written word; they are counted apart so no reading is attributed to the wrong source.
    injected = set(ctx.injected.get(token["token_id"], []))
    rows = [r for r in engine.readings(token) if r["reading_id"] not in injected]
    nouns = [r for r in rows if r["kind"] == "noun" and not r.get("annotation_only")]
    row = {"surface": token["surface"], "span": token["span"], "clause_position": k,
           "injected_readings": {"count": len(injected),
                                 "sources": sorted({r.get("lexical_source", QAC) + (":" + r["orthography"]["rule"] if r.get("orthography") else "")
                                                    for r in engine.readings(token) if r["reading_id"] in injected})},
           "qac": {"verb_readings": len([v for v in engine.verbs(token) if v["reading_id"] not in injected]),
                   "noun_readings": len(nouns),
                   "noun_readings_with_settled_construction": sum(r.get("construction") is not None for r in nouns),
                   "particle_readings": sum(r["kind"] == "particle" for r in rows)}}
    if _preposition(token) is not None:
        row["operator"] = _preposition(token)
    # The two-sukun form is tried where the reader tries it: the clause's first word (the verb).
    found = _iltiqa_variant(token, tokens[k + 1]) if k == 0 and len(tokens) > 1 else None
    if found:
        row["orthography"] = {"rule": found[1]["rule"], "matched_form": found[1]["matched_form"],
                              "verb_readings": len(engine.verbs(found[0]))}
    entry = ctx.candidate_entry(token)
    checks = []
    if entry is not None:
        for analysis in entry.get("analyses", [])[:MAX_CANDIDATE_ANALYSES]:
            pos = str(analysis.get("pos", "")) if type(analysis) is dict else ""
            if pos.startswith("حرف"):
                checks.append({"status": "PARTICLE_CANDIDATE", "class": "particle", "candidate": candidates._brief(analysis),
                               "conditions": [], "unmet": [],
                               "note": "a particle candidate is reported as such; it is not run through the noun check"})
                continue
            if pos.startswith("فعل"):
                result, _ = _guarded(candidates.check_verb, token["surface"], analysis,
                                     variant=found[1] if found else None)
            else:
                result, _ = _guarded(candidates.check_noun, token["surface"], analysis)
            # The conditions are kept whole: dictionary entry lines, occurrence line and text.
            checks.append({"status": result["status"], "class": result.get("class"), "candidate": result["candidate"],
                           "conditions": result.get("conditions", []), "class_note": result.get("class_note"),
                           "unmet": result.get("unmet") or [c["condition"] for c in result["conditions"] if not c["met"]]})
    row["candidates"] = {"input_status": ctx.loaded.get("status"), "entry": entry is not None, "checks": checks,
                         "frozen_package": (entry or {}).get("frozen_package") or frozen.lookup(ctx.package, token["surface"])
                         and {k: v for k, v in frozen.lookup(ctx.package, token["surface"]).items() if k != "analyses"}}
    qac = (row["qac"]["verb_readings"] or row["qac"]["noun_readings_with_settled_construction"]
           or row.get("orthography", {}).get("verb_readings"))
    labels = []
    if row["qac"]["verb_readings"] or row["qac"]["noun_readings_with_settled_construction"]:
        labels.append("QAC_READING")
    elif row["qac"]["noun_readings"]:
        labels.append("QAC_READING_CONSTRUCTION_UNSETTLED")
    if row.get("orthography", {}).get("verb_readings"):
        labels.append("QAC_READING_VIA_" + row["orthography"]["rule"])
    if row.get("operator"):
        labels.append("OPERATOR")
    if any(c["status"] == "CHECKED_BY_NABT" for c in checks):
        labels.append("CHECKED_CANDIDATE")
    elif checks:
        labels.append("CANDIDATE_ONLY_CONDITIONS_UNMET")
    row["summary"] = "+".join(labels) or "NO_ANALYSIS_DECLARED_GAP"
    return row


def _guarded(check, surface, analysis, **kwargs):
    """A malformed candidate is reported, never allowed to stop the reading."""
    try:
        return check(surface, analysis, **kwargs)
    except (TypeError, AttributeError, KeyError, ValueError) as error:
        brief = analysis if type(analysis) is dict else {}
        return {"schema": candidates.SCHEMA, "status": "CANDIDATE_MALFORMED", "error": type(error).__name__,
                "candidate": {k: brief.get(k) for k in ("location", "root", "pattern", "pos")},
                "conditions": [], "unmet": ["CANDIDATE_WELL_FORMED"]}, None


def _word_level(tokens, k):
    token = tokens[k]
    opens = "COMPLEMENT" if _preposition(token) else None
    return {"surface": token["surface"], "span": token["span"], "occurrence_id": token["token_id"],
            "cells": _cell_encoding(token["surface"]),
            "syllables": {"status": "PENDING", "reason": "NO_INSTALLED_WRITTEN_TO_CV_OWNER",
                          "note": "native progressiveUnitProbe shape needs a C/V string; phonological_modes.realize covers "
                                  "declared examples only; no substitute generator is written"},
            "word_boundary": "WHITESPACE_ENDS_WRITTEN_OCCURRENCE",
            "construction_continues": bool(opens), "opens": opens}


def _word_table(survey, clauses):
    """Per word: each source and its analyses, the form read, the slot filled, the status, what is unmet."""
    slots = {}
    for c in clauses:
        r = c.get("reading")
        if c["status"] != "READ":
            continue
        slots[r["verb"]["span"]["start"]] = ("V", r["verb"])
        if r["subject"].get("span") and r["subject"]["kind"] == "OVERT":
            slots[r["subject"]["span"]["start"]] = ("SUBJECT", r["subject"])
        if r["object"]:
            slots[r["object"]["span"]["start"]] = ("OBJECT", r["object"])
        for pp in r["prepositional_phrases"]:
            slots[pp["preposition"]["span"]["start"]] = ("EXT_PP", pp["preposition"])
            slots[pp["object"]["span"]["start"]] = ("COMPLEMENT", pp["object"])
    table = []
    for w in survey:
        slot, filler = slots.get(w["span"]["start"], (None, None))
        table.append({"surface": w["surface"], "span": w["span"],
                      "qac": w["qac"], "orthography": w.get("orthography"),
                      "candidates": [{"source": c["candidate"].get("source"), "location": c["candidate"].get("location"),
                                      "root": c["candidate"].get("root"), "pos": c["candidate"].get("pos"),
                                      "pattern": c["candidate"].get("pattern"), "status": c["status"], "unmet": c["unmet"]}
                                     for c in w["candidates"]["checks"]],
                      "frozen_package_lookup": w["candidates"].get("frozen_package"),
                      "read_form": filler and {"lemma": filler.get("lemma"), "root": filler.get("root"),
                                               "lexical_source": filler.get("lexical_source")},
                      "slot_filled": slot,
                      "status": "IN_A_READ_CLAUSE" if slot else w["summary"]})
    return table
