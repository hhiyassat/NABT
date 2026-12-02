"""Bounded reader for past verbal clauses, and the ordering relation of a joining thumma.

Contract: plan/stage_verbal_clause_2026-12-01/01_contract/CONTRACT.json (sha256 2e7dffde...).

Every word is read only through existing NABT owners over the pinned external QAC profile
(tools.attested_lexical_loader): discourse_reader._Reader.readings / verbs / assignment and
person_evidence. Nothing here is a word list. A missing attestation defers the clause and
names the word. Clause shape: V [S] [O] (P N)*. Thumma is applied only when both adjacent
clauses are read, and its ordering may be of the report, not of the events (Mughni).
No event occurrence, world truth or speaker intention is established.
"""
from functools import lru_cache
from hashlib import sha256
import json

from nabt.corpus_evidence import template_matches
from nabt.discourse_reader import _Reader, _profile, _token
from nabt.errors import NabtError
from nabt.inflection_reader import _OPERATORS as PREPOSITION_OPERATORS
from nabt.word_reader import _scan, _source

from .awamil_occurrence import canonical_marks
from .operations import ROOT
from .source_evidence_view import pinned_excerpts

SCHEMA = "nabt.verbal-clause-reading.v1"
CONTRACT_SHA256 = "2e7dffde8e5f8e2d138965ce3208aea7e369349ad4a5661c0c72b347a2b4a666"
INVENTORY = "tools/grammar_catalog/data/verbal_clause_v1.json"
INVENTORY_SHA256 = "d9fa64607091c6f66fd371a37af4865b33630c4e83a419aa7b69e5c7cd3e86c8"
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
    return {"surface": token["surface"], "span": token["span"],
            "lemma": features.get("lemma"), "root": features.get("root"), "pos": features.get("pos"),
            "profile": _profile(reading), "qac_supports": _supports(reading)}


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


def _nouns(engine, token, role):
    """Noun readings that the existing assignment law licenses in this role."""
    licensed, seen = [], []
    for reading in engine.readings(token):
        if reading["kind"] != "noun" or reading.get("annotation_only"):
            continue
        assignment = engine.assignment(token, reading, role)
        seen.append(assignment["status"] if assignment["compatible"] else "CASE_SIGN_INCOMPATIBLE")
        if (assignment["compatible"] and assignment["status"] == "LICENSED_IN_DECLARED_FRAME"
                and not assignment["obligations"]):
            licensed.append((reading, assignment))
    return licensed, seen


def _agrees(verb_profile, noun_profile):
    a, b = verb_profile.get("gender"), noun_profile.get("gender")
    return None if a is None or b is None else a == b


def _clause_options(engine, tokens, verb):
    """All complete bindings of tokens[1:] under V [S] [O] (P N)*, and the failures met."""
    failures, results = [], []
    vprofile = _profile(verb)

    def tail(i, bound):
        # (P N)* until the end of the clause.
        if i == len(tokens):
            results.append(bound)
            return
        prep = _preposition(tokens[i])
        if prep is None:
            failures.append({"token": tokens[i]["surface"], "span": tokens[i]["span"], "reason": "UNCONSUMED_TOKEN"})
            return
        if i + 1 >= len(tokens):
            failures.append({"token": tokens[i]["surface"], "reason": "PREPOSITION_WITHOUT_OBJECT"})
            return
        if prep not in PREPOSITION_SENSES:
            failures.append({"token": tokens[i]["surface"], "reason": "PREPOSITION_SENSE_WITNESS_NOT_INSTALLED"})
            return
        nouns, seen = _nouns(engine, tokens[i + 1], "preposition_object")
        if not nouns:
            failures.append({"token": tokens[i + 1]["surface"], "span": tokens[i + 1]["span"],
                             "reason": "NO_ATTESTED_NOUN_READING" if not seen else "GENITIVE_NOT_LICENSED",
                             "role": "preposition_object", "assignment_statuses": sorted(set(seen))})
            return
        for reading, assignment in nouns:
            tail(i + 2, bound + [("pp", tokens[i], prep, tokens[i + 1], reading, assignment)])

    def after_subject(i, bound):
        # Optional object, then the prepositional tail.
        if i < len(tokens) and _preposition(tokens[i]) is None:
            nouns, seen = _nouns(engine, tokens[i], "direct_object")
            if not nouns:
                failures.append({"token": tokens[i]["surface"], "span": tokens[i]["span"],
                                 "reason": "NO_ATTESTED_NOUN_READING" if not seen else "ACCUSATIVE_NOT_LICENSED",
                                 "role": "direct_object", "assignment_statuses": sorted(set(seen))})
            elif not verb.get("person_evidence", {}).get("valency_witnesses"):
                failures.append({"token": tokens[i]["surface"], "span": tokens[i]["span"],
                                 "reason": "TRANSITIVITY_WITNESS_MISSING", "verb": tokens[0]["surface"]})
            else:
                for reading, assignment in nouns:
                    tail(i + 1, bound + [("object", tokens[i], reading, assignment)])
        tail(i, bound)

    # Overt subject: the token after the verb, nominative and agreeing.
    # A first- or second-person verb form carries its own pronoun agent, so no overt agent follows it.
    if len(tokens) > 1 and _preposition(tokens[1]) is None and vprofile.get("person") != 3:
        failures.append({"token": tokens[1]["surface"], "span": tokens[1]["span"],
                         "reason": "OVERT_SUBJECT_NEEDS_THIRD_PERSON_VERB", "verb_person": vprofile.get("person")})
    elif len(tokens) > 1 and _preposition(tokens[1]) is None:
        nouns, seen = _nouns(engine, tokens[1], "active_subject")
        if not nouns:
            failures.append({"token": tokens[1]["surface"], "span": tokens[1]["span"],
                             "reason": "NO_ATTESTED_NOUN_READING" if not seen else "NOMINATIVE_NOT_LICENSED",
                             "role": "active_subject", "assignment_statuses": sorted(set(seen))})
        for reading, assignment in nouns:
            agreement = _agrees(vprofile, _profile(reading))
            if agreement is False:
                failures.append({"token": tokens[1]["surface"], "reason": "SUBJECT_AGREEMENT_CONFLICT"})
            elif agreement is None:
                failures.append({"token": tokens[1]["surface"], "reason": "SUBJECT_AGREEMENT_UNKNOWN"})
            else:
                after_subject(2, [("subject", tokens[1], reading, assignment)])
    # Hidden subject: the pronoun of a third-person verb profile.
    if vprofile.get("person") == 3:
        after_subject(1, [("hidden_subject",)])
    else:
        failures.append({"token": tokens[0]["surface"], "reason": "HIDDEN_SUBJECT_NEEDS_THIRD_PERSON_PROFILE"})
    return results, failures


def _render(engine, tokens, verb, bound):
    reading = {"verb": {**_word(tokens[0], verb), "aspect": verb["lexical_features"].get("aspect"),
                        "voice": verb["lexical_features"].get("voice"),
                        "valency_witness_count": len(verb.get("person_evidence", {}).get("valency_witnesses", []))},
               "subject": None, "object": None, "prepositional_phrases": [], "obligations": []}
    for item in bound:
        if item[0] == "subject":
            _, token, noun, assignment = item
            reading["subject"] = {"kind": "OVERT", **_word(token, noun), "required_case": assignment["required_case"],
                                  "rule": _rule(engine, "active_subject")}
        elif item[0] == "hidden_subject":
            reading["subject"] = {"kind": "HIDDEN_PRONOUN", "profile": reading["verb"]["profile"],
                                  "span": None, "rule": _rule(engine, "independent_pronouns"),
                                  "antecedent": None}
            reading["obligations"].append("HIDDEN_SUBJECT_REFERENCE_NOT_ESTABLISHED")
        elif item[0] == "object":
            _, token, noun, assignment = item
            reading["object"] = {**_word(token, noun), "required_case": assignment["required_case"],
                                 "witness": _witness("direct_object")}
        else:
            _, ptoken, template, ntoken, noun, assignment = item
            sense, key = PREPOSITION_SENSES[template]
            reading["prepositional_phrases"].append({
                "preposition": {"surface": ptoken["surface"], "span": ptoken["span"]},
                "object": {**_word(ntoken, noun), "required_case": assignment["required_case"]},
                "attached_to": "verb", "rule": _rule(engine, "idafa"),
                "sense_candidate": sense, "selected": None, "sense_witness": _witness(key)})
            reading["obligations"].append("PREPOSITION_SENSE_NOT_SELECTED_FROM_TEXT")
    return reading


def _key(reading):
    roles = [("verb", reading["verb"]["lemma"], reading["verb"]["root"], reading["verb"]["span"]["start"])]
    s = reading["subject"]
    roles.append(("subject", s["kind"], s.get("lemma"), (s.get("span") or {}).get("start")))
    if reading["object"]:
        roles.append(("object", reading["object"]["lemma"], reading["object"]["span"]["start"]))
    for pp in reading["prepositional_phrases"]:
        roles.append(("pp", pp["preposition"]["surface"], pp["object"]["lemma"], pp["object"]["span"]["start"]))
    return json.dumps(roles, ensure_ascii=False, sort_keys=True)


def read_clause(engine, tokens):
    span = {"start": tokens[0]["span"]["start"], "end": tokens[-1]["span"]["end"]}
    text = " ".join(t["surface"] for t in tokens)
    verbs = [v for v in engine.verbs(tokens[0])]
    if not verbs:
        return {"text": text, "utf8_span": span, "status": "DEFER",
                "reasons": [{"token": tokens[0]["surface"], "span": tokens[0]["span"], "reason": "VERB_NOT_ATTESTED"}]}
    past = [v for v in verbs if v["lexical_features"].get("aspect") == "PERF"
            and v["lexical_features"].get("voice") in (None, "ACT", "ACTIVE", "active")]
    if not past:
        return {"text": text, "utf8_span": span, "status": "DEFER",
                "reasons": [{"token": tokens[0]["surface"], "reason": "VERB_NOT_PAST_ACTIVE",
                             "aspects": sorted({str(v["lexical_features"].get("aspect")) for v in verbs})}]}
    readings, failures = {}, []
    for verb in past:
        options, fails = _clause_options(engine, tokens, verb)
        failures += fails
        for bound in options:
            reading = _render(engine, tokens, verb, bound)
            readings.setdefault(_key(reading), reading)
            if len(readings) > MAX_READINGS:
                return {"text": text, "utf8_span": span, "status": "DEFER",
                        "reasons": [{"reason": "READING_BUDGET_EXCEEDED", "maximum": MAX_READINGS}]}
    unique_failures = list({json.dumps(f, ensure_ascii=False, sort_keys=True): f for f in failures}.values())
    if len(readings) == 1:
        return {"text": text, "utf8_span": span, "status": "READ", "reading": next(iter(readings.values())),
                "rejected_alternatives": unique_failures}
    if readings:
        return {"text": text, "utf8_span": span, "status": "DEFER",
                "reasons": [{"reason": "SEVERAL_READINGS", "count": len(readings)}],
                "readings": list(readings.values())}
    return {"text": text, "utf8_span": span, "status": "DEFER", "reasons": unique_failures}


def _split(source):
    """Clauses between the start, an Arabic comma, a thumma token and final punctuation."""
    clauses, connectives, current = [], [], []
    for segment in _scan(source):
        if segment["kind"] == "spacing":
            continue
        surface = segment["surface"]
        if segment["kind"] == "punctuation" and (surface in CLAUSE_COMMAS or surface in CLAUSE_END):
            if current:
                clauses.append(current)
                current = []
            continue
        if segment["kind"] == "written_run" and canonical_marks(surface) in THUMMA:
            if current:
                clauses.append(current)
                current = []
            connectives.append({"surface": surface, "span": segment["span"], "after_clause": len(clauses) - 1})
            continue
        current.append(_token(source, segment))
    if current:
        clauses.append(current)
    return clauses, connectives


def _antecedents(clauses):
    """A hidden third-person subject may name, as a candidate only, a unique earlier overt
    subject with the same gender and number. Nothing is bound."""
    for i, clause in enumerate(clauses):
        reading = clause.get("reading")
        if clause["status"] != "READ" or reading["subject"]["kind"] != "HIDDEN_PRONOUN":
            continue
        profile = reading["subject"]["profile"]
        matches = [(j, c["reading"]["subject"]) for j, c in enumerate(clauses[:i]) if c["status"] == "READ"
                   and c["reading"]["subject"]["kind"] == "OVERT"
                   and c["reading"]["subject"]["profile"].get("gender") == profile.get("gender")
                   and c["reading"]["subject"]["profile"].get("number") == profile.get("number")]
        if len(matches) == 1:
            j, subject = matches[0]
            reading["subject"]["antecedent"] = {"status": "CANDIDATE_BY_AGREEMENT", "clause": j,
                                                "surface": subject["surface"], "span": subject["span"]}


def read_text(text, source_id):
    report = {"schema": SCHEMA, "contract_sha256": CONTRACT_SHA256, "authority": "SOURCE_RELATIVE_READING",
              "world_truth_established": False, "event_occurrence_established": False,
              "neural_proposal_used": False}
    try:
        from tools.attested_lexical_loader import load_attested_lexicon
        lexicon = load_attested_lexicon()
    except (OSError, NabtError) as error:
        return {**report, "status": "DEFER", "reasons": [{"reason": "ATTESTED_LEXICON_UNAVAILABLE",
                "error": getattr(error, "code", type(error).__name__)}]}
    report["lexicon"] = {"profile_id": lexicon.report["profile_id"], "sha256": lexicon.report["source"]["sha256"],
                         "authority": lexicon.report["source"]["authority"]}
    # The word owner accepts only [a-z][a-z0-9_]* identities; derive one and keep the original.
    internal_id = "clause_" + sha256(source_id.encode("utf-8")).hexdigest()[:24]
    report["source_id"], report["internal_source_id"] = source_id, internal_id
    source = _source(text, internal_id, SCOPE)
    engine = _Reader(source, SCOPE, lexicon.model, None)
    token_groups, connectives = _split(source)
    clauses = [read_clause(engine, tokens) for tokens in token_groups]
    _antecedents(clauses)
    relations = []
    for connective in connectives:
        i = connective["after_clause"]
        left = clauses[i] if 0 <= i < len(clauses) else None
        right = clauses[i + 1] if i + 1 < len(clauses) else None
        relation = {"connective": connective["surface"], "span": connective["span"],
                    "between_clauses": [i, i + 1], "rule": _rule(engine, "clause_conjunction")}
        if left and right and left["status"] == "READ" and right["status"] == "READ":
            relation.update(status="APPLIED", relation="THUMMA", components=["TASHRIK", "TARTIB", "MUHLA"],
                            ordered=["clause:%d" % i, "clause:%d" % (i + 1)],
                            obligations=["ORDER_MAY_BE_OF_REPORTING_NOT_OF_EVENTS",
                                         "EVENT_OCCURRENCE_NOT_ESTABLISHED"],
                            report_order_witness=_witness("thumma_orders_report"))
        else:
            relation.update(status="NOT_APPLIED", reason="CONNECTED_CLAUSE_NOT_READ",
                            unread_clauses=[k for k, c in ((i, left), (i + 1, right)) if not c or c["status"] != "READ"])
        relations.append(relation)
    read = [c["status"] == "READ" for c in clauses]
    report.update(clauses=clauses, relations=relations,
                  status="READ" if read and all(read) and all(r["status"] == "APPLIED" for r in relations)
                  else "DEFER")
    return report
