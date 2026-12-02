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
"""
from functools import lru_cache
from hashlib import sha256
import json

from nabt.corpus_evidence import lookup_clusters, lookup_key, template_matches
from nabt.discourse_reader import _Reader, _profile, _token
from nabt.errors import NabtError
from nabt.inflection_reader import _OPERATORS as PREPOSITION_OPERATORS, _read_run
from nabt.word_reader import _scan, _source

from . import lexical_candidates as candidates
from .awamil_occurrence import canonical_marks
from .operations import ROOT
from .source_evidence_view import pinned_excerpts

SCHEMA = "nabt.verbal-clause-reading.v2"
CONTRACT_SHA256 = "2e7dffde8e5f8e2d138965ce3208aea7e369349ad4a5661c0c72b347a2b4a666"
CONTRACT_V2_SHA256 = "d0807064d0279323c14243582948c6a20afd3ca3b609989e61feff6379a548b4"
QAC = "QAC_ATTESTED_PROFILE"
CANDIDATE = "ARABIC_NET_CANDIDATE_CHECKED_BY_NABT"
MAX_CANDIDATE_ANALYSES = 8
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

    def __init__(self, engine, loaded):
        self.engine, self.loaded, self.words = engine, loaded, {}

    def log(self, token, source, **detail):
        row = self.words.setdefault(token["token_id"], {"surface": token["surface"], "span": token["span"],
                                                         "sources": []})
        item = {"source": source, **detail}
        if item not in row["sources"]:
            row["sources"].append(item)

    def candidate_entry(self, token):
        return candidates.for_surface(self.loaded, token["surface"])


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


def _clause_options(ctx, tokens, verb):
    """All complete bindings of tokens[1:] under V [S] [O] (P N)*, and the failures met."""
    engine = ctx.engine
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
        nouns, seen = _nouns(ctx, tokens[i + 1], "preposition_object")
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
            nouns, seen = _nouns(ctx, tokens[i], "direct_object")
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
        pronouns = [r for r in engine.readings(tokens[1]) if r.get("lexical_features", {}).get("pos") == "PRON"]
        if pronouns:
            # A separate pronoun after the verb is not read as its overt subject here; reading it as
            # emphasis of the verb's own pronoun needs its own rule. The alternative is kept as a reason.
            failures.append({"token": tokens[1]["surface"], "span": tokens[1]["span"],
                             "reason": "SEPARATE_PRONOUN_AFTER_VERB_NOT_READ_AS_SUBJECT",
                             "alternative": "EMPHASIS_OF_THE_VERB_PRONOUN_RULE_NOT_INSTALLED"})
        nouns, seen = _nouns(ctx, tokens[1], "active_subject")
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


def _verbs(ctx, tokens):
    """Verb readings of the clause's first word: the pinned lexicon, then the two-sukun form,
    then checked candidates. Each attempt is logged for the word."""
    engine, token = ctx.engine, tokens[0]
    verbs = engine.verbs(token)
    ctx.log(token, QAC, role="verb", verb_readings=len(verbs))
    if verbs:
        return verbs
    following = tokens[1] if len(tokens) > 1 else None
    found = _iltiqa_variant(token, following)
    variant = None
    if found:
        variant, rule = found
        verbs = [dict(v, orthography=rule) for v in engine.verbs(variant)]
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
                result["candidate"], ensure_ascii=False, sort_keys=True).encode()).hexdigest())
            matched = next(c for c in result["conditions"] if c["condition"] == "FORM_GENERATED")["generated"]["matched"]
            if found and canonical_marks(matched) != canonical_marks(token["surface"]):
                reading["orthography"] = found[1]
            readings.append(reading)
    ctx.log(token, "ARABIC_NET_CANDIDATE", role="verb", checks=checks, checked_readings=len(readings))
    return readings


def read_clause(ctx, tokens):
    span = {"start": tokens[0]["span"]["start"], "end": tokens[-1]["span"]["end"]}
    text = " ".join(t["surface"] for t in tokens)
    verbs = _verbs(ctx, tokens)
    if not verbs:
        return {"text": text, "utf8_span": span, "status": "DEFER",
                "reasons": [{"token": tokens[0]["surface"], "span": tokens[0]["span"],
                             "reason": "NO_VERB_READING_FROM_ANY_SOURCE"}]}
    past = [v for v in verbs if v["lexical_features"].get("aspect") == "PERF"
            and v["lexical_features"].get("voice") in (None, "ACT", "ACTIVE", "active")]
    if not past:
        return {"text": text, "utf8_span": span, "status": "DEFER",
                "reasons": [{"token": tokens[0]["surface"], "reason": "VERB_NOT_PAST_ACTIVE",
                             "aspects": sorted({str(v["lexical_features"].get("aspect")) for v in verbs})}]}
    readings, failures = {}, []
    for verb in past:
        options, fails = _clause_options(ctx, tokens, verb)
        failures += fails
        for bound in options:
            reading = _render(ctx.engine, tokens, verb, bound)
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


def read_text(text, source_id, *, candidate_path=None):
    report = {"schema": SCHEMA, "contract_sha256": CONTRACT_SHA256, "contract_v2_sha256": CONTRACT_V2_SHA256,
              "authority": "SOURCE_RELATIVE_READING",
              "world_truth_established": False, "event_occurrence_established": False,
              "neural_proposal_used": False}
    try:
        from .qac_maddah_projection import load as load_projected_lexicon
        lexicon = load_projected_lexicon()
    except (OSError, NabtError) as error:
        return {**report, "status": "DEFER", "reasons": [{"reason": "ATTESTED_LEXICON_UNAVAILABLE",
                "error": getattr(error, "code", type(error).__name__)}]}
    report["lexicon"] = {"profile_id": lexicon.report["profile_id"], "sha256": lexicon.report["source"]["sha256"],
                         "lookup_id": lexicon.report["model_summary"]["lookup_id"],
                         "projection": lexicon.report["projection"],
                         "inventory_sha256": lexicon.report["model_summary"]["inventory_sha256"],
                         "authority": lexicon.report["source"]["authority"]}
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
    ctx = _Context(engine, loaded)
    token_groups, connectives = _split(source)
    clauses = [read_clause(ctx, tokens) for tokens in token_groups]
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
    report["words"] = [_word_outcome(w) for w in sorted(ctx.words.values(), key=lambda w: w["span"]["start"])]
    report["word_survey"] = [_survey(ctx, tokens, k) for tokens in token_groups for k in range(len(tokens))]
    report.update(clauses=clauses, relations=relations,
                  status="READ" if read and all(read) and all(r["status"] == "APPLIED" for r in relations)
                  else "DEFER")
    return report


def _word_outcome(row):
    """READ_FROM_QAC / READ_FROM_CHECKED_CANDIDATE / CANDIDATE_ONLY / NO_ANALYSIS, per word and source."""
    sources = row["sources"]
    qac = any(s["source"] == QAC and (s.get("verb_readings") or s.get("licensed_in_role")) for s in sources)
    cand = any(s["source"] == "ARABIC_NET_CANDIDATE" and (s.get("checked_readings") or s.get("licensed_in_role"))
               for s in sources)
    offered = any(s["source"] == "ARABIC_NET_CANDIDATE" and s.get("checks") for s in sources)
    row["outcome"] = ("READ_FROM_QAC" if qac else "READ_FROM_CHECKED_CANDIDATE" if cand
                      else "CANDIDATE_ONLY_CONDITIONS_UNMET" if offered else "NO_ANALYSIS_DECLARED_GAP")
    return row


def _survey(ctx, tokens, k):
    """Every word, whether or not the clause reader reached it: what each source offers, and
    whether that is a reading, a candidate with unmet conditions, or a declared gap. No role."""
    engine, token = ctx.engine, tokens[k]
    rows = engine.readings(token)
    nouns = [r for r in rows if r["kind"] == "noun" and not r.get("annotation_only")]
    row = {"surface": token["surface"], "span": token["span"], "clause_position": k,
           "qac": {"verb_readings": len(engine.verbs(token)),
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
            if str(analysis.get("pos", "")).startswith("فعل"):
                result, _ = _guarded(candidates.check_verb, token["surface"], analysis,
                                     variant=found[1] if found else None)
            else:
                result, _ = _guarded(candidates.check_noun, token["surface"], analysis)
            checks.append({"status": result["status"], "class": result["class"], "candidate": result["candidate"],
                           "unmet": result.get("unmet") or [c["condition"] for c in result["conditions"] if not c["met"]]})
    row["candidates"] = {"input_status": ctx.loaded.get("status"), "entry": entry is not None, "checks": checks}
    qac = (row["qac"]["verb_readings"] or row["qac"]["noun_readings_with_settled_construction"]
           or row.get("orthography", {}).get("verb_readings"))
    row["summary"] = ("QAC_READING" if qac else "OPERATOR" if row.get("operator") else
                      "CHECKED_CANDIDATE" if any(c["status"] == "CHECKED_BY_NABT" for c in checks) else
                      "QAC_READING_CONSTRUCTION_UNSETTLED" if row["qac"]["noun_readings"] else
                      "CHECKED_CANDIDATE" if any(c["status"] == "CHECKED_BY_NABT" for c in checks) else
                      "CANDIDATE_ONLY_CONDITIONS_UNMET" if checks else "NO_ANALYSIS_DECLARED_GAP")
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
