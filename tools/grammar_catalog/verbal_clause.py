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
from nabt.word_reader import _cell_encoding, _scan, _source

from . import frozen_word_package as frozen
from . import lexical_candidates as candidates
from .awamil_occurrence import canonical_marks
from .operations import ROOT
from .source_evidence_view import pinned_excerpts

SCHEMA = "nabt.verbal-clause-reading.v3"
CONTRACT_SHA256 = "2e7dffde8e5f8e2d138965ce3208aea7e369349ad4a5661c0c72b347a2b4a666"
CONTRACT_V2_SHA256 = "d0807064d0279323c14243582948c6a20afd3ca3b609989e61feff6379a548b4"
CONTRACT_V3_SHA256 = "9f3c56a2c59cd0ca38ea8ebff718762d7f62e8e485e98a6639f4ec51884222ec"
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
            failures.append({"token": tokens[i]["surface"], "span": tokens[i]["span"], "reason": "UNCONSUMED_TOKEN",
                             "open_slots_at_attempt": ["EXT_PP"], "note": "no open slot or extension point accepts it"})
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
            if not verb.get("person_evidence", {}).get("valency_witnesses"):
                # No transitivity witness: the OBJECT slot was never opened, so nothing is tried in it.
                failures.append({"token": tokens[i]["surface"], "span": tokens[i]["span"], "slot": "OBJECT",
                                 "reason": "OBJECT_SLOT_NOT_OPENED_NO_TRANSITIVITY_WITNESS",
                                 "verb": tokens[0]["surface"], "open_slots_at_attempt": ["EXT_PP"]})
                tail(i, bound)
                return
            nouns, seen = _nouns(ctx, tokens[i], "direct_object")
            if not nouns:
                failures.append({"token": tokens[i]["surface"], "span": tokens[i]["span"],
                                 "reason": "NO_ATTESTED_NOUN_READING" if not seen else "ACCUSATIVE_NOT_LICENSED",
                                 "role": "direct_object", "assignment_statuses": sorted(set(seen)),
                                 "open_slots_at_attempt": ["OBJECT", "EXT_PP"]})
            else:
                for reading, assignment in nouns:
                    tail(i + 1, bound + [("object", tokens[i], reading, assignment)])
        tail(i, bound)

    # Overt subject: the token after the verb, nominative and agreeing.
    # A first- or second-person verb form carries its own pronoun agent, so no overt agent follows it.
    pronoun_next = len(tokens) > 1 and any(r.get("lexical_features", {}).get("pos") == "PRON"
                                           for r in engine.readings(tokens[1]))
    if pronoun_next:
        # A separate pronoun after the verb, for any person: its emphasis reading needs a rule not
        # installed here. The face is kept PENDING; it is never marked as a proved misfit.
        failures.append({"token": tokens[1]["surface"], "span": tokens[1]["span"],
                         "reason": "SEPARATE_PRONOUN_AFTER_VERB_NOT_READ_AS_SUBJECT",
                         "alternative": "EMPHASIS_OF_THE_VERB_PRONOUN_RULE_NOT_INSTALLED"})
    if len(tokens) > 1 and _preposition(tokens[1]) is None and vprofile.get("person") != 3 and not pronoun_next:
        failures.append({"token": tokens[1]["surface"], "span": tokens[1]["span"],
                         "reason": "OVERT_SUBJECT_NEEDS_THIRD_PERSON_VERB", "verb_person": vprofile.get("person")})
    elif len(tokens) > 1 and _preposition(tokens[1]) is None and vprofile.get("person") == 3:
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
    # Hidden subject: the pronoun of a third-person verb profile. A first/second-person form carries
    # its subject as an attached pronoun (person_evidence part subject_pronoun); that fills the slot.
    if vprofile.get("person") == 3:
        after_subject(1, [("hidden_subject",)])
    elif vprofile.get("person") in (1, 2):
        part = next((p for p in verb.get("segmentation", {}).get("parts", []) if p.get("kind") == "subject_pronoun"), None)
        after_subject(1, [("attached_subject", part)])
    else:
        failures.append({"token": tokens[0]["surface"], "reason": "VERB_PERSON_NOT_ESTABLISHED"})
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
                                  "rule": _rule(engine, "active_subject"), "world_causer": "NOT_ESTABLISHED"}
        elif item[0] == "hidden_subject":
            reading["subject"] = {"kind": "HIDDEN_PRONOUN", "profile": reading["verb"]["profile"],
                                  "span": None, "rule": _rule(engine, "independent_pronouns"),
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
                                 "witness": _witness("direct_object")}
        else:
            _, ptoken, template, ntoken, noun, assignment = item
            sense, key = PREPOSITION_SENSES[template]
            reading["prepositional_phrases"].append({
                "preposition": {"surface": ptoken["surface"], "span": ptoken["span"]},
                "object": {**_word(ntoken, noun), "required_case": assignment["required_case"]},
                "attached_to": "verb", "rule": dict(_rule(engine, "idafa"), rule_content=
                    "the discourse-policy passage named idafa (Qatr 337-345) covers jarr by preposition as well as idafa"),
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


def read_clause(ctx, tokens):
    span = {"start": tokens[0]["span"]["start"], "end": tokens[-1]["span"]["end"]}
    text = " ".join(t["surface"] for t in tokens)
    verbs = _verbs(ctx, tokens)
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
            if core["status"] == "EXISTING_OWNER_CALLED" and not any(a["licensed_syntax"] for a in core["analyses"]):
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
    evidence and the state after it. Ends at the core/extension status, never at saturation."""
    engine = ctx.engine
    valency = verb.get("person_evidence", {}).get("valency_witnesses", [])
    object_open = ["OBJECT"] if valency else []
    attempts, filled = [], []
    before = _state([], ["V"])
    filled.append("V")
    after = _state(filled, ["SUBJECT"] + object_open, ["EXT_PP"])
    attempts.append(_attempt(1, before, tokens[0], "V", "FILLED",
                             {"lexical_source": verb.get("lexical_source", QAC), "lemma": verb["lexical_features"].get("lemma"),
                              "aspect": verb["lexical_features"].get("aspect"), "profile": _profile(verb),
                              "orthography": (verb.get("orthography") or {}).get("rule"),
                              "transitivity_witnesses": len(valency),
                              "opens": ["SUBJECT"] + object_open + ["EXT_PP"]}, after))
    step = 2
    for item in bound:
        before = after
        if item[0] in ("subject", "hidden_subject", "attached_subject"):
            filled.append("SUBJECT")
            remaining = [s for s in before["open_slots"] if s != "SUBJECT"]
            after = _state(filled, remaining, ["EXT_PP"], core_complete=True)
            if item[0] == "subject":
                _, token, noun, assignment = item
                ev = {"kind": "OVERT_NOUN", "required_case": assignment["required_case"],
                      "assignment_status": assignment["status"], "agreement": "GENDER_AGREES_THIRD_PERSON",
                      "lexical_source": noun.get("lexical_source", QAC), "rule": "active_subject"}
            elif item[0] == "hidden_subject":
                token = None
                ev = {"kind": "HIDDEN_PRONOUN", "basis": "THIRD_PERSON_VERB_PROFILE", "rule": "independent_pronouns",
                      "reference": "OPEN"}
            else:
                token = None
                ev = {"kind": "ATTACHED_PRONOUN", "span": item[1] and item[1]["span"],
                      "basis": "PERSON_EVIDENCE_SUBJECT_PRONOUN_PART" if item[1] else "VERB_PERSON_PROFILE"}
            attempts.append(_attempt(step, before, token, "SUBJECT", "FILLED", ev, after))
        elif item[0] == "object":
            _, token, noun, assignment = item
            filled.append("OBJECT")
            after = _state(filled, [s for s in before["open_slots"] if s != "OBJECT"], ["EXT_PP"], True)
            attempts.append(_attempt(step, before, token, "OBJECT", "FILLED",
                                     {"required_case": assignment["required_case"], "assignment_status": assignment["status"],
                                      "transitivity_witness": "valency_witnesses of the verb reading",
                                      "lexical_source": noun.get("lexical_source", QAC)}, after))
        else:
            _, ptoken, template, ntoken, noun, assignment = item
            mid = _state(filled, before["open_slots"] + ["COMPLEMENT"], ["EXT_PP"], True)
            attempts.append(_attempt(step, before, ptoken, "EXT_PP", "EXTENDED",
                                     {"operator_template": template, "opens": "COMPLEMENT",
                                      "note": "the word ends here; the preposition's construction does not"}, mid))
            step += 1
            after = _state(filled, [s for s in before["open_slots"] if s != "OBJECT"], ["EXT_PP"], True)
            if "OBJECT" in before["open_slots"]:
                after["open_but_not_searched"] = ["OBJECT"]
                after["not_searched_reason"] = "the order V [S] PP O is not covered by this reader"
            attempts.append(_attempt(step, mid, ntoken, "COMPLEMENT", "FILLED",
                                     {"required_case": assignment["required_case"], "assignment_status": assignment["status"],
                                      "lexical_source": noun.get("lexical_source", QAC)}, after))
        step += 1
    object_status = ("FILLED" if "OBJECT" in filled else
                     "OPEN_OMISSION_LICENCE_NOT_CHECKED" if valency else "NOT_OPENED")
    return {"verb_reading": verb.get("reading_id"), "attempts": attempts,
            "core_complete": "SUBJECT" in filled, "object_slot": object_status,
            "existing_core_owner": core,
            "saturation_status": "NOT_SATURATED_IN_DOMAIN", "extension_domain": EXTENSION_DOMAIN,
            "saturation_reason": "EXT_PP stays licensed after the core; saturation is not claimed"}


def _core_owner(ctx, tokens, verb, bound):
    """The existing clause owner (_Reader.verbal) on the core tokens it covers; its verdict is kept."""
    core = [tokens[0]]
    for item in bound:
        if item[0] == "subject":
            core.append(item[1])
        elif item[0] == "object":
            core.append(item[1])
    if any(item[0] == "hidden_subject" for item in bound) and any(item[0] == "object" for item in bound):
        return {"status": "CORE_SHAPE_OUTSIDE_EXISTING_VERBAL_OWNER",
                "reason": "_Reader.verbal reads the second token as the subject; hidden subject + object is not one of its frames"}
    if len(core) > 3 or [t["span"]["start"] for t in core] != [t["span"]["start"] for t in tokens[:len(core)]]:
        return {"status": "CORE_SHAPE_OUTSIDE_EXISTING_VERBAL_OWNER", "reason": "not a contiguous V [S] [O] prefix of at most 3 tokens"}
    try:
        rows = ctx.engine.verbal(core, force="ASSERT", positive=True, tense="unspecified",
                                 time=None, place=None, restriction=None)
    except NabtError as error:
        return {"status": "EXISTING_OWNER_ERROR", "code": error.code}
    return {"status": "EXISTING_OWNER_CALLED", "owner": "nabt.discourse_reader._Reader.verbal",
            "core_tokens": [t["surface"] for t in core],
            "analyses": [{"frame": a.get("frame"), "licensed_syntax": a.get("licensed_syntax"),
                          "references_complete": a.get("references_complete"),
                          "obligations": a.get("obligations", [])} for a in rows]}


def _failed_trace(tokens, failures):
    """Each failed addition as an attempt: proved obstacles are NO_FIT, missing evidence is PENDING."""
    proved = {"OVERT_SUBJECT_NEEDS_THIRD_PERSON_VERB", "UNCONSUMED_TOKEN"}
    slot_of = {"active_subject": "SUBJECT", "direct_object": "OBJECT", "preposition_object": "COMPLEMENT"}
    rows = []
    for n, f in enumerate(failures, start=1):
        statuses = set(f.get("assignment_statuses") or [])
        verdict = ("NO_FIT" if f.get("reason") in proved or statuses == {"CASE_SIGN_INCOMPATIBLE"} else "PENDING")
        slot = f.get("slot") or slot_of.get(f.get("role"), "EXT_PP" if f.get("reason") == "UNCONSUMED_TOKEN" else
                           "SUBJECT" if "SUBJECT" in str(f.get("reason")) else "V")
        token = next((t for t in tokens if t["surface"] == f.get("token")), None)
        rows.append({"attempt": n, "element": None if token is None else {"surface": token["surface"], "span": token["span"]},
                     "slot": {"id": slot, "capacity": SLOT_CAPACITY.get(slot)}, "verdict": verdict,
                     "reason": f.get("reason"), "assignment_statuses": sorted(statuses),
                     "open_slots_at_attempt": f.get("open_slots_at_attempt")})
    return rows


def _split(source):
    """Clauses between the start, an Arabic comma, a thumma token and final punctuation."""
    clauses, connectives, current, clues = [], [], [], []
    pending_clue = []
    for segment in _scan(source):
        if segment["kind"] == "spacing":
            continue
        surface = segment["surface"]
        if segment["kind"] == "punctuation" and (surface in CLAUSE_COMMAS or surface in CLAUSE_END):
            pending_clue.append({"kind": "COMMA" if surface in CLAUSE_COMMAS else "END_MARK",
                                 "surface": surface, "span": segment["span"]})
            if current:
                clauses.append(current)
                clues.append(pending_clue)
                current, pending_clue = [], []
            continue
        if segment["kind"] == "written_run" and canonical_marks(surface) in THUMMA:
            pending_clue.append({"kind": "THUMMA", "surface": surface, "span": segment["span"]})
            if current:
                clauses.append(current)
                clues.append(pending_clue)
                current, pending_clue = [], []
            elif clues:
                clues[-1] = clues[-1] + pending_clue
                pending_clue = []
            connectives.append({"surface": surface, "span": segment["span"], "after_clause": len(clauses) - 1})
            continue
        current.append(_token(source, segment))
    if current:
        clauses.append(current)
        clues.append(pending_clue)
    elif clues and pending_clue:
        clues[-1] = clues[-1] + pending_clue
    return clauses, connectives, clues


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
    token_groups, connectives, clues = _split(source)
    clauses = [read_clause(ctx, tokens) for tokens in token_groups]
    for i, clause in enumerate(clauses):
        clause["boundary"] = _boundary(ctx, token_groups, clues, clauses, i)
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
    report["word_level"] = [_word_level(tokens, k) for tokens in token_groups for k in range(len(tokens))]
    report["word_table"] = _word_table(report["word_survey"], clauses)
    report["paragraph"] = {"units": ["clause:%d" % i for i in range(len(clauses))],
                           "relations": [{"connective": r["connective"], "status": r["status"]} for r in relations],
                           "topic_slot": "NOT_INSTALLED", "saturation_status": "NOT_ESTABLISHED",
                           "reason": "no paragraph rules or certificates are installed; nothing is claimed beyond the clause link"}
    report["injected_candidate_readings"] = ctx.injected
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
            if str(analysis.get("pos", "")).startswith("فعل"):
                result, _ = _guarded(candidates.check_verb, token["surface"], analysis,
                                     variant=found[1] if found else None)
            else:
                result, _ = _guarded(candidates.check_noun, token["surface"], analysis)
            checks.append({"status": result["status"], "class": result.get("class"), "candidate": result["candidate"],
                           "conditions": [{"condition": c["condition"], "met": c["met"]} for c in result.get("conditions", [])],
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


def _boundary(ctx, groups, clues, clauses, i):
    """Why clause i stops: the written clue is kept; the element that follows is checked against
    every slot still open (and the extension point) in this clause; the next clause must fill its
    own V slot. If the following element could fit, the boundary is not certified."""
    clue = clues[i] if i < len(clues) else []
    nxt = groups[i + 1][0] if i + 1 < len(groups) else None
    thumma = next((c for c in clue if c["kind"] == "THUMMA"), None)
    clause = clauses[i]
    if clause.get("slot_traces"):
        final = clause["slot_traces"][0]["attempts"][-1]["state_after"]
        open_slots = final["open_slots"] + final["extension_points"]
    else:
        open_slots = sorted({s for v in clause.get("verb_slot", []) for s in v["opens"]})
    checks = []
    for label, element in (("connective", thumma), ("next_word", nxt)):
        if element is None:
            continue
        token = element if "token_id" in element else None
        fits = []
        if "EXT_PP" in open_slots and _preposition(element):
            fits.append("EXT_PP")
        if token is not None:
            for slot, role in (("SUBJECT", "active_subject"), ("OBJECT", "direct_object")):
                if slot in open_slots and _nouns(ctx, token, role)[0]:
                    fits.append(slot)
        elif any(r["kind"] == "noun" for r in ctx.engine.readings(_connective_token(ctx, element))):
            fits.append("NOUN_READING_OF_CONNECTIVE")
        checks.append({"element": label, "surface": element["surface"], "span": element["span"],
                       "open_slots_checked": open_slots, "fits": fits, "verdict": "NO_FIT" if not fits else "FIT_POSSIBLE"})
    nv = clauses[i + 1].get("verb_slot") if i + 1 < len(clauses) else None
    opened = None if nxt is None else ("V_FILLED" if nv else "V_NOT_FILLED")
    certified = all(c["verdict"] == "NO_FIT" for c in checks) and (nxt is None or opened == "V_FILLED")
    return {"clues_kept_from_source": clue, "following_checks": checks, "next_clause_opens": opened,
            "status": ("END_OF_INPUT" if nxt is None else
                       "LOCAL_STOP_CERTIFIED" if certified else "BOUNDARY_NOT_CERTIFIED"),
            "certificate": "CLUE + NO_FIT(following, open slots) + NEXT_V_FILLED" if certified and nxt is not None else None,
            "not_a_saturation_claim": True}


def _connective_token(ctx, element):
    from nabt.discourse_reader import _token as make_token
    return make_token(ctx.engine.source, {"kind": "written_run", "surface": element["surface"], "span": element["span"]})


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
