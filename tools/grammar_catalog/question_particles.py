"""Question particles over an authored matrix, and a stop analysis for text the fragment cannot read.

Rules (each with a pinned source line in data/question_particles_v1.json, Mughni):
- hal is restricted to affirmative matrices ("ويمتنع هل لم يقم بخلاف الهمزة", 8104-8105).
- The interrogative hamza is written joined to the next word and may enter on a negation
  (191-192, 8104-8105). Its sense over a negation is not fixed by the text: a real question,
  the refuting denial whose force affirms the negated matrix (230-231, 235-237), or taqrir
  (251-252). The reading keeps the whole range and an open obligation; it never chooses.
- A hamza is split off only when the sentence ends with a question mark, carries no vowel
  other than fatha, and the remainder is fully read by the existing owner. No word list.

The stop analysis restates where the authored owner stops (clauses, connectives, tokens outside
the fixed lexical owner, characters outside the script). It licenses nothing.
"""
from functools import lru_cache
from hashlib import sha256
import json
import re
import unicodedata

from .licensed_speech import under_question
from .operations import ROOT, exact_terms

INVENTORY = "tools/grammar_catalog/data/question_particles_v1.json"
INVENTORY_SHA256 = "f4c4cfd8b282e05c6c950fea93a264191d07f33aff6a0f8603bfbcd11d94fe35"
HAMZA = "أ"           # alif with hamza above
FATHA = "َ"
QUESTION_MARKS = ("؟", "?")
ALLOWED = {"hal": ("plain", "past"), "hamza": ("plain", "past", "negation")}
CONNECTIVES = {"ثُمَّ": "thumma_sequence", "ثم": "thumma_sequence"}
CLAUSE_PUNCTUATION = "،,"   # Arabic and Latin comma
END_PUNCTUATION = ".!؟?۔"
SENSES = (("REAL_QUESTION", "hamza_polar_or_conceptual"),
          ("REFUTING_DENIAL", "hamza_ibtali_denial"),
          ("TAQRIR", "hamza_taqrir"))
SENSE_OBLIGATION = "HAMZA_QUESTION_SENSE_NOT_DETERMINED_FROM_TEXT"


@lru_cache(maxsize=1)
def inventory():
    raw = (ROOT / INVENTORY).read_bytes()
    if sha256(raw).hexdigest() != INVENTORY_SHA256:
        raise ValueError("Question particle inventory differs")
    return json.loads(raw)


def hamza_question(text):
    """(body, byte offset, cue span) for a sentence-initial joined interrogative hamza, else None."""
    stripped = text.rstrip()
    if not stripped.endswith(QUESTION_MARKS) or not text.startswith(HAMZA):
        return None
    i = 1
    if text[i:i + 1] == FATHA:
        i += 1
    following = text[i:i + 1]
    # The hamza is a separate word only if a letter follows directly; any other mark on it
    # (damma, kasra, sukun, shadda) makes it part of a word, not the particle.
    if not following or unicodedata.category(following) != "Lo":
        return None
    body = stripped[i:-1].rstrip()
    if not body or any(c in END_PUNCTUATION for c in body):
        return None
    return body, len(text[:i].encode()), [0, len(text[:i].encode())]


def candidates(text):
    """Every question-particle segmentation the rules allow, plus the unsegmented text."""
    found = []
    hal = under_question(text)
    if hal:
        found.append({"particle": "hal", "body": hal[0], "offset": hal[1], "cue_span": hal[2]})
    hamza = hamza_question(text)
    if hamza:
        found.append({"particle": "hamza", "body": hamza[0], "offset": hamza[1], "cue_span": hamza[2]})
    if not hal:
        found.append({"particle": None, "body": text, "offset": 0, "cue_span": None})
    return found


def witnesses(names):
    from .source_evidence_view import pinned_excerpts
    return pinned_excerpts(inventory(), list(names))


def excluded(particle, frame):
    """A rule-level exclusion with its witness, or None."""
    if frame in ALLOWED.get(particle, ()):
        return None
    if particle == "hal" and frame == "negation":
        return {"code": "HAL_RESTRICTED_TO_AFFIRMATIVE", "witnesses": witnesses(["hal_affirmative_only"])}
    return {"code": "FRAME_NOT_DECLARED_UNDER_PARTICLE", "particle": particle, "frame": frame}


def sense_range(particle, frame):
    """The attested senses of the particle over this frame; the text does not select one."""
    if particle != "hamza":
        return None
    names = [w for _, w in SENSES] + (["hamza_enters_negation", "hamza_on_negation_affirms"] if frame == "negation" else [])
    return {"senses": [s for s, _ in SENSES], "selected": None, "obligation": SENSE_OBLIGATION,
            "affirming_reading_if_refuting": frame == "negation",
            "witnesses": witnesses(["hamza_origin_of_question"] + names)}


def _fixed_lexicon(awamil):
    """Every word the authored owner can match, in canonical mark order."""
    bank, patterns = awamil.curriculum()
    words = set()
    for values in bank["slots"].values():
        for value in values:
            words.update(t["surface"] for t in exact_terms(value))
    for forms in bank["event_forms"].values():
        words.update(forms)
    for pattern, _ in patterns:
        literal = awamil.FIELDS.sub(lambda m: " " if m[2].startswith("$") else " " + m[2] + " ", pattern.template)
        words.update(t["surface"] for t in exact_terms(literal))
    return {awamil.canonical_marks(w) for w in words}


def stop_analysis(text, awamil):
    """Where the authored owner stops, clause by clause. Restates facts; licenses nothing."""
    unsupported = sorted({c for c in text if not (c.isalnum() or c.isspace() or c in CLAUSE_PUNCTUATION + END_PUNCTUATION
                                                  or unicodedata.category(c).startswith("M"))})
    lexicon = _fixed_lexicon(awamil)
    pieces, connectives, start = [], [], 0
    connectives_by_form = {awamil.canonical_marks(k): v for k, v in CONNECTIVES.items()}
    for term in exact_terms(text) + [None]:
        if term is not None and awamil.canonical_marks(term["surface"]) not in connectives_by_form:
            continue
        end = len(text) if term is None else term["codepoint_span"][0]
        for chunk_start, chunk in _split_commas(text, start, end):
            pieces.append((chunk_start, chunk))
        if term is not None:
            connectives.append({"surface": term["surface"], "utf8_span": term["utf8_span"],
                                "source_relation": "TASHRIK_TARTIB_MUHLA",
                                "witnesses": witnesses([connectives_by_form[awamil.canonical_marks(term["surface"])]]),
                                "applied": False,
                                "reason": "CONNECTED_CLAUSES_NOT_BOTH_READ"})
            start = term["codepoint_span"][1]
    clauses = []
    for begin, chunk in pieces:
        body = chunk.strip().rstrip(END_PUNCTUATION).strip()
        if not body:
            continue
        lead = len(chunk) - len(chunk.lstrip())
        a = len(text[:begin + lead].encode())
        rows, status = awamil.read(body)
        outside = [t["surface"] for t in exact_terms(body) if awamil.canonical_marks(t["surface"]) not in lexicon]
        clauses.append({"text": body, "utf8_span": [a, a + len(body.encode())], "owner_status": status,
                        "owner_readings": len(rows), "tokens_outside_fixed_lexical_owner": outside})
    reasons = []
    if len(clauses) > 1:
        reasons.append("MORE_THAN_ONE_CLAUSE_BUT_PROGRAMS_ARE_ONE_PREDICATION")
    if connectives:
        reasons.append("CONNECTIVE_IDENTIFIED_RELATION_NOT_APPLIED")
    if any(c["tokens_outside_fixed_lexical_owner"] for c in clauses):
        reasons.append("TOKENS_OUTSIDE_FIXED_LEXICAL_OWNER")
    if any(c["owner_status"] != "MATCHED_AUTHORED_READING" for c in clauses):
        reasons.append("CLAUSE_OUTSIDE_AUTHORED_PATTERNS")
    if unsupported:
        reasons.append("CHARACTERS_OUTSIDE_SCRIPT_MARKS_AND_PUNCTUATION")
    return {"schema": "nabt.ifadah-stop-analysis.v1", "authority": "DIAGNOSTIC_ONLY", "reasons": reasons,
            "clauses": clauses, "connectives": connectives, "unsupported_characters": unsupported,
            "orthography": "MARKS_RETAINED_EXACT_BYTES_NO_NORMALIZATION"}


def _split_commas(text, start, end):
    begin = start
    for i in range(start, end):
        if text[i] in CLAUSE_PUNCTUATION:
            yield begin, text[begin:i]
            begin = i + 1
    yield begin, text[begin:end]
