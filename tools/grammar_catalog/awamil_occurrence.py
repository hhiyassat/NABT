"""Source-bound, finite teaching readings over the deposited Jurjani inventory."""
import csv
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import re
import unicodedata

from nabt.inflection import EXPECTED_TABLE_SHA256, sign_candidates
from tools.mantuq_mafhum import load_awamil_inventory
from . import passive_relation
from .operations import ROOT
from .source_evidence_view import pinned_excerpts

LAW = "nabt.awamil-occurrence.v1.1"
DATA = ROOT / "tools/grammar_catalog/data"
SOURCES = (("awamil_occurrences_v1.tsv", "6a4abb7a95bdb5f9165e72862cb4472a126228a042d73c7714b4017cbf654f4b"),
           ("awamil_occurrence_bank_v1.json", "123a535079df8588ab8f54de8ec5ff6123c6dcd487ff124afed39b77d90f1c5c"))
FIELDS = re.compile(r"\{([a-z_]+)=([^{}]+)\}")
GROUP_WITNESS = ("jarr", "inna", "negative_predicate", "vocative", "subjunctive", "jussive",
                 "conditional", "measure", "verb_name", "kana", "near", "praise", "mental")
SPECIAL = {83:"habbadha", **dict.fromkeys((15,16,17), "exception_jarr"), 26:"with", 27:"except", 37:"conditional",
           92:"governed", 93:"active_participle", 94:"passive_participle", 95:"attribute",
           96:"source", 97:"possession", 98:"measure", 99:"predication", 100:"indicative"}
AR = dict(actor="الفاعل في هذا الوجه", patient="المتعلّق به الفعل", subject="المسند إليه أو المعمول الأول",
          predicate="المحمول أو الفعل", condition="فعل الشرط", consequence="الجواب", place="المكان",
          time="الزمن", recipient="المنتفع", goal="الغاية", origin="المبدأ", topic="الموضوع",
          standard="المشبَّه به", instrument="الآلة", measure="التمييز", excluded="المستثنى",
          companion="المصاحَب", addressee="المنادى", designated="المخصوص", oath="المقسم به",
          possessor="المضاف إليه", dependent="المعمول", participant="المجرور", purpose="الغاية المقصودة",
          first="الطرف الأول", second="الطرف الثاني", holder="حامل الصفة", cue="أداة النفي", g="العامل الملفوظ")


@dataclass(frozen=True)
class Pattern:
    factor: int
    relation: str
    gloss: str
    template: str
    sense: str = ""
    voice: str = ""
    polarity: str = ""


def event_patterns(bank):
    for sense, forms in bank["event_forms"].items():
        for i, form in enumerate(forms):
            negative, passive = i >= 2, i % 2 == 1
            polarity = "deny" if negative else "assert"
            voice = "passive" if passive else "active"
            parts = ["{cue=لَمْ}"] if negative else []
            parts.append("{g=" + form + "}")
            if not passive:
                parts.append("{actor=$person_u}")
            parts.append("{patient=$" + sense + ("_u}" if passive else "_a}"))
            orders = [parts]
            if not passive:
                orders.append(parts[:-2] + [parts[-1], parts[-2]])
            for order in orders:
                yield Pattern(38 if negative else 92, "event_" + voice + "_" + polarity,
                              "نفي الحدث" if negative else "إخبار بالحدث", " ".join(order), sense, voice, polarity)


@lru_cache(maxsize=1)
def _compile(tsv, raw):
    bank = json.loads(raw)
    patterns = [Pattern(int(r["factor"]), r["relation"], r["reading"], r["pattern"])
                for r in csv.DictReader(tsv.decode().splitlines(), delimiter="\t")]
    if [p.factor for p in patterns] != list(range(1,101)):
        raise ValueError("Incomplete occurrence curriculum")
    for sense, stems in bank["event_patient_stems"].items():
        for suffix,mark in (("_a","َ"),("_u","ُ")):
            bank["slots"][sense+suffix] = [s+mark for s in stems]
    patterns.extend(event_patterns(bank))
    return bank, tuple((p, _regex(p, bank)) for p in patterns)


def _regex(p, bank, normal=lambda s: s):
    chunks, end = [], 0
    for m in FIELDS.finditer(p.template):
        role, expression = m.groups()
        if role not in AR:
            raise ValueError("Unknown role: " + role)
        choices = bank["slots"][expression[1:]] if expression.startswith("$") else [expression]
        chunks.extend((re.escape(normal(p.template[end:m.start()])),
                       "(?P<"+role+">"+"|".join(re.escape(normal(c)) for c in choices)+")"))
        end = m.end()
    chunks.append(re.escape(normal(p.template[end:])))
    return re.compile("".join(chunks))


def _is_mark(ch):
    return unicodedata.category(ch).startswith("M")


def canonical_marks(text):
    """Unicode canonical ordering of each run of combining marks, without composition.

    Shadda+fatha and fatha+shadda on one letter are canonically equivalent spellings; the bank
    writes shadda first, keyboards and NFC write the vowel first. Only marks move, and only
    within their own letter, so length and every codepoint/byte position are preserved.
    """
    out, run = [], []
    for ch in text:
        if unicodedata.combining(ch):
            run.append(ch)
            continue
        out.extend(sorted(run, key=unicodedata.combining)); run = []
        out.append(ch)
    out.extend(sorted(run, key=unicodedata.combining))
    return "".join(out)


_CANONICAL = {}


def canonical_curriculum():
    """The same patterns, compiled over canonically ordered marks (for read() only)."""
    bank, patterns = curriculum()
    if id(patterns) not in _CANONICAL:
        _CANONICAL.clear()
        _CANONICAL[id(patterns)] = tuple((p, _regex(p, bank, canonical_marks)) for p, _ in patterns)
    return bank, _CANONICAL[id(patterns)]


def curriculum():
    data = []
    for name, expected in SOURCES:
        raw = (DATA/name).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError("Occurrence curriculum identity differs: " + name)
        data.append(raw)
    return _compile(*data)


def primary_span(p, bindings):
    """Principal governed participant for scoring; the full graph keeps every role."""
    if p.sense:
        return bindings["patient"]["utf8_span"]
    for role in ("condition", "subject"):
        if role in bindings:
            return bindings[role]["utf8_span"]
    return next(v["utf8_span"] for k,v in bindings.items() if k != "g")


def bound_fields(text, match):
    bindings = {}
    for key in match.groupdict():
        a,b = match.span(key)
        # The surface is the written text itself, not its canonically reordered match form.
        bindings[key] = {"surface":text[a:b], "utf8_span":[len(text[:a].encode()),len(text[:b].encode())]}
    return bindings


def case_signs(p, bindings):
    """The paradigm supplies a class premise; the actual mark has its own span."""
    results = []
    # Fixed lexical forms are also witnessed. A possessive suffix follows the
    # adjective subject’s case mark; the pronoun in حبذا has local case only.
    fixed = {"رَبِّ":("i",0), "اللَّهِ":("i",0), "صَاحِبَ":("a",0),
             "يَجْتَهِدْ":("j",8), "تَفْعَلْ":("j",8), "الرَّجُلُ":("u",0), "خُلُقُهُ":("u",0)}
    endings = {"u":(1,"ٌُ"), "a":(0,"ًَ"), "i":(2,"ٍِ"), "j":(3,"ْ")}
    for match in FIELDS.finditer(p.template):
        role,val = match.groups()
        if role == "subject" and val == "ذَا":
            results.append({"role":role,"local_case":"raf","observed":None,"utf8_span":None,
                            "mode":"BUILT_DEMONSTRATIVE_IN_SUBJECT_POSITION"})
            continue
        if val in fixed:
            suffix,cls = fixed[val]
        elif val == "$cond" or (p.sense and p.polarity == "deny" and role == "g"):
            suffix,cls = "j",8
        elif val.startswith("$") and val[-2:-1]=="_" and val[-1] in endings:
            suffix = val[-1]
            cls = 8 if val.startswith(("$first_","$third_")) else 0
        else:
            continue
        case,marks = endings[suffix]
        bound = bindings[role]
        word = bound["surface"].split()[0]
        pos = len("خُلُقُ")-1 if val=="خُلُقُهُ" else len(word)-1
        if word.endswith("ا") and "ً" in _cluster_marks(word, len(word)-2):
            pos = len(word)-2
        pos = _case_mark(word, pos, marks)
        if word[pos] not in marks:
            raise ValueError("Case witness disagrees with the authored slot")
        begin = bound["utf8_span"][0] + len(word[:pos].encode())
        rows = sign_candidates([cls], cases=[case])
        if len(rows)!=1:
            raise ValueError("Expected one conditional sign in this paradigm")
        results.append({"role":role,"observed":word[pos],"utf8_span":[begin,begin+len(word[pos].encode())],
                        "conditional_sign":rows[0],"class_premise":"AUTHORED_PARADIGM",
                        "sign_table_sha256":EXPECTED_TABLE_SHA256})
    return results


def _cluster_marks(word, i):
    """(start, end) of the marks on the letter whose cluster contains index i."""
    b = i
    while b > 0 and _is_mark(word[b]):
        b -= 1
    e = b + 1
    while e < len(word) and _is_mark(word[e]):
        e += 1
    return word[b+1:e]


def _case_mark(word, i, marks):
    """Index of the case mark among the marks of i's letter, in whatever order they are written."""
    if 0 <= i < len(word) and word[i] in marks:
        return i
    b = i
    while b > 0 and _is_mark(word[b]):
        b -= 1
    for j in range(b + 1, len(word)):
        if not _is_mark(word[j]):
            break
        if word[j] in marks:
            return j
    return i


def edges(factors,bindings,p):
    # Each occurrence is identified in the parent source. An implicit governor
    # has a rule identity but no invented span in the written input.
    result=[]
    frame=f"frame:{p.relation}"
    for f in factors:
        result.append({"from":f["id"],"to":frame,"type":"licenses_teaching_frame",
                       "operator_span":f["occurrence"]["utf8_span"] if f["occurrence"] else None})
    if p.sense and p.polarity=="deny":
        result.append({"from":"jurjani:038","to":"jurjani:092","type":"negates_event_in_text",
                       "depends_on":["cue","g"]})
    for role,occ in bindings.items():
        if role in ("g","cue"):
            continue
        result.append({"from":frame,"to":occ["utf8_span"],"type":role,"depends_on":[role],
                       "interpretation_scope":"within_authored_face"})
    return result


def read(text, passive_cards=()):
    """Full source match before source claims. Weights cannot select or delete a reading."""
    if len(text.encode()) > 1024:
        return [], "OUTSIDE_BUDGET"
    bank, patterns = canonical_curriculum()
    canonical = canonical_marks(text)
    matched = [(p,m) for p,regex in patterns if (m:=regex.fullmatch(canonical))]
    if not matched:
        return [], "OUTSIDE_AUTHORED_PATTERNS"
    inv = load_awamil_inventory()
    source = sha256(text.encode()).hexdigest()
    results = []
    for p,m in matched:
        bindings = bound_fields(text,m)
        factors = [38,92] if p.sense and p.polarity == "deny" else [p.factor]
        anchors = []
        keys = set()
        for fid in factors:
            row = inv["rows"][fid-1]
            keys.add(SPECIAL[fid] if fid in SPECIAL else GROUP_WITNESS[row["group"]-1])
            anchor = bindings.get("cue" if fid == 38 and p.sense else "g")
            anchors.append({"id":f"jurjani:{fid:03}", "label":row["name"], "scan_page":row["page"],
                            "inventory_row":fid, "occurrence":anchor, "family":row["family"]})
        witnesses = pinned_excerpts(bank,sorted(keys))
        event = None
        if p.sense:
            lexicon = passive_relation._inventory()
            family = next(f for f in lexicon["families"] if f["sense_witness"] == p.sense)
            lexical_witness = pinned_excerpts(lexicon,[p.sense])[p.sense]
            if p.voice == "passive":
                eligible = [c["evidence"] for c in passive_cards if c.get("scope") == "source_event_relation"]
                eligible = [e for e in eligible if e["source_sha256"] == source and e["patient_span"] == bindings["patient"]["utf8_span"]
                            and e["verb_span"] == bindings["g"]["utf8_span"] and e["cue_span"] == (bindings.get("cue") or {}).get("utf8_span")
                            and e["event_sense_id"] == passive_relation.SCHEMA+":"+p.sense
                            and e["relation"] == ("DENY_PASSIVE" if p.polarity=="deny" else "ASSERT_PASSIVE")]
                if not eligible:
                    continue
            event = {"sense":p.sense, "masdar":family["masdar"], "voice":p.voice, "polarity":p.polarity,
                     "patient":bindings["patient"], "patient_key":passive_relation.lookup_key(bindings["patient"]["surface"]),
                     "actor":bindings.get("actor"), "lexical_witness":lexical_witness,
                     "patient_syntax":"passive_subject" if p.voice == "passive" else "direct_object",
                     "cause_established":False}
        results.append({"factor":p.factor, "factors":anchors,"relation":p.relation,"reading_ar":p.gloss,
                        "source_sha256":source,"bindings":bindings,"principal_span":primary_span(p,bindings),
                        "witnesses":witnesses,"event":event,"template":p.template,"inventory_sha256":inv["inventory_sha256"],
                        "rule_version":LAW,"signs":case_signs(p,bindings), "edges":edges(anchors,bindings,p), "rule_inputs":dict(SOURCES),
                        "premise":"AUTHORED_FULL_PATTERN_AND_LEXICAL_FACE",
                        "customary_use_established":False,"world_truth_established":False})
    return results, "MATCHED_AUTHORED_READING" if results else "OWNER_OBLIGATION_OPEN"
