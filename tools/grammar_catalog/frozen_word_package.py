"""arabic-net's frozen WORD_ANALYSIS_QURAN_v2 package, read as data (authority NONE).

Contract: plan/stage_verbal_clause_2026-12-03_slots/02_contract/CONTRACT_v3.md (section 3).
The package keys rows by form_key = sha256(imla'i QAC FORM)[:16]. Its spelling is QAC's, so a
written word is looked up under declared variants only (V0 as written; V1 article alif as hamzat
al-wasl U+0671; V2 shadda before its vowel; V3 both); the matched variant is recorded. A missing
row means "no witness in this package" and nothing else. No arabic-net code is imported.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256

from .operations import ROOT

PACKAGE = "WORD_ANALYSIS_QURAN_v2"
EXPECTED_SHA256 = "3c3af2923adff8da940a496470f371c8717085e9cb9e8a1213bd3b7d219e3124"
DEFAULT_PATH = ROOT / "artifacts/local/external/WORD_ANALYSIS_QURAN_v2/word_analysis.tsv"
PRODUCER = {"repository": "HusseinFrameNet", "frozen_commit": "1797c46", "produced_by": "870d405",
            "path": "06_handoff/WORD_ANALYSIS_QURAN_v2/word_analysis.tsv"}
MAX_BYTES = 32 * 1024 * 1024
SHADDA = "ّ"
VOWELS = set("ًٌٍَُِ")
FIELDS = ("root", "pos", "verb_form", "aspect", "voice", "mizan", "pattern", "function_word", "method")
POS_NAME = {"V": "فعل", "VI": "فعل مضارع", "N": "اسم", "PN": "علم"}


def _shadda_first(text):
    out = list(text)
    for i in range(len(out) - 1):
        if out[i] in VOWELS and out[i + 1] == SHADDA:
            out[i], out[i + 1] = out[i + 1], out[i]
    return "".join(out)


def _wasl(text):
    return ("ٱ" + text[1:]) if text.startswith("ال") else text


VARIANTS = (("V0_AS_WRITTEN", lambda s: s), ("V1_ARTICLE_HAMZAT_WASL", _wasl),
            ("V2_SHADDA_BEFORE_VOWEL", _shadda_first), ("V3_BOTH", lambda s: _shadda_first(_wasl(s))))


@lru_cache(maxsize=2)
def _read(path):
    try:
        raw = path.read_bytes()
    except OSError:
        return {"status": "PACKAGE_ABSENT", "path": str(path)}, None
    if len(raw) > MAX_BYTES:
        return {"status": "PACKAGE_TOO_LARGE", "path": str(path)}, None
    digest = sha256(raw).hexdigest()
    if digest != EXPECTED_SHA256:
        # A changed package is not the frozen one; it is reported and not used.
        return {"status": "PACKAGE_SHA_DIFFERS", "path": str(path), "sha256": digest,
                "expected_sha256": EXPECTED_SHA256}, None
    lines = raw.decode("utf-8").split("\n")
    head = lines[0].split("\t")
    index = defaultdict(list)
    for number, line in enumerate(lines[1:], start=2):
        if not line:
            continue
        row = dict(zip(head, line.split("\t")))
        index[row.get("form_key")].append((number, row))
    shown = path.resolve()
    if shown.is_relative_to(ROOT):
        shown = shown.relative_to(ROOT)
    return {"status": "PACKAGE_LOADED", "package": PACKAGE, "path": str(shown), "sha256": digest,
            "producer": PRODUCER, "authority": "CANDIDATE_ONLY_NOT_A_LICENCE"}, dict(index)


def load(path=None):
    status, index = _read(DEFAULT_PATH if path is None else path)
    return {**status, "_index": index}


def lookup(loaded, surface):
    """Every distinct analysis the package holds for this written word, with row provenance."""
    index = loaded.get("_index")
    if index is None:
        return {"status": loaded.get("status"), "analyses": []}
    tried, hits, matched = {}, [], None
    for name, make in VARIANTS:
        form = make(surface)
        key = sha256(form.encode("utf-8")).hexdigest()[:16]
        rows = index.get(key, [])
        tried[name] = {"form_key": key, "rows": len(rows)}
        if rows and matched is None:
            matched, hits = name, rows
    groups = Counter()
    first = {}
    for number, row in hits:
        k = tuple(row.get(f, "") for f in FIELDS)
        groups[k] += 1
        first.setdefault(k, []).append((number, row.get("location")))
    analyses = []
    for k, count in groups.most_common():
        row = dict(zip(FIELDS, k))
        pos = "حرف معنى" if row["function_word"] else POS_NAME.get(row["pos"], row["pos"] or None)
        analyses.append({
            "source": "ARABIC_NET_FROZEN_PACKAGE", "package_sha256": loaded["sha256"],
            "location": "%s line %d (QAC %s); %d row(s) with this analysis" % (
                PACKAGE, first[k][0][0], first[k][0][1], count),
            "rows": count, "first_rows": [{"tsv_line": n, "qac_location": loc} for n, loc in first[k][:3]],
            "fields_as_given": row,
            "root": row["root"] or None, "pos": pos, "verb_form": row["verb_form"] or None,
            "aspect": row["aspect"] or None, "voice": row["voice"] or None,
            "pattern": (row["pattern"] if row["pos"] != "V" else row["mizan"]) or None,
            "method": row["method"] or None})
    return {"status": "MATCHED" if hits else "NO_ROW_IN_THIS_PACKAGE", "matched_variant": matched,
            "variants_tried": tried, "analyses": analyses}
