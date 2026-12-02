"""A declared projection of the pinned QAC bytes that removes the recitation maddah sign.

QAC writes the recited prolongation before hamza with Buckwalter '^' (U+0653), e.g. maA^'u; ordinary
script omits it, and the frozen lookup profile drops such forms. Frozen runtime files are not changed:
the original pinned bytes are loaded and verified by tools.attested_lexical_loader, every '^' byte is
removed, and the result is learned by the unchanged nabt.corpus_evidence under its own source id.
Supports in readings point into the projected bytes; the report gives both identities and the count,
so the projection replays from the pinned source.
"""
from functools import lru_cache
from hashlib import sha256

from nabt.corpus_evidence import learn_qac_lexicon

PROJECTION_ID = "qac.remove-recitation-maddah-buckwalter-caret.v1"
SOURCE_ID = "qac_attested_source_v1_maddah_projection"


@lru_cache(maxsize=1)
def load():
    from tools.attested_lexical_loader import LoadedLexicon, load_attested_lexicon
    base = load_attested_lexicon()
    raw = base.model.raw
    projected = raw.replace(b"^", b"")
    model = learn_qac_lexicon(projected, source_id=SOURCE_ID)
    report = dict(base.report)
    report["frozen_profile_summary"] = base.report["model_summary"]
    report["model_summary"] = model.summary()
    report["projection"] = {"projection_id": PROJECTION_ID, "source_id": SOURCE_ID,
                            "original_sha256": base.report["source"]["sha256"],
                            "decoded_original_sha256": sha256(raw).hexdigest(),
                            "projected_sha256": sha256(projected).hexdigest(),
                            "removed_bytes": raw.count(b"^"), "rule": "remove every Buckwalter '^' byte",
                            "frozen_lookup_profile_unchanged": True}
    return LoadedLexicon(model, report)
