"""Task-level reuse: answer an incoming task from a verified earlier one when that is safe.

MinHash measures how much wording two tasks share. It cannot tell whether they have the
same answer: a ticket for the same product, error code and platform whose story is about
the system clock instead of the proxy shares half of its shingles with its twin and
needs a different resolution. A verified answer is therefore reused only when a record
passes every test below; otherwise the agent runs.

1. Retrieval. The task's MinHash signature is looked up in an LSH index of the verified
   records, so only records that share a band with it are examined.
2. Validation. The fields that the dataset's INSTRUCTIONS.md lists under "Validation"
   must be equal after normalisation (`Schema.key`). This rejects the near-copies whose
   one changed field changes the answer, whatever their similarity.
3. Similarity. The exact Jaccard similarity of the two shingle sets must reach the
   threshold. The exact value is used because the 128-component estimate has a standard
   error of about 0.04, as wide as the gap the threshold has to sit in; it costs one set
   intersection per record that passed tests 1 and 2.
4. Agreement. All records that pass tests 1-3 must carry the same answer.

The threshold is set from the verified history, never from hidden labels. Where
INSTRUCTIONS.md says equal fields make two records the same item, it starts at 0. Where
it says they are "necessary, not sufficient", it starts at FLOOR. In both cases any two
history records with equal fields and different answers raise it to their similarity
plus MARGIN, because a task that similar to a record can still need another answer.
"""

import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

from minhash import LSHIndex, MinHash, jaccard, shingles

FLOOR = 0.60   # starting threshold when equal fields do not settle identity
MARGIN = 0.05  # distance kept above the most similar known pair with different answers
BANDS, ROWS = 64, 2  # a record at Jaccard 0.2 is retrieved with probability 0.93


@dataclass(frozen=True)
class Schema:
    """How one dataset family's records are compared."""

    key: Callable[[dict], tuple]    # the fields that must be equal for reuse
    text: Callable[[dict], str]     # the wording that MinHash compares
    answer: Callable[[dict], dict]  # the verified answer held by a history record
    key_decides: bool               # True: equal fields are the same item


@dataclass
class Decision:
    """The outcome of one lookup; ``answer`` is None when the agent has to run."""

    answer: dict = None
    source: str = None          # id of the record the answer comes from
    similarity: float = 0.0     # exact Jaccard to that record
    estimate: float = 0.0       # MinHash estimate of the same quantity
    reason: str = ""            # why reuse was accepted or declined
    seconds: float = 0.0        # time the lookup took


def _code(value):
    """E-1042, e1042 and 'E 1042' are one value."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _frame(frame):
    """lattice/net/http.py::fetch and lattice.net.http.fetch are one frame."""
    frame = re.sub(r"\.py::", ".", str(frame).strip().lower())
    return re.sub(r":\d+$", "", frame.replace("/", ".").replace("::", "."))


def _series(version):
    """v3.1.2 and 3.1.4 are both series 3.1."""
    match = re.search(r"\d+\.\d+", str(version))
    return match.group(0) if match else _code(version)


_IDENTIFIER = re.compile(r"\b(?:CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b")
_STATUS = [("approved", r"approv|authori[sz]"), ("rejected", r"reject|declin"),
           ("request", r"request|pending"), ("resolved", r"resolv|closed"),
           ("open", r"ongoing|under investigation"), ("final", r"effective|in force"),
           ("draft", r"draft|for comment")]


def _memo_key(record):
    """The memo's identifier and its status class (first status stem found)."""
    found = _IDENTIFIER.search(record["title"].upper())
    body = record["body"].lower()
    status = next((name for name, stems in _STATUS if re.search(stems, body)), "")
    return (found.group(0) if found else "", status)


def _author(name):
    """'Priya Nair', 'Nair, P.' and 'P. Nair' are one (surname, initial)."""
    name = str(name).strip()
    if "," in name:
        surname, given = [part.strip() for part in name.split(",", 1)]
    else:
        surname, given = (name.split()[-1:] or [""])[0], " ".join(name.split()[:-1])
    return "%s %s" % (_code(surname), _code(given)[:1])


def _doi(doi):
    doi = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", str(doi or "").strip().lower())
    return re.sub(r"^doi:\s*", "", doi).rstrip(". ")


def _citation_key(record):
    """The five graded values: DOI, title, authors, venue and year."""
    cited = record["citation"]
    return (_doi(cited.get("doi")), " ".join(re.findall(r"[a-z0-9]+", cited["title"].lower())),
            tuple(_author(a) for a in cited["authors"]), _code(cited["venue"]), str(cited["year"]))


def _fields(*names):
    return lambda record: tuple(_code(record[name]) for name in names)


def _prose(*names):
    return lambda record: "\n".join(str(record[name]) for name in names)


def _answer(*names):
    return lambda record: {name: record[name] for name in names}


SCHEMAS = {
    "tickets": Schema(_fields("product", "error_code", "platform"), _prose("subject", "body"),
                      _answer("resolution_id"), key_decides=False),
    "bugs": Schema(lambda r: (_code(r["exception"].split(".")[-1]), _frame(r["top_frame"]),
                              _series(r["version"])),
                   _prose("title", "body", "stacktrace"),
                   _answer("component", "root_cause"), key_decides=False),
    "docs": Schema(_memo_key, _prose("title", "body"),
                   lambda r: {"category": r["category"], "duplicate_of": r["hid"]},
                   key_decides=True),
    # The citation style changes most of the raw string, so MinHash compares the
    # normalised graded values instead; they are equal for the same citation.
    "citations": Schema(_citation_key, lambda r: " ".join(map(str, _citation_key(r))),
                        lambda r: r["verdict"], key_decides=True),
    "corpus": Schema(_fields("scenario", "kind", "target"), _prose("subject", "body"),
                     lambda r: r["answer"], key_decides=True),
}


def schema_for(record):
    """Pick the schema from the fields a record has, so renamed datasets still work."""
    for field, name in (("error_code", "tickets"), ("top_frame", "bugs"),
                        ("citation", "citations"), ("scenario", "corpus")):
        if field in record:
            return SCHEMAS[name]
    return SCHEMAS["docs"]


def _same(answer_a, answer_b):
    """Equal on the keys both answers have, ignoring case and punctuation (an agent's
    verified answer may carry extra keys or write r-07 for R-07)."""
    shared = set(answer_a) & set(answer_b)
    return bool(shared) and all(
        _code(json.dumps(answer_a[key], sort_keys=True)) == _code(json.dumps(answer_b[key], sort_keys=True))
        for key in shared)


class ReusePolicy:
    """An index of verified records and the rule for reusing their answers.

    Three switches exist for the experiments: ``threshold`` fixes the similarity
    threshold instead of deriving it from the history, ``validate=False`` drops
    test 2, and ``exact=False`` compares the MinHash estimate with the threshold.
    """

    def __init__(self, history, threshold=None, validate=True, exact=True):
        self.schema = schema_for(history[0])
        self.validate, self.exact = validate, exact
        self.minhash = MinHash()
        self.index = LSHIndex(BANDS, ROWS)
        self.entries = {}  # record id -> (key, shingle set, answer)
        for record in history:
            self.add(record, self.schema.answer(record), record["hid"])
        self.threshold = self._calibrate() if threshold is None else threshold

    def _calibrate(self):
        """Start from the schema's floor and clear every known unsafe pair."""
        threshold = 0.0 if self.schema.key_decides else FLOOR
        by_key = defaultdict(list)
        for key, shingle_set, answer in self.entries.values():
            for other_set, other_answer in by_key[key]:
                if not _same(answer, other_answer):
                    threshold = max(threshold, jaccard(shingle_set, other_set) + MARGIN)
            by_key[key].append((shingle_set, answer))
        return threshold

    def add(self, record, answer, record_id):
        """Index a record. Call this only for answers that passed verification."""
        shingle_set = shingles(self.schema.text(record))
        self.entries[record_id] = (self.schema.key(record), shingle_set, answer)
        self.index.add(record_id, self.minhash.signature(shingle_set))

    def lookup(self, task):
        """Return the Decision for ``task``: a reused answer, or the reason there is none."""
        started = time.perf_counter()
        decision = self._decide(task)
        decision.seconds = time.perf_counter() - started
        return decision

    def _decide(self, task):
        key, shingle_set = self.schema.key(task), shingles(self.schema.text(task))
        candidates = self.index.query(self.minhash.signature(shingle_set))
        if not candidates:
            return Decision(reason="no similar record")
        passed, closest = [], None  # closest: the most similar record that was refused
        for estimate, record_id in candidates:
            entry_key, entry_set, answer = self.entries[record_id]
            similarity = jaccard(shingle_set, entry_set)
            if self.validate and entry_key != key:
                refusal = "fields differ"
            elif (similarity if self.exact else estimate) < self.threshold:
                refusal = "below threshold %.2f" % self.threshold
            else:
                passed.append((similarity, record_id, estimate, answer))
                continue
            if closest is None or similarity > closest.similarity:
                closest = Decision(None, record_id, similarity, estimate, refusal)
        if not passed:
            return closest
        similarity, record_id, estimate, answer = max(passed, key=lambda match: match[:2])
        if not all(_same(answer, other[3]) for other in passed):
            return Decision(None, record_id, similarity, estimate, "matches disagree")
        return Decision(answer, record_id, similarity, estimate, "reused")
