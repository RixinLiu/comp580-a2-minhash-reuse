"""MinHash signatures and an LSH index over three-word shingles.

The Jaccard similarity of two sets is J(A, B) = |A & B| / |A | B|. A MinHash signature
keeps, for each of 128 hash functions, the smallest hash value of any element of the
set. Two sets agree on one component with probability J(A, B), so the fraction of equal
components estimates J without comparing the sets themselves.

The LSH index cuts each signature into bands of a few rows and files the item under
every band. Two items become candidates only when one whole band is equal, which
happens with probability 1 - (1 - J^rows)^bands: close to 1 for similar items and
close to 0 for unrelated ones, so a lookup touches a few buckets instead of every item.

Only the standard library is used; hashlib supplies the base hash of a shingle and the
MinHash logic is written out below.
"""

import hashlib
import random
import re
from collections import defaultdict

NUM_HASHES = 128
SHINGLE_WORDS = 3
SEED = 580
PRIME = (1 << 61) - 1  # modulus of the hash family h(x) = (a*x + b) mod PRIME

_WORD = re.compile(r"[a-z0-9]+")
_DIGITS = re.compile(r"\d+")
_HEX_ID = re.compile(r"(?=[a-f]*\d)[0-9a-f]+")


def tokens(text, mask_numbers=False):
    """Lower-case alphanumeric words of ``text``.

    With ``mask_numbers`` every run of digits, and every hex id such as ``3fa9c2``,
    becomes ``0``. Two host snapshots that differ only in their numbers then have
    the same tokens, which is what "near-duplicate content" means; task identity
    keeps the digits, because ``E-1042`` is not ``E-1043``.
    """
    words = _WORD.findall(str(text).lower())
    if mask_numbers:
        words = ["0" if _HEX_ID.fullmatch(w) else _DIGITS.sub("0", w) for w in words]
    return words


def shingles(text, mask_numbers=False, k=SHINGLE_WORDS):
    """The set of ``k``-word shingles of ``text`` (one shingle when it is shorter)."""
    words = tokens(text, mask_numbers)
    if len(words) <= k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a, b):
    """Exact Jaccard similarity of two sets; two empty sets share nothing."""
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _base_hash(shingle):
    """A stable 64-bit integer for one shingle (Python's own hash() is salted)."""
    return int.from_bytes(hashlib.blake2b(shingle.encode(), digest_size=8).digest(), "big")


class MinHash:
    """``num_hashes`` hash functions drawn once from a fixed seed."""

    def __init__(self, num_hashes=NUM_HASHES, seed=SEED):
        rng = random.Random(seed)
        self.params = [(rng.randrange(1, PRIME), rng.randrange(PRIME))
                       for _ in range(num_hashes)]

    def signature(self, shingle_set):
        """One minimum per hash function; ``None`` for an empty set."""
        values = [_base_hash(s) for s in shingle_set]
        if not values:
            return None
        return tuple(min([(a * x + b) % PRIME for x in values]) for a, b in self.params)


def estimate(sig_a, sig_b):
    """Estimated Jaccard similarity: the fraction of components that are equal."""
    if sig_a is None or sig_b is None:
        return 0.0
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


class LSHIndex:
    """Banded LSH over MinHash signatures: ``bands * rows`` components are used."""

    def __init__(self, bands=32, rows=4):
        self.bands, self.rows = bands, rows
        self.buckets = [defaultdict(list) for _ in range(bands)]
        self.signatures = {}

    def _band_keys(self, signature):
        if len(signature) < self.bands * self.rows:
            raise ValueError("signature shorter than bands * rows")
        return [signature[i * self.rows:(i + 1) * self.rows] for i in range(self.bands)]

    def add(self, key, signature):
        """File ``key`` under each band of its signature."""
        if signature is None or key in self.signatures:
            return
        self.signatures[key] = signature
        for bucket, band in zip(self.buckets, self._band_keys(signature)):
            bucket[band].append(key)

    def candidates(self, signature):
        """Keys that share at least one whole band with ``signature``."""
        if signature is None:
            return set()
        found = set()
        for bucket, band in zip(self.buckets, self._band_keys(signature)):
            found.update(bucket.get(band, ()))
        return found

    def query(self, signature, threshold=0.0):
        """``(estimated similarity, key)`` of the candidates at or above ``threshold``,
        most similar first."""
        scored = [(estimate(signature, self.signatures[key]), key)
                  for key in self.candidates(signature)]
        return sorted([pair for pair in scored if pair[0] >= threshold],
                      key=lambda pair: (-pair[0], str(pair[1])))
