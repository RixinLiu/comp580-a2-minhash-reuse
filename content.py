"""Content-level reuse: fold a tool output that repeats one the agent has already seen.

Within one agent run many tool outputs are near-copies: nine host snapshots from one
image, one configuration file per environment, ten revisions of a policy. Each output
is compared with the outputs already returned in full during the same run:

1. MinHash, with numbers masked, finds the earlier outputs that share most of their
   three-word shingles with the new one (an LSH lookup, no pairwise scan).
2. An exact line diff against the best of them gives the lines that differ. The diff is
   never masked: a changed number, identifier or setting is a changed line and is
   returned verbatim, and so is a line that exists on one side only.
3. The folded form (a `[reuse]` header naming the earlier output, then the diff) is
   returned only if it is at most MAX_RATIO of the original length. Otherwise the agent
   gets the original output, unchanged.

Only outputs that were returned in full serve as the base of a later fold, so the
agent never has to resolve a fold against another fold.
"""

import dataclasses
import difflib
import time

from minhash import LSHIndex, MinHash, shingles

SIMILARITY = 0.5   # estimated Jaccard an earlier output needs before a diff is tried
MAX_RATIO = 0.8    # a fold must be at most this fraction of the original's characters
MIN_CHARS = 400    # shorter outputs are returned as they are
BANDS, ROWS = 32, 4
TRIED = 3          # how many of the most similar earlier outputs are diffed


def _span(start, stop):
    """A unified-diff line range: ``12`` for one line, ``12,3`` for three, ``11,0`` for none."""
    count = stop - start
    if count == 1:
        return str(start + 1)
    return "%d,%d" % (start + 1 if count else start, count)


def _heading(lines, at):
    """The closest line above ``at`` that is indented less: the block a change sits in."""
    if not 0 <= at < len(lines):
        return ""
    indent = len(lines[at]) - len(lines[at].lstrip())
    for line in reversed(lines[:at]):
        if line.strip() and len(line) - len(line.lstrip()) < indent:
            return line.strip()
    return ""


def diff_against(base, new):
    """Unified-diff hunks, without context lines, that turn ``base`` into ``new``."""
    hunks = []
    matcher = difflib.SequenceMatcher(None, base, new, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        heading = _heading(new, j1) if j2 > j1 else _heading(base, i1)
        hunks.append(("@@ -%s +%s @@ %s" % (_span(i1, i2), _span(j1, j2), heading)).rstrip())
        hunks.extend("-" + line for line in base[i1:i2])
        hunks.extend("+" + line for line in new[j1:j2])
    return hunks


class ContentReuse:
    """The outputs one agent run has seen in full, and the rule for folding later ones."""

    def __init__(self):
        self.minhash = MinHash()
        self.index = LSHIndex(BANDS, ROWS)
        self.shown = {}  # label -> lines of an output that was returned in full
        self.stats = {"outputs": 0, "folded": 0, "chars_in": 0, "chars_out": 0, "seconds": 0.0}

    def fold(self, label, text, numbered=False):
        """Return ``text``, or a shorter exact description of it against an earlier output.

        ``numbered`` says the lines carry read_file's ``N<TAB>`` prefix, which is
        dropped before comparing so that an inserted line does not change every
        line after it.
        """
        started = time.perf_counter()
        result = self._fold(label, text, numbered)
        self.stats["outputs"] += 1
        self.stats["folded"] += result is not text
        self.stats["chars_in"] += len(text)
        self.stats["chars_out"] += len(result)
        self.stats["seconds"] += time.perf_counter() - started
        return result

    def _fold(self, label, text, numbered):
        if len(text) < MIN_CHARS:
            return text
        lines = text.split("\n")
        if numbered:
            lines = [line.split("\t", 1)[-1] for line in lines]
        signature = self.minhash.signature(shingles("\n".join(lines), mask_numbers=True))
        best = None
        for _, base_label in self.index.query(signature, SIMILARITY)[:TRIED]:
            hunks = diff_against(self.shown[base_label], lines)
            if hunks:
                header = ("[reuse] %s: %d lines, the same as `%s` above except for these hunks "
                          "(- only in the earlier output, + only in this one); unlisted lines "
                          "are unchanged." % (label, len(lines), base_label))
            else:
                header = "[reuse] %s: %d lines, identical to `%s` above." % (
                    label, len(lines), base_label)
            folded = "\n".join([header] + hunks)
            if best is None or len(folded) < len(best):
                best = folded
        if best is not None and len(best) <= MAX_RATIO * len(text):
            return best
        if label not in self.shown:  # returned in full: later outputs can fold against it
            self.shown[label] = lines
            self.index.add(label, signature)
        return text

    def wrap(self, tools):
        """Copies of the read_file, bash and grep tools whose output goes through ``fold``."""
        def folding(tool):
            def run(**args):
                described = " ".join(str(value) for value in args.values())[:80]
                return self.fold("%s %s" % (tool.name, described), str(tool.run(**args)),
                                 numbered=tool.name == "read_file")
            return dataclasses.replace(tool, run=run)
        return [folding(tool) for tool in tools if tool.name in ("read_file", "bash", "grep")]
