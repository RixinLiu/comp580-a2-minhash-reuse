"""Checks that need no model: python -m unittest test_reuse

They cover the three properties the report relies on: the MinHash estimate tracks the
exact Jaccard similarity, a fold can be turned back into the original output line for
line, and the reuse policy refuses a near-copy whose answer differs.
"""

import os
import random
import re
import unittest

import content
from minhash import LSHIndex, MinHash, estimate, jaccard, shingles
from policy import ReusePolicy


def unfold(folded, base_lines):
    """Rebuild the original lines from a fold and the earlier output it refers to."""
    lines, result, cursor = folded.split("\n")[1:], [], 0
    for position, line in enumerate(lines):
        header = re.match(r"@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@", line)
        if header:
            start, count = int(header.group(1)), int(header.group(2) or 1)
            first = start - 1 if count else start  # a pure insertion names the line before it
            result.extend(base_lines[cursor:first])
            cursor = first + count
            for added in lines[position + 1:]:
                if added.startswith("@@"):
                    break
                if added.startswith("+"):
                    result.append(added[1:])
    return result + base_lines[cursor:]


class MinHashTest(unittest.TestCase):
    def test_estimate_tracks_jaccard(self):
        rng, minhash = random.Random(1), MinHash()
        universe = ["w%d" % i for i in range(400)]
        for shared in (40, 100, 160, 190):
            errors = []
            for _ in range(20):
                rng.shuffle(universe)
                a = set(universe[:200])
                b = set(universe[200 - shared:400 - shared])
                errors.append(abs(estimate(minhash.signature(a), minhash.signature(b)) - jaccard(a, b)))
            self.assertLess(sum(errors) / len(errors), 0.06)

    def test_shingles_and_masking(self):
        self.assertEqual(shingles("The quick brown fox"), {"the quick brown", "quick brown fox"})
        self.assertEqual(shingles("port 8443 open", mask_numbers=True),
                         shingles("port 9000 open", mask_numbers=True))
        self.assertNotEqual(shingles("code E-1042 failed"), shingles("code E-1043 failed"))

    def test_lsh_retrieves_similar_items_only(self):
        minhash, index = MinHash(), LSHIndex(bands=32, rows=4)
        base = set(range(300))
        index.add("near", minhash.signature({str(x) for x in base}))
        index.add("far", minhash.signature({str(x) for x in range(1000, 1300)}))
        found = index.query(minhash.signature({str(x) for x in list(base)[:270]}))
        self.assertEqual([key for _, key in found], ["near"])


class ContentTest(unittest.TestCase):
    def test_fold_is_exact(self):
        rng = random.Random(2)
        base = ["key_%d: value %d   # shared comment text" % (i, rng.randrange(1000)) for i in range(80)]
        for trial in range(50):
            new = list(base)
            for _ in range(rng.randrange(1, 6)):
                at = rng.randrange(len(new))
                action = rng.choice(["change", "delete", "insert"])
                if action == "change":
                    new[at] = "key_%d: value %d   # shared comment text" % (at, rng.randrange(10 ** 6))
                elif action == "delete":
                    del new[at]
                else:
                    new.insert(at, "extra_%d: %d" % (trial, rng.randrange(10 ** 6)))
            reuse = content.ContentReuse()
            self.assertEqual(reuse.fold("first", "\n".join(base)), "\n".join(base))
            folded = reuse.fold("second", "\n".join(new))
            self.assertTrue(folded.startswith("[reuse]"))
            self.assertEqual(unfold(folded, base), new)

    def test_folds_of_the_provided_corpora_are_exact(self):
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "vendor", "Assignment2_COMP_580", "assignment2", "datasets")
        if not os.path.isdir(root):
            self.skipTest("datasets submodule not checked out")
        folds = 0
        for dataset in ("hosts", "configs", "code", "revisions"):
            scenarios = os.path.join(root, dataset, "env", "scenarios")
            for scenario in sorted(os.listdir(scenarios))[:6]:
                reuse = content.ContentReuse()
                for folder, _, names in sorted(os.walk(os.path.join(scenarios, scenario))):
                    for name in sorted(names):
                        with open(os.path.join(folder, name), encoding="utf-8") as handle:
                            text = handle.read()
                        folded = reuse.fold(name, text)
                        if folded is not text:
                            base = re.search(r"(?:the same as|identical to) `([^`]+)` above", folded).group(1)
                            self.assertEqual(unfold(folded, reuse.shown[base]), text.split("\n"))
                            folds += 1
        self.assertGreater(folds, 100)

    def test_declines_when_a_fold_would_not_be_shorter(self):
        rng = random.Random(3)
        log = lambda: "\n".join("2026-01-01T00:%02d:%02d req=%06x latency=%dms status=200 GET /api/items"
                                % (i // 60, i % 60, rng.getrandbits(24), rng.randrange(900)) for i in range(120))
        reuse = content.ContentReuse()
        first, second = log(), log()
        reuse.fold("a.log", first)
        self.assertEqual(reuse.fold("b.log", second), second)  # similar up to numbers, no line equal


class PolicyTest(unittest.TestCase):
    STORY = ("Hello support. The app shows an authentication error whenever I log in since last week. "
             "%s Before writing in I tried rebooting the router and reinstalling; same error afterwards. "
             "Please advise, this blocks the whole finance team from closing the month. Regards, Mei Lin")
    PROXY = "It only happens on the office network. IT installed a new web proxy this month."
    CLOCK = "The laptop clock was off by a day after travel. The system time is set manually."

    def ticket(self, ident, cue, platform="android", **extra):
        record = {"product": "SyncVault", "error_code": "E-1100", "platform": platform,
                  "subject": "E-1100: token rejected", "body": self.STORY % cue}
        record.update(extra, **{"hid" if "resolution_id" in extra else "tid": ident})
        return record

    def test_reuses_duplicates_and_refuses_hard_negatives(self):
        policy = ReusePolicy([self.ticket("H-1", self.PROXY, resolution_id="R-07")])
        duplicate = self.ticket("T-1", self.PROXY.replace("this month", "this  MONTH"))
        self.assertEqual(policy.lookup(duplicate).answer, {"resolution_id": "R-07"})
        other_platform = policy.lookup(self.ticket("T-2", self.PROXY, platform="windows"))
        self.assertIsNone(other_platform.answer)
        self.assertEqual(other_platform.reason, "fields differ")
        other_story = policy.lookup(self.ticket("T-3", self.CLOCK))
        self.assertIsNone(other_story.answer)
        self.assertTrue(other_story.reason.startswith("below threshold"))

    def test_history_conflicts_raise_the_threshold(self):
        history = [self.ticket("H-1", self.PROXY, resolution_id="R-07"),
                   self.ticket("H-2", self.CLOCK, resolution_id="R-12")]
        similarity = jaccard(shingles(history[0]["subject"] + "\n" + history[0]["body"]),
                             shingles(history[1]["subject"] + "\n" + history[1]["body"]))
        self.assertAlmostEqual(ReusePolicy(history).threshold, max(0.60, similarity + 0.05))


if __name__ == "__main__":
    unittest.main()
