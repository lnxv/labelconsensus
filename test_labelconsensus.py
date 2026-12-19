"""Tests for labelconsensus. Run with: python -m unittest test_labelconsensus.py"""

import csv
import json
import math
import os
import tempfile
import unittest

from labelconsensus import (Dataset, annotator_accuracy, benchmark, dawid_skene, entropy,
                            main, majority_vote, review_queue, simulate, spammer_score)


class TestBasics(unittest.TestCase):
    def test_dataset_indexing(self):
        ds = Dataset.from_rows([("a", "x", "cat"), ("a", "y", "dog"), ("b", "x", "cat")])
        self.assertEqual(ds.items, ["a", "b"])
        self.assertEqual(ds.annotators, ["x", "y"])
        self.assertEqual(ds.classes, ["cat", "dog"])
        self.assertEqual(ds.votes[0], [(0, 0), (1, 1)])

    def test_majority_vote_shares(self):
        ds = Dataset.from_rows([("a", "x", "1"), ("a", "y", "1"), ("a", "z", "2")])
        self.assertAlmostEqual(majority_vote(ds)[0][0], 2 / 3)

    def test_unanimous_items_stay_put(self):
        rows = [(f"i{i}", a, "yes") for i in range(20) for a in "abc"]
        rows += [(f"j{i}", a, "no") for i in range(20) for a in "abc"]
        ds = Dataset.from_rows(rows)
        res = dawid_skene(ds)
        self.assertTrue(all(max(p) > 0.99 for p in res.posteriors))

    def test_posteriors_are_distributions(self):
        ds = Dataset.from_rows(simulate(n_items=100, seed=3)[0])
        res = dawid_skene(ds)
        for p in res.posteriors:
            self.assertAlmostEqual(sum(p), 1.0, places=9)
            self.assertTrue(all(0 <= x <= 1 for x in p))
        for m in res.confusion:
            for row in m:
                self.assertAlmostEqual(sum(row), 1.0, places=9)


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows, cls.truth = simulate(n_items=600, seed=7)
        cls.ds = Dataset.from_rows(rows)
        cls.res = dawid_skene(cls.ds)

    def test_beats_majority_vote(self):
        r = benchmark(seed=11, votes_per_item=5)
        self.assertGreater(r["dawid_skene_accuracy"], r["majority_vote_accuracy"])

    def test_spammers_rank_below_experts(self):
        acc = {name: annotator_accuracy(self.res, a) for a, name in enumerate(self.ds.annotators)}
        spam = [v for k, v in acc.items() if k.startswith("spammer")]
        expert = [v for k, v in acc.items() if k.startswith("expert")]
        self.assertLess(max(spam), min(expert))

    def test_spammer_score_separates(self):
        scores = {name: spammer_score(self.res.confusion[a]) for a, name in enumerate(self.ds.annotators)}
        self.assertLess(max(v for k, v in scores.items() if k.startswith("spammer")),
                        min(v for k, v in scores.items() if k.startswith("expert")))

    def test_likelihood_is_finite(self):
        self.assertTrue(math.isfinite(self.res.log_likelihood))

    def test_uncertainty_queue_beats_random(self):
        r = benchmark(seed=5, votes_per_item=5)
        self.assertGreater(r["errors_caught_by_uncertainty_queue"], 2 * r["errors_caught_by_random_review"])


class TestHelpers(unittest.TestCase):
    def test_spammer_score_extremes(self):
        identity = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
        random_rows = [[1 / 3] * 3 for _ in range(3)]
        self.assertAlmostEqual(spammer_score(identity), 1.0)
        self.assertAlmostEqual(spammer_score(random_rows), 0.0)

    def test_entropy(self):
        self.assertAlmostEqual(entropy([1.0, 0.0]), 0.0)
        self.assertAlmostEqual(entropy([0.5, 0.5]), math.log(2))

    def test_review_queue_order(self):
        ds = Dataset.from_rows(simulate(n_items=200, seed=2)[0])
        q = review_queue(dawid_skene(ds), top=20)
        ents = [e for _, e in q]
        self.assertEqual(ents, sorted(ents, reverse=True))

    def test_simulation_is_reproducible(self):
        self.assertEqual(simulate(n_items=50, seed=4), simulate(n_items=50, seed=4))


class TestCLI(unittest.TestCase):
    def test_csv_round_trip(self):
        rows, _ = simulate(n_items=60, seed=9)
        with tempfile.TemporaryDirectory() as d:
            path, out = os.path.join(d, "l.csv"), os.path.join(d, "o.json")
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["item", "annotator", "label"])
                w.writerows(rows)
            main([path, "--json", out, "--review", "3"])
            data = json.load(open(out))
            self.assertEqual(len(data["labels"]), 60)
            self.assertEqual(len(data["review_queue"]), 3)

    def test_missing_columns(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bad.csv")
            with open(path, "w") as f:
                f.write("item,worker,answer\n1,a,x\n")
            with self.assertRaises(SystemExit):
                Dataset.from_csv(path)


if __name__ == "__main__":
    unittest.main()
