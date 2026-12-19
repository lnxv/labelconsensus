"""
labelconsensus: find the true label when annotators disagree.

When several people (or models) label the same item, majority vote treats
every vote as equally good. In practice some annotators are careful, some
are rushed, and a few click at random. labelconsensus implements the
Dawid-Skene model: it learns a confusion matrix for every annotator with
expectation-maximization (EM), and uses those matrices to weigh each vote.

It also:
  * scores each annotator (estimated accuracy and a "spammer score"),
  * ranks items by how uncertain their label still is, so QA review time
    goes where it changes the answer,
  * ships a simulator to test all of this against known ground truth.

Usage:
    python labelconsensus.py labels.csv                 # labels + reports
    python labelconsensus.py labels.csv --json out.json
    python labelconsensus.py --simulate                 # benchmark vs majority vote

Input CSV columns: item,annotator,label
Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field

Matrix = list[list[float]]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class Dataset:
    """Labels indexed by integers internally, with names kept for output."""
    items: list[str] = field(default_factory=list)
    annotators: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    # votes[i] = list of (annotator_index, class_index)
    votes: list[list[tuple[int, int]]] = field(default_factory=list)

    @classmethod
    def from_rows(cls, rows) -> "Dataset":
        ds = cls()
        item_ix, ann_ix, cls_ix = {}, {}, {}
        for item, ann, label in rows:
            item, ann, label = str(item), str(ann), str(label)
            if item not in item_ix:
                item_ix[item] = len(ds.items)
                ds.items.append(item)
                ds.votes.append([])
            if ann not in ann_ix:
                ann_ix[ann] = len(ds.annotators)
                ds.annotators.append(ann)
            if label not in cls_ix:
                cls_ix[label] = len(ds.classes)
                ds.classes.append(label)
            ds.votes[item_ix[item]].append((ann_ix[ann], cls_ix[label]))
        return ds

    @classmethod
    def from_csv(cls, path: str) -> "Dataset":
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            missing = {"item", "annotator", "label"} - set(reader.fieldnames or [])
            if missing:
                raise SystemExit(f"CSV is missing columns: {', '.join(sorted(missing))}")
            return cls.from_rows((r["item"], r["annotator"], r["label"]) for r in reader)

    @property
    def n_classes(self) -> int:
        return len(self.classes)


# ---------------------------------------------------------------------------
# Majority vote (baseline)
# ---------------------------------------------------------------------------

def majority_vote(ds: Dataset) -> list[list[float]]:
    """Soft majority vote: the share of votes each class got, per item."""
    out = []
    for votes in ds.votes:
        counts = [0.0] * ds.n_classes
        for _, c in votes:
            counts[c] += 1
        total = sum(counts) or 1.0
        out.append([x / total for x in counts])
    return out


# ---------------------------------------------------------------------------
# Dawid-Skene EM
# ---------------------------------------------------------------------------

@dataclass
class Result:
    posteriors: list[list[float]]   # P(true class | votes) per item
    confusion: list[Matrix]         # per annotator: P(says l | truth k)
    priors: list[float]             # P(truth = k)
    iterations: int
    log_likelihood: float

    def labels(self) -> list[int]:
        return [max(range(len(p)), key=p.__getitem__) for p in self.posteriors]


def dawid_skene(ds: Dataset, max_iter: int = 100, tol: float = 1e-6,
                smoothing: float = 0.01) -> Result:
    """Fit the Dawid-Skene model with EM, starting from majority vote.

    smoothing is a small pseudo-count added to every confusion-matrix cell
    so annotators with few labels don't get probabilities of exactly 0 or 1.
    """
    K, A = ds.n_classes, len(ds.annotators)
    T = majority_vote(ds)  # E-step initialization
    prev_ll = -math.inf
    confusion: list[Matrix] = []
    priors: list[float] = []
    it = 0

    for it in range(1, max_iter + 1):
        # ---- M-step: class priors and confusion matrices from soft labels
        priors = [sum(t[k] for t in T) / len(T) for k in range(K)]
        counts = [[[smoothing] * K for _ in range(K)] for _ in range(A)]
        for t, votes in zip(T, ds.votes):
            for a, l in votes:
                for k in range(K):
                    counts[a][k][l] += t[k]
        confusion = []
        for a in range(A):
            rows = []
            for k in range(K):
                s = sum(counts[a][k])
                rows.append([x / s for x in counts[a][k]])
            confusion.append(rows)

        # ---- E-step: posterior over the true class for each item (log space)
        T, ll = [], 0.0
        for votes in ds.votes:
            logp = [math.log(max(priors[k], 1e-12)) for k in range(K)]
            for a, l in votes:
                for k in range(K):
                    logp[k] += math.log(confusion[a][k][l])
            m = max(logp)
            z = sum(math.exp(x - m) for x in logp)
            ll += m + math.log(z)
            T.append([math.exp(x - m) / z for x in logp])

        if abs(ll - prev_ll) < tol * max(1.0, abs(ll)):
            prev_ll = ll
            break
        prev_ll = ll

    return Result(T, confusion, priors, it, prev_ll)


# ---------------------------------------------------------------------------
# Annotator and item reports
# ---------------------------------------------------------------------------

def annotator_accuracy(res: Result, a: int) -> float:
    """Estimated probability annotator a gives the right label."""
    return sum(res.priors[k] * res.confusion[a][k][k] for k in range(len(res.priors)))


def spammer_score(confusion: Matrix) -> float:
    """How far an annotator is from a 'spammer' (0 = pure spammer, 1 = perfect).

    A spammer's answer doesn't depend on the truth, so every row of their
    confusion matrix is the same. Following Raykar & Yu (2012), measure the
    distance from the closest such rank-one matrix: compare each row with
    the average row.
    """
    K = len(confusion)
    if K < 2:
        return 0.0
    mean = [sum(confusion[k][l] for k in range(K)) / K for l in range(K)]
    dist = sum((confusion[k][l] - mean[l]) ** 2 for k in range(K) for l in range(K))
    # A perfect annotator (identity matrix) has distance (K - 1); normalize by that.
    return min(1.0, math.sqrt(dist / (K - 1)))


def entropy(p: list[float]) -> float:
    return -sum(x * math.log(x) for x in p if x > 0)


def review_queue(res: Result, top: int = 10) -> list[tuple[int, float]]:
    """Items whose label is least certain, highest entropy first."""
    scored = [(i, entropy(p)) for i, p in enumerate(res.posteriors)]
    scored.sort(key=lambda x: -x[1])
    return scored[:top]


def annotator_report(ds: Dataset, res: Result) -> list[dict]:
    n_labels = Counter(a for votes in ds.votes for a, _ in votes)
    rows = []
    for a, name in enumerate(ds.annotators):
        rows.append({
            "annotator": name,
            "labels": n_labels[a],
            "est_accuracy": round(annotator_accuracy(res, a), 3),
            "spammer_score": round(spammer_score(res.confusion[a]), 3),
        })
    rows.sort(key=lambda r: r["est_accuracy"])
    return rows


# ---------------------------------------------------------------------------
# Simulation: test against known ground truth
# ---------------------------------------------------------------------------

def simulate(n_items: int = 1000, n_classes: int = 4, votes_per_item: int = 5,
             annotator_mix: dict | None = None, seed: int = 0):
    """Make a labeled dataset with planted annotator types.

    annotator_mix maps a type to a count. Types:
      expert  - right 90% of the time
      average - right 70% of the time
      sloppy  - right 50% of the time
      spammer - answers at random
      biased  - always says class 0 when unsure (right 60%, else class 0)
    """
    rng = random.Random(seed)
    mix = annotator_mix or {"expert": 3, "average": 6, "sloppy": 4, "spammer": 3, "biased": 2}
    kinds = [k for k, n in mix.items() for _ in range(n)]
    accuracy = {"expert": 0.9, "average": 0.7, "sloppy": 0.5, "biased": 0.6}

    truth = [rng.randrange(n_classes) for _ in range(n_items)]
    rows = []
    for i, t in enumerate(truth):
        for a in rng.sample(range(len(kinds)), votes_per_item):
            kind = kinds[a]
            if kind == "spammer":
                label = rng.randrange(n_classes)
            elif rng.random() < accuracy[kind]:
                label = t
            elif kind == "biased":
                label = 0
            else:
                label = rng.choice([c for c in range(n_classes) if c != t])
            rows.append((f"item{i}", f"{kind}{a}", f"class{label}"))
    return rows, {f"item{i}": f"class{t}" for i, t in enumerate(truth)}


def accuracy_vs_truth(ds: Dataset, soft: list[list[float]], truth: dict) -> float:
    right = 0
    for i, p in enumerate(soft):
        best = max(range(len(p)), key=lambda k: (p[k], -k))
        right += ds.classes[best] == truth[ds.items[i]]
    return right / len(soft)


def benchmark(seed: int = 0, votes_per_item: int = 5) -> dict:
    rows, truth = simulate(seed=seed, votes_per_item=votes_per_item)
    ds = Dataset.from_rows(rows)
    res = dawid_skene(ds)
    mv_acc = accuracy_vs_truth(ds, majority_vote(ds), truth)
    ds_acc = accuracy_vs_truth(ds, res.posteriors, truth)

    # Does reviewing the most uncertain items help more than random review?
    budget = len(ds.items) // 10
    labels = res.labels()
    wrong = {i for i, l in enumerate(labels) if ds.classes[l] != truth[ds.items[i]]}
    queue = {i for i, _ in review_queue(res, top=budget)}
    rng = random.Random(seed)
    random_pick = set(rng.sample(range(len(ds.items)), budget))
    return {
        "items": len(ds.items),
        "annotators": len(ds.annotators),
        "votes_per_item": votes_per_item,
        "majority_vote_accuracy": round(mv_acc, 4),
        "dawid_skene_accuracy": round(ds_acc, 4),
        "errors_removed_pct": round(100 * (1 - (1 - ds_acc) / (1 - mv_acc)), 1) if mv_acc < 1 else 0.0,
        "review_budget": budget,
        "errors_caught_by_uncertainty_queue": len(wrong & queue),
        "errors_caught_by_random_review": len(wrong & random_pick),
        "total_remaining_errors": len(wrong),
        "em_iterations": res.iterations,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_table(rows: list[dict]) -> None:
    if not rows:
        return
    cols = list(rows[0])
    widths = [max(len(str(c)), *(len(str(r[c])) for r in rows)) for c in cols]
    print("  ".join(str(c).ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(str(r[c]).ljust(w) for c, w in zip(cols, widths)))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Dawid-Skene label aggregation with annotator QA.")
    p.add_argument("csv", nargs="?", help="CSV with columns item,annotator,label")
    p.add_argument("--json", help="write results to this JSON file")
    p.add_argument("--review", type=int, default=10, help="how many uncertain items to list")
    p.add_argument("--simulate", action="store_true", help="run the benchmark on simulated data")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    if args.simulate:
        for vpi in (3, 5, 7):
            print(json.dumps(benchmark(seed=args.seed, votes_per_item=vpi), indent=2))
        return
    if not args.csv:
        p.error("give a CSV file or --simulate")

    ds = Dataset.from_csv(args.csv)
    res = dawid_skene(ds)
    labels = res.labels()
    mv = majority_vote(ds)
    changed = sum(
        1 for i, l in enumerate(labels)
        if max(range(ds.n_classes), key=lambda k: (mv[i][k], -k)) != l
    )
    print(f"{len(ds.items)} items, {len(ds.annotators)} annotators, {ds.n_classes} classes; "
          f"EM converged in {res.iterations} iterations.")
    print(f"Dawid-Skene changed {changed} labels compared with majority vote.\n")
    print("Annotators (least reliable first):")
    report = annotator_report(ds, res)
    print_table(report)
    print("\nMost uncertain items (send these to review):")
    queue = [{"item": ds.items[i], "label": ds.classes[labels[i]],
              "confidence": round(max(res.posteriors[i]), 3)} for i, _ in review_queue(res, args.review)]
    print_table(queue)

    if args.json:
        out = {
            "labels": {ds.items[i]: ds.classes[l] for i, l in enumerate(labels)},
            "confidence": {ds.items[i]: round(max(p), 4) for i, p in enumerate(res.posteriors)},
            "annotators": report,
            "review_queue": queue,
            "class_priors": dict(zip(ds.classes, (round(x, 4) for x in res.priors))),
        }
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
