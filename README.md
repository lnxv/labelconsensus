# labelconsensus

**Find the true label when annotators disagree, and find out which annotators to trust.**

When several people label the same item, majority vote treats every vote as equally good. Real labeling teams are not like that: some annotators are careful, some rush, some click at random, and some default to one answer when they are unsure. labelconsensus implements the Dawid-Skene model, which learns a confusion matrix for every annotator from the data alone (no gold labels needed) and uses it to weigh their votes.

On top of the labels it gives you:

- **An annotator report:** estimated accuracy and a spammer score for every annotator.
- **A review queue:** the items whose label is still most uncertain, so QA time goes to the labels most likely to be wrong.
- **A simulator** with planted annotator types, so every claim below can be checked against ground truth.

## Results on simulated data

1,000 items, 4 classes, 18 annotators (3 experts at 90% accuracy, 6 average at 70%, 4 sloppy at 50%, 3 random spammers, 2 biased annotators who default to class 0). Averaged over 5 random seeds (`python labelconsensus.py --simulate` reproduces one seed):

| Votes per item | Majority vote accuracy | Dawid-Skene accuracy | Errors removed | Errors found by reviewing 100 items: uncertainty queue vs. random |
|---|---|---|---|---|
| 3 | 72.2% | 77.6% | 19% | 60.6 vs. 19.8 |
| 5 | 83.6% | 90.7% | 43% | 46.8 vs. 9.2 |
| 7 | 88.5% | 95.0% | 56% | 37.2 vs. 4.6 |

Two takeaways:

1. With 5 labels per item, modeling the annotators fixes 43% of the mistakes majority vote makes, with zero extra labeling cost.
2. If you can afford to re-check 10% of items, checking the ones the model is least sure about finds about 5x more errors than checking at random.

## Usage

```bash
python labelconsensus.py labels.csv                  # labels, annotator report, review queue
python labelconsensus.py labels.csv --json out.json  # also save everything as JSON
python labelconsensus.py --simulate                  # run the benchmark
```

Input is a CSV with columns `item,annotator,label`. Labels can be any strings. Items can have different numbers of votes, and annotators do not need to label everything.

Example on [`example_labels.csv`](example_labels.csv) (200 simulated items):

```
200 items, 18 annotators, 4 classes; EM converged in 23 iterations.
Dawid-Skene changed 29 labels compared with majority vote.

Annotators (least reliable first):
annotator  labels  est_accuracy  spammer_score
spammer14  59      0.182         0.16         
spammer13  48      0.262         0.251        
spammer15  51      0.314         0.296        
sloppy12   51      0.446         0.445        
sloppy10   66      0.471         0.37         
sloppy11   53      0.521         0.427        
sloppy9    59      0.522         0.433        
average4   68      0.616         0.56         
average3   51      0.648         0.556        
average6   48      0.656         0.582        
biased16   62      0.691         0.614        
biased17   65      0.694         0.642        
average5   55      0.76          0.704        
expert2    56      0.764         0.719        
average8   60      0.832         0.801        
expert0    41      0.845         0.81         
average7   57      0.848         0.819        
expert1    50      0.899         0.873        

Most uncertain items (send these to review):
item     label   confidence
item40   class0  0.587     
item133  class0  0.679     
item178  class2  0.746     
item96   class0  0.545     
item27   class3  0.778     
```

The spammers land at the bottom of the report and the experts near the top. The tool never sees the true labels; the annotator names in the simulated data only say what type they are so you can check the result.

## How it works

Each annotator *a* has a confusion matrix π<sup>a</sup>, where π<sup>a</sup><sub>kl</sub> is the probability they say *l* when the truth is *k*. Each class has a prior p<sub>k</sub>. EM alternates two steps:

- **E-step:** for each item, P(truth = k | votes) ∝ p<sub>k</sub> · Π over votes of π<sup>a</sup><sub>k,l</sub>. Computed in log space so long vote lists do not underflow.
- **M-step:** re-estimate p<sub>k</sub> and every π<sup>a</sup> from those soft labels. A small pseudo-count keeps annotators with few labels from getting probabilities of exactly 0 or 1.

It starts from majority vote and stops when the log-likelihood stops improving.

**Spammer score** (Raykar & Yu, 2012): a spammer's answer does not depend on the truth, so every row of their confusion matrix is the same. The score measures how far the matrix is from that, scaled so a perfect annotator scores 1 and a pure spammer scores 0.

**Review queue:** items sorted by the entropy of their posterior.

## Tests

```bash
python -m unittest test_labelconsensus.py
```

15 tests: data handling, posteriors and confusion rows are valid distributions, unanimous items stay confident, Dawid-Skene beats majority vote, spammers rank below experts, the review queue beats random review, the spammer score is exactly 0 and 1 at its extremes, CSV/JSON round trip, and bad input.

No dependencies beyond the Python standard library (3.9+).

## Limitations / next steps

- Dawid-Skene assumes an annotator's accuracy does not depend on the item. Hard items break that; a next step is a per-item difficulty term (as in GLAD, Whitehill et al. 2009).
- With very few labels per annotator, confusion matrices are noisy. A one-parameter "accuracy only" variant would be more stable there.
- For LLM evaluation, the same idea applies to several model judges grading the same outputs. I want to test it on real judge data.

## References

- A. P. Dawid and A. M. Skene, "Maximum likelihood estimation of observer error-rates using the EM algorithm," *Applied Statistics*, 1979.
- V. C. Raykar and S. Yu, "Eliminating spammers and ranking annotators for crowdsourced labeling tasks," *JMLR*, 2012.

## Author

Arav Rawat · [github.com/lnxv](https://github.com/lnxv)

I built this with help from AI coding tools.
