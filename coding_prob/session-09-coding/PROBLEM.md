# Session 9 — Coding: Metrics & Evaluation

**Study mode — no clock.** Same format: 4 parts that build on each other. Finish each
part with *working, tested code* before moving on. Per-part times show the pace of a
real 50-minute interview; ignore them for now.

Work in `solution.py`. Run your code often (`python3 solution.py` or `python3 tests.py`).

Background: a model is only as good as the number you judge it by — and metric code
is where silent bugs do the most damage, because a wrong metric *looks* like a
result. Here you build the standard evaluation pieces: classification metrics with
their degenerate-case contracts, perplexity (with padding masks), calibration error,
and ROC-AUC.

---

## Part 1 — Precision, recall, F1 (~8 min)

Binary setting: `preds` and `labels` are equal-length lists of 0/1.

Write `confusion_counts(preds, labels) -> (tp, fp, fn, tn)`, then
`precision_recall_f1(preds, labels) -> (precision, recall, f1)` built on it.

- precision = tp / (tp + fp); recall = tp / (tp + fn);
  f1 = harmonic mean = 2·p·r / (p + r).
- **Contracts matter**: a model that never predicts positive must return
  `(0.0, 0.0, 0.0)`, not crash. Decide every division-by-zero case before coding.

## Part 2 — Perplexity (~10 min)

Write `perplexity(logits, targets, mask=None)`:

- `logits` is a list of rows (one per position, one logit per vocab entry);
  `targets` the true token id per position.
- Per position, the loss is −log softmax(logits)[target]; perplexity is
  `exp(mean loss)`. Compute the log-softmax **stably** (the tests feed logits
  of 1000 — you built this in sessions 4–5).
- With `mask` (list of 0/1), only masked-in positions count — both in the sum
  **and in the denominator**. Padding must not dilute the average.
- Sanity anchor built into the tests: uniform logits over a vocab of 4 →
  perplexity exactly 4.0 ("as confused as a 4-sided die").

## Part 3 — Expected calibration error (~12 min)

A model is *calibrated* when "80% confident" is right 80% of the time.

Write `ece(confidences, correct, num_bins=10)`:

- Split [0, 1] into `num_bins` equal-width bins; drop each prediction into the
  bin its confidence falls in (careful: confidence exactly 1.0 must land in the
  **last** bin, not fall off the end).
- Per non-empty bin: |mean accuracy − mean confidence|, weighted by the fraction
  of all predictions in that bin; ECE is the sum.
- Hand-trace before coding: confidences `[0.9, 0.9, 0.6, 0.6]`,
  correct `[1, 1, 1, 0]`, 10 bins → ECE = 0.1.

## Part 4 — ROC-AUC (~10 min)

AUC answers: *if I draw one random positive and one random negative, how often does
the model score the positive higher?* It's threshold-free — unlike everything in
Part 1, it doesn't care where you cut.

Write `roc_auc(scores, labels)`:

- Over all (positive, negative) pairs: count 1 for a correctly ordered pair,
  0.5 for a tie, 0 otherwise; divide by the number of pairs. O(n²) is fine here.
- Anchors: perfect ranking → 1.0, inverted → 0.0, coin-flip ties → 0.5.

Stretch (only if time remains): macro-F1 for multiclass via one-vs-rest. Or: the
O(n log n) AUC via rank-sum (Mann–Whitney U) and why it equals the pair count.

Afterwards, be ready to discuss: when does accuracy mislead; why report perplexity
instead of raw loss; what high AUC + bad ECE together tell you about a model.

---

### Rules

- Python standard library only (`math`).
- You may look up Python syntax/stdlib docs, but not metric implementations.
- Think out loud in comments or tell me your plan as you go.
- When you're done (or time's up), say "done" and I'll review it like an interviewer.
