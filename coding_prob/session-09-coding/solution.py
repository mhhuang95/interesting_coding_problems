"""Session 9 — Metrics & evaluation. Write your solution here.

Run `python3 tests.py` to check your progress part by part.
"""

import math
from collections import Counter
from collections import defaultdict


# --- Part 1 ---

def confusion_counts(preds, labels):
    counts = Counter(zip(preds, labels))
    return counts[(1, 1)], counts[(1, 0)], counts[(0, 1)], counts[(0, 0)]


def precision_recall_f1(preds, labels):
    tp, fp, fn, tn = confusion_counts(preds, labels)
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall)  if precision + recall > 0 else 0.0
    return precision, recall, f1


# --- Part 2 ---
def row_loss(logit, target):
    m = max(logit)
    total = sum(math.exp(x - m) for x in logit)
    log_softmax = logit[target] - m - math.log(total)
    return -log_softmax

def perplexity(logits, targets, mask=None):
    if mask is None:
        mask = [1] * len(targets)
    losses = [row_loss(row, t) for row, t, m in zip(logits, targets, mask) if m]
    return math.exp(sum(losses) / len(losses))


# --- Part 3 ---

def ece(confidences, correct, num_bins=10):
    sums = defaultdict(lambda: [0.0, 0])
    for conf, cor in zip(confidences, correct):
        b =  min(int(conf * num_bins), num_bins - 1)
        sums[b][0] += conf
        sums[b][1] += cor
    gap = sum(abs(cor_sum - conf_sum) for conf_sum, cor_sum in sums.values()) 
    return gap / len(confidences)


# --- Part 4 ---

def roc_auc(scores, labels):
    positive_examples = [score for score, label in zip(scores, labels) if label == 1]
    negative_examples = [score for score, label in zip(scores, labels) if label == 0]
    total = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in positive_examples for n in negative_examples)
    return total / (len(positive_examples) * len(negative_examples))


if __name__ == "__main__":
    # Scratch area — experiment freely here.
    print(confusion_counts([1, 0, 1], [1, 1, 0]))
