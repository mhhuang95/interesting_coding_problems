"""Session 9 — Metrics & evaluation. Write your solution here.

Run `python3 tests.py` to check your progress part by part.
"""

import math


# --- Part 1 ---

def confusion_counts(preds, labels):
    tp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 1)
    fp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 0)
    fn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 1)
    tn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 0)
    return tp, fp, fn, tn


def precision_recall_f1(preds, labels):
    raise NotImplementedError


# --- Part 2 ---

def perplexity(logits, targets, mask=None):
    raise NotImplementedError


# --- Part 3 ---

def ece(confidences, correct, num_bins=10):
    raise NotImplementedError


# --- Part 4 ---

def roc_auc(scores, labels):
    raise NotImplementedError


if __name__ == "__main__":
    # Scratch area — experiment freely here.
    print(confusion_counts([1, 0, 1], [1, 1, 0]))
