"""Session 9 — Metrics & evaluation. Write your solution here.

Run `python3 tests.py` to check your progress part by part.
"""

import math
from collections import Counter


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
