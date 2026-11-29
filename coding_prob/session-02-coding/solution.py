"""Session 2 — Sampling strategies. Write your solution here.

Run `python3 tests.py` to check your progress part by part.
"""

import math
import random


def softmax(logits, temperature=1.0):
    # Part 1
    scaled = [x / temperature for x in logits]
    shift = max(scaled)
    exps = [math.exp(x - shift) for x in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def top_k_filter(probs, k):
    # Part 2
    if k >= len(probs):
        return probs
    sorted_idx_pairs = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)
    top_k_idx = [idx for idx, _ in sorted_idx_pairs[:k]]
    filtered = [x if i in top_k_idx else 0.0 for i, x in enumerate(probs)]
    total = sum(filtered)
    return [x / total for x in filtered]


def top_p_filter(probs, p):
    # Part 3
    raise NotImplementedError


def sample(logits, temperature=1.0, k=None, p=None, rng=None):
    # Part 4
    raise NotImplementedError


if __name__ == "__main__":
    # Scratch area — experiment freely here.
    print(softmax([2.0, 1.0, 0.1]))
