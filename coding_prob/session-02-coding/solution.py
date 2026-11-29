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
    if not 0 <= p <= 1:
        raise ValueError(f"top_p_filter: p {p} must be in [0, 1]!")
    sorted_idx_pairs = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)
    cum_prob = 0.0
    top_p_idx = []
    for i, prob in sorted_idx_pairs:
        cum_prob += prob
        top_p_idx.append(i)
        if cum_prob >= p:
            break
    filtered = [x if i in top_p_idx else 0.0 for i, x in enumerate(probs)]
    total = sum(filtered)
    return [x / total for x in filtered]


def sample(logits, temperature=1.0, k=None, p=None, rng=None):
    # Part 4
    probs = softmax(logits, temperature)
    if k is not None:
        probs = top_k_filter(probs, k)
    if p is not None:
        probs = top_p_filter(probs, p)
    r = rng.random() if rng is not None else random.Random()
    cum = 0.0
    for i, prob in enumerate(probs):
        cum += prob
        if r < cum:
            return i
    return len(logits) - 1



if __name__ == "__main__":
    # Scratch area — experiment freely here.
    print(softmax([2.0, 1.0, 0.1]))
