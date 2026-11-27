"""Session 2 — Sampling strategies. Write your solution here.

Run `python3 tests.py` to check your progress part by part.
"""

import math
import random


def softmax(logits, temperature=1.0):
    # Part 1
    raise NotImplementedError


def top_k_filter(probs, k):
    # Part 2
    raise NotImplementedError


def top_p_filter(probs, p):
    # Part 3
    raise NotImplementedError


def sample(logits, temperature=1.0, k=None, p=None, rng=None):
    # Part 4
    raise NotImplementedError


if __name__ == "__main__":
    # Scratch area — experiment freely here.
    print(softmax([2.0, 1.0, 0.1]))
