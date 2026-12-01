"""Basic checks for each part. Passing these != done — edge cases are on you,
just like in the real interview. Run: python3 tests.py
"""
import math
import random

import solution as s


def close(a, b, tol=1e-6):
    return abs(a - b) < tol


# A tiny bigram "language model": next-token logits depend only on the last token.
# Vocab: 0, 1, 2, and 3 = EOS. NEG stands in for "(almost) never".
NEG = -100.0
B = [
    [NEG, math.log(0.55), math.log(0.45), NEG],  # after 0: p(1)=.55, p(2)=.45
    [NEG, NEG, math.log(0.40), math.log(0.60)],  # after 1: p(2)=.40, p(eos)=.60
    [NEG, NEG, math.log(0.10), math.log(0.90)],  # after 2: p(2)=.10, p(eos)=.90
    [NEG, NEG, NEG, NEG],                        # after eos (never queried)
]
EOS = 3


def bigram(tokens):
    return B[tokens[-1]]


def flat(tokens):  # no eos in sight: always prefers token 1
    return [0.0, 1.0, 0.5, -1.0]


def part1():
    prompt = [0]
    assert s.greedy_decode(bigram, prompt, 5, EOS) == [0, 1, 3]
    assert prompt == [0], "greedy_decode must not mutate the prompt"
    # runs out of budget before any eos
    assert s.greedy_decode(flat, [2], 3, EOS) == [2, 1, 1, 1]
    # zero budget -> just the prompt
    assert s.greedy_decode(bigram, [0], 0, EOS) == [0]
    print("Part 1 OK")


def part2():
    # hand-checkable on the bigram model
    assert close(s.sequence_logprob(bigram, [0, 1, 3], 1),
                 math.log(0.55) + math.log(0.60))
    assert close(s.sequence_logprob(bigram, [0, 2, 3], 1),
                 math.log(0.45) + math.log(0.90))
    # nothing to score
    assert s.sequence_logprob(bigram, [0], 1) == 0.0
    # stability: huge logits must not overflow
    spiky = lambda tokens: [1000.0, 0.0, 0.0, 0.0]
    assert abs(s.sequence_logprob(spiky, [0, 0], 1)) < 1e-6
    assert close(s.sequence_logprob(spiky, [0, 1], 1), -1000.0, tol=1e-3)
    print("Part 2 OK")


def part3():
    # greedy takes 0->1 (p=.55) then eos, total .33;
    # the better path is 0->2 (p=.45) then eos, total .405 — beam must find it
    assert s.beam_search(bigram, [0], 5, 2, EOS) == [0, 2, 3]
    # beam_width=1 degenerates to greedy
    assert s.beam_search(bigram, [0], 5, 1, EOS) == [0, 1, 3]
    assert s.beam_search(flat, [2], 2, 2, EOS) == [2, 1, 1]
    # and the winner really does score higher
    assert (s.sequence_logprob(bigram, [0, 2, 3], 1)
            > s.sequence_logprob(bigram, [0, 1, 3], 1))
    print("Part 3 OK")


def part4():
    rng = random.Random(0)
    n, d = 6, 4
    Q = [[rng.uniform(-1, 1) for _ in range(d)] for _ in range(n)]
    K = [[rng.uniform(-1, 1) for _ in range(d)] for _ in range(n)]
    V = [[rng.uniform(-1, 1) for _ in range(d)] for _ in range(n)]
    full = s.attention(Q, K, V, causal=True)

    K_cache, V_cache = [], []
    for i in range(n):
        out = s.attention_step(Q[i], K[i], V[i], K_cache, V_cache)
        assert all(close(a, b) for a, b in zip(out, full[i])), f"row {i} mismatch"
    assert len(K_cache) == n and len(V_cache) == n, "caches must grow by one per step"
    print("Part 4 OK")


if __name__ == "__main__":
    for i, fn in enumerate([part1, part2, part3, part4], 1):
        try:
            fn()
        except NotImplementedError:
            print(f"Part {i} not implemented yet")
            break
