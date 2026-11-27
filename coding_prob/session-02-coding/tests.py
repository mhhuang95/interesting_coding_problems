"""Basic checks for each part. Passing these != done — edge cases are on you,
just like in the real interview. Run: python3 tests.py
"""
import random

import solution as s


def close(a, b, tol=1e-6):
    return abs(a - b) < tol


def all_close(xs, ys, tol=1e-6):
    return len(xs) == len(ys) and all(close(x, y, tol) for x, y in zip(xs, ys))


def part1():
    out = s.softmax([2.0, 1.0, 0.1])
    assert close(sum(out), 1.0), sum(out)
    assert out[0] > out[1] > out[2], out
    # numerical stability: must not overflow
    assert all_close(s.softmax([1000.0, 1000.0]), [0.5, 0.5]), "unstable softmax"
    # temperature: lower sharpens, higher flattens
    sharp = s.softmax([2.0, 1.0], temperature=0.5)
    flat = s.softmax([2.0, 1.0], temperature=2.0)
    assert sharp[0] > flat[0], (sharp, flat)
    print("Part 1 OK")


def part2():
    out = s.top_k_filter([0.1, 0.5, 0.2, 0.2], 1)
    assert all_close(out, [0.0, 1.0, 0.0, 0.0]), out
    out = s.top_k_filter([0.1, 0.5, 0.2, 0.2], 2)
    assert out[0] == 0.0 and close(sum(out), 1.0), out
    assert close(out[1], 0.5 / 0.7), out
    # k >= len: unchanged
    probs = [0.25, 0.25, 0.25, 0.25]
    assert all_close(s.top_k_filter(probs, 10), probs)
    print("Part 2 OK")


def part3():
    out = s.top_p_filter([0.5, 0.3, 0.1, 0.1], 0.8)
    assert all_close(out, [0.625, 0.375, 0.0, 0.0]), out
    # the crossing token is included
    out = s.top_p_filter([0.5, 0.3, 0.1, 0.1], 0.81)
    assert out[2] > 0.0 or out[3] > 0.0, out
    # the top token always survives
    out = s.top_p_filter([0.9, 0.05, 0.05], 0.1)
    assert all_close(out, [1.0, 0.0, 0.0]), out
    print("Part 3 OK")


def part4():
    rng = random.Random(42)
    # k=1 is greedy: always the argmax index
    draws = {s.sample([1.0, 3.0, 2.0], k=1, rng=rng) for _ in range(20)}
    assert draws == {1}, draws
    # distribution roughly matches softmax probs over many draws
    rng = random.Random(0)
    counts = [0, 0, 0]
    n = 20000
    for _ in range(n):
        counts[s.sample([2.0, 1.0, 0.1], rng=rng)] += 1
    expected = s.softmax([2.0, 1.0, 0.1])
    for c, e in zip(counts, expected):
        assert abs(c / n - e) < 0.02, (counts, expected)
    # filtered-out tokens are never drawn
    rng = random.Random(7)
    draws = {s.sample([1.0, 1.0, 1.0, 10.0], p=0.5, rng=rng) for _ in range(50)}
    assert draws == {3}, draws
    print("Part 4 OK")


if __name__ == "__main__":
    for i, fn in enumerate([part1, part2, part3, part4], 1):
        try:
            fn()
        except NotImplementedError:
            print(f"Part {i} not implemented yet")
            break
