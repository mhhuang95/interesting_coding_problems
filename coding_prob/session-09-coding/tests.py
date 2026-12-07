"""Basic checks for each part. Passing these != done — edge cases are on you,
just like in the real interview. Run: python3 tests.py
"""
import math

import solution as s


def close(a, b, tol=1e-9):
    return abs(a - b) < tol


def part1():
    preds = [1, 0, 1, 1, 0, 1]
    labels = [1, 0, 0, 1, 1, 1]
    assert s.confusion_counts(preds, labels) == (3, 1, 1, 1), \
        s.confusion_counts(preds, labels)
    p, r, f1 = s.precision_recall_f1(preds, labels)
    assert close(p, 0.75) and close(r, 0.75) and close(f1, 0.75), (p, r, f1)
    # all correct
    p, r, f1 = s.precision_recall_f1([1, 0, 1], [1, 0, 1])
    assert (p, r, f1) == (1.0, 1.0, 1.0), (p, r, f1)
    # degenerate: model never predicts positive -> no crash, zeros
    p, r, f1 = s.precision_recall_f1([0, 0, 0], [1, 0, 1])
    assert (p, r, f1) == (0.0, 0.0, 0.0), (p, r, f1)
    print("Part 1 OK")


def part2():
    # uniform logits over vocab 4 -> perplexity exactly the vocab size
    logits = [[0.0, 0.0, 0.0, 0.0]] * 3
    ppl = s.perplexity(logits, [1, 2, 0])
    assert close(ppl, 4.0, 1e-6), ppl
    # shifting a row's logits by a constant changes nothing
    ppl2 = s.perplexity([[5.0, 5.0, 5.0, 5.0]] * 3, [1, 2, 0])
    assert close(ppl, ppl2, 1e-9), (ppl, ppl2)
    # near-certain model -> perplexity near 1; must not over/underflow
    confident = [[1000.0 if i == t else 0.0 for i in range(4)]
                 for t in [1, 2, 0]]
    ppl = s.perplexity(confident, [1, 2, 0])
    assert close(ppl, 1.0, 1e-6), ppl
    # mask: perfect on real positions, garbage on the padded one
    logits = [[10.0, 0.0, 0.0, 0.0],
              [10.0, 0.0, 0.0, 0.0],
              [0.0, 10.0, 0.0, 0.0]]  # padded position, wrong on purpose
    targets = [0, 0, 0]
    masked = s.perplexity(logits, targets, mask=[1, 1, 0])
    unmasked = s.perplexity(logits, targets)
    assert close(masked, 1.0, 1e-3), masked
    assert unmasked > 10 * masked, (masked, unmasked)
    print("Part 2 OK")


def part3():
    # hand-traced: bin 9 holds (0.9, hit) (0.9, hit): |1.0 - 0.9| * 2/4
    #              bin 6 holds (0.6, hit) (0.6, miss): |0.5 - 0.6| * 2/4
    e = s.ece([0.9, 0.9, 0.6, 0.6], [1, 1, 1, 0], num_bins=10)
    assert close(e, 0.1, 1e-9), e
    # perfectly calibrated and certain
    assert close(s.ece([1.0, 1.0], [1, 1]), 0.0), "conf=1.0 must not crash"
    # confident but always wrong -> ECE = confidence
    e = s.ece([0.8, 0.8], [0, 0], num_bins=10)
    assert close(e, 0.8), e
    print("Part 3 OK")


def part4():
    # perfect ranking
    assert close(s.roc_auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 1.0)
    # perfectly wrong ranking
    assert close(s.roc_auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]), 0.0)
    # hand-traced: pos {0.9, 0.4}, neg {0.6, 0.2} -> 3 of 4 pairs correct
    auc = s.roc_auc([0.9, 0.6, 0.4, 0.2], [1, 0, 1, 0])
    assert close(auc, 0.75), auc
    # ties get half credit
    assert close(s.roc_auc([0.5, 0.5], [1, 0]), 0.5)
    print("Part 4 OK")


if __name__ == "__main__":
    for i, fn in enumerate([part1, part2, part3, part4], 1):
        try:
            fn()
        except NotImplementedError:
            print(f"Part {i} not implemented yet")
            break
