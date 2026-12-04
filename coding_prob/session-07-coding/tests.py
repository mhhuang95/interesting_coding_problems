"""Basic checks for each part. Passing these != done — edge cases are on you,
just like in the real interview. Run: python3 tests.py
"""
import random

import solution as s


def part1():
    seqs = [[1, 2, 3], [4], [5, 6]]
    padded, mask = s.pad_batch(seqs, 0)
    assert padded == [[1, 2, 3], [4, 0, 0], [5, 6, 0]], padded
    assert mask == [[1, 1, 1], [1, 0, 0], [1, 1, 0]], mask
    assert seqs == [[1, 2, 3], [4], [5, 6]], "input must not be mutated"
    # equal lengths: no padding, all-ones mask
    padded, mask = s.pad_batch([[7, 8], [9, 1]], 0)
    assert padded == [[7, 8], [9, 1]] and mask == [[1, 1], [1, 1]]
    print("Part 1 OK")


def part2():
    seqs = [[i] for i in range(10)]
    batches = s.make_batches(seqs, 4)
    assert [len(b) for b in batches] == [4, 4, 2], batches
    assert batches[0] == [[0], [1], [2], [3]], "no shuffle -> original order"
    # shuffled: reproducible with the same seed, all sequences exactly once
    b1 = s.make_batches(seqs, 4, shuffle=True, seed=7)
    b2 = s.make_batches(seqs, 4, shuffle=True, seed=7)
    assert b1 == b2, "same seed must give same batches"
    flat = [x for b in b1 for x in b]
    assert sorted(flat) == seqs, "every sequence exactly once"
    assert flat != seqs, "seed 7 should actually shuffle"
    assert seqs == [[i] for i in range(10)], "input must not be mutated"
    print("Part 2 OK")


def padding_fraction(batches, pad_id=0):
    total, pad = 0, 0
    for b in batches:
        padded, mask = s.pad_batch(b, pad_id)
        for row in mask:
            total += len(row)
            pad += sum(1 for m in row if m == 0)
    return pad / total


def part3():
    rng = random.Random(0)
    seqs = ([[1] * rng.randint(3, 5) for _ in range(32)]
            + [[2] * rng.randint(28, 32) for _ in range(32)])
    rng.shuffle(seqs)  # mixed lengths, shuffled order

    naive = s.make_batches(seqs, 8)
    bucketed = s.bucket_batches(seqs, 8)
    flat = [x for b in bucketed for x in b]
    assert sorted(flat, key=len) == sorted(seqs, key=len), "every sequence exactly once"

    f_naive = padding_fraction(naive)
    f_bucket = padding_fraction(bucketed)
    print(f"  padding: naive {f_naive:.1%} vs bucketed {f_bucket:.1%}")
    assert f_bucket < f_naive / 3, (f_naive, f_bucket)
    print("Part 3 OK")


def part4():
    rows = s.pack_sequences([[1, 1, 1], [2, 2], [3, 3, 3, 3], [4]],
                            max_len=8, pad_id=0, sep_id=9)
    assert rows == [[1, 1, 1, 9, 2, 2, 9, 0],
                    [3, 3, 3, 3, 9, 4, 9, 0]], rows
    # every row exactly max_len
    assert all(len(r) == 8 for r in rows)
    # an over-long sequence is truncated to max_len - 1 plus its separator
    rows = s.pack_sequences([[5] * 20], max_len=8, pad_id=0, sep_id=9)
    assert rows == [[5, 5, 5, 5, 5, 5, 5, 9]], rows
    # packing beats padding: same corpus, far fewer wasted slots
    rng = random.Random(1)
    seqs = [[7] * rng.randint(2, 10) for _ in range(50)]
    rows = s.pack_sequences(seqs, max_len=32, pad_id=0, sep_id=9)
    total = sum(len(r) for r in rows)
    pads = sum(1 for r in rows for x in r if x == 0)
    print(f"  packing utilization: {1 - pads / total:.1%}")
    assert pads / total < 0.10, (pads, total)
    print("Part 4 OK")


if __name__ == "__main__":
    for i, fn in enumerate([part1, part2, part3, part4], 1):
        try:
            fn()
        except NotImplementedError:
            print(f"Part {i} not implemented yet")
            break
