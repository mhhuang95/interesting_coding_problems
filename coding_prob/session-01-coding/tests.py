"""Basic checks for each part. Passing these != done — edge cases are on you,
just like in the real interview. Run: python3 tests.py
"""
import solution as s

CORPUS = {
    ("l", "o", "w"): 5,
    ("l", "o", "w", "e", "r"): 2,
    ("n", "e", "w", "e", "s", "t"): 6,
    ("w", "i", "d", "e", "s", "t"): 3,
}


def part1():
    pairs = s.count_pairs(CORPUS)
    assert pairs[("e", "s")] == 9, pairs.get(("e", "s"))
    assert pairs[("l", "o")] == 7, pairs.get(("l", "o"))
    assert pairs[("w", "e")] == 8, pairs.get(("w", "e"))  # lower(2) + newest(6)
    print("Part 1 OK")


def part2():
    merged = s.merge_pair(CORPUS, ("e", "s"))
    assert merged[("n", "e", "w", "es", "t")] == 6, merged
    assert merged[("l", "o", "w")] == 5, merged
    # no cascading within one pass
    tricky = s.merge_pair({("a", "a", "a"): 1}, ("a", "a"))
    assert tricky == {("aa", "a"): 1}, tricky
    print("Part 2 OK")


def part3():
    merges = s.train_bpe("low low low low low lower lower newest newest "
                         "newest newest newest newest widest widest widest", 4)
    assert len(merges) == 4, merges
    assert merges[0] == ("e", "s"), merges  # es: 9 beats others
    # stops early when nothing left to merge
    tiny = s.train_bpe("ab", 100)
    assert len(tiny) == 1, tiny
    print("Part 3 OK")


def part4():
    merges = [("l", "o"), ("lo", "w")]
    assert s.encode("lowest", merges) == ["low", "e", "s", "t"]
    assert s.encode("low", merges) == ["low"]
    assert s.encode("xyz", merges) == ["x", "y", "z"]
    # earlier merge has priority and applies repeatedly
    assert s.encode("lolo", [("l", "o")]) == ["lo", "lo"]
    print("Part 4 OK")


if __name__ == "__main__":
    for i, fn in enumerate([part1, part2, part3, part4], 1):
        try:
            fn()
        except NotImplementedError:
            print(f"Part {i} not implemented yet")
            break
