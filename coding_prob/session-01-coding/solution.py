"""Session 1 — BPE tokenizer. Write your solution here.

Run `python3 tests.py` to check your progress part by part.
"""


def count_pairs(corpus):
    # Part 1
    raise NotImplementedError


def merge_pair(corpus, pair):
    # Part 2
    raise NotImplementedError


def train_bpe(text, num_merges):
    # Part 3
    raise NotImplementedError


def encode(word, merges):
    # Part 4
    raise NotImplementedError


if __name__ == "__main__":
    # Scratch area — experiment freely here.
    corpus = {
        ("l", "o", "w"): 5,
        ("l", "o", "w", "e", "r"): 2,
        ("n", "e", "w", "e", "s", "t"): 6,
        ("w", "i", "d", "e", "s", "t"): 3,
    }
    print(count_pairs(corpus))
