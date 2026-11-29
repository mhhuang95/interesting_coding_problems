"""Session 1 — BPE tokenizer. Write your solution here.

Run `python3 tests.py` to check your progress part by part.
"""
from collections import Counter

def count_pairs(corpus):
    # Part 1
    pairs = Counter()
    for word, count in corpus.items():
        for pair in zip(word, word[1:]):
            pairs[pair] += count
    return pairs


def merge_pair(corpus, pair):
    # Part 2
    merge = "".join(pair)
    new_corpus = {}
    for word, count in corpus.items():
        new_word = []
        k = 0
        while k < len(word):
            if k+1 < len(word) and (word[k], word[k+1]) == pair:
                new_word.append(merge)
                k += 2
            else:
                new_word.append(word[k])
                k += 1
        new_corpus[tuple(new_word)] = new_corpus.get(tuple(new_word), 0) + count
    return new_corpus


def train_bpe(text, num_merges):
    # Part 3
    words = text.split()
    corpus = Counter(tuple(word) for word in words)
    merges = []
    for _ in range(num_merges):
        pairs_count = count_pairs(corpus)
        if not pairs_count:
            return merges
        target_pair = ()
        current_cnt = 0
        for pair, count in pairs_count.items():
            if count > current_cnt or (count == current_cnt and pair < target_pair):
                target_pair = pair
                current_cnt = count
        merges.append(target_pair)
        corpus = merge_pair(corpus, target_pair)
    return merges


def encode(word, merges):
    # Part 4
    corpus = {tuple(word): 1}
    for pair in merges:
        corpus = merge_pair(corpus, pair)
    (symbols, ) = corpus
    return list(symbols)  

def encode_fast(word, merges):
    ranks = {pair: i for i, pair in enumerate(merges)}
    symbols = list(word)
    while len(symbols) >1:
        pairs = set(zip(symbols, symbols[1:]))
        best = min(pairs, key=lambda p: ranks.get(p, float("inf")))
        if best not in ranks:
            break
        merged = "".join(best)
        new_symbols = []
        k = 0
        while k < len(symbols):
            if k + 1 < len(symbols) and (symbols[k], symbols[k+1]) == best:
                new_symbols.append(merged)
                k += 2
            else:
                new_symbols.append(symbols[k])
                k += 1
        symbols = new_symbols
    return symbols


if __name__ == "__main__":
    # Scratch area — experiment freely here.
    corpus = {
        ("l", "o", "w"): 5,
        ("l", "o", "w", "e", "r"): 2,
        ("n", "e", "w", "e", "s", "t"): 6,
        ("w", "i", "d", "e", "s", "t"): 3,
    }
    print(count_pairs(corpus))
