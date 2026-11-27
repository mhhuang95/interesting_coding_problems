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
    for key, count in corpus.items():
        new_key = []
        k = 0
        while k < len(key):
            if k+1 < len(key) and (key[k], key[k+1]) == pair:
                new_key.append(merge)
                k+=2
            else:
                new_key.append(key[k])
                k += 1
        new_corpus[tuple(new_key)] = new_corpus.get(tuple(new_key), 0) + count
    return new_corpus


def train_bpe(text, num_merges):
    # Part 3
    words = text.split()
    corpus = Counter([tuple(list(word)) for word in words])
    merged_list = []
    for _ in range(num_merges):
        pairs_count = count_pairs(corpus)
        if not pairs_count:
            return merged_list
        target_pair = ()
        current_cnt = 0
        for pair, count in pairs_count.items():
            if count > current_cnt or (count == current_cnt and pair < target_pair):
                target_pair = pair
                current_cnt = count
        merged_list.append(target_pair)
        corpus = merge_pair(corpus, target_pair)
    return merged_list


def encode(word, merges):
    # Part 4
    corpus = {tuple(word): 1}
    for pair in merges:
        corpus = merge_pair(corpus, pair)
    (symbols, ) = corpus
    return list(symbols)  


if __name__ == "__main__":
    # Scratch area — experiment freely here.
    corpus = {
        ("l", "o", "w"): 5,
        ("l", "o", "w", "e", "r"): 2,
        ("n", "e", "w", "e", "s", "t"): 6,
        ("w", "i", "d", "e", "s", "t"): 3,
    }
    print(count_pairs(corpus))
