"""Session 7 — Batching & data pipelines. Write your solution here.

Run `python3 tests.py` to check your progress part by part.
A sequence is a list[int] of token ids; a batch is a list of sequences.
"""

import math
import random


# --- Part 1 ---

def pad_batch(seqs, pad_id):
    width = max(len(seq) for seq in seqs)
    padded = [seq + [pad_id] * (width - len(seq)) for seq in seqs]
    mask = [[1] * len(seq) + [0] * (width - len(seq)) for seq in seqs]
    return padded, mask

# --- Part 2 ---

def make_batches(seqs, batch_size, shuffle=False, seed=0):
    order = list(seqs)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(order)
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    return batches


# --- Part 3 ---

def bucket_batches(seqs, batch_size):
    sorted_seqs = sorted(seqs, key=len, reverse=True)
    batches = make_batches(sorted_seqs, batch_size)
    return batches


# --- Part 4 ---

def pack_sequences(seqs, max_len, pad_id, sep_id):
    batches = []
    row = []
    def padded(r):
        return r + [pad_id] * (max_len - len(r))
    for seq in seqs:
        seq = seq[:max_len - 1]
        if len(row) + len(seq) + 1 > max_len:
            batches.append(padded(row))
            row = []
        row += seq + [sep_id]
    if row:
        batches.append(padded(row))
    return batches


if __name__ == "__main__":
    # Scratch area — experiment freely here.
    print([[1, 2, 3], [4], [5, 6]])
